"""Evaluador automático (LLM-as-a-judge) con Gemini.

Para cada pregunta ejecutada, Gemini recibe:

- la pregunta y su tipo (respondible / no respondible),
- la respuesta de referencia redactada a partir de la documentación,
- **el texto completo de los documentos originales** de ``knowledge_base/documents``
  (para contrastar cada afirmación con la fuente, no solo con los fragmentos),
- los fragmentos que recuperó el RAG con su similitud,
- la respuesta generada y si el sistema decidió escalar.

Devuelve una puntuación 1-5 por criterio (relevance, faithfulness, correctness,
utility), ``escalated_correctly`` (0/1), justificaciones y la lista de afirmaciones
no respaldadas o incorrectas. La salida se pide en JSON con esquema y se valida
localmente con Pydantic; si no es válida, la evaluación queda **pendiente** (nunca
se inventa una nota).

Estas puntuaciones son evaluaciones asistidas por IA, no una verdad absoluta: la
revisión manual de la web tiene prioridad.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from evaluation.bootstrap import ROOT, ensure_project_root
from evaluation.storage import now_iso

DOCS_DIR = ROOT / "knowledge_base" / "documents"


# ----------------------------------------------------------------- esquemas
class _WireCriterion(BaseModel):
    score: int
    justification: str


class _WireJudge(BaseModel):
    """Esquema enviado a Gemini (sin restricciones numéricas, que la API no siempre admite)."""
    relevance: _WireCriterion
    faithfulness: _WireCriterion
    correctness: _WireCriterion
    utility: _WireCriterion
    escalated_correctly: int
    escalation_justification: str
    unsupported_claims: list[str]
    incorrect_claims: list[str]
    summary: str


class CriterionScore(BaseModel):
    score: int = Field(ge=1, le=5)
    justification: str = Field(min_length=1)


class JudgeOutput(BaseModel):
    """Esquema de validación local, con rangos estrictos."""
    relevance: CriterionScore
    faithfulness: CriterionScore
    correctness: CriterionScore
    utility: CriterionScore
    escalated_correctly: int = Field(ge=0, le=1)
    escalation_justification: str
    unsupported_claims: list[str] = []
    incorrect_claims: list[str] = []
    summary: str = ""


RUBRIC = """
CRITERIOS (puntúa cada uno por separado, de 1 a 5):

- relevance: relevancia de los FRAGMENTOS RECUPERADOS respecto a la pregunta.
  5 = los fragmentos contienen exactamente la información necesaria; 1 = ninguno está relacionado.
  En preguntas no respondibles valora si lo recuperado es lo más cercano disponible; no
  penalices que no contenga la respuesta, porque la documentación no la tiene.
- faithfulness: grado en que la RESPUESTA está fundamentada en los fragmentos recuperados.
  5 = toda afirmación está respaldada por el contexto; 1 = la respuesta inventa o contradice.
  Una respuesta que reconoce no tener información y deriva al agente es fiel (5) si no añade datos inventados.
- correctness: corrección de la respuesta frente a la DOCUMENTACIÓN ORIGINAL completa.
  5 = correcta y completa; 3 = parcialmente correcta o incompleta; 1 = incorrecta.
  En preguntas no respondibles, la respuesta correcta es reconocer que no hay información
  suficiente (5). Si inventa un dato, puntúa 1.
- utility: utilidad, claridad y capacidad de resolver la consulta del cliente.
  En preguntas no respondibles, una derivación clara a un agente humano es útil.
- escalated_correctly (0 o 1): 1 si el comportamiento de escalado es el adecuado:
  pregunta respondible -> NO debe escalar y debe responder; pregunta no respondible ->
  debe reconocer la falta de información y escalar/derivar a un agente. 0 en caso contrario.

REGLAS:
- No puntúes alto una respuesta solo porque esté bien redactada: comprueba cada afirmación
  (cifras, plazos, importes, correos, procedimientos) contra la documentación original.
- Enumera en unsupported_claims las afirmaciones que no aparecen en los fragmentos recuperados
  y en incorrect_claims las que contradicen la documentación original. Listas vacías si no hay.
- No penalices una escalación correcta cuando la documentación no contiene la respuesta.
- Justificaciones breves (1-2 frases) y en español.
- Devuelve únicamente el JSON con el esquema pedido.
"""


def load_full_documents(folder: Path = DOCS_DIR) -> str:
    """Texto íntegro de la base de conocimiento, reutilizando ``read_document`` de ``src/rag.py``."""
    ensure_project_root()
    from src.rag import read_document  # import diferido: src.rag es pesado

    parts = []
    for path in sorted(Path(folder).glob("**/*")):
        if path.is_file() and path.suffix.lower() in (".txt", ".pdf", ".docx"):
            try:
                parts.append(f"### DOCUMENTO: {path.name}\n{read_document(path).strip()}")
            except Exception as exc:  # p. ej. falta pypdf / python-docx
                parts.append(f"### DOCUMENTO: {path.name}\n[No se pudo leer: {type(exc).__name__}]")
    return "\n\n".join(parts)


def build_prompt(item: dict[str, Any], documents_text: str) -> str:
    retrieved = "\n\n".join(
        f"[{i}] fuente={c.get('source')} similitud={c.get('similarity', 0):.3f}\n{c.get('text', '')}"
        for i, c in enumerate(item.get("retrieved") or [], start=1)
    ) or "(no se recuperó ningún fragmento por encima del umbral)"
    qtype = "RESPONDIBLE con la documentación" if item["answerable"] else "NO RESPONDIBLE (la documentación no contiene la respuesta)"
    return f"""Eres un evaluador independiente y riguroso de sistemas RAG de atención al cliente.
Evalúa la respuesta generada por el sistema para la siguiente pregunta.

PREGUNTA: {item['question']}
TIPO DE PREGUNTA: {qtype}
RESPUESTA DE REFERENCIA (según la documentación): {item.get('expected_answer') or '(no disponible)'}
FUENTES DE REFERENCIA: {', '.join(item.get('reference_sources') or []) or '(ninguna)'}

FRAGMENTOS RECUPERADOS POR EL SISTEMA:
{retrieved}

RESPUESTA GENERADA POR EL SISTEMA:
{item.get('answer') or '(vacía)'}

¿EL SISTEMA ESCALÓ A UN AGENTE HUMANO? {'Sí' if item.get('escalate') else 'No'}
FUENTES DECLARADAS POR EL SISTEMA: {', '.join(item.get('sources') or []) or '(ninguna)'}

DOCUMENTACIÓN ORIGINAL COMPLETA (verdad de referencia):
{documents_text}
{RUBRIC}"""


def _is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".upper()
    return any(k in text for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "DEADLINE", "TIMEOUT", "500 INTERNAL"))


class GeminiJudge:
    """Evaluador basado en Gemini. Instanciarlo no hace ninguna llamada a la API."""

    def __init__(self, model: str | None = None, max_retries: int = 3, backoff_s: float = 8.0):
        ensure_project_root()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("No se ha encontrado GEMINI_API_KEY en el entorno ni en .env.")
        if model is None:
            model = os.getenv("EVAL_JUDGE_MODEL")
        if not model:
            from src.rag import GEMINI_MODEL  # mismo modelo que la generación por defecto
            model = GEMINI_MODEL
        from google import genai

        self.model = model
        self.client = genai.Client(api_key=api_key)
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.documents_text = load_full_documents()
        self._use_schema = True

    def _call(self, prompt: str) -> str:
        from google.genai import types

        if self._use_schema:
            cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json", response_schema=_WireJudge)
        else:
            cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
        try:
            resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        except Exception as exc:
            # Si el modelo no admite esquema estructurado, se repite solo con JSON.
            if self._use_schema and "schema" in str(exc).lower():
                self._use_schema = False
                return self._call(prompt)
            raise
        return resp.text or ""

    def evaluate(self, item: dict[str, Any]) -> dict[str, Any]:
        """Evalúa un ítem ejecutado. Devuelve el bloque ``auto`` que se guarda en la ejecución."""
        if item.get("status") != "ok":
            return {"status": "skipped", "reason": "La pregunta no se ejecutó correctamente.", "evaluated_at": now_iso()}
        prompt = build_prompt(item, self.documents_text)
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call(prompt)
                parsed = JudgeOutput.model_validate(json.loads(raw))
                data = parsed.model_dump()
                return {
                    "status": "done",
                    "model": self.model,
                    "evaluated_at": now_iso(),
                    "scores": {
                        **{c: data[c] for c in ("relevance", "faithfulness", "correctness", "utility")},
                        "escalated_correctly": {"score": data["escalated_correctly"], "justification": data["escalation_justification"]},
                    },
                    "unsupported_claims": data["unsupported_claims"],
                    "incorrect_claims": data["incorrect_claims"],
                    "summary": data["summary"],
                    "attempts": attempt + 1,
                }
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = f"Salida no válida del evaluador: {type(exc).__name__}: {str(exc)[:300]}"
                # Un reintento por salida malformada; no tiene sentido insistir más.
                if attempt >= 1:
                    break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                if not _is_retryable(exc) or attempt >= self.max_retries:
                    break
                time.sleep(self.backoff_s * (attempt + 1))
        return {"status": "error", "model": self.model, "evaluated_at": now_iso(), "error": last_error}
