"""Ejecución secuencial de las preguntas de evaluación sobre el RAG real.

Para cada pregunta se reproduce exactamente lo que hace
``CustomerSupportPipeline.run`` en su parte RAG::

    chunks = document_retriever.retrieve(message)        # embeddings + coseno
    rag    = generate_answer(message, chunks)            # Gemini

usando las funciones originales de ``src/rag.py`` (``DocumentRetriever``,
``load_and_chunk_documents`` y ``generate_answer``). No se simula ninguna respuesta.

Características:
- Secuencial, con una pausa configurable entre preguntas (``EVAL_DELAY_SECONDS``)
  para no superar los límites de peticiones de Gemini.
- Si una pregunta falla se registra el error y se continúa con las demás.
- El resultado se guarda en disco después de cada pregunta, por lo que una
  ejecución interrumpida conserva lo ya calculado.
"""
from __future__ import annotations

import inspect
import os
import time
from typing import Any, Callable

from evaluation.bootstrap import ROOT, ensure_project_root
from evaluation.metrics import rule_escalated_correctly
from evaluation.storage import QUESTIONS_PATH, RunStore, load_questions, now_iso

DOCS_DIR = ROOT / "knowledge_base" / "documents"
GENERATION_ERROR_PREFIX = "Error al generar respuesta"
RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "DEADLINE")

ProgressFn = Callable[[dict[str, Any]], None]


def build_default_retriever(chunk_size: int = 900, overlap: int = 150):
    """Construye el ``DocumentRetriever`` original con los parámetros del notebook 4."""
    ensure_project_root()
    from src.rag import DocumentRetriever, load_and_chunk_documents

    chunks = load_and_chunk_documents(DOCS_DIR, chunk_size=chunk_size, overlap=overlap)
    return DocumentRetriever().fit(chunks)


def retriever_defaults(retriever) -> dict[str, Any]:
    """Lee ``top_k`` y ``min_score`` por defecto de la firma real de ``retrieve``."""
    params = inspect.signature(type(retriever).retrieve).parameters
    return {k: params[k].default for k in ("top_k", "min_score") if k in params}


class RagEvaluationRunner:
    def __init__(self, retriever, store: RunStore | None = None, generate_fn=None,
                 delay_s: float | None = None, max_generation_retries: int = 2, lock=None):
        ensure_project_root()
        if generate_fn is None:
            from src.rag import generate_answer as generate_fn
        self.retriever = retriever
        self.generate = generate_fn
        self.store = store or RunStore()
        self.delay_s = float(os.getenv("EVAL_DELAY_SECONDS", "2")) if delay_s is None else delay_s
        self.max_generation_retries = max_generation_retries
        self.lock = lock  # cerrojo opcional compartido con la web (inferencia del modelo)

    # ---------------------------------------------------------------- config
    def run_config(self, judge_model: str | None) -> dict[str, Any]:
        from src import rag

        chunks = getattr(self.retriever, "chunks", []) or []
        return {
            "questions_file": str(QUESTIONS_PATH.relative_to(ROOT)),
            "generation_model": getattr(rag, "GEMINI_MODEL", None),
            "judge_model": judge_model,
            "embedding_model": getattr(self.retriever, "model_name", None),
            "retrieval": retriever_defaults(self.retriever),
            "n_chunks": len(chunks),
            "documents": sorted({c["source"] for c in chunks}),
            "delay_between_questions_s": self.delay_s,
        }

    # --------------------------------------------------------- una pregunta
    def _retrieve(self, question: str):
        if self.lock:
            with self.lock:
                return self.retriever.retrieve(question)
        return self.retriever.retrieve(question)

    def execute_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """Ejecuta una pregunta y rellena el ítem (respuesta, fuentes, tiempos, errores)."""
        question = item["question"]
        t0 = time.perf_counter()
        try:
            chunks = self._retrieve(question)
            t1 = time.perf_counter()
            result = None
            attempts = 0
            for attempts in range(1, self.max_generation_retries + 2):
                result = self.generate(question, chunks)
                answer = (result or {}).get("answer", "")
                # generate_answer captura sus excepciones y devuelve este prefijo.
                if answer.startswith(GENERATION_ERROR_PREFIX) and any(k in answer.upper() for k in RETRYABLE) \
                        and attempts <= self.max_generation_retries:
                    time.sleep(10 * attempts)
                    continue
                break
            t2 = time.perf_counter()
            answer = result.get("answer", "")
            item.update({
                "answer": answer,
                "sources": result.get("sources", []),
                "escalate": bool(result.get("escalate")),
                "retrieved": [{"source": c["source"], "text": c["text"], "similarity": round(float(c["similarity"]), 4)} for c in chunks],
                "timing": {"retrieval_s": round(t1 - t0, 3), "generation_s": round(t2 - t1, 3), "total_s": round(t2 - t0, 3)},
                "generation_attempts": attempts,
                "executed_at": now_iso(),
            })
            if answer.startswith(GENERATION_ERROR_PREFIX):
                # La API ha fallado: no es una decisión real del sistema; no se puntúa.
                item["status"], item["error"] = "error", answer
                item["rule_escalated_correctly"] = None
            else:
                item["status"], item["error"] = "ok", None
                item["rule_escalated_correctly"] = rule_escalated_correctly(item["answerable"], item["escalate"])
        except Exception as exc:
            item.update({
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "timing": {"total_s": round(time.perf_counter() - t0, 3)},
                "executed_at": now_iso(),
                "rule_escalated_correctly": None,
            })
        return item

    # ------------------------------------------------------------ guardado
    # Se fusiona solo lo calculado aquí sobre la versión en disco, para no pisar
    # revisiones manuales que el usuario guarde desde la web mientras tanto.
    def _persist_item(self, run, index: int, only=None, exclude=()):
        item = run["items"][index]
        keys = only or [k for k in item if k not in exclude]

        def mutate(disk_run):
            disk_run["items"][index].update({k: item[k] for k in keys})
        fresh = self.store.update(run["run_id"], mutate)
        run["items"][index]["manual"] = fresh["items"][index].get("manual")

    def _persist_status(self, run):
        def mutate(disk_run):
            disk_run["status"] = run["status"]
            if "failure" in run:
                disk_run["failure"] = run["failure"]
        self.store.update(run["run_id"], mutate)

    # ------------------------------------------------------ ejecución completa
    def execute(self, label: str = "", judge=None, progress: ProgressFn | None = None,
                should_stop: Callable[[], bool] | None = None, questions=None) -> dict[str, Any]:
        questions = questions or load_questions()
        run = self.store.create_run(questions, self.run_config(getattr(judge, "model", None)), label=label)
        total = len(run["items"])
        emit = progress or (lambda _p: None)
        try:
            for i, item in enumerate(run["items"]):
                if should_stop and should_stop():
                    run["status"] = "interrupted"
                    break
                emit({"phase": "execute", "done": i, "total": total, "current": item["question"], "run_id": run["run_id"]})
                self.execute_item(item)
                self._persist_item(run, i, exclude=("manual",))
                emit({"phase": "execute", "done": i + 1, "total": total, "current": item["question"], "run_id": run["run_id"],
                      "last_status": item["status"]})
                if i < total - 1 and self.delay_s:
                    time.sleep(self.delay_s)
            else:
                run["status"] = "completed"
            self._persist_status(run)
            if judge is not None and run["status"] == "completed":
                self.judge_items(run, judge, progress=progress, should_stop=should_stop)
        except Exception as exc:
            run["status"] = "failed"
            run["failure"] = f"{type(exc).__name__}: {exc}"
            self._persist_status(run)
            raise
        return run

    def judge_items(self, run: dict[str, Any], judge, only_pending: bool = True,
                    progress: ProgressFn | None = None, should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
        """Aplica el evaluador Gemini a los ítems ejecutados (secuencialmente)."""
        emit = progress or (lambda _p: None)
        targets = [it for it in run["items"] if it.get("status") == "ok"
                   and (not only_pending or (it.get("auto") or {}).get("status") != "done")]
        run.setdefault("config", {})["judge_model"] = judge.model
        self.store.update(run["run_id"], lambda r: r.setdefault("config", {}).update({"judge_model": judge.model}))
        for i, item in enumerate(targets):
            if should_stop and should_stop():
                break
            emit({"phase": "judge", "done": i, "total": len(targets), "current": item["question"], "run_id": run["run_id"]})
            item["auto"] = judge.evaluate(item)
            self._persist_item(run, run["items"].index(item), only=("auto",))
            emit({"phase": "judge", "done": i + 1, "total": len(targets), "current": item["question"], "run_id": run["run_id"],
                  "last_status": item["auto"]["status"]})
            if i < len(targets) - 1 and self.delay_s:
                time.sleep(self.delay_s)
        return run
