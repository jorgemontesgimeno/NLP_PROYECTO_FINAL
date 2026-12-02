"""Capa de servicio: carga única de los modelos y ejecución del pipeline real.

``SupportService`` carga en un hilo en segundo plano (la web arranca al instante y
muestra el estado de carga):

- ``TicketSearch.load`` del índice de embeddings de tickets (``src/semantic_search.py``).
- ``load_and_chunk_documents`` + ``DocumentRetriever.fit`` (``src/rag.py``).
- **El clasificador con mayor Macro-F1 en test** de los cuatro del notebook 2
  (``best_classifier_key``; con los resultados actuales, DistilBERT). Los modelos de
  scikit-learn se cargarían con ``TicketClassifier`` (``src/classification.py``) y
  BiLSTM/DistilBERT con los adaptadores de ``app/model_adapters.py``.
- Un ``CustomerSupportPipeline`` (``src/pipeline.py``) con ese clasificador, el índice
  de tickets y el retriever.

Dos detalles de implementación, ambos sin modificar ``src/``:

1. ``TicketSearch`` y ``DocumentRetriever`` usan el mismo modelo de Sentence
   Transformers. ``SharedEncoderRetriever`` (subclase de ``DocumentRetriever``)
   reutiliza el codificador ya cargado en vez de cargarlo dos veces (~470 MB).
2. ``CustomerSupportPipeline.run`` devuelve la respuesta del RAG pero no los
   fragmentos recuperados. La subclase registra el resultado de ``retrieve`` en
   ``last_results`` para poder mostrarlos con su similitud, sin duplicar lógica.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from typing import Any

from app import config
from evaluation.bootstrap import gemini_key_configured


def _py(v):
    """Convierte tipos de numpy a tipos nativos para serializar a JSON."""
    try:
        import numpy as np

        if isinstance(v, np.generic):
            return v.item()
    except ImportError:
        pass
    return v


def build_intent_mapping():
    """Genera ``app/generated/intent_mapping.json`` con ``{intent: {category, department}}``.

    Fuente principal: ``results/classification/intent_category_department_mapping.csv``
    (tabla de departamentos del notebook 2). Si no existe, usa ``intent_category`` de
    ``models/classification/label_mapping.json`` (solo categoría).
    """
    mapping: dict[str, dict[str, Any]] = {}
    if config.DEPARTMENT_MAPPING_CSV.exists():
        with open(config.DEPARTMENT_MAPPING_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mapping[row["intent"]] = {"category": row.get("category"), "department": row.get("department")}
    elif config.LABEL_MAPPING_JSON.exists():
        data = json.loads(config.LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
        for intent, cat in data.get("intent_category", {}).items():
            mapping[intent] = {"category": cat, "department": None}
    config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    config.INTENT_MAPPING_JSON.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    return config.INTENT_MAPPING_JSON


def read_classification_results() -> dict[str, dict[str, Any]]:
    """Métricas reales de test guardadas por el notebook 2, indexadas por nombre de modelo."""
    if not config.CLASSIFICATION_RESULTS_CSV.exists():
        return {}
    out = {}
    with open(config.CLASSIFICATION_RESULTS_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["modelo"]] = {k: (float(v) if v not in ("", None) else None) for k, v in row.items() if k != "modelo"}
    return out


def best_classifier_key() -> tuple[str, str]:
    """Devuelve (clave, motivo) del clasificador con mayor Macro-F1 en test."""
    results = read_classification_results()
    scored = [(results[spec["results_name"]]["macro_f1"], key) for key, spec in config.CLASSIFIERS.items()
              if results.get(spec["results_name"], {}).get("macro_f1") is not None]
    if not scored:
        return config.FALLBACK_CLASSIFIER, "CSV de resultados no disponible: se usa el modelo por defecto."
    f1, key = max(scored)
    return key, f"Mayor Macro-F1 en test ({f1:.4f}) según results/classification/classification_test_comparison.csv"


class SupportService:
    def __init__(self):
        self.state = "idle"        # idle | loading | ready | error
        self.error: str | None = None
        self.progress = ""
        self.load_seconds: float | None = None
        self.lock = threading.RLock()   # serializa la inferencia (torch + registro de chunks)
        self.ticket_search = None
        self.retriever = None
        self.model_key: str | None = None
        self.model_reason = ""
        self.pipeline = None
        self.gemini_model = None
        self.chunks: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- carga
    def start_loading(self):
        if self.state in ("loading", "ready"):
            return
        self.state = "loading"
        threading.Thread(target=self._load, name="model-loader", daemon=True).start()

    def _load_classifier(self, key: str, spec: dict[str, Any], mapping_path):
        from src.classification import TicketClassifier
        from app.model_adapters import BiLSTMTicketClassifier, DistilBertTicketClassifier

        loaders = {"sklearn": TicketClassifier, "bilstm": BiLSTMTicketClassifier, "distilbert": DistilBertTicketClassifier}
        return loaders[spec["kind"]](str(spec["path"]), str(mapping_path))

    def _load(self):
        t0 = time.perf_counter()
        try:
            self.progress = "Importando módulos de src/"
            from src import rag
            from src.pipeline import CustomerSupportPipeline
            from src.semantic_search import TicketSearch

            class SharedEncoderRetriever(rag.DocumentRetriever):
                """``DocumentRetriever`` que reutiliza un codificador ya cargado y recuerda el último resultado."""

                def __init__(self, model=None, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
                    if model is None:
                        super().__init__(model_name)
                    else:
                        self.model_name, self.model = model_name, model
                    self.last_results: list[dict[str, Any]] = []

                def retrieve(self, query, top_k=4, min_score=0.30):
                    self.last_results = super().retrieve(query, top_k=top_k, min_score=min_score)
                    return self.last_results

            self.gemini_model = rag.GEMINI_MODEL

            self.progress = "Cargando índice de tickets (embeddings)"
            self.ticket_search = TicketSearch.load(config.TICKET_INDEX)

            self.progress = "Indexando la base documental"
            self.chunks = rag.load_and_chunk_documents(config.DOCUMENTS_DIR, chunk_size=900, overlap=150)
            encoder = getattr(self.ticket_search, "encoder", None)
            same_model = encoder is not None and self.ticket_search.model_name.split("/")[-1] == "paraphrase-multilingual-MiniLM-L12-v2"
            self.retriever = SharedEncoderRetriever(encoder if same_model else None).fit(self.chunks)

            mapping_path = build_intent_mapping()
            self.model_key, self.model_reason = best_classifier_key()
            spec = config.CLASSIFIERS[self.model_key]
            self.progress = f"Cargando clasificador: {spec['label']}"
            clf = self._load_classifier(self.model_key, spec, mapping_path)
            self.pipeline = CustomerSupportPipeline(clf, self.ticket_search, self.retriever)
            self.state, self.progress = "ready", "Listo"
        except Exception as exc:  # se muestra en la web en vez de tumbar el servidor
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self.load_seconds = round(time.perf_counter() - t0, 1)

    # --------------------------------------------------------------- estado
    def status(self) -> dict[str, Any]:
        results = read_classification_results()
        ts = self.ticket_search
        return {
            "state": self.state,
            "error": self.error,
            "progress": self.progress,
            "load_seconds": self.load_seconds,
            "gemini_key_configured": gemini_key_configured(),
            "gemini_model": self.gemini_model,
            "model": None if self.model_key is None else {
                "key": self.model_key, "label": config.CLASSIFIERS[self.model_key]["label"], "reason": self.model_reason,
                "test_metrics": results.get(config.CLASSIFIERS[self.model_key]["results_name"]),
            },
            "n_tickets": int(len(ts.df)) if ts is not None and ts.df is not None else None,
            "n_documents": len({c["source"] for c in self.chunks}),
            "n_chunks": len(self.chunks),
            "top_k": config.TOP_K_TICKETS,
        }

    # ------------------------------------------------------------- análisis
    def analyze(self, message: str) -> dict[str, Any]:
        """Ejecuta ``CustomerSupportPipeline.run`` (clasificación + top-3 tickets + RAG con Gemini)."""
        if self.state != "ready":
            raise RuntimeError(self.error or "Los modelos todavía se están cargando.")
        with self.lock:
            self.retriever.last_results = []
            t0 = time.perf_counter()
            result = self.pipeline.run(message, top_k=config.TOP_K_TICKETS)
            elapsed = time.perf_counter() - t0
            chunks = list(self.retriever.last_results)
        rag = result.get("rag")
        return {
            "message": message,
            "model": config.CLASSIFIERS[self.model_key]["label"],
            "prediction": {k: _py(v) for k, v in result["prediction"].items()},
            "similar_tickets": [{k: _py(v) for k, v in t.items()} for t in result["similar_tickets"]],
            "rag": rag,
            "rag_error": bool(rag and str(rag.get("answer", "")).startswith("Error al generar respuesta")),
            "retrieved_chunks": [{"source": c["source"], "text": c["text"], "similarity": float(c["similarity"])} for c in chunks],
            "elapsed_s": round(elapsed, 3),
        }
