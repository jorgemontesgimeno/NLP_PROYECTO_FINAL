"""Configuración de la aplicación web: rutas y variables de entorno.

Variables opcionales (en el entorno o en ``.env``):

- ``APP_HOST`` / ``APP_PORT``: dirección del servidor (por defecto 127.0.0.1:8000).
- ``TICKET_INDEX_PATH``: índice de búsqueda semántica de tickets (embeddings, notebook 3).
- ``DOCUMENTS_DIR``: carpeta de la base documental del RAG.
"""
from __future__ import annotations

import os

from evaluation.bootstrap import ROOT, ensure_project_root

ensure_project_root()

HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("APP_PORT", "8000"))

MODELS_DIR = ROOT / "models" / "classification"
RESULTS_DIR = ROOT / "results" / "classification"

# Los cuatro clasificadores entrenados en el notebook 2. La web usa solo UNO: el de
# mayor Macro-F1 en test según results/classification/classification_test_comparison.csv
# (DistilBERT). Si el CSV no existe se usa FALLBACK_CLASSIFIER.
# - "sklearn": Pipeline TF-IDF + clasificador -> se carga con TicketClassifier (src/).
# - "bilstm" / "distilbert": se cargan con los adaptadores de app/model_adapters.py.
# "results_name" enlaza con la fila de results/classification/classification_test_comparison.csv.
CLASSIFIERS = {
    "logreg": {"label": "TF-IDF + Regresión Logística", "kind": "sklearn",
               "path": MODELS_DIR / "logistic_regression_final.joblib", "results_name": "Logistic Regression"},
    "svm": {"label": "TF-IDF + Linear SVM", "kind": "sklearn",
            "path": MODELS_DIR / "selected_classical_model.joblib", "results_name": "Linear SVM"},
    "bilstm": {"label": "BiLSTM (PyTorch)", "kind": "bilstm",
               "path": MODELS_DIR, "results_name": "BiLSTM"},
    "distilbert": {"label": "DistilBERT (Transformer)", "kind": "distilbert",
                   "path": MODELS_DIR / "distilbert", "results_name": "DistilBERT"},
}
FALLBACK_CLASSIFIER = "distilbert"
TOP_K_TICKETS = 3

TICKET_INDEX = os.getenv("TICKET_INDEX_PATH", str(ROOT / "knowledge_base" / "ticket_search_embeddings.joblib"))
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", str(ROOT / "knowledge_base" / "documents"))

# Mapeo intención -> {category, department} en el formato que espera TicketClassifier.
# Se genera a partir de los resultados del notebook 2 (no se modifica ningún original).
DEPARTMENT_MAPPING_CSV = RESULTS_DIR / "intent_category_department_mapping.csv"
LABEL_MAPPING_JSON = MODELS_DIR / "label_mapping.json"
CLASSIFICATION_RESULTS_CSV = RESULTS_DIR / "classification_test_comparison.csv"
GENERATED_DIR = ROOT / "app" / "generated"
INTENT_MAPPING_JSON = GENERATED_DIR / "intent_mapping.json"

STATIC_DIR = ROOT / "app" / "static"
