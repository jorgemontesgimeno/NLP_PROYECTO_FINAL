"""Configuración de la aplicación web: rutas y variables de entorno.

Variables opcionales (en el entorno o en ``.env``):

- ``APP_HOST`` / ``APP_PORT``: dirección del servidor (por defecto 127.0.0.1:8000).
- ``TICKET_INDEX_PATH``: índice de búsqueda semántica de tickets (embeddings, notebook 3).
- ``DOCUMENTS_DIR``: carpeta de la base documental del RAG.
"""
from __future__ import annotations

import os

from app.bootstrap import ROOT, ensure_project_root

ensure_project_root()

HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("APP_PORT", "8000"))

MODELS_DIR = ROOT / "models" / "classification"
RESULTS_DIR = ROOT / "results" / "classification"

# Clasificador de la web. Decisión del proyecto: DistilBERT, un Transformer que entiende
# el contexto de la frase completa y el que mejor resuelve las intenciones parecidas
# entre sí (por ejemplo, track_order frente a track_delivery). "results_name" enlaza
# con su fila de results/classification/classification_test_comparison.csv.
CLASSIFIER = {"label": "DistilBERT (Transformer)", "path": MODELS_DIR / "distilbert", "results_name": "DistilBERT"}
TOP_K_TICKETS = 3

TICKET_INDEX = os.getenv("TICKET_INDEX_PATH", str(ROOT / "knowledge_base" / "ticket_search_embeddings.joblib"))
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", str(ROOT / "knowledge_base" / "documents"))

# Mapeo intención -> {category, department} en el formato que espera TicketClassifier.
# Se genera a partir de los resultados del notebook 2 (no se modifica ningún original).
DEPARTMENT_MAPPING_CSV = RESULTS_DIR / "intent_category_department_mapping.csv"
CLASSIFICATION_RESULTS_CSV = RESULTS_DIR / "classification_test_comparison.csv"
GENERATED_DIR = ROOT / "app" / "generated"
INTENT_MAPPING_JSON = GENERATED_DIR / "intent_mapping.json"

STATIC_DIR = ROOT / "app" / "static"
