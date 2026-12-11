"""Clasificador DistilBERT del notebook 2 para la web.

``src/classification.py`` (``TicketClassifier``) solo carga modelos de scikit-learn.
DistilBERT se guardó como carpeta de Hugging Face (``models/classification/distilbert``),
así que este adaptador lo carga y expone el mismo ``predict(text)`` que
``TicketClassifier``, devolviendo ``intent``, ``category``, ``department`` y ``confidence``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocessing import clean_text


def _load_mapping(mapping_path: str | Path | None) -> dict[str, Any]:
    if mapping_path and Path(mapping_path).exists():
        return json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    return {}


def _result(intent: str, confidence: float | None, mapping: dict[str, Any]) -> dict[str, Any]:
    info = mapping.get(intent, {})
    return {"intent": intent, "category": info.get("category"), "department": info.get("department"),
            "confidence": confidence}


class DistilBertTicketClassifier:
    """DistilBERT ajustado en el notebook 2 (``distilbert-base-uncased``, ``max_length=128``)."""

    def __init__(self, model_dir: str | Path, mapping_path: str | Path | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.mapping = _load_mapping(mapping_path)

    def predict(self, text: str) -> dict[str, Any]:
        text = clean_text(text)
        if not text:
            raise ValueError("El mensaje está vacío.")
        inputs = self.tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        idx = int(probs.argmax())
        return _result(self.id2label[idx], float(probs[idx]), self.mapping)
