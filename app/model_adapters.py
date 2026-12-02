"""Adaptadores de inferencia para los modelos de deep learning del notebook 2.

``src/classification.py`` (``TicketClassifier``) solo sabe cargar los modelos de
scikit-learn (Regresión Logística y Linear SVM). Los otros dos modelos entrenados
en el notebook 2 se guardaron en otros formatos:

- **BiLSTM:** pesos de PyTorch (``bilstm.pt``) + ``bilstm_config.json``,
  ``bilstm_vocab.json`` y ``bilstm_labels.json``. La clase de la red solo existe
  dentro del notebook, por lo que aquí se reproduce **idéntica** (mismas capas y
  nombres de parámetros) para poder cargar el ``state_dict``.
- **DistilBERT:** carpeta de Hugging Face (``models/classification/distilbert``).

Ambos adaptadores exponen el mismo método ``predict(text)`` que ``TicketClassifier``
y devuelven el mismo diccionario (``intent``, ``category``, ``department``,
``confidence``). Gracias a ello se pueden pasar directamente a
``CustomerSupportPipeline`` sin modificar ``src/``.
"""
from __future__ import annotations

import json
import re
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


class BiLSTMTicketClassifier:
    """Embedding + BiLSTM + Dropout + Linear, igual que ``BiLSTMClassifier`` del notebook 2."""

    PAD_TOKEN, UNK_TOKEN, MAX_LEN = "<PAD>", "<UNK>", 80  # valores del notebook 2

    def __init__(self, model_dir: str | Path, mapping_path: str | Path | None = None):
        import torch
        from torch import nn

        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "bilstm_config.json").read_text(encoding="utf-8"))
        self.vocab = json.loads((model_dir / "bilstm_vocab.json").read_text(encoding="utf-8"))
        labels = json.loads((model_dir / "bilstm_labels.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in labels["id2label"].items()}
        self.mapping = _load_mapping(mapping_path)

        class BiLSTMClassifier(nn.Module):
            def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, dropout):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
                self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True, num_layers=1)
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim * 2, num_classes)

            def forward(self, x):
                _, (hidden, _) = self.lstm(self.embedding(x))
                return self.fc(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))

        self.torch = torch
        self.model = BiLSTMClassifier(len(self.vocab), cfg["embedding_dim"], cfg["hidden_dim"],
                                      len(self.id2label), cfg["dropout"])
        self.model.load_state_dict(torch.load(model_dir / "bilstm.pt", map_location="cpu"))
        self.model.eval()

    def _encode(self, text: str) -> list[int]:
        # Misma tokenización que tokenize_simple() + encode_text() del notebook 2.
        tokens = re.findall(r"\b\w+\b", str(text).lower())
        unk = self.vocab[self.UNK_TOKEN]
        ids = [self.vocab.get(t, unk) for t in tokens[: self.MAX_LEN]]
        return ids + [self.vocab[self.PAD_TOKEN]] * (self.MAX_LEN - len(ids))

    def predict(self, text: str) -> dict[str, Any]:
        text = clean_text(text)
        if not text:
            raise ValueError("El mensaje está vacío.")
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor([self._encode(text)], dtype=self.torch.long))
            probs = self.torch.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        return _result(self.id2label[idx], float(probs[idx]), self.mapping)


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
