from pathlib import Path
import json, joblib
from src.preprocessing import clean_text

# Clasificador de tickets de soporte técnico

class TicketClassifier:

    # Inicializa el clasificador con un modelo y un mapeo opcional de intenciones a categorías y departamentos.

    def __init__(self, model_path, mapping_path=None):
        self.model = joblib.load(model_path)
        self.mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8")) if mapping_path and Path(mapping_path).exists() else {}

    # Predice la intención, categoría y departamento de un mensaje de ticket de soporte técnico.

    def predict(self, text):

        text = clean_text(text)
        if not text: raise ValueError("El mensaje está vacío.")
        intent = str(self.model.predict([text])[0])
        confidence = None
        if hasattr(self.model, "predict_proba"): confidence = float(max(self.model.predict_proba([text])[0]))
        info = self.mapping.get(intent, {})
        return {"intent":intent, "category":info.get("category"), "department":info.get("department"), "confidence":confidence}
