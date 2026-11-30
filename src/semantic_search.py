from pathlib import Path
import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text

class TicketSearch:

    # Inicializa el buscador, seleccionando el método de búsqueda y preparando las variables necesarias.

    def __init__(self, method="tfidf", model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        if method not in ("tfidf","embeddings"): raise ValueError("method: tfidf o embeddings")
        self.method, self.model_name, self.df, self.matrix, self.vectorizer, self.encoder = method, model_name, None, None, None, None


    # Prepara los textos de entrenamiento y genera su representación numérica mediante TF-IDF o embeddings semánticos.

    def fit(self, train_df):
        self.df = train_df.reset_index(drop=True).copy()
        self.df["text"] = self.df["text"].map(clean_text)
        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform(self.df.text)
        else:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_name)
            self.matrix = self.encoder.encode(self.df.text.tolist(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        return self


    # Busca los textos más similares a una consulta, calcula su similitud y devuelve los top_k resultados, con opción de filtrar por intención.
    
    def search(self, query, top_k=3, intent=None):
        if self.matrix is None: raise RuntimeError("Ejecuta fit() o load().")
        if self.method == "tfidf": scores = cosine_similarity(self.vectorizer.transform([clean_text(query)]), self.matrix).ravel()
        else: scores = self.matrix @ self.encoder.encode([clean_text(query)], normalize_embeddings=True, convert_to_numpy=True)[0]
        out = self.df.copy()
        out["similarity"] = scores
        if intent:
            subset = out[out.intent == intent]
            if not subset.empty: out = subset
        cols = [c for c in ["text","intent","category","response","similarity"] if c in out.columns]
        return out.sort_values("similarity", ascending=False).head(top_k)[cols].to_dict("records")


    # Guarda el buscador entrenado en un archivo, incluyendo los datos, la matriz y el vectorizador.
    
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"method":self.method,"model_name":self.model_name,"df":self.df,"matrix":self.matrix,"vectorizer":self.vectorizer}, path)
    @classmethod


    # Carga un buscador previamente guardado y restaura sus componentes para poder realizar búsquedas.

    def load(cls, path):
        obj = joblib.load(path); instance = cls(obj["method"], obj["model_name"])
        for key in ("df","matrix","vectorizer"): setattr(instance,key,obj[key])
        if instance.method == "embeddings":
            from sentence_transformers import SentenceTransformer
            instance.encoder = SentenceTransformer(instance.model_name)
        return instance
