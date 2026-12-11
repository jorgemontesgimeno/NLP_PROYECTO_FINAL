
# ============================================================
# 1. IMPORTACIÓN DE LIBRERÍAS Y CONFIGURACIÓN
# ============================================================

from pathlib import Path
import re
import os

import numpy as np
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Modelo Gemini gratuito
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Detectar raíz del proyecto
ROOT = Path.cwd()

if ROOT.name == "notebooks":
    ROOT = ROOT.parent

# Cargar variables de entorno
ENV_PATH = ROOT / ".env"
load_dotenv(ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

print("Raíz del proyecto:", ROOT)
print("Archivo .env encontrado:", ENV_PATH.exists())
print("API Key cargada:", bool(GEMINI_API_KEY))
print("Modelo Gemini:", GEMINI_MODEL)


# ============================================================
# 2. CARGA Y DIVISIÓN DE DOCUMENTOS EN CHUNKS
# ============================================================

# Lee los documentos .txt de la base de conocimiento y los divide en
# fragmentos de chunk_size caracteres que se solapan overlap caracteres.

def load_and_chunk_documents(
    folder,
    chunk_size=900,
    overlap=150
):

    if overlap >= chunk_size or overlap < 0:
        raise ValueError(
            "El overlap debe ser >= 0 y menor que chunk_size."
        )

    chunks = []
    step = chunk_size - overlap

    for path in sorted(Path(folder).glob("**/*.txt")):

        text = re.sub(
            r"\s+",
            " ",
            path.read_text(encoding="utf-8", errors="ignore")
        ).strip()

        for start in range(0, len(text), step):

            part = text[start:start + chunk_size].strip()

            if part:
                chunks.append({
                    "text": part,
                    "source": path.name
                })

    if not chunks:
        raise ValueError(
            f"No hay documentos .txt en {folder}"
        )

    return chunks


# ============================================================
# 3. RECUPERACIÓN DE INFORMACIÓN (DOCUMENT RETRIEVER)
# ============================================================

class DocumentRetriever:

    def __init__(
        self,
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    ):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, chunks):
        """
        Genera embeddings de todos los fragmentos
        de la base documental.
        """

        self.chunks = chunks

        self.matrix = self.model.encode(
            [chunk["text"] for chunk in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return self

    def retrieve(
        self,
        query,
        top_k=4,
        min_score=0.30
    ):
        """
        Recupera los fragmentos más relevantes
        mediante similitud coseno entre embeddings.
        """

        # Convertir la pregunta en embedding
        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Calcular similitud coseno
        scores = cosine_similarity(
            query_vector,
            self.matrix
        ).ravel()

        # Ordenar de mayor a menor similitud y quedarse con los que superan el umbral
        results = []

        for i in np.argsort(scores)[::-1]:

            if scores[i] < min_score:
                break

            results.append({
                **self.chunks[i],
                "similarity": float(scores[i])
            })

            if len(results) >= top_k:
                break

        return results


# ============================================================
# 4. GENERACIÓN DE RESPUESTAS CON GEMINI
# ============================================================

def generate_answer(question, chunks):

    if not chunks:
        return {
            "answer": "No hay información suficiente. Derivar a un agente humano.",
            "sources": [],
            "escalate": True
        }

    if not GEMINI_API_KEY:
        raise ValueError("No se ha encontrado GEMINI_API_KEY.")

    context = "\n\n".join(
        f"[{chunk['source']}] {chunk['text']}"
        for chunk in chunks
    )

    sources = sorted(set(chunk["source"] for chunk in chunks))

    prompt = f"""
    Eres un asistente de atención al cliente.

    Responde exclusivamente utilizando el contexto proporcionado.

    Instrucciones:
    - Responde siempre en español.
    - No inventes información.
    - Si no encuentras la respuesta, escribe NO_ENCONTRADO.
    - Cita los documentos utilizados.
    - Sé claro y conciso.

    CONTEXTO:
    {context}

    PREGUNTA:
    {question}
    """

    client = genai.Client(api_key=GEMINI_API_KEY)

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0}
        )

        answer = (response.text or "").strip()

        escalate = (
            not answer or "NO_ENCONTRADO" in answer.upper()
        )

        if escalate:
            answer = (
                "No hay información suficiente en la documentación. "
                "Derivar a un agente humano."
            )

        return {
            "answer": answer,
            "sources": sources,
            "escalate": escalate
        }

    except Exception as e:
        print("ERROR REAL:", repr(e))

        return {
            "answer": f"Error al generar respuesta: {type(e).__name__}: {e}",
            "sources": sources,
            "escalate": True
        }
