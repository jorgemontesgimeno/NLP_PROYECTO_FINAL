
# ============================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ============================================================

from pathlib import Path
import re
import numpy as np

# TF-IDF: transforma los textos en vectores numéricos
from sklearn.feature_extraction.text import TfidfVectorizer

# Calcula la similitud entre vectores mediante similitud coseno
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 2. LECTURA DE DOCUMENTOS
# ============================================================

def read_document(path):
    """
    Lee el contenido de un documento dependiendo de su formato.
    Permite trabajar con archivos TXT, PDF y DOCX.
    """

    # Si el archivo es TXT, lee directamente su contenido
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")

    # Si es PDF, extrae el texto de todas sus páginas
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(
            p.extract_text() or ""
            for p in PdfReader(str(path)).pages
        )

    # Si es DOCX, extrae el texto de todos sus párrafos
    if path.suffix.lower() == ".docx":
        from docx import Document
        return "\n".join(
            p.text
            for p in Document(str(path)).paragraphs
        )

    # Si el formato no está soportado, devuelve texto vacío
    return ""


# ============================================================
# 3. CARGA Y DIVISIÓN DE DOCUMENTOS EN CHUNKS
# ============================================================

def load_and_chunk_documents(folder, chunk_size=900, overlap=150):
    """
    Carga los documentos de una carpeta y divide su contenido
    en fragmentos más pequeños llamados chunks.

    chunk_size: número máximo aproximado de caracteres por chunk.
    overlap: número de caracteres compartidos entre chunks consecutivos.
    """

    chunks = []

    # Recorre todos los archivos de la carpeta y sus subcarpetas
    for path in Path(folder).glob("**/*"):

        # Comprueba que sea un archivo y que tenga un formato permitido
        if path.is_file() and path.suffix.lower() in (".txt", ".pdf", ".docx"):

            # Lee el documento y normaliza los espacios y saltos de línea
            text = re.sub(r"\s+", " ", read_document(path)).strip()

            # Calcula el desplazamiento entre chunks teniendo en cuenta
            # el solapamiento para no perder información entre fragmentos
            step = max(1, chunk_size - overlap)

            # Divide el texto en fragmentos consecutivos
            for start in range(0, len(text), step):

                # Extrae el fragmento correspondiente
                part = text[start:start + chunk_size].strip()

                # Guarda el chunk junto con el nombre de su documento original
                if part:
                    chunks.append({
                        "text": part,
                        "source": path.name
                    })

    # Si no se encuentra ningún documento legible, genera un error
    if not chunks:
        raise ValueError(f"No hay documentos legibles en {folder}")

    # Devuelve todos los fragmentos generados
    return chunks


# ============================================================
# 4. RECUPERACIÓN DE INFORMACIÓN (DOCUMENT RETRIEVER)
# ============================================================

class DocumentRetriever:

    def fit(self, chunks):
        """
        Entrena el sistema de recuperación utilizando los chunks.
        Transforma los documentos en representaciones numéricas TF-IDF.
        """

        # Almacena los fragmentos de texto
        self.chunks = chunks

        # Inicializa TF-IDF utilizando unigramas y bigramas
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))

        # Convierte los textos en una matriz de vectores TF-IDF
        self.matrix = self.vectorizer.fit_transform(
            [c["text"] for c in chunks]
        )

        # Devuelve el propio objeto para permitir encadenar métodos
        return self

    def retrieve(self, query, top_k=4, min_score=.05):
        """
        Busca los chunks más similares a una consulta del usuario.

        top_k: número máximo de resultados que queremos recuperar.
        min_score: puntuación mínima de similitud para aceptar un resultado.
        """

        # Transforma la consulta del usuario utilizando el TF-IDF aprendido
        query_vector = self.vectorizer.transform([query])

        # Calcula la similitud coseno entre la consulta y todos los chunks
        scores = cosine_similarity(
            query_vector,
            self.matrix
        ).ravel()

        # Ordena los resultados de mayor a menor similitud
        # y devuelve únicamente los que superan la puntuación mínima
        return [
            {
                **self.chunks[i],
                "similarity": float(scores[i])
            }
            for i in np.argsort(scores)[::-1][:top_k]
            if scores[i] >= min_score
        ]


# ============================================================
# 5. GENERACIÓN DE RESPUESTAS CON UN LLM
# ============================================================

def generate_answer(question, chunks, model="gpt-4o-mini"):
    """
    Genera una respuesta utilizando un modelo de lenguaje (LLM).
    Utiliza los chunks recuperados como contexto para responder
    exclusivamente con información de la documentación.
    """

    # Si no se han recuperado fragmentos, no se genera una respuesta.
    # Se recomienda derivar la consulta a un agente humano.
    if not chunks:
        return {
            "answer": "No hay información suficiente en la documentación. Derivar a un agente.",
            "sources": [],
            "escalate": True
        }

    # Construye el contexto uniendo los chunks recuperados
    # e incluyendo el nombre del documento de procedencia
    context = "\n\n".join(
        f"[{c['source']}] {c['text']}"
        for c in chunks
    )

    try:
        # Importa el cliente de OpenAI
        from openai import OpenAI

        # Envía la pregunta y el contexto al modelo de lenguaje
        response = OpenAI().chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Responde en español usando exclusivamente el contexto. "
                        "No inventes. Si falta información, dilo y recomienda derivar. "
                        "Cita los nombres de las fuentes."
                    )
                },
                {
                    "role": "user",
                    "content": f"Pregunta: {question}\n\nContexto:\n{context}"
                }
            ]
        )

        # Extrae el texto de la respuesta generada por el modelo
        answer = response.choices[0].message.content or ""

        # Devuelve la respuesta, los documentos utilizados
        # y un indicador de si es necesario derivar la consulta
        return {
            "answer": answer,
            "sources": sorted(set(c["source"] for c in chunks)),
            "escalate": False
        }

    except Exception as e:

        # Si ocurre algún error durante la generación,
        # devuelve el contexto para revisión humana y activa la derivación
        return {
            "answer": f"Contexto recuperado para revisión humana. No se generó respuesta automática ({type(e).__name__}).",
            "sources": sorted(set(c["source"] for c in chunks)),
            "escalate": True
        }
