# Sistema Inteligente de Atención al Cliente — E-commerce

Proyecto de NLP que analiza los mensajes de los clientes de una tienda online:

1. **Clasifica la intención** (46 intenciones del dataset Bitext) y asigna categoría y departamento.
2. **Recupera tickets similares** mediante búsqueda semántica con embeddings.
3. **Genera una respuesta** con un sistema RAG sobre la documentación de la tienda y Google Gemini, y deriva a un agente humano cuando no hay información suficiente.

Incluye una **web de pruebas** para ordenador: escribes una frase y obtienes su categoría (con DistilBERT), los 3 tickets más parecidos y la respuesta del LLM mediante RAG.

## Inicio rápido

```text
conda activate nlp_env
python -m app.server
```

Abre http://127.0.0.1:8000. Necesitas `GEMINI_API_KEY` en el archivo `.env` de la raíz.

## Orden de ejecución

Los notebooks se ejecutan en orden (01 → 04); cada uno genera lo que usa el siguiente. El Notebook 4 prepara la base de conocimiento a partir de `knowledge_base/fuentes_velora/`, prueba el RAG y evalúa las 10 preguntas con Gemini.

## Estructura

| Carpeta | Contenido |
|---|---|
| `notebooks/` | 01 análisis de datos · 02 clasificación · 03 búsqueda semántica · 04 RAG: preparación de la base de conocimiento, sistema RAG y evaluación de las 10 preguntas |
| `src/` | Implementación: `TicketClassifier`, `TicketSearch`, `DocumentRetriever`, `generate_answer` |
| `data/` | Particiones del dataset (notebook 1) |
| `models/` | Modelos de clasificación entrenados (notebook 2) |
| `knowledge_base/` | Índices de tickets (notebook 3), fuentes HTML/PDF de Velora y documentos `.txt` del RAG (notebook 4) |
| `results/` | `classification/`: métricas de los clasificadores (notebook 2) · `rag/`: evaluación del RAG (notebook 4) |
| `app/` | Web de pruebas (Tornado + página estática) y `CustomerSupportPipeline` (`app/pipeline.py`), que une clasificación, búsqueda de tickets y RAG |
