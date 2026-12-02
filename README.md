# Sistema Inteligente de Atención al Cliente — E-commerce

Proyecto de NLP que analiza los mensajes de los clientes de una tienda online:

1. **Clasifica la intención** (46 intenciones del dataset Bitext) y asigna categoría y departamento.
2. **Recupera tickets similares** mediante búsqueda semántica con embeddings.
3. **Genera una respuesta** con un sistema RAG sobre la documentación de la tienda y Google Gemini, y deriva a un agente humano cuando no hay información suficiente.

Incluye una **web de pruebas** para ordenador: escribes una frase y obtienes su categoría (con DistilBERT, el modelo de mayor puntuación), los 3 tickets más parecidos y la respuesta del LLM mediante RAG.

## Inicio rápido

```text
conda activate nlp_env
python -m app.server
```

Abre http://127.0.0.1:8000. Necesitas `GEMINI_API_KEY` en el archivo `.env` de la raíz.

Para ejecutar la evaluación del RAG desde la terminal:

```text
python -m evaluation.cli run --judge
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `notebooks/` | 01 análisis de datos · 02 clasificación · 03 búsqueda semántica · 04 RAG |
| `src/` | Implementación: `TicketClassifier`, `TicketSearch`, `DocumentRetriever`, `generate_answer`, `CustomerSupportPipeline` |
| `app/` | Web de pruebas (Tornado + página estática) |
| `evaluation/` | Preguntas, ejecución, evaluador Gemini, métricas, exportación y resultados |
| `docs/` | Documentación de los notebooks y del código |

## Documentación

- [Cómo ejecutar](docs/ejecucion.md)
- [Arquitectura](docs/arquitectura.md)
- Notebooks: [1](docs/notebook_1.md) · [2](docs/notebook_2.md) · [3](docs/notebook_3.md) · [4](docs/notebook_4.md)
- [Explicación del código](docs/explicacion_codigo.md)
