"""Módulo de evaluación del sistema RAG.

Contiene:
- ``questions.json``: preguntas de evaluación editables.
- ``storage``: persistencia de ejecuciones (un JSON por ejecución en ``results/``).
- ``runner``: ejecución secuencial de las preguntas sobre el RAG real de ``src/rag.py``.
- ``evaluator``: evaluador automático con Gemini (LLM-as-a-judge) y salida JSON validada.
- ``metrics``: resolución de puntuaciones (manual > IA > regla) y agregados.
- ``export``: exportación a CSV y PDF.
- ``cli``: interfaz de línea de comandos.
"""
