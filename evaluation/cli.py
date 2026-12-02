"""Interfaz de línea de comandos de la evaluación del RAG.

Ejemplos (desde la raíz del proyecto, con el entorno ``nlp_env``)::

    python -m evaluation.cli run                 # ejecuta las 10 preguntas
    python -m evaluation.cli run --judge         # ... y las evalúa con Gemini
    python -m evaluation.cli list                # lista las ejecuciones guardadas
    python -m evaluation.cli judge <run_id>      # evalúa con IA una ejecución existente
    python -m evaluation.cli export <run_id>     # exporta CSV y PDF
"""
from __future__ import annotations

import argparse
import json

from evaluation.bootstrap import ensure_project_root


def _progress(p):
    status = f" -> {p['last_status']}" if "last_status" in p else ""
    print(f"[{p['phase']}] {p['done']}/{p['total']}  {p['current']}{status}", flush=True)


def main(argv=None):
    ensure_project_root()
    from evaluation.export import export_csv, export_pdf
    from evaluation.metrics import summarize
    from evaluation.storage import RunStore

    parser = argparse.ArgumentParser(description="Evaluación del sistema RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Ejecuta las preguntas de evaluation/questions.json")
    p_run.add_argument("--judge", action="store_true", help="Evaluar después con Gemini")
    p_run.add_argument("--label", default="", help="Etiqueta descriptiva de la ejecución")
    sub.add_parser("list", help="Lista las ejecuciones guardadas")
    p_j = sub.add_parser("judge", help="Evalúa con Gemini una ejecución existente")
    p_j.add_argument("run_id"); p_j.add_argument("--all", action="store_true", help="Re-evaluar también las ya evaluadas")
    p_e = sub.add_parser("export", help="Exporta una ejecución a CSV y PDF")
    p_e.add_argument("run_id")
    p_s = sub.add_parser("summary", help="Muestra las métricas de una ejecución")
    p_s.add_argument("run_id")
    args = parser.parse_args(argv)
    store = RunStore()

    if args.cmd == "list":
        for run in store.list_runs():
            s = summarize(run)
            print(f"{run['run_id']}  {run['status']:<11} preguntas={s['n_executed']}/{s['n_questions']} "
                  f"errores={s['n_errors']} IA={s['n_auto_evaluated']} manual={s['n_manual_reviewed']}  {run.get('label','')}")
        return
    if args.cmd == "summary":
        s = summarize(store.load(args.run_id)); s.pop("per_question")
        print(json.dumps(s, ensure_ascii=False, indent=2)); return
    if args.cmd == "export":
        run = store.load(args.run_id)
        print("CSV:", export_csv(run)); print("PDF:", export_pdf(run)); return

    from evaluation.evaluator import GeminiJudge
    from evaluation.runner import RagEvaluationRunner, build_default_retriever

    if args.cmd == "judge":
        judge = GeminiJudge()
        runner = RagEvaluationRunner(retriever=None, store=store, generate_fn=lambda *a: None)
        run = runner.judge_items(store.load(args.run_id), judge, only_pending=not args.all, progress=_progress)
    else:
        judge = GeminiJudge() if args.judge else None
        runner = RagEvaluationRunner(build_default_retriever(), store=store)
        run = runner.execute(label=args.label, judge=judge, progress=_progress)
    s = summarize(store.load(run["run_id"]))
    print(f"\nEjecución {run['run_id']} guardada en evaluation/results/run_{run['run_id']}.json")
    print("Medias:", s["means"], "| Escalaciones correctas:", s["escalation"])


if __name__ == "__main__":
    main()
