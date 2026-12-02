"""Exportación de ejecuciones a CSV y a un informe PDF.

- CSV: una fila por pregunta con respuesta, fuentes, tiempos, puntuaciones finales
  (y su origen: manual / ia / regla), puntuaciones automáticas, manuales y notas.
- PDF: generado con matplotlib (ya disponible en el entorno, sin dependencias nuevas):
  portada con métricas, gráficos y una ficha por pregunta.

Los archivos se escriben en ``evaluation/results/exports/`` con el ``run_id`` y la
fecha de exportación en el nombre, para no sobrescribir exportaciones anteriores.
"""
from __future__ import annotations

import csv
import io
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import ALL_CRITERIA, resolve_item, summarize
from evaluation.storage import CRITERIA, RESULTS_DIR

EXPORT_DIR = RESULTS_DIR / "exports"
LABELS = {"relevance": "Relevance", "faithfulness": "Faithfulness", "correctness": "Correctness",
          "utility": "Utility", "escalated_correctly": "Escalated correctly"}


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------- CSV
def run_to_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for it in run["items"]:
        res = resolve_item(it)
        auto = it.get("auto") or {}
        scores = auto.get("scores") or {}
        manual = it.get("manual") or {}
        row = {
            "run_id": run["run_id"],
            "id": it["id"],
            "question": it["question"],
            "type": "respondible" if it["answerable"] else "no respondible",
            "status": it.get("status"),
            "error": it.get("error") or "",
            "answer": it.get("answer") or "",
            "sources": "; ".join(it.get("sources") or []),
            "retrieved_chunks": " | ".join(f"{c['source']} ({c['similarity']:.3f})" for c in it.get("retrieved") or []),
            "escalated": it.get("escalate"),
            "time_total_s": (it.get("timing") or {}).get("total_s"),
            "time_retrieval_s": (it.get("timing") or {}).get("retrieval_s"),
            "time_generation_s": (it.get("timing") or {}).get("generation_s"),
        }
        for c in ALL_CRITERIA:
            row[f"final_{c}"] = res[c]["value"]
            row[f"final_{c}_source"] = res[c]["source"] or "pendiente"
        for c in ALL_CRITERIA:
            row[f"ia_{c}"] = (scores.get(c) or {}).get("score") if auto.get("status") == "done" else None
            row[f"ia_{c}_justification"] = (scores.get(c) or {}).get("justification", "") if auto.get("status") == "done" else ""
        row["rule_escalated_correctly"] = it.get("rule_escalated_correctly")
        for c in ALL_CRITERIA:
            row[f"manual_{c}"] = manual.get(c)
        row["ia_status"] = auto.get("status")
        row["ia_unsupported_claims"] = "; ".join(auto.get("unsupported_claims") or [])
        row["ia_incorrect_claims"] = "; ".join(auto.get("incorrect_claims") or [])
        row["notes"] = manual.get("notes") or ""
        rows.append(row)
    return rows


def run_to_csv_text(run: dict[str, Any]) -> str:
    rows = run_to_rows(run)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def export_csv(run: dict[str, Any], directory: Path = EXPORT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"evaluacion_{run['run_id']}_{_stamp()}.csv"
    # utf-8-sig para que Excel muestre bien las tildes
    path.write_text(run_to_csv_text(run), encoding="utf-8-sig")
    return path


# ---------------------------------------------------------------------- PDF
GREEN, GREY, DARK = "#10b981", "#9ca3af", "#111827"


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.fill(p, width) if p.strip() else "" for p in str(text or "").splitlines())


def _text_page(pdf, title: str, blocks: list[tuple[str, str]], plt):
    """Escribe bloques (título, texto) en páginas A4, saltando de página cuando no caben."""
    fig = plt.figure(figsize=(8.27, 11.69))
    y = 0.95
    fig.text(0.07, y, title, fontsize=14, weight="bold", color=DARK)
    y -= 0.04
    for head, body in blocks:
        lines = _wrap(body, 105).splitlines() or [""]
        needed = 0.022 + 0.0145 * len(lines)
        if y - needed < 0.04:
            pdf.savefig(fig); plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69)); y = 0.95
        if head:
            fig.text(0.07, y, head, fontsize=9.5, weight="bold", color=GREEN)
            y -= 0.02
        for line in lines:
            fig.text(0.07, y, line, fontsize=8, family="DejaVu Sans", color=DARK)
            y -= 0.0145
        y -= 0.008
    pdf.savefig(fig); plt.close(fig)


def export_pdf(run: dict[str, Any], directory: Path = EXPORT_DIR) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"informe_{run['run_id']}_{_stamp()}.pdf"
    s = summarize(run)
    cfg = run.get("config", {})
    fmt = lambda v, suf="": "pendiente" if v is None else f"{v}{suf}"

    with PdfPages(path) as pdf:
        # ---- Página 1: resumen + gráficos
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Informe de evaluación del sistema RAG", fontsize=17, weight="bold", color=DARK)
        fig.text(0.07, 0.925, f"Ejecución {run['run_id']}  ·  {run.get('label') or 'sin etiqueta'}  ·  creada {run['created_at']}",
                 fontsize=8.5, color=GREY)
        info = [
            f"Modelo de generación: {cfg.get('generation_model')}   ·   Evaluador IA: {cfg.get('judge_model') or 'no utilizado'}",
            f"Embeddings: {cfg.get('embedding_model')}   ·   Recuperación: {cfg.get('retrieval')}   ·   Chunks: {cfg.get('n_chunks')}",
            f"Preguntas: {s['n_questions']} ({s['n_answerable']} respondibles, {s['n_unanswerable']} no respondibles)   ·   "
            f"Ejecutadas: {s['n_executed']}   ·   Errores: {s['n_errors']}",
            f"Evaluadas por IA: {s['n_auto_evaluated']}   ·   Revisadas manualmente: {s['n_manual_reviewed']}   ·   "
            f"Tiempo medio: {fmt(s['avg_time_s'], ' s')}",
            "Las puntuaciones finales usan la revisión manual cuando existe; si no, la evaluación asistida por IA "
            "(no es una verdad absoluta). Las preguntas sin puntuar se excluyen de las medias.",
        ]
        y = 0.905
        for line in info:
            wrapped = _wrap(line, 120)
            fig.text(0.07, y, wrapped, fontsize=8, color=DARK, va="top")
            y -= 0.0135 * len(wrapped.splitlines()) + 0.005

        m = s["means"]
        kpis = [(LABELS[c], fmt(m[c])) for c in CRITERIA] + [("Escalaciones correctas", fmt(s["escalation"]["rate"], " %"))]
        for i, (k, v) in enumerate(kpis):
            x = 0.07 + i * 0.175
            fig.text(x, 0.76, v, fontsize=15, weight="bold", color=GREEN)
            fig.text(x, 0.745, k, fontsize=7.5, color=GREY)

        ax1 = fig.add_axes([0.1, 0.48, 0.38, 0.22])
        vals = [m[c] if m[c] is not None else 0 for c in CRITERIA]
        bars = ax1.bar([LABELS[c] for c in CRITERIA], vals, color=GREEN)
        for b, c in zip(bars, CRITERIA):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, fmt(m[c]), ha="center", fontsize=7)
        ax1.set_ylim(0, 5.5); ax1.set_title("Puntuación media (1-5)", fontsize=9)
        ax1.tick_params(labelsize=7); ax1.spines[["top", "right"]].set_visible(False)

        ax2 = fig.add_axes([0.58, 0.48, 0.34, 0.22])
        esc = s["escalation"]
        parts = [(esc["correct"], "Correctas", GREEN), (esc["incorrect"], "Incorrectas", "#ef4444"), (esc["pending"], "Pendientes", GREY)]
        parts = [p for p in parts if p[0]]
        if parts:
            ax2.pie([p[0] for p in parts], labels=[f"{p[1]} ({p[0]})" for p in parts], colors=[p[2] for p in parts],
                    textprops={"fontsize": 7}, wedgeprops={"width": 0.4})
        ax2.set_title("Estado de las escalaciones", fontsize=9)

        ax3 = fig.add_axes([0.1, 0.1, 0.82, 0.3])
        pq = s["per_question"]
        width = 0.2
        for j, c in enumerate(CRITERIA):
            xs = [i + (j - 1.5) * width for i in range(len(pq))]
            ys = [q[c] if q[c] is not None else 0 for q in pq]
            ax3.bar(xs, ys, width, label=LABELS[c], color=["#10b981", "#34d399", "#059669", "#6ee7b7"][j])
        ax3.set_xticks(range(len(pq)))
        ax3.set_xticklabels([f"P{q['id']}{'' if q['answerable'] else '*'}" for q in pq], fontsize=7)
        ax3.set_ylim(0, 5.5); ax3.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.09), frameon=False)
        ax3.set_title("Resultados por pregunta (* = no respondible; barras ausentes = sin puntuar)", fontsize=9, pad=30)
        ax3.tick_params(labelsize=7); ax3.spines[["top", "right"]].set_visible(False)
        pdf.savefig(fig); plt.close(fig)

        # ---- Fichas por pregunta
        blocks = []
        for it in run["items"]:
            res = resolve_item(it)
            auto = it.get("auto") or {}
            scores = " · ".join(f"{LABELS[c]}: {fmt(res[c]['value'])} ({res[c]['source'] or '—'})" for c in ALL_CRITERIA)
            body = [
                f"Tipo: {'respondible' if it['answerable'] else 'no respondible'}   ·   Estado: {it.get('status')}   ·   "
                f"Escaló: {it.get('escalate')}   ·   Tiempo: {fmt((it.get('timing') or {}).get('total_s'), ' s')}",
                f"Respuesta: {it.get('answer') or it.get('error') or '—'}",
                f"Fuentes: {', '.join(it.get('sources') or []) or '—'}",
                "Fragmentos: " + (", ".join(f"{c['source']} ({c['similarity']:.3f})" for c in it.get("retrieved") or []) or "—"),
                f"Puntuaciones finales: {scores}",
            ]
            if auto.get("status") == "done":
                body.append("Justificación IA: " + " ".join(
                    f"[{LABELS[c]}] {(auto['scores'].get(c) or {}).get('justification', '')}" for c in ALL_CRITERIA))
                if auto.get("unsupported_claims"):
                    body.append("Afirmaciones no respaldadas: " + "; ".join(auto["unsupported_claims"]))
                if auto.get("incorrect_claims"):
                    body.append("Afirmaciones incorrectas: " + "; ".join(auto["incorrect_claims"]))
            elif auto.get("status") == "error":
                body.append(f"Evaluación IA no disponible: {auto.get('error')}")
            notes = (it.get("manual") or {}).get("notes")
            if notes:
                body.append(f"Observaciones: {notes}")
            blocks.append((f"P{it['id']}. {it['question']}", "\n".join(body)))
        _text_page(pdf, "Detalle por pregunta", blocks, plt)
    return path
