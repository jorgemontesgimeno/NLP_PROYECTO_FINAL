"""Resolución de puntuaciones finales y cálculo de métricas agregadas.

Prioridad de las puntuaciones de cada criterio:

1. **Manual** (revisión humana) — siempre tiene prioridad si existe.
2. **IA** (evaluador Gemini) — evaluación asistida, no verdad absoluta.
3. Para ``escalated_correctly`` existe además una **regla** determinista:
   una pregunta respondible debe *no* escalarse y una no respondible *sí*.

Las preguntas sin puntuación quedan como ``None`` y se excluyen de las medias:
nunca se rellenan valores para completar gráficos.
"""
from __future__ import annotations

from statistics import mean
from typing import Any

from evaluation.storage import CRITERIA

ALL_CRITERIA = CRITERIA + ("escalated_correctly",)


def rule_escalated_correctly(answerable: bool, escalate: bool | None) -> int | None:
    """Regla objetiva: 1 si la decisión de escalar coincide con lo esperado."""
    if escalate is None:
        return None
    return int(bool(escalate) == (not answerable))


def resolve_item(item: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Devuelve ``{criterio: {"value": v, "source": "manual|ia|regla|None"}}``."""
    manual = item.get("manual") or {}
    auto = item.get("auto") or {}
    auto_scores = (auto.get("scores") or {}) if auto.get("status") == "done" else {}
    out: dict[str, dict[str, Any]] = {}
    for c in ALL_CRITERIA:
        if manual.get(c) is not None:
            out[c] = {"value": manual[c], "source": "manual"}
        elif auto_scores.get(c) is not None:
            out[c] = {"value": auto_scores[c].get("score"), "source": "ia"}
        elif c == "escalated_correctly" and item.get("rule_escalated_correctly") is not None:
            out[c] = {"value": item["rule_escalated_correctly"], "source": "regla"}
        else:
            out[c] = {"value": None, "source": None}
    return out


def _avg(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 3) if vals else None


def summarize(run: dict[str, Any]) -> dict[str, Any]:
    """Métricas del dashboard de evaluación para una ejecución."""
    items = run.get("items", [])
    resolved = [resolve_item(it) for it in items]
    executed = [it for it in items if it.get("status") in ("ok", "error")]
    ok = [it for it in items if it.get("status") == "ok"]

    def group_means(pred) -> dict[str, Any]:
        sel = [r for it, r in zip(items, resolved) if pred(it)]
        res = {c: _avg([r[c]["value"] for r in sel]) for c in CRITERIA}
        esc = [r["escalated_correctly"]["value"] for r in sel if r["escalated_correctly"]["value"] is not None]
        res["escalation_rate"] = round(100 * sum(esc) / len(esc), 1) if esc else None
        res["scored"] = {c: sum(r[c]["value"] is not None for r in sel) for c in ALL_CRITERIA}
        res["n"] = len(sel)
        return res

    esc_values = [r["escalated_correctly"]["value"] for r in resolved]
    sources = [r[c]["source"] for r in resolved for c in ALL_CRITERIA if r[c]["source"]]
    times = [it.get("timing", {}).get("total_s") for it in ok if it.get("timing", {}).get("total_s") is not None]

    per_question = []
    for it, r in zip(items, resolved):
        per_question.append({
            "id": it["id"],
            "question": it["question"],
            "answerable": it["answerable"],
            "status": it.get("status"),
            "escalate": it.get("escalate"),
            "time_s": it.get("timing", {}).get("total_s"),
            **{c: r[c]["value"] for c in ALL_CRITERIA},
            "sources_of_scores": {c: r[c]["source"] for c in ALL_CRITERIA},
        })

    return {
        "run_id": run.get("run_id"),
        "n_questions": len(items),
        "n_executed": len(executed),
        "n_ok": len(ok),
        "n_errors": sum(it.get("status") == "error" for it in items),
        "n_answerable": sum(bool(it["answerable"]) for it in items),
        "n_unanswerable": sum(not it["answerable"] for it in items),
        "n_auto_evaluated": sum((it.get("auto") or {}).get("status") == "done" for it in items),
        "n_manual_reviewed": sum(any((it.get("manual") or {}).get(c) is not None for c in ALL_CRITERIA) for it in items),
        "means": {c: _avg([r[c]["value"] for r in resolved]) for c in CRITERIA},
        "escalation": {
            "correct": sum(v == 1 for v in esc_values),
            "incorrect": sum(v == 0 for v in esc_values),
            "pending": sum(v is None for v in esc_values),
            "rate": round(100 * sum(v == 1 for v in esc_values) / max(1, sum(v is not None for v in esc_values)), 1)
            if any(v is not None for v in esc_values) else None,
        },
        "by_type": {
            "answerable": group_means(lambda it: it["answerable"]),
            "unanswerable": group_means(lambda it: not it["answerable"]),
        },
        "score_sources": {s: sources.count(s) for s in ("manual", "ia", "regla")},
        "avg_time_s": _avg(times),
        "per_question": per_question,
    }
