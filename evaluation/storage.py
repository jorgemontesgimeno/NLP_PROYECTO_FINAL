"""Persistencia de las ejecuciones de evaluación.

Cada ejecución se guarda en su propio archivo ``evaluation/results/run_<run_id>.json``.
Volver a ejecutar las preguntas crea siempre un archivo nuevo, de modo que las
evaluaciones anteriores nunca se sobrescriben. Las revisiones manuales se guardan
dentro del archivo de su ejecución e incrementan el campo ``revision``; antes de
cada guardado se conserva una copia de la versión anterior en ``results/history/``.

La escritura es atómica (archivo temporal + ``os.replace``) para no dejar JSON
corruptos si la aplicación se cierra a mitad de un guardado.
"""
from __future__ import annotations

import copy
import json
import os
import re
import secrets
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.bootstrap import ROOT

RESULTS_DIR = ROOT / "evaluation" / "results"
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"

CRITERIA = ("relevance", "faithfulness", "correctness", "utility")
RUN_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-f0-9]{4}$")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_questions(path: Path | str = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Lee y valida ``questions.json``.

    Devuelve la lista de preguntas con las claves ``id``, ``question``,
    ``answerable``, ``expected_answer`` y ``reference_sources``.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    seen: set[Any] = set()
    out = []
    for i, q in enumerate(questions, start=1):
        if not str(q.get("question", "")).strip():
            raise ValueError(f"La pregunta {i} de questions.json está vacía.")
        qid = q.get("id", i)
        if qid in seen:
            raise ValueError(f"ID de pregunta duplicado en questions.json: {qid}")
        seen.add(qid)
        out.append({
            "id": qid,
            "question": q["question"].strip(),
            "answerable": bool(q.get("answerable", True)),
            "expected_answer": q.get("expected_answer", ""),
            "reference_sources": list(q.get("reference_sources", [])),
        })
    return out


def empty_manual() -> dict[str, Any]:
    return {**{c: None for c in CRITERIA}, "escalated_correctly": None, "notes": "", "reviewed_at": None}


def new_item(q: dict[str, Any]) -> dict[str, Any]:
    """Crea el registro vacío de una pregunta dentro de una ejecución."""
    return {
        **q,
        "status": "pending",          # pending | ok | error
        "error": None,
        "answer": None,
        "sources": [],
        "escalate": None,
        "retrieved": [],
        "timing": {},
        "executed_at": None,
        "rule_escalated_correctly": None,
        "auto": {"status": "pending"},  # pending | done | error | skipped
        "manual": empty_manual(),
    }


class RunStore:
    """Acceso a las ejecuciones guardadas en disco (seguro entre hilos)."""

    def __init__(self, directory: Path | str = RESULTS_DIR):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "history").mkdir(exist_ok=True)
        (self.dir / "exports").mkdir(exist_ok=True)
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- rutas
    def path_for(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id or ""):
            raise ValueError("Identificador de ejecución no válido.")
        return self.dir / f"run_{run_id}.json"

    @staticmethod
    def new_run_id() -> str:
        return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)

    # ------------------------------------------------------------ operaciones
    def create_run(self, questions: list[dict[str, Any]], config: dict[str, Any], label: str = "") -> dict[str, Any]:
        run = {
            "run_id": self.new_run_id(),
            "label": label.strip(),
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "status": "running",       # running | completed | interrupted | failed
            "revision": 0,
            "config": config,
            "items": [new_item(q) for q in questions],
        }
        with self._lock:
            path = self.path_for(run["run_id"])
            if path.exists():  # prácticamente imposible, pero nunca sobrescribir
                run["run_id"] = self.new_run_id()
            self._write(run, backup=False)
        return run

    def load(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            path = self.path_for(run_id)
            if not path.exists():
                raise FileNotFoundError(f"No existe la ejecución {run_id}.")
            return json.loads(path.read_text(encoding="utf-8"))

    def save(self, run: dict[str, Any], backup: bool = False) -> dict[str, Any]:
        with self._lock:
            run["updated_at"] = now_iso()
            self._write(run, backup=backup)
        return run

    def update(self, run_id: str, mutator, backup: bool = False) -> dict[str, Any]:
        """Carga, aplica ``mutator(run)`` y guarda, todo bajo el mismo cerrojo."""
        with self._lock:
            run = self.load(run_id)
            mutator(run)
            return self.save(run, backup=backup)

    def list_runs(self) -> list[dict[str, Any]]:
        runs = []
        with self._lock:
            for p in sorted(self.dir.glob("run_*.json"), reverse=True):
                try:
                    runs.append(json.loads(p.read_text(encoding="utf-8")))
                except (json.JSONDecodeError, OSError):
                    continue
        return runs

    def mark_interrupted(self) -> int:
        """Al arrancar, marca como ``interrupted`` las ejecuciones que quedaron a medias."""
        n = 0
        for run in self.list_runs():
            if run.get("status") == "running":
                run["status"] = "interrupted"
                self.save(run)
                n += 1
        return n

    # --------------------------------------------------------------- interno
    def _write(self, run: dict[str, Any], backup: bool) -> None:
        path = self.path_for(run["run_id"])
        if backup and path.exists():
            rev = run.get("revision", 0)
            shutil.copy2(path, self.dir / "history" / f"run_{run['run_id']}_rev{rev}.json")
            run["revision"] = rev + 1
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def clone(run: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(run)
