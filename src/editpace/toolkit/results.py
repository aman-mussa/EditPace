"""Uniform results store: every evaluator writes rows of the same shape.

Rows live next to their run record (``toolkit_metrics.jsonl``). A row is
``{run_id, evaluator, metric, sample_id, value, ci_lo, ci_hi, n, reference}``;
``sample_id`` is None for run-level rows. Adding an evaluator's rows again
replaces that evaluator's previous rows for the run, so the file holds only
current rows.

Given a ``version`` (the evaluator's rule) and a ``setup`` (what produced the raw
outputs: judge weights, prompts, seeds), each new row also carries ``version`` and
``setup_id``. ``toolkit_judges.json`` keeps the full setup once per evaluator,
and the rows a new collect replaces move to ``toolkit_metrics.history.jsonl``
with ``replaced_at``. Rows written without a version (by an older release) were
made by each evaluator's first rule (evaluators.LEGACY_VERSIONS).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..common import json_safe, load_json, read_jsonl, write_json, write_jsonl
from .runs import RUNS_ROOT

METRICS_FILE = "toolkit_metrics.jsonl"
HISTORY_FILE = "toolkit_metrics.history.jsonl"
JUDGES_FILE = "toolkit_judges.json"
ROW_KEYS = ("run_id", "evaluator", "metric", "sample_id", "value", "ci_lo", "ci_hi", "n", "reference")


def setup_id(setup: dict[str, Any]) -> str:
    """Short name of a setup: the first 12 hex digits of the sha256 of its sorted JSON."""
    return hashlib.sha256(json.dumps(setup, sort_keys=True, default=str).encode()).hexdigest()[:12]


class ResultsStore:
    def __init__(self, root: Path = RUNS_ROOT) -> None:
        self.root = Path(root)

    def _path(self, run_id: str) -> Path:
        return self.root / run_id / METRICS_FILE

    def add(self, run_id: str, evaluator: str, rows: list[dict[str, Any]], version: str | None = None,
            setup: dict[str, Any] | None = None) -> None:
        """Replace ``evaluator``'s rows for ``run_id`` with ``rows`` (module docstring: the stamps and the history)."""
        path = self._path(run_id)
        old = read_jsonl(path)
        kept = [row for row in old if row["evaluator"] != evaluator]
        replaced = [row for row in old if row["evaluator"] == evaluator]
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        stamp = {} if version is None else {"version": version, "setup_id": setup_id(setup or {})}
        new = [{**{key: None for key in ROW_KEYS}, **row, **stamp, "run_id": run_id, "evaluator": evaluator}
               for row in rows]
        if replaced:
            path.parent.mkdir(parents=True, exist_ok=True)
            with (path.parent / HISTORY_FILE).open("a", encoding="utf-8") as history:  # as write_jsonl writes rows
                history.writelines(json.dumps(json_safe({**row, "replaced_at": when}), ensure_ascii=False,
                                              sort_keys=True) + "\n" for row in replaced)
        write_jsonl(path, kept + new)
        if version is not None:
            judges_path = path.parent / JUDGES_FILE
            judges = load_json(judges_path) if judges_path.exists() else {}
            judges[evaluator] = {"version": version, "setup_id": stamp["setup_id"], "setup": setup or {},
                                 "collected_at": when}
            write_json(judges_path, judges)

    def rows(self, keep: Callable[[dict[str, Any]], bool] | None = None) -> list[dict[str, Any]]:
        """The current rows of every run under the root (not the history), those ``keep`` accepts when given."""
        found = []
        for path in sorted(self.root.rglob(METRICS_FILE)):
            found.extend(row for row in read_jsonl(path) if keep is None or keep(row))
        return found

    def export_summary(self, path: Path) -> None:
        """Run-level rows only; small enough to keep in git for the report."""
        rows = self.rows(lambda row: row["sample_id"] is None)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
