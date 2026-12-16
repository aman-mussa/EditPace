"""Export the toolkit's results as plain CSV tables for sharing.

``runs.csv`` has one row per run (method x variant x split) with every
run-level metric as a column, its interval and the verdict; ``samples.csv`` has
one row per image (time, similarity to D0, EditScore difference); ``judges.csv``
is the judge-reliability table. Runs of old parameters are left out. ``export_meta.json`` next to them names the
statistics behind the intervals and verdicts, each evaluator's current rule
version, and how many rows each rule version made.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..common import read_jsonl
from .evaluators import EVALUATORS, row_version
from .method import Method, all_methods
from .report import _all_records, _by_run, _interval, current_records, warning_keys
from .results import ResultsStore
from .runs import RunRecord
from .stats import DELTA, LEVEL, RESAMPLES, ci_positions, verdict

def metric_columns() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """runs.csv's metric columns, from the evaluators' declarations in registration order (built-ins first, so their
    columns keep their place): the plain numbers, then the paired intervals (each with _ci_lo / _ci_hi)."""
    declared = [m for e in EVALUATORS.values() if e.per_run for m in e.metrics if m.export]
    return tuple(m.name for m in declared if not m.interval), tuple(m.name for m in declared if m.interval)
SAMPLE_FILES = {"objective_metrics.jsonl": ("psnr_db", "lpips"), "structural_metrics.jsonl": ("ssim", "dists")}


def _current(records: list[RunRecord], methods: dict[str, Method]) -> list[RunRecord]:
    return [r for r in records if r.status == "passed" and r.method in methods]


def run_rows(methods: dict[str, Method], records: list[RunRecord], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = _by_run(rows)
    run_metrics, interval_metrics = metric_columns()
    warn = warning_keys()
    out = []
    for record in _current(records, methods):
        method, metrics = methods[record.method], table.get(record.run_id, {})
        entry: dict[str, Any] = {
            "run_id": record.run_id, "model": record.model, "method": record.method, "method_title": method.title,
            "axis": method.axis,
            "variant": record.variant, "representative": method.representative.name == record.variant,
            "split": record.split, "gpus": max(1, len(record.gpus)),
            "run_dir": record.run_dir,
        }
        entry.update({name: metrics[name]["value"] if name in metrics else None for name in run_metrics})
        for name in interval_metrics:
            interval = _interval(metrics.get(name)) or [metrics[name]["value"] if name in metrics else None, None, None]
            entry.update({name: interval[0], f"{name}_ci_lo": interval[1], f"{name}_ci_hi": interval[2]})
        o = _interval(metrics.get("delta_overall"))
        secondaries = {k: tuple(v) for k, m in warn.items() if (v := _interval(metrics.get(m)))}
        result = verdict(tuple(o), secondaries) if o else None
        entry["verdict"] = result.label if result else "pending"
        entry["warnings"] = ",".join(result.warnings) if result else ""
        out.append(entry)
    return out


def sample_rows(records: list[RunRecord], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deltas = {(r["run_id"], r["sample_id"]): r["value"] for r in rows
              if r["metric"] == "delta_overall" and r["sample_id"] is not None}
    out = []
    for record in records:
        results = Path(record.run_dir) / "results"
        extra: dict[str, dict[str, Any]] = {}
        for name, keys in SAMPLE_FILES.items():
            for line in read_jsonl(results / name):
                extra.setdefault(line["sample_id"], {}).update({k: line.get(k) for k in keys})
        for line in read_jsonl(results / "inference.jsonl"):
            sample = line["sample_id"]
            out.append({
                "run_id": record.run_id, "model": record.model, "method": record.method, "variant": record.variant,
                "split": record.split, "sample_id": sample, "task_type": line.get("task_type"),
                "instruction_language": line.get("instruction_language"), "status": line.get("status"),
                "inference_wall_seconds": (line.get("timing") or {}).get("inference_wall_seconds"),
                **{k: extra.get(sample, {}).get(k) for keys in SAMPLE_FILES.values() for k in keys},
                "delta_overall": deltas.get((record.run_id, sample)),
                "candidate_path": line.get("candidate_path"),
            })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in row.items()} for row in rows)


def meta(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The statistics of the intervals and verdicts (the bootstrap resamples photos), each evaluator's current rule
    version, and the rows per rule version (a row without a version counts as its evaluator's first one)."""
    made: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        made[row["evaluator"]][row_version(row["evaluator"], row)] += 1
    return {"stats": {"level": LEVEL, "delta": DELTA, "resamples": RESAMPLES, "unit": "photo",
                      "bound_positions": list(ci_positions(LEVEL, RESAMPLES))},
            "evaluators": {name: {"version": evaluator.version} for name, evaluator in EVALUATORS.items()},
            "row_versions": {name: dict(counts) for name, counts in sorted(made.items())}}


def export(out_dir: Path) -> dict[str, int]:
    """Write runs.csv, samples.csv, judges.csv and export_meta.json; returns the CSVs' row counts."""
    methods = all_methods()
    records = _current(current_records(_all_records(), methods), methods)
    rows = ResultsStore().rows()
    tables = {
        "runs.csv": run_rows(methods, records, rows),
        "samples.csv": sample_rows(records, rows),
        "judges.csv": [{"check": r["metric"], "agreement": r["value"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                        "n": r["n"]} for r in rows if r["evaluator"] == "judge_reliability"],
    }
    for name, table in tables.items():
        write_csv(Path(out_dir) / name, table)
    (Path(out_dir) / "export_meta.json").write_text(json.dumps(meta(rows), indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
    return {name: len(table) for name, table in tables.items()}
