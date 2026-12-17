"""``editpace report``: every passed run of the current configs with its scores, as one table.

The helpers here pick the run records and rows that count; export, paper and matrix use them too.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .evaluators import warning_metrics
from .method import Method, all_methods, build_config, config_hash
from .models import MODELS
from .paths import artifacts_root
from .results import ResultsStore
from .runs import RECORD_FILE, RUNS_ROOT, SPLITS, RunRecord, load_record
from .stats import verdict


def warning_keys() -> dict[str, str]:
    """The verdict's warning metrics, key -> metric (evaluators.warning_metrics)."""
    return warning_metrics()


def _by_run(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    table: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["sample_id"] is None:
            table[row["run_id"]][row["metric"]] = row
    return table


def _interval(entry: dict[str, Any] | None) -> list[float] | None:
    if not entry or entry.get("ci_lo") is None:
        return None
    return [entry["value"], entry["ci_lo"], entry["ci_hi"]]


def current_records(records: list[RunRecord], methods: dict[str, Method]) -> list[RunRecord]:
    """Records whose config hash matches their variant's current parameters; runs of old parameters stay on disk."""
    hashes: dict[tuple[str, str], str | None] = {}
    for record in records:
        key = (record.method, record.variant)
        if key not in hashes:
            method = methods.get(record.method)
            variant = next((v for v in method.variants if v.name == record.variant), None) if method else None
            hashes[key] = config_hash(build_config(method, variant)) if variant else None
    return [r for r in records if hashes[(r.method, r.variant)] == r.config_hash]


def _all_records(root: Path = RUNS_ROOT) -> list[RunRecord]:
    return [r for path in sorted(Path(root).rglob(RECORD_FILE)) if (r := load_record(path.parent)) is not None]


def _number(entry: dict[str, Any] | None, digits: int) -> str:
    value = entry.get("value") if entry else None
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"


def render(records: list[RunRecord], rows: list[dict[str, Any]]) -> str:
    """A markdown table per split and model, fastest run first."""
    methods, metrics, warn = all_methods(), _by_run(rows), warning_keys()
    references = {profile.reference for profile in MODELS.values()}
    passed = [r for r in current_records(records, methods)
              if r.status == "passed" and f"{r.method}:{r.variant}" not in references]
    lines = ["# EditPace report", "", f"{len(passed)} passed runs of the current configurations, each compared with its "
             "model's D0. A verdict from a few photos says little: confirm it on a larger split.", ""]
    order = {name: index for index, name in enumerate(SPLITS)}
    for split, model in sorted({(r.split, r.model) for r in passed}, key=lambda k: (order.get(k[0], 99), k)):
        lines += [f"## {split} · {model}", "",
                  "| method | speedup | P50 (s) | PSNR (dB) | LPIPS | EditScore vs D0 [90% interval] | photos | verdict |",
                  "|---|---:|---:|---:|---:|---|---:|---|"]
        chosen = [r for r in passed if (r.split, r.model) == (split, model)]
        for record in sorted(chosen, key=lambda r: -(metrics[r.run_id].get("speedup_vs_d0") or {}).get("value", 0)):
            found = metrics[record.run_id]
            overall = _interval(found.get("delta_overall"))
            secondaries = {k: tuple(v) for k, m in warn.items() if (v := _interval(found.get(m)))}
            result = verdict(tuple(overall), secondaries) if overall else None
            judged = f"{overall[0]:+.2f} [{overall[1]:+.2f}, {overall[2]:+.2f}]" if overall else "-"
            label = "-" if result is None else result.label + (
                f" (warning: {', '.join(result.warnings)})" if result.warnings else "")
            lines.append(f"| {record.method}:{record.variant} | {_number(found.get('speedup_vs_d0'), 2)}x | "
                         f"{_number(found.get('p50_s'), 2)} | {_number(found.get('psnr_db'), 1)} | "
                         f"{_number(found.get('lpips'), 3)} | {judged} | "
                         f"{(found.get('delta_overall') or {}).get('photos', '-')} | {label} |")
        lines.append("")
    return "\n".join(lines)


def build_report(out: Path | None = None) -> tuple[Path, str]:
    """Write report.md in the artifacts folder; returns its path and text."""
    text = render(_all_records(), ResultsStore().rows())
    target = out or artifacts_root() / "report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target, text
