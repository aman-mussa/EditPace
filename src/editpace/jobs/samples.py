"""Load benchmark run samples for the local judges.

Kept dependency-free because the judges run in their own Python environment
(judge).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        return {row["sample_id"]: row for row in map(json.loads, handle) if row}


def load_run_samples(run_dir: Path, manifest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Passed samples of a run, joined with the manifest instruction."""
    samples = []
    with (run_dir / "results" / "inference.jsonl").open("r", encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            if record.get("status") != "passed":
                continue
            entry = manifest[record["sample_id"]]
            samples.append(
                {
                    "sample_id": record["sample_id"],
                    "task_type": record["task_type"],
                    "language": record["instruction_language"],
                    "instruction": entry["instruction"],
                    "input_path": record["input_path"],
                    "candidate_path": record["candidate_path"],
                    "candidate_sha256": record.get("candidate_sha256"),
                }
            )
    return samples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)
