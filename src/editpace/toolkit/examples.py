"""The example set every method is shown on (configs/showcase/examples.json).

Each example is a GEdit-Bench input plus an instruction. A replaced
instruction keeps the dataset's original as ``source_instruction``, which the
runner checks against the dataset before using the new one.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..common import load_json, read_jsonl, write_jsonl
from .paths import DATA

EXAMPLES_PATH = DATA / "examples.json"
SPLIT = "examples"


def write_examples_manifest(examples_path: Path, manifest_path: Path, out_path: Path) -> list[dict[str, Any]]:
    examples = load_json(examples_path)
    manifest = {record["sample_id"]: record for record in read_jsonl(manifest_path)}
    records = []
    for example in examples:
        if example["sample_id"] not in manifest:
            raise KeyError(f"Example {example['id']} uses unknown sample {example['sample_id']!r}")
        record = dict(manifest[example["sample_id"]])
        if example.get("instruction") and example["instruction"] != record["instruction"]:
            record["source_instruction"] = record["instruction"]
            record["instruction"] = example["instruction"]
            record["prompt_sha256"] = hashlib.sha256(record["instruction"].encode()).hexdigest()
        record["sample_id"] = f"example-{example['id']}"
        record["splits"] = [SPLIT]
        records.append(record)
    write_jsonl(out_path, records)
    return records
