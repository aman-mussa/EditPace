from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .common import sha256_file, stable_image_sha256, stable_seed, write_json


EXPECTED_TASKS = {
    "background_change",
    "color_alter",
    "material_alter",
    "motion_change",
    "ps_human",
    "style_change",
    "subject-add",
    "subject-remove",
    "subject-replace",
    "text_change",
    "tone_transfer",
}
EXPECTED_LANGUAGES = {"cn", "en"}
SPLIT_SIZE_PER_STRATUM = {"smoke": 1, "screen": 2, "confirm": 10}


def selection_rank(key: str, sampling_seed: int) -> str:
    return hashlib.sha256(f"{key}:{sampling_seed}".encode()).hexdigest()


def target_dimensions(width: int, height: int, target_area: int = 1024 * 1024) -> tuple[int, int]:
    ratio = width / height
    target_width = round(math.sqrt(target_area * ratio) / 32) * 32
    target_height = round((math.sqrt(target_area * ratio) / ratio) / 32) * 32
    return target_width, target_height


def assign_split_membership(
    records: Iterable[dict[str, Any]], sampling_seed: int
) -> dict[int, list[str]]:
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    records_list = list(records)
    for record in records_list:
        strata[(record["task_type"], record["instruction_language"])].append(record)

    expected_strata = {(task, language) for task in EXPECTED_TASKS for language in EXPECTED_LANGUAGES}
    if set(strata) != expected_strata:
        missing = sorted(expected_strata - set(strata))
        extra = sorted(set(strata) - expected_strata)
        raise ValueError(f"Unexpected dataset strata; missing={missing}, extra={extra}")

    membership = {record["dataset_index"]: ["final"] for record in records_list}
    for stratum_records in strata.values():
        ranked = sorted(
            stratum_records,
            key=lambda item: (selection_rank(item["key"], sampling_seed), item["dataset_index"]),
        )
        if len(ranked) < max(SPLIT_SIZE_PER_STRATUM.values()):
            raise ValueError("A dataset stratum has fewer than 10 records")
        for split, count in SPLIT_SIZE_PER_STRATUM.items():
            for record in ranked[:count]:
                membership[record["dataset_index"]].append(split)

    order = {"smoke": 0, "screen": 1, "confirm": 2, "final": 3}
    for splits in membership.values():
        splits.sort(key=order.__getitem__)
    return membership


def build_manifest(
    dataset_path: str,
    image_column: str,
    sampling_seed: int,
    output_path: str | Path,
) -> dict[str, Any]:
    from datasets import load_from_disk

    dataset = load_from_disk(dataset_path)
    required_columns = {"task_type", "key", "instruction", "instruction_language", image_column}
    missing_columns = required_columns - set(dataset.column_names)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    keys = dataset["key"]
    task_types = dataset["task_type"]
    instruction_languages = dataset["instruction_language"]
    index_records = [
        {
            "dataset_index": index,
            "key": keys[index],
            "task_type": task_types[index],
            "instruction_language": instruction_languages[index],
        }
        for index in range(len(dataset))
    ]
    composite_keys = {
        (record["task_type"], record["instruction_language"], record["key"])
        for record in index_records
    }
    if len(composite_keys) != len(index_records):
        raise ValueError("Dataset keys are duplicated within a task-language stratum")
    membership = assign_split_membership(index_records, sampling_seed)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    split_counts: Counter[str] = Counter()
    stratum_counts: Counter[str] = Counter()

    with temporary.open("w", encoding="utf-8") as handle:
        for index in range(len(dataset)):
            row = dataset[index]
            image = row[image_column].convert("RGB")
            width, height = image.size
            target_width, target_height = target_dimensions(width, height)
            splits = membership[index]
            for split in splits:
                split_counts[split] += 1
            stratum_counts[f"{row['task_type']}::{row['instruction_language']}"] += 1
            record = {
                "sample_id": f"gedit-{index:04d}",
                "dataset_index": index,
                "dataset_uri": f"dataset://GEdit-Bench/{index}/{image_column}",
                "key": row["key"],
                "task_type": row["task_type"],
                "instruction_language": row["instruction_language"],
                "instruction": row["instruction"],
                "prompt_sha256": hashlib.sha256(row["instruction"].encode()).hexdigest(),
                "input_column": image_column,
                "input_width": width,
                "input_height": height,
                "input_sha256": stable_image_sha256(image),
                "target_width": target_width,
                "target_height": target_height,
                "seed": stable_seed(row["key"], sampling_seed),
                "splits": splits,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, destination)

    expected_split_counts = {"smoke": 22, "screen": 44, "confirm": 220, "final": len(dataset)}
    if dict(split_counts) != expected_split_counts:
        raise ValueError(
            f"Split count mismatch: actual={dict(split_counts)}, expected={expected_split_counts}"
        )
    metadata = {
        "dataset_path": dataset_path,
        "image_column": image_column,
        "sampling_seed": sampling_seed,
        "dataset_rows": len(dataset),
        "unique_source_keys": len(set(keys)),
        "split_counts": dict(split_counts),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "manifest_path": str(destination.resolve()),
        "manifest_sha256": sha256_file(destination),
    }
    write_json(destination.with_suffix(".metadata.json"), metadata)
    return metadata
