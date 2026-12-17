from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


SAMPLING_INVARIANTS = (
    "seed",
    "height",
    "width",
    "true_cfg_scale",
    "guidance_scale",
    "negative_prompt",
    "max_sequence_length",
    "num_outputs_per_prompt",
    "output_type",
)
FLOAT_TOLERANCE = 1e-9
OVERALL_NONINFERIORITY_MARGIN = 0.5
SC_PQ_NONINFERIORITY_MARGIN = 0.5
LAYER_NONINFERIORITY_MARGIN = 1.0
SEVERE_REGRESSION_THRESHOLD = -2.0
MAX_SEVERE_REGRESSION_RATE = 0.05
MAX_SCREEN_SEVERE_REGRESSION_RATE = 0.10
QUALITY_POLICIES = ("strict", "screen")


def jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unique_by_sample(
    records: list[dict[str, Any]], label: str
) -> dict[str, dict[str, Any]]:
    result = {}
    duplicates = []
    for record in records:
        sample_id = record.get("sample_id")
        if sample_id in result:
            duplicates.append(sample_id)
        result[sample_id] = record
    if duplicates:
        raise ValueError(f"{label} contains duplicate sample IDs: {sorted(set(duplicates))}")
    return result


def load_inference(run_dir: Path, label: str) -> dict[str, dict[str, Any]]:
    return unique_by_sample(jsonl(run_dir / "results" / "inference.jsonl"), label)


def generation_prompt(record: dict[str, Any]) -> str | None:
    """SHA-256 of the prompt a backend generated from when it is not the manifest instruction (FLUX.3: the cached
    upsampler caption). It lives outside the config, so pairing compares it per sample."""
    return (record.get("backend_metrics") or {}).get("caption_sha256")


def caption_mismatches(
    baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]]
) -> list[str]:
    """Samples of both runs that were generated from different prompts."""
    return sorted(
        sample_id
        for sample_id in set(baseline) & set(candidate)
        if generation_prompt(baseline[sample_id]) != generation_prompt(candidate[sample_id])
    )


def validate_pairing(
    baseline: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    label: str,
    allowed_sampling_changes: frozenset[str] = frozenset(),
) -> None:
    if set(baseline) != set(candidate):
        raise ValueError(f"{label} sample IDs do not match")
    mismatches = []
    for sample_id in sorted(baseline):
        left, right = baseline[sample_id], candidate[sample_id]
        for field in (
            "dataset_index",
            "key",
            "task_type",
            "instruction_language",
            "input_file_sha256",
        ):
            if left.get(field) != right.get(field):
                mismatches.append({"sample_id": sample_id, "field": field})
        for field in SAMPLING_INVARIANTS:
            if field in allowed_sampling_changes:
                continue
            if left.get("sampling_params", {}).get(field) != right.get(
                "sampling_params", {}
            ).get(field):
                mismatches.append(
                    {"sample_id": sample_id, "field": f"sampling_params.{field}"}
                )
    mismatches.extend(
        {"sample_id": sample_id, "field": "backend_metrics.caption_sha256"}
        for sample_id in caption_mismatches(baseline, candidate)
    )
    if mismatches:
        raise ValueError(f"{label} pairing mismatch: {mismatches[:5]}")


def quantile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
