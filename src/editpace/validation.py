from __future__ import annotations

import math
from pathlib import Path
from typing import Any


JUDGE_RUBRIC = {
    "editing_success": "0-10",
    "overediting_control": "0-10",
    "naturalness": "0-10",
    "artifact_free_quality": "0-10",
    "aggregation": {
        "SC": "min(editing_success, overediting_control)",
        "PQ": "min(naturalness, artifact_free_quality)",
        "O": "sqrt(SC * PQ)",
    },
}


def validate_judge_payload(payload: dict[str, Any]) -> dict[str, Any]:
    required = {
        "sample_id",
        "task_type",
        "instruction_language",
        "instruction",
        "input_images",
        "candidate_image",
        "rubric",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Judge payload is missing fields: {missing}")
    if payload["instruction_language"] not in {"cn", "en"}:
        raise ValueError("Judge payload has an unsupported language")
    if not payload["instruction"].strip():
        raise ValueError("Judge payload instruction is empty")
    if not payload["input_images"]:
        raise ValueError("Judge payload has no input image")

    from PIL import Image

    checked_paths = []
    for raw_path in [*payload["input_images"], payload["candidate_image"]]:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image.verify()
        checked_paths.append(str(path.resolve()))
    return {"valid": True, "checked_image_paths": checked_paths}


def image_health(image: Any) -> dict[str, Any]:
    rgb = image.convert("RGB")
    extrema = rgb.getextrema()
    dynamic_range = max(high - low for low, high in extrema)
    finite_size = math.prod(rgb.size) > 0
    return {
        "width": rgb.width,
        "height": rgb.height,
        "mode": rgb.mode,
        "channel_extrema": [list(values) for values in extrema],
        "dynamic_range": dynamic_range,
        "nonblank": finite_size and dynamic_range > 0,
    }
