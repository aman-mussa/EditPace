"""Small file and hashing helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_image_sha256(image: Any) -> str:
    """Hash of an image's size and RGB pixels, whatever file it came from."""
    converted = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"RGB:{converted.width}x{converted.height}:".encode())
    digest.update(converted.tobytes())
    return digest.hexdigest()


def configured_gpu_count(config: dict[str, Any]) -> int:
    """GPUs one request spans; only multi-GPU configs set num_gpus above 1."""
    return int(config.get("backend_kwargs", {}).get("num_gpus") or 1)
