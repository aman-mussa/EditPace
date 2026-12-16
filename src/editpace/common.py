"""Small file and hashing helpers."""
from __future__ import annotations

import hashlib
import json
import os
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


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return repr(value)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Records of a JSONL file; a missing file has none."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(json_safe(record), ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, destination)


def stable_seed(key: str, sampling_seed: int) -> int:
    digest = hashlib.sha256(f"seed:{key}:{sampling_seed}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def require_visible_gpus(count: int) -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if len(devices) != count:
        raise RuntimeError(
            f"The run requires exactly {count} CUDA_VISIBLE_DEVICES entr{'y' if count == 1 else 'ies'}; "
            f"received {visible!r}"
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != count:
        raise RuntimeError(
            f"The process must see exactly {count} CUDA device(s); "
            f"torch reports {torch.cuda.device_count()}"
        )
    return {
        "cuda_visible_devices": visible,
        "physical_device_token": ",".join(devices),
        "gpu_count": count,
        "logical_device": 0,
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
    }
