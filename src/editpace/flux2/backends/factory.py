from __future__ import annotations

from typing import Any

from .base import InferenceBackend


def create_backend(config: dict[str, Any]) -> InferenceBackend:
    backend = config.get("backend")
    if backend == "diffusers":
        from .diffusers_backend import DiffusersBackend

        return DiffusersBackend(config)
    if backend == "vllm_omni":
        from .vllm_omni_backend import VllmOmniBackend

        return VllmOmniBackend(config)
    raise ValueError(f"Unsupported backend: {backend!r}")
