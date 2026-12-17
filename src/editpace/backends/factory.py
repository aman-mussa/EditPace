from __future__ import annotations

from typing import Any

from .base import InferenceBackend


def create_backend(config: dict[str, Any]) -> InferenceBackend:
    """The backend of a Qwen or FLUX.3 config (FLUX.2 has its own: editpace.flux2.backends)."""
    backend = config.get("backend")
    if backend == "diffusers":
        from .diffusers_backend import DiffusersBackend

        return DiffusersBackend(config)
    if backend == "diffusers_qwen21":
        from .qwen21_backend import Qwen21DiffusersBackend

        return Qwen21DiffusersBackend(config)
    if backend == "diffusers_flux3":
        from .flux3_backend import Flux3DiffusersBackend

        return Flux3DiffusersBackend(config)
    if backend == "vllm_omni":
        from .vllm_omni_backend import VllmOmniBackend

        return VllmOmniBackend(config)
    raise ValueError(f"Unsupported backend: {backend!r}")


def check_inputs(config: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    """Per-sample inputs a backend reads besides the dataset, checked before a run is scheduled.

    Only FLUX.3 has any (its cached prompt-upsampler captions); every other backend needs nothing more.
    """
    if config.get("backend") == "diffusers_flux3":
        from .flux3_backend import check_captions_ready

        check_captions_ready(config, entries)
