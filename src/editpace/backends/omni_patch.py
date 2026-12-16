"""Shared scaffolding of the worker-side vLLM-Omni loop patches (real_omni, guidance_omni, solver_omni).

Each patch is wired the same way: the backend exports its settings in an environment variable and loads
WORKER_EXTENSION, whose import in every diffusion worker wraps QwenImageEditPlusPipeline.__init__ so the
pipeline built afterwards gets instance wrappers of its loop methods; rank 0 writes per-request telemetry
to the path named in sampling extra_args, and the backend reads it back. The patch modules keep only what
differs: their settings, what the wrappers do, and their report.
"""
from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Iterable, MutableMapping
from pathlib import Path
from typing import Any

WORKER_EXTENSION = "editpace.backends.real_omni_worker.RealOmniWorkerExtension"


def distributed() -> tuple[int, int]:
    """(rank, world size) of the default group, or (0, 1) without torch.distributed."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def export_extension(section: str, settings_env: str, payload: dict[str, Any], backend_kwargs: dict[str, Any],
                     environ: MutableMapping[str, str] | None = None) -> dict[str, Any]:
    """Export a patch's settings for the worker and return Omni kwargs that load the worker extension.

    The extension installs every patch whose settings are exported, so kwargs another patch already pointed at
    WORKER_EXTENSION are fine (ReAL with guidance truncation); any other worker_extension_cls is refused.
    """
    environ = os.environ if environ is None else environ
    existing = backend_kwargs.get("worker_extension_cls")
    if existing and existing != WORKER_EXTENSION:
        raise ValueError(f"{section} needs worker_extension_cls, which the config already sets")
    environ[settings_env] = json.dumps(payload)
    return {**backend_kwargs, "worker_extension_cls": WORKER_EXTENSION}


def keep_originals(pipeline: Any, attr: str, names: Iterable[str]) -> dict[str, Any]:
    """The pipeline's own bound methods, saved once in pipeline.<attr>, so attaching again rewraps them
    instead of the wrappers."""
    originals = pipeline.__dict__.get(attr)
    if originals is None:
        originals = {name: getattr(pipeline, name) for name in names}
        setattr(pipeline, attr, originals)
    return originals


def install_init_hook(pipeline_cls: type | None, marker: str, on_init: Callable[[Any], None]) -> None:
    """Run on_init(pipeline) after every QwenImageEditPlusPipeline (or pipeline_cls) built from now on.

    The __init__ it wraps is kept under this patch's own marker, so installing the same patch again
    replaces its outermost wrapper instead of stacking another. The wrapper does not copy the wrapped
    function's __dict__ (functools.wraps would), so it never carries another patch's marker: installing
    patch A, then B, then A again wraps B's wrapper instead of unwrapping B.
    """
    if pipeline_cls is None:
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import (
            QwenImageEditPlusPipeline as pipeline_cls,
        )

    original = getattr(pipeline_cls.__init__, marker, pipeline_cls.__init__)

    @functools.wraps(original, updated=())
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        on_init(self)

    setattr(__init__, marker, original)
    pipeline_cls.__init__ = __init__


def trace_extra_args(trace_arg: str, trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return {trace_arg: str(trace_path.resolve())}


def write_trace(req: Any, trace_arg: str, settings: dict[str, Any], report: dict[str, Any], rank: int) -> None:
    """On rank 0, write a passed request's telemetry to the path in its sampling extra_args, if any."""
    extra_args = getattr(req.sampling_params, "extra_args", None) or {}
    trace_path = extra_args.get(trace_arg)
    if trace_path and rank == 0:
        telemetry = {"status": "passed", "settings": settings, "report": report}
        Path(trace_path).write_text(json.dumps(telemetry), encoding="utf-8")


def read_trace(label: str, trace_path: Path) -> dict[str, Any]:
    if not trace_path.is_file():
        raise RuntimeError(f"{label} worker telemetry missing; refusing silent fallback")
    telemetry = json.loads(trace_path.read_text(encoding="utf-8"))
    if telemetry.get("status") != "passed":
        raise RuntimeError(f"{label} worker did not complete successfully")
    return telemetry
