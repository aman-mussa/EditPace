"""Qwen-Image-2.1 on Diffusers (``QwenImage21Pipeline``, diffusers >= 0.43, the ``qwen21`` environment).

The model runs one stream of text, reference and target tokens through 32 blocks. By default it samples 40 steps
without classifier-free guidance (one transformer forward per step) and caches the text and reference keys/values
after step 0, so later steps compute only the target tokens. The backend passes the manifest's target size; it
also records the size the pipeline would choose by itself, so a run can show that the two agree.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..contracts import BackendOutput, InferenceRequest
from ..toolkit.paths import resolve_model
from .base import InferenceBackend
from . import compile_hook, qwen21_cache, qwen21_solvers  # noqa: F401 - register their hooks
from .hooks import DiffusersHook, hooks_for, registered_hooks

SAMPLING_KEYS = frozenset({"num_inference_steps", "true_cfg_scale", "negative_prompt", "use_kv_cache",
                           "output_resolution", "num_outputs_per_prompt", "output_type"})


def check_backend_kwargs(kwargs: dict[str, Any]) -> None:
    """Only ``torch_dtype: bfloat16`` is supported."""
    extra = sorted(set(kwargs) - {"torch_dtype"})
    if extra:
        raise ValueError(f"Unsupported Qwen-Image-2.1 backend kwargs: {extra}")
    if kwargs.get("torch_dtype") != "bfloat16":
        raise ValueError(f"Qwen-Image-2.1 runs in bfloat16, received {kwargs.get('torch_dtype')!r}")


def pipeline_call_kwargs(params: dict[str, Any], request: InferenceRequest, generator: Any) -> dict[str, Any]:
    """Arguments of one ``QwenImage21Pipeline`` call; guidance is passed only when it is really enabled."""
    unknown = sorted(set(params) - SAMPLING_KEYS)
    if unknown:
        raise ValueError(f"Unsupported Qwen-Image-2.1 sampling parameters: {unknown}")
    if params.get("num_outputs_per_prompt", 1) != 1:
        raise ValueError("The benchmark requires exactly one output per prompt")
    kwargs = {
        "prompt": request.instruction,
        "image": request.input_image,
        "generator": generator,
        "height": request.height,
        "width": request.width,
        "num_inference_steps": params["num_inference_steps"],
        "use_kv_cache": params["use_kv_cache"],
        "output_resolution": params["output_resolution"],
        "output_type": params["output_type"],
    }
    scale, negative = params.get("true_cfg_scale", 1.0), params.get("negative_prompt")
    if scale > 1 and negative is None:
        # the pipeline would only warn and sample without guidance
        raise ValueError("true_cfg_scale > 1 needs a negative_prompt, otherwise the pipeline runs without guidance")
    if scale <= 1 and negative is not None:
        raise ValueError("a negative_prompt is used only with true_cfg_scale > 1")
    if scale > 1:
        kwargs.update(true_cfg_scale=scale, negative_prompt=negative)
    return kwargs


def check_schedule(sample_sigmas: list[float] | None, steps: int) -> None:
    """A schedule saved in the checkpoint (Turbo) overrides ``num_inference_steps``; the two must agree."""
    if sample_sigmas is not None and len(sample_sigmas) != steps:
        raise ValueError(f"The checkpoint samples {len(sample_sigmas)} steps (sample_sigmas), "
                         f"but the config sets num_inference_steps = {steps}")


def expected_forwards(params: dict[str, Any], hooks: Sequence[Any] = ()) -> int:
    """Transformer calls of one edit: one per step and branch, unless a solver hook evaluates more often per step."""
    per_branch = params["num_inference_steps"]
    for hook in hooks:
        count = getattr(hook, "evaluations", None)
        if count is not None:
            per_branch = count(per_branch)
    return per_branch * (2 if params.get("true_cfg_scale", 1.0) > 1 else 1)


def check_forwards(params: dict[str, Any], forwards: int, hooks: Sequence[Any] = ()) -> None:
    """A run must call the transformer as often as its config says (Turbo would silently use its own schedule)."""
    expected = expected_forwards(params, hooks)
    if forwards != expected:
        raise RuntimeError(f"The pipeline ran {forwards} transformer forwards, the config implies {expected}")


def computed_forwards(calls: int, hooks: Sequence[Any]) -> int:
    """Calls that ran the transformer: a sampler hook may answer some calls without computing them."""
    return calls - sum(hook.skipped_calls() for hook in hooks if hasattr(hook, "skipped_calls"))


def default_size(image_size: tuple[int, int], output_resolution: int) -> tuple[int, int]:
    """(width, height) the pipeline derives from the condition image (``calculate_dimensions`` in diffusers 0.43)."""
    width_in, height_in = image_size
    ratio = width_in / height_in
    width = math.sqrt(output_resolution * output_resolution * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


class ForwardCounter:
    """Counts calls of ``transformer.forward`` (one per branch and step), so each run records its real step count."""

    def __init__(self, transformer: Any) -> None:
        self.count = 0
        original = transformer.forward

        def counted(*args: Any, **kwargs: Any) -> Any:
            self.count += 1
            return original(*args, **kwargs)

        transformer.forward = counted

    def reset(self) -> None:
        self.count = 0


class Qwen21DiffusersBackend(InferenceBackend):
    name = "diffusers_qwen21"
    model = "qwen21"  # the hooks it installs must be declared for this model (hooks.py)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._pipeline: Any | None = None
        self._hooks: list[DiffusersHook] = []
        self._counter: ForwardCounter | None = None

    def initialize(self) -> dict[str, Any]:
        import diffusers
        import torch
        from diffusers import QwenImage21Pipeline

        check_backend_kwargs(dict(self.config["backend_kwargs"]))
        self._hooks = hooks_for(self.config, self.model)  # validates models and combinations before loading weights
        self._pipeline = QwenImage21Pipeline.from_pretrained(resolve_model(self.config["model_path"]), dtype=torch.bfloat16)
        sample_sigmas = getattr(self._pipeline.config, "sample_sigmas", None)
        check_schedule(sample_sigmas, self.config["sampling_params"]["num_inference_steps"])
        self._setup_hooks("prepare")
        self._pipeline.to("cuda")
        self._pipeline.set_progress_bar_config(disable=True)
        self._setup_hooks("install")
        self._counter = ForwardCounter(self._pipeline.transformer)  # outermost, so it counts what the loop calls
        torch.cuda.synchronize()
        active = {hook.key: hook for hook in self._hooks}
        return {
            "pipeline_class": type(self._pipeline).__name__,
            "diffusers_version": diffusers.__version__,
            "torch_dtype": "bfloat16",
            **{key: active[key].describe() if key in active else None
               for key in registered_hooks() if key != "scheduler_overrides"},
            "scheduler_config": dict(self._pipeline.scheduler.config),
            "sample_sigmas": list(sample_sigmas) if sample_sigmas is not None else None,
        }

    def _setup_hooks(self, stage: str) -> None:
        for hook in self._hooks:
            if hook.stage == stage:
                hook.setup(self._pipeline)

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._pipeline is None or self._counter is None:
            raise RuntimeError("Qwen-Image-2.1 backend is not initialized")

        import torch

        params = self.config["sampling_params"]
        for hook in self._hooks:
            hook.reset()
        self._counter.reset()
        generator = torch.Generator(device="cuda").manual_seed(request.seed)
        kwargs = pipeline_call_kwargs(params, request, generator)
        torch.cuda.reset_peak_memory_stats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.inference_mode():
            output = self._pipeline(**kwargs)
        end_event.record()
        torch.cuda.synchronize()
        check_forwards(params, self._counter.count, self._hooks)
        size = default_size(request.input_image.size, params["output_resolution"])
        metrics = {
            "cuda_seconds": start_event.elapsed_time(end_event) / 1000.0,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            "transformer_calls": self._counter.count,
            "transformer_forwards": computed_forwards(self._counter.count, self._hooks),
            "default_size": list(size),
            "default_size_matches": size == (request.width, request.height),
        }
        for hook in self._hooks:
            metrics.update(hook.sample_metrics(request) or {})
        return BackendOutput(image=output.images[0], metrics=metrics)

    def close(self) -> None:
        self._pipeline = None
        self._hooks = []
        self._counter = None
