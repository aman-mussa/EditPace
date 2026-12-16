from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

from .. import cfg_schedule, freeze_plan, real_sampler, ref_reuse, spec_kalman  # noqa: F401 - register their hooks
from ..contracts import BackendOutput, InferenceRequest
from ..toolkit.paths import resolve_model
from .base import InferenceBackend
from .hooks import DiffusersHook, hooks_for, registered_hooks


def read_backend_kwargs(backend_kwargs: dict[str, Any]) -> tuple[Any, bool, dict[str, Any]]:
    """(torch_dtype, whether the pipeline profiler is on, every other key), read in initialize's order."""
    kwargs = dict(backend_kwargs)
    dtype_name = kwargs.pop("torch_dtype")
    return dtype_name, bool(kwargs.pop("enable_pipeline_profiler", False)), kwargs


def refuse_backend_kwargs(dtype_name: Any, rest: dict[str, Any]) -> None:
    if dtype_name != "bfloat16":
        raise ValueError(f"D0 requires bfloat16, received {dtype_name!r}")
    if rest:
        raise ValueError(f"Unsupported Diffusers backend kwargs: {sorted(rest)}")


def check_backend_kwargs(backend_kwargs: dict[str, Any]) -> bool:
    """The backend_kwargs D0 runs with: torch_dtype bfloat16 and the optional pipeline profiler, nothing else.
    Returns whether the profiler is on. The toolkit's preflight runs it on the CPU; initialize runs its two steps
    before the weights load (the profiler flag is kept even when the check refuses, as before)."""
    dtype_name, profile, rest = read_backend_kwargs(backend_kwargs)
    refuse_backend_kwargs(dtype_name, rest)
    return profile


class DiffusersBackend(InferenceBackend):
    name = "diffusers"
    model = "qwen"  # the hooks it installs must be declared for this model (hooks.py)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._pipeline: Any | None = None
        self._hooks: list[DiffusersHook] = []
        self._profile_stages = False
        self._stage_durations: dict[str, float] = {}
        self._dit_forward_ms: list[float] = []
        self._dit_forward_tokens: list[dict[str, int]] = []

    def _record_dit_forward(self, elapsed_ms: float, kwargs: dict[str, Any]) -> None:
        # The edit pipeline concatenates target and reference latents in
        # hidden_states; img_shapes[0][0] is the target grid.
        self._dit_forward_ms.append(elapsed_ms)
        self._dit_forward_tokens.append(
            {
                "image": int(kwargs["hidden_states"].shape[1]),
                "target": int(math.prod(kwargs["img_shapes"][0][0])),
                "text": int(kwargs["encoder_hidden_states"].shape[1]),
            }
        )

    def _profile_record(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self._profile_stages:
            return {}, {}
        stage_durations = {**self._stage_durations, "dit_forward_ms": list(self._dit_forward_ms)}
        return stage_durations, {"dit_forward_tokens": list(self._dit_forward_tokens)}

    def _install_stage_profiler(self, synchronize: Callable[[], None] | None = None) -> None:
        if self._pipeline is None:
            raise RuntimeError("Diffusers pipeline is not initialized")

        if synchronize is None:
            import torch

            synchronize = torch.cuda.synchronize

        def wrap(target: Any, attribute: str, stage: str) -> None:
            original = getattr(target, attribute)

            def timed(*args: Any, **kwargs: Any) -> Any:
                synchronize()
                started = time.perf_counter()
                result = original(*args, **kwargs)
                synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._stage_durations[stage] = (
                    self._stage_durations.get(stage, 0.0) + elapsed_ms
                )
                if stage == "transformer_denoising_ms":
                    self._record_dit_forward(elapsed_ms, kwargs)
                return result

            setattr(target, attribute, timed)

        wrap(self._pipeline, "encode_prompt", "prompt_text_encoding_ms")
        wrap(self._pipeline.image_processor, "preprocess", "input_preprocess_ms")
        wrap(
            self._pipeline,
            "prepare_latents",
            "latent_preparation_and_vae_encode_ms",
        )
        wrap(self._pipeline.transformer, "forward", "transformer_denoising_ms")
        wrap(self._pipeline.vae, "decode", "vae_decode_ms")
        wrap(self._pipeline.image_processor, "postprocess", "output_postprocess_ms")

    def initialize(self) -> dict[str, Any]:
        import torch
        from diffusers import QwenImageEditPlusPipeline

        dtype_name, self._profile_stages, rest = read_backend_kwargs(self.config["backend_kwargs"])
        refuse_backend_kwargs(dtype_name, rest)  # = check_backend_kwargs
        self._hooks = hooks_for(self.config, self.model)  # validates models and combinations before loading weights
        self._pipeline = QwenImageEditPlusPipeline.from_pretrained(
            resolve_model(self.config["model_path"]), torch_dtype=torch.bfloat16
        )
        self._setup_hooks("prepare")
        self._pipeline.to("cuda")
        self._pipeline.set_progress_bar_config(disable=True)
        # Installed before the profiler so stage timing wraps the controlled forward.
        self._setup_hooks("install")
        if self._profile_stages:
            self._install_stage_profiler()
        torch.cuda.synchronize()
        return {
            "pipeline_class": type(self._pipeline).__name__,
            "torch_dtype": "bfloat16",
            "pipeline_profiler_enabled": self._profile_stages,
            **self._hook_report(),
            "scheduler_config": dict(self._pipeline.scheduler.config),
        }

    def _setup_hooks(self, stage: str) -> None:
        for hook in self._hooks:
            if hook.stage == stage:
                hook.setup(self._pipeline)

    def _hook_report(self) -> dict[str, Any]:
        # The effective scheduler config is reported separately, as scheduler_config.
        active = {hook.key: hook for hook in self._hooks}
        return {key: active[key].describe() if key in active else None
                for key in registered_hooks() if key != "scheduler_overrides"}

    def _reset_hooks(self) -> None:
        for hook in self._hooks:
            hook.reset()

    def _hook_metrics(self, request: Any) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for hook in self._hooks:
            metrics.update(hook.sample_metrics(request) or {})
        return metrics

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._pipeline is None:
            raise RuntimeError("Diffusers backend is not initialized")

        import torch

        params = self.config["sampling_params"]
        self._stage_durations = {}
        self._dit_forward_ms = []
        self._dit_forward_tokens = []
        self._reset_hooks()
        generator = torch.Generator(device="cuda").manual_seed(request.seed)
        torch.cuda.reset_peak_memory_stats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.inference_mode():
            output = self._pipeline(
                image=request.input_image,
                prompt=request.instruction,
                generator=generator,
                height=request.height,
                width=request.width,
                true_cfg_scale=params["true_cfg_scale"],
                negative_prompt=params["negative_prompt"],
                num_inference_steps=params["num_inference_steps"],
                guidance_scale=params["guidance_scale"],
                num_images_per_prompt=params["num_outputs_per_prompt"],
                max_sequence_length=params["max_sequence_length"],
                output_type=params["output_type"],
            )
        end_event.record()
        torch.cuda.synchronize()
        stage_durations, profile_metrics = self._profile_record()
        metrics = {
            "cuda_seconds": start_event.elapsed_time(end_event) / 1000.0,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            **profile_metrics,
        }
        metrics.update(self._hook_metrics(request))
        return BackendOutput(
            image=output.images[0],
            metrics=metrics,
            stage_durations=stage_durations,
        )

    def close(self) -> None:
        self._pipeline = None
        self._hooks = []  # controllers hold the transformer; drop them so GPU memory can be freed
