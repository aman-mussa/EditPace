from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ...toolkit.paths import resolve_model
from ..contracts import BackendOutput, InferenceRequest
from ..guidance_schedule import install_guidance_schedule
from .base import InferenceBackend
from .real_sampler import install_real_sampler


def guidance_cutoff(guided_steps: int):
    """Step-end callback that runs classifier-free guidance in the first ``guided_steps`` steps only.

    Flux2KleinPipeline decides in every step whether to evaluate the negative branch from its current
    guidance scale, so setting the scale to 1 at the end of step ``guided_steps`` (1-based) removes the
    branch, and its forward pass, from all later steps.
    """
    def callback(pipeline: Any, step: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
        if step + 1 >= guided_steps:
            pipeline._guidance_scale = 1.0
        return {}

    return callback


@dataclass(frozen=True)
class BackendKwargs:
    torch_dtype: Any
    profile: bool  # enable_pipeline_profiler
    cache_scope: Any  # CacheScope settings (backends/cache_scope.py), None without
    region_e: Any  # RegionE settings (backends/region_e.py), None without
    rest: dict[str, Any]  # every other key: refused

    def refuse(self) -> None:
        if self.torch_dtype != "bfloat16":
            raise ValueError(f"D0 requires bfloat16, received {self.torch_dtype!r}")
        if self.rest:
            raise ValueError(f"Unsupported Diffusers backend kwargs: {sorted(self.rest)}")


def read_backend_kwargs(backend_kwargs: dict[str, Any]) -> BackendKwargs:
    """The keys initialize reads, in its order; nothing is refused yet."""
    kwargs = dict(backend_kwargs)
    dtype_name = kwargs.pop("torch_dtype")
    profile = bool(kwargs.pop("enable_pipeline_profiler", False))
    cache_scope = kwargs.pop("cache_scope", None)
    region_e = kwargs.pop("region_e", None)
    return BackendKwargs(dtype_name, profile, cache_scope, region_e, kwargs)


def check_backend_kwargs(backend_kwargs: dict[str, Any]) -> BackendKwargs:
    """The backend_kwargs D0 runs with: torch_dtype bfloat16, the optional pipeline profiler and the CacheScope and
    RegionE sections, nothing else. The toolkit's preflight runs it on the CPU; initialize runs its two steps before
    the weights load (the profiler flag is kept even when the check refuses, as before)."""
    settings = read_backend_kwargs(backend_kwargs)
    settings.refuse()
    return settings


class DiffusersBackend(InferenceBackend):
    name = "diffusers"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._pipeline: Any | None = None
        self._profile_stages = False
        self._stage_durations: dict[str, float] = {}
        self._dit_step_durations: list[float] = []
        self._real_sampler: Any | None = None
        self._guidance: Any | None = None  # per-step guidance schedule (guidance_schedule.py)

    def _prompt_metrics(self, prompt: str) -> dict[str, Any]:
        if self._pipeline is None:
            return {}
        params = self.config["sampling_params"]
        text = self._pipeline.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_count = len(self._pipeline.tokenizer(text, truncation=False).input_ids)
        limit = int(params["max_sequence_length"])
        return {
            "prompt_token_count": token_count,
            "prompt_padded_token_count": max(0, limit - min(token_count, limit)),
            "prompt_truncated": token_count > limit,
            "max_sequence_length": limit,
        }

    def _install_stage_profiler(self) -> None:
        if self._pipeline is None:
            raise RuntimeError("Diffusers pipeline is not initialized")

        import torch

        def wrap(target: Any, attribute: str, stage: str) -> None:
            if not hasattr(target, attribute):
                raise RuntimeError(
                    f"Flux2KleinPipeline profiler target is missing: {attribute}"
                )
            original = getattr(target, attribute)

            def timed(*args: Any, **kwargs: Any) -> Any:
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = original(*args, **kwargs)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._stage_durations[stage] = (
                    self._stage_durations.get(stage, 0.0)
                    + elapsed_ms
                )
                if stage == "dit_denoising_ms":
                    self._dit_step_durations.append(elapsed_ms)
                return result

            setattr(target, attribute, timed)

        wrap(self._pipeline, "encode_prompt", "prompt_text_encoding_ms")
        wrap(self._pipeline.image_processor, "preprocess", "input_preprocess_ms")
        wrap(self._pipeline, "prepare_image_latents", "input_vae_encode_ms")
        wrap(self._pipeline, "prepare_latents", "noise_latent_preparation_ms")
        wrap(self._pipeline.transformer, "forward", "dit_denoising_ms")
        wrap(self._pipeline.vae, "decode", "output_vae_decode_ms")
        wrap(self._pipeline.image_processor, "postprocess", "output_postprocess_ms")

    def initialize(self) -> dict[str, Any]:
        import torch
        from diffusers import Flux2KleinPipeline

        settings = read_backend_kwargs(self.config["backend_kwargs"])
        self._profile_stages = settings.profile
        settings.refuse()  # = check_backend_kwargs
        cache_scope, region_e = settings.cache_scope, settings.region_e
        self._pipeline = Flux2KleinPipeline.from_pretrained(
            resolve_model(self.config["model_path"]), torch_dtype=torch.bfloat16
        )
        self._pipeline.to("cuda")
        self._pipeline.set_progress_bar_config(disable=True)
        if self._profile_stages:
            self._install_stage_profiler()
        self._real_sampler = install_real_sampler(self._pipeline, self.config["sampling_params"])
        self._cache_scope = None
        if cache_scope is not None:
            from .cache_scope import CacheScopeController

            self._cache_scope = CacheScopeController.install(
                self._pipeline, cache_scope, num_steps=self.config["sampling_params"]["num_inference_steps"])
        self._guidance = install_guidance_schedule(self._pipeline, self.config["sampling_params"])
        self._region_e = None
        if region_e is not None:
            from .region_e import RegionEController

            params = self.config["sampling_params"]
            self._region_e = RegionEController.install(self._pipeline, region_e, params["num_inference_steps"],
                                                       params["guidance_scale"])
        torch.cuda.synchronize()
        return {
            "pipeline_class": type(self._pipeline).__name__,
            "torch_dtype": "bfloat16",
            "pipeline_profiler_enabled": self._profile_stages,
        }

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._pipeline is None:
            raise RuntimeError("Diffusers backend is not initialized")

        import torch

        params = self.config["sampling_params"]
        self._stage_durations = {}
        self._dit_step_durations = []
        if self._real_sampler is not None:
            self._real_sampler.reset()
        generator = torch.Generator(device="cuda").manual_seed(request.seed)
        if getattr(self, "_cache_scope", None) is not None:
            self._cache_scope.reset()
        if self._guidance is not None:
            self._guidance.reset()
        if getattr(self, "_region_e", None) is not None:
            self._region_e.reset(request.input_image)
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
                num_inference_steps=params["num_inference_steps"],
                guidance_scale=params["guidance_scale"],
                num_images_per_prompt=params["num_outputs_per_prompt"],
                max_sequence_length=params["max_sequence_length"],
                output_type=params["output_type"],
                **({"callback_on_step_end": guidance_cutoff(params["guidance_steps"])}
                   if "guidance_steps" in params else {}),
                **({"callback_on_step_end": self._guidance.callback} if self._guidance is not None else {}),
            )
        end_event.record()
        torch.cuda.synchronize()
        metrics = {
            "cuda_seconds": start_event.elapsed_time(end_event) / 1000.0,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            **self._prompt_metrics(request.instruction),
            **(self._guidance.metrics() if self._guidance is not None else {}),
        }
        if self._real_sampler is not None:
            metrics["real_sampler"] = self._real_sampler.report()
        if getattr(self, "_cache_scope", None) is not None:
            metrics["cache_scope"] = self._cache_scope.report()
        if getattr(self, "_region_e", None) is not None:
            metrics["region_e"] = self._region_e.report()
        return BackendOutput(
            image=output.images[0],
            metrics=metrics,
            stage_durations={
                **self._stage_durations,
                "dit_step_ms": list(self._dit_step_durations),
            },
        )

    def close(self) -> None:
        self._pipeline = None
        self._cache_scope = None  # it references the transformer (and cached residuals)
        self._guidance = None
        if getattr(self, "_region_e", None) is not None:  # it references the pipeline and the K/V caches
            self._region_e.close()
            self._region_e = None
