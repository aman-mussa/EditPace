from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .guidance_schedule import validate_guidance_schedule


SUPPORTED_BACKENDS = {"diffusers", "vllm_omni"}
# FLUX.2-klein-9B is distilled to 4 steps without guidance; FLUX.2-klein-base-9B ("base" track) is the
# undistilled model: up to 50 steps with classifier-free guidance.
BASE_MAX_STEPS = 50


@dataclass(frozen=True)
class InferenceRequest:
    sample_id: str
    instruction: str
    input_image: Any
    input_path: Path
    seed: int
    width: int
    height: int


@dataclass
class BackendOutput:
    image: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    stage_durations: dict[str, Any] = field(default_factory=dict)
    peak_memory_mb: float | None = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_base_sampling(backend: str, sampling: dict[str, Any]) -> None:
    steps = sampling.get("num_inference_steps")
    if not _is_int(steps) or not 1 <= steps <= BASE_MAX_STEPS:
        raise ValueError(f"The base track requires 1 to {BASE_MAX_STEPS} denoising steps, received {steps!r}")
    scale = sampling.get("guidance_scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale < 1.0:
        raise ValueError(f"The base track requires a numeric guidance_scale >= 1.0, received {scale!r}")
    if "guidance_steps" in sampling:  # guidance only in the first K steps
        guided = sampling["guidance_steps"]
        if backend != "diffusers":
            raise ValueError("guidance_steps is implemented by the diffusers backend only")
        if not _is_int(guided) or not 1 <= guided <= steps:
            raise ValueError(f"guidance_steps must be an integer from 1 to {steps}, received {guided!r}")
    if "real_sampler" in sampling:  # adaptive sampler ReAL (backends/real_sampler.py)
        from .backends.real_sampler import validate_real_sampler

        validate_real_sampler(backend, sampling)
    if "guidance_schedule" in sampling:  # per-step guidance: interval, placement, adaptive stop
        validate_guidance_schedule(backend, sampling)


def _validate_gpu_layout(config: dict[str, Any]) -> None:
    """Only the base track may span two GPUs, and only by running its two guidance branches in parallel."""
    kwargs = config.get("backend_kwargs")
    if not isinstance(kwargs, dict):
        return
    gpus, cfg_parallel = kwargs.get("num_gpus", 1), kwargs.get("cfg_parallel_size", 1)
    if gpus == 1 and cfg_parallel == 1:
        return
    if (config["backend"], gpus, cfg_parallel) != ("vllm_omni", 2, 2):
        raise ValueError("A multi-GPU config must be vllm_omni with num_gpus=2 and cfg_parallel_size=2, "
                         f"received num_gpus={gpus!r}, cfg_parallel_size={cfg_parallel!r}")
    if config.get("experiment_track") != "base" or config["sampling_params"].get("guidance_scale", 1.0) <= 1.0:
        raise ValueError("cfg_parallel_size=2 needs a guidance branch: base track with guidance_scale > 1")


def validate_benchmark_config(config: dict[str, Any]) -> None:
    required = {
        "config_id",
        "backend",
        "model_path",
        "batch_size",
        "backend_kwargs",
        "sampling_params",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Benchmark config is missing fields: {missing}")
    if config["backend"] not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend: {config['backend']!r}")
    if config["batch_size"] != 1:
        raise ValueError("The single-GPU benchmark requires batch_size=1")
    if config["sampling_params"].get("num_outputs_per_prompt", 1) != 1:
        raise ValueError("The benchmark requires exactly one output per prompt")
    sampling = config["sampling_params"]
    steps = sampling.get("num_inference_steps")
    experiment_track = config.get("experiment_track", "standard_4step")
    if experiment_track == "standard_4step" and steps != 4:
        raise ValueError("FLUX.2-klein-9B requires the frozen 4-step contract")
    if experiment_track == "fast_preview" and steps not in {2, 3}:
        raise ValueError("fast_preview candidates require 2 or 3 denoising steps")
    if experiment_track not in {"standard_4step", "fast_preview", "base"}:
        raise ValueError(f"Unsupported experiment_track: {experiment_track!r}")
    if experiment_track == "base":
        _validate_base_sampling(config["backend"], sampling)
    elif sampling.get("guidance_scale") != 1.0:
        raise ValueError("FLUX.2-klein-9B requires guidance_scale=1.0")
    elif "guidance_steps" in sampling or "guidance_schedule" in sampling:
        raise ValueError("guidance_steps needs a guidance branch: only the base track has one")
    elif "real_sampler" in sampling:
        raise ValueError("real_sampler is implemented for the base track only")
    forbidden_sampling = {"true_cfg_scale", "negative_prompt"} & set(sampling)
    if forbidden_sampling:
        raise ValueError(
            f"FLUX.2 sampling config contains Qwen-only fields: {sorted(forbidden_sampling)}"
        )
    if not isinstance(config["backend_kwargs"], dict):
        raise ValueError("backend_kwargs must be an object")
    controllers = [key for key in ("guidance_steps", "guidance_schedule", "real_sampler") if key in sampling]
    controllers += ["cache_scope"] if "cache_scope" in config["backend_kwargs"] else []
    controllers += ["region_e"] if "region_e" in config["backend_kwargs"] else []
    controllers += ["magcache_branch"] if "magcache_branch" in config["backend_kwargs"] else []
    controllers += ["cache_branch"] if "cache_branch" in config["backend_kwargs"] else []
    if len(controllers) > 1:  # each was ported and measured alone; no combination has been validated
        raise ValueError(f"At most one per-step controller per config, received {controllers}")
    if "magcache_branch" in config["backend_kwargs"]:  # per-branch MagCache on vLLM-Omni (backends/magcache_branch.py)
        from .backends.magcache_branch import validate as validate_magcache_branch

        validate_magcache_branch(config)
    if "cache_branch" in config["backend_kwargs"]:  # TeaCache / cache-dit per branch (backends/cache_branch.py)
        from .backends.cache_branch import validate as validate_cache_branch

        validate_cache_branch(config)
    if "cache_scope" in config["backend_kwargs"]:  # CacheScope on the Diffusers backend (base track)
        from .backends.cache_scope import validate_config as validate_cache_scope

        validate_cache_scope(config)
    if "region_e" in config["backend_kwargs"]:  # RegionE on the Diffusers backend (base track)
        from .backends.region_e import validate_config as validate_region_e

        validate_region_e(config)
    if not isinstance(config["sampling_params"], dict):
        raise ValueError("sampling_params must be an object")
    _validate_gpu_layout(config)
