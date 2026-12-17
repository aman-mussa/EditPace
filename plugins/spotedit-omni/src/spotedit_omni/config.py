from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SpotEditConfig:
    enabled: bool = True
    implementation: str = "author_current_cfg_port"
    mode: str = "sparse"  # dense is exact passthrough; selector_only measures overhead
    initial_steps: int = 4
    reset_steps: tuple[int, ...] = (13, 22, 31)
    selector: str = "lpips_kmeans"
    threshold: float = 0.15
    select_every_step: bool = False
    dilation_radius: int = 1
    reuse_mode: str = "velocity"
    fusion: str = "author_current"
    cache_reference: bool = True
    min_reuse_fraction: float = 0.10
    # Explicit guard, calibrated on screen only. None reproduces author clustering.
    max_reuse_score: float | None = 0.20
    profile_steps: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "SpotEditConfig":
        data = dict(data)
        if "reset_steps" in data:
            data["reset_steps"] = tuple(data["reset_steps"])
        result = cls(**data)
        result.validate()
        return result

    def validate(self) -> None:
        if self.implementation != "author_current_cfg_port":
            raise ValueError("Unknown SpotEdit implementation")
        for name in ("enabled", "select_every_step", "cache_reference", "profile_steps"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.mode not in {"dense", "sparse", "selector_only"}:
            raise ValueError("Invalid SpotEdit mode")
        if self.selector not in {"lpips", "lpips_kmeans"}:
            raise ValueError("Invalid selector")
        if self.reuse_mode not in {"velocity", "overwrite"}:
            raise ValueError("Invalid reuse_mode")
        if self.fusion not in {"author_current", "paper_formula"}:
            raise ValueError("Invalid fusion")
        if type(self.initial_steps) is not int or self.initial_steps < 1:
            raise ValueError("initial_steps must be a positive integer")
        if type(self.dilation_radius) is not int or self.dilation_radius < 0:
            raise ValueError("dilation_radius must be a nonnegative integer")
        if any(type(i) is not int or i < self.initial_steps for i in self.reset_steps):
            raise ValueError("reset_steps must be integer indices after initial steps")
        if tuple(sorted(set(self.reset_steps))) != self.reset_steps:
            raise ValueError("reset_steps must be sorted and unique")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if not math.isfinite(self.min_reuse_fraction) or not 0 <= self.min_reuse_fraction < 1:
            raise ValueError("min_reuse_fraction must be in [0,1)")
        if self.max_reuse_score is not None and (
            not math.isfinite(self.max_reuse_score) or self.max_reuse_score <= 0
        ):
            raise ValueError("max_reuse_score must be positive or null")

    def to_dict(self) -> dict:
        return asdict(self)


def validate_backend(config: dict) -> SpotEditConfig:
    cfg = SpotEditConfig.from_dict(config["spotedit"])
    if not cfg.enabled:
        return cfg
    kwargs = config["backend_kwargs"]
    if config["backend"] != "vllm_omni":
        raise ValueError("SpotEdit requires the native vllm_omni backend")
    if kwargs.get("num_gpus") != 1 or kwargs.get("diffusion_batch_size", 1) != 1:
        raise ValueError("SpotEdit currently requires one GPU and batch=1")
    if not kwargs.get("enforce_eager", False):
        raise ValueError("SpotEdit v0.1 requires enforce_eager=true")
    if kwargs.get("cache_backend", "none") not in (None, "none"):
        raise ValueError("Temporal cache combinations are not validated")
    if kwargs.get("diffusion_attention_backend") != "TORCH_SDPA":
        raise ValueError("SpotEdit v0.1 validation uses TORCH_SDPA")
    if any(kwargs.get(k) for k in ("enable_cpu_offload", "enable_layerwise_offload", "quantization",
                                   "diffusion_quantization_config", "diffusion_compile_config")):
        raise ValueError("Offload/quantization combinations are not validated")
    return cfg
