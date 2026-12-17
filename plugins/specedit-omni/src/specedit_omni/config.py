from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class SpecEditConfig:
    enabled: bool = True
    implementation: str = "draft_haar_spatial_cfg_v2"
    mode: str = "mixed"
    draft_steps: int = 8
    draft_scale: int = 4  # length factor, area /16
    expand_step: int = 4
    restore_steps: int = 20
    threshold: float = 0.75
    selection: str = "semantic_uniform"
    uniform_stride: int = 3
    max_refine_fraction: float = 0.85
    profile_steps: bool = False

    @classmethod
    def from_dict(cls, data):
        result = cls(**data)
        for name in ("enabled", "profile_steps"):
            if type(getattr(result, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if result.implementation != "draft_haar_spatial_cfg_v2":
            raise ValueError("Unsupported implementation")
        if result.mode not in ("dense", "selector_only", "mixed"):
            raise ValueError("Unsupported mode")
        if result.selection not in ("semantic_uniform", "semantic", "uniform", "all"):
            raise ValueError("Unsupported selection")
        for name in ("draft_steps", "expand_step", "restore_steps", "uniform_stride"):
            if type(getattr(result, name)) is not int or getattr(result, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if result.draft_scale != 4 or type(result.draft_scale) is not int:
            raise ValueError("v1 uses draft_scale=4 (area /16)")
        for name in ("threshold", "max_refine_fraction"):
            value = getattr(result, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not 0 < result.max_refine_fraction <= 1:
            raise ValueError("max_refine_fraction must be in (0,1]")
        return result

    def to_dict(self):
        return asdict(self)


def validate_backend(config):
    cfg = SpecEditConfig.from_dict(config["specedit"])
    if not cfg.enabled:
        return cfg
    if config.get("spotedit", {}).get("enabled", False):
        raise ValueError("SpecEdit and SpotEdit cannot own the same pipeline")
    kw = config["backend_kwargs"]
    if config["backend"] != "vllm_omni" or kw.get("num_gpus") != 1:
        raise ValueError("SpecEdit requires single-GPU vllm_omni")
    if config.get("batch_size", 1) != 1 or kw.get("diffusion_batch_size", 1) != 1:
        raise ValueError("SpecEdit requires batch=1")
    if not kw.get("enforce_eager") or kw.get("diffusion_attention_backend") != "TORCH_SDPA":
        raise ValueError("v1 requires eager TORCH_SDPA")
    if kw.get("cache_backend", "none") not in (None, "none"):
        raise ValueError("Temporal caching is not validated")
    if any(kw.get(k) for k in ("quantization", "diffusion_quantization_config", "diffusion_compile_config",
                               "enable_cpu_offload", "enable_layerwise_offload")):
        raise ValueError("Compilation, quantization and offload combinations are not validated")
    sp = config["sampling_params"]
    if sp.get("num_outputs_per_prompt", 1) != 1:
        raise ValueError("Only one output is supported")
    if cfg.mode != "dense" and cfg.expand_step + cfg.restore_steps >= sp["num_inference_steps"]:
        raise ValueError("Schedule must contain coarse, mixed and restored steps")
    return cfg
