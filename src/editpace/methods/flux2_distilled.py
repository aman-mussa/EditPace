"""FLUX.2-klein-9B, distilled to 4 steps: kept as a reference; the model is frozen."""
from __future__ import annotations

from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


class FluxMethod(ConfigMethod):
    model = "flux"


@register
class FluxD0(FluxMethod):
    name = "flux_d0"
    title = "D0: the original model on Diffusers"
    paper = "FLUX.2-klein-9B, distilled to 4 steps without guidance"
    axis = "base"
    factors = ()
    backend = "diffusers"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,v_\theta(x_i,\sigma_i,c),\quad N = 4"
    diagram = grid(4, "FFFF")
    variants = (
        Variant("default", {}, representative=True),
        Variant("profiler", {"backend_kwargs": {"enable_pipeline_profiler": True}}),
    )


@register
class FluxV0(FluxMethod):
    name = "flux_v0"
    title = "V0: the original model on vLLM-Omni"
    paper = "vLLM-Omni 0.26 with every optimisation off"
    axis = "base"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,v_\theta(x_i,\sigma_i,c),\quad N = 4"
    diagram = grid(4, "FFFF")
    variants = (
        Variant("default", {}, representative=True),
        Variant("profiler", {"backend_kwargs": {"enable_diffusion_pipeline_profiler": True}}),
    )


@register
class FluxCompile(FluxMethod):
    name = "flux_compile"
    title = "torch.compile"
    paper = "regional compilation, per shape or with dynamic shapes"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,v_\theta(x_i,\sigma_i,c),\quad N = 4"
    diagram = grid(4, "FFFF")
    run_args = ("--warmup-per-shape", "--shape-prime-runs", "1")  # compile every image shape before the timed samples
    variants = (
        Variant("regional_static", {"backend_kwargs": {"diffusion_compile_dynamic": False,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False}}, representative=True),
        Variant("regional_dynamic", {"backend_kwargs": {"diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False}}),
    )


@register
class FluxFp8(FluxMethod):
    name = "flux_fp8"
    title = "FP8 weights"
    paper = "the transformer in 8-bit floating point"
    axis = "model"
    factors = ("P",)
    backend = "vllm_omni"
    formula = r"W \to \mathrm{FP8}(W)"
    diagram = grid(4, "QQQQ")
    variants = (
        Variant("flat", {"backend_kwargs": {"diffusion_quantization_config": {"activation_scheme": "dynamic",
                                                                      "is_checkpoint_fp8_serialized": False,
                                                                      "method": "fp8"}}}, representative=True),
        Variant("dynamic", {"backend_kwargs": {"quantization_config": {"transformer": {"activation_scheme": "dynamic",
                                                                            "method": "fp8"},
                                                            "vae": None}}}),
    )


@register
class FluxSteps(FluxMethod):
    name = "flux_steps"
    title = "3 steps instead of 4"
    paper = "one step less (fast preview)"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"N: 4 \to 3"
    diagram = grid(3, "FFF")
    variants = (
        Variant("s3", {"experiment_track": "fast_preview", "sampling_params": {"num_inference_steps": 3}}, representative=True),
    )


@register
class FluxSeq(FluxMethod):
    name = "flux_seq"
    title = "Shorter text"
    paper = "max_sequence_length 512 -> 256 or 128"
    axis = "model"
    factors = ("T",)
    backend = "vllm_omni"
    formula = r"T_{\text{text}}: 512 \to 256"
    diagram = grid(4, "PPPP")
    variants = (
        Variant("s256", {"sampling_params": {"max_sequence_length": 256}}, representative=True),
        Variant("s128", {"sampling_params": {"max_sequence_length": 128}}),
    )


@register
class FluxAttention(FluxMethod):
    name = "flux_attention"
    title = "Attention kernel"
    paper = "SageAttention, FlashAttention or FlashInfer"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,v_\theta(x_i,\sigma_i,c),\quad N = 4"
    diagram = grid(4, "FFFF")
    variants = (
        Variant("sage", {"backend_kwargs": {"diffusion_attention_backend": "SAGE_ATTN"}}, representative=True),
        Variant("sage3", {"backend_kwargs": {"diffusion_attention_backend": "SAGE_ATTN_3"}}),
        Variant("flash", {"backend_kwargs": {"diffusion_attention_backend": "FLASH_ATTN"}}),
        Variant("flashinfer", {"backend_kwargs": {"diffusion_attention_backend": "FLASHINFER_ATTN"}}),
        Variant("flash2_hub", {"backend_kwargs": {"diffusion_attention_backend": "FLASH_ATTN_HUB", "hub_trust_remote_code": True}}),
        Variant("flash3_hub", {"backend_kwargs": {"diffusion_attention_backend": "FLASH_ATTN_3_HUB",
                                    "hub_trust_remote_code": True}}),
    )


@register
class FluxTeacache(FluxMethod):
    name = "flux_teacache"
    title = "TeaCache"
    paper = "Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model (CVPR 2025)"
    arxiv = "2411.19108"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\text{skip step } i \iff \textstyle\sum \mathrm{rel\_L1}(x_i, x_{i-1}) < \delta"
    diagram = grid(4, "FRFR")
    variants = (
        Variant("t010", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.1}}}, representative=True),
        Variant("t005", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.05}}}),
        Variant("t020", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.2}}}),
    )


@register
class FluxCacheDit(FluxMethod):
    name = "flux_cache_dit"
    title = "cache-dit (DBCache)"
    paper = "cache-dit: Dual Block Cache"
    axis = "model"
    factors = ("N", "L")
    backend = "vllm_omni"
    formula = r"\text{reuse} \iff \lVert r_i - r_{i-1}\rVert / \lVert r_{i-1}\rVert < \delta"
    diagram = grid(4, "FRFR")
    variants = (
        Variant("t012", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": False,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 1,
                                                     "max_warmup_steps": 1,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}, representative=True),
    )


@register
class FluxMagcache(FluxMethod):
    name = "flux_magcache"
    title = "MagCache"
    paper = "MagCache: Fast Video Generation with Magnitude-Aware Cache"
    arxiv = "2506.09045"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\text{skip step } i \iff \big|1 - \textstyle\prod_j \gamma_j\big| < \delta"
    diagram = grid(4, "FRFR")
    variants = (
        Variant("calibrated", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "artifacts/p2/runs/p2-flux-20260826-r5-magcache/K-mag-cache-4step-calibration/smoke/results/magcache_calibration.json",
                                                     "calibration_artifact_sha256": "e710b4e9b05e4d64c6c7c5e9b4a927036ec4ff4a4c83ed3f169d5936ba140eb3",
                                                     "calibration_log_sha256": "c67a28b4ca20645e9c1ba1e16c650afe0371148bc4dd13f1d3dd2ef15c5dd3ab",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 1,
                                                     "mag_ratios": [1.0, 1.04562, 0.91127, 0.90669],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 4}}}, representative=True),
        Variant("calibration", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"mag_calibrate": True,
                                                     "mag_max_skip_steps": 1,
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 4}}}),
    )
