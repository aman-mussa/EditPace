"""FLUX.2-klein-base-9B: every method, on Diffusers and vLLM-Omni (editpace.flux2 runs them)."""
from __future__ import annotations

from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


class FluxBaseMethod(ConfigMethod):
    model = "flux_base"


@register
class FluxbD0(FluxBaseMethod):
    name = "fluxb_d0"
    title = "D0: the original model on Diffusers"
    paper = "FLUX.2-klein-base-9B: undistilled, 50 steps, guidance 4 (two forwards per step)"
    axis = "base"
    factors = ()
    backend = "diffusers"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\big[v_u + s\,(v_c - v_u)\big],\quad s = 4,\ N = 50"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("default", {}, representative=True),
    )


@register
class FluxbV0(FluxBaseMethod):
    name = "fluxb_v0"
    title = "V0: the original model on vLLM-Omni"
    paper = "vLLM-Omni 0.26 with every optimisation off"
    axis = "base"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\big[v_u + s\,(v_c - v_u)\big],\quad s = 4,\ N = 50"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("default", {}, representative=True),
    )


@register
class FluxbSteps(FluxBaseMethod):
    name = "fluxb_steps"
    title = "Fewer steps: the step-reduction line"
    paper = "8 to 40 uniform steps instead of 50"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"N: 50 \to n,\quad n \in \{40, 30, 25, 20, 16, 12, 10, 8\}"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("s40", {"sampling_params": {"num_inference_steps": 40}}),
        Variant("s30", {"sampling_params": {"num_inference_steps": 30}}),
        Variant("s25", {"sampling_params": {"num_inference_steps": 25}}),
        Variant("s20", {"sampling_params": {"num_inference_steps": 20}}, representative=True),
        Variant("s16", {"sampling_params": {"num_inference_steps": 16}}),
        Variant("s12", {"sampling_params": {"num_inference_steps": 12}}),
        Variant("s10", {"sampling_params": {"num_inference_steps": 10}}),
        Variant("s8", {"sampling_params": {"num_inference_steps": 8}}),
    )


@register
class FluxbGuidance(FluxBaseMethod):
    name = "fluxb_guidance"
    title = "Guidance truncation: the negative branch in the first K steps only"
    paper = "Applying Guidance in a Limited Interval (NeurIPS 2024)"
    arxiv = "2404.07724"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"v = \begin{cases} v_u + s\,(v_c - v_u), & i < K \\ v_c, & i \ge K \end{cases}"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFFFFFFSSSSSSSSSSSSSSSSSSSSSSSSS")
    variants = (
        Variant("first25", {"sampling_params": {"guidance_steps": 25}}, representative=True),
        Variant("first10", {"sampling_params": {"guidance_steps": 10}}),
        Variant("first5", {"sampling_params": {"guidance_steps": 5}}),
        Variant("passthrough", {"sampling_params": {"guidance_steps": 50}}),
    )


@register
class FluxbCompile(FluxBaseMethod):
    name = "fluxb_compile"
    title = "torch.compile"
    paper = "regional compilation, per shape or with dynamic shapes"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\big[v_u + s\,(v_c - v_u)\big],\quad s = 4,\ N = 50"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
    run_args = ("--warmup-per-shape", "--shape-prime-runs", "1")  # compile every image shape before the timed samples
    variants = (
        Variant("regional_dynamic", {"backend_kwargs": {"diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False}}, representative=True),
        Variant("regional_static", {"backend_kwargs": {"diffusion_compile_dynamic": False,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False}}),
    )


@register
class FluxbFp8(FluxBaseMethod):
    name = "fluxb_fp8"
    title = "FP8 weights"
    paper = "the transformer in 8-bit floating point"
    axis = "model"
    factors = ("P",)
    backend = "vllm_omni"
    formula = r"W \to \mathrm{FP8}(W)"
    diagram = grid(50, "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ",
                   "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ")
    variants = (
        Variant("flat", {"backend_kwargs": {"diffusion_quantization_config": {"activation_scheme": "dynamic",
                                                                      "is_checkpoint_fp8_serialized": False,
                                                                      "method": "fp8"}}}, representative=True),
        Variant("dynamic", {"backend_kwargs": {"quantization_config": {"transformer": {"activation_scheme": "dynamic",
                                                                            "method": "fp8"},
                                                            "vae": None}}}),
    )


@register
class FluxbTeacache(FluxBaseMethod):
    name = "fluxb_teacache"
    title = "TeaCache"
    paper = "Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model (CVPR 2025)"
    arxiv = "2411.19108"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\text{skip step } i \iff \textstyle\sum \mathrm{rel\_L1}(x_i, x_{i-1}) < \delta"
    diagram = grid(50, "FFFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFR",
                   "FFFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFR", illustrative=True)
    variants = (
        Variant("t010", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.1}}}, representative=True),
        Variant("t005", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.05}}}),
        Variant("t020", {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.2}}}),
    )


@register
class FluxbCacheDit(FluxBaseMethod):
    name = "fluxb_cache_dit"
    title = "cache-dit (DBCache)"
    paper = "cache-dit: Dual Block Cache"
    axis = "model"
    factors = ("N", "L")
    backend = "vllm_omni"
    formula = r"\text{reuse} \iff \lVert r_i - r_{i-1}\rVert / \lVert r_{i-1}\rVert < \delta"
    diagram = grid(50, "FFFFFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRF",
                   "FFFFFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRF", illustrative=True)
    variants = (
        Variant("t012", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": False,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}, representative=True),
    )


@register
class FluxbCachescope(FluxBaseMethod):
    name = "fluxb_cachescope"
    title = "CacheScope: online allocation of exact computes"
    paper = "CacheScope: Exact-Compute Allocation for Training-Free Diffusion Acceleration"
    arxiv = "2610.12530"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"s_t = \frac{\Delta y_t}{\Delta x_t + \epsilon},\quad \Delta u_t = \frac{\overline{|u_t - u_{t-1}|}}{\overline{|u_{t-1}|} + \epsilon},\quad A_t = A_{t-1} + s_t,\ \text{exact} \iff A_t \ge \tau,\quad \text{else } \hat r_t = r_{t_1} + \gamma_t\,(r_{t_2} - r_{t_1}),\ \gamma_t \in [1, 1.5]"
    diagram = grid(50, "FFFFFFRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRF",
                   "FFFFFFRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRF", illustrative=True)
    variants = (
        Variant("f33", {"backend_kwargs": {"cache_scope": {"eps": 1e-06,
                                                    "gamma_max": 1.5,
                                                    "mode": "adaptive",
                                                    "probe_depth": 1,
                                                    "retention_ratio": 0.1,
                                                    "signal": "ratio",
                                                    "tail_steps": 1,
                                                    "tau": 16.025471259116298}}}, representative=True),
        Variant("f50", {"backend_kwargs": {"cache_scope": {"eps": 1e-06,
                                                    "gamma_max": 1.5,
                                                    "mode": "adaptive",
                                                    "probe_depth": 1,
                                                    "retention_ratio": 0.1,
                                                    "signal": "ratio",
                                                    "tail_steps": 1,
                                                    "tau": 7.753971349340419}}}),
        Variant("f25", {"backend_kwargs": {"cache_scope": {"eps": 1e-06,
                                                    "gamma_max": 1.5,
                                                    "mode": "adaptive",
                                                    "probe_depth": 1,
                                                    "retention_ratio": 0.1,
                                                    "signal": "ratio",
                                                    "tail_steps": 1,
                                                    "tau": 28.000555368634224}}}),
        Variant("passthrough", {"backend_kwargs": {"cache_scope": {"eps": 1e-06,
                                                    "gamma_max": 1.5,
                                                    "mode": "trace",
                                                    "probe_depth": 1,
                                                    "retention_ratio": 0.1,
                                                    "signal": "ratio",
                                                    "tail_steps": 1}}}),
    )


@register
class FluxbCombo(FluxBaseMethod):
    name = "fluxb_combo"
    title = "Fewer steps x guidance truncation"
    paper = "fewer steps, guided in the first half only"
    axis = "model"
    factors = ("N", "B")
    backend = "diffusers"
    formula = r"N: 50 \to n,\quad v = v_c \ \text{for}\ i \ge n/2"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFSSSSSSSSSS")
    variants = (
        Variant("s20_first10", {"sampling_params": {"guidance_steps": 10, "num_inference_steps": 20}}, representative=True),
        Variant("s25_first12", {"sampling_params": {"guidance_steps": 12, "num_inference_steps": 25}}),
        Variant("s16_first8", {"sampling_params": {"guidance_steps": 8, "num_inference_steps": 16}}),
    )


@register
class FluxbStepsControl(FluxBaseMethod):
    name = "fluxb_steps_control"
    title = "Fewer steps: same forwards as the stacks"
    paper = "plain step reduction with the forwards of each stack"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"N: 50 \to n,\quad n \approx 50 / \text{speedup}"
    diagram = grid(15, "FFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFF")
    variants = (
        Variant("s15", {"sampling_params": {"num_inference_steps": 15}}, representative=True),
        Variant("s18", {"sampling_params": {"num_inference_steps": 18}}),
        Variant("s11", {"sampling_params": {"num_inference_steps": 11}}),
        Variant("s22", {"sampling_params": {"num_inference_steps": 22}}),
        Variant("s26", {"sampling_params": {"num_inference_steps": 26}}),
        Variant("s29", {"sampling_params": {"num_inference_steps": 29}}),
        Variant("s32", {"sampling_params": {"num_inference_steps": 32}}),
        Variant("s37", {"sampling_params": {"num_inference_steps": 37}}),
        Variant("s38", {"sampling_params": {"num_inference_steps": 38}}),
        Variant("s42", {"sampling_params": {"num_inference_steps": 42}}),
    )


@register
class FluxbComboCompile(FluxBaseMethod):
    name = "fluxb_combo_compile"
    title = "20 steps x compilation"
    paper = "regional compilation with dynamic shapes, 20 steps"
    axis = "runtime"
    factors = ("G", "N")
    backend = "vllm_omni"
    formula = r"N: 50 \to 20"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFF")
    run_args = ("--warmup-per-shape", "--shape-prime-runs", "1")  # compile every image shape before the timed samples
    variants = (
        Variant("s20", {"backend_kwargs": {"diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False},
                 "sampling_params": {"num_inference_steps": 20}}, representative=True),
    )


@register
class FluxbStepsRuntime(FluxBaseMethod):
    name = "fluxb_steps_runtime"
    title = "Fewer steps on vLLM-Omni"
    paper = "the step-count controls of the compiled stacks"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"N: 50 \to 20"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("s20", {"sampling_params": {"num_inference_steps": 20}}, representative=True),
        Variant("s16", {"sampling_params": {"num_inference_steps": 16}}),
        Variant("s25", {"sampling_params": {"num_inference_steps": 25}}),
    )


@register
class FluxbStack(FluxBaseMethod):
    name = "fluxb_stack"
    title = "Fewer steps x compilation x one GPU per guidance branch"
    paper = "regional compilation, the two guidance branches on two GPUs, fewer steps"
    axis = "runtime"
    factors = ("G", "N", "B")
    backend = "vllm_omni"
    formula = r"N: 50 \to n,\quad \text{2 GPUs}"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFF", split=2)
    run_args = ("--warmup-per-shape", "--shape-prime-runs", "1")  # compile every image shape before the timed samples
    variants = (
        Variant("s20", {"backend_kwargs": {"cfg_parallel_size": 2,
                                    "diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False,
                                    "num_gpus": 2},
                 "sampling_params": {"num_inference_steps": 20}}, representative=True),
        Variant("s16", {"backend_kwargs": {"cfg_parallel_size": 2,
                                    "diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False,
                                    "num_gpus": 2},
                 "sampling_params": {"num_inference_steps": 16}}),
        Variant("s12", {"backend_kwargs": {"cfg_parallel_size": 2,
                                    "diffusion_compile_dynamic": True,
                                    "diffusion_compile_granularity": "regional",
                                    "enforce_eager": False,
                                    "num_gpus": 2},
                 "sampling_params": {"num_inference_steps": 12}}),
    )


@register
class FluxbDistilled(FluxBaseMethod):
    name = "fluxb_distilled"
    title = "The 4-step distilled model of the same family"
    paper = "FLUX.2-klein-9B: steps and guidance distilled (4 steps, one forward each)"
    axis = "model"
    factors = ("N", "B")
    backend = "diffusers"
    formula = r"N: 50 \to 4,\quad s: 4 \to 1"
    diagram = grid(4, "FFFF")
    variants = (
        Variant("steps4", {"model_path": "black-forest-labs/FLUX.2-klein-9B",
                 "sampling_params": {"num_inference_steps": 4, "guidance_scale": 1.0},
                 "experiment_track": "standard_4step"}, representative=True),
    )


@register
class FluxbTokens(FluxBaseMethod):
    name = "fluxb_tokens"
    title = "Shorter text"
    paper = "max_sequence_length 512 -> 256 or 128"
    axis = "model"
    factors = ("T",)
    backend = "vllm_omni"
    formula = r"T_{\text{text}}: 512 \to 256,\ 128"
    diagram = grid(50, "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP",
                   "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP")
    variants = (
        Variant("s256", {"sampling_params": {"max_sequence_length": 256}}, representative=True),
        Variant("s128", {"sampling_params": {"max_sequence_length": 128}}),
    )


@register
class FluxbTaylorseer(FluxBaseMethod):
    name = "fluxb_taylorseer"
    title = "TaylorSeer (through cache-dit)"
    paper = "From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers (ICCV 2025)"
    arxiv = "2503.06923"
    axis = "model"
    factors = ("N", "L")
    backend = "vllm_omni"
    formula = r"F(t+k) \approx F(t) + \sum_{i=1}^{m}\frac{\Delta^{i}F(t)}{i!\,N^{i}}\,k^{i}"
    diagram = grid(50, "FFFFFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTF",
                   "FFFFFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTF", illustrative=True)
    variants = (
        Variant("default", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": True,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}, representative=True),
    )


@register
class FluxbMagcache(FluxBaseMethod):
    name = "fluxb_magcache"
    title = "MagCache as vLLM-Omni runs it"
    paper = "MagCache: Fast Video Generation with Magnitude-Aware Cache"
    arxiv = "2506.09045"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\gamma_t = \frac{\lVert r_t\rVert}{\lVert r_{t-1}\rVert},\quad E = \sum \big|1 - \textstyle\prod \gamma\big| < \tau,\ k \le K \Rightarrow r_t \approx r_{\text{last}}"
    diagram = grid(50, "FFFFFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFR",
                   "FFFFFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFR", illustrative=True)
    variants = (
        Variant("default", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bc_magcache_ratios_100.json",
                                                     "calibration_artifact_sha256": "a618b608b23a73efec43e1f9a37ae8279824084343ee6ce0976f204aa064f153",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.03396, 1.09755, 1.03577, 1.05305,
                                                                    1.03612, 1.08415, 1.04012, 1.06864, 1.04215,
                                                                    1.04597, 1.04332, 1.05303, 1.04224, 1.04564,
                                                                    1.04178, 1.03909, 1.04229, 1.03556, 1.04095,
                                                                    1.03407, 1.03933, 1.03654, 1.03782, 1.0307,
                                                                    1.03758, 1.03333, 1.03763, 1.03086, 1.03726,
                                                                    1.0348, 1.03739, 1.02115, 1.03789, 1.04442,
                                                                    1.03851, 1.04723, 1.03977, 1.03647, 1.04007,
                                                                    1.05513, 1.03982, 1.04381, 1.03988, 1.06296,
                                                                    1.03985, 1.05608, 1.03985, 1.05136, 1.04001,
                                                                    1.05944, 1.04023, 1.0611, 1.04086, 1.06475,
                                                                    1.0409, 1.06201, 1.04078, 1.0676, 1.04097,
                                                                    1.06479, 1.04148, 1.07178, 1.0415, 1.07346,
                                                                    1.04119, 1.07299, 1.04101, 1.07534, 1.0411,
                                                                    1.07911, 1.04122, 1.07971, 1.04107, 1.08347,
                                                                    1.04073, 1.0799, 1.04041, 1.09135, 1.04109,
                                                                    1.09129, 1.04134, 1.09568, 1.04185, 1.09485,
                                                                    1.04254, 1.08357, 1.04277, 1.09918, 1.04369,
                                                                    1.09838, 1.04895, 1.09581, 1.05015, 1.11961,
                                                                    1.04927, 1.15286, 1.04762, 1.26744, 1.04576],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 100}}}, representative=True),
        Variant("k1", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bc_magcache_ratios_100.json",
                                                     "calibration_artifact_sha256": "a618b608b23a73efec43e1f9a37ae8279824084343ee6ce0976f204aa064f153",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 1,
                                                     "mag_ratios": [1.0, 1.03396, 1.09755, 1.03577, 1.05305,
                                                                    1.03612, 1.08415, 1.04012, 1.06864, 1.04215,
                                                                    1.04597, 1.04332, 1.05303, 1.04224, 1.04564,
                                                                    1.04178, 1.03909, 1.04229, 1.03556, 1.04095,
                                                                    1.03407, 1.03933, 1.03654, 1.03782, 1.0307,
                                                                    1.03758, 1.03333, 1.03763, 1.03086, 1.03726,
                                                                    1.0348, 1.03739, 1.02115, 1.03789, 1.04442,
                                                                    1.03851, 1.04723, 1.03977, 1.03647, 1.04007,
                                                                    1.05513, 1.03982, 1.04381, 1.03988, 1.06296,
                                                                    1.03985, 1.05608, 1.03985, 1.05136, 1.04001,
                                                                    1.05944, 1.04023, 1.0611, 1.04086, 1.06475,
                                                                    1.0409, 1.06201, 1.04078, 1.0676, 1.04097,
                                                                    1.06479, 1.04148, 1.07178, 1.0415, 1.07346,
                                                                    1.04119, 1.07299, 1.04101, 1.07534, 1.0411,
                                                                    1.07911, 1.04122, 1.07971, 1.04107, 1.08347,
                                                                    1.04073, 1.0799, 1.04041, 1.09135, 1.04109,
                                                                    1.09129, 1.04134, 1.09568, 1.04185, 1.09485,
                                                                    1.04254, 1.08357, 1.04277, 1.09918, 1.04369,
                                                                    1.09838, 1.04895, 1.09581, 1.05015, 1.11961,
                                                                    1.04927, 1.15286, 1.04762, 1.26744, 1.04576],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 100}}}),
        Variant("calibrate", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"mag_calibrate": True,
                                                     "mag_max_skip_steps": 1,
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 100}}}),
    )


@register
class FluxbCfgParallel(FluxBaseMethod):
    name = "fluxb_cfg_parallel"
    title = "CFG parallel: one guidance branch per GPU"
    paper = "vLLM-Omni CFG parallel on two GPUs"
    axis = "runtime"
    factors = ("G", "B")
    backend = "vllm_omni"
    formula = r"t_{\text{CFG-par}} \approx \max(t_c, t_u) + t_{\text{comm}}"
    diagram = grid(50, "UUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUU",
                   "UUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUU", split=2)
    variants = (
        Variant("c2", {"backend_kwargs": {"cfg_parallel_size": 2, "num_gpus": 2}}, representative=True),
    )


@register
class FluxbInt8(FluxBaseMethod):
    name = "fluxb_int8"
    title = "INT8 weights"
    paper = "vLLM-Omni DiffusionInt8Config (W8A8)"
    axis = "model"
    factors = ("P",)
    backend = "vllm_omni"
    formula = r"q_x = \mathrm{round}(x / s_x),\ s_x = \tfrac{\max|x|}{127};\quad y \approx s_x s_w\,(q_x\, q_w^{\top})"
    diagram = grid(50, "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ",
                   "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ")
    variants = (
        Variant("default", {"backend_kwargs": {"diffusion_quantization_config": {"activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False,
                                                                      "method": "int8"}}}, representative=True),
    )


@register
class FluxbAttention(FluxBaseMethod):
    name = "fluxb_attention"
    title = "cuDNN attention"
    paper = "the cuDNN backend of torch SDPA"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"\mathrm{softmax}(QK^{\top}/\sqrt{d})\,V"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("cudnn", {"backend_kwargs": {"diffusion_attention_backend": "CUDNN_ATTN"}}, representative=True),
    )


@register
class FluxbAdaptive(FluxBaseMethod):
    name = "fluxb_adaptive"
    title = "Adaptive guidance: stop once the two branches agree"
    paper = "Adaptive Guidance: Training-free Acceleration of Conditional Diffusion Models (AAAI 2025)"
    arxiv = "2312.12487"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"\cos(v_c, v_u) \ge \gamma \text{ at step } t \Rightarrow v_s = v_c\ (s > t),\quad \text{else } v_s = v_u + 4\,(v_c - v_u)"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS", illustrative=True)
    variants = (
        Variant("g0990", {"sampling_params": {"guidance_schedule": {"adaptive_gamma": 0.99}}}, representative=True),
        Variant("g0980", {"sampling_params": {"guidance_schedule": {"adaptive_gamma": 0.98}}}),
        Variant("g0995", {"sampling_params": {"guidance_schedule": {"adaptive_gamma": 0.995}}}),
        Variant("passthrough", {"sampling_params": {"guidance_schedule": {"adaptive_gamma": 1.5, "guided_ranges": [[0, 50]]}}}),
    )


@register
class FluxbInterval(FluxBaseMethod):
    name = "fluxb_interval"
    title = "Guidance in an interval of the steps"
    paper = "Applying Guidance in a Limited Interval Improves Sample and Distribution Quality (NeurIPS 2024)"
    arxiv = "2404.07724"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"v = \begin{cases} v_u + 4\,(v_c - v_u), & a \le i < b \\ v_c, & \text{otherwise} \end{cases}"
    diagram = grid(50, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "SSSSSSSSSSSSSSSSSSSSSSSSSFFFFFFFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("last25", {"sampling_params": {"guidance_schedule": {"guided_ranges": [[25, 50]]}}}, representative=True),
        Variant("i2_25", {"sampling_params": {"guidance_schedule": {"guided_ranges": [[2, 25]]}}}),
        Variant("i5_30", {"sampling_params": {"guidance_schedule": {"guided_ranges": [[5, 30]]}}}),
        Variant("first25_every2nd", {"sampling_params": {"guidance_schedule": {"guided_ranges": [[0, 26], [27, 28], [29, 30], [31, 32],
                                                                             [33, 34], [35, 36], [37, 38], [39, 40],
                                                                             [41, 42], [43, 44], [45, 46], [47, 48],
                                                                             [49, 50]]}}}),
    )


@register
class FluxbMagcacheBranch(FluxBaseMethod):
    name = "fluxb_magcache_branch"
    title = "MagCache with its own state per guidance branch"
    paper = "MagCache (2506.09045), on image-token residuals, one state per branch"
    arxiv = "2506.09045"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\gamma_t = \frac{\lVert r_t\rVert}{\lVert r_{t-1}\rVert},\quad E = \sum \big|1 - \textstyle\prod \gamma\big| < \tau,\ k \le K \Rightarrow r^{b}_t \approx r^{b}_{\text{last}},\ b \in \{c, u\}"
    diagram = grid(50, "FFFFFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFR",
                   "FFFFFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFR", illustrative=True)
    variants = (
        Variant("e005k1", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 1,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.05,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("e006k3", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 3,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.06,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}, representative=True),
        Variant("e012k3", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 3,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.12,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("passthrough", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 1e-06,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("e003k3", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 3,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.03,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("e006k5", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.06,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("e016k5", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.16,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("e024k5", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": True,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("stockres_e024k5", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bm_magcache_ratios_50.json",
                                                     "calibration_artifact_sha256": "8c062369ceb00754123ed72d6bf3d5c231b7e7bc2e9392cdc2bc95ab247cd109",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.0412, 0.99974, 1.03031, 1.01706, 1.00035,
                                                                    0.99985, 0.99619, 0.987, 0.98238, 0.9803,
                                                                    0.98239, 0.97786, 0.98177, 0.97818, 0.98028,
                                                                    0.96428, 0.98417, 0.98384, 0.97188, 0.98593,
                                                                    0.97504, 0.98363, 0.98226, 0.9769, 0.98218,
                                                                    0.98319, 0.98476, 0.98101, 0.98233, 0.98045,
                                                                    0.98226, 0.9841, 0.98015, 0.97965, 0.98175,
                                                                    0.97929, 0.9803, 0.9752, 0.98042, 0.97781,
                                                                    0.98085, 0.97796, 0.96644, 0.97894, 0.97823,
                                                                    0.97461, 0.99906, 1.03661, 1.17],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch",
                                                        "image_residual": False,
                                                        "uncond_mag_ratios": [1.0, 1.04159, 0.99996, 1.03265,
                                                                              1.01745, 0.99984, 0.99966, 0.99584,
                                                                              0.98651, 0.98207, 0.97997, 0.98228,
                                                                              0.97763, 0.98155, 0.97787, 0.98001,
                                                                              0.96429, 0.98391, 0.98376, 0.97197,
                                                                              0.98577, 0.97496, 0.98373, 0.98229,
                                                                              0.97692, 0.98226, 0.98309, 0.98459,
                                                                              0.98122, 0.98221, 0.98023, 0.98205,
                                                                              0.98415, 0.98019, 0.97947, 0.98159,
                                                                              0.97922, 0.98048, 0.97545, 0.98028,
                                                                              0.97796, 0.98099, 0.97809, 0.96636,
                                                                              0.97907, 0.97884, 0.97565, 1.00011,
                                                                              1.03935, 1.17803]}}}),
        Variant("shared_stock_traced", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bc_magcache_ratios_100.json",
                                                     "calibration_artifact_sha256": "a618b608b23a73efec43e1f9a37ae8279824084343ee6ce0976f204aa064f153",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.03396, 1.09755, 1.03577, 1.05305,
                                                                    1.03612, 1.08415, 1.04012, 1.06864, 1.04215,
                                                                    1.04597, 1.04332, 1.05303, 1.04224, 1.04564,
                                                                    1.04178, 1.03909, 1.04229, 1.03556, 1.04095,
                                                                    1.03407, 1.03933, 1.03654, 1.03782, 1.0307,
                                                                    1.03758, 1.03333, 1.03763, 1.03086, 1.03726,
                                                                    1.0348, 1.03739, 1.02115, 1.03789, 1.04442,
                                                                    1.03851, 1.04723, 1.03977, 1.03647, 1.04007,
                                                                    1.05513, 1.03982, 1.04381, 1.03988, 1.06296,
                                                                    1.03985, 1.05608, 1.03985, 1.05136, 1.04001,
                                                                    1.05944, 1.04023, 1.0611, 1.04086, 1.06475,
                                                                    1.0409, 1.06201, 1.04078, 1.0676, 1.04097,
                                                                    1.06479, 1.04148, 1.07178, 1.0415, 1.07346,
                                                                    1.04119, 1.07299, 1.04101, 1.07534, 1.0411,
                                                                    1.07911, 1.04122, 1.07971, 1.04107, 1.08347,
                                                                    1.04073, 1.0799, 1.04041, 1.09135, 1.04109,
                                                                    1.09129, 1.04134, 1.09568, 1.04185, 1.09485,
                                                                    1.04254, 1.08357, 1.04277, 1.09918, 1.04369,
                                                                    1.09838, 1.04895, 1.09581, 1.05015, 1.11961,
                                                                    1.04927, 1.15286, 1.04762, 1.26744, 1.04576],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 100},
                                    "magcache_branch": {"branch_state": "shared", "image_residual": False}}}),
        Variant("shared_imgres", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"calibration_artifact": "configs/base/bc_magcache_ratios_100.json",
                                                     "calibration_artifact_sha256": "a618b608b23a73efec43e1f9a37ae8279824084343ee6ce0976f204aa064f153",
                                                     "mag_calibrate": False,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_ratios": [1.0, 1.03396, 1.09755, 1.03577, 1.05305,
                                                                    1.03612, 1.08415, 1.04012, 1.06864, 1.04215,
                                                                    1.04597, 1.04332, 1.05303, 1.04224, 1.04564,
                                                                    1.04178, 1.03909, 1.04229, 1.03556, 1.04095,
                                                                    1.03407, 1.03933, 1.03654, 1.03782, 1.0307,
                                                                    1.03758, 1.03333, 1.03763, 1.03086, 1.03726,
                                                                    1.0348, 1.03739, 1.02115, 1.03789, 1.04442,
                                                                    1.03851, 1.04723, 1.03977, 1.03647, 1.04007,
                                                                    1.05513, 1.03982, 1.04381, 1.03988, 1.06296,
                                                                    1.03985, 1.05608, 1.03985, 1.05136, 1.04001,
                                                                    1.05944, 1.04023, 1.0611, 1.04086, 1.06475,
                                                                    1.0409, 1.06201, 1.04078, 1.0676, 1.04097,
                                                                    1.06479, 1.04148, 1.07178, 1.0415, 1.07346,
                                                                    1.04119, 1.07299, 1.04101, 1.07534, 1.0411,
                                                                    1.07911, 1.04122, 1.07971, 1.04107, 1.08347,
                                                                    1.04073, 1.0799, 1.04041, 1.09135, 1.04109,
                                                                    1.09129, 1.04134, 1.09568, 1.04185, 1.09485,
                                                                    1.04254, 1.08357, 1.04277, 1.09918, 1.04369,
                                                                    1.09838, 1.04895, 1.09581, 1.05015, 1.11961,
                                                                    1.04927, 1.15286, 1.04762, 1.26744, 1.04576],
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 100},
                                    "magcache_branch": {"branch_state": "shared", "image_residual": True}}}),
        Variant("calibrate", {"backend_kwargs": {"cache_backend": "mag_cache",
                                    "cache_config": {"mag_calibrate": True,
                                                     "mag_max_skip_steps": 5,
                                                     "mag_retention_ratio": 0.1,
                                                     "mag_threshold": 0.24,
                                                     "num_inference_steps": 50},
                                    "magcache_branch": {"branch_state": "per_branch", "image_residual": True}}}),
    )


@register
class FluxbTeacacheBranch(FluxBaseMethod):
    name = "fluxb_teacache_branch"
    title = "TeaCache with its own state per guidance branch"
    paper = "TeaCache with transformer.do_true_cfg"
    arxiv = "2411.19108"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"\text{skip call } i \text{ of branch } b \iff \textstyle\sum \mathrm{poly}(\mathrm{rel\_L1}(x^b_i, x^b_{i-1})) < \delta"
    diagram = grid(50, "FFFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFR",
                   "FFFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFRFR", illustrative=True)
    variants = (
        Variant("t010", {"backend_kwargs": {"cache_backend": "tea_cache",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"rel_l1_thresh": 0.1}}}),
        Variant("t020", {"backend_kwargs": {"cache_backend": "tea_cache",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"rel_l1_thresh": 0.2}}}, representative=True),
        Variant("passthrough", {"backend_kwargs": {"cache_backend": "tea_cache",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"rel_l1_thresh": 1e-06}}}),
        Variant("shared_t020_traced", {"backend_kwargs": {"cache_backend": "tea_cache",
                                    "cache_branch": {"branch_state": "shared"},
                                    "cache_config": {"rel_l1_thresh": 0.2}}}),
    )


@register
class FluxbCacheDitBranch(FluxBaseMethod):
    name = "fluxb_cache_dit_branch"
    title = "cache-dit with one context per guidance branch"
    paper = "cache-dit DBCache with has_separate_cfg=True"
    axis = "model"
    factors = ("N", "L")
    backend = "vllm_omni"
    formula = r"\text{reuse}^b \iff \lVert r^b_i - r^b_{i-1}\rVert / \lVert r^b_{i-1}\rVert < \delta"
    diagram = grid(50, "FFFFFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRF",
                   "FFFFFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRFRRF", illustrative=True)
    variants = (
        Variant("t012", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": False,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}, representative=True),
        Variant("passthrough", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": False,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 1e-06,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}),
        Variant("shared_t012_traced", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_branch": {"branch_state": "shared"},
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": False,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}),
    )


@register
class FluxbTaylorseerBranch(FluxBaseMethod):
    name = "fluxb_taylorseer_branch"
    title = "TaylorSeer with one context per guidance branch"
    paper = "TaylorSeer through cache-dit with has_separate_cfg=True"
    arxiv = "2503.06923"
    axis = "model"
    factors = ("N", "L")
    backend = "vllm_omni"
    formula = r"F(t+k) \approx F(t) + \sum_{i=1}^{m}\frac{\Delta^{i}F(t)}{i!\,N^{i}}\,k^{i}"
    diagram = grid(50, "FFFFFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTF",
                   "FFFFFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTFTTF", illustrative=True)
    variants = (
        Variant("default", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": True,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 0.12,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}, representative=True),
        Variant("passthrough", {"backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_branch": {"branch_state": "per_branch"},
                                    "cache_config": {"Bn_compute_blocks": 0,
                                                     "Fn_compute_blocks": 1,
                                                     "enable_taylorseer": True,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "max_warmup_steps": 4,
                                                     "residual_diff_threshold": 1e-06,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic",
                                                     "taylorseer_order": 1},
                                    "enable_cache_dit_summary": True}}),
    )


@register
class FluxbReal(FluxBaseMethod):
    name = "fluxb_real"
    title = "ReAL: adaptive step sizes with a shared lookahead"
    paper = "ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead"
    arxiv = "2609.33202"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"x_{i+k} = z_i + (\sigma_{i+k}-\sigma_{i+1})\,w_i,\quad \text{accept } k \iff r_{\text{loc}} \le q_{\text{loc}},\ r_{\text{seg}}(k) \le q_{\text{seg}}"
    diagram = grid(50, "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF",
                   "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF", illustrative=True)
    variants = (
        Variant("off", {"sampling_params": {"real_sampler": {"force_fallback": True, "max_span": 12}}}),
        Variant("k12_l005_s010", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.05, "q_seg": 0.1}}}),
        Variant("k12_l0125_s025", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25}}}),
        Variant("k12_l0175_s035", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.175, "q_seg": 0.35}}}),
        Variant("k12_l025_s050", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}}}),
        Variant("k12_l035_s070", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.35, "q_seg": 0.7}}}, representative=True),
        Variant("k12_l050_s100", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.5, "q_seg": 1.0}}}),
        Variant("k12_l075_s150", {"sampling_params": {"real_sampler": {"max_span": 12, "q_loc": 0.75, "q_seg": 1.5}}}),
    )


@register
class FluxbRegione(FluxBaseMethod):
    name = "fluxb_regione"
    title = "RegionE: region-aware generation"
    paper = "RegionE: Adaptive Region-Aware Generation for Efficient Image Editing"
    arxiv = "2510.25590"
    axis = "model"
    factors = ("T", "N")
    backend = "diffusers"
    formula = r"x_{t_b}[U] = x_{t_s}[U] - (t_s - t_b)\, v_{t_s}[U],\quad v_t[E] = \mathrm{DiT}\big([X_P, X_E];\ K^C_{U,I}, V^C_{U,I}\big)\ \text{or}\ v_{t_c}[E]\cdot\gamma_t (1-\Delta t)"
    diagram = grid(50, "FFFFFFFFFPPPPPPPPPPPPPPPPFPPPPPPPPPPPPPPPPPPPPFFFF",
                   "FFFFFFFFFPPPPPPPPPPPPPPPPFPPPPPPPPPPPPPPPPPPPPFFFF", illustrative=True)
    variants = (
        Variant("paper", {"backend_kwargs": {"region_e": {"cache_threshold": 0.04,
                                                 "erosion_dilation": True,
                                                 "gamma": [0.8937, 0.8963, 0.9292, 0.9693, 0.9863, 0.9768, 0.9975,
                                                           0.9983, 0.9946, 0.9974, 0.9974, 0.9994, 1.0009, 0.9995,
                                                           1.0015, 1.0063, 1.0009, 1.002, 1.007, 0.9999, 1.0065,
                                                           1.0066, 1.0028, 1.0074, 1.0073, 1.0058, 1.0101, 1.0082,
                                                           1.0103, 1.008, 1.0091, 1.0129, 1.0113, 1.0141, 1.0136,
                                                           1.0162, 1.0163, 1.0195, 1.0198, 1.0225, 1.025, 1.0291,
                                                           1.0316, 1.0371, 1.045, 1.0469, 1.0565, 1.0555, 1.0257],
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.6,
                                                 "warmup_step": 9}}}, representative=True),
        Variant("paper093", {"backend_kwargs": {"region_e": {"cache_threshold": 0.04,
                                                 "erosion_dilation": True,
                                                 "gamma": [0.8937, 0.8963, 0.9292, 0.9693, 0.9863, 0.9768, 0.9975,
                                                           0.9983, 0.9946, 0.9974, 0.9974, 0.9994, 1.0009, 0.9995,
                                                           1.0015, 1.0063, 1.0009, 1.002, 1.007, 0.9999, 1.0065,
                                                           1.0066, 1.0028, 1.0074, 1.0073, 1.0058, 1.0101, 1.0082,
                                                           1.0103, 1.008, 1.0091, 1.0129, 1.0113, 1.0141, 1.0136,
                                                           1.0162, 1.0163, 1.0195, 1.0198, 1.0225, 1.025, 1.0291,
                                                           1.0316, 1.0371, 1.045, 1.0469, 1.0565, 1.0555, 1.0257],
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.93,
                                                 "warmup_step": 9}}}),
        Variant("s28", {"backend_kwargs": {"region_e": {"cache_threshold": 0.04,
                                                 "erosion_dilation": True,
                                                 "gamma": [0.8186, 0.901, 0.9523, 1.0031, 0.9862, 0.9964, 0.9893,
                                                           1.0034, 1.0014, 1.0023, 1.0082, 1.0057, 1.0097, 1.0096,
                                                           1.0141, 1.0129, 1.0141, 1.0182, 1.021, 1.0259, 1.0308,
                                                           1.035, 1.0424, 1.0547, 1.07, 1.0964, 1.1304],
                                                 "post_step": 2,
                                                 "refresh_step": [16],
                                                 "threshold": 0.6,
                                                 "warmup_step": 6}},
                 "sampling_params": {"num_inference_steps": 28}}),
        Variant("off", {"backend_kwargs": {"region_e": {"enabled": False}}}),
        Variant("off_s28", {"backend_kwargs": {"region_e": {"enabled": False}}, "sampling_params": {"num_inference_steps": 28}}),
        Variant("cal_eta080", {"backend_kwargs": {"region_e": {"cache_threshold": 0.0,
                                                 "erosion_dilation": True,
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.8,
                                                 "warmup_step": 9}}}),
        Variant("cal_eta088", {"backend_kwargs": {"region_e": {"cache_threshold": 0.0,
                                                 "erosion_dilation": True,
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.88,
                                                 "warmup_step": 9}}}),
        Variant("cal_eta093", {"backend_kwargs": {"region_e": {"cache_threshold": 0.0,
                                                 "erosion_dilation": True,
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.93,
                                                 "warmup_step": 9}}}),
        Variant("cal_eta060_avd", {"backend_kwargs": {"region_e": {"cache_threshold": 0.04,
                                                 "erosion_dilation": True,
                                                 "gamma": [0.8937, 0.8963, 0.9292, 0.9693, 0.9863, 0.9768, 0.9975,
                                                           0.9983, 0.9946, 0.9974, 0.9974, 0.9994, 1.0009, 0.9995,
                                                           1.0015, 1.0063, 1.0009, 1.002, 1.007, 0.9999, 1.0065,
                                                           1.0066, 1.0028, 1.0074, 1.0073, 1.0058, 1.0101, 1.0082,
                                                           1.0103, 1.008, 1.0091, 1.0129, 1.0113, 1.0141, 1.0136,
                                                           1.0162, 1.0163, 1.0195, 1.0198, 1.0225, 1.025, 1.0291,
                                                           1.0316, 1.0371, 1.045, 1.0469, 1.0565, 1.0555, 1.0257],
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.6,
                                                 "warmup_step": 9}}}),
        Variant("cal_eta070_avd", {"backend_kwargs": {"region_e": {"cache_threshold": 0.04,
                                                 "erosion_dilation": True,
                                                 "gamma": [0.8937, 0.8963, 0.9292, 0.9693, 0.9863, 0.9768, 0.9975,
                                                           0.9983, 0.9946, 0.9974, 0.9974, 0.9994, 1.0009, 0.9995,
                                                           1.0015, 1.0063, 1.0009, 1.002, 1.007, 0.9999, 1.0065,
                                                           1.0066, 1.0028, 1.0074, 1.0073, 1.0058, 1.0101, 1.0082,
                                                           1.0103, 1.008, 1.0091, 1.0129, 1.0113, 1.0141, 1.0136,
                                                           1.0162, 1.0163, 1.0195, 1.0198, 1.0225, 1.025, 1.0291,
                                                           1.0316, 1.0371, 1.045, 1.0469, 1.0565, 1.0555, 1.0257],
                                                 "post_step": 4,
                                                 "refresh_step": [26],
                                                 "threshold": 0.7,
                                                 "warmup_step": 9}}}),
    )
