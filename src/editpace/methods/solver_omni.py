"""Higher-order sampling on vLLM-Omni."""
from __future__ import annotations

from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class SolverOmni(ConfigMethod):
    name = "solver_omni"
    title = "UniPC x compilation x INT8 at the same number of evaluations"
    paper = "UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models"
    arxiv = "2302.04867"
    axis = "runtime"
    factors = ("G", "N", "B", "L", "P")
    backend = "vllm_omni"
    formula = r"x_{i+1} = \tfrac{\sigma_{i+1}}{\sigma_i}x_i + \alpha_{i+1}(1-e^{-h_i})\big[\hat x_0^{(i)} + \tfrac{\rho_1}{r_i}(\hat x_0^{(i)} - \hat x_0^{(i-1)}) + \rho_2(\hat x_0^{(i+1)} - \hat x_0^{(i)})\big],\quad \hat x_0 = x - \sigma v_\theta,\ h_i = \lambda_{i+1}-\lambda_i,\ r_i = h_{i-1}/h_i"
    diagram = grid(10, "QQQQQQQQQQ",
                   "QQQQQQQQQQ")
    variants = (
        Variant("euler_s40", {"flow_solver_omni": {"name": "euler"}},
                base="v0:default"),
        Variant("unipc_e8_c1_int8", {"flow_solver_omni": {"name": "unipc"}},
                base="steps_omni_stack:s8_c1_int8"),
        Variant("unipc_e10_c1_int8", {"flow_solver_omni": {"name": "unipc"}},
                base="steps_omni_stack:s10_c1_int8", representative=True),
        Variant("unipc_e12_c1_int8", {"flow_solver_omni": {"name": "unipc"}},
                base="steps_omni_stack:s12_c1_int8"),
        Variant("unipc_e10_c1_int8_cut5", {"flow_solver_omni": {"name": "unipc"}, "guidance_omni": {"uncond_ranges": [[0, 5]]}},
                base="steps_omni_stack:s10_c1_int8"),
        Variant("unipc_e10_c1_int8_cachedit", {"flow_solver_omni": {"name": "unipc"},
                 "backend_kwargs": {"cache_backend": "cache_dit",
                                    "cache_config": {"Fn_compute_blocks": 1,
                                                     "Bn_compute_blocks": 0,
                                                     "max_warmup_steps": 4,
                                                     "max_cached_steps": -1,
                                                     "max_continuous_cached_steps": 2,
                                                     "residual_diff_threshold": 0.12,
                                                     "enable_taylorseer": False,
                                                     "taylorseer_order": 1,
                                                     "scm_steps_mask_policy": None,
                                                     "scm_steps_policy": "dynamic"},
                                    "enable_cache_dit_summary": True}},
                base="steps_omni_stack:s10_c1_int8"),
        Variant("unipc_e10_c1_int8_cut5_tea010", {"flow_solver_omni": {"name": "unipc"},
                 "guidance_omni": {"uncond_ranges": [[0, 5]]},
                 "backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.1}}},
                base="steps_omni_stack:s10_c1_int8"),
    )
