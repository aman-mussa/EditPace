"""ReAL on Qwen-Image-Edit-2511 (Diffusers and vLLM-Omni) and Qwen-Image-2.1."""
from __future__ import annotations

from .. import real_sampler  # noqa: F401 - registers its hook
from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class Real(ConfigMethod):
    name = "real"
    title = "ReAL: adaptive step sizes with a shared lookahead"
    paper = "ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead"
    arxiv = "2609.33202"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"x_{t+k} = x_t + \textstyle\sum_{s} \Delta\sigma_s\, \hat v_{\text{lookahead}},\quad \text{accept } k \iff r_{\text{seg}}(k) \le q_{\text{seg}}"
    diagram = grid(40, "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF",
                   "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF", illustrative=True)
    variants = (
        Variant("k12_l0125_s025", {"real_sampler": {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25}}, representative=True),
        Variant("off", {"real_sampler": {"max_span": 12, "q_loc": 0.0, "q_seg": 0.0, "force_fallback": True}}),
        Variant("k12_l005_s010", {"real_sampler": {"max_span": 12, "q_loc": 0.05, "q_seg": 0.1}}),
        Variant("k12_l008_s016", {"real_sampler": {"max_span": 12, "q_loc": 0.08, "q_seg": 0.16}}),
        Variant("k12_l0175_s035", {"real_sampler": {"max_span": 12, "q_loc": 0.175, "q_seg": 0.35}}),
        Variant("k12_l025_s050", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}}),
        Variant("k12_l035_s070", {"real_sampler": {"max_span": 12, "q_loc": 0.35, "q_seg": 0.7}}),
        Variant("k12_l050_s100", {"real_sampler": {"max_span": 12, "q_loc": 0.5, "q_seg": 1.0}}),
        Variant("k8_l005_s010", {"real_sampler": {"max_span": 8, "q_loc": 0.05, "q_seg": 0.1}}),
    )


@register
class Q21Real(ConfigMethod):
    name = "q21_real"
    title = "ReAL: adaptive step sizes with a shared lookahead"
    paper = "ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead"
    arxiv = "2609.33202"
    model = "qwen21"
    axis = "model"
    factors = ("N",)
    backend = "diffusers_qwen21"
    formula = r"x_{i+k} = z_i + (\sigma_{i+k}-\sigma_{i+1})\,w_i,\quad \text{accept } k \iff r_{\text{loc}} \le q_{\text{loc}},\ r_{\text{seg}}(k) \le q_{\text{seg}}"
    diagram = grid(40, "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF",
                   labels=("one branch (no guidance)", "negative branch"), illustrative=True)
    variants = (
        Variant("k12_l0125_s025", {"real_sampler": {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25}}),
        Variant("k12_l0175_s035", {"real_sampler": {"max_span": 12, "q_loc": 0.175, "q_seg": 0.35}}),
        Variant("k12_l025_s050", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}}),
        Variant("k12_l035_s070", {"real_sampler": {"max_span": 12, "q_loc": 0.35, "q_seg": 0.7}}, representative=True),
        Variant("k12_l050_s100", {"real_sampler": {"max_span": 12, "q_loc": 0.5, "q_seg": 1.0}}),
        Variant("k12_l075_s150", {"real_sampler": {"max_span": 12, "q_loc": 0.75, "q_seg": 1.5}}),
        Variant("off", {"real_sampler": {"max_span": 12, "q_loc": 0.35, "q_seg": 0.7, "force_fallback": True}}),
    )


@register
class RealOmni(ConfigMethod):
    name = "real_omni"
    title = "ReAL on vLLM-Omni"
    paper = "ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead"
    arxiv = "2609.33202"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = r"x_{i+k} = z_i + (\sigma_{i+k}-\sigma_{i+1})\,w_i,\quad \text{accept } k \iff r_{\text{loc}} \le q_{\text{loc}},\ r_{\text{seg}}(k) \le q_{\text{seg}}"
    diagram = grid(40, "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF",
                   "FFFFSSFSSSSSFFSSFSSSSSFFSSFSSSSSFFFFFFFF", illustrative=True)
    variants = (
        Variant("k12_l025_s050", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}},
                base="v0:default", representative=True),
        Variant("fallback", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5, "force_fallback": True}},
                base="v0:default"),
        Variant("fallback_c2", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5, "force_fallback": True}},
                base="cfg_parallel:default"),
    )


@register
class RealOmniStack(ConfigMethod):
    name = "real_omni_stack"
    title = "ReAL x compilation x INT8 x 1, 2 or 4 GPUs"
    paper = "ReAL on the 40-step grid with the execution base"
    axis = "runtime"
    factors = ("G", "N", "B", "P")
    backend = "vllm_omni"
    formula = r"t \propto F_{\text{ReAL}} \cdot P \div (G_{\text{compile}} \cdot G_{\text{GPU}})"
    diagram = grid(40, "QQQQSSQSSSSSQQSSQSSSSSQQSSQSSSSSQQQQQQQQ",
                   "QQQQSSQSSSSSQQSSQSSSSSQQSSQSSSSSQQQQQQQQ", illustrative=True)
    variants = (
        Variant("c1", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}},
                base="compile:regional_dynamic"),
        Variant("c1_int8", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
                 "backend_kwargs": {"diffusion_quantization_config": {"method": "int8",
                                                                      "activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False}}},
                base="compile:regional_dynamic", representative=True),
        Variant("c2", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
                 "backend_kwargs": {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}},
                base="compile:regional_dynamic"),
        Variant("c2_int8", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
                 "backend_kwargs": {"num_gpus": 2,
                                    "parallel_config": {"cfg_parallel_size": 2},
                                    "diffusion_quantization_config": {"method": "int8",
                                                                      "activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False}}},
                base="compile:regional_dynamic"),
        Variant("c2u2", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
                 "backend_kwargs": {"num_gpus": 4,
                                    "parallel_config": {"cfg_parallel_size": 2, "ulysses_degree": 2}}},
                base="compile:regional_dynamic"),
        Variant("c2u2_int8", {"real_sampler": {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
                 "backend_kwargs": {"num_gpus": 4,
                                    "parallel_config": {"cfg_parallel_size": 2, "ulysses_degree": 2},
                                    "diffusion_quantization_config": {"method": "int8",
                                                                      "activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False}}},
                base="compile:regional_dynamic"),
    )
