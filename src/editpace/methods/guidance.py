"""Guidance branches on Qwen-Image-Edit-2511 (Diffusers)."""
from __future__ import annotations

from .. import cfg_schedule  # noqa: F401 - registers its hook
from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class CfgTruncation(ConfigMethod):
    name = "cfg_truncation"
    title = "Guidance truncation: the negative branch in the first K steps only"
    paper = "Step AG (2506.08351)"
    arxiv = "2506.08351"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"\hat v_t = \begin{cases} v_u + w\,(v_c - v_u) & t < K \\ v_c & t \ge K \end{cases}"
    diagram = grid(40, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFFFFFFFFFFSSSSSSSSSSSSSSSSSSSS")
    variants = (
        Variant("first30", {"cfg_schedule": {"uncond_ranges": [[0, 30]]}}),
        Variant("first20", {"cfg_schedule": {"uncond_ranges": [[0, 20]]}}, representative=True),
        Variant("first10", {"cfg_schedule": {"uncond_ranges": [[0, 10]]}}),
        Variant("all_diag", {"cfg_schedule": {"diagnostics": True}}),
        Variant("first5", {"cfg_schedule": {"uncond_ranges": [[0, 5]]}}),
        Variant("first10_last1", {"cfg_schedule": {"uncond_ranges": [[0, 10], [39, 40]]}}),
        Variant("last20", {"cfg_schedule": {"uncond_ranges": [[20, 40]]}}),
    )


@register
class CfgInterval(ConfigMethod):
    name = "cfg_interval"
    title = "Guidance in an interval of the steps"
    paper = "Applying Guidance in a Limited Interval (NeurIPS 2024)"
    arxiv = "2404.07724"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"\hat v_t = v_u + w\,(v_c - v_u)\ \text{for}\ a \le t < b,\ \text{else}\ v_c"
    diagram = grid(40, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "SSFFFFFFFFFFFFFFFFFFFFFFFFFFFFSSSSSSSSSS")
    variants = (
        Variant("i2_30", {"cfg_schedule": {"uncond_ranges": [[2, 30]]}}, representative=True),
    )


@register
class CfgAdaptive(ConfigMethod):
    name = "cfg_adaptive"
    title = "Adaptive guidance: stop once the two branches agree"
    paper = "Adaptive Guidance: Training-free Acceleration of Conditional Diffusion Models (AAAI 2025)"
    arxiv = "2312.12487"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"\cos(\hat v_t, v_c) > \gamma \Rightarrow \hat v_{s} = v_c\ (s > t),\quad \gamma = 0.99"
    diagram = grid(40, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFFSSSSSSSSSSSSSSSSSSSSSSSSSSSSS")
    variants = (
        Variant("g099", {"cfg_schedule": {"adaptive_gamma": 0.99}}, representative=True),
    )


@register
class NoeditFlow(ConfigMethod):
    name = "noedit_flow"
    title = "No-edit flow: the negative branch replaced by its closed form"
    paper = "Rethinking Classifier-Free Guidance for TI2I Flow Matching"
    arxiv = "2610.21550"
    axis = "model"
    factors = ("B",)
    backend = "diffusers"
    formula = r"v_{\text{noedit}} = \frac{x_t - z_{\text{src}}}{\sigma_t}"
    diagram = grid(40, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                   "NNNNNFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
    variants = (
        Variant("first5", {"cfg_schedule": {"noedit_ranges": [[0, 5]]}}, representative=True),
        Variant("first10", {"cfg_schedule": {"noedit_ranges": [[0, 10]]}}),
    )


@register
class ComboStepsCfg(ConfigMethod):
    name = "combo_steps_cfg"
    title = "Fewer steps x guidance truncation"
    paper = "uniform steps, guided in the first half only"
    axis = "model"
    factors = ("N", "B")
    backend = "diffusers"
    formula = r"F = N' + K,\quad N' < 40,\ K = N'/2"
    diagram = grid(20, "FFFFFFFFFFFFFFFFFFFF",
                   "FFFFFFFFFFSSSSSSSSSS")
    variants = (
        Variant("s24_first12", {"cfg_schedule": {"uncond_ranges": [[0, 12]]}},
                base="uniform_steps:s24"),
        Variant("s20_first10", {"cfg_schedule": {"uncond_ranges": [[0, 10]]}},
                base="uniform_steps:s20", representative=True),
        Variant("s16_first8", {"cfg_schedule": {"uncond_ranges": [[0, 8]]}},
                base="uniform_steps:s16"),
    )
