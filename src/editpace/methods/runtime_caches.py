"""Caches that vLLM-Omni runs itself on Qwen-Image-Edit-2511: TeaCache, cache-dit (DBCache) and TaylorSeer."""
from __future__ import annotations

from ..toolkit.diagram import cyc, grid
from ..toolkit.method import ConfigMethod, Variant, register
from .parts import CACHE_DIT, TAYLORSEER, TEACACHE, cache_knobs, patch


@register
class TeaCache(ConfigMethod):
    name = "teacache"
    title = "TeaCache"
    paper = "Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model (CVPR 2025)"
    arxiv = "2411.19108"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = (r"\delta_t = \frac{\lVert \tilde x_t - \tilde x_{t-1}\rVert_1}{\lVert \tilde x_{t-1}\rVert_1},"
               r"\quad \textstyle\sum f(\delta) < \tau \Rightarrow F(x_t) \approx x_t + r_{\text{prev}}")
    formula_notes = ("the change of the timestep-modulated input predicts the change of the output; while the "
                     "accumulated change stays below the threshold the last residual is reused")
    diagram = grid(40, cyc(40, "FFFF", "FRFRR"), cyc(40, "FFFF", "FRFRR"), illustrative=True)
    variants = (Variant("t005", cache_knobs(TEACACHE, rel_l1_thresh=0.05)),
                Variant("t010", patch(TEACACHE), representative=True),
                Variant("t020", cache_knobs(TEACACHE, rel_l1_thresh=0.2)))


@register
class CacheDit(ConfigMethod):
    name = "cache_dit"
    title = "cache-dit (DBCache)"
    paper = "cache-dit: Dual Block Cache"
    axis = "model"
    factors = ("L",)
    backend = "vllm_omni"
    formula = (r"\frac{\overline{|r^{(1)}_t - r^{(1)}_{\text{last}}|}}{\overline{|r^{(1)}_{\text{last}}|}} < \tau"
               r" \Rightarrow \text{reuse the residual of blocks } 2 \ldots L")
    formula_notes = "the first block is always computed; its residual decides whether the other blocks are skipped"
    diagram = grid(40, cyc(40, "FFFF", "FRR"), cyc(40, "FFFF", "FRR"), illustrative=True)
    variants = (Variant("conservative", patch(CACHE_DIT), representative=True),)


@register
class TaylorSeer(ConfigMethod):
    name = "taylorseer"
    title = "TaylorSeer (through cache-dit)"
    paper = "From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers (ICCV 2025)"
    arxiv = "2503.06923"
    axis = "model"
    factors = ("L",)
    backend = "vllm_omni"
    formula = r"F(t+k) \approx F(t) + \frac{F(t) - F(t-\Delta)}{\Delta}\,k"
    formula_notes = "a skipped step's residual is extrapolated to first order instead of reused"
    diagram = grid(40, cyc(40, "FFFF", "FTT"), cyc(40, "FFFF", "FTT"), illustrative=True)
    variants = (Variant("default", patch(TAYLORSEER), representative=True),)
