"""One method per category on FLUX.3: UniPC (steps), FirstBlockCache (cache) and guidance truncation (guidance)."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep, span
from ..toolkit.method import Variant, register
from .flux3 import Flux3Method

_STEPS = 50
_UNIPC = (12, 10, 8, 6)  # evaluations per branch
# A skipped forward still costs about a fifth of a full one: the 15 per-mode blocks and the first joint block always
# run, so the cache alone stays below about 4.5x.
_THRESHOLDS = (0.12, 0.2, 0.3, 0.4, 0.6, 1.0)
_GUIDED = (25, 15, 10, 5)  # guided steps of 50: at most 2x on its own


def _solver(name: str, steps: int) -> dict:
    return {"flow_solver": {"name": name}, "sampling_params": {"num_inference_steps": steps}}


def _fbc(threshold: float) -> dict:
    return {"f3_cache": {"kind": "first_block", "threshold": threshold}}


def _guided(steps: int) -> dict:
    return {"guidance_schedule": {"guided_ranges": [[0, steps]]}}


@register
class Flux3Solver(Flux3Method):
    name = "f3_solver"
    title = "UniPC at the same number of evaluations"
    paper = "UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models (NeurIPS 2023)"
    arxiv = "2302.04867"
    axis = "model"
    factors = ("N",)
    formula = (r"x_{i+1} = \tfrac{\sigma_{i+1}}{\sigma_i}x_i + \alpha_{i+1}(1-e^{-h_i})\,\hat x_0^{(i)}"
               r" + \text{(2nd-order predictor-corrector terms)},\quad \hat x_0 = x - \sigma\,v_{\text{cfg}},"
               r"\ h_i = \lambda_{i+1}-\lambda_i")
    formula_notes = ("one evaluation per interval, the corrector reuses the next one; the sigma grid is that of plain "
                     "step reduction and the last step is first order")
    diagram = grid(8, rep("F", 8), rep("F", 8), note="unipc_e8: the same forwards as f3_steps:s8.")
    variants = (*(Variant(f"unipc_e{n}", _solver("unipc", n), representative=n == 8) for n in _UNIPC),
                Variant("euler_s10", _solver("euler", 10)))  # through the same code: must equal f3_steps:s10


@register
class Flux3FirstBlockCache(Flux3Method):
    name = "f3_fbcache"
    title = "FirstBlockCache: the first joint block decides, the other 27 are reused"
    paper = "First Block Cache (diffusers.hooks.first_block_cache), the DBCache F1B0 rule"
    axis = "model"
    factors = ("L",)
    formula = (r"d_t = \frac{\overline{|r^{(1)}_t - r^{(1)}_{\text{last}}|}}{\overline{|r^{(1)}_{\text{last}}|}} \le \tau"
               r" \Rightarrow h_{\text{out}} = h^{(1)}_t + R_{\text{last}}")
    formula_notes = "each guidance branch decides for itself, with its own cached residual"
    diagram = grid(_STEPS, "FRFRRRRFRRRRRRFRRRRRRRRRFRRRRRRRRRFRRRRRRRRFRRRRFR",
                   "FRFRRRFRRRRFRRRRRRFRRRRRRRFRRRRRRRRFRRRRRRRFRRRRFR", illustrative=True)
    variants = (*(Variant(f"t{round(t * 100):03d}", _fbc(t), representative=t == 0.4) for t in _THRESHOLDS),
                Variant("passthrough", _fbc(0.0)))  # every step computed: must equal f3_d0


@register
class Flux3Guidance(Flux3Method):
    name = "f3_guidance"
    title = "Guidance truncation: the negative branch in the first K steps only"
    paper = "Step AG (2506.08351) and guidance intervals (2404.07724)"
    arxiv = "2506.08351"
    axis = "model"
    factors = ("B",)
    formula = r"v_i = \begin{cases} v_u + 3.5\,(v_c - v_u), & i < K \\ v_c, & i \ge K \end{cases}"
    formula_notes = "from step K on, only the positive branch is computed"
    diagram = grid(_STEPS, rep("F", _STEPS), span(_STEPS, [(0, 10)], "F", "S"))
    variants = (*(Variant(f"first{k}", _guided(k), representative=k == 10) for k in _GUIDED),
                Variant("passthrough", _guided(_STEPS)))  # every step guided: must equal f3_d0
