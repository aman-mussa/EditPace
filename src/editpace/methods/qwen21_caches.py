"""Caches on Qwen-Image-2.1 through Diffusers' own hooks: FirstBlockCache and TaylorSeer (lite mode).

Both start comparing at step 1: step 0's sequence also holds the prefix and has another shape, and the blocks a cached
step skips do not touch the prefix cache.
"""
from __future__ import annotations

from ..backends import qwen21_cache
from ..toolkit.diagram import grid
from ..toolkit.method import Variant, register
from .qwen21 import ONE_BRANCH, Qwen21Method

_THRESHOLDS = (0.03, 0.05, 0.08, 0.12, 0.2, 0.3)
_INTERVALS = (3, 4, 5, 6, 8, 12)
_TS_FULL = qwen21_cache.taylorseer_full_steps(40, 8, 3)


def _fbc(threshold: float) -> dict:
    return {"q21_cache": {"kind": "first_block", "threshold": threshold}}


def _ts(interval: int) -> dict:
    return {"q21_cache": {"kind": "taylorseer_lite", "interval": interval, "warmup": 3, "order": 1}}


def _cells(full: list[int], skipped: str = "R") -> str:
    return "".join("F" if i == 0 else ("P" if i in full else skipped) for i in range(40))


@register
class Qwen21FirstBlockCache(Qwen21Method):
    name = "q21_fbcache"
    title = "FirstBlockCache: the first block decides, the other 31 are reused"
    paper = "First Block Cache (diffusers.hooks.first_block_cache), the DBCache F1B0 rule"
    axis = "model"
    factors = ("L",)
    formula = (r"d_t = \frac{\overline{|r^{(1)}_t - r^{(1)}_{\text{last}}|}}{\overline{|r^{(1)}_{\text{last}}|}} \le \tau"
               r" \Rightarrow h_{\text{out}} = h^{(1)}_t + R_{\text{last}}")
    formula_notes = "block 1 is always computed; blocks 2 to 32 are skipped while its residual changes by at most tau"
    diagram = grid(40, _cells([1, 2, 3, 5, 7, 10, 13, 17, 21, 25, 29, 33, 37]), labels=ONE_BRANCH, illustrative=True)
    variants = (*(Variant(f"t{round(t * 100):03d}", _fbc(t), representative=t == 0.2) for t in _THRESHOLDS),
                Variant("passthrough", _fbc(0.0)))  # every step computed: must equal q21_d0


@register
class Qwen21TaylorSeer(Qwen21Method):
    name = "q21_taylorseer"
    title = "TaylorSeer: every block skipped, the output extrapolated"
    paper = "From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers (ICCV 2025), lite mode"
    arxiv = "2503.06923"
    axis = "model"
    factors = ("N",)
    formula = r"F(t+k) \approx F(t) + \frac{F(t) - F(t-\Delta)}{\Delta}\,k"
    formula_notes = "the first 3 steps and every N-th step after them are computed; the others are extrapolated"
    diagram = grid(40, _cells(_TS_FULL, skipped="T"), labels=ONE_BRANCH)
    variants = (*(Variant(f"i{n}", _ts(n), representative=n == 8) for n in _INTERVALS),
                Variant("passthrough", _ts(1)))  # interval 1: nothing is extrapolated, must equal q21_d0
