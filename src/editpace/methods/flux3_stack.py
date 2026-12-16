"""Execution on FLUX.3, alone and on 8 steps: regional compilation, the per-mode block cache, and one GPU per guidance
branch. The cache and the second GPU leave every pixel as it is; compilation changes rounding only."""
from __future__ import annotations

from ..backends import flux3_runtime  # noqa: F401 - the FLUX.3 execution hooks
from ..toolkit.diagram import grid, rep
from ..toolkit.method import Variant, deep_merge, register
from .flux3 import Flux3Method

_COMPILE = {"torch_compile": {"mode": "regional", "fullgraph": True, "dynamic": True}}
_CACHE = {"f3_mode_cache": {"modes": ["text", "reference"]}}
_BRANCH2 = {"f3_branch_parallel": {"devices": 2}, "backend_kwargs": {"num_gpus": 2}}
_GPUS = ("GPU 0: positive branch", "GPU 1: negative branch")


def _patch(*parts: dict, steps: int | None = None) -> dict:
    out: dict = {} if steps is None else {"sampling_params": {"num_inference_steps": steps}}
    for part in parts:
        out = deep_merge(out, part)
    return out


@register
class Flux3Exec(Flux3Method):
    name = "f3_exec"
    title = "Compilation, per-mode block cache, one GPU per branch (50 steps)"
    paper = "regional torch.compile; text and reference blocks reused after step 0; the two branches on two GPUs"
    axis = "runtime"
    factors = ("G", "B", "T")
    formula = (r"t_{\text{step}} = t_{\text{cond}} + t_{\text{uncond}} \;\to\; "
               r"\max(t_{\text{cond}}, t_{\text{uncond}}) + t_{\text{copy}}")
    formula_notes = "shown for two GPUs; every reuse of the per-mode cache first checks that its input is unchanged"
    diagram = grid(50, rep("F", 50), rep("U", 50), labels=_GPUS, split=2, note="branch2: one branch per GPU.")
    variants = (Variant("compile", _patch(_COMPILE), representative=True),
                Variant("mode_cache", _patch(_CACHE)),  # must equal f3_d0
                Variant("branch2", _patch(_BRANCH2)))  # must equal f3_d0


@register
class Flux3Stack(Flux3Method):
    name = "f3_stack"
    title = "8 steps x compilation x per-mode block cache x one GPU per branch"
    paper = "step reduction with execution factors that leave the computation unchanged"
    axis = "runtime"
    factors = ("N", "G", "B", "T")
    formula = r"N: 50 \to 8,\quad t_{\text{step}} \to \max(t_c, t_u),\quad t_{\text{forward}} \downarrow"
    formula_notes = "the four factors are independent"
    diagram = grid(8, rep("F", 8), rep("U", 8), labels=_GPUS, split=2)
    variants = (Variant("s8_compile", _patch(_COMPILE, steps=8)),
                Variant("s8_compile_cache", _patch(_COMPILE, _CACHE, steps=8)),
                Variant("s8_compile_branch2", _patch(_COMPILE, _BRANCH2, steps=8)),
                Variant("s8_compile_cache_branch2", _patch(_COMPILE, _CACHE, _BRANCH2, steps=8), representative=True))
