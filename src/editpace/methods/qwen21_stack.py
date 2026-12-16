"""Compilation on Qwen-Image-2.1, alone and on faster settings."""
from __future__ import annotations

from ..backends import compile_hook  # noqa: F401 - registers the torch_compile hook
from ..toolkit.diagram import grid, rep
from ..toolkit.method import Variant, register
from .qwen21 import ONE_BRANCH, Qwen21Method

_COMPILE = {"torch_compile": {"mode": "regional", "fullgraph": False, "dynamic": True}}


@register
class Qwen21Stack(Qwen21Method):
    name = "q21_stack"
    title = "Compilation x 40 steps, 10 steps, Turbo or UniPC"
    paper = "regional torch.compile with dynamic shapes"
    axis = "runtime"
    factors = ("G", "N")
    formula = r"t \propto N' \div G_{\text{compile}}"
    formula_notes = "step 0 (the whole sequence) and the cached steps (target tokens only) compile to one graph each"
    diagram = grid(10, "F" + rep("P", 9), labels=ONE_BRANCH)
    variants = (Variant("compile", _COMPILE, base="q21_d0:default"),
                Variant("s10_compile", _COMPILE, base="q21_steps:s10", representative=True),
                Variant("turbo_compile", _COMPILE, base="q21_turbo:default"),
                Variant("unipc_e8_compile", _COMPILE, base="q21_solver:unipc_e8"))
