"""Qwen-Image-Edit-2511 as released: the reference (D0) on Diffusers and the same computation on vLLM-Omni (V0)."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep
from ..toolkit.method import ConfigMethod, Variant, register

_STANDARD = (r"\hat v = v_u + w\,(v_c - v_u),\quad \hat v \leftarrow \hat v\cdot\lVert v_c\rVert/\lVert\hat v\rVert,"
             r"\quad x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\hat v")


@register
class D0(ConfigMethod):
    name = "d0"
    title = "D0: the original model on Diffusers"
    paper = "Qwen-Image-Edit-2511: flow matching with true CFG (w = 4), 40 steps"
    axis = "base"
    backend = "diffusers"
    formula = _STANDARD
    formula_notes = "combine the two branches, rescale every token to the positive branch's norm, one Euler step"
    diagram = grid(40, rep("F", 40), rep("F", 40))
    variants = (Variant("default", {}, representative=True),
                Variant("profiler", {"backend_kwargs": {"enable_pipeline_profiler": True}}))


@register
class V0(ConfigMethod):
    name = "v0"
    title = "V0: the original model on vLLM-Omni"
    paper = "vLLM-Omni 0.26 with every optimisation off"
    axis = "base"
    factors = ("G",)
    backend = "vllm_omni"
    formula = _STANDARD
    formula_notes = "the same computation as D0 on another engine"
    diagram = grid(40, rep("F", 40), rep("F", 40))
    variants = (Variant("default", {}, representative=True),
                Variant("profiler", {"backend_kwargs": {"enable_diffusion_pipeline_profiler": True}}))
