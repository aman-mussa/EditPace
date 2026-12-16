"""Plain step reduction on Qwen-Image-Edit-2511: the control every other method is compared with."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep
from ..toolkit.method import ConfigMethod, Variant, register

_FORMULA = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\hat v_i,\quad N: 40 \to N'"


def _steps(n: int, representative: bool = False) -> Variant:
    return Variant(f"s{n}", {"sampling_params": {"num_inference_steps": n}}, representative=representative)


@register
class Steps(ConfigMethod):
    name = "steps"
    title = "Fewer steps (vLLM-Omni)"
    paper = "18 to 32 uniform steps instead of 40"
    axis = "model"
    factors = ("N",)
    backend = "vllm_omni"
    formula = _FORMULA
    formula_notes = "longer steps, larger discretisation error"
    diagram = grid(20, rep("F", 20), rep("F", 20), note="Total work = steps x work per step.")
    variants = tuple(_steps(n, representative=n == 20) for n in (20, 24, 28, 32, 18, 22))


@register
class UniformSteps(ConfigMethod):
    name = "uniform_steps"
    title = "Fewer steps (Diffusers): the step-reduction line"
    paper = "6 to 33 uniform steps instead of 40"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = _FORMULA
    formula_notes = "longer steps, larger discretisation error"
    diagram = grid(16, rep("F", 16), rep("F", 16))
    # 33 = 40 / 1.23: the step count closest in speed to compilation
    variants = tuple(_steps(n, representative=n == 16) for n in (*range(6, 31), 33))


@register
class Control(ConfigMethod):
    name = "control"
    title = "Controls: guidance removed, 10 steps"
    paper = "two settings that should lose quality, to check that the scores notice"
    axis = "eval"
    factors = ("B", "N")
    backend = "vllm_omni"
    formula = r"w = 1 \Rightarrow v = v_c"
    formula_notes = "no_cfg computes the positive branch only"
    diagram = grid(40, rep("F", 40), rep("S", 40))
    variants = (Variant("no_cfg", {"sampling_params": {"true_cfg_scale": 1.0}}, representative=True),
                Variant("steps10", {"sampling_params": {"num_inference_steps": 10}}))
