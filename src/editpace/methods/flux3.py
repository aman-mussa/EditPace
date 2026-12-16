"""FLUX.3 Image Klein base: the reference and plain step reduction."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep
from ..toolkit.method import ConfigMethod, Variant, register

_EULER = (r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,\big[v_u + s\,(v_c - v_u)\big],"
          r"\quad s = 3.5,\ N = 50,\ \sigma = \frac{6.93\,t}{1 + 5.93\,t}")


class Flux3Method(ConfigMethod):
    model = "flux3"
    backend = "diffusers_flux3"


@register
class Flux3D0(Flux3Method):
    name = "f3_d0"
    title = "D0: the original model on Diffusers"
    paper = "FLUX.3 Image Klein base: 50 steps, guidance 3.5, fixed shift 6.93, the official caption cached per sample"
    axis = "base"
    formula = _EULER
    formula_notes = "two forwards per step, 100 per image; the caption model runs once per sample and is not timed"
    diagram = grid(50, rep("F", 50), rep("F", 50))
    variants = (Variant("default", {}, representative=True),)


@register
class Flux3Steps(Flux3Method):
    name = "f3_steps"
    title = "Fewer steps: the step-reduction line"
    paper = "5 to 40 uniform steps instead of 50"
    axis = "model"
    factors = ("N",)
    formula = r"N: 50 \to n,\quad n \in \{40, 32, 25, 20, 16, 12, 10, 8, 6, 5\}"
    formula_notes = "longer steps, larger discretisation error; still two forwards per step at shift 6.93"
    diagram = grid(20, rep("F", 20), rep("F", 20), note="Total work = steps x two forwards.")
    variants = tuple(Variant(f"s{n}", {"sampling_params": {"num_inference_steps": n}}, representative=n == 20)
                     for n in (40, 32, 25, 20, 16, 12, 10, 8, 6, 5))
