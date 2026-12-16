"""Qwen-Image-2.1: the reference, plain step reduction, and the two savings that are built into the model."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep
from ..toolkit.method import ConfigMethod, Variant, register

_EULER = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\,v_\theta(x_i, \sigma_i \mid K_0, V_0),\quad N = 40"
ONE_BRANCH = ("one branch (no guidance)", "negative branch")


def cached(steps: int = 40, note: str = "") -> dict:
    """Step 0 computes the whole sequence; later steps compute only the target tokens (P)."""
    return grid(steps, "F" + rep("P", steps - 1), labels=ONE_BRANCH, note=note)


class Qwen21Method(ConfigMethod):
    model = "qwen21"
    backend = "diffusers_qwen21"


@register
class Qwen21D0(Qwen21Method):
    name = "q21_d0"
    title = "D0: the original model on Diffusers"
    paper = "Qwen-Image-2.1: 40 steps, no guidance, text and reference keys and values cached after step 0"
    axis = "base"
    formula = _EULER
    formula_notes = "one forward per step; step 0 fills the prefix cache, later steps compute the target tokens only"
    diagram = cached(note="F = the whole sequence; P = target tokens only, the prefix comes from the cache.")
    variants = (Variant("default", {}, representative=True),)


@register
class Qwen21Steps(Qwen21Method):
    name = "q21_steps"
    title = "Fewer steps: the step-reduction line"
    paper = "6 to 32 uniform steps instead of 40"
    axis = "model"
    factors = ("N",)
    formula = r"N: 40 \to n,\quad n \in \{32, 26, 20, 16, 13, 10, 8, 6\}"
    formula_notes = "longer steps, larger discretisation error; the prefix is still computed at step 0 only"
    diagram = cached(20, note="Total work = step 0 + (n - 1) target-only steps.")
    variants = tuple(Variant(f"s{n}", {"sampling_params": {"num_inference_steps": n}}, representative=n == 20)
                     for n in (32, 26, 20, 16, 13, 10, 8, 6))


@register
class Qwen21Builtin(Qwen21Method):
    name = "q21_builtin"
    title = "The built-in savings, taken away: no prefix cache, or guidance added back"
    paper = "measures what the model's own prefix cache and missing guidance branch are worth"
    axis = "model"
    factors = ("T", "B")
    formula = (r"\text{no\_kv\_cache: recompute } K, V \text{ of text and reference every step};"
               r"\ \text{cfg4: } v = v_u + 4\,(v_c - v_u)")
    formula_notes = "both variants are slower than D0 on purpose"
    diagram = grid(40, rep("F", 40), labels=ONE_BRANCH, note="no_kv_cache: every step computes the whole sequence.")
    variants = (Variant("no_kv_cache", {"sampling_params": {"use_kv_cache": False}}, representative=True),
                Variant("cfg4", {"sampling_params": {"true_cfg_scale": 4.0, "negative_prompt": " "}}))
