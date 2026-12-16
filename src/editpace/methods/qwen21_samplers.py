"""Higher-order samplers on Qwen-Image-2.1 at the same number of model evaluations as plain step reduction."""
from __future__ import annotations

from ..backends import qwen21_solvers  # registers the flow_solver hook
from ..toolkit.diagram import grid, rep
from ..toolkit.method import Variant, register
from .qwen21 import ONE_BRANCH, Qwen21Method

# (solver, intervals); the variant's name gives the evaluations per edit (Heun evaluates twice per interval)
_RUNS = (("unipc", 6), ("unipc", 8), ("unipc", 10), ("unipc", 13),
         ("dpmpp_2m", 6), ("dpmpp_2m", 8), ("dpmpp_2m", 10), ("dpmpp_2m", 13),
         ("heun", 4), ("heun", 5), ("heun", 7))


def _solver(name: str, intervals: int) -> Variant:
    evaluations = qwen21_solvers.evaluations(name, intervals)
    return Variant(f"{name.replace('_', '')}_e{evaluations}",
                   {"flow_solver": {"name": name}, "sampling_params": {"num_inference_steps": intervals}},
                   representative=(name, evaluations) == ("unipc", 8))


@register
class Qwen21Solver(Qwen21Method):
    name = "q21_solver"
    title = "UniPC, DPM-Solver++(2M) and Heun"
    paper = "UniPC (2302.04867), DPM-Solver++ (2211.01095) and Heun (2206.00364) on the model's own sigma grid"
    arxiv = "2302.04867"
    axis = "model"
    factors = ("N",)
    formula = (r"x_{i+1} = \tfrac{\sigma_{i+1}}{\sigma_i}x_i + \alpha_{i+1}(1-e^{-h_i})"
               r"\big[(1+\tfrac{1}{2r_i})\hat x_0^{(i)} - \tfrac{1}{2r_i}\hat x_0^{(i-1)}\big],\quad"
               r"\hat x_0 = x - \sigma v_\theta,\ h_i = \lambda_{i+1}-\lambda_i")
    formula_notes = ("shown for DPM-Solver++(2M); sigmas and timesteps are those of plain step reduction, only the "
                     "update between two steps changes")
    diagram = grid(8, "F" + rep("P", 7), labels=ONE_BRANCH, note="unipc_e8: the same forwards as q21_steps:s8.")
    variants = (*(_solver(name, n) for name, n in _RUNS),
                # Euler's own step through the same code: must equal q21_steps:s10
                Variant("euler_s10", {"flow_solver": {"name": "euler"}, "sampling_params": {"num_inference_steps": 10}}))
