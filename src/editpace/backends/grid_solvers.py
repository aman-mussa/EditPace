"""Solver updates on another scheduler's sigma grid, shared by the Qwen-Image-2.1 Diffusers port (``qwen21_solvers``,
config key ``flow_solver``) and the 2511 vLLM-Omni patch (``solver_omni``, ``flow_solver_omni``).

Both take the grid from the pipeline's own ``FlowMatchEulerDiscreteScheduler``, so the transformer sees exactly the
timesteps of plain N-step sampling, and change only the update between evaluations:

* Euler keeps its own step on a copy of the grid (``follow_euler_grid``);
* the multistep solvers (diffusers' UniPC-bh2 and DPM-Solver++(2M), order 2, flow sigmas, ``multistep_config``) first
  run their own ``set_timesteps``, which resets their history, then take the grid (``follow_multistep_grid``). They
  work in log-SNR, which is -inf at sigma = 1, so like diffusers' UniPC with flow sigmas their own arithmetic uses
  sigma_0 = 1 - 1e-6 while the transformer still receives the exact timestep; their sigmas stay on the CPU in float32,
  as in diffusers' multistep schedulers. That does not make a step free of GPU synchronization: diffusers' UniPC
  (0.38 and 0.43, scheduling_unipc_multistep.py:886 and :1021) copies the sigmas it needs to the latents' device at
  every step (a blocking host-to-device copy each), and its order-2 corrector solves its 2 x 2 system with
  torch.linalg.solve on that device (:1078), which checks the result on the host. So a step costs some small
  kernels and host round trips beyond Euler's; the GPU timing measures that overhead per step;
* their update runs in float32 and returns latents in the latents' own dtype (``upcast_step``).

``grid_matches`` compares a recorded grid with the recomputed plain one.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

FIRST_SIGMA_EPS = 1e-6
GRID_TOLERANCE = 1e-6


def multistep_config(name: str, num_train_timesteps: int) -> dict[str, Any]:
    """diffusers settings of the order-2 multistep solvers on flow sigmas: lower-order start and end are diffusers'
    defaults (first-order first step, first-order step to sigma = 0)."""
    common = {"num_train_timesteps": num_train_timesteps, "solver_order": 2, "use_flow_sigmas": True,
              "prediction_type": "flow_prediction", "flow_shift": 1.0, "use_dynamic_shifting": False,
              "lower_order_final": True, "final_sigmas_type": "zero"}
    if name == "dpmpp_2m":
        return {**common, "algorithm_type": "dpmsolver++", "solver_type": "midpoint"}
    if name == "unipc":
        return {**common, "predict_x0": True, "solver_type": "bh2"}
    raise ValueError(f"No multistep solver {name!r}; choose from ('dpmpp_2m', 'unipc')")


def follow_euler_grid(scheduler: Any, sigmas: Any, timesteps: Any) -> None:
    """Put a FlowMatchEulerDiscreteScheduler on another scheduler's grid (copies on their device); its step is Euler's
    own."""
    scheduler.num_inference_steps = len(timesteps)
    scheduler.timesteps = timesteps.clone()
    scheduler.sigmas = sigmas.clone()
    scheduler._step_index = None
    scheduler._begin_index = None


def follow_multistep_grid(scheduler: Any, native_set_timesteps: Callable[..., Any], sigmas: Any, timesteps: Any,
                          device: Any = None) -> None:
    """Put a multistep solver on another scheduler's grid: its own set_timesteps (native_set_timesteps, which resets
    its history) for as many steps, then the grid's sigmas, on the CPU in float32 with sigma_0 at most 1 - 1e-6, and
    the grid's timesteps."""
    import torch

    steps = len(timesteps)
    native_set_timesteps(num_inference_steps=steps, device=device)
    solver_sigmas = sigmas.detach().to("cpu", torch.float32).clone()
    solver_sigmas[0] = torch.clamp(solver_sigmas[0], max=1.0 - FIRST_SIGMA_EPS)
    scheduler.sigmas = solver_sigmas
    scheduler.timesteps = timesteps.clone()
    scheduler.num_inference_steps = steps


def upcast_step(native_step: Callable[..., Any], model_output: Any, timestep: Any, sample: Any, *args: Any,
                **kwargs: Any) -> Any:
    """native_step (a solver's own step) on the float32 velocity and latents; the latents come back in their dtype."""
    return native_step(model_output.float(), timestep, sample.float(), *args, return_dict=False,
                       **kwargs)[0].to(sample.dtype)


def grid_matches(recorded: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Same mu, sigmas and timesteps (timesteps are 1000 sigma), up to float32 rounding on another device."""
    if recorded.get("mu") is None or abs(recorded["mu"] - expected["mu"]) > 1e-9:
        return False
    for key, scale in (("sigmas", 1.0), ("timesteps", 1000.0)):
        if len(recorded[key]) != len(expected[key]) or any(
                abs(a - b) > GRID_TOLERANCE * scale for a, b in zip(recorded[key], expected[key])):
            return False
    return True
