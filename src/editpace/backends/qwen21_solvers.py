"""Other ODE solvers for Qwen-Image-2.1 on the default sigma grid (config key ``flow_solver``).

The pipeline's loop is unchanged: it evaluates the transformer at every entry of ``scheduler.timesteps`` and hands
the velocity to ``scheduler.step``. A solver therefore only replaces the scheduler. Every solver takes its grid
from 2.1's own ``FlowMatchEulerDiscreteScheduler`` (sigmas ``linspace(1, 1/N, N)``, exponential time shift with
``mu`` from the image size, stretched to end at ``shift_terminal`` 0.02, then 0), so the transformer sees exactly
the timesteps of plain N-step sampling; only the update between evaluations changes:

* ``euler``: Euler's own update on the grid built the same way as for the other solvers (identity check of the
  hook path: equals plain N-step sampling bit for bit);
* ``heun``: Heun's second-order method, diffusers ``FlowMatchHeunDiscreteScheduler``'s update: two evaluations
  per interval, one on the last (to sigma = 0), so N intervals cost 2N - 1 evaluations;
* ``dpmpp_2m``: DPM-Solver++(2M), diffusers ``DPMSolverMultistepScheduler`` (data prediction, flow sigmas);
* ``unipc``: UniPC-bh2 of order 2, diffusers ``UniPCMultistepScheduler`` (flow prediction); its corrector reuses
  the next evaluation, so both multistep solvers cost one evaluation per interval.

Both multistep solvers work in log-SNR, which is -inf at sigma = 1; like diffusers' UniPC with flow sigmas, their
own arithmetic uses sigma_0 = 1 - 1e-6, while the transformer still receives the exact timestep. Heun, DPM-Solver++
and UniPC upcast the velocity and the latents to float32 for their update and return latents in the latents' own
dtype. Euler's own step differs in rounding only: it multiplies dt by the bf16 velocity in bf16 and adds that to the
float32 latents. Solver sigmas stay on the CPU (as in diffusers' multistep schedulers); DPM-Solver++ reads them
there, while diffusers' UniPC copies them to the latents' device at every step and its order-2 corrector calls
torch.linalg.solve there, so a UniPC step waits for the GPU (``grid_solvers``). The lower-order start and end are
diffusers' defaults (first-order first step, first-order step to sigma = 0).

Every sample records ``mu``, the sigma grid and the evaluated timesteps, and the hook recomputes the grid of plain
N-step Euler for the sample's image size from 2.1's original scheduler config: if the two differ (e.g. a config key
the pipeline reads with a silent default went missing), the run fails.

The grid handling, the first-sigma clamp, the float32 update, the multistep settings and the grid comparison are
model-independent and live in ``grid_solvers`` (shared with the 2511 vLLM-Omni patch, ``solver_omni``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .grid_solvers import (FIRST_SIGMA_EPS, GRID_TOLERANCE, follow_euler_grid,  # noqa: F401 - public names here
                           follow_multistep_grid, grid_matches, multistep_config, upcast_step)
from .hooks import QWEN21, DiffusersHook, register_hook
from .sections import Tag, settings_fields

SOLVERS = ("euler", "heun", "dpmpp_2m", "unipc")
# QwenImage21Pipeline reads these from scheduler.config to compute mu; a new scheduler class must carry them
PIPELINE_KEYS = ("base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift")
# scheduler_overrides and real_sampler replace or wrap the scheduler as well; q21_cache with a solver is untested
_EXCLUSIVE = ("scheduler_overrides", "real_sampler", "q21_cache")


def evaluations(solver: str, intervals: int) -> int:
    """Transformer evaluations per branch for ``intervals`` steps of the sigma grid."""
    if solver not in SOLVERS:
        raise ValueError(f"Unknown flow solver {solver!r}; choose from {SOLVERS}")
    return 2 * intervals - 1 if solver == "heun" else intervals


@dataclass(frozen=True)
class FlowSolverSettings:
    name: str

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "FlowSolverSettings":
        if not isinstance(raw, dict):
            raise ValueError("flow_solver must be an object")
        unknown = sorted(set(raw) - {"name"})
        if unknown:
            raise ValueError(f"Unsupported flow_solver keys: {unknown}")
        name = raw.get("name")
        evaluations(name, 1)  # validates the name
        return cls(name=name)


@lru_cache(maxsize=None)
def _solver_classes() -> dict[str, type]:
    import torch
    from diffusers import (DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler,
                           FlowMatchHeunDiscreteScheduler, UniPCMultistepScheduler)
    from diffusers.schedulers.scheduling_utils import SchedulerOutput

    class DefaultGrid:
        """Takes the grid from 2.1's Euler scheduler and records it; the solver class supplies the update."""

        reference: Any = None  # FlowMatchEulerDiscreteScheduler with 2.1's config, set by build_scheduler
        last_grid: dict[str, Any] | None = None

        def default_grid(self, num_inference_steps, device, sigmas, mu, timesteps) -> Any:
            self.reference.set_timesteps(num_inference_steps, device, sigmas=sigmas, mu=mu, timesteps=timesteps)
            self.last_grid = {"mu": None if mu is None else float(mu),
                              "sigmas": [float(v) for v in self.reference.sigmas.cpu()]}
            return self.reference

        def record_timesteps(self) -> None:
            self.last_grid["timesteps"] = [float(v) for v in self.timesteps.cpu()]

    class Upcast:
        def step(self, model_output, timestep, sample, *args, return_dict: bool = True, **kwargs):
            out = upcast_step(super().step, model_output, timestep, sample, *args, **kwargs)
            return SchedulerOutput(prev_sample=out) if return_dict else (out,)

    class Qwen21Euler(DefaultGrid, FlowMatchEulerDiscreteScheduler):
        """Euler's own ``step``; its grid goes through ``default_grid`` like the other solvers'."""

        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
            grid = self.default_grid(num_inference_steps, device, sigmas, mu, timesteps)
            follow_euler_grid(self, grid.sigmas, grid.timesteps)
            self.record_timesteps()

    class Multistep(Upcast, DefaultGrid):
        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
            grid = self.default_grid(num_inference_steps, device, sigmas, mu, timesteps)
            # the solver's own set_timesteps (resets its history), then the grid with sigma_0 clamped
            follow_multistep_grid(self, super().set_timesteps, grid.sigmas, grid.timesteps, device)
            self.record_timesteps()

    class Qwen21DPMSolver(Multistep, DPMSolverMultistepScheduler):
        pass

    class Qwen21UniPC(Multistep, UniPCMultistepScheduler):
        pass

    class Qwen21Heun(Upcast, DefaultGrid, FlowMatchHeunDiscreteScheduler):
        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
            grid = self.default_grid(num_inference_steps, device, sigmas, mu, timesteps)
            t, s = grid.timesteps, grid.sigmas  # same interleaving as FlowMatchHeunDiscreteScheduler
            self.num_inference_steps = len(t)
            self.timesteps = torch.cat([t[:1], t[1:].repeat_interleave(2)])
            self.sigmas = torch.cat([s[:1], s[1:-1].repeat_interleave(2), s[-1:]]).to("cpu")
            self.prev_derivative = None
            self.dt = None
            self._step_index = None
            self._begin_index = None
            self.record_timesteps()

    return {"default": FlowMatchEulerDiscreteScheduler, "euler": Qwen21Euler, "heun": Qwen21Heun,
            "dpmpp_2m": Qwen21DPMSolver, "unipc": Qwen21UniPC}


def _solver_config(name: str, base: dict[str, Any]) -> dict[str, Any]:
    if name == "heun":
        return {"num_train_timesteps": base["num_train_timesteps"], "shift": 1.0}
    return multistep_config(name, base["num_train_timesteps"])


def build_scheduler(name: str, default: Any) -> Any:
    """The ``name`` solver on the grid of ``default`` (2.1's FlowMatchEulerDiscreteScheduler)."""
    evaluations(name, 1)
    classes = _solver_classes()
    if type(default) is not classes["default"]:
        raise ValueError(f"flow_solver expects 2.1's FlowMatchEulerDiscreteScheduler, found {type(default).__name__}")
    base = dict(default.config)
    scheduler = classes[name].from_config(base if name == "euler" else _solver_config(name, base))
    scheduler.register_to_config(**{key: base[key] for key in PIPELINE_KEYS})
    scheduler.reference = classes["default"].from_config(base)
    return scheduler


def image_seq_len(width: int, height: int, vae_scale_factor: int) -> int:
    """Target tokens of the packed latents (``QwenImage21Pipeline.prepare_latents``: unpatched, 2x2-aligned)."""
    return (2 * (int(height) // (vae_scale_factor * 2))) * (2 * (int(width) // (vae_scale_factor * 2)))


def default_grid(config: dict[str, Any], sample_sigmas: list[float] | None, steps: int, seq_len: int,
                 solver: str) -> dict[str, Any]:
    """mu, sigmas and evaluated timesteps of plain sampling (what QwenImage21Pipeline.__call__ computes)."""
    import numpy as np
    import torch
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift

    euler = _solver_classes()["default"].from_config(config)
    sigmas = sample_sigmas if sample_sigmas is not None else np.linspace(1.0, 1 / steps, steps)
    mu = calculate_shift(seq_len, config.get("base_image_seq_len", 256), config.get("max_image_seq_len", 4096),
                         config.get("base_shift", 0.5), config.get("max_shift", 1.15))
    euler.set_timesteps(None, "cpu", sigmas=sigmas, mu=mu)
    t = euler.timesteps
    timesteps = torch.cat([t[:1], t[1:].repeat_interleave(2)]) if solver == "heun" else t
    return {"mu": float(mu), "sigmas": [float(v) for v in euler.sigmas], "timesteps": [float(v) for v in timesteps]}


@register_hook
class FlowSolverHook(DiffusersHook):
    key = "flow_solver"
    models = QWEN21
    fields = settings_fields(FlowSolverSettings)
    # shared with FLUX.3's flow_solver hook (flux3_hooks.py)
    tags = (Tag("steps", "flow_solver (2.1 / FLUX.3) other than plain Euler", off=lambda s: s.get("name") == "euler"),)
    stage = "prepare"
    order = 30  # after the scheduler override and LoRA hooks of the other models

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        for other in _EXCLUSIVE:
            if other in config:
                raise ValueError(f"flow_solver and {other} cannot be combined")
        self.settings = FlowSolverSettings.from_config(config[self.key])
        self.steps = int(config["sampling_params"]["num_inference_steps"])
        self._class: str | None = None
        self._scheduler: Any = None
        self._default_config: dict[str, Any] = {}
        self._sample_sigmas: list[float] | None = None
        self._vae_scale_factor = 16

    def setup(self, pipeline: Any) -> None:
        self._default_config = dict(pipeline.scheduler.config)  # 2.1's own scheduler, before it is replaced
        self._sample_sigmas = getattr(pipeline.config, "sample_sigmas", None)
        self._vae_scale_factor = int(pipeline.vae_scale_factor)
        pipeline.scheduler = self._scheduler = build_scheduler(self.settings.name, pipeline.scheduler)
        self._class = type(pipeline.scheduler).__name__

    def reset(self) -> None:
        if self._scheduler is not None:
            self._scheduler.last_grid = None

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        """The sample's grid, checked against plain N-step sampling at the sample's image size."""
        recorded = self._scheduler.last_grid
        if recorded is None:
            raise RuntimeError("flow_solver: the pipeline never set the solver's timesteps")
        seq_len = image_seq_len(request.width, request.height, self._vae_scale_factor)
        expected = default_grid(self._default_config, self._sample_sigmas, self.steps, seq_len, self.settings.name)
        if not grid_matches(recorded, expected):
            raise RuntimeError(f"flow_solver {self.settings.name}: the sigma grid differs from plain "
                               f"{self.steps}-step sampling at {request.width}x{request.height} "
                               f"(mu {recorded.get('mu')} vs {expected['mu']})")
        return {self.key: {"name": self.settings.name, "image_seq_len": seq_len, **recorded,
                           "grid_matches_default": True}}

    def evaluations(self, intervals: int) -> int:
        return evaluations(self.settings.name, intervals)

    def describe(self) -> Any:
        return {"name": self.settings.name, "scheduler_class": self._class}
