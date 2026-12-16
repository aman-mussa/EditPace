"""Another ODE solver for Qwen-Image-Edit-2511 on vLLM-Omni 0.26 (config key ``flow_solver_omni``).

The 2.1 Diffusers port (``qwen21_solvers``) on vLLM-Omni's own loop. QwenImageCFGParallelMixin.diffuse calls, per
schedule index j,

    noise_pred = self.predict_noise_maybe_with_cfg(...)
    latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)

and the second is the pipeline FlowMatchEulerDiscreteScheduler's Euler step (cfg_parallel.py:568-574). This module wraps ``scheduler_step_maybe_with_cfg`` and ``forward`` on each pipeline instance and replaces only
that update; the predictions, and so the timesteps the transformer sees, are those of plain N-step sampling:

* ``unipc``: UniPC-bh2 of order 2, diffusers ``UniPCMultistepScheduler`` (flow prediction), with the 2.1 port's
  settings, grid handling, first-sigma clamp and float32 update (``grid_solvers``); its corrector reuses the next
  evaluation, so it costs one evaluation per step;
* ``euler``: Euler's own step on a copy of the grid (identity check of the patch path: the unpatched loop bit for bit).

At grid index 0 of every request the wrapper builds a new solver on the grid the pipeline's scheduler holds then (its
sigmas, with the image-size ``mu`` shift, and timesteps), so no solver state reaches the next request. With guidance
truncation (``guidance_omni``) the prediction changes meaning where the guidance mode switches (guided, then
conditional), so a multistep update must not combine predictions from both sides: at every switch, the indices in
the settings' ``restarts`` (``restart_indices``, which the backend derives from ``uncond_ranges``), the wrapper builds
a new solver on the rest of the grid, which starts like the first one: no corrector with the previous prediction,
then a first-order step. Euler has no history, so its restarts change nothing. The pipeline's own scheduler still
steps at every index (its output unused), so its step index stays the loop's, as guidance_omni checks.

Every request records the solver, the latent sequence length and the ``mu`` the pipeline's formula gives for it
(``calculate_shift`` on its scheduler config: the scheduler keeps no copy of the ``mu`` it was set with), the sigma
grid, the timesteps the loop passed, and where the solver restarted. The backend recomputes plain N-step Euler's grid
for the request's image size from the model's scheduler config (``expected_grid``) and refuses a trace whose grid or
timesteps differ (the 2.1 port's rule), or a missing trace. The recorded ``mu`` is informational: it comes from the
same formula as the expected one, so its comparison can catch only another latent length or scheduler config; what
checks the shift the pipeline actually applied is the comparison of the recorded sigmas and timesteps.

Wiring follows real_omni and guidance_omni (``omni_patch``): the backend validates the section, ``activate`` exports
the settings in QWEN_FLOW_SOLVER_OMNI_CONFIG and loads the shared worker extension, whose import in each diffusion
worker installs the patch; rank 0 writes the per-request trace to the path in sampling extra_args. One GPU only.
vLLM-Omni's start-up dummy run (one step, no trace path) goes through the patch like any request: at one step the 2511
grid is [nan, 0] (shift_terminal's stretch divides by zero), so its latents are NaN with or without the patch.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cfg_schedule import CfgSchedule
from . import grid_solvers, omni_patch
from .sections import SectionSpec, Tag

SECTION = "flow_solver_omni"
FIELDS = frozenset({"name"})  # what validate accepts
SETTINGS_ENV = "QWEN_FLOW_SOLVER_OMNI_CONFIG"
SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV,
                   tags=(Tag("steps", "flow_solver_omni other than plain Euler",
                             off=lambda s: s.get("name") == "euler"),))
TRACE_ARG = "flow_solver_omni_trace_path"
_MARKER = "_flow_solver_omni_original"
_WRAPPED = ("forward", "scheduler_step_maybe_with_cfg")
SOLVERS = ("euler", "unipc")
EULER = "FlowMatchEulerDiscreteScheduler"
VAE_SCALE_FACTOR = 8  # 2511's VAE; the pipeline packs 2x2 latent patches into one token


@dataclass(frozen=True)
class SolverOmniSettings:
    """The solver and the grid indices where it restarts (the switches of the guidance mode; none without
    guidance truncation)."""

    name: str
    restarts: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "restarts": list(self.restarts)}

    @classmethod
    def from_payload(cls, raw: Any) -> "SolverOmniSettings":
        """The exported settings, as the worker reads them."""
        if not isinstance(raw, dict) or set(raw) != {"name", "restarts"}:
            keys = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
            raise ValueError(f"{SECTION} worker settings need exactly name and restarts, got {keys}")
        restarts = raw["restarts"]
        if not (isinstance(restarts, list) and all(isinstance(j, int) and j > 0 for j in restarts)
                and restarts == sorted(set(restarts))):
            raise ValueError(f"{SECTION}.restarts must be increasing grid indices > 0, got {restarts!r}")
        return cls(_solver_name(raw["name"]), tuple(restarts))


def _solver_name(name: Any) -> str:
    if name not in SOLVERS:
        raise ValueError(f"{SECTION}.name must be one of {SOLVERS}, got {name!r}")
    return name


def restart_indices(guidance: CfgSchedule | None, num_steps: int) -> tuple[int, ...]:
    """Grid indices in (0, num_steps) where the guidance mode differs from the index before: the boundaries of
    uncond_ranges strictly inside the grid, except where two ranges touch (no switch there)."""
    if guidance is None:
        return ()
    return tuple(j for j in range(1, num_steps) if guidance.mode(j, False) != guidance.mode(j - 1, False))


def validate(config: dict[str, Any], guidance: CfgSchedule | None = None) -> SolverOmniSettings:
    """The section's solver ({"name": "unipc" | "euler"}, nothing else), restarting at the switches of guidance."""
    raw = config[SECTION]
    if not isinstance(raw, dict):
        raise ValueError(f"{SECTION} must be an object with the solver name, got {type(raw).__name__}")
    if set(raw) != FIELDS:
        raise ValueError(f"{SECTION} accepts only name, got {sorted(raw)}")
    steps = config["sampling_params"]["num_inference_steps"]
    if not (isinstance(steps, int) and steps >= 1):
        raise ValueError(f"{SECTION} needs sampling_params.num_inference_steps >= 1, got {steps!r}")
    return SolverOmniSettings(_solver_name(raw["name"]), restart_indices(guidance, steps))


def activate(settings: SolverOmniSettings, backend_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, settings.to_dict(), backend_kwargs, environ)


def calculate_shift(image_seq_len: int, base_seq_len: int = 256, max_seq_len: int = 4096, base_shift: float = 0.5,
                    max_shift: float = 1.15) -> float:
    """mu of the exponential time shift, linear in the latent sequence length: diffusers' calculate_shift (the
    copy in pipelines/qwenimage/pipeline_qwenimage_edit_plus.py), term for term."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def pipeline_mu(scheduler_config: Any, seq_len: int) -> float:
    """mu as the pipeline computes it from its scheduler config, with diffusers' defaults for missing keys."""
    get = scheduler_config.get
    return calculate_shift(seq_len, get("base_image_seq_len", 256), get("max_image_seq_len", 4096),
                           get("base_shift", 0.5), get("max_shift", 1.15))


def image_seq_len(width: int, height: int) -> int:
    """Packed noise-latent tokens of a width x height target: the pipeline rounds the size down to a multiple of 16
    (vae_scale_factor 8 x the 2x2 patch) and packs one token per 16 x 16 pixels."""
    multiple = 2 * VAE_SCALE_FACTOR
    return (int(height) // multiple) * (int(width) // multiple)


def plain_grid(scheduler_config: dict[str, Any], steps: int, seq_len: int, mu: float | None = None) -> dict[str, Any]:
    """mu, sigmas and timesteps of plain N-step sampling at seq_len latent tokens: linspace sigmas and the image-size
    mu (or the mu given: sigma_shift_omni's), set on a FlowMatchEulerDiscreteScheduler with the model's config on the
    CPU."""
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler

    euler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    mu = pipeline_mu(scheduler_config, seq_len) if mu is None else mu
    euler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device="cpu", mu=mu)
    return {"mu": float(mu), "sigmas": [float(v) for v in euler.sigmas],
            "timesteps": [float(v) for v in euler.timesteps]}


def expected_grid(scheduler_config: dict[str, Any], steps: int, width: int, height: int) -> dict[str, Any]:
    """What a request of this image size must record: its latent length and plain N-step sampling's grid."""
    seq_len = image_seq_len(width, height)
    return {"size": [int(width), int(height)], "image_seq_len": seq_len,
            **plain_grid(scheduler_config, steps, seq_len)}


def load_scheduler_config(model_path: str | Path, section: str = SECTION) -> dict[str, Any]:
    """The model's scheduler config (what the pipeline's scheduler is built from), refused unless it is Euler's; the
    refusals name the section that needs it."""
    path = Path(model_path) / "scheduler" / "scheduler_config.json"
    if not path.is_file():
        raise ValueError(f"{section} needs the model's scheduler config {path} to check every request's grid")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("_class_name") != EULER:
        raise ValueError(f"{section} expects the model's {EULER}, its scheduler config names "
                         f"{config.get('_class_name')!r}")
    return config


def _new_solver(name: str, euler_config: Any, sigmas: Any, timesteps: Any) -> Any:
    """A solver on the grid (sigmas, timesteps), at its first step."""
    from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler

    if name == "euler":
        solver = FlowMatchEulerDiscreteScheduler.from_config(euler_config)
        grid_solvers.follow_euler_grid(solver, sigmas, timesteps)
    else:
        solver = UniPCMultistepScheduler.from_config(
            grid_solvers.multistep_config(name, euler_config["num_train_timesteps"]))
        grid_solvers.follow_multistep_grid(solver, solver.set_timesteps, sigmas, timesteps, timesteps.device)
    solver.set_begin_index(0)  # its first step is the grid's first: no timestep lookup
    return solver


class SolverOmniHook:
    """Per-request state of one patched pipeline instance (one rank)."""

    def __init__(self, settings: SolverOmniSettings) -> None:
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.index = 0
        self.solver: Any = None
        self.grid: dict[str, Any] | None = None
        self.timesteps: list[Any] = []  # the t the loop passed, per index
        self.restarted: list[int] = []
        self.world_size = omni_patch.distributed()[1]

    def begin(self, scheduler: Any, latents: Any) -> None:
        """Grid index 0 of a request: take the grid of the pipeline's scheduler and build a new solver on it."""
        if type(scheduler).__name__ != EULER:
            raise RuntimeError(f"{SECTION} expects the pipeline's {EULER}, found {type(scheduler).__name__}")
        seq_len = int(latents.size(1))
        self.grid = {"config": scheduler.config, "sigmas": scheduler.sigmas.clone(),
                     "timesteps": scheduler.timesteps.clone(), "image_seq_len": seq_len,
                     "mu": pipeline_mu(scheduler.config, seq_len)}
        self.solver = self._solver_from(0)

    def restart(self, index: int) -> None:
        """A new solver on the rest of the grid, at a switch of the guidance mode."""
        self.solver = self._solver_from(index)
        self.restarted.append(index)

    def _solver_from(self, index: int) -> Any:
        grid = self.grid
        return _new_solver(self.settings.name, grid["config"], grid["sigmas"][index:], grid["timesteps"][index:])

    def step(self, noise_pred: Any, t: Any, latents: Any) -> Any:
        if self.settings.name == "euler":
            return self.solver.step(noise_pred, t, latents, return_dict=False)[0]
        return grid_solvers.upcast_step(self.solver.step, noise_pred, t, latents)

    def report(self) -> dict[str, Any]:
        grid = self.grid or {}
        sigmas = grid.get("sigmas")
        return {"name": self.settings.name, "solver_class": type(self.solver).__name__ if self.solver else None,
                "image_seq_len": grid.get("image_seq_len"), "mu": grid.get("mu"),
                "sigmas": None if sigmas is None else [float(v) for v in sigmas.cpu()],
                "timesteps": [float(t) for t in self.timesteps], "restarts": list(self.restarted),
                "steps": self.index, "world_size": self.world_size}


def attach(pipeline: Any, settings: SolverOmniSettings) -> None:
    """Replace forward and scheduler_step_maybe_with_cfg with instance attributes; the originals are kept in
    pipeline._flow_solver_omni_originals, so attaching again rewraps them instead of the wrappers."""
    originals = omni_patch.keep_originals(pipeline, "_flow_solver_omni_originals", _WRAPPED)
    hook = SolverOmniHook(settings)

    def scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                      generator=None):
        scheduler = pipeline.scheduler if per_request_scheduler is None else per_request_scheduler
        j = hook.index
        if scheduler.step_index not in (None, j):
            raise RuntimeError(f"scheduler step_index {scheduler.step_index} != {SECTION} index {j}")
        if j == 0:
            hook.begin(scheduler, latents)
        elif scheduler.step_index is None:  # the scheduler was set again: another loop without forward's reset
            raise RuntimeError(f"{SECTION}: a new denoising loop began at index {j} of the request; refusing to carry "
                               "the solver into it")
        elif j in settings.restarts:
            hook.restart(j)
        hook.timesteps.append(t)
        # The pipeline's own scheduler keeps stepping, so its step index stays the loop's; its update is not used.
        originals["scheduler_step_maybe_with_cfg"](noise_pred, t, latents, do_true_cfg,
                                                   per_request_scheduler=per_request_scheduler, generator=generator)
        out = hook.step(noise_pred, t, latents)
        hook.index += 1
        return out

    def forward(req, *args, **kwargs):
        hook.reset()
        result = originals["forward"](req, *args, **kwargs)
        total = None if hook.grid is None else len(hook.grid["timesteps"])
        if hook.index != total:
            raise RuntimeError(f"{SECTION} saw {hook.index} of {total} scheduler steps; refusing a partial run")
        omni_patch.write_trace(req, TRACE_ARG, settings.to_dict(), hook.report(), omni_patch.distributed()[0])
        return result

    pipeline.scheduler_step_maybe_with_cfg = scheduler_step_maybe_with_cfg
    pipeline.forward = forward
    pipeline._flow_solver_omni_hook = hook


def install(settings: SolverOmniSettings, pipeline_cls: type | None = None) -> None:
    """Patch every pipeline built in this (worker) process after this call."""
    omni_patch.install_init_hook(pipeline_cls, _MARKER, lambda pipeline: attach(pipeline, settings))


def install_from_env(environ: dict[str, str] | None = None,
                     pipeline_cls: type | None = None) -> SolverOmniSettings | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    settings = SolverOmniSettings.from_payload(json.loads(raw))
    install(settings, pipeline_cls)
    return settings


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace(SECTION, trace_path)


def summarize(telemetry: dict[str, Any], settings: SolverOmniSettings, expected: dict[str, Any],
              num_gpus: int) -> dict[str, Any]:
    """The request's record, refused unless the worker ran these settings on num_gpus ranks over the expected grid
    (expected_grid: plain N-step sampling at the request's image size), with the timesteps of that grid and restarts
    at exactly the settings' indices. The record's ``mu`` is informational (the worker computes it with the formula
    expected_grid uses, see the module docstring); the sigmas and timesteps are the grid check."""
    report = telemetry["report"]
    problems = []
    if telemetry.get("settings") != settings.to_dict():
        problems.append(f"settings {telemetry.get('settings')} != config {settings.to_dict()}")
    if report.get("world_size") != num_gpus:
        problems.append(f"world size {report.get('world_size')} != num_gpus {num_gpus}")
    steps = len(expected["timesteps"])
    if report.get("steps") != steps:
        problems.append(f"{report.get('steps')} scheduler steps, plain sampling has {steps}")
    if report.get("image_seq_len") != expected["image_seq_len"]:
        problems.append(f"latent sequence length {report.get('image_seq_len')} != {expected['image_seq_len']} of "
                        f"{expected['size'][0]}x{expected['size'][1]}")
    recorded = (report.get("sigmas") or []) + report["timesteps"]
    if (report.get("sigmas") is None or not all(math.isfinite(v) for v in recorded)
            or not grid_solvers.grid_matches(report, expected)):
        problems.append(f"the sigma grid differs from plain {steps}-step sampling at "
                        f"{expected['size'][0]}x{expected['size'][1]} (mu {report.get('mu')} vs {expected['mu']})")
    if report.get("restarts") != list(settings.restarts):
        problems.append(f"restarts {report.get('restarts')} != {list(settings.restarts)}")
    if problems:
        raise RuntimeError(f"{SECTION} trace refused: " + "; ".join(problems))
    keys = ("name", "solver_class", "image_seq_len", "mu", "sigmas", "timesteps", "restarts", "steps", "world_size")
    return {**{key: report[key] for key in keys}, "grid_matches_default": True}
