"""A sigma-grid time shift for Qwen-Image-Edit-2511 on vLLM-Omni 0.26 (config key ``sigma_shift_omni``).

How the pipeline builds its grid. For every request QwenImageEditPlusPipeline.forward reads
``req.sampling_params.sigmas`` (vllm_omni/diffusion/models/qwen_image/pipeline_qwen_image_edit_plus.py:663; our
backend never sets it) and calls ``timesteps, n = self.prepare_timesteps(N, sigmas, latents.shape[1])`` (:759).
prepare_timesteps (:588-603) takes linspace(1, 1/N, N) sigmas by default (:589), mu = calculate_shift(seq_len, 256,
8192, 0.5, 0.9) with the values of the scheduler config (:590-596; the formula is pipeline_qwen_image.py:94-104), and
calls ``retrieve_timesteps(self.scheduler, N, sigmas=sigmas, mu=mu)`` (:597-602), which calls
``scheduler.set_timesteps(sigmas=sigmas, device=None, mu=mu)`` (pipeline_qwen_image_edit.py:191-200). diffusers'
FlowMatchEulerDiscreteScheduler.set_timesteps (scheduling_flow_match_euler_discrete.py:282-384) applies the exponential
time shift exp(mu) / (exp(mu) + (1/sigma - 1)) (:347-348, 648-649), stretches the grid to shift_terminal 0.02
(:353-354, 261-280) and appends 0 (:377-379): the shift is e^mu. The loop only reads that grid: diffuse passes
t / 1000 of those timesteps to the transformer (qwen_image/cfg_parallel.py:74, 89), and the Euler step takes
sigmas[step_index] and sigmas[step_index + 1] (scheduling_flow_match_euler_discrete.py:500-502, 513). So changing mu
in prepare_timesteps changes both, and nothing else needs touching.

The patch. Wiring follows solver_omni and guidance_omni (``omni_patch``): the backend validates the section,
``activate`` exports the settings in QWEN_SIGMA_SHIFT_OMNI_CONFIG and loads the shared worker extension, whose import
in each diffusion worker installs the patch (``install_from_env``); rank 0 writes the per-request trace to the path in
sampling extra_args. One GPU only. It wraps two methods of each pipeline instance:

* ``prepare_timesteps(N, sigmas, image_seq_len)``: the original's steps, linspace sigmas (:589) and
  retrieve_timesteps (:597-602, imported from the pipeline's module, pipeline_qwen_image_edit_plus.py:35-39), with
  the settings' mu in place of the pipeline's. It refuses request sigmas (we never pass them) and a second call in one
  request, and records the scheduler's sigmas (the tensor object), the timesteps, the latent sequence length, the mu
  it used and the mu of the pipeline's formula.
* ``forward``: resets the record, runs the original, then refuses a request that never called prepare_timesteps,
  whose scheduler sigmas were replaced (compared by identity, not value: the one-step grid is NaN), or whose
  scheduler did not step once per grid step; then rank 0 writes the trace.

It replaces neither the module's calculate_shift (a global change, other pipelines would get it too) nor the
scheduler's set_timesteps (a diffusers object others call outside the pipeline, e.g. solver_omni's own schedulers,
solver_omni.py:180-192). It copies only prepare_timesteps and relies on retrieve_timesteps, so both sources are pinned
(``SOURCE_HASHES``, vLLM-Omni 0.26.0) and checked when the patch installs on the real class; a mismatch refuses, and so
does an edit-plus module whose retrieve_timesteps is not the pinned function of pipeline_qwen_image_edit.
vLLM-Omni's start-up dummy run (one step, no trace path) goes through the wrappers like any request: at one step the
2511 grid is [nan, 0] for any mu (shift_terminal's stretch divides by zero), and without a trace path nothing is
written.

Settings, trace and the backend's check. ``{"shift": 3.0}`` sets mu = ln(shift) for every image size;
``{"shift": "pipeline"}`` keeps the pipeline's formula (``solver_omni.pipeline_mu``), the identity. Only mu changes:
shift_terminal stays 0.02. The trace holds the settings, ``image_seq_len``, ``mu_used``, ``mu_pipeline``, the sigmas,
the timesteps, ``steps`` (the scheduler's step index at the end), ``num_steps`` (the grid's) and the world size. The
backend recomputes the grid on the CPU for every request (``expected_grid``: a FlowMatchEulerDiscreteScheduler from
the model's scheduler config, ``solver_omni.load_scheduler_config``, at the request's latent length and the settings'
mu) and ``summarize`` refuses a trace with other settings, world size, step count or latent length, a grid that fails
``grid_solvers.grid_matches`` (mu 1e-9, sigma 1e-6, t 1e-3) or holds a non-finite value, or a ``mu_pipeline`` off by
more than 1e-9.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import grid_solvers, omni_patch, solver_omni
from .sections import SectionSpec, Tag

SECTION = "sigma_shift_omni"
FIELDS = frozenset({"shift"})  # what validate accepts
SETTINGS_ENV = "QWEN_SIGMA_SHIFT_OMNI_CONFIG"
TRACE_ARG = "sigma_shift_omni_trace_path"
PIPELINE = "pipeline"  # the shift value that keeps the pipeline's own mu (the identity)
SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV,
                   tags=(Tag("steps", 'sigma_shift_omni.shift other than "pipeline"',
                             off=lambda s: s.get("shift") == PIPELINE),))
_MARKER = "_sigma_shift_omni_original"
_ORIGINALS = "_sigma_shift_omni_originals"
_WRAPPED = ("forward", "prepare_timesteps")
_PIPELINE_MODULE = "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"
_RETRIEVE_MODULE = "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit"  # defines retrieve_timesteps
# "module:qualname" -> sha256 of inspect.getsource (ref_reuse_omni_block.source_hash): the method the wrapper copies
# and the function it calls, computed from vLLM-Omni 0.26.0
SOURCE_HASHES: dict[str, str] = {
    f"{_PIPELINE_MODULE}:QwenImageEditPlusPipeline.prepare_timesteps":
        "9668132942672290efc8abd9a427113b119e8529ecf596d55b2b55a084c6ef92",
    f"{_RETRIEVE_MODULE}:retrieve_timesteps": "8e9b5664ad9dfe85288935291dd344b28cc06790add7559e69dbbb49f4163121",
}


@dataclass(frozen=True)
class SigmaShiftSettings:
    """The shift: "pipeline" (the pipeline's image-size mu) or a number > 0 (mu = ln(shift) at every size)."""

    shift: float | str

    def to_dict(self) -> dict[str, Any]:
        return {"shift": self.shift}

    @classmethod
    def from_payload(cls, raw: Any) -> "SigmaShiftSettings":
        """The exported settings, as the worker reads them (validate's checks of the section)."""
        return _parse(raw)


def _parse(raw: Any) -> SigmaShiftSettings:
    if not isinstance(raw, dict):
        raise ValueError(f"{SECTION} must be an object with the shift, got {type(raw).__name__}")
    if set(raw) != FIELDS:
        raise ValueError(f"{SECTION} accepts only shift, got {sorted(raw)}")
    shift = raw["shift"]
    if shift == PIPELINE:
        return SigmaShiftSettings(PIPELINE)
    if not (isinstance(shift, (int, float)) and not isinstance(shift, bool) and math.isfinite(shift) and shift > 0):
        raise ValueError(f'{SECTION}.shift must be "pipeline" or a finite number > 0, got {shift!r}')
    return SigmaShiftSettings(float(shift))


def validate(config: dict[str, Any]) -> SigmaShiftSettings:
    """The section's shift ({"shift": "pipeline" | a finite number > 0}, nothing else)."""
    settings = _parse(config[SECTION])
    steps = config["sampling_params"]["num_inference_steps"]
    if not (isinstance(steps, int) and steps >= 1):
        raise ValueError(f"{SECTION} needs sampling_params.num_inference_steps >= 1, got {steps!r}")
    return settings


def activate(settings: SigmaShiftSettings, backend_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, settings.to_dict(), backend_kwargs, environ)


def mu_for(settings: SigmaShiftSettings, scheduler_config: Mapping[str, Any], image_seq_len: int) -> float:
    """The mu the shifted grid uses: the pipeline's formula for "pipeline", else ln(shift) whatever the size."""
    if settings.shift == PIPELINE:
        return solver_omni.pipeline_mu(scheduler_config, image_seq_len)
    return math.log(settings.shift)


def expected_grid(scheduler_config: dict[str, Any], steps: int, width: int, height: int,
                  settings: SigmaShiftSettings) -> dict[str, Any]:
    """What a request of this image size must record: its latent length, the pipeline formula's mu and the N-step grid
    at the settings' mu."""
    seq_len = solver_omni.image_seq_len(width, height)
    grid = solver_omni.plain_grid(scheduler_config, steps, seq_len, mu=mu_for(settings, scheduler_config, seq_len))
    return {"size": [int(width), int(height)], "image_seq_len": seq_len, "mu": grid["mu"],
            "mu_pipeline": float(solver_omni.pipeline_mu(scheduler_config, seq_len)), "sigmas": grid["sigmas"],
            "timesteps": grid["timesteps"]}


class SigmaShiftHook:
    """Per-request state of one patched pipeline instance (one rank)."""

    def __init__(self, settings: SigmaShiftSettings) -> None:
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.grid: dict[str, Any] | None = None  # what prepare_timesteps set
        self.steps: int | None = None  # the scheduler's step index at the end of the request
        self.world_size = omni_patch.distributed()[1]

    def report(self) -> dict[str, Any]:
        grid = self.grid or {}
        sigmas, timesteps = grid.get("sigmas"), grid.get("timesteps")
        return {"image_seq_len": grid.get("image_seq_len"), "mu_used": grid.get("mu_used"),
                "mu_pipeline": grid.get("mu_pipeline"),
                "sigmas": None if sigmas is None else [float(v) for v in sigmas.cpu()],
                "timesteps": None if timesteps is None else [float(t) for t in timesteps.cpu()],
                "steps": self.steps, "num_steps": grid.get("num_steps"), "world_size": self.world_size}


def attach(pipeline: Any, settings: SigmaShiftSettings, retrieve: Callable[..., Any] | None = None) -> None:
    """Replace prepare_timesteps and forward with instance attributes; the originals are kept in
    pipeline._sigma_shift_omni_originals, so attaching again rewraps them instead of the wrappers. ``retrieve`` is
    vLLM-Omni's retrieve_timesteps (from the pipeline's module, imported at the first call) unless given."""
    import numpy as np

    originals = omni_patch.keep_originals(pipeline, _ORIGINALS, _WRAPPED)
    hook = SigmaShiftHook(settings)

    def prepare_timesteps(num_inference_steps, sigmas, image_seq_len):
        nonlocal retrieve
        if sigmas is not None:
            raise RuntimeError(f"{SECTION}: the request passes its own sigmas; refusing to shift them")
        if hook.grid is not None:
            raise RuntimeError(f"{SECTION}: prepare_timesteps twice in one request")
        if retrieve is None:
            retrieve = importlib.import_module(_PIPELINE_MODULE).retrieve_timesteps
        scheduler = pipeline.scheduler
        mu = mu_for(settings, scheduler.config, image_seq_len)
        mu_pipeline = solver_omni.pipeline_mu(scheduler.config, image_seq_len)
        # the original's lines 589 and 597-602, with mu from the settings
        timesteps, n = retrieve(scheduler, num_inference_steps,
                                sigmas=np.linspace(1.0, 1 / num_inference_steps, num_inference_steps), mu=mu)
        hook.grid = {"sigmas": scheduler.sigmas, "timesteps": timesteps, "image_seq_len": int(image_seq_len),
                     "mu_used": float(mu), "mu_pipeline": float(mu_pipeline), "num_steps": int(n)}
        return timesteps, n

    def forward(req, *args, **kwargs):
        hook.reset()
        result = originals["forward"](req, *args, **kwargs)
        grid = hook.grid
        if grid is None:
            raise RuntimeError(f"{SECTION}: the request ran without prepare_timesteps")
        scheduler = pipeline.scheduler
        hook.steps = scheduler.step_index
        if scheduler.sigmas is not grid["sigmas"]:
            raise RuntimeError(f"{SECTION}: the scheduler's sigmas were replaced during the request")
        if hook.steps != grid["num_steps"]:
            raise RuntimeError(f"{SECTION} stepped {hook.steps} of {grid['num_steps']} steps on the shifted grid; "
                               "refusing a partial run")
        omni_patch.write_trace(req, TRACE_ARG, settings.to_dict(), hook.report(), omni_patch.distributed()[0])
        return result

    pipeline.prepare_timesteps = prepare_timesteps
    pipeline.forward = forward
    pipeline._sigma_shift_omni_hook = hook


def check_sources() -> None:
    """Refuse an installed vLLM-Omni whose prepare_timesteps or retrieve_timesteps differ from the pinned sources, or
    whose edit-plus module (where the wrapper takes retrieve_timesteps) holds another function than the pinned one of
    the edit module."""
    from . import ref_reuse_omni_block  # needs torch: imported in the worker only

    changed = sorted(name for name, pinned in SOURCE_HASHES.items()
                     if ref_reuse_omni_block.source_hash(name) != pinned)
    if changed:
        raise RuntimeError(f"{SECTION}: the installed sources of {changed} differ from the ones the wrapper was "
                           "written against (vLLM-Omni 0.26.0); refusing the shift")
    called, pinned = (importlib.import_module(name).retrieve_timesteps for name in (_PIPELINE_MODULE, _RETRIEVE_MODULE))
    if called is not pinned:
        raise RuntimeError(f"{SECTION}: {_PIPELINE_MODULE}.retrieve_timesteps is not {_RETRIEVE_MODULE}."
                           "retrieve_timesteps, whose source is pinned; refusing the shift")


def install(settings: SigmaShiftSettings, pipeline_cls: type | None = None) -> None:
    """Patch every pipeline built in this (worker) process after this call; on vLLM-Omni's own class (no
    pipeline_cls) only after its sources pass check_sources."""
    if pipeline_cls is None:
        check_sources()
    omni_patch.install_init_hook(pipeline_cls, _MARKER, lambda pipeline: attach(pipeline, settings))


def install_from_env(environ: dict[str, str] | None = None,
                     pipeline_cls: type | None = None) -> SigmaShiftSettings | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    settings = SigmaShiftSettings.from_payload(json.loads(raw))
    install(settings, pipeline_cls)
    return settings


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace(SECTION, trace_path)


def _finite(values: Any) -> bool:
    return isinstance(values, list) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def summarize(telemetry: dict[str, Any], settings: SigmaShiftSettings, expected: dict[str, Any],
              num_gpus: int) -> dict[str, Any]:
    """The request's record, refused unless the worker ran these settings on num_gpus ranks, stepped once per grid
    step at the request's latent length, and recorded the expected grid (expected_grid: the N-step grid at the
    settings' mu for the request's image size) and the pipeline formula's mu."""
    report = telemetry["report"]
    problems = []
    if telemetry.get("settings") != settings.to_dict():
        problems.append(f"settings {telemetry.get('settings')} != config {settings.to_dict()}")
    if report.get("world_size") != num_gpus:
        problems.append(f"world size {report.get('world_size')} != num_gpus {num_gpus}")
    steps = len(expected["timesteps"])
    if report.get("steps") != steps:
        problems.append(f"{report.get('steps')} scheduler steps, the grid has {steps}")
    size = f"{expected['size'][0]}x{expected['size'][1]}"
    if report.get("image_seq_len") != expected["image_seq_len"]:
        problems.append(f"latent sequence length {report.get('image_seq_len')} != {expected['image_seq_len']} of "
                        f"{size}")
    recorded = {"mu": report.get("mu_used"), "sigmas": report.get("sigmas"), "timesteps": report.get("timesteps")}
    if not (_finite([recorded["mu"]]) and _finite(recorded["sigmas"]) and _finite(recorded["timesteps"])
            and grid_solvers.grid_matches(recorded, expected)):
        problems.append(f"the sigma grid differs from the expected {steps}-step grid at {size} "
                        f"(mu {recorded['mu']} vs {expected['mu']})")
    mu_pipeline = report.get("mu_pipeline")
    if not (_finite([mu_pipeline]) and abs(mu_pipeline - expected["mu_pipeline"]) <= 1e-9):
        problems.append(f"mu_pipeline {mu_pipeline} != {expected['mu_pipeline']}")
    if problems:
        raise RuntimeError(f"{SECTION} trace refused: " + "; ".join(problems))
    keys = ("image_seq_len", "mu_used", "mu_pipeline", "sigmas", "timesteps", "steps", "world_size")
    return {"shift": settings.shift, **{key: report[key] for key in keys}, "grid_matches_expected": True}
