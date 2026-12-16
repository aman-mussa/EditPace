"""Per-step control of the true-CFG unconditional branch.

QwenImageEditPlusPipeline calls the transformer twice per denoising step, first
for the instruction (cond) and then for the empty prompt (uncond), then combines
them as ``comb = u + w (c - u)`` and rescales each token to ``||c||``. The
controller wraps ``transformer.forward`` and, step by step, either

* ``cfg``: runs the uncond forward as usual;
* ``cond_only``: answers the uncond call with the cond output, so ``comb == c``
  and the rescale factor is exactly 1: the step is cond-only and the second
  DiT forward is skipped (guidance-interval / CFG-truncation methods);
* ``noedit``: answers it with the analytic no-edit velocity ``(x_t - z_src) / sigma``,
  the flow that leads straight back to the source latent (Floros et al.,
  arXiv 2610.21550), also without a DiT forward.

It also records, per step, how much the guidance changed the cond prediction.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, get, on, partial, settings_fields

Ranges = tuple[tuple[int, int], ...]
MODES = ("cfg", "cond_only", "noedit")


def _in_ranges(step: int, ranges: Ranges) -> bool:
    return any(start <= step < end for start, end in ranges)


def _parse_ranges(value: Any, name: str, num_steps: int) -> Ranges:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of [start, end) step ranges")
    ranges = []
    for item in value:
        if not (isinstance(item, list) and len(item) == 2 and all(isinstance(x, int) for x in item)):
            raise ValueError(f"{name} entries must be [start, end] integer pairs")
        start, end = item
        if not 0 <= start < end <= num_steps:
            raise ValueError(f"{name} range {item} must satisfy 0 <= start < end <= {num_steps}")
        ranges.append((start, end))
    ranges.sort()
    for (_, previous_end), (start, _) in zip(ranges, ranges[1:]):
        if start < previous_end:
            raise ValueError(f"{name} ranges overlap")
    return tuple(ranges)


@dataclass(frozen=True)
class CfgSchedule:
    uncond_ranges: Ranges | None = None  # None: compute the uncond branch at every step
    noedit_ranges: Ranges = ()
    adaptive_gamma: float | None = None  # stop CFG once cos(guided, cond) exceeds it
    diagnostics: bool = False  # keep per-token ||c - u|| maps

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "CfgSchedule":
        unknown = set(raw) - {"uncond_ranges", "noedit_ranges", "adaptive_gamma", "diagnostics"}
        if unknown:
            raise ValueError(f"Unknown cfg_schedule fields: {sorted(unknown)}")
        uncond = raw.get("uncond_ranges")
        uncond_ranges = None if uncond is None else _parse_ranges(uncond, "uncond_ranges", num_steps)
        noedit_ranges = _parse_ranges(raw.get("noedit_ranges", []), "noedit_ranges", num_steps)
        if uncond_ranges and any(
            _in_ranges(step, uncond_ranges) for start, end in noedit_ranges for step in range(start, end)
        ):
            raise ValueError("noedit_ranges and uncond_ranges must not overlap")
        gamma = raw.get("adaptive_gamma")
        if gamma is not None and not (isinstance(gamma, (int, float)) and 0 <= gamma < 1):
            raise ValueError("adaptive_gamma must be in [0, 1)")
        diagnostics = raw.get("diagnostics", False)
        if not isinstance(diagnostics, bool):
            raise ValueError("diagnostics must be boolean")
        return cls(uncond_ranges, noedit_ranges, None if gamma is None else float(gamma), diagnostics)

    def mode(self, step: int, adaptive_off: bool) -> str:
        if _in_ranges(step, self.noedit_ranges):
            return "noedit"
        if adaptive_off:
            return "cond_only"
        if self.uncond_ranges is None or _in_ranges(step, self.uncond_ranges):
            return "cfg"
        return "cond_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "uncond_ranges": None if self.uncond_ranges is None else [list(r) for r in self.uncond_ranges],
            "noedit_ranges": [list(r) for r in self.noedit_ranges],
            "adaptive_gamma": self.adaptive_gamma,
            "diagnostics": self.diagnostics,
        }


class CfgController:
    def __init__(self, schedule: CfgSchedule, true_cfg_scale: float) -> None:
        if true_cfg_scale <= 1:
            raise ValueError("cfg_schedule needs true CFG (true_cfg_scale > 1)")
        self.schedule = schedule
        self.scale = float(true_cfg_scale)
        self.reset()

    @classmethod
    def from_config(cls, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "CfgController":
        """The controller the hook installs, built without the pipeline (also the hook's preflight check)."""
        return cls(CfgSchedule.from_config(raw, sampling_params["num_inference_steps"]),
                   sampling_params["true_cfg_scale"])

    def reset(self) -> None:
        self._calls = 0
        self._cond: tuple[Any, dict[str, Any]] | None = None
        self._mode = "cfg"
        self._adaptive_off = False
        self._adaptive_stop_step: int | None = None
        self.steps: list[dict[str, Any]] = []
        self.delta_maps: list[Any] = []

    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        def controlled(*args: Any, **kwargs: Any) -> Any:
            step, branch = divmod(self._calls, 2)
            self._calls += 1
            if branch == 0:
                output = forward(*args, **kwargs)
                self._cond = (output, kwargs)
                self._mode = self.schedule.mode(step, self._adaptive_off)
                return output
            cond_output, cond_kwargs = self._cond
            self._check_same_step(cond_kwargs, kwargs)
            if self._mode == "cfg":
                output = forward(*args, **kwargs)
            elif self._mode == "cond_only":
                output = cond_output
            else:
                output = self._noedit_output(cond_output, kwargs)
            self._observe(step, cond_output, output, kwargs)
            return output

        return controlled

    @staticmethod
    def _check_same_step(cond_kwargs: dict[str, Any], kwargs: dict[str, Any]) -> None:
        import torch

        if not torch.equal(cond_kwargs["timestep"], kwargs["timestep"]):
            raise RuntimeError("cond and uncond calls must share the same timestep; branch order changed")

    @staticmethod
    def _target_tokens(kwargs: dict[str, Any]) -> int:
        return int(math.prod(kwargs["img_shapes"][0][0]))

    def _noedit_output(self, cond_output: Any, kwargs: dict[str, Any]) -> Any:
        import torch

        n = self._target_tokens(kwargs)
        shapes = kwargs["img_shapes"][0]
        hidden = kwargs["hidden_states"]
        if len(shapes) < 2 or tuple(shapes[1]) != tuple(shapes[0]) or hidden.shape[1] < 2 * n:
            raise RuntimeError("noedit needs one reference image on the same grid as the target")
        x_t, z_src = hidden[:, :n], hidden[:, n: 2 * n]
        sigma = kwargs["timestep"].to(torch.float32).view(-1, 1, 1)
        velocity = (x_t.to(torch.float32) - z_src.to(torch.float32)) / sigma
        sample = torch.zeros_like(cond_output[0])
        sample[:, :n] = velocity.to(sample.dtype)
        return (sample,)

    def _observe(self, step: int, cond_output: Any, uncond_output: Any, kwargs: dict[str, Any]) -> None:
        import torch

        n = self._target_tokens(kwargs)
        c = cond_output[0][:, :n].to(torch.float32)
        u = uncond_output[0][:, :n].to(torch.float32)
        comb = u + self.scale * (c - u)
        guided = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        delta = torch.norm(c - u, dim=-1)
        cosine = torch.nn.functional.cosine_similarity(guided.flatten(), c.flatten(), dim=0)
        record = {
            "step": step,
            "sigma": float(kwargs["timestep"].flatten()[0]),
            "mode": self._mode,
            "delta_norm_mean": float(delta.mean()),
            "cond_norm_mean": float(torch.norm(c, dim=-1).mean()),
            "guidance_rel": float(torch.norm(guided - c) / torch.norm(c)),
            "cos_guided_cond": float(cosine),
        }
        self.steps.append(record)
        if self.schedule.diagnostics:
            self.delta_maps.append(delta[0].to(torch.float16).cpu() if self._mode != "cond_only" else None)
        gamma = self.schedule.adaptive_gamma
        if gamma is not None and self._mode == "cfg" and not self._adaptive_off and record["cos_guided_cond"] > gamma:
            self._adaptive_off = True
            self._adaptive_stop_step = step

    def report(self) -> dict[str, Any]:
        modes = [record["mode"] for record in self.steps]
        return {
            "schedule": self.schedule.to_dict(),
            "steps_total": len(self.steps),
            "uncond_forwards": modes.count("cfg"),
            "cond_only_steps": modes.count("cond_only"),
            "noedit_steps": modes.count("noedit"),
            "adaptive_stop_step": self._adaptive_stop_step,
            "steps": self.steps,
        }



def _reduces_guidance(config: dict[str, Any], ctx: Any) -> bool:
    """cfg_schedule: steps cond-only (uncond_ranges), answered analytically (noedit_ranges), or an adaptive stop."""
    raw = get(config, "cfg_schedule")
    if not (on(raw) and isinstance(raw, dict)):
        return False
    return (partial("cfg_schedule", "uncond_ranges")(config, ctx) or on(raw.get("noedit_ranges"))
            or raw.get("adaptive_gamma") is not None)


@register_hook
class CfgScheduleBackendHook(DiffusersHook):
    """Per-step control of the unconditional branch; wraps the transformer forward."""

    key = "cfg_schedule"
    models = QWEN  # the 2511 pipeline's cond/uncond transformer calls
    fields = settings_fields(CfgSchedule)
    tags = (Tag("guidance", "cfg_schedule (truncation, interval, no-edit flow, adaptive stop)",
                test=_reduces_guidance),)
    order = 10
    group = FORWARD

    @staticmethod
    def check(config: dict[str, Any]) -> Any:
        return CfgController.from_config(config["cfg_schedule"], config["sampling_params"])

    def setup(self, pipeline: Any) -> None:
        self.controller = CfgController.from_config(self.config[self.key], self.config["sampling_params"])
        # Installed before the profiler so stage timing wraps the controlled forward.
        pipeline.transformer.forward = self.controller.wrap(pipeline.transformer.forward)

    def describe(self) -> Any:
        return self.controller.schedule.to_dict()

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics: dict[str, Any] = {self.key: self.controller.report()}
        if self.controller.schedule.diagnostics:
            metrics["cfg_delta_norms_path"] = self._save_delta_maps(request)
        return metrics

    def _save_delta_maps(self, request: Any) -> str:
        """Per-step, per-token ||cond - uncond|| as float16 [steps, tokens]; NaN where uncond was skipped."""
        import numpy as np

        maps = self.controller.delta_maps
        width = next((len(m) for m in maps if m is not None), 0)
        array = np.full((len(maps), width), np.nan, dtype=np.float16)
        for step, values in enumerate(maps):
            if values is not None:
                array[step] = values.numpy()
        path = request.input_path.parent / "cfg_delta_norms.npy"
        np.save(path, array)
        return str(path)
