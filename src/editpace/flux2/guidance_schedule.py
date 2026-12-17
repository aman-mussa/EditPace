"""Per-step control of the guidance branch of Flux2KleinPipeline (FLUX.2-klein-base-9B).

The pipeline (diffusers 0.38) runs, in every step, the conditional forward and then, only while
``pipeline._guidance_scale > 1``, the negative (empty prompt) forward, and combines both with the scale passed
to the call. ``sampling_params.guidance_schedule`` decides per step whether that second forward runs:

* ``guided_ranges``: ``[start, end)`` step ranges (0-based) with guidance; the other steps use the conditional
  prediction only (guidance interval, late-only placement, reduced frequency). Absent: every step is guided.
* ``adaptive_gamma``: adaptive guidance (arXiv 2312.12487). After every guided step the cosine similarity of
  the conditional and unconditional predictions on the target latent tokens is measured; once it is
  ``>= adaptive_gamma`` no later step runs the negative branch. A value above 1 never stops (pass-through).

Mechanism: the smallest wrapper around ``transformer.forward`` sets ``_guidance_scale`` (to the configured
scale or to 1) on the first forward of every step, before the pipeline reads it, counts the forwards and keeps
the two predictions of the step; the step-end callback measures their cosine on the target tokens
(``latents`` in ``callback_kwargs`` gives the token count), applies the adaptive stop and advances the step.
"""
from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

FIELDS = frozenset({"guided_ranges", "adaptive_gamma"})
MAX_GAMMA = 2.0
Ranges = tuple[tuple[int, int], ...]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_ranges(value: Any, num_steps: int) -> Ranges:
    if not isinstance(value, list) or not value:
        raise ValueError("guided_ranges must be a non-empty list of [start, end) step ranges")
    ranges = []
    for item in value:
        if not (isinstance(item, list) and len(item) == 2 and all(_is_int(x) for x in item)):
            raise ValueError(f"guided_ranges entries must be [start, end] integer pairs, received {item!r}")
        start, end = item
        if not 0 <= start < end <= num_steps:
            raise ValueError(f"guided_ranges range {item} must satisfy 0 <= start < end <= {num_steps}")
        ranges.append((start, end))
    ranges.sort()
    for (_, previous_end), (start, _) in zip(ranges, ranges[1:]):
        if start < previous_end:
            raise ValueError("guided_ranges overlap")
    return tuple(ranges)


@dataclass(frozen=True)
class GuidanceSchedule:
    guided_ranges: Ranges | None = None  # None: every step is guided
    adaptive_gamma: float | None = None  # stop guidance once cos(cond, uncond) >= gamma

    @classmethod
    def from_config(cls, raw: Any, num_steps: int) -> "GuidanceSchedule":
        if not isinstance(raw, dict):
            raise ValueError("guidance_schedule must be an object")
        unknown = set(raw) - FIELDS
        if unknown:
            raise ValueError(f"Unknown guidance_schedule fields: {sorted(unknown)}")
        ranges = None if "guided_ranges" not in raw else _parse_ranges(raw["guided_ranges"], num_steps)
        gamma = raw.get("adaptive_gamma")
        if gamma is not None and (isinstance(gamma, bool) or not isinstance(gamma, (int, float))
                                  or not 0 < gamma <= MAX_GAMMA):
            raise ValueError(f"adaptive_gamma must be a number in (0, {MAX_GAMMA}], received {gamma!r}")
        return cls(ranges, None if gamma is None else float(gamma))

    def in_ranges(self, step: int) -> bool:
        return self.guided_ranges is None or any(start <= step < end for start, end in self.guided_ranges)

    def to_dict(self) -> dict[str, Any]:
        return {"guided_ranges": None if self.guided_ranges is None else [list(r) for r in self.guided_ranges],
                "adaptive_gamma": self.adaptive_gamma}


def validate_guidance_schedule(backend: str, sampling: dict[str, Any]) -> None:
    """Contract check for ``sampling_params.guidance_schedule`` on the base track."""
    if backend != "diffusers":
        raise ValueError("guidance_schedule is implemented by the diffusers backend only")
    if "guidance_steps" in sampling:
        raise ValueError("guidance_schedule and guidance_steps are mutually exclusive")
    scale = sampling.get("guidance_scale")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 1.0:
        raise ValueError("guidance_schedule needs a guidance branch (guidance_scale > 1)")
    GuidanceSchedule.from_config(sampling["guidance_schedule"], sampling["num_inference_steps"])


class GuidanceController:
    def __init__(self, pipeline: Any, schedule: GuidanceSchedule, guidance_scale: float) -> None:
        if guidance_scale <= 1:
            raise ValueError("guidance_schedule needs a guidance branch (guidance_scale > 1)")
        # weak: the backend keeps the controller after close(), and the pipeline must be freed there
        self._pipeline = weakref.ref(pipeline)
        self.schedule = schedule
        self.scale = float(guidance_scale)
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._step_outputs: list[Any] = []
        self._stopped = False
        self._stop_step: int | None = None
        self.forwards = 0
        self.steps: list[dict[str, Any]] = []

    def guided(self, step: int) -> bool:
        return not self._stopped and self.schedule.in_ranges(step)

    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        def controlled(*args: Any, **kwargs: Any) -> Any:
            if not self._step_outputs:  # the conditional forward opens the step; the pipeline reads the scale after it
                self._pipeline()._guidance_scale = self.scale if self.guided(self._step) else 1.0
            output = forward(*args, **kwargs)
            self.forwards += 1
            self._step_outputs.append(output[0])
            return output

        return controlled

    def callback(self, pipeline: Any, step: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
        if step != self._step:
            raise RuntimeError(f"guidance_schedule expected the end of step {self._step}, received {step}")
        outputs, self._step_outputs = self._step_outputs, []
        if len(outputs) not in (1, 2):
            raise RuntimeError(f"step {step} ran {len(outputs)} transformer forwards; expected 1 or 2")
        cosine = None
        if len(outputs) == 2:
            import torch

            tokens = callback_kwargs["latents"].shape[1]
            cond, uncond = (o[:, :tokens].to(torch.float32).flatten() for o in outputs)
            # kept on the device; only the adaptive decision needs the value now (one host sync per guided step)
            cosine = torch.nn.functional.cosine_similarity(cond, uncond, dim=0)
            gamma = self.schedule.adaptive_gamma
            if gamma is not None and not self._stopped and float(cosine) >= gamma:
                self._stopped = True
                self._stop_step = step
        self.steps.append({"step": step, "forwards": len(outputs), "cos_cond_uncond": cosine})
        self._step = step + 1
        return {}

    def report(self) -> dict[str, Any]:
        return {
            "schedule": self.schedule.to_dict(),
            "guidance_scale": self.scale,
            "steps_total": len(self.steps),
            "forwards": self.forwards,
            "uncond_forwards": sum(s["forwards"] == 2 for s in self.steps),
            "guided_steps": [s["step"] for s in self.steps if s["forwards"] == 2],
            "adaptive_stop_step": self._stop_step,
            "cos_cond_uncond": [None if s["cos_cond_uncond"] is None else float(s["cos_cond_uncond"])
                                for s in self.steps],
        }

    def metrics(self) -> dict[str, Any]:
        return {"guidance_schedule": self.report()}


def install_guidance_schedule(pipeline: Any, sampling: dict[str, Any]) -> GuidanceController | None:
    """Wrap ``pipeline.transformer.forward`` when the config has a guidance_schedule; None otherwise."""
    if "guidance_schedule" not in sampling:
        return None
    schedule = GuidanceSchedule.from_config(sampling["guidance_schedule"], sampling["num_inference_steps"])
    controller = GuidanceController(pipeline, schedule, sampling["guidance_scale"])
    pipeline.transformer.forward = controller.wrap(pipeline.transformer.forward)
    return controller
