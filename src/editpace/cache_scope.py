"""CacheScope (arXiv 2610.12530) for Qwen-Image-Edit-2511 with true CFG, on Diffusers.

No official code was released; this follows the paper and the code of
the base method it keeps unchanged, DiCache (arXiv 2508.17356, github.com/Bujiazi/DiCache,
``FLUX/run_flux_dicache.py``), which CacheScope's appendix C names as its reconstructor and
probe setting.

Per denoiser forward ``F = H o B_1 o E`` (``E`` = ``img_in``, ``B_1`` = the first
``probe_depth`` transformer blocks, ``H`` = the remaining blocks):

* probe: ``x_t = E(z_t)`` and ``y_t = B_1(x_t)`` (image stream: 4100 target + 4100 reference
  tokens) run on every forward;
* relative movements ``dx = d(x_t, x_{t-1})``, ``dy = d(y_t, y_{t-1})`` with
  ``d(u, v) = mean|u - v| / (mean|v| + eps)`` (App. B.1), against the same branch's previous
  forward (App. C.3);
* scheduling signal (App. A, Eq. 13): ``ratio`` = CacheScope ``dy / (dx + eps)``,
  ``delta_y`` = DiCache's raw ``dy`` (the paper's D arm), ``delta_minus`` = ``|dy - dx|``
  (DiCache's released default, the paper's M arm);
* online allocation (Eq. 11): forced exact steps are ``step <= int(retention_ratio * N)``
  and the last ``tail_steps`` steps (DiCache: ``cnt <= int(ret_ratio * num_steps)`` or the
  final step); elsewhere ``A += signal``, exact iff ``A >= tau`` (then ``A = 0``), else reuse;
* exact forward: the remaining blocks continue from the probe output (Eq. 12, nothing is
  recomputed); the image-stream residual ``r = h_out - x_t`` (``norm_out`` input minus
  ``img_in`` output) and the probe residual ``y_t - x_t`` enter that branch's cache;
* reuse forward: the remaining blocks are bypassed and the bounded first-order reconstructor
  of DiCache's released code gives ``h_out = x_t + r_{t1} + gamma (r_{t2} - r_{t1})`` with the
  two most recent exact residuals ``t1 < t2`` and
  ``gamma = clip(mean|(y_t - x_t) - p_{t1}| / mean|p_{t2} - p_{t1}|, 1, gamma_max)``
  (``p`` = probe residuals); with fewer than two exact residuals, ``h_out = x_t + r_{t2}``.

Under classifier-free guidance every quantity above (previous probe states, accumulator,
residual caches) is kept per branch (cond / uncond, by call parity) and each branch decides
on its own (App. C.3); the pipeline then combines the two outputs with its own rule
(``u + s (c - u)`` and the per-token rescale to ``||c||``).

Other modes on the same hooks:

* ``off``: hooks installed, nothing measured, nothing reused (must equal D0 byte for byte);
* ``trace``: every forward exact, all three signals measured on the dense trajectory and
  reported (the calibration diagnostic);
* ``replay`` (post-hoc R12 diagnostic, not in the paper): a fixed per-branch F/R ``schedule``
  with the same probe and reconstructor, to separate where the exact steps go from how the
  skipped ones are reconstructed (``gamma_max = 1`` turns the reconstructor into direct reuse of
  the latest exact residual, MagCache's rule).

Paper text vs released DiCache rule: App. C.2 writes ``r_{t2} + gamma (r_{t2} - r_{t1})`` with
``gamma >= 1``; DiCache's code (and CacheScope's Fig. 3) is ``r_{t1} + gamma (r_{t2} - r_{t1})``,
and App. C.2 says the rule is "inherited unchanged" from the released code, so the code is used.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields

MODES = ("adaptive", "off", "trace", "replay")
SIGNALS = ("ratio", "delta_y", "delta_minus")
BRANCHES = ("cond", "uncond")


# --------------------------------------------------------------------------- pure math
def signal_value(signal: str, dx: float, dy: float, eps: float) -> float:
    """Scheduling signal of App. A, Eq. 13."""
    if signal == "ratio":
        return dy / (dx + eps)
    if signal == "delta_y":
        return dy
    if signal == "delta_minus":
        return abs(dy - dx)
    raise ValueError(f"unknown signal {signal!r}")


def forced_steps(num_steps: int, retention_ratio: float, tail_steps: int) -> list[bool]:
    """DiCache's non-skippable steps: ``k <= int(ret * N)`` and the last ``tail_steps``."""
    head = int(retention_ratio * num_steps)
    return [k <= head or k >= num_steps - tail_steps for k in range(num_steps)]


@dataclass
class BranchState:
    """Accumulator of one CFG branch (Eq. 11)."""

    accumulated: float = 0.0
    exact: int = 0
    reused: int = 0
    decisions: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)

    def decide(self, step: int, forced: bool, signal: float | None, tau: float | None) -> bool:
        """Return True for an exact forward. ``signal`` is None on forced steps (no decision)."""
        if forced:
            self.accumulated = 0.0
            self.exact += 1
            self.decisions.append("F")
            return True
        if signal is None or tau is None:
            raise ValueError("an adaptive step needs a signal and tau")
        before = self.accumulated
        self.accumulated += signal
        exact = self.accumulated >= tau
        self.records.append({"step": step, "signal": signal, "accumulated": self.accumulated,
                             "accumulated_before": before, "exact": exact})
        if exact:
            self.accumulated = 0.0
            self.exact += 1
            self.decisions.append("F")
        else:
            self.reused += 1
            self.decisions.append("R")
        return exact


def simulate(signals: Sequence[float | None], forced: Sequence[bool], tau: float) -> str:
    """Accumulator replay on a fixed signal sequence (the dense-trajectory approximation used to
    bracket tau before calibration runs). Returns the F/R schedule."""
    state = BranchState()
    for k, (sig, f) in enumerate(zip(signals, forced)):
        state.decide(k, f, None if f else float(sig), tau)
    return "".join(state.decisions)


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class CacheScopeSettings:
    mode: str = "adaptive"
    signal: str = "ratio"
    tau: float | None = None
    retention_ratio: float = 0.1
    tail_steps: int = 1
    probe_depth: int = 1
    gamma_max: float = 1.5
    eps: float = 1e-6
    schedule: tuple[str, str] | None = None  # replay mode only: per-branch "F"/"R" strings

    FIELDS = ("mode", "signal", "tau", "retention_ratio", "tail_steps", "probe_depth", "gamma_max", "eps",
              "schedule")

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "CacheScopeSettings":
        if not isinstance(raw, dict):
            raise ValueError("cache_scope must be an object")
        unknown = set(raw) - set(cls.FIELDS)
        if unknown:
            raise ValueError(f"Unknown cache_scope fields: {sorted(unknown)}")
        mode = raw.get("mode", "adaptive")
        if mode not in MODES:
            raise ValueError(f"cache_scope.mode must be one of {MODES}")
        signal = raw.get("signal", "ratio")
        if signal not in SIGNALS:
            raise ValueError(f"cache_scope.signal must be one of {SIGNALS}")

        def number(key: str, default: float | None, low: float, high: float = math.inf) -> float | None:
            value = raw.get(key, default)
            if value is None:
                return None
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) \
                    or not low <= value <= high:
                raise ValueError(f"cache_scope.{key} must be a finite number in [{low}, {high}]")
            return float(value)

        def integer(key: str, default: int, low: int, high: int) -> int:
            value = raw.get(key, default)
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"cache_scope.{key} must be an integer in [{low}, {high}]")
            return value

        tau = number("tau", None, 0.0)
        if mode == "adaptive" and tau is None:
            raise ValueError("cache_scope adaptive mode needs tau")
        schedule = raw.get("schedule")
        if (mode == "replay") != (schedule is not None):
            raise ValueError("cache_scope.schedule is required in replay mode and only allowed there")
        if schedule is not None:
            if not isinstance(schedule, dict) or set(schedule) != set(BRANCHES):
                raise ValueError("cache_scope.schedule must be {cond, uncond}")
            forced = forced_steps(num_steps, number("retention_ratio", 0.1, 0.0, 1.0),
                                  integer("tail_steps", 1, 0, num_steps))
            for b in BRANCHES:
                row = schedule[b]
                if not isinstance(row, str) or len(row) != num_steps or set(row) - {"F", "R"} \
                        or any(f and c != "F" for f, c in zip(forced, row)):
                    raise ValueError(f"cache_scope.schedule.{b} must be {num_steps} F/R with F on forced steps")
            schedule = (schedule["cond"], schedule["uncond"])
        settings = cls(mode=mode, signal=signal, tau=tau, schedule=schedule,
                       retention_ratio=number("retention_ratio", 0.1, 0.0, 1.0),
                       tail_steps=integer("tail_steps", 1, 0, num_steps),
                       probe_depth=integer("probe_depth", 1, 1, 59),
                       gamma_max=number("gamma_max", 1.5, 1.0),
                       eps=number("eps", 1e-6, 0.0))
        return settings

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.FIELDS}
        out["schedule"] = None if self.schedule is None else dict(zip(BRANCHES, self.schedule))
        return out


# --------------------------------------------------------------------------- controller
class CacheScopeController:
    """Wraps ``transformer.forward`` (call routing), ``img_in`` (probe input), the last probe block
    (signal and decision), the remaining blocks (bypassed on reuse) and ``norm_out`` (residual
    capture and reconstruction)."""

    def __init__(self, transformer: Any, settings: CacheScopeSettings, num_steps: int,
                 sigmas: Callable[[], Any] | None = None) -> None:
        if len(transformer.transformer_blocks) <= settings.probe_depth:
            raise ValueError("cache_scope.probe_depth must leave at least one block after the probe")
        self.transformer = transformer
        self.settings = settings
        self.num_steps = num_steps
        self.sigmas = sigmas
        self.forced = forced_steps(num_steps, settings.retention_ratio, settings.tail_steps)
        self.reset()

    @staticmethod
    def settings_for(raw: dict[str, Any], sampling_params: dict[str, Any]) -> CacheScopeSettings:
        """The settings install uses, parsed without the pipeline (also the hook's preflight check)."""
        if float(sampling_params["true_cfg_scale"]) <= 1:
            raise ValueError("cache_scope keeps per-branch state and expects true CFG (true_cfg_scale > 1)")
        return CacheScopeSettings.from_config(raw, int(sampling_params["num_inference_steps"]))

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "CacheScopeController":
        settings = cls.settings_for(raw, sampling_params)
        steps = int(sampling_params["num_inference_steps"])
        controller = cls(pipeline.transformer, settings, steps, lambda: pipeline.scheduler.sigmas)
        controller._wrap()
        return controller

    # ------------------------------------------------------------------ install
    def _wrap(self) -> None:
        transformer = self.transformer
        forward = transformer.forward

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("cache_scope expects keyword arguments, as QwenImageEditPlusPipeline passes them")
            return self._call(forward, kwargs)

        transformer.forward = controlled
        if self.settings.mode == "off":
            return  # pure passthrough: only the call counter

        img_in = transformer.img_in.forward

        def img_in_hook(x: Any) -> Any:
            out = img_in(x)
            self._x = out
            return out

        transformer.img_in.forward = img_in_hook

        depth = self.settings.probe_depth
        for index, block in enumerate(transformer.transformer_blocks):
            block_forward = block.forward
            if index == depth - 1:
                def probe_hook(*args: Any, _forward: Callable[..., Any] = block_forward, **kwargs: Any) -> Any:
                    result = _forward(*args, **kwargs)
                    self._after_probe(result[1])
                    return result

                block.forward = probe_hook
            elif index >= depth:
                def block_hook(*args: Any, _forward: Callable[..., Any] = block_forward, **kwargs: Any) -> Any:
                    if self._reuse:
                        if args:
                            raise TypeError("cache_scope expects keyword block calls")
                        return kwargs["encoder_hidden_states"], kwargs["hidden_states"]
                    return _forward(*args, **kwargs)

                block.forward = block_hook

        norm_out = transformer.norm_out.forward

        def norm_out_hook(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
            cache = self._cache[self._branch]
            if self._reuse:
                hidden_states = self._x + self._reconstruct(cache)
            else:
                cache["residuals"].append(hidden_states - self._x)
                cache["probe_residuals"].append(self._y - self._x)
            self._x = self._y = None
            return norm_out(hidden_states, *args, **kwargs)

        transformer.norm_out.forward = norm_out_hook

    def reset(self) -> None:
        self._calls = 0
        self._branch = 0
        self._step = 0
        self._reuse = False
        self._x: Any = None
        self._y: Any = None
        self._prev: list[dict[str, Any]] = [{"x": None, "y": None} for _ in BRANCHES]
        self._cache: list[dict[str, Any]] = [{"residuals": deque(maxlen=2), "probe_residuals": deque(maxlen=2)}
                                             for _ in BRANCHES]
        self.state = [BranchState() for _ in BRANCHES]
        self.trace_rows: list[list[dict[str, Any]]] = [[] for _ in BRANCHES]
        self.gammas: list[list[float]] = [[] for _ in BRANCHES]

    # ------------------------------------------------------------------ routing
    def _call(self, forward: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
        step, branch = divmod(self._calls, 2)
        self._calls += 1
        if step >= self.num_steps:
            raise RuntimeError("more transformer calls than 2 x num_inference_steps; is true CFG enabled?")
        if step == 0 and branch == 0 and self.sigmas is not None:
            self._sigma_list = [float(v) for v in self.sigmas()]
        if self.sigmas is not None and branch == 0:
            sigma = self._sigma_list[step]
            if abs(float(kwargs["timestep"].flatten()[0]) - sigma) > 1e-2:
                raise RuntimeError(f"transformer timestep does not match scheduler sigma {sigma} at step {step}")
        self._step, self._branch = step, branch
        self._reuse = False
        try:
            result = forward(**kwargs)
        finally:
            self._reuse = False
        if self.settings.mode == "off":
            self.state[branch].exact += 1
            self.state[branch].decisions.append("F")
        return result

    # ------------------------------------------------------------------ probe and decision
    def _after_probe(self, y: Any) -> None:
        import torch

        branch, step, s = self._branch, self._step, self.settings
        x = self._x
        prev = self._prev[branch]
        forced = self.forced[step]
        measure = s.mode == "trace" or (s.mode == "adaptive" and not forced)
        dx = dy = None
        if measure and prev["x"] is not None:
            values = torch.stack([_mean_abs(x - prev["x"]) / (_mean_abs(prev["x"]) + s.eps),
                                  _mean_abs(y - prev["y"]) / (_mean_abs(prev["y"]) + s.eps)]).tolist()
            dx, dy = float(values[0]), float(values[1])
        elif measure and not forced:
            raise RuntimeError("cache_scope: an adaptive step without a previous probe state")
        prev["x"], prev["y"] = x, y
        self._y = y
        if s.mode == "trace":
            self.state[branch].decide(step, True, None, None)
            row = {"step": step}
            if dx is not None:
                row.update(dx=dx, dy=dy, **{name: signal_value(name, dx, dy, s.eps) for name in SIGNALS})
            self.trace_rows[branch].append(row)
            return
        if s.mode == "replay":
            exact = s.schedule[branch][step] == "F"
            state = self.state[branch]
            state.exact += exact
            state.reused += not exact
            state.decisions.append("F" if exact else "R")
            if not exact and not self._cache[branch]["residuals"]:
                raise RuntimeError(f"cache_scope: step {step} {BRANCHES[branch]} reuse without a cached residual")
            self._reuse = not exact
            return
        sig = None if forced else signal_value(s.signal, dx, dy, s.eps)
        exact = self.state[branch].decide(step, forced, sig, s.tau)
        if not forced:
            self.state[branch].records[-1].update(dx=dx, dy=dy)
        if not exact and not self._cache[branch]["residuals"]:
            raise RuntimeError(f"cache_scope: step {step} {BRANCHES[branch]} reuse without a cached residual")
        self._reuse = not exact

    def _reconstruct(self, cache: dict[str, Any]) -> Any:
        """DiCache's bounded first-order residual reconstruction (released rule)."""
        residuals, probes = cache["residuals"], cache["probe_residuals"]
        if len(residuals) < 2:
            return residuals[-1]
        indicator = self._y - self._x
        gamma = (_mean_abs(indicator - probes[-2]) / _mean_abs(probes[-1] - probes[-2])).clip(1.0, self.settings.gamma_max)
        self.gammas[self._branch].append(gamma)
        return residuals[-2] + gamma.to(residuals[-1].dtype) * (residuals[-1] - residuals[-2])

    # ------------------------------------------------------------------ report
    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.settings.mode,
            "signal": self.settings.signal,
            "tau": self.settings.tau,
            "num_steps": self.num_steps,
            "schedule": {b: "".join(st.decisions) for b, st in zip(BRANCHES, self.state)},
            "computed_forwards": {b: st.exact for b, st in zip(BRANCHES, self.state)},
            "reused_forwards": {b: st.reused for b, st in zip(BRANCHES, self.state)},
            "transformer_forwards": sum(st.exact for st in self.state),
            "probe_forwards": sum(st.reused for st in self.state),
        }
        if self.settings.mode in ("adaptive", "replay"):
            out["gamma"] = {b: [float(g.detach()) for g in gs] for b, gs in zip(BRANCHES, self.gammas)}
        if self.settings.mode == "adaptive":
            out["steps"] = {b: st.records for b, st in zip(BRANCHES, self.state)}
        if self.settings.mode == "trace":
            out["trace"] = {b: rows for b, rows in zip(BRANCHES, self.trace_rows)}
        return out


def _mean_abs(tensor: Any) -> Any:
    """Mean absolute value with float32 accumulation (a 0-d tensor; no host sync)."""
    import torch

    return tensor.abs().mean(dtype=torch.float32)


@register_hook
class CacheScopeBackendHook(DiffusersHook):
    """CacheScope trajectory-normalised exact-compute allocation."""

    key = "cache_scope"
    models = QWEN
    fields = settings_fields(CacheScopeSettings)
    tags = (Tag("cache", "cache_scope (adaptive or replay)", off=lambda s: s.get("mode") in ("off", "trace")),)
    order = 40
    group = FORWARD

    @staticmethod
    def check(config: dict[str, Any]) -> Any:
        return CacheScopeController.settings_for(config["cache_scope"], config["sampling_params"])

    def setup(self, pipeline: Any) -> None:
        self.controller = CacheScopeController.install(pipeline, self.config[self.key], self.config["sampling_params"])

    def describe(self) -> Any:
        return self.controller.settings.to_dict()

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics = {self.key: self.controller.report()}
        self.controller.reset()
        return metrics
