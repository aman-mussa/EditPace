"""CacheScope (arXiv 2610.12530) for FLUX.2-klein-base-9B on Diffusers (``Flux2KleinPipeline``).

Port of the Qwen-Image-Edit-2511 implementation (``qwen_benchmark/cache_scope.py``, E-A17): the paper plus the
code of the base method it keeps unchanged, DiCache (arXiv 2508.17356, github.com/Bujiazi/DiCache). The
scheduling math (signals, forced steps, accumulator, settings) is the same; only the attachment differs.

Per denoiser forward ``F = H o B_1 o E`` of ``Flux2Transformer2DModel``:

* ``E`` = ``x_embedder`` (image stream: target latents followed by the reference-image latents);
* ``B_1`` = the first ``probe_depth`` double-stream blocks (``transformer_blocks``), run on every forward;
  the probe output ``y_t`` is the block's image-stream output;
* ``H`` = the remaining double-stream blocks, the concatenation with the text stream, the 24 single-stream
  blocks and the removal of the text tokens; its result ``h_out`` (the ``norm_out`` input) gives the residual
  ``r = h_out - x_t``.

Relative movements ``d(u, v) = mean|u - v| / (mean|v| + eps)`` against the same branch's previous forward;
signal ``ratio = dy / (dx + eps)`` (CacheScope), ``delta_y`` (DiCache's raw dy) or ``delta_minus`` (|dy - dx|);
forced exact steps ``k <= int(retention_ratio * N)`` and the last ``tail_steps``; elsewhere ``A += signal``,
exact iff ``A >= tau``. On a reused forward every block after the probe returns its input unchanged and the
``norm_out`` input becomes ``x_t + r_{t1} + gamma (r_{t2} - r_{t1})`` (DiCache's bounded first-order rule,
``gamma = clip(mean|(y_t - x_t) - p_{t1}| / mean|p_{t2} - p_{t1}|, 1, gamma_max)``, ``p`` = probe residuals).

Attachment (the smallest that keeps the transformer's own code path): instance-level wrappers of
``transformer.forward`` (per-call routing and checks), ``transformer.cache_context`` (the branch: the
pipeline runs the conditional pass in ``cache_context("cond")`` and the guidance pass in ``("uncond")``, the
same hook point Diffusers' own cache helpers use for per-branch state), ``x_embedder``, every block and
``norm_out``. No Diffusers hook registry and no copy of the forward: with caching disabled the computation is
the original one, operation for operation. Each branch keeps its own probe history, accumulator and residual
cache (App. C.3); the step index advances on every ``cond`` call, so guidance truncation (no ``uncond`` call in
later steps) is handled.

Modes: ``adaptive`` (the method), ``off`` (wrappers on ``forward``/``cache_context`` only), ``trace`` (all
wrappers, dx/dy measured on every forward, nothing reused: the calibration diagnostic and the pass-through
check), ``replay`` (a fixed per-branch F/R schedule; tests and diagnostics).
"""
from __future__ import annotations

import contextlib
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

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
    """Accumulator of one guidance branch (Eq. 11)."""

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
    """Accumulator replay on a fixed signal sequence (dense-trajectory estimate used to bracket tau)."""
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
        retention = number("retention_ratio", 0.1, 0.0, 1.0)
        tail = integer("tail_steps", 1, 0, num_steps)
        schedule = raw.get("schedule")
        if (mode == "replay") != (schedule is not None):
            raise ValueError("cache_scope.schedule is required in replay mode and only allowed there")
        if schedule is not None:
            if not isinstance(schedule, dict) or set(schedule) != set(BRANCHES):
                raise ValueError("cache_scope.schedule must be {cond, uncond}")
            forced = forced_steps(num_steps, retention, tail)
            for b in BRANCHES:
                row = schedule[b]
                if not isinstance(row, str) or len(row) != num_steps or set(row) - {"F", "R"} \
                        or any(f and c != "F" for f, c in zip(forced, row)):
                    raise ValueError(f"cache_scope.schedule.{b} must be {num_steps} F/R with F on forced steps")
            schedule = (schedule["cond"], schedule["uncond"])
        return cls(mode=mode, signal=signal, tau=tau, schedule=schedule, retention_ratio=retention,
                   tail_steps=tail, probe_depth=integer("probe_depth", 1, 1, 64),
                   gamma_max=number("gamma_max", 1.5, 1.0), eps=number("eps", 1e-6, 0.0))

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.FIELDS}
        out["schedule"] = None if self.schedule is None else dict(zip(BRANCHES, self.schedule))
        return out


def validate_config(config: dict[str, Any]) -> None:
    """Contract check of ``backend_kwargs.cache_scope`` (called from ``validate_benchmark_config``)."""
    if config["backend"] != "diffusers":
        raise ValueError("backend_kwargs.cache_scope is implemented by the diffusers backend only")
    if config.get("experiment_track") != "base":
        raise ValueError("backend_kwargs.cache_scope needs the base track (50 steps with a guidance branch)")
    sampling = config["sampling_params"]
    if not sampling.get("guidance_scale", 1.0) > 1.0:
        raise ValueError("backend_kwargs.cache_scope keeps per-branch state and expects guidance_scale > 1")
    CacheScopeSettings.from_config(config["backend_kwargs"]["cache_scope"], int(sampling["num_inference_steps"]))


# --------------------------------------------------------------------------- controller
class CacheScopeController:
    """Attaches the probe, the per-branch decision and the residual cache to a ``Flux2Transformer2DModel``."""

    def __init__(self, transformer: Any, settings: CacheScopeSettings, num_steps: int) -> None:
        if not 1 <= settings.probe_depth < len(transformer.transformer_blocks):
            raise ValueError("cache_scope.probe_depth must leave at least one double-stream block after the probe")
        self.transformer = transformer
        self.settings = settings
        self.num_steps = num_steps
        self.forced = forced_steps(num_steps, settings.retention_ratio, settings.tail_steps)
        self._context: str | None = None
        self.reset()

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], num_steps: int) -> "CacheScopeController":
        controller = cls(pipeline.transformer, CacheScopeSettings.from_config(raw, num_steps), num_steps)
        controller._wrap()
        return controller

    # ------------------------------------------------------------------ install
    def _wrap(self) -> None:
        transformer = self.transformer
        forward = transformer.forward
        cache_context = transformer.cache_context

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("cache_scope expects keyword arguments, as Flux2KleinPipeline passes them")
            return self._call(forward, kwargs)

        @contextlib.contextmanager
        def named_context(name: str):
            previous, self._context = self._context, name
            try:
                with cache_context(name):
                    yield
            finally:
                self._context = previous

        transformer.forward = controlled
        transformer.cache_context = named_context
        if self.settings.mode == "off":
            return  # pure passthrough: routing and the call counter only

        embed = transformer.x_embedder.forward

        def embed_hook(value: Any) -> Any:
            out = embed(value)
            self._x = out
            return out

        transformer.x_embedder.forward = embed_hook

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
                def double_hook(*args: Any, _forward: Callable[..., Any] = block_forward, **kwargs: Any) -> Any:
                    if self._reuse:
                        if args:
                            raise TypeError("cache_scope expects keyword block calls")
                        return kwargs["encoder_hidden_states"], kwargs["hidden_states"]
                    return _forward(*args, **kwargs)

                block.forward = double_hook
        for block in transformer.single_transformer_blocks:
            def single_hook(*args: Any, _forward: Callable[..., Any] = block.forward, **kwargs: Any) -> Any:
                if self._reuse:
                    if args or kwargs.get("encoder_hidden_states") is not None or kwargs.get("split_hidden_states"):
                        raise TypeError("cache_scope expects the joint-stream keyword call of Flux2Transformer2DModel")
                    return kwargs["hidden_states"]
                return _forward(*args, **kwargs)

            block.forward = single_hook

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
        """Start a new image."""
        self._step = -1
        self._branch = "cond"
        self._timestep: float | None = None
        self._last_step = {b: -1 for b in BRANCHES}
        self._reuse = False
        self._x: Any = None
        self._y: Any = None
        self._prev: dict[str, dict[str, Any]] = {b: {"x": None, "y": None} for b in BRANCHES}
        self._cache: dict[str, dict[str, Any]] = {
            b: {"residuals": deque(maxlen=2), "probe_residuals": deque(maxlen=2)} for b in BRANCHES}
        self.state = {b: BranchState() for b in BRANCHES}
        self.trace_rows: dict[str, list[dict[str, Any]]] = {b: [] for b in BRANCHES}
        self.gammas: dict[str, list[Any]] = {b: [] for b in BRANCHES}

    # ------------------------------------------------------------------ routing
    def _call(self, forward: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
        branch = self._context
        if branch not in BRANCHES:
            raise RuntimeError(f"cache_scope: transformer called outside cache_context('cond'/'uncond') "
                               f"(context {branch!r})")
        if kwargs.get("kv_cache_mode") is not None or kwargs.get("kv_cache") is not None:
            raise RuntimeError("cache_scope does not support the transformer's kv_cache modes")
        timestep = float(kwargs["timestep"].flatten()[0])
        if branch == "cond":
            self._step += 1
            self._timestep = timestep
        elif self._step < 0 or self._last_step["uncond"] == self._step or timestep != self._timestep:
            raise RuntimeError("cache_scope: an uncond call must follow the cond call of the same step")
        if self._step >= self.num_steps:
            raise RuntimeError(f"cache_scope: more than {self.num_steps} steps in one image; was reset() called?")
        if self._last_step[branch] == self._step:
            raise RuntimeError(f"cache_scope: two {branch} calls in step {self._step}")
        self._last_step[branch] = self._step
        self._branch = branch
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
            row: dict[str, Any] = {"step": step}
            if dx is not None:
                row.update(dx=dx, dy=dy, **{name: signal_value(name, dx, dy, s.eps) for name in SIGNALS})
            self.trace_rows[branch].append(row)
            return
        if s.mode == "replay":
            exact = s.schedule[BRANCHES.index(branch)][step] == "F"
            state = self.state[branch]
            state.exact += exact
            state.reused += not exact
            state.decisions.append("F" if exact else "R")
        else:
            sig = None if forced else signal_value(s.signal, dx, dy, s.eps)
            exact = self.state[branch].decide(step, forced, sig, s.tau)
            if not forced:
                self.state[branch].records[-1].update(dx=dx, dy=dy)
        if not exact and not self._cache[branch]["residuals"]:
            raise RuntimeError(f"cache_scope: step {step} {branch} reuse without a cached residual")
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
            "schedule": {b: "".join(self.state[b].decisions) for b in BRANCHES},
            "computed_forwards": {b: self.state[b].exact for b in BRANCHES},
            "reused_forwards": {b: self.state[b].reused for b in BRANCHES},
            "transformer_forwards": sum(st.exact for st in self.state.values()),
            "probe_forwards": sum(st.reused for st in self.state.values()),
        }
        if self.settings.mode in ("adaptive", "replay"):
            out["gamma"] = {b: [float(g) for g in self.gammas[b]] for b in BRANCHES}
        if self.settings.mode == "adaptive":
            out["steps"] = {b: self.state[b].records for b in BRANCHES}
        if self.settings.mode == "trace":
            out["trace"] = {b: self.trace_rows[b] for b in BRANCHES}
        return out


def _mean_abs(tensor: Any) -> Any:
    """Mean absolute value with float32 accumulation (a 0-d tensor; no host sync)."""
    import torch

    return tensor.abs().mean(dtype=torch.float32)
