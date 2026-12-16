"""ReAL: shared-lookahead segment advancement for flow matching (arXiv 2609.33202).

No public code exists; this follows the paper's Algorithm 1 (always-carry with exact
tail handling), Eq. (1)-(5) and Appendix A.1. The sampler sees only the velocity the
pipeline feeds to the scheduler, which for Qwen-Image-Edit with true CFG is the guided
velocity after the per-token norm rescale (the paper's default "guided" variant).

How it plugs into the Diffusers pipeline without copying its loop
-----------------------------------------------------------------
Every ReAL evaluation is at a state that sits on a schedule index m: the fresh start
f(x_i, sigma_i) at m = i and the lookahead f(z_i, sigma_{i+1}) at m = i + 1. So the
pipeline's own loop over the 40 timesteps can drive ReAL if

* ``scheduler.step`` returns the state the next *evaluated* index needs (the lookahead
  state z_i, a corrected endpoint, or the plain Euler step), and
* ``transformer.forward`` is skipped (both CFG branches) at indices inside an accepted
  segment, returning a placeholder the wrapped ``scheduler.step`` ignores.

Euler updates (fresh starts, fallbacks, the tail) are delegated to the original
``scheduler.step`` and are therefore bit-identical to D0; only accepted segments use
``_advance``, which reproduces the scheduler's arithmetic (fp32 sample + dtype-promoted
``dt * v``, result cast back to the velocity dtype) with dt = sigma_b - sigma_a.

With ``force_fallback`` every candidate is rejected: ReAL then performs exactly the
dense Euler trajectory with T evaluations (Algorithm 1 with k* = 1 everywhere), which is
the equivalence check against D0, while still logging the local mismatch r_loc.

Optional ``barriers`` (schedule indices inside the grid) are a structural constraint, not
part of the paper: the segment cap reaches at most the next barrier, as it reaches at most
T, and a segment that ends at a barrier carries no velocity past it, so the barrier index
is evaluated afresh. ReAL then never compares or carries velocities across a barrier: a run
with barrier b is a ReAL run on [0, b] followed by an independent one on [b, T] from x_b.
Guidance truncation switches from guided to conditional predictions at such an index.
A barrier at or past the end of a run has no effect on that run: vLLM-Omni runs a
one-step start-up dummy loop through the patched pipeline, so the controller cannot
refuse it; the vLLM-Omni backend refuses such barriers for real requests (real_omni).
Without barriers the controller is Algorithm 1 unchanged.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from .backends.hooks import BOTH, FORWARD, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields

CARRY_POLICIES = ("always", "fallback_only")


@dataclass(frozen=True)
class RealConfig:
    """Controller settings; names follow the paper (K, q_loc, q_seg, eps_v, eps_sigma)."""

    max_span: int = 12  # K >= 3, longest candidate in schedule intervals
    q_loc: float = 0.05  # local-mismatch gate (Eq. 4, r_loc <= q_loc)
    q_seg: float = 0.10  # span-scaled segment threshold (Eq. 4, r_seg <= q_seg)
    eps_v: float = 1e-8
    eps_sigma: float = 1e-8
    carry: str = "always"  # "always" (Alg. 1) | "fallback_only" (Table 3c ablation: refresh after long segments)
    correction: bool = True  # False: raw endpoint x_i + (sigma_{i+k} - sigma_i) u_i (Table 3b ablation)
    force_fallback: bool = False  # reject every candidate: dense Euler, used for the D0 equivalence check
    rule: tuple[int, int] | None = None  # paper's dense-head control m:k (m exact steps, then fixed span k)
    barriers: tuple[int, ...] = ()  # schedule indices > 0: no segment crosses one, each is a fresh start (< T)

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "RealConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unsupported real_sampler keys: {unknown}")
        values = dict(raw)
        if values.get("rule") is not None:
            values["rule"] = tuple(int(v) for v in values["rule"])
        if "barriers" in values:
            if not isinstance(values["barriers"], (list, tuple)):
                raise ValueError("real_sampler.barriers must be a list of schedule indices")
            values["barriers"] = tuple(values["barriers"])
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if int(self.max_span) != self.max_span or self.max_span < 3:
            raise ValueError("real_sampler.max_span (K) must be an integer >= 3")
        if self.q_loc < 0 or self.q_seg < 0:
            raise ValueError("real_sampler thresholds must be nonnegative")
        if self.eps_v <= 0 or self.eps_sigma <= 0:
            raise ValueError("real_sampler stabilizers must be positive")
        if self.carry not in CARRY_POLICIES:
            raise ValueError(f"real_sampler.carry must be one of {CARRY_POLICIES}")
        if self.rule is not None:
            if len(self.rule) != 2 or self.rule[0] < 0 or self.rule[1] < 3:
                raise ValueError("real_sampler.rule must be [m >= 0, k >= 3]")
            if self.force_fallback:
                raise ValueError("real_sampler.rule and force_fallback are exclusive")
        barriers = self.barriers
        if not all(type(b) is int and b > 0 for b in barriers) or list(barriers) != sorted(set(barriers)):
            raise ValueError(f"real_sampler.barriers must be increasing schedule indices > 0, got {list(barriers)}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rule"] = list(self.rule) if self.rule is not None else None
        # Without barriers the dict is the one written before barriers existed (traces, backend info).
        if self.barriers:
            data["barriers"] = list(self.barriers)
        else:
            del data["barriers"]
        return data


def candidate_spans(remaining_cap: int) -> list[int]:
    """Eq. (5): Ka, max(3, floor(3Ka/4)), max(3, floor(Ka/2)), max(3, floor(Ka/4)); distinct, descending."""
    ka = int(remaining_cap)
    if ka < 3:
        return []
    return sorted({ka, max(3, (3 * ka) // 4), max(3, ka // 2), max(3, ka // 4)}, reverse=True)


def rms(tensor: Any) -> float:
    import torch

    return float(torch.sqrt(torch.mean(tensor.to(torch.float32) ** 2)))


def _advance(sample: Any, sigmas: Any, a: int, b: int, velocity: Any) -> Any:
    """x + (sigma_b - sigma_a) v with FlowMatchEulerDiscreteScheduler.step's arithmetic."""
    import torch

    dt = sigmas[b] - sigmas[a]
    return (sample.to(torch.float32) + dt * velocity).to(velocity.dtype)


class RealController:
    """Algorithm 1 as a per-schedule-index state machine.

    For each index j in 0..T-1 the caller asks ``needs_eval`` and then calls
    ``step(j, v, latents, euler)`` with v = f(latents, sigma_j) when an evaluation was
    needed (else None). ``euler(latents, v)`` must return the dense Euler update from
    j to j+1. The value returned by ``step`` is the state at index j+1 the caller will
    feed back; the final return is x_T.

    ``agree(k, z_i) -> k``, when given, is called on every span decision right after
    the local selection; the controller follows the span it returns. A multi-rank
    run passes a callback that checks all ranks chose the same span (and raises if
    not), so every rank skips the same transformer calls. None: local decisions only.

    ``config.barriers`` inside the run's grid (``begin`` drops those >= T) cap every span
    at the next barrier (``_cap``) and turn the end of a segment at a barrier into a fresh
    start there (no carry), see the module docstring.
    """

    def __init__(self, config: RealConfig, agree: Callable[[int, Any], int] | None = None) -> None:
        self.config = config
        self.agree = agree
        self.sigmas: Any = None
        self.T = 0
        self.barriers: tuple[int, ...] = ()  # config.barriers inside the current run's grid
        self.reset()

    def reset(self) -> None:
        self.mode = "fresh"  # mode of the next index: fresh | lookahead | skip
        self._u: Any = None
        self._x_start: Any = None
        self._i = 0
        self._target: Any = None
        self._resume = 0
        self._resume_mode = "fresh"
        self._resume_i = 0
        self.nfe = 0
        self.eval_indices: list[int] = []
        self.iterations: list[dict[str, Any]] = []

    def begin(self, sigmas: Any, num_intervals: int) -> None:
        if len(sigmas) != num_intervals + 1:
            raise ValueError(f"expected {num_intervals + 1} sigmas, got {len(sigmas)}")
        self.reset()
        self.sigmas = sigmas
        self.T = int(num_intervals)
        self.barriers = tuple(b for b in self.config.barriers if b < self.T)

    @property
    def needs_eval(self) -> bool:
        return self.mode != "skip"

    def _sigma(self, index: int) -> float:
        return float(self.sigmas[index])

    def _cap(self, i: int) -> int:
        """Ka: the longest span from i, up to T or the next barrier after i."""
        end = next((b for b in self.barriers if b > i), self.T)
        return min(int(self.config.max_span), end - i)

    def _after_carry(self, i: int, velocity: Any) -> str:
        """Mode for index i+1 when iteration i starts with a carried velocity (z_i already formed)."""
        if self._cap(i) >= 3:
            self._u, self._i = velocity, i
            return "lookahead"
        return "fresh"  # tail: the carry is consumed once, later tail states are evaluated

    def _select(self, i: int, u: Any, w: Any) -> tuple[int, dict[str, Any]]:
        cfg = self.config
        ka = self._cap(i)
        candidates = candidate_spans(ka)
        diff = rms(u - w)
        norm_u = rms(u)
        r_loc = diff / (norm_u + cfg.eps_v)
        h = abs(self._sigma(i + 1) - self._sigma(i))
        scores = {k: abs(self._sigma(i + k) - self._sigma(i + 1)) / (h + cfg.eps_sigma) * r_loc for k in candidates}
        k_star = 1
        if cfg.rule is not None:
            m, span = cfg.rule
            if i >= m:
                k_star = min(span, ka)
        elif not cfg.force_fallback and r_loc <= cfg.q_loc:
            for k in candidates:
                if scores[k] <= cfg.q_seg:
                    k_star = k
                    break
        record = {
            "i": i,
            "sigma_i": self._sigma(i),
            "ka": ka,
            "r_loc": r_loc,
            "rms_u": norm_u,
            "scores": {str(k): v for k, v in scores.items()},
            "k": k_star,
        }
        return k_star, record

    def step(self, j: int, velocity: Any, latents: Any, euler: Callable[[Any, Any], Any]) -> Any:
        if self.sigmas is None:
            raise RuntimeError("RealController.begin() was not called")
        if not 0 <= j < self.T:
            raise IndexError(f"schedule index {j} outside 0..{self.T - 1}")
        if self.mode == "skip":
            if velocity is not None:
                raise RuntimeError(f"index {j} is inside an accepted segment but was evaluated")
            if j + 1 == self._resume:
                self.mode = self._resume_mode
                if self.mode == "lookahead":
                    self._i = self._resume_i
            return self._target
        if velocity is None:
            raise RuntimeError(f"index {j} needs a fresh evaluation")
        self.nfe += 1
        self.eval_indices.append(j)

        if self.mode == "fresh":  # u_i = f(x_i, sigma_i), z_i = x_i + dsigma_i u_i
            self._x_start = latents
            out = euler(latents, velocity)
            self.mode = self._after_carry(j, velocity)
            return out

        # Lookahead: latents = z_i at index j = i + 1, velocity = w_i = f(z_i, sigma_{i+1}).
        i, u, w = self._i, self._u, velocity
        if j != i + 1:
            raise RuntimeError(f"lookahead for iteration {i} evaluated at index {j}")
        k_star, record = self._select(i, u, w)
        if self.agree is not None:
            k_star = record["k"] = self.agree(k_star, latents)
        self.iterations.append(record)
        x_start = self._x_start
        self._u = None
        if k_star == 1:  # fallback: x_{i+1} = z_i; carry w_i (always, in both carry policies)
            self._x_start = latents
            out = euler(latents, w)
            self.mode = self._after_carry(i + 1, w)
            return out

        end = i + k_star
        if self.config.correction:  # Eq. (2): x~_{i+k|i} = z_i + (sigma_{i+k} - sigma_{i+1}) w_i
            x_end = _advance(latents, self.sigmas, i + 1, end, w)
        else:  # raw proposal x^_{i+k|i} = x_i + (sigma_{i+k} - sigma_i) u_i
            x_end = _advance(x_start, self.sigmas, i, end, u)
        self.mode = "skip"
        if end == self.T:
            self._target, self._resume = x_end, self.T
            return x_end
        # Refresh: evaluate f(x_{i+k}, sigma_{i+k}) at index i+k. At a barrier this replaces the carry, so no
        # velocity from before the barrier is used after it and the barrier index is a fresh start.
        if self.config.carry == "fallback_only" or end in self.barriers:
            self._target, self._resume, self._resume_mode = x_end, end, "fresh"
            return x_end
        # Always-carry: next iteration starts at i+k with u = w_i; z_{i+k} = x_{i+k} + dsigma w_i.
        self._x_start = x_end
        z_next = _advance(x_end, self.sigmas, end, end + 1, w)
        self._target, self._resume = z_next, end + 1
        if self._cap(end) >= 3:
            self._resume_mode, self._resume_i, self._u = "lookahead", end, w
        else:
            self._resume_mode = "fresh"
        return z_next

    def report(self) -> dict[str, Any]:
        spans = [record["k"] for record in self.iterations]
        return {
            "nfe": self.nfe,
            "num_intervals": self.T,
            "sigmas": [float(v) for v in self.sigmas] if self.sigmas is not None else None,
            "eval_indices": list(self.eval_indices),
            "regular_iterations": len(self.iterations),
            "accepted_segments": sum(k > 1 for k in spans),
            "fallbacks": sum(k == 1 for k in spans),
            "spans": spans,
            "iterations": self.iterations,
        }


def sample(velocity_fn: Callable[[Any, int], Any], x0: Any, sigmas: Any, config: RealConfig,
           agree: Callable[[int, Any], int] | None = None) -> tuple[Any, RealController]:
    """Run ReAL on a generic velocity field; velocity_fn(x, j) evaluates f(x, sigma_j)."""
    controller = RealController(config, agree)
    num_intervals = len(sigmas) - 1
    controller.begin(sigmas, num_intervals)
    latents = x0
    for j in range(num_intervals):
        velocity = velocity_fn(latents, j) if controller.needs_eval else None
        latents = controller.step(j, velocity, latents, lambda x, v, j=j: _advance(x, sigmas, j, j + 1, v))
    return latents, controller


class RealSamplerHook:
    """Installs ReAL into a Diffusers QwenImageEdit(Plus)Pipeline instance."""

    def __init__(self, config: RealConfig, branches: int) -> None:
        self.config = config
        self.branches = branches
        self.controller = RealController(config)
        self._installed = False
        self.reset()

    @classmethod
    def from_backend_config(cls, config: dict[str, Any]) -> "RealSamplerHook":
        for other in ("cfg_schedule", "ref_reuse", "spec_kalman"):
            if other in config:
                raise ValueError(f"real_sampler and {other} cannot be combined")
        branches = 2 if float(config["sampling_params"]["true_cfg_scale"]) > 1 else 1
        return cls(RealConfig.from_config(config["real_sampler"]), branches)

    def reset(self) -> None:
        self.controller.reset()
        self.controller.sigmas = None
        self._index = 0
        self.forwards = 0
        self.skipped_calls = 0

    def install(self, pipeline: Any) -> "RealSamplerHook":
        if self._installed:
            raise RuntimeError("RealSamplerHook is already installed")
        transformer, scheduler = pipeline.transformer, pipeline.scheduler
        forward, step = transformer.forward, scheduler.step
        hook = self

        def controlled_forward(*args: Any, **kwargs: Any) -> Any:
            if hook.controller.needs_eval:
                hook.forwards += 1
                return forward(*args, **kwargs)
            if kwargs.get("return_dict", True):
                raise RuntimeError("ReAL skip path expects return_dict=False")
            hook.skipped_calls += 1
            return (kwargs["hidden_states"],)  # placeholder; the wrapped scheduler.step ignores it

        def controlled_step(model_output: Any, timestep: Any, sample: Any, *args: Any, **kwargs: Any) -> Any:
            if args or kwargs.get("return_dict", True) or set(kwargs) - {"return_dict"}:
                raise RuntimeError("ReAL expects scheduler.step(noise_pred, t, latents, return_dict=False)")
            j = hook._index
            if j == 0:
                hook.controller.begin(scheduler.sigmas, len(scheduler.timesteps))
            if scheduler.step_index not in (None, j):
                raise RuntimeError(f"scheduler step_index {scheduler.step_index} != ReAL index {j}")
            # Always advance the scheduler so its internal index stays in sync with the loop.
            euler_out = step(model_output, timestep, sample, return_dict=False)[0]
            velocity = model_output if hook.controller.needs_eval else None
            out = hook.controller.step(j, velocity, sample, lambda _x, _v: euler_out)
            hook._index += 1
            return (out,)

        transformer.forward = controlled_forward
        scheduler.step = controlled_step
        self._installed = True
        return self

    def report(self) -> dict[str, Any]:
        report = self.controller.report()
        report.update(
            config=self.config.to_dict(),
            transformer_forwards=self.forwards,
            skipped_transformer_calls=self.skipped_calls,
            cfg_branches=self.branches,
        )
        if self.forwards != report["nfe"] * self.branches:
            report["accounting_error"] = f"{self.forwards} forwards != {report['nfe']} NFE x {self.branches}"
        return report



# the section's taxonomy row, shared by this hook and the vLLM-Omni patch (backends/real_omni.py)
TAGS = (Tag("steps", "real_sampler (ReAL, Diffusers and vLLM-Omni)", off=lambda s: s.get("force_fallback") is True),)


@register_hook
class RealSamplerBackendHook(DiffusersHook):
    """ReAL shared-lookahead sampler."""

    key = "real_sampler"
    models = BOTH  # 2511 and 2.1 (methods/qwen21_samplers.py); vLLM-Omni reads the same section (real_omni)
    fields = settings_fields(RealConfig)
    tags = TAGS
    check = staticmethod(RealSamplerHook.from_backend_config)
    order = 40
    group = FORWARD

    def setup(self, pipeline: Any) -> None:
        self.controller = RealSamplerHook.from_backend_config(self.config).install(pipeline)

    def reset(self) -> None:
        self.controller.reset()

    def skipped_calls(self) -> int:
        """Transformer calls inside accepted segments, answered without computing (Qwen-Image-2.1 backend)."""
        return self.controller.skipped_calls

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        return {self.key: self.controller.report()}
