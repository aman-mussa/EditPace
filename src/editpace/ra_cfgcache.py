"""RA-CFGCache (arXiv 2609.36433) for Qwen-Image-Edit-2511 with true CFG, on Diffusers.

Port of the official code (github.com/yiming-l21/RA-CFGCache, main e17d6a7 / calibration
d532a04; FLUX.1-dev MagCache-style proxy, ``MODE=CFGCache``):

* cache: per CFG branch, the residual of the image stream across the whole block stack
  (``norm_out`` input minus ``img_in`` output). A reused forward runs ``img_in``, the time /
  text embeddings and ``norm_out`` / ``proj_out`` only and adds the branch's own residual.
  Each branch keeps its own residual (the official ``cache_dic_cond`` / ``cache_dic_uncond``);
* branch proxy (App. B.2, MagCache-style, offline): ``r_j(a, t) = |1 - prod_{i=a+1..t} gamma_j(i)|``
  with ``gamma_j`` the calibrated residual magnitude ratio of branch ``j``;
* CFG-aware guided-risk composition (Eq. 11, ``s`` = true CFG scale):
  ``r^2 = (1-s)^2 r_u^2 + s^2 r_c^2 + 2 s (1-s) rho(a, t) r_u r_c`` with the offline
  cross-branch alignment ``rho(a, t)``;
* propagation-aware rescaling (Eq. 12-13): ``dr = max(0, g_t r)`` with
  ``g_k = (lambda x_k^alpha + beta) / mean`` and ``x_k = (T-1-k)/(T-1)`` (the official
  ``build_prop_weight_schedule``: normalised to mean 1);
* joint control (Eq. 14-15): steps ``0..warmup_steps`` are full; afterwards both branches are
  reused while ``R + dr <= tau`` (``R += dr``), otherwise both are recomputed, the anchor moves
  to this step and ``R = 0``.

Qwen-Image-Edit-2511 differs from FLUX in one way that matters here: its true CFG rescales
the combination per token to ``||c||`` (``u + s (c - u)`` then ``* ||c|| / ||comb||``), so
Eq. 6 (``dp = (1-s) du + s dc``) is exact only before the rescale; the risk uses Eq. 11
unchanged with ``s = 4``.

Other modes on the same cache and proxy:

* ``branch``: per-branch-independent MagCache accumulation (the paper's "branch-wise
  accumulation" controller, Table 11): each branch accumulates ``|1 - prod gamma_j|`` against
  its own anchor and threshold and is reused on its own; optional ``max_skip`` (MagCache K);
* ``off``: hooks installed and residuals recorded, nothing reused (must equal D0);
* ``calibrate``: as ``off`` and records, per step, the target-token latent and both branch
  outputs, residual magnitude ratios, Gram matrices of the hidden residuals and the final
  latent (``racfgcache_trace.pt`` in the sample directory). A calibration script can set
  :attr:`RACfgCacheController.perturbation` to replay recorded outputs and inject the
  paper's one-step reuse (App. B.3 propagation calibration).

Because the proxy is offline, the reuse schedule is the same for every image; it is
computed once per request by :func:`plan_schedule` and only replayed by the controller.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields

MODES = ("joint", "branch", "off", "calibrate")
COMPOSITIONS = ("full", "no_cross")
BRANCHES = ("cond", "uncond")
TRACE_FILE = "racfgcache_trace.pt"


# --------------------------------------------------------------------------- pure math
def skip_error_table(gamma: Sequence[float]) -> list[list[float]]:
    """``table[a][t] = |1 - prod_{i=a+1..t} gamma_i|`` for ``t > a`` (official ``_build_skip_error_table``).

    ``gamma[0]`` is forced to 1 (step 0 has no previous residual) and every ratio is clipped
    to ``[1e-8, 1e8]``; entries with ``t <= a`` are 0.
    """
    g = [1.0] + [min(max(float(v), 1e-8), 1e8) for v in list(gamma)[1:]]
    n = len(g)
    prefix = [1.0] * n
    for i in range(1, n):
        prefix[i] = prefix[i - 1] * g[i]
    table = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for t in range(a + 1, n):
            table[a][t] = abs(1.0 - prefix[t] / max(prefix[a], 1e-12))
    return table


def prop_weights(num_steps: int, a: float, alpha: float, b: float) -> list[float]:
    """Official ``build_prop_weight_schedule``: ``a x^alpha + b`` with ``x = (T-1-k)/(T-1)``, mean 1."""
    if num_steps <= 1:
        return [1.0]
    raws = [a * ((num_steps - 1 - k) / float(num_steps - 1)) ** alpha + b for k in range(num_steps)]
    mean = sum(raws) / len(raws)
    if mean <= 0:
        raise ValueError("propagation prior has a non-positive mean; the official normalisation is undefined")
    return [r / mean for r in raws]


def guided_risk(err_u: float, err_c: float, rho: float, scale: float, cross: bool = True) -> float:
    """Eq. 11: proxy guided error of reusing both branches; ``cross=False`` drops the cross term."""
    value = (1.0 - scale) ** 2 * err_u**2 + scale**2 * err_c**2
    if cross:
        value += 2.0 * scale * (1.0 - scale) * rho * err_u * err_c
    return math.sqrt(max(value, 0.0))


def fit_power_law(steps: Sequence[float], gains: Sequence[float], total_steps: int,
                  alpha_min: float = 0.01, alpha_max: float = 10.0, grid: int = 2000) -> dict[str, float]:
    """Official GT fit: ``g(t) = a ((T - t)/T)^alpha + b`` by least squares (log grid + golden refine)."""
    import numpy as np

    t = np.asarray(steps, dtype=np.float64)
    y = np.asarray(gains, dtype=np.float64)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if y.size < 3:
        raise ValueError("need at least 3 finite gain points to fit a, b, alpha")
    x = np.clip((float(total_steps) - t) / float(total_steps), 1e-12, None)

    def solve(alpha: float) -> tuple[float, float, float]:
        z = np.power(x, alpha)
        design = np.stack([z, np.ones_like(z)], axis=1)
        (a, b), *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(a), float(b), float(np.mean((a * z + b - y) ** 2))

    logs = np.linspace(math.log(alpha_min), math.log(alpha_max), grid)
    mses = [solve(math.exp(v))[2] for v in logs]
    best = int(np.argmin(mses))
    lo, hi = logs[max(0, best - 2)], logs[min(grid - 1, best + 2)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(100):  # golden-section refinement on log(alpha), as the official script
        m1, m2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if solve(math.exp(m1))[2] <= solve(math.exp(m2))[2]:
            hi = m2
        else:
            lo = m1
    alpha = math.exp((lo + hi) / 2)
    if solve(alpha)[2] > mses[best]:
        alpha = math.exp(logs[best])
    a, b, mse = solve(alpha)
    pred = a * np.power(x, alpha) + b
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((pred - y) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"a": a, "alpha": alpha, "b": b, "mse": mse, "r2": r2, "total_steps": int(total_steps)}


# --------------------------------------------------------------------------- settings
def _number(raw: dict[str, Any], key: str, default: float | None, minimum: float | None = None) -> float | None:
    value = raw.get(key, default)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"ra_cfgcache.{key} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"ra_cfgcache.{key} must be >= {minimum}")
    return float(value)


def _vector(raw: Any, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != length:
        raise ValueError(f"ra_cfgcache.{name} must have {length} entries")
    values = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"ra_cfgcache.{name} must be positive and finite")
    return values


@dataclass(frozen=True)
class RACfgCacheSettings:
    mode: str = "joint"
    tau: float | None = None
    warmup_steps: int = 5
    composition: str = "full"
    propagation: bool = True
    prop: tuple[float, float, float] | None = None  # (lambda / a, alpha, beta / b)
    max_skip: int | None = None  # branch mode only (MagCache K)
    tail_full: int = 0  # post-hoc diagnostic (not in the paper): the last N steps are always computed
    mag_ratios: tuple[tuple[float, ...], tuple[float, ...]] | None = None  # (cond, uncond)
    rho: tuple[tuple[float, ...], ...] | None = None  # rho[a][t], a < t

    FIELDS = ("mode", "tau", "warmup_steps", "composition", "propagation", "prop", "max_skip", "tail_full",
              "mag_ratios", "rho")

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "RACfgCacheSettings":
        if not isinstance(raw, dict):
            raise ValueError("ra_cfgcache must be an object")
        unknown = set(raw) - set(cls.FIELDS)
        if unknown:
            raise ValueError(f"Unknown ra_cfgcache fields: {sorted(unknown)}")
        mode = raw.get("mode", "joint")
        if mode not in MODES:
            raise ValueError(f"ra_cfgcache.mode must be one of {MODES}")
        composition = raw.get("composition", "full")
        if composition not in COMPOSITIONS:
            raise ValueError(f"ra_cfgcache.composition must be one of {COMPOSITIONS}")
        propagation = raw.get("propagation", True)
        if not isinstance(propagation, bool):
            raise ValueError("ra_cfgcache.propagation must be boolean")
        warmup = raw.get("warmup_steps", 5)
        if not isinstance(warmup, int) or isinstance(warmup, bool) or not 0 <= warmup < num_steps:
            raise ValueError(f"ra_cfgcache.warmup_steps must be an integer in [0, {num_steps})")
        max_skip = raw.get("max_skip")
        if max_skip is not None and (not isinstance(max_skip, int) or isinstance(max_skip, bool) or max_skip < 1):
            raise ValueError("ra_cfgcache.max_skip must be null or an integer >= 1")
        tail_full = raw.get("tail_full", 0)
        if not isinstance(tail_full, int) or isinstance(tail_full, bool) or not 0 <= tail_full < num_steps:
            raise ValueError(f"ra_cfgcache.tail_full must be an integer in [0, {num_steps})")
        tau = _number(raw, "tau", None, 0.0)
        prop = raw.get("prop")
        if prop is not None:
            if not isinstance(prop, dict) or set(prop) != {"a", "alpha", "b"}:
                raise ValueError("ra_cfgcache.prop must be {a, alpha, b}")
            prop = (_number(prop, "a", None), _number(prop, "alpha", None, 0.0), _number(prop, "b", None))
        ratios = raw.get("mag_ratios")
        if ratios is not None:
            if not isinstance(ratios, dict) or set(ratios) != set(BRANCHES):
                raise ValueError("ra_cfgcache.mag_ratios must be {cond, uncond}")
            ratios = tuple(_vector(ratios[b], num_steps, f"mag_ratios.{b}") for b in BRANCHES)
        rho = raw.get("rho")
        if rho is not None:
            if not isinstance(rho, (list, tuple)) or len(rho) != num_steps:
                raise ValueError(f"ra_cfgcache.rho must be a {num_steps}x{num_steps} matrix")
            rows = []
            for row in rho:
                if not isinstance(row, (list, tuple)) or len(row) != num_steps:
                    raise ValueError(f"ra_cfgcache.rho must be a {num_steps}x{num_steps} matrix")
                values = tuple(float(v) for v in row)
                if not all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in values):
                    raise ValueError("ra_cfgcache.rho entries must be cosines in [-1, 1]")
                rows.append(values)
            rho = tuple(rows)
        settings = cls(mode=mode, tau=tau, warmup_steps=warmup, composition=composition, propagation=propagation,
                       prop=prop, max_skip=max_skip, tail_full=tail_full, mag_ratios=ratios, rho=rho)
        settings._check_mode()
        return settings

    def _check_mode(self) -> None:
        if self.mode in ("joint", "branch"):
            if self.tau is None or self.mag_ratios is None:
                raise ValueError(f"ra_cfgcache mode {self.mode!r} needs tau and mag_ratios")
        if self.mode == "joint":
            if self.composition == "full" and self.rho is None:
                raise ValueError("ra_cfgcache joint mode with the full composition needs rho")
            if self.propagation and self.prop is None:
                raise ValueError("ra_cfgcache joint mode with propagation needs prop {a, alpha, b}")
            if self.max_skip is not None:
                raise ValueError("ra_cfgcache.max_skip applies to branch mode only (the official joint "
                                 "controller has no skip cap)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "tau": self.tau, "warmup_steps": self.warmup_steps, "composition": self.composition,
            "propagation": self.propagation,
            "prop": None if self.prop is None else dict(zip(("a", "alpha", "b"), self.prop)),
            "max_skip": self.max_skip,
            "tail_full": self.tail_full,
            "mag_ratios": None if self.mag_ratios is None else dict(zip(BRANCHES, map(list, self.mag_ratios))),
            "rho": None if self.rho is None else [list(r) for r in self.rho],
        }

    def describe(self) -> dict[str, Any]:
        """Compact form for the run metadata (tables summarised)."""
        out = self.to_dict()
        out["mag_ratios"] = None if self.mag_ratios is None else "per-branch, %d steps" % len(self.mag_ratios[0])
        out["rho"] = None if self.rho is None else "%dx%d" % (len(self.rho), len(self.rho))
        return out


# --------------------------------------------------------------------------- schedule
@dataclass
class StepPlan:
    step: int
    actions: tuple[str, str]  # per branch: "full" / "reuse"
    anchors: tuple[int, int]
    risk: dict[str, Any] = field(default_factory=dict)


def plan_schedule(settings: RACfgCacheSettings, num_steps: int, scale: float) -> list[StepPlan]:
    """Reuse plan for every step. The proxy is offline, so the plan does not depend on the image."""
    if settings.mode in ("off", "calibrate"):
        return [StepPlan(k, ("full", "full"), (k, k)) for k in range(num_steps)]
    tables = [skip_error_table(r) for r in settings.mag_ratios]
    if settings.mode == "joint":
        return _plan_joint(settings, tables, num_steps, scale)
    return _plan_branch(settings, tables, num_steps)


def _plan_joint(s: RACfgCacheSettings, tables: list[list[list[float]]], num_steps: int,
                scale: float) -> list[StepPlan]:
    weights = prop_weights(num_steps, *s.prop) if s.propagation else [1.0] * num_steps
    plans: list[StepPlan] = []
    anchor, accumulated = 0, 0.0
    for k in range(num_steps):
        if k <= s.warmup_steps or k >= num_steps - s.tail_full:  # official: step_i <= warmup_steps is forced full
            anchor, accumulated = k, 0.0
            plans.append(StepPlan(k, ("full", "full"), (k, k), {"forced": True}))
            continue
        err_c, err_u = tables[0][anchor][k], tables[1][anchor][k]
        rho = s.rho[anchor][k] if s.rho is not None else 0.0
        dhat = guided_risk(err_u, err_c, rho, scale, cross=s.composition == "full")
        rhat = max(dhat * weights[k], 0.0)
        reuse = accumulated + rhat <= s.tau
        record = {"anchor": anchor, "err_c": err_c, "err_u": err_u, "rho": rho, "dhat": dhat, "ghat": weights[k],
                  "rhat": rhat, "accumulated_before": accumulated}
        if reuse:
            accumulated += rhat
            plans.append(StepPlan(k, ("reuse", "reuse"), (anchor, anchor), record))
        else:
            anchor, accumulated = k, 0.0
            plans.append(StepPlan(k, ("full", "full"), (k, k), record))
    return plans


def _plan_branch(s: RACfgCacheSettings, tables: list[list[list[float]]], num_steps: int) -> list[StepPlan]:
    """MagCache's accumulation per branch: err += |1 - prod gamma| while err <= tau and run <= K."""
    state = [{"anchor": 0, "err": 0.0, "run": 0} for _ in BRANCHES]
    plans: list[StepPlan] = []
    for k in range(num_steps):
        actions, anchors, record = [], [], {}
        for j, st in enumerate(state):
            if k <= s.warmup_steps or k >= num_steps - s.tail_full:
                st.update(anchor=k, err=0.0, run=0)
                actions.append("full")
            else:
                err = tables[j][st["anchor"]][k]
                ok = st["err"] + err <= s.tau and (s.max_skip is None or st["run"] + 1 <= s.max_skip)
                record[BRANCHES[j]] = {"anchor": st["anchor"], "err": err, "accumulated_before": st["err"]}
                if ok:
                    st["err"] += err
                    st["run"] += 1
                    actions.append("reuse")
                else:
                    st.update(anchor=k, err=0.0, run=0)
                    actions.append("full")
            anchors.append(st["anchor"])
        plans.append(StepPlan(k, tuple(actions), tuple(anchors), record))
    return plans


def schedule_string(plans: Sequence[StepPlan], branch: int) -> str:
    return "".join("F" if p.actions[branch] == "full" else "R" for p in plans)


# --------------------------------------------------------------------------- controller
class RACfgCacheController:
    """Wraps ``transformer.forward`` (call routing), ``img_in`` / ``norm_out`` (residual capture and
    injection) and every transformer block (bypassed on a reused forward)."""

    def __init__(self, transformer: Any, settings: RACfgCacheSettings, true_cfg_scale: float,
                 sigmas: Callable[[], Any], num_steps: int) -> None:
        if true_cfg_scale <= 1:
            raise ValueError("ra_cfgcache expects true CFG (true_cfg_scale > 1)")
        self.transformer = transformer
        self.settings = settings
        self.scale = float(true_cfg_scale)
        self.sigmas = sigmas
        self.num_steps = num_steps
        self.plan = plan_schedule(settings, num_steps, self.scale)
        self.perturbation: dict[str, Any] | None = None  # calibration only, see module docstring
        self.reset()

    @staticmethod
    def settings_for(raw: dict[str, Any], sampling_params: dict[str, Any]) -> RACfgCacheSettings:
        """The settings install uses, parsed without the pipeline (also the hook's preflight check)."""
        return RACfgCacheSettings.from_config(raw, int(sampling_params["num_inference_steps"]))

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "RACfgCacheController":
        steps = int(sampling_params["num_inference_steps"])
        settings = cls.settings_for(raw, sampling_params)
        controller = cls(pipeline.transformer, settings, sampling_params["true_cfg_scale"],
                         lambda: pipeline.scheduler.sigmas, steps)
        controller._wrap(pipeline)
        return controller

    # ------------------------------------------------------------------ install
    def _wrap(self, pipeline: Any) -> None:
        transformer = self.transformer
        forward = transformer.forward

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("ra_cfgcache expects keyword arguments, as QwenImageEditPlusPipeline passes them")
            return self._call(forward, kwargs)

        transformer.forward = controlled

        img_in = transformer.img_in.forward

        def img_in_hook(x: Any) -> Any:
            out = img_in(x)
            self._h0 = out
            return out

        transformer.img_in.forward = img_in_hook

        norm_out = transformer.norm_out.forward

        def norm_out_hook(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
            branch = self._branch
            if self._reuse:
                hidden_states = self._h0 + self._residual[branch]
            else:
                residual = hidden_states - self._h0
                if self._record is not None and self.perturbation is None:
                    self._record_residual(branch, residual)
                self._residual[branch] = residual
            self._h0 = None
            return norm_out(hidden_states, *args, **kwargs)

        transformer.norm_out.forward = norm_out_hook

        for block in transformer.transformer_blocks:
            block_forward = block.forward

            def block_hook(*args: Any, _forward: Callable[..., Any] = block_forward, **kwargs: Any) -> Any:
                if self._reuse:
                    if args:
                        raise TypeError("ra_cfgcache expects keyword block calls")
                    return kwargs["encoder_hidden_states"], kwargs["hidden_states"]
                return _forward(*args, **kwargs)

            block.forward = block_hook

        if self.settings.mode == "calibrate":
            step_fn = pipeline.scheduler.step

            def step_hook(*args: Any, **kwargs: Any) -> Any:
                result = step_fn(*args, **kwargs)
                if self._record is not None:
                    prev = result[0] if isinstance(result, tuple) else result.prev_sample
                    self._record["final"] = prev.detach().float().cpu()
                return result

            pipeline.scheduler.step = step_hook

    def reset(self) -> None:
        self._calls = 0
        self._branch = 0
        self._reuse = False
        self._h0: Any = None
        self._residual: list[Any] = [None, None]
        self.computed = [0, 0]
        self.reused = [0, 0]
        self._record: dict[str, Any] | None = None
        self._num_target = 0
        if self.settings.mode == "calibrate":
            self._record = {"x": [], "cond": [], "uncond": [], "norms": [None, None], "ratios": [[], []],
                            "residuals": [[], []], "gram": None, "final": None, "replay_check": None}

    # ------------------------------------------------------------------ routing
    def _call(self, forward: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
        step, branch = divmod(self._calls, 2)
        self._calls += 1
        if step >= self.num_steps:
            raise RuntimeError("more transformer calls than 2 x num_inference_steps; is true CFG enabled?")
        if branch == 0:
            self._begin_step(step, kwargs)
        self._branch = branch
        plan = self.plan[step]
        reuse = plan.actions[branch] == "reuse"
        if reuse and self._residual[branch] is None:
            raise RuntimeError(f"step {step}: {BRANCHES[branch]} reuse planned without a cached residual")
        replay = self._replay(step, branch, kwargs)
        if replay is not None:
            self.reused[branch] += 1
            return replay
        self._reuse = reuse
        try:
            result = forward(**kwargs)
        finally:
            self._reuse = False
        if reuse:
            self.reused[branch] += 1
        else:
            self.computed[branch] += 1
        if self._record is not None:
            out = result[0] if isinstance(result, tuple) else result.sample
            self._record[BRANCHES[branch]].append(out[:, : self._num_target].detach().cpu())
        return result

    def _begin_step(self, step: int, kwargs: dict[str, Any]) -> None:
        if step == 0:
            self._sigma_list = [float(v) for v in self.sigmas()]
            self._num_target = int(math.prod(kwargs["img_shapes"][0][0]))
        sigma = self._sigma_list[step]
        if abs(float(kwargs["timestep"].flatten()[0]) - sigma) > 1e-2:
            raise RuntimeError(f"transformer timestep does not match scheduler sigma {sigma} at step {step}")
        if self._record is not None:
            x = kwargs["hidden_states"][:, : self._num_target].detach()
            pert = self.perturbation
            if pert is not None and step == pert["step"]:
                ref = pert["x"].to(device=x.device, dtype=x.dtype)
                self._record["replay_check"] = float((x - ref).abs().max())
            self._record["x"].append(x.cpu())

    def _replay(self, step: int, branch: int, kwargs: dict[str, Any]) -> Any:
        """Calibration: steps before the perturbed one return the recorded outputs, the perturbed step
        returns the previous step's outputs (App. B.3); later steps are computed."""
        pert = self.perturbation
        if pert is None or step > pert["step"]:
            return None
        source = step if step < pert["step"] else step - 1
        target = pert["outputs"][BRANCHES[branch]][source]
        target = target.reshape(1, -1, target.shape[-1])
        hidden = kwargs["hidden_states"]
        out = hidden.new_zeros((hidden.shape[0], hidden.shape[1], target.shape[-1]))
        out[:, : target.shape[1]] = target.to(device=hidden.device, dtype=hidden.dtype)
        if self._record is not None:
            self._record[BRANCHES[branch]].append(out[:, : self._num_target].detach().cpu())
        return (out,) if kwargs.get("return_dict", True) is False else _output(out)

    # ------------------------------------------------------------------ calibration records
    def _record_residual(self, branch: int, residual: Any) -> None:
        """Residual magnitude ratio (MagCache gamma) and Gram rows of the hidden residual drift."""
        import torch

        rec = self._record
        norms = torch.linalg.vector_norm(residual.float(), dim=-1)
        prev = rec["norms"][branch]
        rec["ratios"][branch].append(1.0 if prev is None else float((norms / prev).mean()))
        rec["norms"][branch] = norms
        stored = rec["residuals"][branch]
        stored.append(residual.detach().clone())
        if branch == 1:
            n = self.num_steps
            if rec["gram"] is None:
                rec["gram"] = {k: torch.full((n, n), float("nan"), dtype=torch.float64) for k in ("cc", "uu", "cu")}
            k = len(stored) - 1
            cond, uncond = rec["residuals"]
            new_c, new_u = cond[k].double().flatten(), uncond[k].double().flatten()
            for j in range(k + 1):
                old_c, old_u = cond[j].double().flatten(), uncond[j].double().flatten()
                for name, left, right in (("cc", new_c, old_c), ("uu", new_u, old_u)):
                    rec["gram"][name][k, j] = rec["gram"][name][j, k] = float(torch.dot(left, right))
                rec["gram"]["cu"][k, j] = float(torch.dot(new_c, old_u))
                rec["gram"]["cu"][j, k] = float(torch.dot(old_c, new_u))

    def trace(self) -> dict[str, Any] | None:
        import torch

        rec = self._record
        if rec is None or not rec["x"]:
            return None
        return {
            "sigmas": self._sigma_list,
            "num_target": self._num_target,
            "true_cfg_scale": self.scale,
            "x": torch.cat(rec["x"]),
            "cond": torch.cat(rec["cond"]),
            "uncond": torch.cat(rec["uncond"]),
            "final": rec["final"],
            "mag_ratios": {"cond": rec["ratios"][0], "uncond": rec["ratios"][1]},
            "gram": rec["gram"],
            "replay_check": rec["replay_check"],
        }

    # ------------------------------------------------------------------ report
    def report(self) -> dict[str, Any]:
        steps = []
        for p in self.plan:
            item = {"step": p.step, "actions": list(p.actions), "anchors": list(p.anchors)}
            item.update(p.risk)
            steps.append(item)
        return {
            "mode": self.settings.mode,
            "num_steps": self.num_steps,
            "schedule": {"cond": schedule_string(self.plan, 0), "uncond": schedule_string(self.plan, 1)},
            "computed_forwards": {"cond": self.computed[0], "uncond": self.computed[1]},
            "reused_forwards": {"cond": self.reused[0], "uncond": self.reused[1]},
            "transformer_forwards": sum(self.computed),
            "steps": steps,
        }


def _output(sample: Any) -> Any:
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    return Transformer2DModelOutput(sample=sample)


@register_hook
class RACfgCacheBackendHook(DiffusersHook):
    """RA-CFGCache joint CFG-branch caching."""

    key = "ra_cfgcache"
    models = QWEN
    fields = settings_fields(RACfgCacheSettings)
    tags = (Tag("cache", "ra_cfgcache (joint or branch)", off=lambda s: s.get("mode") in ("off", "calibrate")),)
    order = 40
    group = FORWARD

    @staticmethod
    def check(config: dict[str, Any]) -> Any:
        return RACfgCacheController.settings_for(config["ra_cfgcache"], config["sampling_params"])

    def setup(self, pipeline: Any) -> None:
        self.controller = RACfgCacheController.install(pipeline, self.config[self.key], self.config["sampling_params"])

    def describe(self) -> Any:
        return self.controller.settings.describe()

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics: dict[str, Any] = {self.key: self.controller.report()}
        trace = self.controller.trace()
        self.last_trace = trace  # read after a perturbed calibration rollout
        if trace is not None and self.controller.perturbation is None:
            import torch

            path = request.input_path.parent / TRACE_FILE
            torch.save(trace, path)
            metrics[self.key]["trace_path"] = str(path)
        self.controller.reset()
        return metrics
