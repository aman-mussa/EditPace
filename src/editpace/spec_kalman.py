"""SpecKCast: spectral Kalman forecasting of the denoiser output (arXiv 2610.26837).

Reimplemented from the paper (no public code). The velocity consumed by the
sampler is moved to the spatial-frequency domain with an orthonormal 2D DCT-II
per latent channel, the DCT plane is split into L radial bands, and every
coefficient keeps its own (value, rate) state. Coefficients of one band share a
time coordinate, a 2x2 Kalman covariance and the process noise:

* time (Sec. 4.1.2, App. B): ``lambda_j = 2 log((1 - sigma_j) / sigma_j)`` from the
  pipeline's real sigma schedule, warped per band with
  ``sigmoid((lambda_j + log p_l) / T_w)`` and rescaled to [-1, 1];
* dynamics (Eq. 9-10): ``m += Delta * nu``, ``nu *= exp(-Delta / tau)``, integrated
  Wiener process noise; predicted at every step, Kalman-updated on computed steps;
* scheduling (Eq. 12, 46-49, App. D): a separate relative-unit covariance (the
  "sidecar") is rolled forward after every computed step; the transformer runs
  again at the first future step whose risk ``omega(j) sum_l kappa_l gamma_l p11_l``
  exceeds the threshold. The first ``warmup_steps`` and the final step are always
  computed and at most ``max_skip`` steps are skipped in a row.

QwenImageEditPlusPipeline calls the transformer twice per step (cond, then uncond),
combines ``comb = u + w (c - u)`` and rescales each token to ``||c||``. The paper
forecasts the guided velocity with one forecaster (App. E): on a computed step both
passes run and the controller recomputes the guided velocity with the pipeline's own
ops; on a skipped step neither pass runs and both calls return the forecast, so
``comb == forecast`` and the rescale factor is exactly 1. ``target = "per_branch"``
instead keeps one forecaster per branch (separate states) on the cond branch's
schedule and lets the pipeline combine the two forecasts.

``threshold = None`` (and no fixed schedule) computes every step: the filters only
observe, so the output must equal the unmodified pipeline byte for byte.
Interpretation choices the paper leaves open are configurable fields of
``SpecKCastConfig``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields

BAND_EDGES = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)  # App. G.1
TARGETS = ("guided", "per_branch")
LAYOUTS = ("unpacked", "packed")
COORDINATES = ("warped", "logsnr", "step")
RISK_WEIGHTS = ("fraction", "count")
SIDECAR_WINDOWS = 4  # App. D.1: four step windows partition the schedule


def _tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuple(item) for item in value)
    return value


@dataclass(frozen=True)
class SpecKCastConfig:
    threshold: float | None = None  # epsilon; None computes every step (observe only)
    target: str = "guided"  # "guided" (paper, App. E) or "per_branch" (two filters)
    layout: str = "unpacked"  # DCT over the 16-channel latent grid (2h x 2w) or the packed token grid
    band_edges: tuple[float, ...] = BAND_EDGES  # normalized radial band edges
    time_coordinate: str = "warped"  # "warped" (paper), "logsnr" (raw, rescaled), "step" (uniform index)
    band_power: tuple[float, ...] | None = None  # calibrated p_l (App. B.4); None: estimated from step 0
    warp_temperature: float = 2.0  # T_w
    tau: float = 0.1  # trend damping time constant
    beta: float = 0.6  # late-stage risk attenuation
    sidecar_q: tuple[tuple[float, ...], ...] | None = None  # Q^sc[l][window]; None: all ones
    sidecar_rho: float = 0.9  # rho_sc
    adapt_kappa: bool = True  # online risk scale kappa_l (Eq. 48)
    kappa_momentum: float = 0.8
    kappa_bounds: tuple[float, float] = (0.1, 10.0)
    obs_noise: float = 0.0  # mean-filter observation noise R, relative to p_l (0: exact observation)
    init_trend_var: float = 1.0  # mean-filter prior variance of the trend, relative to p_l
    risk_weight: str = "fraction"  # gamma_l = d_l / D ("fraction") or d_l ("count", paper default)
    warmup_steps: int = 3
    max_skip: int = 10  # consecutive skips; also the look-ahead horizon
    fixed_compute_steps: tuple[int, ...] | None = None  # App. D.3 fixed schedule (warmup and last step added)
    sigma_clamp: float = 1e-3  # sigma clamped to [c, 1 - c] before the log-SNR
    record_trajectory: bool = False  # diagnostics: keep x_t, cond and uncond (target tokens) per computed step

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "SpecKCastConfig":
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown spec_kalman fields: {sorted(unknown)}")
        config = cls(**{key: _tuple(value) for key, value in raw.items()})
        config.validate()
        return config

    def validate(self) -> None:
        def positive(name: str) -> None:
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0):
                raise ValueError(f"spec_kalman.{name} must be a positive number")

        if self.threshold is not None and not (
            isinstance(self.threshold, (int, float)) and not isinstance(self.threshold, bool) and self.threshold >= 0
        ):
            raise ValueError("spec_kalman.threshold must be null or a number >= 0")
        if self.target not in TARGETS:
            raise ValueError(f"spec_kalman.target must be one of {TARGETS}")
        if self.layout not in LAYOUTS:
            raise ValueError(f"spec_kalman.layout must be one of {LAYOUTS}")
        if self.time_coordinate not in COORDINATES:
            raise ValueError(f"spec_kalman.time_coordinate must be one of {COORDINATES}")
        if self.risk_weight not in RISK_WEIGHTS:
            raise ValueError(f"spec_kalman.risk_weight must be one of {RISK_WEIGHTS}")
        edges = self.band_edges
        if not (isinstance(edges, tuple) and len(edges) >= 2 and edges[0] == 0 and edges[-1] == 1
                and all(a < b for a, b in zip(edges, edges[1:]))):
            raise ValueError("spec_kalman.band_edges must increase strictly from 0 to 1")
        bands = len(edges) - 1
        if self.time_coordinate == "warped" and self.band_power is None:
            raise ValueError("spec_kalman.time_coordinate = warped needs calibrated band_power")
        if self.band_power is not None and (
            len(self.band_power) != bands or not all(isinstance(p, (int, float)) and p > 0 for p in self.band_power)
        ):
            raise ValueError(f"spec_kalman.band_power must hold {bands} positive numbers")
        if self.sidecar_q is not None and (
            len(self.sidecar_q) != bands
            or any(len(row) != SIDECAR_WINDOWS or not all(isinstance(q, (int, float)) and q > 0 for q in row)
                   for row in self.sidecar_q)
        ):
            raise ValueError(f"spec_kalman.sidecar_q must be {bands} rows of {SIDECAR_WINDOWS} positive numbers")
        for name in ("warp_temperature", "tau", "init_trend_var", "sigma_clamp"):
            positive(name)
        if not 0 <= self.beta:
            raise ValueError("spec_kalman.beta must be >= 0")
        if not 0 <= self.sidecar_rho <= 1 or not 0 <= self.kappa_momentum < 1:
            raise ValueError("spec_kalman.sidecar_rho must be in [0, 1] and kappa_momentum in [0, 1)")
        low, high = self.kappa_bounds
        if not 0 < low <= 1 <= high:
            raise ValueError("spec_kalman.kappa_bounds must satisfy 0 < low <= 1 <= high")
        if self.obs_noise < 0 or self.sigma_clamp >= 0.5:
            raise ValueError("spec_kalman.obs_noise must be >= 0 and sigma_clamp < 0.5")
        for name in ("warmup_steps", "max_skip"):
            value = getattr(self, name)
            if not (isinstance(value, int) and not isinstance(value, bool) and value >= 1):
                raise ValueError(f"spec_kalman.{name} must be an integer >= 1")
        if self.fixed_compute_steps is not None:
            steps = self.fixed_compute_steps
            if self.threshold is not None:
                raise ValueError("spec_kalman.fixed_compute_steps and threshold are exclusive")
            if not all(isinstance(s, int) and s >= 0 for s in steps) or list(steps) != sorted(set(steps)):
                raise ValueError("spec_kalman.fixed_compute_steps must be increasing non-negative integers")
        if not isinstance(self.record_trajectory, bool) or not isinstance(self.adapt_kappa, bool):
            raise ValueError("spec_kalman.record_trajectory and adapt_kappa must be boolean")

    @property
    def num_bands(self) -> int:
        return len(self.band_edges) - 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- time
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _rescale(values: list[float]) -> list[float]:
    first, last = values[0], values[-1]
    if not last > first:
        raise ValueError("time coordinate must increase over the schedule")
    return [2.0 * (v - first) / (last - first) - 1.0 for v in values]


def log_snr(sigmas: Sequence[float], clamp: float) -> list[float]:
    out = []
    for sigma in sigmas:
        s = min(max(float(sigma), clamp), 1.0 - clamp)
        out.append(2.0 * math.log((1.0 - s) / s))
    return out


def band_coordinates(sigmas: Sequence[float], config: SpecKCastConfig,
                     band_power: Sequence[float] | None) -> list[list[float]]:
    """s_l(j) for every band l and step j (Eq. 8, 17); all bands span [-1, 1]."""
    n = len(sigmas)
    if n < 2:
        raise ValueError("SpecKCast needs at least 2 sampling steps")
    bands = config.num_bands
    if config.time_coordinate == "step":
        return [[2.0 * j / (n - 1) - 1.0 for j in range(n)] for _ in range(bands)]
    lam = log_snr(sigmas, config.sigma_clamp)
    if config.time_coordinate == "logsnr":
        return [_rescale(lam) for _ in range(bands)]
    if band_power is None:
        raise ValueError("the warped time coordinate needs band powers")
    coords = []
    for power in band_power:
        offset = math.log(power)
        coords.append(_rescale([_sigmoid((value + offset) / config.warp_temperature) for value in lam]))
    return coords


def sidecar_window(step: int, num_steps: int) -> int:
    return min(SIDECAR_WINDOWS * step // num_steps, SIDECAR_WINDOWS - 1)


def fixed_schedule(alpha: float, num_steps: int, warmup: int = 3) -> tuple[int, ...]:
    """App. D.3: j_r = floor(alpha r (r + 1) / 2) plus the warm-up steps and the final step."""
    steps = set(range(min(warmup, num_steps))) | {num_steps - 1}
    r = 1
    while True:
        j = math.floor(alpha * r * (r + 1) / 2)
        if j >= num_steps - 1:
            break
        steps.add(j)
        r += 1
    return tuple(sorted(steps))


# ----------------------------------------------------------------------- spectrum
def dct_matrix(size: int, device: Any = None) -> Any:
    """Orthonormal DCT-II matrix D with Z = D @ x (rows are frequencies)."""
    import torch

    n = torch.arange(size, dtype=torch.float64)
    k = n.view(-1, 1)
    matrix = torch.cos(math.pi * (2 * n + 1) * k / (2 * size)) * math.sqrt(2.0 / size)
    matrix[0] /= math.sqrt(2.0)
    return matrix.to(device=device, dtype=torch.float32)


class SpectralBasis:
    """Packed target tokens [1, h*w, C*4] <-> per-channel DCT planes [C, H, W] and radial bands.

    ``unpacked`` undoes QwenImage ``_pack_latents`` (token channel index c*4 + dy*2 + dx)
    and works on the 16-channel latent grid (2h, 2w), as in App. G.1; ``packed`` treats the
    64 token channels on the (h, w) token grid.
    """

    def __init__(self, grid: tuple[int, int], channels: int, layout: str,
                 edges: Sequence[float] = BAND_EDGES, device: Any = None) -> None:
        import torch

        h, w = grid
        self.grid, self.layout, self.token_channels = (h, w), layout, channels
        if layout == "unpacked":
            if channels % 4:
                raise ValueError("unpacked layout needs token channels divisible by 4")
            self.channels, self.height, self.width = channels // 4, 2 * h, 2 * w
        else:
            self.channels, self.height, self.width = channels, h, w
        self.dct_h = dct_matrix(self.height, device)
        self.dct_w = dct_matrix(self.width, device)
        a = torch.arange(self.height, dtype=torch.float64).view(-1, 1) / self.height
        b = torch.arange(self.width, dtype=torch.float64).view(1, -1) / self.width
        radius = torch.sqrt(a * a + b * b) / math.sqrt(2.0)
        inner = torch.tensor(list(edges[1:-1]), dtype=torch.float64)
        # Half-open bands [e_l, e_l+1); the 1e-9 nudge puts exact ties (e.g. (2, 2) on a 128 grid) in the
        # upper band on every platform, which gives the paper's 128 B0 coefficients at 16 x 128 x 128.
        self.band_hw = torch.bucketize(radius + 1e-9, inner, right=True).to(device)  # [H, W] band per frequency
        self.num_bands = len(edges) - 1
        flat = self.band_hw.flatten()
        self.band_index = [torch.nonzero(flat == band).flatten() for band in range(self.num_bands)]
        self.counts = [self.channels * int(index.numel()) for index in self.band_index]
        self.size = self.channels * self.height * self.width

    def to_planes(self, tokens: Any) -> Any:
        x = tokens[0].float()
        h, w = self.grid
        if self.layout == "unpacked":
            return x.view(h, w, self.channels, 2, 2).permute(2, 0, 3, 1, 4).reshape(
                self.channels, self.height, self.width)
        return x.view(h, w, self.channels).permute(2, 0, 1)

    def from_planes(self, planes: Any) -> Any:
        h, w = self.grid
        if self.layout == "unpacked":
            x = planes.view(self.channels, h, 2, w, 2).permute(1, 3, 0, 2, 4)
        else:
            x = planes.permute(1, 2, 0)
        return x.reshape(1, h * w, self.token_channels)

    def to_spec(self, tokens: Any) -> Any:
        return self.dct_h @ self.to_planes(tokens) @ self.dct_w.T

    def from_spec(self, spec: Any) -> Any:
        return self.from_planes(self.dct_h.T @ spec @ self.dct_w)

    def band_sums(self, spec: Any) -> list[float]:
        """Sum of squares per band (channels summed first); one host sync."""
        import torch

        energy = spec.pow(2).sum(dim=0).flatten()
        return torch.stack([energy[index].sum() for index in self.band_index]).tolist()

    def per_coefficient(self, values: Sequence[float], like: Any) -> Any:
        """Broadcast one value per band to an [H, W] map (shared by all channels)."""
        import torch

        table = torch.tensor(list(values), dtype=like.dtype, device=like.device)
        return table[self.band_hw]


# ---------------------------------------------------------------------- forecaster
class BandKalmanForecaster:
    """Value/trend Kalman filters per DCT coefficient with per-band shared covariance and risk sidecar."""

    def __init__(self, config: SpecKCastConfig, coords: list[list[float]], counts: Sequence[int],
                 band_power: Sequence[float] | None, num_steps: int) -> None:
        self.config = config
        self.coords = coords
        self.num_steps = num_steps
        self.bands = config.num_bands
        total = float(sum(counts))
        self.gamma = [c / total if config.risk_weight == "fraction" else float(c) for c in counts]
        self.counts = [float(c) for c in counts]
        self.power = None if band_power is None else [float(p) for p in band_power]
        q = config.sidecar_q or tuple((1.0,) * SIDECAR_WINDOWS for _ in range(self.bands))
        self.q_table = [[float(v) for v in row] for row in q]
        self.step = -1
        self.m = self.nu = None
        self.records: list[dict[str, Any]] = []

    # one adjacent increment per band
    def _delta(self, band: int, step: int) -> float:
        return self.coords[band][step] - self.coords[band][step - 1]

    def _q(self, band: int, step: int) -> float:
        return self.q_table[band][sidecar_window(step, self.num_steps)]

    def start(self, spec: Any, basis: SpectralBasis) -> None:
        import torch

        self.basis = basis
        self.step = 0
        self.m = spec.clone()
        self.nu = torch.zeros_like(spec)
        if self.power is None:  # Eq. 25 with K = 1 (calibration-free fallback)
            sums = basis.band_sums(spec)
            self.power = [max(s / c, 1e-12) if c > 0 else 1.0 for s, c in zip(sums, self.counts)]
        self.P = [[0.0, 0.0, self.config.init_trend_var] for _ in range(self.bands)]  # p11, p12, p22
        self.sidecar = [[0.0, 0.0, 0.0] for _ in range(self.bands)]
        self.kappa = [1.0] * self.bands
        self.records.append({"step": 0, "computed": True})

    @staticmethod
    def _propagate(p: list[float], delta: float, rho: float, q: float) -> list[float]:
        p11, p12, p22 = p
        return [
            p11 + 2.0 * delta * p12 + delta * delta * p22 + q * delta ** 3 / 3.0,
            rho * (p12 + delta * p22) + q * delta * delta / 2.0,
            rho * rho * p22 + q * delta,
        ]

    def advance(self) -> None:
        """Predict from the current step to the next one (applied at every sampler step)."""
        j = self.step + 1
        if j >= self.num_steps:
            raise RuntimeError("forecaster advanced past the last step")
        deltas, rhos = [], []
        for band in range(self.bands):
            delta = self._delta(band, j)
            rho = math.exp(-delta / self.config.tau)
            q = self._q(band, j) * (self.kappa[band] if self.config.adapt_kappa else 1.0)
            self.P[band] = self._propagate(self.P[band], delta, rho, q)
            self.sidecar[band] = self._propagate(self.sidecar[band], delta, self.config.sidecar_rho, self._q(band, j))
            deltas.append(delta)
            rhos.append(rho)
        self.m = self.m + self.basis.per_coefficient(deltas, self.m) * self.nu
        self.nu = self.nu * self.basis.per_coefficient(rhos, self.nu)
        self.step = j

    def forecast(self) -> Any:
        return self.m

    def risk(self, sidecar: list[list[float]], step: int) -> float:
        omega = math.exp(-self.config.beta * step / max(self.num_steps - 1, 1))
        return omega * sum(k * g * p[0] for k, g, p in zip(self.kappa, self.gamma, sidecar))

    def observe(self, spec: Any) -> dict[str, Any]:
        """Kalman update at a computed step; returns the observed relative band errors."""
        error = spec - self.m
        sums = self.basis.band_sums(error)
        rel = [s / (c * p) if c > 0 else 0.0 for s, c, p in zip(sums, self.counts, self.power)]  # Eq. 48
        pre = [p[0] for p in self.sidecar]
        risk = self.risk(self.sidecar, self.step)
        low, high = self.config.kappa_bounds
        if self.config.adapt_kappa:
            mom = self.config.kappa_momentum
            self.kappa = [
                k if p11 <= 0 else min(max(mom * k + (1 - mom) * r / p11, low), high)
                for k, r, p11 in zip(self.kappa, rel, pre)
            ]
        gains1, gains2 = [], []
        for band in range(self.bands):
            p11, p12, p22 = self.P[band]
            s = p11 + self.config.obs_noise
            k1, k2 = (p11 / s, p12 / s) if s > 0 else (1.0, 0.0)
            self.P[band] = [(1 - k1) * p11, (1 - k1) * p12, p22 - k2 * p12]
            gains1.append(k1)
            gains2.append(k2)
            sc11, sc12, sc22 = self.sidecar[band]
            self.sidecar[band] = [0.0, 0.0, sc22 - sc12 * sc12 / sc11 if sc11 > 0 else sc22]  # Eq. 47
        if self.config.obs_noise == 0:
            self.m = spec.clone()
        else:
            self.m = self.m + self.basis.per_coefficient(gains1, error) * error
        self.nu = self.nu + self.basis.per_coefficient(gains2, error) * error
        record = {"step": self.step, "computed": True, "rel_error": rel, "sidecar_p11": pre,
                  "risk": risk, "kappa": list(self.kappa)}
        self.records.append(record)
        return record

    def skipped(self) -> None:
        self.records.append({"step": self.step, "computed": False, "risk": self.risk(self.sidecar, self.step)})

    def plan(self, threshold: float) -> int:
        """Next computed step: first predicted crossing of the threshold, capped by max_skip (App. D.2)."""
        j, last = self.step, self.num_steps - 1
        if j + 1 >= last or j + 1 < self.config.warmup_steps:
            return min(j + 1, last)
        sidecar = [list(p) for p in self.sidecar]
        for k in range(j + 1, min(j + self.config.max_skip, last) + 1):
            for band in range(self.bands):
                sidecar[band] = self._propagate(sidecar[band], self._delta(band, k),
                                                self.config.sidecar_rho, self._q(band, k))
            if self.risk(sidecar, k) > threshold:
                return k
        return min(j + self.config.max_skip + 1, last)


def is_compute_step(config: SpecKCastConfig, step: int, num_steps: int, planned: int | None) -> bool:
    """Warm-up and final steps always compute; otherwise the fixed schedule or the planned crossing."""
    if step < config.warmup_steps or step == num_steps - 1:
        return True
    if config.fixed_compute_steps is not None:
        return step in config.fixed_compute_steps
    if config.threshold is None:
        return True
    return step == planned


def guided_velocity(cond: Any, uncond: Any, scale: float) -> Any:
    """QwenImageEditPlusPipeline's true-CFG combination with per-token norm rescale (same ops, same order)."""
    import torch

    comb = uncond + scale * (cond - uncond)
    return comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))


# ---------------------------------------------------------------------- controller
class SpecKCastController:
    """Wraps ``transformer.forward``; decides per step whether to compute or forecast."""

    def __init__(self, config: SpecKCastConfig, true_cfg_scale: float, branches: int,
                 sigma_source: Callable[[], Sequence[float]] | None = None) -> None:
        if branches not in (1, 2):
            raise ValueError("branches must be 1 (no CFG) or 2 (true CFG)")
        if config.target == "per_branch" and branches != 2:
            raise ValueError("target = per_branch needs true CFG")
        self.config = config
        self.scale = float(true_cfg_scale)
        self.branches = branches
        self.sigma_source = sigma_source
        self.reset()

    @classmethod
    def from_backend_config(cls, config: dict[str, Any]) -> "SpecKCastController":
        for other in ("cfg_schedule", "ref_reuse", "real_sampler"):
            if other in config:
                raise ValueError(f"spec_kalman and {other} cannot be combined")
        params = config["sampling_params"]
        branches = 2 if float(params["true_cfg_scale"]) > 1 else 1
        settings = SpecKCastConfig.from_config(config["spec_kalman"])
        if settings.fixed_compute_steps is not None:
            # absolute indices of the grid the plan was written for: a step past this grid is never reached
            steps = int(params["num_inference_steps"])
            late = [step for step in settings.fixed_compute_steps if step >= steps]
            if late:
                raise ValueError(f"spec_kalman.fixed_compute_steps {late} lie outside the {steps}-step grid "
                                 f"(num_inference_steps = {steps}): the plan is written for another step count")
        return cls(settings, params["true_cfg_scale"], branches)

    def install(self, pipeline: Any) -> "SpecKCastController":
        transformer = pipeline.transformer
        transformer.forward = self.wrap(transformer.forward)
        scheduler = pipeline.scheduler  # not the pipeline: the backend must be able to free it on close()
        self.sigma_source = lambda: scheduler.sigmas
        return self

    def reset(self) -> None:
        self._calls = 0
        self._timestep = None
        self._dtype = None
        self._step = -1
        self._compute = True
        self._next: int | None = None
        self._outputs: list[Any] = []
        self._forecast: list[Any] = []
        self._filters: list[BandKalmanForecaster] = []
        self.basis: SpectralBasis | None = None
        self.sigmas: list[float] = []
        self.num_steps = 0
        self.forwards = 0
        self.computed_steps: list[int] = []
        self.trajectory: dict[str, list[Any]] = {"x": [], "cond": [], "uncond": [], "step": []}

    # ------------------------------------------------------------------ hook
    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        def controlled(*args: Any, **kwargs: Any) -> Any:
            step, branch = divmod(self._calls, self.branches)
            self._calls += 1
            if branch == 0:
                self._begin_step(step, kwargs)
            elif not self._same_timestep(kwargs):
                raise RuntimeError("cond and uncond calls must share the same timestep; branch order changed")
            if self._compute:
                output = forward(*args, **kwargs)
                self.forwards += 1
                self._collect(branch, output, kwargs)
                return output
            if kwargs.get("return_dict", True):
                raise RuntimeError("SpecKCast forecasts need return_dict=False (as the pipeline calls it)")
            return (self._forecast[branch if self.config.target == "per_branch" else 0],)

        return controlled

    def _same_timestep(self, kwargs: dict[str, Any]) -> bool:
        import torch

        return torch.equal(self._timestep, kwargs["timestep"])

    def _begin_step(self, step: int, kwargs: dict[str, Any]) -> None:
        self._timestep = kwargs["timestep"]
        if step == 0:
            self.sigmas = [float(s) for s in self.sigma_source()][:-1]  # drop the terminal 0
            self.num_steps = len(self.sigmas)
            if self.num_steps < 2:
                raise RuntimeError("SpecKCast needs the pipeline's sigma schedule (>= 2 steps)")
        if step >= self.num_steps:
            raise RuntimeError(f"transformer called for step {step} of a {self.num_steps}-step schedule")
        sigma = float(kwargs["timestep"].flatten()[0])
        if abs(sigma - self.sigmas[step]) > 1e-2:  # timestep reaches the model as bf16(t) / 1000
            raise RuntimeError(f"step {step}: timestep {sigma:.4f} != scheduler sigma {self.sigmas[step]:.4f}")
        self._step = step
        self._outputs = [None] * self.branches
        if step > 0:
            for forecaster in self._filters:
                forecaster.advance()
        self._compute = self._decide(step)
        if not self._compute:
            dtype = self._dtype
            self._forecast = [self.basis.from_spec(f.forecast()).to(dtype) for f in self._filters]
            for forecaster in self._filters:
                forecaster.skipped()
        else:
            self.computed_steps.append(step)

    def _decide(self, step: int) -> bool:
        return is_compute_step(self.config, step, self.num_steps, self._next)

    def _collect(self, branch: int, output: Any, kwargs: dict[str, Any]) -> None:
        n = int(math.prod(kwargs["img_shapes"][0][0]))
        sample = output[0][:, :n]
        self._dtype = sample.dtype
        self._outputs[branch] = sample
        if self.config.record_trajectory:
            key = "cond" if branch == 0 else "uncond"
            self.trajectory[key].append(sample.detach().cpu())
            if branch == 0:
                self.trajectory["x"].append(kwargs["hidden_states"][:, :n].detach().cpu())
                self.trajectory["step"].append(self._step)
        if self.basis is None:
            frames, h, w = kwargs["img_shapes"][0][0]
            if frames != 1 or sample.shape[0] != 1:
                raise RuntimeError("SpecKCast supports batch 1 and a single target frame")
            self.basis = SpectralBasis((int(h), int(w)), int(sample.shape[-1]), self.config.layout,
                                       self.config.band_edges, sample.device)
            coords = band_coordinates(self.sigmas, self.config, self.config.band_power)
            count = 2 if self.config.target == "per_branch" else 1
            self._filters = [BandKalmanForecaster(self.config, coords, self.basis.counts, self.config.band_power,
                                                  self.num_steps) for _ in range(count)]
        if self.config.target == "per_branch":
            self._observe(self._filters[branch], sample, plan=branch == 0)
        elif branch == self.branches - 1:
            self._observe(self._filters[0], self.guided(*self._outputs), plan=True)

    def guided(self, cond: Any, uncond: Any | None = None) -> Any:
        return cond if uncond is None else guided_velocity(cond, uncond, self.scale)

    def _observe(self, forecaster: BandKalmanForecaster, sample: Any, plan: bool) -> None:
        spec = self.basis.to_spec(sample)
        if forecaster.step < 0:
            forecaster.start(spec, self.basis)
        else:
            forecaster.observe(spec)
        if plan and self.config.threshold is not None:
            self._next = forecaster.plan(self.config.threshold)

    # ---------------------------------------------------------------- report
    def report(self) -> dict[str, Any]:
        records = self._filters[0].records if self._filters else []
        return {
            "config": self.config.to_dict(),
            "num_steps": self.num_steps,
            "computed_steps": list(self.computed_steps),
            "num_computed_steps": len(self.computed_steps),
            "transformer_forwards": self.forwards,
            "grid": list(self.basis.grid) if self.basis else None,
            "band_counts": list(self.basis.counts) if self.basis else None,
            "steps": records,
            "uncond_steps": self._filters[1].records if len(self._filters) > 1 else None,
        }

    def save_trajectory(self, directory: Path) -> str | None:
        if not self.config.record_trajectory or not self.trajectory["x"]:
            return None
        import torch

        path = Path(directory) / "speckcast_trajectory.pt"
        torch.save({
            "sigmas": self.sigmas,
            "grid": list(self.basis.grid),
            "true_cfg_scale": self.scale,
            "step": self.trajectory["step"],
            "x": torch.cat(self.trajectory["x"]),
            "cond": torch.cat(self.trajectory["cond"]),
            "uncond": torch.cat(self.trajectory["uncond"]) if self.trajectory["uncond"] else None,
        }, path)
        return str(path)



@register_hook
class SpecKCastBackendHook(DiffusersHook):
    """SpecKCast output forecasting."""

    key = "spec_kalman"
    models = QWEN
    fields = settings_fields(SpecKCastConfig)
    tags = (Tag("cache", "spec_kalman with a threshold or fixed compute steps (forecast outputs)",
                off=lambda s: s.get("threshold") is None and s.get("fixed_compute_steps") is None),)
    check = staticmethod(SpecKCastController.from_backend_config)
    order = 30
    group = FORWARD

    def setup(self, pipeline: Any) -> None:
        self.controller = SpecKCastController.from_backend_config(self.config).install(pipeline)

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics = {self.key: {**self.controller.report(),
                              "trajectory_path": self.controller.save_trajectory(request.input_path.parent)}}
        self.controller.reset()
        return metrics
