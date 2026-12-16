"""Branch-aware MagCache for Qwen-Image-Edit on vLLM-Omni 0.26.

vLLM-Omni's MagCache hooks keep one MagCacheState per StateManager context and
never set a context per CFG branch. With sequential true CFG the conditional and
unconditional forwards of a step therefore share one residual cache, one error
accumulator and one step counter:

* a skipped unconditional forward reuses the conditional residual of the same
  step, so its prediction equals the conditional one and CFG silently drops out;
* the step counter advances per forward, so with cache_config.num_inference_steps
  equal to the sampling steps the state wraps halfway through the denoising loop
  and the retention window covers half the intended steps.

The official MagCache4QwenImageEdit code keeps separate residual caches and error
accumulators per branch (index cnt % 2) and calibrates one ratio curve per
branch. This module reproduces that by switching the hooks' StateManager context
to "cond" or "uncond" before each transformer forward, and swaps the head hook's
config so each branch reads its own ratio curve. The native hooks still decide
what to skip; nothing in site-packages is edited.

The backend enables it with a top-level "magcache_qwen" config section. The
settings travel to the diffusion worker in QWEN_MAGCACHE_CONFIG, and the worker
imports magcache_qwen_worker (passed as worker_extension_cls), which installs the
patch. Per-request telemetry (which forwards ran, per branch) goes to the path in
sampling extra_args, like the compute reducers. branch_state="shared" leaves the
native behaviour untouched and only records telemetry, so shared and per-branch
runs can be compared with the same instrumentation.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sections import SectionSpec, Tag, get, section

SECTION = "magcache_qwen"
FIELDS = frozenset({"enabled", "branch_state", "uncond_mag_ratios", "record_residuals"})  # what validate accepts
SETTINGS_ENV = "QWEN_MAGCACHE_CONFIG"
TRACE_ARG = "magcache_qwen_trace_path"
WORKER_EXTENSION = "editpace.backends.magcache_qwen_worker.MagCacheQwenWorkerExtension"
BRANCHES = ("cond", "uncond")
BRANCH_STATES = ("per_branch", "shared")
_HEAD_HOOK = "mag_cache_leader_block_hook"


@dataclass(frozen=True)
class MagCacheQwenSettings:
    enabled: bool
    branch_state: str
    # Ratio curve for the unconditional branch; the conditional branch uses
    # backend_kwargs.cache_config.mag_ratios. None reuses the conditional curve.
    uncond_mag_ratios: tuple[float, ...] | None = None
    # Record per-forward residual statistics for calibration (needs mag_calibrate).
    record_residuals: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        if self.uncond_mag_ratios is not None:
            out["uncond_mag_ratios"] = list(self.uncond_mag_ratios)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MagCacheQwenSettings:
        ratios = data.get("uncond_mag_ratios")
        return cls(
            enabled=bool(data["enabled"]),
            branch_state=data["branch_state"],
            uncond_mag_ratios=None if ratios is None else tuple(float(r) for r in ratios),
            record_residuals=bool(data.get("record_residuals", False)),
        )


def validate(config: dict[str, Any]) -> MagCacheQwenSettings:
    """Check the section against the MagCache cache_config it modifies.

    per_branch counts denoising steps per branch, so cache_config.num_inference_steps
    must equal the sampling steps. shared counts transformer forwards, so a run
    that should not wrap mid-loop sets it to forwards per request (2 x steps with CFG);
    the original v8 config (steps, not forwards) stays expressible for comparison.
    """
    section = config[SECTION]
    unknown = set(section) - FIELDS
    if unknown:
        raise ValueError(f"Unknown {SECTION} fields: {sorted(unknown)}")
    settings = MagCacheQwenSettings.from_dict({"branch_state": "per_branch", **section})
    if settings.branch_state not in BRANCH_STATES:
        raise ValueError(f"{SECTION}.branch_state must be one of {BRANCH_STATES}")
    if not settings.enabled:
        return settings
    kwargs = config["backend_kwargs"]
    if kwargs.get("cache_backend") != "mag_cache":
        raise ValueError(f"{SECTION} requires backend_kwargs.cache_backend='mag_cache'")
    if kwargs.get("num_gpus", 1) != 1 or kwargs.get("parallel_config"):
        raise ValueError(f"{SECTION} runs on a single GPU without parallel_config")
    cache = kwargs["cache_config"]
    steps = config["sampling_params"]["num_inference_steps"]
    calibrate = bool(cache.get("mag_calibrate", False))
    if settings.record_residuals and not calibrate:
        raise ValueError(f"{SECTION}.record_residuals requires cache_config.mag_calibrate")
    if settings.branch_state == "per_branch":
        if cache.get("num_inference_steps") != steps:
            raise ValueError("per_branch counts steps per branch: cache_config.num_inference_steps must equal "
                             "sampling_params.num_inference_steps")
        lengths = {"mag_ratios": None if calibrate else cache.get("mag_ratios"),
                   "uncond_mag_ratios": settings.uncond_mag_ratios}
        for name, ratios in lengths.items():
            if ratios is not None and len(ratios) != steps:
                raise ValueError(f"{name} must have one entry per step ({steps}), got {len(ratios)}")
    elif settings.uncond_mag_ratios is not None:
        raise ValueError("uncond_mag_ratios only applies to branch_state='per_branch'")
    return settings


def calibrating(config: dict[str, Any]) -> bool:
    """MagCache in calibration mode (cache_config.mag_calibrate): every step is computed and its ratios recorded."""
    return (get(config, "backend_kwargs.cache_backend", None) == "mag_cache"
            and get(config, "backend_kwargs.cache_config.mag_calibrate", None) is True)


def _changes_magcache(config: dict[str, Any], ctx: Any) -> bool:
    return section(SECTION)(config, ctx) and not calibrating(config)


SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV,
                   tags=(Tag("cache", "magcache_qwen, not MagCache calibration", test=_changes_magcache),))


def activate(settings: MagCacheQwenSettings, backend_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    environ = os.environ if environ is None else environ
    if backend_kwargs.get("worker_extension_cls"):
        raise ValueError(f"{SECTION} needs worker_extension_cls, which the config already sets")
    environ[SETTINGS_ENV] = json.dumps(settings.to_dict())
    return {**backend_kwargs, "worker_extension_cls": WORKER_EXTENSION}


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    if not trace_path.is_file():
        raise RuntimeError("magcache_qwen worker telemetry missing; refusing silent fallback")
    telemetry = json.loads(trace_path.read_text(encoding="utf-8"))
    if telemetry.get("status") != "passed":
        raise RuntimeError("magcache_qwen worker did not complete successfully")
    return telemetry


def summarize_forwards(forwards: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-branch counts of computed and reused (skipped) transformer forwards."""
    out: dict[str, Any] = {"forwards": len(forwards),
                           "computed": sum(1 for f in forwards if f["computed"])}
    for branch in BRANCHES:
        rows = [f for f in forwards if f["branch"] == branch]
        out[branch] = {
            "forwards": len(rows),
            "computed": sum(1 for f in rows if f["computed"]),
            "skipped_steps": [f["step"] for f in rows if not f["computed"]],
        }
    return out


class _Recorder:
    """Per-request trace of transformer forwards, filled by the pipeline wrappers."""

    def __init__(self, record_residuals: bool) -> None:
        self.record_residuals = record_residuals
        self.reset()

    def reset(self) -> None:
        self.forwards: list[dict[str, Any]] = []
        self.step = 0
        self.branch_index = 0
        self.branch = BRANCHES[0]
        self.head_input = None
        self.residual = None
        self.previous: dict[str, Any] = {}

    def residual_stats(self, branch: str, residual) -> dict[str, float]:
        """Magnitude ratio, its spread and cosine distance against the previous
        residual of the same branch (official calibration) and of the previous
        forward of either branch (what a shared state compares against)."""
        import torch.nn.functional as F

        residual = residual.float()
        norm = residual.norm(dim=-1)
        stats: dict[str, float] = {"norm_mean": float(norm.mean())}
        last = self.previous.get("last")
        for key, prev in (("branch", self.previous.get(branch)), ("shared", last)):
            if prev is None:
                continue
            ratio = norm / (prev["norm"] + 1e-8)
            stats[f"{key}_ratio"] = float(ratio.mean())
            stats[f"{key}_ratio_std"] = float(ratio.std())
            stats[f"{key}_cos_dis"] = float(
                (1 - F.cosine_similarity(residual, prev["residual"], dim=-1, eps=1e-8)).mean())
        entry = {"norm": norm, "residual": residual}
        self.previous[branch] = entry
        self.previous["last"] = entry
        return stats


def _head_hook(transformer):
    registry = getattr(transformer.transformer_blocks[0], "_hook_registry", None)
    hook = None if registry is None else registry.get_hook(_HEAD_HOOK)
    if hook is None:
        raise RuntimeError("MagCache head hook not found on transformer_blocks.0")
    return hook


def attach(pipeline: Any, magcache_config: Any, settings: MagCacheQwenSettings) -> None:
    """Wrap the pipeline so each transformer forward runs in its branch's context.

    predict_noise_maybe_with_cfg calls predict_noise for the positive branch first
    and, with sequential CFG, for the negative branch second; the call index within
    one predict_noise_maybe_with_cfg therefore identifies the branch. The wrappers
    are instance attributes, so the class and other pipelines stay untouched.
    """
    import torch

    originals = pipeline.__dict__.get("_magcache_qwen_originals")
    if originals is None:
        originals = {name: getattr(pipeline, name)
                     for name in ("forward", "predict_noise_maybe_with_cfg", "predict_noise")}
        pipeline._magcache_qwen_originals = originals
    head = _head_hook(pipeline.transformer)
    state_manager = head.state_manager
    configs = {"cond": magcache_config, "uncond": magcache_config}
    if settings.uncond_mag_ratios is not None:
        configs["uncond"] = dataclasses.replace(
            magcache_config, mag_ratios=torch.tensor(settings.uncond_mag_ratios))
    recorder = _Recorder(settings.record_residuals)
    pipeline._magcache_qwen_recorder = recorder
    per_branch = settings.branch_state == "per_branch"

    def predict_noise_maybe_with_cfg(*args, **kwargs):
        recorder.branch_index = 0
        result = originals["predict_noise_maybe_with_cfg"](*args, **kwargs)
        recorder.step += 1
        return result

    def predict_noise(*args, **kwargs):
        branch = BRANCHES[min(recorder.branch_index, 1)]
        recorder.branch_index += 1
        recorder.branch = branch
        if per_branch:
            state_manager.set_context(branch)
            head.config = configs[branch]
        state = state_manager.get_state() if state_manager._current_context else None
        cache_step = None if state is None else state.step_index
        result = originals["predict_noise"](*args, **kwargs)
        state = state_manager.get_state()
        entry = {"step": recorder.step, "branch": branch, "cache_step": cache_step,
                 "computed": bool(state.should_compute)}
        if recorder.residual is not None:
            entry["residual"], recorder.residual = recorder.residual, None
        recorder.forwards.append(entry)
        return result

    def forward(req, *args, **kwargs):
        recorder.reset()
        result = originals["forward"](req, *args, **kwargs)
        extra_args = getattr(req.sampling_params, "extra_args", None) or {}
        trace_path = extra_args.get(TRACE_ARG)
        if trace_path:
            telemetry = {"status": "passed", "settings": settings.to_dict(),
                         "summary": summarize_forwards(recorder.forwards), "forwards": recorder.forwards}
            Path(trace_path).write_text(json.dumps(telemetry), encoding="utf-8")
        return result

    pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    pipeline.predict_noise = predict_noise
    pipeline.forward = forward
    if settings.record_residuals and not getattr(pipeline, "_magcache_qwen_hooked", False):
        _register_residual_hooks(pipeline)


def _register_residual_hooks(pipeline: Any) -> None:
    """Measure the stack residual (last block image output minus first block image
    input) on every computed forward. Only used while calibrating, when no forward
    is skipped."""
    blocks = pipeline.transformer.transformer_blocks

    def head_pre_hook(module, args, kwargs):
        pipeline._magcache_qwen_recorder.head_input = kwargs["hidden_states"]

    def tail_hook(module, args, kwargs, output):
        recorder = pipeline._magcache_qwen_recorder
        if recorder.head_input is None:
            return
        recorder.residual = recorder.residual_stats(recorder.branch, output[1] - recorder.head_input)
        recorder.head_input = None

    blocks[0].register_forward_pre_hook(head_pre_hook, with_kwargs=True)
    blocks[-1].register_forward_hook(tail_hook, with_kwargs=True)
    pipeline._magcache_qwen_hooked = True


def install(settings: MagCacheQwenSettings) -> None:
    """Patch MagCacheBackend.enable in this (worker) process to attach after it."""
    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend

    original = getattr(MagCacheBackend.enable, "_magcache_qwen_original", MagCacheBackend.enable)

    def enable(self, pipeline):
        original(self, pipeline)
        attach(pipeline, self._magcache_config, settings)

    enable._magcache_qwen_original = original
    MagCacheBackend.enable = enable


def install_from_env(environ: dict[str, str] | None = None) -> MagCacheQwenSettings | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    settings = MagCacheQwenSettings.from_dict(json.loads(raw))
    if settings.enabled:
        install(settings)
    return settings
