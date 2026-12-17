"""MagCache on FLUX.2-klein-base-9B (vLLM-Omni 0.26): image-token residual and one cache state per guidance branch.

Two defects of the runtime's MagCache make it return noise on this model:

1. Residual. The hooks put the head on ``transformer_blocks.0`` (input: the image tokens, ``[B, I, D]``) and the
   tail on ``single_transformer_blocks.23`` (output: text + image tokens, ``[B, T + I, D]``, because the model
   puts the text tokens in front of the image tokens before the single-stream blocks).
   ``Flux2MagCacheStrategy.compute_residual`` returns the whole tail output when the shapes differ, and
   ``apply_residual`` returns the hidden states unchanged when the shapes differ. A skipped call therefore
   adds nothing: every block passes its input through, and the transformer output is
   ``proj_out(norm_out(x_embedder(latents)))`` -- no attention, no text. Nothing is logged.
2. Shared state. One ``MagCacheState`` (context "magcache") serves both guidance branches: the step counter
   advances per transformer call, the error accumulator mixes the branches, and a skipped call reuses the
   residual of the other branch (EXPERIMENTS.md E-P05 on Qwen-Image-Edit-2511).

This module fixes both from the benchmark side, without editing site-packages. In the diffusion worker
(``magcache_branch_worker``, loaded as ``worker_extension_cls``) it patches ``MagCacheBackend.enable`` to

* register a ``Flux2MagCacheStrategy`` subclass for ``Flux2Transformer2DModel`` whose residual is the tail
  output's last ``I`` tokens (the image tokens) minus the head input, and whose ``apply_residual`` raises on a
  shape mismatch instead of passing the input through (``image_residual=False`` keeps the shipped functions and
  only records shapes);
* wrap ``predict_noise_maybe_with_cfg`` / ``predict_noise`` so each call runs in its branch's StateManager
  context ("cond" first, "uncond" second) with the head hook reading that branch's ratio curve
  (``branch_state="shared"`` leaves the shipped single context);
* write per-request telemetry (computed or skipped per call and branch, whether a residual was applied,
  calibration ratios) to the path in ``sampling_params.extra_args``.

The skip decision itself stays the runtime's head hook. It depends only on the ratio curve, the threshold,
``max_skip_steps`` and the retention window, so ``simulate`` reproduces it for choosing thresholds.

The section lives in ``backend_kwargs.magcache_branch`` and counts as a per-step controller.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SECTION = "magcache_branch"
SETTINGS_ENV = "FLUX_MAGCACHE_BRANCH_CONFIG"
TRACE_ARG = "magcache_branch_trace_path"
WORKER_EXTENSION = "editpace.flux2.backends.magcache_branch_worker.MagCacheBranchWorkerExtension"
TRANSFORMER = "Flux2Transformer2DModel"
BRANCHES = ("cond", "uncond")
BRANCH_STATES = ("per_branch", "shared")
# backend_kwargs keys that change which transformer calls run (contracts: at most one per config)
CONTROLLER_KEYS = ("cache_scope", SECTION)
_HEAD_HOOK = "mag_cache_leader_block_hook"
_FIELDS = {"branch_state", "image_residual", "uncond_mag_ratios"}


@dataclass(frozen=True)
class MagCacheBranchSettings:
    branch_state: str = "per_branch"
    # True: residual on the image tokens (the fix); False: the shipped Flux2MagCacheStrategy functions.
    image_residual: bool = True
    # Ratio curve of the unconditional branch; the conditional one is cache_config.mag_ratios. None: reuse it.
    uncond_mag_ratios: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        if self.uncond_mag_ratios is not None:
            out["uncond_mag_ratios"] = list(self.uncond_mag_ratios)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MagCacheBranchSettings:
        ratios = data.get("uncond_mag_ratios")
        return cls(branch_state=data.get("branch_state", "per_branch"),
                   image_residual=bool(data.get("image_residual", True)),
                   uncond_mag_ratios=None if ratios is None else tuple(float(r) for r in ratios))


def validate(config: dict[str, Any]) -> MagCacheBranchSettings:
    """Check ``backend_kwargs.magcache_branch`` against the MagCache cache_config it modifies.

    per_branch counts denoising steps per branch: cache_config.num_inference_steps equals the sampling steps and
    each ratio curve has one entry per step. shared keeps the runtime's per-call counter (any length).
    """
    kwargs = config["backend_kwargs"]
    section = kwargs[SECTION]
    if not isinstance(section, dict):
        raise ValueError(f"backend_kwargs.{SECTION} must be an object")
    unknown = set(section) - _FIELDS
    if unknown:
        raise ValueError(f"Unknown {SECTION} fields: {sorted(unknown)}")
    settings = MagCacheBranchSettings.from_dict(section)
    if settings.branch_state not in BRANCH_STATES:
        raise ValueError(f"{SECTION}.branch_state must be one of {BRANCH_STATES}")
    if config.get("backend") != "vllm_omni" or config.get("experiment_track") != "base":
        raise ValueError(f"{SECTION} patches vLLM-Omni's MagCache on the base track (vllm_omni backend)")
    if config["sampling_params"].get("guidance_scale", 1.0) <= 1.0:
        raise ValueError(f"{SECTION} needs both guidance branches (guidance_scale > 1)")
    if kwargs.get("cache_backend") != "mag_cache":
        raise ValueError(f"{SECTION} requires backend_kwargs.cache_backend='mag_cache'")
    if kwargs.get("num_gpus", 1) != 1 or kwargs.get("cfg_parallel_size", 1) != 1:
        raise ValueError(f"{SECTION} runs both branches in sequence on one GPU")
    if kwargs.get("worker_extension_cls"):
        raise ValueError(f"{SECTION} loads worker_extension_cls, which the config already sets")
    cache = kwargs.get("cache_config") or {}
    steps = config["sampling_params"]["num_inference_steps"]
    calibrate = bool(cache.get("mag_calibrate", False))
    if settings.branch_state == "per_branch":
        if cache.get("num_inference_steps") != steps:
            raise ValueError("per_branch counts steps per branch: cache_config.num_inference_steps must equal "
                             "sampling_params.num_inference_steps")
        curves = {"mag_ratios": None if calibrate else cache.get("mag_ratios"),
                  "uncond_mag_ratios": settings.uncond_mag_ratios}
        for name, ratios in curves.items():
            if ratios is not None and len(ratios) != steps:
                raise ValueError(f"{name} must have one entry per step ({steps}), got {len(ratios)}")
    elif settings.uncond_mag_ratios is not None:
        raise ValueError("uncond_mag_ratios only applies to branch_state='per_branch'")
    return settings


def activate(settings: MagCacheBranchSettings, omni_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export the settings for the diffusion worker and return Omni kwargs that load the patch."""
    environ = os.environ if environ is None else environ
    environ[SETTINGS_ENV] = json.dumps(settings.to_dict())
    return {**omni_kwargs, "worker_extension_cls": WORKER_EXTENSION}


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    if not trace_path.is_file():
        raise RuntimeError(f"{SECTION} worker telemetry missing; refusing silent fallback")
    telemetry = json.loads(trace_path.read_text(encoding="utf-8"))
    if telemetry.get("status") != "passed":
        raise RuntimeError(f"{SECTION} worker did not complete successfully")
    return telemetry


def summarize_forwards(forwards: list[dict[str, Any]]) -> dict[str, Any]:
    """Counted (not inferred) transformer calls per image: computed, skipped, per branch."""
    computed = sum(1 for f in forwards if f["computed"])
    out: dict[str, Any] = {
        "forwards": len(forwards), "computed": computed, "skipped": len(forwards) - computed,
        # skipped calls on which no residual was added (the shipped strategy's silent pass-through)
        "skipped_without_residual": sum(1 for f in forwards if not f["computed"]
                                        and not f.get("residual_applied", False)),
    }
    for branch in BRANCHES:
        rows = [f for f in forwards if f["branch"] == branch]
        out[branch] = {"forwards": len(rows), "computed": sum(1 for f in rows if f["computed"]),
                       "skipped_steps": [f["step"] for f in rows if not f["computed"]]}
    return out


def simulate(ratios: list[float], threshold: float, max_skip: int, retention_ratio: float, steps: int) -> list[bool]:
    """The runtime head hook's decision per call of one state (True = computed), from its ratio curve alone."""
    retention = int(retention_ratio * steps + 0.5)
    computed: list[bool] = []
    acc_ratio, acc_err, acc_steps, has_residual = 1.0, 0.0, 0, False
    for step in range(steps):
        compute = True
        if step >= retention:
            acc_ratio *= ratios[step] if step < len(ratios) else 1.0
            acc_steps += 1
            acc_err += abs(1.0 - acc_ratio)
            if has_residual and acc_err <= threshold and acc_steps <= max_skip:
                compute = False
            else:
                acc_ratio, acc_steps, acc_err = 1.0, 0, 0.0
        computed.append(compute)
        has_residual = has_residual or compute
    return computed


# ----------------------------------------------------------------------------------------- residual (torch)
def image_residual(tail_output, head_input):
    """Residual of the block stack on the image tokens: the tail output ends with them (text tokens first)."""
    if tail_output.ndim != 3 or head_input.ndim != 3 or tail_output.shape[0] != head_input.shape[0] \
            or tail_output.shape[2] != head_input.shape[2] or tail_output.shape[1] < head_input.shape[1]:
        raise RuntimeError(f"MagCache residual: tail output shape {tuple(tail_output.shape)} does not end with "
                           f"the head input's image tokens {tuple(head_input.shape)}")
    return tail_output[:, tail_output.shape[1] - head_input.shape[1]:] - head_input


def apply_image_residual(hidden_states, residual):
    if residual.shape != hidden_states.shape:
        raise RuntimeError(f"MagCache residual shape {tuple(residual.shape)} does not match the hidden states "
                           f"{tuple(hidden_states.shape)}; refusing to skip the call without it")
    return hidden_states + residual


class _Recorder:
    """Per-request trace of transformer calls, filled by the pipeline wrappers and the strategy."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.forwards: list[dict[str, Any]] = []
        self.step = 0
        self.branch_index = 0
        self.branch = BRANCHES[0]
        self.current: dict[str, Any] = {}
        self.shapes: dict[str, list[int]] = {}


def make_strategy(fix: bool, recorder_ref: dict[str, Any]):
    """A Flux2MagCacheStrategy that records what it does; with the fix it works on the image tokens."""
    from vllm_omni.diffusion.cache.magcache.strategy import Flux2MagCacheStrategy

    class TracedFlux2MagCacheStrategy(Flux2MagCacheStrategy):
        image_residual_fix = fix

        def _recorder(self) -> _Recorder | None:
            return recorder_ref.get("recorder")

        def compute_residual(self, output, head_input):
            recorder = self._recorder()
            if recorder is not None and not recorder.shapes and not isinstance(output, tuple):
                recorder.shapes = {"head_input": list(head_input.shape), "tail_output": list(output.shape)}
            if self.image_residual_fix and not isinstance(output, tuple) and not isinstance(head_input, tuple):
                residual = image_residual(output, head_input)
            else:
                residual = super().compute_residual(output, head_input)
            if recorder is not None and "residual" not in recorder.shapes and not isinstance(residual, tuple):
                recorder.shapes["residual"] = list(residual.shape)
            return residual

        def apply_residual(self, hidden_states, residual):
            recorder = self._recorder()
            if self.image_residual_fix and not isinstance(residual, tuple):
                output = apply_image_residual(hidden_states, residual)
                applied = True
            else:
                output = super().apply_residual(hidden_states, residual)
                applied = output is not hidden_states
            if recorder is not None:
                recorder.current["residual_applied"] = applied
            return output

        def compute_calibration_metrics(self, current_residual, previous_residual):
            ratio, std, cos_dis = super().compute_calibration_metrics(current_residual, previous_residual)
            recorder = self._recorder()
            if recorder is not None:
                recorder.current.update({"ratio": float(ratio), "ratio_std": float(std), "cos_dis": float(cos_dis)})
            return ratio, std, cos_dis

    return TracedFlux2MagCacheStrategy()


def _head_hook(transformer):
    registry = getattr(transformer.transformer_blocks[0], "_hook_registry", None)
    hook = None if registry is None else registry.get_hook(_HEAD_HOOK)
    if hook is None:
        raise RuntimeError("MagCache head hook not found on transformer_blocks.0")
    return hook


def attach(pipeline: Any, magcache_config: Any, settings: MagCacheBranchSettings, strategy: Any,
           recorder_ref: dict[str, Any]) -> None:
    """Wrap the pipeline so each transformer call runs in its branch's state and is traced.

    predict_noise_maybe_with_cfg calls predict_noise for the positive branch first and, with sequential
    guidance, for the negative branch second, so the call index within it identifies the branch. The
    wrappers are instance attributes; the class and other pipelines stay untouched.
    """
    import torch

    head = _head_hook(pipeline.transformer)
    if head._strategy is not strategy:
        raise RuntimeError(f"MagCache hooks did not pick up the {SECTION} strategy")
    originals = pipeline.__dict__.get("_magcache_branch_originals")
    if originals is None:
        originals = {name: getattr(pipeline, name)
                     for name in ("forward", "predict_noise_maybe_with_cfg", "predict_noise")}
        pipeline._magcache_branch_originals = originals
    state_manager = head.state_manager
    configs = {"cond": magcache_config, "uncond": magcache_config}
    if settings.uncond_mag_ratios is not None:
        configs["uncond"] = dataclasses.replace(magcache_config, mag_ratios=torch.tensor(settings.uncond_mag_ratios))
    recorder = _Recorder()
    recorder_ref["recorder"] = recorder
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
        cache_step = 0 if state is None else state.step_index
        recorder.current = {}
        result = originals["predict_noise"](*args, **kwargs)
        state = state_manager.get_state()
        recorder.forwards.append({"step": recorder.step, "branch": branch, "cache_step": cache_step,
                                  "computed": bool(state.should_compute), **recorder.current})
        return result

    def forward(req, *args, **kwargs):
        recorder.reset()
        result = originals["forward"](req, *args, **kwargs)
        extra_args = getattr(req.sampling_params, "extra_args", None) or {}
        trace_path = extra_args.get(TRACE_ARG)
        if trace_path:
            telemetry = {"status": "passed", "settings": settings.to_dict(),
                         "cache_config": {"threshold": magcache_config.threshold,
                                          "max_skip_steps": magcache_config.max_skip_steps,
                                          "retention_ratio": magcache_config.retention_ratio,
                                          "num_inference_steps": magcache_config.num_inference_steps,
                                          "mag_calibrate": magcache_config.mag_calibrate},
                         "strategy": type(head._strategy).__name__, "residual_shapes": recorder.shapes,
                         "summary": summarize_forwards(recorder.forwards), "forwards": recorder.forwards}
            Path(trace_path).write_text(json.dumps(telemetry), encoding="utf-8")
        return result

    pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    pipeline.predict_noise = predict_noise
    pipeline.forward = forward


def install(settings: MagCacheBranchSettings) -> None:
    """Patch MagCacheBackend.enable in this (worker) process: register the strategy, enable, attach."""
    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.cache.magcache.strategy import MagCacheStrategyRegistry

    original = getattr(MagCacheBackend.enable, "_magcache_branch_original", MagCacheBackend.enable)
    recorder_ref: dict[str, Any] = {}
    strategy = make_strategy(settings.image_residual, recorder_ref)

    def enable(self, pipeline):
        if type(pipeline.transformer).__name__ != TRANSFORMER:
            raise RuntimeError(f"{SECTION} expects {TRANSFORMER}, got {type(pipeline.transformer).__name__}")
        MagCacheStrategyRegistry.register(TRANSFORMER, strategy)
        original(self, pipeline)
        attach(pipeline, self._magcache_config, settings, strategy, recorder_ref)

    enable._magcache_branch_original = original
    MagCacheBackend.enable = enable


def install_from_env(environ: dict[str, str] | None = None) -> MagCacheBranchSettings | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    settings = MagCacheBranchSettings.from_dict(json.loads(raw))
    install(settings)
    return settings
