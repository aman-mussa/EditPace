"""Guidance truncation (the negative branch only in uncond_ranges) for Qwen-Image-Edit-2511 on vLLM-Omni 0.26.

On Diffusers, cfg_schedule.CfgController answers the uncond transformer call of a step outside
``uncond_ranges`` with the cond output, so the pipeline's combine ``u + w (c - u)`` and its rescale to
``||c||`` hand the scheduler exactly the cond prediction ``c``. vLLM-Omni's denoising loop
(QwenImageCFGParallelMixin.diffuse) calls, per schedule index j,

    noise_pred = self.predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs,
                                                   negative_kwargs, cfg_normalize, output_slice)

and with ``do_true_cfg=False`` that method runs the positive branch only and returns its prediction sliced
to the noise latents (cfg_parallel.py:155-160), which is the same ``c``. So this module wraps
``predict_noise_maybe_with_cfg`` on each pipeline instance and passes ``do_true_cfg=False`` at steps
outside the ranges; every other argument goes through unchanged. ``scheduler_step_maybe_with_cfg`` is not
wrapped: it ignores do_true_cfg (cfg_parallel.py:568-574). The step index is counted per request and reset
in a wrapped ``forward``.

Wiring is ReAL's, through the scaffolding in omni_patch: the backend validates the "guidance_omni"
section, activate() exports it in QWEN_GUIDANCE_OMNI_CONFIG and loads the same worker extension
(omni_patch.WORKER_EXTENSION), whose import calls install_from_env() of both modules. Rank 0 writes
per-request telemetry to the path in sampling extra_args, and the backend checks it against the config
and the GPU count.

With ReAL on the same pipeline these wrappers sit outside ReAL's (real_omni_worker installs ReAL
first), so the step count here is the grid index, also at indices ReAL skips; uncond_indices then
lists guided grid indices, and the backend derives from both traces where the negative branch ran.

With TeaCache (backend_kwargs.cache_backend "tea_cache", one GPU; settings flag ``teacache_branch``) the
TeaCache state must follow the branch. vLLM-Omni's TeaCache hook
picks the state per transformer call: "teacache_positive" unless ``transformer.do_true_cfg`` is set, and
then on one GPU by the parity of its call counter (cache/teacache/hook.py:125-138, counter :184). The
pipeline sets that flag once per request (models/qwen_image/cfg_parallel.py:70), so after the cut, with one
call per step, the conditional calls would alternate between the two states. With the flag the wrapper sets
``pipeline.transformer.do_true_cfg`` to each step's own mode before the call: from the cut every call uses
the positive state; before it the flag is set and the parity matches the branches as long as an even number
of conditional-only steps precede every guided step (the backend refuses other ranges). No other code reads
that attribute. A ``predict_noise`` wrapper records every call: step, branch (the call order in the step:
cond first), the TeaCache state it used, and whether it computed (the state's previous_residual was
replaced, hook.py:177) or reused; summarize refuses the request unless each branch used its own state.

With cache-dit (cache_backend "cache_dit", incl. its TaylorSeer mode; one GPU; settings flag ``cachedit_branch``) the
same holds for cache-dit's state. vLLM-Omni enables cache-dit on the 2511 transformer through
cache-dit's built-in QwenImage adapter (cache_dit 1.3.0 caching/block_adapters/adapters.py:277-285,
has_separate_cfg=True), so its one cache context runs with ``cache_config.enable_separate_cfg`` True
(cache_adapters/cache_adapter.py:138-160). In that mode cache-dit tells the branches apart by the parity of its
transformer-call counter (cache_contexts/cache_context.py:300-307: the CFG state on odd calls, cfg_compute_first False)
and counts a denoising step only at the non-CFG calls (mark_step_begin, 143-163); the two states keep their own
buffers, cached steps, continuous-cache counters and TaylorSeer calibrators (cache_context.py:87-96, 244-271;
cache_manager.py:632-811, 861-960). After the cut, with one call per step, every other conditional call would land in
the CFG state and cache-dit would count half the steps. With the flag a ``predict_noise`` wrapper sets
``enable_separate_cfg`` to the step's own mode for the call and back to True after it: a conditional-only call is then
one step of a single stream in the non-CFG state, which is the conditional branch's state at guided steps, and the CFG
state is not touched; at guided steps the native mode and the same parity condition as for TeaCache apply. Every
reader of the mode reads that attribute (cache_context.py:80-96, 149, 188, 301; cache_manager.py:519-522, 563-570).
The flag is native outside the call, so the context a refresh rebuilds from its config (cache_manager.py:140-163,
cache_adapter.py:702-754) is native; the wrapper refuses a call during which cache-dit replaced its context. It records
every call: step, branch, cache-dit's state and step (``get_current_step``), and whether it computed (the step is not
the last of that state's cached steps, cache_context.py:244-271); summarize refuses the request unless each branch used
its own state and every call was counted at its own step.

The CFG cache (settings field ``cfg_cache_end`` E, one GPU; only with ``uncond_ranges`` [[0, k]] and k <= E <= N) runs
both branches at steps 0..k-1, the positive branch alone at k..E-1 with the guidance difference D of step k-1, and
plain conditional-only steps from E on. At a guided step the pipeline's predict_noise_maybe_with_cfg slices both
branches and calls ``self.combine_cfg_noise(p, n, w, cfg_normalize)`` (cfg_parallel.py:139-154): ``n + w (p - n)``,
rescaled per token to ||p|| by ``self.cfg_normalize_function(p, comb)`` when cfg_normalize is set (162-176, 218-220;
the edit pipeline passes True). The patch wraps that combine on the instance: it keeps D = p - n (the same tensor op as
the pipeline's own) and its step, then calls the original unchanged, so guided steps stay the pipeline's bit for bit
and E == k is the truncation alone. A cached step calls the original with do_true_cfg=False for c and returns
``c + (w - 1) D``, the pipeline's combine when D is the step's own, through the pipeline's own cfg_normalize_function;
hook.uncond stays False, so the cache-dit and TeaCache handling treat it as conditional-only. The result must keep c's
dtype (bf16) and shape: a float32 prediction would turn the latents float32. A cached step without a D (a combine that
bypasses combine_cfg_noise) or with a tuple prediction is refused; D is cleared per request. In this mode the negative
branch runs only at steps 0..k-1, in cache-dit's warm-up for k <= 4, so its cache-dit state never caches and TaylorSeer
never extrapolates it over unevenly spaced calls; summarize still refuses a negative-branch call cache-dit
cached when the plan has a cached step (k < E). With k == E (the identity) no step uses D, so the negative branch's
calls are the truncation's own, also those cache-dit caches past its warm-up, and they are accepted. The trace records
each step's mode (cfg / cached / cond) and the step its D came from; summarize refuses modes that differ from
cfg_cache_plan and a D that is not the last cfg step's. With QWEN_GUIDANCE_OMNI_CHECK_MATH=1 (read in
the worker at attach, no part of the config; ``.item()`` syncs the GPU, so never in a timed run) each cfg step also
records the relative difference between the cached formula with its own D and the pipeline's output. On vLLM-Omni's
own class the patch installs only if the mixin's combine and normalisation have the pinned sources and the pipeline
uses them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from ..cfg_schedule import CfgSchedule
from . import omni_patch
from .magcache_qwen import BRANCHES, summarize_forwards
from .sections import SectionSpec, Tag, partial

SECTION = "guidance_omni"
FIELDS = frozenset({"uncond_ranges", "cfg_cache_end"})  # what _parse accepts (uncond_ranges required)
CFG_CACHE_END = "cfg_cache_end"
SETTINGS_ENV = "QWEN_GUIDANCE_OMNI_CONFIG"
SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV,
                   tags=(Tag("guidance", "guidance_omni.uncond_ranges", test=partial(SECTION, "uncond_ranges")),))
TRACE_ARG = "guidance_omni_trace_path"
_MARKER = "_guidance_omni_original"
_WRAPPED = ("forward", "predict_noise_maybe_with_cfg")
# With TeaCache: the settings flag, the cache backend it goes with, TeaCacheHook._HOOK_NAME (cache/teacache/hook.py:52)
# and the state each branch must use (hook.py:136; cond is the positive branch)
TEACACHE_BRANCH = "teacache_branch"
TEACACHE = "tea_cache"
_TEACACHE_HOOK = "teacache"
TEACACHE_STATES = {"cond": "teacache_positive", "uncond": "teacache_negative"}
# With cache-dit: the settings flag, the cache backend, and the state each branch must use: is_separate_cfg_step()
# False ("non_cfg") for the conditional branch, which runs first, True ("cfg") for the negative one
CACHEDIT_BRANCH = "cachedit_branch"
CACHEDIT = "cache_dit"
CACHEDIT_STATES = {"cond": "non_cfg", "uncond": "cfg"}
# The caches whose state the patch keeps on the branch (one GPU), with their settings flag
BRANCH_CACHES = {TEACACHE: TEACACHE_BRANCH, CACHEDIT: CACHEDIT_BRANCH}
# The CFG cache's env-gated math check: read by the worker only, no part of the config or its hash
CHECK_MATH_ENV = "QWEN_GUIDANCE_OMNI_CHECK_MATH"
# "module:qualname" -> sha256 of inspect.getsource (ref_reuse_omni_block.source_hash): the combine the CFG cache wraps
# and the normalisation its cached steps call, computed from vLLM-Omni 0.26.0
_CFG_MIXIN = "vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin"
CFG_CACHE_SOURCE_HASHES: dict[str, str] = {
    f"{_CFG_MIXIN}.combine_cfg_noise": "2ccf70e604e55897dac96223220deb87b435e7ea4b7c141a9afb64b21710632f",
    f"{_CFG_MIXIN}.cfg_normalize_function": "b5588fb59cc192b18069bc0c433de3686c859ed4a9ff8870a1226570c1c44e08",
}


def _parse(raw: Any, num_steps: int) -> CfgSchedule:
    """CfgSchedule.from_config restricted to uncond_ranges (no noedit, adaptive stop or diagnostics here); the
    optional cfg_cache_end is checked by _check_cfg_cache_end."""
    if not isinstance(raw, dict) or "uncond_ranges" not in raw or not set(raw) <= FIELDS:
        keys = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"{SECTION} accepts only uncond_ranges and cfg_cache_end (uncond_ranges required), got {keys}")
    if raw["uncond_ranges"] is None:
        raise ValueError(f"{SECTION}.uncond_ranges must be a list of [start, end) step ranges")
    return CfgSchedule.from_config({"uncond_ranges": raw["uncond_ranges"]}, num_steps)


def _check_cfg_cache_end(end: Any, schedule: CfgSchedule, num_steps: int) -> int:
    """cfg_cache_end E, accepted only with uncond_ranges [[0, k]] and k <= E <= num_steps (the contiguous mode)."""
    if isinstance(end, bool) or not isinstance(end, int):
        raise ValueError(f"{SECTION}.{CFG_CACHE_END} must be an integer step index, got {end!r}")
    ranges = schedule.uncond_ranges
    if ranges is None or len(ranges) != 1 or ranges[0][0] != 0:
        shown = None if ranges is None else [list(r) for r in ranges]
        raise ValueError(f"{SECTION}.{CFG_CACHE_END} needs uncond_ranges [[0, k]] (one range from step 0), got {shown}")
    k = ranges[0][1]
    if end < k:
        raise ValueError(f"{SECTION}.{CFG_CACHE_END} {end} is before the end {k} of uncond_ranges")
    if end > num_steps:
        raise ValueError(f"{SECTION}.{CFG_CACHE_END} {end} is past num_inference_steps {num_steps}")
    return end


def validate_cfg_cache(config: dict[str, Any], schedule: CfgSchedule) -> int | None:
    """The section's cfg_cache_end (None without the field), checked against schedule (validate's) and the steps."""
    section = config[SECTION]
    if CFG_CACHE_END not in section:
        return None
    return _check_cfg_cache_end(section[CFG_CACHE_END], schedule, config["sampling_params"]["num_inference_steps"])


def cfg_cache_plan(schedule: CfgSchedule, cfg_cache_end: int | None, num_steps: int) -> list[str]:
    """Each step's mode: "cfg" (both branches), "cached" (the positive branch with the last D) or "cond"."""
    end = 0 if cfg_cache_end is None else cfg_cache_end
    return ["cfg" if schedule.mode(step, False) == "cfg" else "cached" if step < end else "cond"
            for step in range(num_steps)]


def branch_cache(teacache_branch: bool = False, cache_branch: str | None = None) -> str | None:
    """The cache whose state the patch keeps on the branch: cache_branch (a key of BRANCH_CACHES), or TeaCache for the
    older teacache_branch flag; None without one."""
    if cache_branch is not None and cache_branch not in BRANCH_CACHES:
        raise ValueError(f"{SECTION}: cache_branch must be one of {sorted(BRANCH_CACHES)}, got {cache_branch!r}")
    if teacache_branch and cache_branch not in (None, TEACACHE):
        raise ValueError(f"{SECTION}: teacache_branch with cache_branch={cache_branch!r}")
    return TEACACHE if teacache_branch else cache_branch


def settings(schedule: CfgSchedule, teacache_branch: bool = False, cache_branch: str | None = None,
             cfg_cache_end: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"uncond_ranges": [list(r) for r in schedule.uncond_ranges]}
    cache = branch_cache(teacache_branch, cache_branch)
    if cache is not None:
        out[BRANCH_CACHES[cache]] = True
    if cfg_cache_end is not None:
        out[CFG_CACHE_END] = cfg_cache_end
    return out


def validate(config: dict[str, Any]) -> CfgSchedule:
    sampling = config["sampling_params"]
    if not float(sampling.get("true_cfg_scale", 1.0)) > 1:
        raise ValueError(f"{SECTION} needs true CFG (sampling_params.true_cfg_scale > 1)")
    return _parse(config[SECTION], sampling["num_inference_steps"])


def activate(schedule: CfgSchedule, backend_kwargs: dict[str, Any], environ: dict[str, str] | None = None,
             teacache_branch: bool = False, cache_branch: str | None = None,
             cfg_cache_end: int | None = None) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    payload = settings(schedule, teacache_branch, cache_branch, cfg_cache_end)
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, payload, backend_kwargs, environ)


class GuidanceOmniHook:
    """Per-request state of one patched pipeline instance (one rank)."""

    def __init__(self, schedule: CfgSchedule, teacache_branch: bool = False, cache_branch: str | None = None,
                 cfg_cache_end: int | None = None) -> None:
        self.schedule = schedule
        self.cache_branch = branch_cache(teacache_branch, cache_branch)
        self.cfg_cache_end = cfg_cache_end
        self.reset()

    @property
    def teacache_branch(self) -> bool:
        return self.cache_branch == TEACACHE

    def reset(self) -> None:
        self.step = 0
        self.uncond_indices: list[int] = []
        self.world_size = omni_patch.distributed()[1]
        self.teacache = None  # the transformer's TeaCache hook, looked up at the request's first call
        self.branch_index = 0
        self.uncond = False  # the current step's mode: the negative branch runs at this step
        self.teacache_calls: list[dict[str, Any]] = []
        self.cachedit_calls: list[dict[str, Any]] = []
        self.delta = None  # the CFG cache's D = p - n of the last step that combined both branches, and that step
        self.delta_step: int | None = None
        self.cfg_cache: list[dict[str, Any]] = []

    def report(self) -> dict[str, Any]:
        out = {"steps_total": self.step, "uncond_forwards": len(self.uncond_indices),
               "cond_only_steps": self.step - len(self.uncond_indices), "uncond_indices": list(self.uncond_indices),
               "world_size": self.world_size}
        if self.cache_branch == TEACACHE:
            out["teacache_calls"] = list(self.teacache_calls)
        elif self.cache_branch == CACHEDIT:
            out["cachedit_calls"] = list(self.cachedit_calls)
        if self.cfg_cache_end is not None:
            out["cfg_cache"] = [dict(record) for record in self.cfg_cache]
        return out


def cached_combine(pipeline: Any, cond: Any, delta: Any, true_cfg_scale: float, cfg_normalize: bool) -> Any:
    """A cached step's prediction: c + (w - 1) D, normalised by the pipeline's own cfg_normalize_function, in c's
    dtype and shape (refused otherwise)."""
    if isinstance(cond, tuple):
        raise RuntimeError(f"{SECTION}: the CFG cache takes one prediction tensor per branch, "
                           f"got a tuple of {len(cond)}")
    if delta.shape != cond.shape:
        raise RuntimeError(f"{SECTION}: D of shape {tuple(delta.shape)} does not fit the cached step's conditional "
                           f"prediction of shape {tuple(cond.shape)}")
    comb = cond + (true_cfg_scale - 1) * delta
    if cfg_normalize:
        comb = pipeline.cfg_normalize_function(cond, comb)  # the pipeline's own (cfg_parallel.py:162-176)
    if comb.dtype != cond.dtype or comb.shape != cond.shape:
        raise RuntimeError(f"{SECTION}: the cached-step prediction has dtype {comb.dtype} / shape {tuple(comb.shape)}, "
                           f"the conditional prediction {cond.dtype} / {tuple(cond.shape)}")
    return comb


def _teacache_hook(transformer: Any) -> Any:
    registry = getattr(transformer, "_hook_registry", None)
    hook = None if registry is None else registry.get_hook(_TEACACHE_HOOK)
    if hook is None:
        raise RuntimeError(f"{SECTION}: no TeaCache hook on the transformer; refusing the TeaCache branch handling "
                           "without the cache it handles")
    return hook


def _cachedit_context(transformer: Any) -> tuple[Any, str]:
    """The transformer's cache-dit context manager and its one context name (cache_adapter.py:419-423 sets both on
    the transformer when vLLM-Omni enables cache-dit on it)."""
    manager = getattr(transformer, "_context_manager", None)
    names = getattr(transformer, "_context_names", None)
    if manager is None or not names or len(names) != 1:
        raise RuntimeError(f"{SECTION}: no cache-dit context on the transformer (or not exactly one); refusing the "
                           "cache-dit branch handling without the cache it handles")
    return manager, names[0]


def attach(pipeline: Any, schedule: CfgSchedule, teacache_branch: bool = False,
           cache_branch: str | None = None, cfg_cache_end: int | None = None) -> None:
    """Replace forward and predict_noise_maybe_with_cfg (and with a branch cache predict_noise, with the CFG cache
    combine_cfg_noise) with instance attributes; the originals are kept in pipeline._guidance_omni_originals (and
    pipeline._guidance_omni_combine_original), so attaching again rewraps them instead of the wrappers."""
    if cfg_cache_end is not None:
        _check_cfg_cache_end(cfg_cache_end, schedule, sys.maxsize)
    originals = omni_patch.keep_originals(pipeline, "_guidance_omni_originals", (*_WRAPPED, "predict_noise"))
    combine_original = None
    if cfg_cache_end is not None:
        combine_original = omni_patch.keep_originals(pipeline, "_guidance_omni_combine_original",
                                                     ("combine_cfg_noise",))["combine_cfg_noise"]
    hook = GuidanceOmniHook(schedule, teacache_branch, cache_branch, cfg_cache_end)
    cache = hook.cache_branch
    math_check = os.environ.get(CHECK_MATH_ENV) == "1"

    def predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        step = hook.step
        scheduler_index = pipeline.scheduler.step_index
        if scheduler_index not in (None, step):
            raise RuntimeError(f"scheduler step_index {scheduler_index} != {SECTION} step {step}")
        hook.step += 1
        # A loop without guidance (vLLM-Omni's startup dummy run has no negative prompt) passes through.
        uncond = bool(do_true_cfg) and schedule.mode(step, False) == "cfg"
        if uncond:
            hook.uncond_indices.append(step)
        hook.uncond = uncond
        if cache == TEACACHE:
            # TeaCache's state selector (cache/teacache/hook.py:125): this step's mode, not the request's
            pipeline.transformer.do_true_cfg = uncond
        if cache is not None:
            hook.branch_index = 0
        # A CFG-cache step: guided by the loop, outside the ranges, before the end; conditional-only for the caches
        cached = bool(do_true_cfg) and not uncond and cfg_cache_end is not None and step < cfg_cache_end
        if cfg_cache_end is not None:
            hook.cfg_cache.append({"step": step, "mode": "cfg" if uncond else "cached" if cached else "cond",
                                   "delta_from": hook.delta_step if cached else None})
        if cached and hook.delta is None:
            raise RuntimeError(f"{SECTION}: cached step {step} has no D: no earlier step combined both branches "
                               "through combine_cfg_noise")
        result = originals["predict_noise_maybe_with_cfg"](
            uncond, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize, output_slice, kwargs)
        return cached_combine(pipeline, result, hook.delta, true_cfg_scale, cfg_normalize) if cached else result

    def combine_cfg_noise(positive_noise_pred, negative_noise_pred, true_cfg_scale, cfg_normalize=False, kwargs=None):
        pos, neg = (p if isinstance(p, tuple) else (p,) for p in (positive_noise_pred, negative_noise_pred))
        if len(pos) != 1 or len(neg) != 1:
            raise RuntimeError(f"{SECTION}: the CFG cache takes one prediction tensor per branch, got {len(pos)} "
                               f"positive and {len(neg)} negative")
        hook.delta, hook.delta_step = pos[0] - neg[0], hook.step - 1  # D at the pipeline's own combine entry
        out = combine_original(positive_noise_pred, negative_noise_pred, true_cfg_scale, cfg_normalize,
                               **({} if kwargs is None else {"kwargs": kwargs}))
        if math_check:  # the cached formula with this step's own D against the pipeline's combine
            alt = cached_combine(pipeline, pos[0], hook.delta, true_cfg_scale, cfg_normalize)
            error = (alt.float() - out.float()).norm() / out.float().norm()
            hook.cfg_cache[-1]["math_check_rel_err"] = float(error.item())
        return out

    def cachedit_predict_noise(*args, **kwargs):
        manager, name = _cachedit_context(pipeline.transformer)
        context = manager.get_context(name)
        config = context.cache_config
        if config.enable_separate_cfg is not True or config.cfg_compute_first:
            raise RuntimeError(
                f"{SECTION}: cache-dit runs with enable_separate_cfg={config.enable_separate_cfg!r}, "
                f"cfg_compute_first={config.cfg_compute_first!r}; the branch handling needs its separate-CFG mode with "
                "the conditional branch first (the QwenImage adapter's)")
        index = len(hook.cachedit_calls)
        branch = BRANCHES[min(hook.branch_index, 1)]  # sequential CFG: cond first (cfg_parallel.py:141-142)
        hook.branch_index += 1
        # cache-dit's own mode for this call: off at a conditional-only step, so the call is one step in the non-CFG
        # state (cache_context.py:149-151, 301-302); native (on) at a guided step
        config.enable_separate_cfg = hook.uncond
        try:
            result = originals["predict_noise"](*args, **kwargs)
            used = manager.current_context
            if used is not context:
                raise RuntimeError(f"{SECTION}: cache-dit replaced its context during transformer call {index} of the "
                                   "request (an internal refresh, cache_manager.py:140-163); refusing the request")
            state = CACHEDIT_STATES["uncond"] if used.is_separate_cfg_step() else CACHEDIT_STATES["cond"]
            cache_step = used.get_current_step()
            cached = used.get_cfg_cached_steps() if state == CACHEDIT_STATES["uncond"] else used.get_cached_steps()
        finally:
            config.enable_separate_cfg = True
        hook.cachedit_calls.append({"step": hook.step - 1, "branch": branch, "state": state, "cache_step": cache_step,
                                    "computed": not (cached and cached[-1] == cache_step)})
        return result

    def predict_noise(*args, **kwargs):
        if hook.teacache is None:
            hook.teacache = _teacache_hook(pipeline.transformer)
        manager = hook.teacache.state_manager
        residuals = {name: state.previous_residual for name, state in manager._states.items()}
        branch = BRANCHES[min(hook.branch_index, 1)]  # sequential CFG: cond first (cfg_parallel.py:141-142)
        hook.branch_index += 1
        result = originals["predict_noise"](*args, **kwargs)
        state = manager._current_context
        hook.teacache_calls.append({"step": hook.step - 1, "branch": branch, "state": state,
                                    "computed": manager.get_state().previous_residual is not residuals.get(state)})
        return result

    def forward(req, *args, **kwargs):
        hook.reset()
        result = originals["forward"](req, *args, **kwargs)
        total = len(pipeline.scheduler.timesteps)
        if hook.step != total:
            raise RuntimeError(f"{SECTION} saw {hook.step} of {total} denoising steps; refusing a partial run")
        omni_patch.write_trace(req, TRACE_ARG, settings(schedule, cache_branch=cache, cfg_cache_end=cfg_cache_end),
                               hook.report(), omni_patch.distributed()[0])
        return result

    pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    pipeline.forward = forward
    if cache == TEACACHE:
        pipeline.predict_noise = predict_noise
    elif cache == CACHEDIT:
        pipeline.predict_noise = cachedit_predict_noise
    if cfg_cache_end is not None:
        pipeline.combine_cfg_noise = combine_cfg_noise
    pipeline._guidance_omni_hook = hook


def check_cfg_cache_sources() -> None:
    """Refuse an installed vLLM-Omni whose CFGParallelMixin combine or normalisation differ from the pinned sources,
    or whose QwenImageEditPlusPipeline does not use the mixin's."""
    from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
    from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline

    from . import ref_reuse_omni_block  # needs torch: imported in the worker only

    changed = sorted(name for name, pinned in CFG_CACHE_SOURCE_HASHES.items()
                     if ref_reuse_omni_block.source_hash(name) != pinned)
    if changed:
        raise RuntimeError(f"{SECTION}: the installed sources of {changed} differ from the ones the CFG cache was "
                           "written against (vLLM-Omni 0.26.0); refusing the CFG cache")
    overridden = [name for name in ("combine_cfg_noise", "cfg_normalize_function")
                  if getattr(QwenImageEditPlusPipeline, name) is not getattr(CFGParallelMixin, name)]
    if overridden:
        raise RuntimeError(f"{SECTION}: QwenImageEditPlusPipeline's {overridden} are not CFGParallelMixin's; refusing "
                           "the CFG cache, which wraps the mixin's combine and calls its normalisation")


def install(schedule: CfgSchedule, pipeline_cls: type | None = None, teacache_branch: bool = False,
            cache_branch: str | None = None, cfg_cache_end: int | None = None) -> None:
    """Patch every pipeline built in this (worker) process after this call; with the CFG cache on vLLM-Omni's own
    class (no pipeline_cls) only after check_cfg_cache_sources."""
    cache = branch_cache(teacache_branch, cache_branch)
    if cfg_cache_end is not None and pipeline_cls is None:
        check_cfg_cache_sources()
    omni_patch.install_init_hook(pipeline_cls, _MARKER, lambda pipeline: attach(
        pipeline, schedule, cache_branch=cache, cfg_cache_end=cfg_cache_end))


def install_from_env(environ: dict[str, str] | None = None,
                     pipeline_cls: type | None = None) -> CfgSchedule | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    # validate() checked the ranges against the step count in the parent; the backend checks every
    # request's trace against it, so the worker only re-checks the section's shape.
    payload = json.loads(raw)
    caches = [cache for cache, flag in BRANCH_CACHES.items() if payload.pop(flag, False) is True]
    if len(caches) > 1:
        raise ValueError(f"{SECTION}: the branch handling takes one cache, the settings name {caches}")
    has_end = CFG_CACHE_END in payload
    end = payload.pop(CFG_CACHE_END, None)
    schedule = _parse(payload, sys.maxsize)
    if has_end:
        _check_cfg_cache_end(end, schedule, sys.maxsize)
    install(schedule, pipeline_cls, cache_branch=caches[0] if caches else None, cfg_cache_end=end)
    return schedule


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace(SECTION, trace_path)


def summarize(telemetry: dict[str, Any], schedule: CfgSchedule, num_steps: int, num_gpus: int,
              teacache_branch: bool = False, cache_branch: str | None = None,
              cfg_cache_end: int | None = None) -> dict[str, Any]:
    """The request's report, refused unless the worker ran this schedule over num_steps guided steps on num_gpus
    ranks, and, with a branch cache, unless every transformer call used its branch's state of that cache (with
    cache-dit, also at its own step); with the CFG cache, unless every step ran its planned mode with the planned D."""
    cache = branch_cache(teacache_branch, cache_branch)
    report = telemetry["report"]
    if report.get("world_size") != num_gpus:
        raise RuntimeError(f"{SECTION} trace world size {report.get('world_size')} != num_gpus {num_gpus}")
    expected = [step for step in range(num_steps) if schedule.mode(step, False) == "cfg"]
    configured = settings(schedule, cache_branch=cache, cfg_cache_end=cfg_cache_end)
    if (telemetry.get("settings") != configured or report["steps_total"] != num_steps
            or report["uncond_indices"] != expected):
        raise RuntimeError(
            f"{SECTION} trace does not match the config: expected {num_steps} steps with the negative branch at "
            f"{expected} ({configured}), the worker ran {telemetry.get('settings')} over "
            f"{report['steps_total']} steps with it at {report['uncond_indices']}")
    keys = ("steps_total", "uncond_forwards", "cond_only_steps", "uncond_indices", "world_size")
    out = {key: report[key] for key in keys}
    if cache == TEACACHE:
        out["teacache"] = _check_teacache_calls(report.get("teacache_calls"), set(expected), num_steps)
    elif cache == CACHEDIT:
        out["cachedit"] = _check_cachedit_calls(report.get("cachedit_calls"), set(expected), num_steps)
    if cfg_cache_end is not None:
        out["cfg_cache"] = _check_cfg_cache(report.get("cfg_cache"), cfg_cache_plan(schedule, cfg_cache_end, num_steps),
                                            report.get("cachedit_calls") if cache == CACHEDIT else None)
    return out


def _planned_calls(guided: set[int], num_steps: int) -> list[tuple[int, str]]:
    """(step, branch) of every transformer call: cond and uncond at guided steps, cond alone elsewhere."""
    return [(step, branch) for step in range(num_steps) for branch in (BRANCHES if step in guided else BRANCHES[:1])]


def _check_cachedit_calls(calls: list[dict[str, Any]] | None, guided: set[int], num_steps: int) -> dict[str, Any]:
    """Per-branch counts of computed and cached calls, refused unless the calls are exactly the schedule's, each used
    its branch's cache-dit state and cache-dit counted each at its own denoising step."""
    planned = _planned_calls(guided, num_steps)
    seen = None if calls is None else [(call["step"], call["branch"]) for call in calls]
    wrong = [call for call in calls or []
             if call["state"] != CACHEDIT_STATES.get(call["branch"]) or call["cache_step"] != call["step"]]
    if seen != planned or wrong:
        detail = "no cache-dit calls recorded" if calls is None else (
            f"{len(seen)} calls, planned {len(planned)}" if seen != planned else f"first wrong call {wrong[0]}")
        raise RuntimeError(f"{SECTION} trace refused: the cache-dit state did not follow the branch ({detail}; "
                           f"expected {CACHEDIT_STATES}, each call counted at its own step)")
    return summarize_forwards(calls)


def _check_teacache_calls(calls: list[dict[str, Any]] | None, guided: set[int], num_steps: int) -> dict[str, Any]:
    """Per-branch counts of computed and reused calls, refused unless the calls are exactly the schedule's (cond and
    uncond at guided steps, cond alone elsewhere) and each used its branch's TeaCache state."""
    planned = _planned_calls(guided, num_steps)
    seen = None if calls is None else [(call["step"], call["branch"]) for call in calls]
    wrong = [call for call in calls or [] if call["state"] != TEACACHE_STATES.get(call["branch"])]
    if seen != planned or wrong:
        detail = "no TeaCache calls recorded" if calls is None else (
            f"{len(seen)} calls, planned {len(planned)}" if seen != planned else f"first wrong call {wrong[0]}")
        raise RuntimeError(f"{SECTION} trace refused: the TeaCache state did not follow the branch ({detail}; "
                           f"expected {TEACACHE_STATES})")
    return summarize_forwards(calls)


def _check_cfg_cache(records: list[dict[str, Any]] | None, plan: list[str],
                     cachedit_calls: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The cached steps and their D's step, refused unless every step ran its planned mode, each cached step used the
    D of the last cfg step before it and (with cache-dit, when a step uses D) cache-dit computed every negative-branch
    call."""
    if not records:
        raise RuntimeError(f"{SECTION} trace refused: no CFG-cache record")
    seen, planned = [(r["step"], r["mode"]) for r in records], list(enumerate(plan))
    if seen != planned:
        raise RuntimeError(f"{SECTION} trace refused: the CFG-cache modes {seen} differ from the plan {planned}")
    last_cfg = None
    for step, mode in planned:
        want = last_cfg if mode == "cached" else None
        if records[step]["delta_from"] != want:
            raise RuntimeError(f"{SECTION} trace refused: D of step {step} came from step "
                               f"{records[step]['delta_from']}, expected {want}")
        last_cfg = step if mode == "cfg" else last_cfg
    cached = [step for step, mode in planned if mode == "cached"]
    # without a cached step (k == cfg_cache_end) no D is used: the negative calls are the truncation's, cached or not
    if cached:
        for call in cachedit_calls or []:
            if call["branch"] == BRANCHES[1] and not call["computed"]:
                raise RuntimeError(f"{SECTION} trace refused: cache-dit cached the negative branch at step "
                                   f"{call['step']} while the CFG cache is on")
    out: dict[str, Any] = {"cached_steps": cached, "delta_from": records[cached[0]]["delta_from"] if cached else None}
    errors = [r["math_check_rel_err"] for r in records if "math_check_rel_err" in r]
    if errors:
        out["math_check_max_rel_err"] = max(errors)
    return out
