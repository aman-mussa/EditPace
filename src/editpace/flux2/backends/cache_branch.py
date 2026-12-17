"""TeaCache and cache-dit with one cache state per guidance branch on FLUX.2-klein-base-9B (vLLM-Omni 0.26).

Both runtime caches can keep a state per guidance branch, but on Flux2KleinPipeline neither does:

* TeaCache (``diffusion/cache/teacache/hook.py``) picks the branch state from ``getattr(module,
  "do_true_cfg", False)`` on the transformer. The Qwen-Image and FLUX.1 pipelines set
  ``self.transformer.do_true_cfg``; ``pipeline_flux2_klein.py`` only passes ``do_true_cfg=`` to
  ``predict_noise_maybe_with_cfg``, so every call uses the state "teacache_positive": the conditional call
  of step t compares its input with the unconditional call of step t-1 and reuses that call's residual.
* cache-dit takes ``has_separate_cfg`` from the transformer's ``_cache_dit_adapter_config``, which
  ``Flux2Transformer2DModel`` declares with the default ``False`` (``enable_separate_cfg=False`` in the log):
  both branches share one cache context and step counter.

``branch_state="per_branch"`` fixes this from the benchmark side, in the diffusion worker
(``cache_branch_worker``, loaded as ``worker_extension_cls``):

* TeaCache: ``predict_noise_maybe_with_cfg`` sets ``transformer.do_true_cfg`` from its ``do_true_cfg``
  argument, as the other pipelines do; the hook then alternates "positive" / "negative" states by call parity
  (sequential guidance: the conditional call first).
* cache-dit: before ``CacheDiTBackend.enable`` the transformer instance gets a copy of its adapter config with
  ``has_separate_cfg=True``.

``branch_state="shared"`` changes nothing and only records. Telemetry per request: one row per transformer
call (step, branch, cache state used, computed or reused) for TeaCache; per block group the cached steps of
each branch (``cache_dit.summary``) for cache-dit.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SECTION = "cache_branch"
SETTINGS_ENV = "FLUX_CACHE_BRANCH_CONFIG"
TRACE_ARG = "cache_branch_trace_path"
WORKER_EXTENSION = "editpace.flux2.backends.cache_branch_worker.CacheBranchWorkerExtension"
CACHES = ("tea_cache", "cache_dit")
BRANCH_STATES = ("per_branch", "shared")
BRANCHES = ("cond", "uncond")
_TEACACHE_HOOK = "teacache"


@dataclass(frozen=True)
class CacheBranchSettings:
    cache: str
    branch_state: str = "per_branch"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheBranchSettings:
        return cls(cache=data["cache"], branch_state=data.get("branch_state", "per_branch"))


def validate(config: dict[str, Any]) -> CacheBranchSettings:
    kwargs = config["backend_kwargs"]
    section = kwargs[SECTION]
    if not isinstance(section, dict):
        raise ValueError(f"backend_kwargs.{SECTION} must be an object")
    unknown = set(section) - {"branch_state"}
    if unknown:
        raise ValueError(f"Unknown {SECTION} fields: {sorted(unknown)}")
    settings = CacheBranchSettings(cache=kwargs.get("cache_backend"), branch_state=section.get("branch_state",
                                                                                               "per_branch"))
    if settings.cache not in CACHES:
        raise ValueError(f"{SECTION} requires backend_kwargs.cache_backend in {CACHES}")
    if settings.branch_state not in BRANCH_STATES:
        raise ValueError(f"{SECTION}.branch_state must be one of {BRANCH_STATES}")
    if config.get("backend") != "vllm_omni" or config.get("experiment_track") != "base":
        raise ValueError(f"{SECTION} patches vLLM-Omni's caches on the base track (vllm_omni backend)")
    if config["sampling_params"].get("guidance_scale", 1.0) <= 1.0:
        raise ValueError(f"{SECTION} needs both guidance branches (guidance_scale > 1)")
    if kwargs.get("num_gpus", 1) != 1 or kwargs.get("cfg_parallel_size", 1) != 1:
        raise ValueError(f"{SECTION} runs both branches in sequence on one GPU")
    if kwargs.get("worker_extension_cls"):
        raise ValueError(f"{SECTION} loads worker_extension_cls, which the config already sets")
    return settings


def activate(settings: CacheBranchSettings, omni_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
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


def summarize_teacache(forwards: list[dict[str, Any]]) -> dict[str, Any]:
    computed = sum(1 for f in forwards if f["computed"])
    out: dict[str, Any] = {"forwards": len(forwards), "computed": computed, "skipped": len(forwards) - computed,
                           "states": sorted({f["state"] for f in forwards if f.get("state")})}
    for branch in BRANCHES:
        rows = [f for f in forwards if f["branch"] == branch]
        out[branch] = {"forwards": len(rows), "computed": sum(1 for f in rows if f["computed"]),
                       "states": sorted({f["state"] for f in rows if f.get("state")}),
                       "skipped_steps": [f["step"] for f in rows if not f["computed"]]}
    return out


def summarize_cache_dit(forwards: list[dict[str, Any]], groups: list[dict[str, Any]]) -> dict[str, Any]:
    """cache-dit caches each block group on its own: per group, the calls whose group output was reused.

    Counted per call (``groups_reused``: the group's CachedContext.add_cached_step ran during that call). The
    statistics cache-dit attaches to the modules are not used: they are snapshots taken once per request, and
    its per-step lists are cleared when its transformer-step counter restarts, which with one shared context
    happens in the middle of a request.
    """
    out: dict[str, Any] = {"forwards": len(forwards), "groups": []}
    for index, group in enumerate(groups):
        reused = [f for f in forwards if len(f.get("groups_reused") or []) > index and f["groups_reused"][index]]
        cond = sum(1 for f in reused if f["branch"] == "cond")
        out["groups"].append({"name": group.get("name"), "cached_calls": len(reused),
                              "computed_calls": len(forwards) - len(reused),
                              "cond_cached_steps": cond, "uncond_cached_steps": len(reused) - cond})
    if out["groups"]:
        # the double-stream group decides first (Fn=1 probe block); its cached calls skip the transformer body
        out["computed"] = out["groups"][0]["computed_calls"]
    return out


class _Recorder:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.forwards: list[dict[str, Any]] = []
        self.step = 0
        self.branch_index = 0
        self.current: dict[str, Any] = {}


def _cfg_flag(args: tuple, kwargs: dict[str, Any]) -> bool:
    if "do_true_cfg" in kwargs:
        return bool(kwargs["do_true_cfg"])
    return bool(args[0]) if args else False


def attach(pipeline: Any, settings: CacheBranchSettings, collect_groups=None,
           recorder_ref: dict[str, Any] | None = None) -> _Recorder:
    """Wrap the pipeline: per_branch TeaCache sets transformer.do_true_cfg; every call is traced."""
    originals = pipeline.__dict__.get("_cache_branch_originals")
    if originals is None:
        originals = {name: getattr(pipeline, name)
                     for name in ("forward", "predict_noise_maybe_with_cfg", "predict_noise")}
        pipeline._cache_branch_originals = originals
    recorder = _Recorder()
    if recorder_ref is not None:
        recorder_ref["recorder"] = recorder
    per_branch = settings.branch_state == "per_branch"
    hook = None
    if settings.cache == "tea_cache":
        registry = getattr(pipeline.transformer, "_hook_registry", None)
        hook = None if registry is None else registry.get_hook(_TEACACHE_HOOK)
        if hook is None:
            raise RuntimeError("TeaCache hook not found on the transformer")
        decide = hook.__dict__.get("_cache_branch_decide") or hook._should_compute_full_transformer
        hook._cache_branch_decide = decide

        def should_compute(state, modulated_inp):
            computed = decide(state, modulated_inp)
            recorder.current.update({"state": hook.state_manager._context,
                                     "computed": bool(computed or state.previous_residual is None)})
            return computed

        hook._should_compute_full_transformer = should_compute

    def predict_noise_maybe_with_cfg(*args, **kwargs):
        if per_branch and settings.cache == "tea_cache":
            pipeline.transformer.do_true_cfg = _cfg_flag(args, kwargs)
        recorder.branch_index = 0
        result = originals["predict_noise_maybe_with_cfg"](*args, **kwargs)
        recorder.step += 1
        return result

    def predict_noise(*args, **kwargs):
        branch = BRANCHES[min(recorder.branch_index, 1)]
        recorder.branch_index += 1
        recorder.current = {}
        result = originals["predict_noise"](*args, **kwargs)
        if settings.cache == "cache_dit":
            # per block group: did this call reuse the group's cached output (CachedContext.add_cached_step)
            contexts = recorder.current.pop("reused_contexts", [])
            reused = [any(c.startswith(f"{g}_") for c in contexts) for g in CACHE_DIT_GROUPS]
            recorder.current.update({"groups_reused": reused, "reused_contexts": contexts,
                                     "computed": not reused[0]})
        recorder.forwards.append({"step": recorder.step, "branch": branch, "computed": True, **recorder.current})
        return result

    def forward(req, *args, **kwargs):
        recorder.reset()
        before = collect_groups(pipeline) if collect_groups else []
        result = originals["forward"](req, *args, **kwargs)
        extra_args = getattr(req.sampling_params, "extra_args", None) or {}
        trace_path = extra_args.get(TRACE_ARG)
        if trace_path:
            telemetry: dict[str, Any] = {"status": "passed", "settings": settings.to_dict(),
                                         "forwards": recorder.forwards}
            if settings.cache == "tea_cache":
                telemetry["summary"] = summarize_teacache(recorder.forwards)
            else:
                after = collect_groups(pipeline) if collect_groups else []
                groups = [group_delta(b, a) for b, a in zip(before, after)] if len(before) == len(after) \
                    else [group_delta({}, a) for a in after]
                telemetry["groups"] = groups
                telemetry["summary"] = summarize_cache_dit(recorder.forwards, groups)
                telemetry["has_separate_cfg"] = bool(getattr(
                    getattr(pipeline.transformer, "_cache_dit_adapter_config", None), "has_separate_cfg", False))
            Path(trace_path).write_text(json.dumps(telemetry), encoding="utf-8")
        return result

    pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    pipeline.predict_noise = predict_noise
    pipeline.forward = forward
    return recorder


def separate_cfg_adapter(transformer: Any) -> None:
    """Give the transformer instance a copy of its cache-dit adapter config with has_separate_cfg=True."""
    config = getattr(type(transformer), "_cache_dit_adapter_config", None)
    if config is None:
        raise RuntimeError(f"{type(transformer).__name__} declares no _cache_dit_adapter_config")
    transformer._cache_dit_adapter_config = dataclasses.replace(config, has_separate_cfg=True)


_COUNTERS = {"cached": "accumulated_cached_steps", "cfg_cached": "cfg_accumulated_cached_steps",
             "transformer_calls": "accumulated_transformer_executed_steps"}


def group_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Counters over one request; a counter that went down was reset in between, so its value is the count."""
    out = {"name": after.get("name"), "cached_steps": after.get("cached_steps"),
           "cfg_cached_steps": after.get("cfg_cached_steps")}
    for key in _COUNTERS:
        start, end = int(before.get(key) or 0), int(after.get(key) or 0)
        out[key] = end - start if end >= start else end
    return out


def cache_dit_groups(pipeline: Any) -> list[dict[str, Any]]:
    import cache_dit

    groups = []
    stats = cache_dit.summary(pipeline.transformer, details=False, logging=False)
    names = ("transformer_blocks", "single_transformer_blocks")
    for index, item in enumerate(stats[:-1]):  # the last entry is the transformer-level summary
        group = {"name": names[index] if index < len(names) else str(index),
                 "cached_steps": list(item.cached_steps or []), "cfg_cached_steps": list(item.cfg_cached_steps or [])}
        group.update({key: getattr(item, attr, 0) or 0 for key, attr in _COUNTERS.items()})
        groups.append(group)
    return groups


CACHE_DIT_GROUPS = ("transformer_blocks", "single_transformer_blocks")


def trace_cached_steps(context_cls: Any, recorder_ref: dict[str, Any]) -> None:
    """Record, per transformer call, the cache-dit contexts that reused their cached output."""
    original = getattr(context_cls.add_cached_step, "_cache_branch_original", context_cls.add_cached_step)

    def add_cached_step(self):
        recorder = recorder_ref.get("recorder")
        if recorder is not None:
            recorder.current.setdefault("reused_contexts", []).append(str(self.name))
        return original(self)

    add_cached_step._cache_branch_original = original
    context_cls.add_cached_step = add_cached_step


def install(settings: CacheBranchSettings, backend_cls: Any = None, context_cls: Any = None) -> None:
    """Patch the cache backend's enable in this (worker) process."""
    if backend_cls is None:
        if settings.cache == "tea_cache":
            from vllm_omni.diffusion.cache.teacache.backend import TeaCacheBackend as backend_cls
        else:
            from vllm_omni.diffusion.cache.cachedit.backend import CacheDiTBackend as backend_cls
    original = getattr(backend_cls.enable, "_cache_branch_original", backend_cls.enable)
    recorder_ref: dict[str, Any] = {}
    if settings.cache == "cache_dit" and context_cls is None:
        from cache_dit.caching.cache_contexts.cache_context import CachedContext as context_cls
    if context_cls is not None:
        trace_cached_steps(context_cls, recorder_ref)

    def enable(self, pipeline):
        if settings.cache == "cache_dit" and settings.branch_state == "per_branch":
            separate_cfg_adapter(pipeline.transformer)
        original(self, pipeline)
        attach(pipeline, settings, cache_dit_groups if settings.cache == "cache_dit" else None, recorder_ref)

    enable._cache_branch_original = original
    backend_cls.enable = enable


def install_from_env(environ: dict[str, str] | None = None) -> CacheBranchSettings | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    settings = CacheBranchSettings.from_dict(json.loads(raw))
    install(settings)
    return settings
