from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cfg_schedule import CfgSchedule
from ..contracts import BackendOutput, InferenceRequest
from ..toolkit.paths import resolve_model
from ..real_sampler import RealConfig
from . import (
    guidance_omni,
    magcache_qwen,
    real_omni,
    ref_reuse_omni,
    region_omni,
    shift_omni,
    solver_omni,
)
from .base import InferenceBackend
from .compute_reducers import (
    ComputeReducer,
    registered_reducers,
    activate_reducer,
    check_inherited_settings,
    read_reducer_telemetry,
    resolve_reducers,
)
from .sections import SectionSpec


EXPECTED_PIPELINE_CLASS = "QwenImageEditPlusPipeline"

# The sections this backend reads besides V0's keys, each declared next to its parser (backends/sections.py): the
# patches it loads through worker_extension_cls, one per line. initialize refuses an inherited settings_env in this
# order; plan_exports refuses a section in the config whose patch exports nothing. sections() adds one section per
# registered compute reducer.
PATCH_SECTIONS = (
    magcache_qwen.SPEC,
    real_omni.SPEC,
    guidance_omni.SPEC,
    solver_omni.SPEC,
    ref_reuse_omni.SPEC,
    shift_omni.SPEC,
    region_omni.SPEC,
)


def sections() -> tuple[SectionSpec, ...]:
    return (*PATCH_SECTIONS, *(reducer.section for reducer in registered_reducers()))


# vLLM-Omni's pipeline profiler reports seconds under "<Pipeline>.<method path>".
# diffuse spans the whole denoising loop, unlike the Diffusers profiler, which
# times transformer.forward calls only.
OMNI_PROFILER_STAGES = {
    "diffuse": "denoising_loop_ms",
    "text_encoder.forward": "text_encoder_forward_ms",
    "vae.encode": "vae_encode_ms",
    "vae.decode": "vae_decode_ms",
}


def normalize_omni_stage_durations(raw: dict[str, float]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, value in raw.items():
        _, _, method_path = key.partition(".")
        if method_path in OMNI_PROFILER_STAGES:
            normalized[OMNI_PROFILER_STAGES[method_path]] = value * 1000.0
        else:
            normalized[key] = value
    return normalized


def parallel_world_size(backend_kwargs: dict[str, Any]) -> int:
    """GPUs one request spans: CFG-parallel ranks times sequence-parallel ranks."""
    parallel = backend_kwargs.get("parallel_config") or {}
    size = 1
    for key in ("cfg_parallel_size", "ulysses_degree", "ring_degree"):
        size *= int(parallel.get(key, 1))
    return size


# Runtime caches that keep their per-branch state right when each CFG-parallel rank computes one guidance
# branch: TeaCache picks its state by CFG rank under CFG parallel (vLLM-Omni 0.26 cache/teacache/hook.py:125-134).
# cache-dit runs Qwen with enable_separate_cfg=True and tells the branches apart by the parity of the
# transformer calls in one process (cache_dit 1.3.0 caching/cache_contexts/cache_context.py:300-307), so on a
# CFG-parallel rank, which calls the transformer once per step, it splits that rank's one branch into two
# states with every other step and counts half the steps. MagCache and StepCache were not checked.
CFG_PARALLEL_CACHES = ("tea_cache",)


def check_cache_with_cfg_parallel(backend_kwargs: dict[str, Any]) -> None:
    """Refuse a runtime cache whose per-branch state assumes both guidance branches run in one process
    together with CFG parallel, where each rank computes one branch."""
    cache_backend = backend_kwargs.get("cache_backend")
    cfg_parallel_size = int((backend_kwargs.get("parallel_config") or {}).get("cfg_parallel_size", 1))
    if cfg_parallel_size > 1 and cache_backend not in (None, "none", *CFG_PARALLEL_CACHES):
        raise ValueError(
            f"backend_kwargs.cache_backend={cache_backend!r} cannot be combined with "
            f"parallel_config.cfg_parallel_size={cfg_parallel_size}: its per-branch cache state assumes both "
            "guidance branches in one process (cond and uncond calls alternating), but with CFG parallel each "
            f"rank computes one branch; caches allowed with CFG parallel: {list(CFG_PARALLEL_CACHES)}"
        )


# metrics key of the values only the two traces of a ReAL + guidance-truncation request give together
REAL_GUIDANCE = "real_guidance_omni"


def check_real_with_guidance(real: RealConfig, guidance: CfgSchedule, num_steps: int, num_gpus: int) -> None:
    """Refuse ReAL with guidance truncation unless it runs on one GPU with a ReAL barrier at every
    boundary of uncond_ranges strictly inside (0, num_steps).

    The prediction ReAL measures changes meaning where the guidance mode switches (guided, then conditional), so a
    span, a lookahead pair or a carried velocity across the switch would mix the two; a barrier ends every span there
    and evaluates that index afresh (real_sampler.RealController). One GPU: the stage is a one-GPU experiment, and
    guidance truncation with CFG parallel would only idle the negative rank.
    """
    pair = f"{real_omni.SECTION} with {guidance_omni.SECTION}"
    if num_gpus != 1:
        raise ValueError(f"{pair} runs on one GPU only, got num_gpus={num_gpus}")
    boundaries = sorted({edge for edges in guidance.uncond_ranges for edge in edges if 0 < edge < num_steps})
    missing = [edge for edge in boundaries if edge not in real.barriers]
    if missing:
        raise ValueError(
            f"{pair} needs a {real_omni.SECTION} barrier at every boundary of uncond_ranges inside (0, {num_steps}): "
            f"missing {missing} (barriers {list(real.barriers)}, uncond_ranges "
            f"{[list(edges) for edges in guidance.uncond_ranges]})")


def check_cache_with_guidance(cache_backend: str, guidance: CfgSchedule, num_steps: int, num_gpus: int) -> None:
    """Refuse guidance truncation with TeaCache or cache-dit unless it runs on one GPU and the call
    parity the cache tells the branches apart by still matches the branches at every guided step.

    On one GPU both caches keep one state per branch and pick it by the parity of their call counter: vLLM-Omni's
    TeaCache while transformer.do_true_cfg is set (cache/teacache/hook.py:125-138), cache-dit 1.3.0 while its
    enable_separate_cfg is on, the CFG state on odd calls (caching/cache_contexts/cache_context.py:300-307; the
    QwenImage adapter turns it on). The guidance patch switches each off for conditional-only steps
    (guidance_omni.TEACACHE_BRANCH, CACHEDIT_BRANCH), so those calls use the conditional state; at a guided step the
    counter is 2 x (guided steps before) + (conditional-only steps before), so an odd number of conditional-only steps
    before it would swap the branches' states. Every request's trace is checked call by call
    as well. More than one GPU is refused: with CFG parallel TeaCache picks the state by CFG rank instead and cache-dit
    is refused (check_cache_with_cfg_parallel), and the stage is a one-GPU experiment.
    """
    if cache_backend not in guidance_omni.BRANCH_CACHES:
        raise ValueError(f"{guidance_omni.SECTION} keeps the branch state of {sorted(guidance_omni.BRANCH_CACHES)} "
                         f"only, got backend_kwargs.cache_backend={cache_backend!r}")
    pair = f"{guidance_omni.SECTION} with backend_kwargs.cache_backend='{cache_backend}'"
    if num_gpus != 1:
        raise ValueError(f"{pair} runs on one GPU only, got num_gpus={num_gpus}")
    conditional_only = 0
    for step in range(num_steps):
        if guidance.mode(step, False) != "cfg":
            conditional_only += 1
        elif conditional_only % 2:
            raise ValueError(
                f"{pair} needs an even number of conditional-only steps before every guided step: step {step} follows "
                f"{conditional_only} (the cache alternates its branch states by call parity while the negative "
                f"branch runs; uncond_ranges {[list(edges) for edges in guidance.uncond_ranges]})")


def check_teacache_with_guidance(guidance: CfgSchedule, num_steps: int, num_gpus: int) -> None:
    """check_cache_with_guidance for TeaCache."""
    check_cache_with_guidance(guidance_omni.TEACACHE, guidance, num_steps, num_gpus)


def check_cfg_cache(config: dict[str, Any], num_gpus: int) -> None:
    """Refuse guidance_omni.cfg_cache_end (the CFG cache) off one GPU, with ReAL or the solver (neither pair was
    checked), with a cache backend other than none and cache-dit (summarize checks cache-dit's negative-branch calls
    only), or with cache-dit, a cached step (k < cfg_cache_end) and k past cache-dit's warm-up (cache_config's
    max_warmup_steps, which must be given): past it cache-dit caches the negative branch, and summarize refuses every
    such request. Runs after guidance_omni.validate_cfg_cache, so uncond_ranges is [[0, k]] with k <= cfg_cache_end."""
    end = f"{guidance_omni.SECTION}.{guidance_omni.CFG_CACHE_END}"
    if num_gpus != 1:
        raise ValueError(f"{end} runs on one GPU only, got num_gpus={num_gpus}")
    if real_omni.SECTION in config:
        raise ValueError(f"{end} cannot be combined with {real_omni.SECTION}")
    if solver_omni.SECTION in config:
        raise ValueError(f"{end} cannot be combined with {solver_omni.SECTION}")
    cache_backend = config["backend_kwargs"].get("cache_backend")
    if cache_backend not in (None, "none", guidance_omni.CACHEDIT):
        raise ValueError(f"{end} cannot be combined with backend_kwargs.cache_backend={cache_backend!r}; "
                         f"allowed: None, 'none', {guidance_omni.CACHEDIT!r}")
    section = config[guidance_omni.SECTION]
    (_, k), = section["uncond_ranges"]
    if cache_backend != guidance_omni.CACHEDIT or k == section[guidance_omni.CFG_CACHE_END]:
        return  # no cache-dit, or the identity: no cached step, the negative calls are the truncation's
    warmup = (config["backend_kwargs"].get("cache_config") or {}).get("max_warmup_steps")
    if isinstance(warmup, bool) or not isinstance(warmup, int):
        raise ValueError(f"{end} with cache_dit and a cached step needs an integer "
                         f"backend_kwargs.cache_config.max_warmup_steps, got {warmup!r}: max_warmup_steps unknown")
    if k > warmup:
        raise ValueError(f"{end} with cache_dit needs uncond_ranges [[0, k]] with k <= max_warmup_steps {warmup}, "
                         f"got k={k}: past the warm-up cache-dit caches the negative branch and every request would "
                         "be refused")


# Cache backends the solver patch runs under (one GPU): they decide reuse inside the transformer from its inputs, and
# the solver makes no skip decision (it evaluates every timestep of the plain grid). With guidance truncation the
# guidance rules still apply: TeaCache through its per-branch handling; cache-dit stays refused with the solver (its
# per-branch handling was checked on the real classes without the solver only).
SOLVER_CACHES = ("tea_cache", "cache_dit")


def check_solver(real: RealConfig | None, magcache_enabled: bool, reducer: Any, cache_backend: Any,
                 num_gpus: int) -> None:
    """Refuse flow_solver_omni off one GPU, with ReAL (both replace the scheduler update), with an enabled MagCache
    section or a compute reducer (they replace the worker extension or the pipeline the patch hooks), or with a cache
    backend other than TeaCache and cache-dit (the others were not checked)."""
    section = solver_omni.SECTION
    if num_gpus != 1:
        raise ValueError(f"{section} runs on one GPU only, got num_gpus={num_gpus}")
    if real is not None:
        raise ValueError(f"{section} cannot be combined with {real_omni.SECTION}: both replace the scheduler update")
    if magcache_enabled:
        raise ValueError(f"{section} cannot be combined with an enabled {magcache_qwen.SECTION}")
    if reducer is not None:
        raise ValueError(f"{section} cannot be combined with the {reducer.name} compute reducer")
    if cache_backend not in (None, "none", *SOLVER_CACHES):
        raise ValueError(f"{section} cannot be combined with backend_kwargs.cache_backend={cache_backend!r}; caches it "
                         f"runs with: {list(SOLVER_CACHES)}")


def check_shift(config: dict[str, Any], magcache_enabled: bool, reducer: Any, num_gpus: int) -> None:
    """Refuse sigma_shift_omni off one GPU, with ReAL (the pair was not checked), with the solver (the solver's trace
    check recomputes the grid at the pipeline's mu), with region_omni (the pair was not checked), or with an enabled
    MagCache section or a compute reducer (they replace the worker extension or the pipeline the patch hooks)."""
    section = shift_omni.SECTION
    if num_gpus != 1:
        raise ValueError(f"{section} runs on one GPU only, got num_gpus={num_gpus}")
    if real_omni.SECTION in config:
        raise ValueError(f"{section} cannot be combined with {real_omni.SECTION} (not checked)")
    if solver_omni.SECTION in config:
        raise ValueError(f"{section} cannot be combined with {solver_omni.SECTION}: its grid check assumes the "
                         "pipeline's mu")
    if region_omni.SECTION in config:
        raise ValueError(f"{section} cannot be combined with {region_omni.SECTION} (not checked)")
    if magcache_enabled:
        raise ValueError(f"{section} cannot be combined with an enabled {magcache_qwen.SECTION}")
    if reducer is not None:
        raise ValueError(f"{section} cannot be combined with the {reducer.name} compute reducer")


def check_shift_with_ref_reuse(shift_sigmas: list[float], ref_sigmas: list[float]) -> None:
    """Refuse a request whose reference-reuse trace recorded another sigma grid than the shift's: reference reuse
    reads the scheduler's sigmas at the first step and decides every reuse by them, so they must be the shifted ones."""
    if shift_sigmas != ref_sigmas:
        raise RuntimeError(f"{shift_omni.SECTION} and {ref_reuse_omni.SECTION} recorded different sigma grids: "
                           f"{shift_sigmas} vs {ref_sigmas}")


def check_ref_reuse_with_real(config: dict[str, Any]) -> None:
    """Refuse ref_reuse_omni with ReAL (real_sampler) outside the one stack it was checked on: guidance truncation (check_real_with_guidance
    then requires a ReAL barrier at the cut), no cache (cache_backend None or 'none': ReAL nearly always evaluates a
    lookahead, so no cache runs under it) and no region_omni (RegionE x ReAL is the second step, not checked). The one
    GPU and the rest are check_ref_reuse's. Inside ReAL, reference reuse sees the grid steps ReAL evaluates only; the
    settings payload says so (ref_reuse_omni.REAL_STEPS) and the backend checks its records against ReAL's
    eval_indices."""
    pair = f"{ref_reuse_omni.SECTION} with {real_omni.SECTION}"
    if region_omni.SECTION in config:
        raise ValueError(f"{pair} cannot be combined with {region_omni.SECTION} (RegionE x ReAL is not checked)")
    if guidance_omni.SECTION not in config:
        raise ValueError(f"{pair} needs a {guidance_omni.SECTION} section: the stack checked is ReAL + guidance "
                         "truncation + reference reuse")
    num_steps = config["sampling_params"]["num_inference_steps"]
    ranges = config[guidance_omni.SECTION].get("uncond_ranges")
    edges = [edge for r in (ranges if isinstance(ranges, list) else []) if isinstance(r, (list, tuple))
             for edge in r if isinstance(edge, int) and not isinstance(edge, bool)]
    if not any(0 < edge < num_steps for edge in edges):
        raise ValueError(f"{pair} needs guidance truncation: {guidance_omni.SECTION}.uncond_ranges with a boundary "
                         f"strictly inside (0, {num_steps}), got {ranges!r} (guidance on every step or on none is "
                         "not the stack checked)")
    cache_backend = config["backend_kwargs"].get("cache_backend")
    if cache_backend not in (None, "none"):
        raise ValueError(f"{pair} runs without a cache, got backend_kwargs.cache_backend={cache_backend!r}; allowed: "
                         "None, 'none'")


def check_ref_reuse(config: dict[str, Any], reducer: Any, section: str = ref_reuse_omni.SECTION) -> tuple[int, bool]:
    """Refuse a ref_reuse_omni config the reference-reuse patch was not checked on and return (Fn, cache-dit on): one
    GPU, no CFG or sequence parallel, regional (or no) compile, the TORCH_SDPA attention backend (the reuse calls attend
    from fewer queries than keys, which only that backend was checked for), cache-dit (Fn and Bn explicit in its
    cache_config, Bn 0: the dispatchers read Fn from the config and a Bn tail would run blocks the dispatchers skip) or
    no cache, guidance truncation (its uncond_ranges say which calls are the negative branch), and no solver, MagCache
    or compute reducer (they replace the pipeline or loop the patch hooks). ReAL only in the one stack of
    check_ref_reuse_with_real (guidance truncation, no cache, no region). The messages name ``section``: a patch that
    runs on reference reuse's block dispatcher (region_omni, check_region) is refused under its own name, and with
    ReAL always."""
    kwargs = config["backend_kwargs"]
    parallel = kwargs.get("parallel_config") or {}
    if int(parallel.get("cfg_parallel_size", 1)) > 1:
        raise ValueError(f"{section} cannot be combined with parallel_config.cfg_parallel_size="
                         f"{parallel['cfg_parallel_size']} (CFG parallel)")
    if any(int(parallel.get(key, 1)) > 1 for key in ("ulysses_degree", "ring_degree")):
        raise ValueError(f"{section} cannot be combined with sequence parallel (parallel_config {parallel})")
    if kwargs.get("num_gpus") != 1:
        raise ValueError(f"{section} runs on one GPU only, got num_gpus={kwargs.get('num_gpus')!r}")
    granularity = kwargs.get("diffusion_compile_granularity")
    if granularity == "full":
        raise ValueError(f"{section} cannot be combined with backend_kwargs.diffusion_compile_granularity='full': the "
                         "whole transformer would be compiled with the block dispatchers inside it")
    if kwargs.get("diffusion_attention_backend") != "TORCH_SDPA":
        raise ValueError(f"{section} needs backend_kwargs.diffusion_attention_backend='TORCH_SDPA', got "
                         f"{kwargs.get('diffusion_attention_backend')!r}")
    if real_omni.SECTION in config:
        if section != ref_reuse_omni.SECTION:  # region_omni: RegionE x ReAL is not checked
            raise ValueError(f"{section} cannot be combined with {real_omni.SECTION}")
        check_ref_reuse_with_real(config)
    if solver_omni.SECTION in config:
        raise ValueError(f"{section} cannot be combined with {solver_omni.SECTION}")
    if (config.get(magcache_qwen.SECTION) or {}).get("enabled"):
        raise ValueError(f"{section} cannot be combined with an enabled {magcache_qwen.SECTION}")
    if reducer is not None:
        raise ValueError(f"{section} cannot be combined with the {reducer.name} compute reducer")
    if guidance_omni.SECTION not in config:
        raise ValueError(f"{section} needs a {guidance_omni.SECTION} section: its uncond_ranges say which transformer "
                         "calls are the negative branch")
    cache_backend = kwargs.get("cache_backend")
    if cache_backend not in (None, "none", guidance_omni.CACHEDIT):
        raise ValueError(f"{section} cannot be combined with backend_kwargs.cache_backend={cache_backend!r}; "
                         f"allowed: None, 'none', {guidance_omni.CACHEDIT!r}")
    if cache_backend != guidance_omni.CACHEDIT:
        return 1, False
    cache_config = kwargs.get("cache_config") or {}
    for key in ("Fn_compute_blocks", "Bn_compute_blocks"):
        if key not in cache_config:
            raise ValueError(f"{section} with cache-dit needs {key} in backend_kwargs.cache_config (explicit: the "
                             "dispatchers skip the first Fn blocks)")
    if cache_config["Bn_compute_blocks"] != 0 or isinstance(cache_config["Bn_compute_blocks"], bool):
        raise ValueError(f"{section} needs backend_kwargs.cache_config.Bn_compute_blocks=0, got "
                         f"{cache_config['Bn_compute_blocks']!r}")
    fn = cache_config["Fn_compute_blocks"]
    if isinstance(fn, bool) or not isinstance(fn, int) or fn < 1:
        raise ValueError(f"{section} needs an integer backend_kwargs.cache_config.Fn_compute_blocks >= 1, got {fn!r}")
    return fn, True


def check_region(config: dict[str, Any], reducer: Any) -> tuple[int, bool]:
    """Refuse a region_omni config the region was not checked on and return (Fn, cache-dit on): every refusal of
    check_ref_reuse, named region_omni (the region runs on reference reuse's block dispatcher, which the worker attaches
    with the never-reuse policy region_omni.OFF when the config has no ref_reuse_omni section), and ReAL always."""
    return check_ref_reuse(config, reducer, section=region_omni.SECTION)


def cross_check_real_guidance(real_summary: dict[str, Any], guidance_summary: dict[str, Any],
                              num_steps: int) -> dict[str, Any]:
    """Check the two traces of one ReAL + guidance-truncation request against each other and return what only both
    give: where the negative branch was computed and the transformer forwards on the one GPU.

    The guidance patch sits outside ReAL and counts grid indices, so its uncond_indices include indices ReAL
    skipped; the negative branch ran only at the evaluated ones among them. Every index where the guidance mode
    switched must be one ReAL evaluated (its barrier), else the request is refused.
    """
    guided = set(guidance_summary["uncond_indices"])
    switches = [j for j in range(1, num_steps) if (j in guided) != (j - 1 in guided)]
    evaluated = real_summary["eval_indices"]
    unevaluated = [j for j in switches if j not in evaluated]
    if unevaluated:
        raise RuntimeError(f"{guidance_omni.SECTION} switched the negative branch at {unevaluated}, where "
                           f"{real_omni.SECTION} did not evaluate (eval_indices {evaluated}); refusing the request")
    negative = [j for j in evaluated if j in guided]
    return {"negative_indices": negative, "negative_forwards": len(negative),
            "transformer_forwards": real_summary["nfe"] + len(negative)}


# ------------------------------------------------------------------------------------------------ the plan
CHECK = "omni_check"  # exception attribute: the name of the plan check that raised (toolkit preflight's "where")


class _Check:
    """Names the check that raises inside it in the exception's ``omni_check`` attribute (the innermost name wins);
    the exception itself, its type, message and traceback, is unchanged."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, exc: BaseException | None, traceback: Any) -> bool:
        if isinstance(exc, Exception) and not hasattr(exc, CHECK):
            try:
                setattr(exc, CHECK, self.name)
            except (AttributeError, TypeError):  # an exception type that takes no attributes keeps no name
                pass
        return False


@dataclass(frozen=True)
class OmniLayout:
    """plan_layout's result: the GPUs one request spans, the enabled compute reducer, and reference reuse's cache-dit
    Fn blocks and whether cache-dit is on ((1, False) without ref_reuse_omni)."""

    world_size: int
    reducer: ComputeReducer | None
    ref_fn_blocks: int
    ref_cache_dit: bool


@dataclass(frozen=True)
class OmniPlan:
    """What initialize loads, derived from the config alone: each patch's settings (None: not loaded), reference
    reuse's and the region's worker payloads, the cache backend and the one whose per-branch state guidance truncation
    keeps (cache_branch, a key of guidance_omni.BRANCH_CACHES), the loop patches (ReAL, guidance truncation) and the CFG
    cache's end (guidance_omni.cfg_cache_end, None without it)."""

    layout: OmniLayout
    magcache: magcache_qwen.MagCacheQwenSettings | None
    real: RealConfig | None
    guidance: CfgSchedule | None
    ref_reuse: ref_reuse_omni.RefReuseSettings | None
    ref_reuse_payload: dict[str, Any] | None
    solver: solver_omni.SolverOmniSettings | None
    cache_backend: Any
    cache_branch: str | None
    loop_patches: tuple[str, ...]
    shift: shift_omni.SigmaShiftSettings | None = None
    cfg_cache_end: int | None = None
    region: region_omni.RegionOmniSettings | None = None
    region_payload: dict[str, Any] | None = None

    @property
    def magcache_on(self) -> bool:
        return self.magcache is not None and self.magcache.enabled

    @property
    def switched_off(self) -> frozenset[str]:
        """Patch sections in the config that are parsed and deliberately not loaded (magcache_qwen enabled: false)."""
        return frozenset({magcache_qwen.SECTION} if self.magcache is not None and not self.magcache.enabled else ())


@dataclass(frozen=True)
class OmniExports:
    """What the loaded patches hand to the engine: the Omni(...) kwargs (backend_kwargs, plus worker_extension_cls
    when a patch loads) and the settings variables they export for the worker (initialize sets them)."""

    kwargs: dict[str, Any]
    environ: dict[str, str]


def check_sections(config: dict[str, Any]) -> None:
    """Refuse a section of the Diffusers backend; initialize runs this before it resolves the compute reducers."""
    with _Check("sections"):
        if "cfg_schedule" in config:
            raise ValueError("cfg_schedule is implemented for the diffusers backend only")


def plan_layout(config: dict[str, Any], reducer: ComputeReducer | None) -> OmniLayout:
    """The layout checks, in initialize's order: reference reuse first (so its refusals name it), then the region's
    (check_region, the same checks under its name), the parallel world size against num_gpus, a compute reducer on one
    GPU only, the caches allowed with CFG parallel. ``reducer`` is the enabled compute reducer (resolve_reducers)."""
    ref_fn_blocks, ref_cache_dit = 1, False
    if ref_reuse_omni.SECTION in config:
        with _Check("check_ref_reuse"):
            ref_fn_blocks, ref_cache_dit = check_ref_reuse(config, reducer)
    if region_omni.SECTION in config:
        with _Check("check_region"):
            ref_fn_blocks, ref_cache_dit = check_region(config, reducer)
    with _Check("parallel world size"):
        world_size = parallel_world_size(config["backend_kwargs"])
    with _Check("gpu layout"):
        if config["backend_kwargs"].get("num_gpus") != world_size:
            raise ValueError(
                "backend_kwargs.num_gpus must equal the parallel world size "
                f"(cfg_parallel_size x ulysses_degree x ring_degree = {world_size})"
            )
        if world_size > 1 and reducer is not None:
            raise ValueError(f"{reducer.display_name} runs on a single GPU only")
    with _Check("check_cache_with_cfg_parallel"):
        check_cache_with_cfg_parallel(config["backend_kwargs"])
    return OmniLayout(world_size, reducer, ref_fn_blocks, ref_cache_dit)


def plan_patches(config: dict[str, Any], layout: OmniLayout) -> OmniPlan:
    """Each patch section's settings, then the combination checks, in initialize's order.

    magcache_qwen, real_sampler, guidance_omni and flow_solver_omni patch the native pipeline (its MagCache backend,
    its denoising loop) rather than replacing it, so they are loaded through worker_extension_cls instead of the
    compute-reducer plugin registry. ReAL and guidance truncation decide which model calls to skip; a cache or reducer
    skipping work underneath them would change the predictions ReAL measures and break the two-calls-per-step pairing
    of TeaCache and cache-dit. Multi-GPU ReAL runs (CFG parallel, ulysses) are allowed: the hook checks rank
    agreement. Guidance truncation with CFG parallel would only idle the negative rank. Both together run on one GPU
    with a ReAL barrier at every guidance switch. Guidance truncation alone may run with TeaCache or cache-dit (incl.
    TaylorSeer) on one GPU: the guidance patch then keeps the cache's state on the branch and records it per call
    (guidance_omni.BRANCH_CACHES). With the solver patch only TeaCache's handling is allowed (SOLVER_CACHES).
    Reference reuse (check_ref_reuse) runs with guidance truncation and cache-dit or none, so the branch handling stays
    as it is for it; with ReAL only with guidance truncation, no cache and no region (check_ref_reuse_with_real): its
    reuse then sits inside ReAL and shapes the predictions ReAL measures, lookaheads included, by design (the offline
    replay E1 measured exactly that). The solver
    replaces only the scheduler update: it runs alone, with guidance truncation (restarting its history at every switch
    of the guidance mode) and under TeaCache or cache-dit, on one GPU.
    sigma_shift_omni changes only the mu of the grid prepare_timesteps sets: it runs on one GPU with guidance
    truncation, reference reuse and the caches those allow, never with ReAL, the solver, region_omni, MagCache or a
    compute reducer (check_shift, before the loop patches' cache rules, so a shift with the solver is refused as the
    shift's). The CFG cache (guidance_omni.cfg_cache_end) runs on one GPU with no cache or cache-dit, never with ReAL
    or the solver (check_cfg_cache, right after guidance's settings, so its refusals come before the combination
    checks).
    region_omni (RegionE) runs where reference reuse runs (check_region), with or without it, and with guidance
    truncation exactly {"uncond_ranges": [[0, k]]} ending by the refresh (region_omni.check_guidance, after reference
    reuse's settings; a cfg_cache_end the CFG cache's own check passes is refused there).
    """
    kwargs = dict(config["backend_kwargs"])
    with _Check(f"{magcache_qwen.SECTION} settings"):
        magcache = magcache_qwen.validate(config) if magcache_qwen.SECTION in config else None
    with _Check(f"{real_omni.SECTION} settings"):
        real = real_omni.validate(config) if real_omni.SECTION in config else None
    with _Check(f"{guidance_omni.SECTION} settings"):
        guidance = guidance_omni.validate(config) if guidance_omni.SECTION in config else None
        cfg_cache_end = guidance_omni.validate_cfg_cache(config, guidance) if guidance is not None else None
    if cfg_cache_end is not None:
        with _Check("check_cfg_cache"):
            check_cfg_cache(config, layout.world_size)
    ref_reuse = ref_reuse_payload = None
    if ref_reuse_omni.SECTION in config:  # check_ref_reuse (plan_layout) made sure guidance_omni is there
        with _Check(f"{ref_reuse_omni.SECTION} settings"):
            ref_reuse = ref_reuse_omni.validate(config[ref_reuse_omni.SECTION])
            ref_reuse_payload = ref_reuse_omni.settings_payload(
                ref_reuse, [list(r) for r in guidance.uncond_ranges], layout.ref_fn_blocks, layout.ref_cache_dit,
                real_steps=real is not None)  # with ReAL only (check_ref_reuse_with_real): the key is absent otherwise
    region = region_payload = None
    if region_omni.SECTION in config:  # check_region (plan_layout) made sure guidance_omni is there
        with _Check(f"{region_omni.SECTION} settings"):
            region = region_omni.validate(config[region_omni.SECTION], config["sampling_params"]["num_inference_steps"])
            region_omni.check_guidance(region, config.get(guidance_omni.SECTION))
            region_payload = region_omni.settings_payload(region, ref_reuse, [list(r) for r in guidance.uncond_ranges],
                                                          layout.ref_fn_blocks, layout.ref_cache_dit)
    loop_patches = tuple(section for section, settings in ((real_omni.SECTION, real), (guidance_omni.SECTION, guidance))
                         if settings is not None)
    with _Check("num_inference_steps"):
        num_steps = config["sampling_params"]["num_inference_steps"]
    if real is not None and guidance is not None:
        with _Check("check_real_with_guidance"):
            check_real_with_guidance(real, guidance, num_steps, layout.world_size)
    with _Check("loop patches"):
        cache_backend = kwargs.get("cache_backend")
        cache_branch = (cache_backend if guidance is not None and real is None
                        and cache_backend in guidance_omni.BRANCH_CACHES
                        and not (solver_omni.SECTION in config and cache_backend == guidance_omni.CACHEDIT)
                        else None)
    if cache_branch is not None:
        with _Check("check_cache_with_guidance"):
            check_cache_with_guidance(cache_branch, guidance, num_steps, layout.world_size)
    magcache_on = magcache is not None and magcache.enabled
    shift = None
    if shift_omni.SECTION in config:
        with _Check(f"{shift_omni.SECTION} settings"):
            shift = shift_omni.validate(config)
        with _Check("check_shift"):
            check_shift(config, magcache_on, layout.reducer, layout.world_size)
    with _Check("loop patches"):
        for section in loop_patches:
            if magcache_on:
                raise ValueError(f"{section} cannot be combined with an enabled {magcache_qwen.SECTION}")
            if layout.reducer is not None:
                raise ValueError(f"{section} cannot be combined with the {layout.reducer.name} compute reducer")
            if cache_backend not in (None, "none") and cache_branch is None:
                raise ValueError(f"{section} cannot be combined with backend_kwargs.cache_backend={cache_backend!r}")
        cfg_parallel_size = int((kwargs.get("parallel_config") or {}).get("cfg_parallel_size", 1))
        if guidance is not None and cfg_parallel_size > 1:
            raise ValueError(
                f"{guidance_omni.SECTION} cannot be combined with parallel_config.cfg_parallel_size={cfg_parallel_size}"
            )
    solver = None
    if solver_omni.SECTION in config:
        with _Check(f"{solver_omni.SECTION} settings"):
            solver = solver_omni.validate(config, guidance)
        with _Check("check_solver"):
            check_solver(real, magcache_on, layout.reducer, cache_backend, layout.world_size)
    with _Check("magcache with reducer"):
        if magcache_on and layout.reducer is not None:
            raise ValueError("magcache_qwen cannot be combined with a compute reducer")
    return OmniPlan(layout, magcache, real, guidance, ref_reuse, ref_reuse_payload, solver, cache_backend,
                    cache_branch, loop_patches, shift=shift, cfg_cache_end=cfg_cache_end, region=region,
                    region_payload=region_payload)


def plan_exports(config: dict[str, Any], plan: OmniPlan) -> OmniExports:
    """Each loaded patch's activate, into a dict instead of the process environment: magcache_qwen alone, or the loop
    patches (ReAL first, guidance outside it), the solver, the shift, reference reuse and the region through one worker
    extension, so with several the later ones find it already set. activate refuses a worker_extension_cls the config
    sets itself."""
    environ: dict[str, str] = {}
    kwargs = dict(config["backend_kwargs"])
    with _Check("worker extension"):
        if plan.magcache_on:
            kwargs = magcache_qwen.activate(plan.magcache, kwargs, environ)
        if plan.real is not None:
            kwargs = real_omni.activate(plan.real, kwargs, environ)
        if plan.guidance is not None:
            kwargs = guidance_omni.activate(plan.guidance, kwargs, environ, cache_branch=plan.cache_branch,
                                            cfg_cache_end=plan.cfg_cache_end)
        if plan.solver is not None:
            kwargs = solver_omni.activate(plan.solver, kwargs, environ)
        if plan.shift is not None:
            kwargs = shift_omni.activate(plan.shift, kwargs, environ)
        if plan.ref_reuse is not None:
            kwargs = ref_reuse_omni.activate(plan.ref_reuse, plan.ref_reuse_payload["uncond_ranges"],
                                             plan.layout.ref_fn_blocks, plan.layout.ref_cache_dit, kwargs, environ,
                                             real_steps=plan.real is not None)
        if plan.region is not None:
            kwargs = region_omni.activate(plan.region_payload, kwargs, environ)
    with _Check("patch sections"):
        check_patches_loaded(config, plan, environ)
    return OmniExports(kwargs, environ)


def check_patches_loaded(config: dict[str, Any], plan: OmniPlan, environ: dict[str, str]) -> None:
    """Refuse a PATCH_SECTIONS section in the config whose patch exports no settings (its settings_env): the worker
    would not install it and the run would be V0 under the section's name. A new patch declared in PATCH_SECTIONS but
    not parsed in plan_patches or not activated in plan_exports is refused here, on the CPU and in initialize."""
    for spec in PATCH_SECTIONS:
        if spec.key not in config or spec.key in plan.switched_off:
            continue
        if spec.settings_env is None:
            raise ValueError(f"{spec.key} is in vllm_omni_backend.PATCH_SECTIONS without settings_env: declare the "
                             "variable its patch exports for the worker (SectionSpec(..., settings_env=SETTINGS_ENV))")
        if spec.settings_env not in environ:
            raise ValueError(f"{spec.key} is declared in vllm_omni_backend.PATCH_SECTIONS, but plan_patches / "
                             f"plan_exports do not load it (no {spec.settings_env} exported)")


def plan_omni(config: dict[str, Any], reducer: ComputeReducer | None = None) -> tuple[OmniPlan, OmniExports]:
    """Every config check VllmOmniBackend.initialize runs before it starts the engine, in its order, and what it
    derives: no file, environment or engine is read. ``reducer``: the enabled compute reducer (resolve_reducers,
    which imports the reducer's plugin package). A refusal is raised as initialize raises it, with its check's name in
    the exception's ``omni_check`` attribute. initialize runs the steps itself because its environment checks sit
    between them (inherited settings variables after plan_layout, the scheduler file of the solver or the shift before
    plan_exports); the first refusal is the same."""
    check_sections(config)
    plan = plan_patches(config, plan_layout(config, reducer))
    return plan, plan_exports(config, plan)


def build_omni_prompt(request: InferenceRequest, negative_prompt: str) -> dict[str, Any]:
    return {
        "prompt": request.instruction,
        "negative_prompt": negative_prompt,
        "multi_modal_data": {"image": str(request.input_path)},
    }


def build_omni_sampling_kwargs(
    request: InferenceRequest, sampling_params: dict[str, Any]
) -> dict[str, Any]:
    return {
        "num_inference_steps": sampling_params["num_inference_steps"],
        "guidance_scale": sampling_params["guidance_scale"],
        "true_cfg_scale": sampling_params["true_cfg_scale"],
        "max_sequence_length": sampling_params["max_sequence_length"],
        "num_outputs_per_prompt": sampling_params["num_outputs_per_prompt"],
        "seed": request.seed,
        "generator_device": "cuda",
        "height": request.height,
        "width": request.width,
        "output_type": sampling_params["output_type"],
    }


class VllmOmniBackend(InferenceBackend):
    name = "vllm_omni"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._omni: Any | None = None
        self._reducer_settings: dict[str, Any] = {}
        self._active_reducer = None
        self._previous_reducer_env: str | None = None
        self._magcache_qwen: magcache_qwen.MagCacheQwenSettings | None = None
        self._real_sampler: RealConfig | None = None
        self._guidance: CfgSchedule | None = None
        self._ref_reuse: ref_reuse_omni.RefReuseSettings | None = None
        self._ref_reuse_payload: dict[str, Any] | None = None
        self._region: region_omni.RegionOmniSettings | None = None
        self._region_payload: dict[str, Any] | None = None
        self._cache_branch: str | None = None
        self._cfg_cache_end: int | None = None
        self._solver: solver_omni.SolverOmniSettings | None = None
        self._solver_scheduler: dict[str, Any] | None = None
        self._shift: shift_omni.SigmaShiftSettings | None = None
        self._shift_scheduler: dict[str, Any] | None = None

    def initialize(self) -> dict[str, Any]:
        model_index_path = Path(resolve_model(self.config["model_path"])) / "model_index.json"
        with model_index_path.open("r", encoding="utf-8") as handle:
            pipeline_class = json.load(handle).get("_class_name")
        if pipeline_class != EXPECTED_PIPELINE_CLASS:
            raise ValueError(
                f"V0 requires {EXPECTED_PIPELINE_CLASS}, model declares {pipeline_class!r}"
            )

        check_sections(self.config)
        self._reducer_settings, self._active_reducer = resolve_reducers(self.config)
        layout = plan_layout(self.config, self._active_reducer)
        check_inherited_settings(self._active_reducer)
        for spec in PATCH_SECTIONS:
            if spec.settings_env is not None and os.environ.get(spec.settings_env):
                raise RuntimeError(f"Process must not inherit {spec.settings_env}")
        plan = plan_patches(self.config, layout)
        # the model's scheduler config, which the solver's and the shift's trace checks recompute the grid from (the
        # two are never planned together: check_shift)
        grid_section = (solver_omni.SECTION if plan.solver is not None
                        else shift_omni.SECTION if plan.shift is not None else None)
        scheduler_config = (solver_omni.load_scheduler_config(resolve_model(self.config["model_path"]), grid_section)
                            if grid_section is not None else None)
        exports = plan_exports(self.config, plan)
        os.environ.update(exports.environ)  # the loaded patches' settings, read by every diffusion worker
        kwargs = exports.kwargs
        if plan.magcache_on:
            self._magcache_qwen = plan.magcache
        if plan.real is not None:
            self._real_sampler = plan.real
        if plan.guidance is not None:
            self._guidance, self._cache_branch = plan.guidance, plan.cache_branch
            self._cfg_cache_end = plan.cfg_cache_end
        if plan.solver is not None:
            self._solver, self._solver_scheduler = plan.solver, scheduler_config
        if plan.shift is not None:
            self._shift, self._shift_scheduler = plan.shift, scheduler_config
        if plan.ref_reuse is not None:
            self._ref_reuse, self._ref_reuse_payload = plan.ref_reuse, plan.ref_reuse_payload
        if plan.region is not None:
            self._region, self._region_payload = plan.region, plan.region_payload
        if self._active_reducer is not None:
            self._previous_reducer_env = os.environ.get(self._active_reducer.settings_env)
            activate_reducer(
                self._active_reducer, self._reducer_settings[self._active_reducer.name]
            )

        from vllm_omni import Omni

        self._omni = Omni(model=resolve_model(self.config["model_path"]), **kwargs)
        stage_metadata = []
        engine = getattr(self._omni, "engine", None)
        for index in range(getattr(engine, "num_stages", 0)):
            metadata = engine.get_stage_metadata(index)
            stage_metadata.append(
                {
                    "stage_id": getattr(metadata, "stage_id", index),
                    "final_output_type": getattr(metadata, "final_output_type", None),
                    "model_class_name": getattr(metadata, "model_class_name", None),
                }
            )
        return {
            "pipeline_class": pipeline_class,
            "configured_num_gpus": kwargs["num_gpus"],
            "engine_num_stages": getattr(engine, "num_stages", None),
            "stage_metadata": stage_metadata,
            "compute_reducer": self._active_reducer.name if self._active_reducer else None,
            magcache_qwen.SECTION: self._magcache_qwen.to_dict() if self._magcache_qwen else None,
            real_omni.SECTION: self._real_sampler.to_dict() if self._real_sampler is not None else None,
            guidance_omni.SECTION: (guidance_omni.settings(self._guidance, cache_branch=self._cache_branch,
                                                           cfg_cache_end=self._cfg_cache_end)
                                    if self._guidance is not None else None),
            solver_omni.SECTION: self._solver.to_dict() if self._solver is not None else None,
            ref_reuse_omni.SECTION: self._ref_reuse_payload,
            region_omni.SECTION: self._region_payload,
            shift_omni.SECTION: self._shift.to_dict() if self._shift is not None else None,
            **{
                reducer.name: (
                    self._reducer_settings[reducer.name].to_dict()
                    if reducer.name in self._reducer_settings
                    else None
                )
                for reducer in registered_reducers()
            },
        }

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._omni is None:
            raise RuntimeError("vLLM-Omni backend is not initialized")

        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from vllm_omni.outputs import OmniRequestOutput

        params = self.config["sampling_params"]
        prompt = build_omni_prompt(request, params["negative_prompt"])
        sampling_kwargs = build_omni_sampling_kwargs(request, params)
        reducer = self._active_reducer
        trace_path = real_trace = guidance_trace = solver_trace = None
        ref_trace = shift_trace = region_trace = None
        loop_patched = (self._real_sampler is not None or self._guidance is not None or self._solver is not None
                        or self._ref_reuse is not None or self._shift is not None or self._region is not None)
        if reducer is not None:
            trace_path = request.input_path.parent / f"{reducer.name}-{uuid.uuid4().hex}.json"
            sampling_kwargs["extra_args"] = {reducer.trace_arg: str(trace_path.resolve())}
        elif self._magcache_qwen is not None:
            trace_path = request.input_path.parent / f"{magcache_qwen.SECTION}-{uuid.uuid4().hex}.json"
            sampling_kwargs["extra_args"] = {magcache_qwen.TRACE_ARG: str(trace_path.resolve())}
        elif loop_patched:
            # one trace per loop patch: both when ReAL and guidance truncation (or the solver and guidance) run together
            extra_args: dict[str, str] = {}
            if self._real_sampler is not None:
                real_trace = request.input_path.parent / f"{real_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(real_omni.trace_extra_args(real_trace))
            if self._guidance is not None:
                guidance_trace = request.input_path.parent / f"{guidance_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(guidance_omni.trace_extra_args(guidance_trace))
            if self._solver is not None:
                solver_trace = request.input_path.parent / f"{solver_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(solver_omni.trace_extra_args(solver_trace))
            if self._ref_reuse is not None:
                ref_trace = request.input_path.parent / f"{ref_reuse_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(ref_reuse_omni.trace_extra_args(ref_trace))
            if self._region is not None:
                region_trace = request.input_path.parent / f"{region_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(region_omni.trace_extra_args(region_trace))
            if self._shift is not None:
                shift_trace = request.input_path.parent / f"{shift_omni.SECTION}-{uuid.uuid4().hex}.json"
                extra_args.update(shift_omni.trace_extra_args(shift_trace))
            sampling_kwargs["extra_args"] = extra_args
        sampling = OmniDiffusionSamplingParams(**sampling_kwargs)
        result = self._omni.generate(prompt, sampling, use_tqdm=False)
        output = OmniRequestOutput.unwrap_result(result)
        if output.error:
            raise RuntimeError(f"vLLM-Omni request failed ({output.error_type}): {output.error}")
        if len(output.images) != 1:
            raise RuntimeError(f"Expected one vLLM-Omni image, received {len(output.images)}")
        metrics = dict(output.metrics)
        if reducer is not None:
            metrics[reducer.name] = read_reducer_telemetry(reducer, trace_path)
            metrics[f"{reducer.name}_trace_path"] = str(trace_path)
        elif self._magcache_qwen is not None:
            telemetry = magcache_qwen.read_telemetry(trace_path)
            metrics[magcache_qwen.SECTION] = telemetry["summary"]
            metrics[f"{magcache_qwen.SECTION}_trace_path"] = str(trace_path)
        elif loop_patched:
            num_gpus = int(self.config["backend_kwargs"]["num_gpus"])
            if self._real_sampler is not None:
                # Every ReAL request must leave a trace: without one the worker hook was
                # not installed and the image is plain V0, not ReAL. summarize refuses a
                # trace from other settings or another world size, with an accounting
                # error, (multi-GPU) with a span decision no rank all-reduce checked, or
                # with a barrier skipped or crossed.
                telemetry = real_omni.read_telemetry(real_trace)
                metrics[real_omni.SECTION] = real_omni.summarize(telemetry, self._real_sampler, num_gpus)
                metrics[f"{real_omni.SECTION}_trace_path"] = str(real_trace)
            if self._guidance is not None:
                # As for ReAL: a request without a matching trace ran plain CFG, not the truncated schedule.
                # With TeaCache or cache-dit the trace must also show every call in its branch's cache state; with the
                # CFG cache every step's mode and D source as planned, and no negative-branch call cached by cache-dit.
                telemetry = guidance_omni.read_telemetry(guidance_trace)
                metrics[guidance_omni.SECTION] = guidance_omni.summarize(
                    telemetry, self._guidance, params["num_inference_steps"], num_gpus,
                    cache_branch=self._cache_branch, cfg_cache_end=self._cfg_cache_end)
                metrics[f"{guidance_omni.SECTION}_trace_path"] = str(guidance_trace)
            if self._real_sampler is not None and self._guidance is not None:
                metrics[REAL_GUIDANCE] = cross_check_real_guidance(
                    metrics[real_omni.SECTION], metrics[guidance_omni.SECTION], params["num_inference_steps"])
            if self._solver is not None:
                # As for ReAL: without a trace the worker ran the pipeline's own Euler update. summarize refuses a
                # trace from other settings, another world size, a grid other than plain N-step sampling at this
                # request's image size, or restarts elsewhere than at the guidance switches.
                telemetry = solver_omni.read_telemetry(solver_trace)
                expected = solver_omni.expected_grid(self._solver_scheduler, params["num_inference_steps"],
                                                     request.width, request.height)
                metrics[solver_omni.SECTION] = solver_omni.summarize(telemetry, self._solver, expected, num_gpus)
                metrics[f"{solver_omni.SECTION}_trace_path"] = str(solver_trace)
            if self._ref_reuse is not None:
                # As for guidance: a request without this trace ran without reference reuse (a request whose
                # true_cfg_scale is None runs untracked in the worker, so this is the only guard). The records are
                # checked against guidance's raw report (its cachedit_calls) and the policy; the sigma grid is the
                # worker's own. With the region, its steps are skipped there (owned) and checked by its summary. With
                # ReAL (reference reuse inside it) the calls are checked against ReAL's eval_indices, summarized above.
                ref_telemetry = ref_reuse_omni.read_telemetry(ref_trace)
                guidance_report = guidance_omni.read_telemetry(guidance_trace)["report"]
                metrics[ref_reuse_omni.SECTION] = ref_reuse_omni.summarize_telemetry(
                    ref_telemetry, self._ref_reuse_payload, guidance_report, self._ref_reuse,
                    self._ref_reuse_payload["uncond_ranges"], params["num_inference_steps"], num_gpus,
                    owned=self._region.owns if self._region is not None else None,
                    eval_indices=(metrics[real_omni.SECTION]["eval_indices"] if self._real_sampler is not None
                                  else None))
                metrics[f"{ref_reuse_omni.SECTION}_trace_path"] = str(ref_trace)
            if self._region is not None:
                # As for reference reuse: a request without this trace ran without the region. summarize replays the
                # region's plan over the records (the partition step, the refresh, each owned call's mode, K/V origin
                # and E, the full path, the smoothing fallbacks), after reference reuse's checks of every call
                # against guidance's raw report and, outside the owned steps, its policy (or region_omni.OFF).
                region_telemetry = region_omni.read_telemetry(region_trace)
                guidance_report = guidance_omni.read_telemetry(guidance_trace)["report"]
                metrics[region_omni.SECTION] = region_omni.summarize_telemetry(
                    region_telemetry, self._region_payload, guidance_report, self._region, self._ref_reuse,
                    self._region_payload["uncond_ranges"], params["num_inference_steps"], num_gpus)
                metrics[f"{region_omni.SECTION}_trace_path"] = str(region_trace)
            if self._shift is not None:
                # As for the solver: without a trace the worker ran the pipeline's own grid. summarize refuses a trace
                # from other settings or another world size, a partial run, or a grid other than the N-step grid at
                # the settings' mu for this request's image size; reference reuse must have decided on that grid.
                telemetry = shift_omni.read_telemetry(shift_trace)
                expected = shift_omni.expected_grid(self._shift_scheduler, params["num_inference_steps"],
                                                    request.width, request.height, self._shift)
                metrics[shift_omni.SECTION] = shift_omni.summarize(telemetry, self._shift, expected, num_gpus)
                metrics[f"{shift_omni.SECTION}_trace_path"] = str(shift_trace)
                if self._ref_reuse is not None:
                    check_shift_with_ref_reuse(metrics[shift_omni.SECTION]["sigmas"],
                                               ref_telemetry["report"]["sigmas"])
        return BackendOutput(
            image=output.images[0],
            metrics=metrics,
            stage_durations=normalize_omni_stage_durations(dict(output.stage_durations)),
            peak_memory_mb=output.peak_memory_mb,
        )

    def close(self) -> None:
        try:
            if self._omni is not None:
                self._omni.close()
                self._omni = None
        finally:
            if self._magcache_qwen is not None:
                os.environ.pop(magcache_qwen.SETTINGS_ENV, None)
            if self._real_sampler is not None:
                os.environ.pop(real_omni.SETTINGS_ENV, None)
            if self._guidance is not None:
                os.environ.pop(guidance_omni.SETTINGS_ENV, None)
            if self._solver is not None:
                os.environ.pop(solver_omni.SETTINGS_ENV, None)
            if self._ref_reuse is not None:
                os.environ.pop(ref_reuse_omni.SETTINGS_ENV, None)
            if self._region is not None:
                os.environ.pop(region_omni.SETTINGS_ENV, None)
            if self._shift is not None:
                os.environ.pop(shift_omni.SETTINGS_ENV, None)
            reducer = self._active_reducer
            if reducer is not None:
                if self._previous_reducer_env is None:
                    os.environ.pop(reducer.settings_env, None)
                else:
                    os.environ[reducer.settings_env] = self._previous_reducer_env
                # Registry changes are process-local; restore the native model for
                # callers that create another backend in the same parent process.
                from vllm_omni.diffusion.registry import register_diffusion_model
                register_diffusion_model(
                    EXPECTED_PIPELINE_CLASS,
                    "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus",
                    EXPECTED_PIPELINE_CLASS,
                    pre_process_func_name="get_qwen_image_edit_plus_pre_process_func",
                    post_process_func_name="get_qwen_image_edit_plus_post_process_func",
                )
