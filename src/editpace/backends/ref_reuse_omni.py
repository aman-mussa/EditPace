"""Reference-stream reuse for Qwen-Image-Edit-2511 on vLLM-Omni 0.26, one GPU: the part that needs no torch.

The edit model attends from the target and text tokens to the reference image's tokens at every block of every
denoising step. A "reuse" call lets the target and text read the reference K/V of an earlier call of the same branch
instead of recomputing the reference rows; a "refresh" call computes everything and (when a later call could use
them) captures the reference K/V per block. This module holds what decides and checks that (four-category design,
):

* the settings of the config section ``ref_reuse_omni`` (``validate``);
* the per-branch refresh / reuse policy: a sigma budget (``rule: sigma``), a sigma budget by guided or unguided step
  (``sigma_split``) or a grid distance (``grid``), judged only on calls that compute, never at a cache-dit cached call
  (``decide``), and the capture rule that skips K/V no later call could use (``should_capture``);
* the per-request controller the block dispatcher drives (call context, branch caches, the uncond cache freed after
  the last guided step and both freed when the request's last call ends, one record per transformer call);
* ``summarize``: the records checked against the guidance trace (with ReAL, against ReAL's evaluated grid indices) and
  against a recomputation of the policy.

and the vLLM-Omni side that drives it (design sections 2.2, 3.3, 3.5):

* ``BlockDispatcher``: replaces each transformer block's ``forward`` after region compile; outside a call, and below
  cache-dit's Fn blocks, it runs the original block; otherwise it asks the controller for the call's mode at the first
  computing block, then runs the original block and captures the K/V from its input (refresh) or calls the reuse
  function with the cached K/V (reuse; with the env-gated math check of ref_reuse_omni_block, the call's record
  also carries the reuse function's largest errors against the original block on the same input, relative to the
  block's output and to its update);
* ``attach``: the instance wrappers of one pipeline (``forward``, ``predict_noise_maybe_with_cfg``, ``predict_noise``),
  the lazy install of the dispatchers at the first ``forward``, and the per-request trace;
* ``settings_payload`` / ``install_from_env`` / ``trace_extra_args`` / ``read_telemetry``: the worker plumbing.

A region controller (``RefReuseController.region``, set by region_omni; RegionE design
) takes over the steps it owns
(``region.settings.owns``: the partition step and the window): their computed calls take the region's mode, the
dispatcher hands their blocks from Fn on to ``region.run_block``, they never read or write the branch caches and
their records carry no age or K/V origin of them, and ``should_capture`` and ``summarize`` skip them (``owned``).
Without one (``region`` None) the policy, the records and the summary are what they are without RegionE.

With ReAL (real_omni; ReAL + guidance truncation + reference reuse, one GPU, no cache, no region: spec
) the backend sets ``real_steps`` in the settings payload.
ReAL's wrappers sit outside these and call ``predict_noise_maybe_with_cfg`` only at the grid indices ReAL evaluates
(stepping the scheduler at every index), so the wrapper takes each call's grid step from the scheduler's step_index
(None before its first step: 0) instead of counting calls, refuses one that does not rise strictly inside
[0, num_steps), and frees both caches when the request ends (ReAL may skip the last grid step, whose last call frees
them otherwise); the backend checks the records against ReAL's eval_indices (``summarize``). ``decide`` and
``should_capture`` keep their meaning over the full grid: a capture for a later step ReAL then skips is a speed cost,
recorded as it is. Without ``real_steps`` the payload, the wrappers, the records and the summary are what they are
without ReAL.

The compiled block math (it needs torch) is in ``ref_reuse_omni_block``, imported at the first ``forward`` only when
no ``fns_factory`` is given; this module stays importable without torch and vllm_omni. ``uncond_ranges`` are half-open
[start, end) step ranges as in guidance_omni: ``[[0, 8]]`` is steps 0-7.
"""
from __future__ import annotations

import importlib
import json
import math
import operator
import os
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import omni_patch
from .magcache_qwen import BRANCHES
from .sections import SectionSpec, Tag, is_number

SECTION = "ref_reuse_omni"
SETTINGS_ENV = "QWEN_REF_REUSE_OMNI_CONFIG"
TRACE_ARG = "ref_reuse_omni_trace_path"
# the env-gated math check of ref_reuse_omni_block (MATH_CHECK_ENV there): read by the worker only; the backend neither
# sets nor strips it and it is no part of the config or its hash
CHECK_MATH_ENV = "QWEN_REF_REUSE_OMNI_CHECK_MATH"
# the settings payload's flag the backend sets with ReAL only (true when present): the grid step is the scheduler's
REAL_STEPS = "real_steps"

REFRESH, REUSE, CACHED = "refresh", "reuse", "cached"
MATH_CHECK_PREFIX = "math_check_"  # record keys of the env-gated math check (never part of the config)
RULE_KEYS = {"sigma": ("budget",), "sigma_split": ("budget_guided", "budget_unguided"), "grid": ("every",)}
CAPTURES = ("when_reusable", "always")
FIELDS = frozenset({"rule", "capture", *(key for keys in RULE_KEYS.values() for key in keys)})  # any rule's (validate)


def _reuses_nothing(raw: dict[str, Any]) -> bool:
    """Sigma budgets of 0 let no call reuse (decide reuses while the sigma gap is below the budget): every computed
    call refreshes, the identity check rr0. A grid rule (every >= 2) always reuses. A rule that is not a name (the
    parser refuses it) reuses something: the row reads any config without raising."""
    rule = raw.get("rule")
    keys = {"sigma": ("budget",), "sigma_split": ("budget_guided", "budget_unguided")}.get(rule) \
        if isinstance(rule, str) else None
    return keys is not None and all(is_number(raw.get(key), 0) for key in keys)


SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV, tags=(
    Tag("token", "ref_reuse_omni with a budget > 0 or the grid rule (reference reuse on vLLM-Omni)",
        off=_reuses_nothing),))


@dataclass(frozen=True)
class RefReuseSettings:
    rule: str
    budget: float | None = None
    budget_guided: float | None = None
    budget_unguided: float | None = None
    every: int | None = None
    capture: str = "when_reusable"

    def to_dict(self) -> dict[str, Any]:
        """The section this was validated from (only the keys of its rule)."""
        out: dict[str, Any] = {"rule": self.rule}
        out.update({key: getattr(self, key) for key in RULE_KEYS[self.rule]})
        out["capture"] = self.capture
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RefReuseSettings":
        return validate(raw)


def _number(raw: dict[str, Any], key: str) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{SECTION}.{key} must be a finite number >= 0, got {value!r}")
    return float(value)


def validate(config: dict[str, Any]) -> RefReuseSettings:
    """The settings of a ``ref_reuse_omni`` section; ValueError on anything else."""
    if not isinstance(config, dict):
        raise ValueError(f"{SECTION} must be a dict, got {type(config).__name__}")
    rule = config.get("rule")
    if not isinstance(rule, str) or rule not in RULE_KEYS:
        raise ValueError(f"{SECTION}.rule must be one of {sorted(RULE_KEYS)}, got {rule!r}")
    unknown = set(config) - {"rule", "capture", *RULE_KEYS[rule]}
    missing = set(RULE_KEYS[rule]) - set(config)
    if unknown or missing:
        raise ValueError(f"{SECTION} with rule {rule!r} takes exactly {sorted(RULE_KEYS[rule])} and optionally "
                         f"capture; unknown {sorted(unknown)}, missing {sorted(missing)}")
    capture = config.get("capture", "when_reusable")
    if capture not in CAPTURES:
        raise ValueError(f"{SECTION}.capture must be one of {list(CAPTURES)}, got {capture!r}")
    if rule == "grid":
        every = config["every"]
        if isinstance(every, bool) or not isinstance(every, int) or every < 2:
            raise ValueError(f"{SECTION}.every must be an integer >= 2, got {every!r}")
        return RefReuseSettings(rule, every=every, capture=capture)
    return RefReuseSettings(rule, **{key: _number(config, key) for key in RULE_KEYS[rule]}, capture=capture)


def budget_at(settings: RefReuseSettings, j: int, guided: Callable[[int], bool]) -> float | None:
    """The sigma budget that applies to a call at grid step j; None for the grid rule."""
    if settings.rule == "sigma":
        return settings.budget
    if settings.rule == "sigma_split":
        return settings.budget_guided if guided(j) else settings.budget_unguided
    return None


@dataclass
class BranchState:
    """One branch's reference cache: j_r is the grid step of its last refresh, kv holds the captured K/V by block
    index (all from kv_step; None when the last refresh captured nothing), freed is set once the branch is over."""
    j_r: int | None = None
    layout: tuple | None = None
    kv: dict[int, Any] = field(default_factory=dict)
    kv_step: int | None = None
    freed: bool = False


def decide(settings: RefReuseSettings, branch_state: BranchState, j: int, sigmas: Sequence[float],
           guided: Callable[[int], bool], layout: tuple[int, int, int]) -> str:
    """"refresh" or "reuse" for a computing call of the branch at grid step j. The first call, and one whose layout
    differs from the cache's, refresh; otherwise the call reuses while the cache is within the rule's budget."""
    j_r = branch_state.j_r
    if j_r is None or branch_state.layout != layout:
        return REFRESH
    if settings.rule == "grid":
        return REUSE if j - j_r < settings.every else REFRESH
    return REUSE if sigmas[j_r] - sigmas[j] < budget_at(settings, j, guided) else REFRESH


def should_capture(settings: RefReuseSettings, branch: str, j: int, sigmas: Sequence[float], num_steps: int,
                   last_guided_step: int | None, guided: Callable[[int], bool],
                   owned: Callable[[int], bool] | None = None) -> bool:
    """Whether a refresh at step j keeps its reference K/V: some later call of the branch could still reuse them
    (the uncond branch only runs up to its last guided step, the cond branch to the last step; a step a region
    controller owns, ``owned(later)``, never reads them). With capture "always" every refresh captures."""
    if settings.capture == "always":
        return True
    last = last_guided_step if branch == "uncond" else num_steps - 1
    if last is None:
        return False
    for later in range(j + 1, last + 1):
        if branch == "uncond" and not guided(later):
            continue  # the uncond branch does not run at an unguided step inside its range
        if owned is not None and owned(later):
            continue  # the region's calls never read the branch cache
        if settings.rule == "grid":
            if later - j < settings.every:
                return True
        elif sigmas[j] - sigmas[later] < budget_at(settings, later, guided):
            return True
    return False


@dataclass
class CallContext:
    """What the block dispatcher reads for the transformer call in progress."""
    step: int
    sigma: float
    branch: str
    guided: bool
    n: int
    layout: tuple[int, int, int]
    mode: str | None = None
    capture: bool = False
    notes: dict[str, float] = field(default_factory=dict)  # what the block functions report (the math check)


def _in_ranges(j: int, ranges: Sequence[Sequence[int]]) -> bool:
    return any(start <= j < end for start, end in ranges)


def _last_guided(ranges: Sequence[Sequence[int]]) -> int | None:
    ends = [end - 1 for start, end in ranges if end > start]
    return max(ends) if ends else None


def _largest(old: float | None, value: float) -> float:
    """The larger of two errors, NaN winning (max() would drop a NaN that comes first)."""
    value = float(value)
    if old is None or math.isnan(value) or (not math.isnan(old) and value > old):
        return value
    return old


class RefReuseController:
    """Per-request state of one patched pipeline: the call context, each branch's cache and one record per call.

    Protocol per request: reset, then per grid step begin_step, and per transformer call begin_call, on_computed at
    the first block the call computes (not at a cache-dit cached call), store_kv / kv at the blocks, end_call. The
    uncond cache is freed at the first step after the last guided one, both caches when the last step's last call
    (uncond at a guided step, cond otherwise) ends: no K/V is held through the VAE decode or into the next request.
    With ReAL the steps begun are ReAL's evaluated grid steps only (rising, not every one); a request whose last grid
    step ReAL skips has no such call, and ``free_all`` (attach's forward, at the request's end) frees what is left.

    ``region`` (None unless region_omni sets it) is a region controller: ``settings.owns(j)`` names the steps it
    decides, and it hears ``reset(sigmas, num_steps)``, ``begin_call(call, inputs)`` (the call's transformer kwargs),
    ``end_call(call, record)`` before the record is kept, and ``free(branch)``. A computed call at an owned step takes
    ``region.mode(call)`` (which may set ``call.capture``) and its blocks go to ``region.run_block``; such calls leave
    the branch caches alone and their records carry no age or K/V origin of them. ``sections`` are the sections whose
    patch runs on the dispatchers, which the block functions' refusals name (region_omni sets it when it attaches:
    region_omni alone, or both)."""

    def __init__(self, settings: RefReuseSettings) -> None:
        self.settings = settings
        self.region: Any = None
        self.sections: tuple[str, ...] = (SECTION,)
        self.reset([], 0, [])

    def reset(self, sigmas: Sequence[float], num_steps: int, uncond_ranges: Sequence[Sequence[int]]) -> None:
        self.sigmas = list(sigmas)
        self.num_steps = num_steps
        self.uncond_ranges = [list(r) for r in uncond_ranges]
        self.last_guided_step = _last_guided(self.uncond_ranges)
        self.state: dict[str, BranchState] = {branch: BranchState() for branch in BRANCHES}
        self.records: list[dict[str, Any]] = []
        self.current: CallContext | None = None
        self.step: int | None = None
        self.step_guided = False
        self._age: tuple[float | None, int | None] = (None, None)
        if self.region is not None:
            self.region.reset(self.sigmas, self.num_steps)

    def guided(self, j: int) -> bool:
        return _in_ranges(j, self.uncond_ranges)

    def owned(self, j: int) -> bool:
        """Whether the region controller decides the calls of grid step j (never without one)."""
        return self.region is not None and bool(self.region.settings.owns(j))

    def begin_step(self, j: int, guided: bool) -> None:
        """Start grid step j; the first step after the last guided one frees the uncond cache."""
        if self.current is not None:
            raise RuntimeError(f"{SECTION}: step {j} begins inside a transformer call")
        if bool(guided) != self.guided(j):
            raise RuntimeError(f"{SECTION}: guidance runs step {j} {'with' if guided else 'without'} the negative "
                               f"branch, uncond_ranges {self.uncond_ranges} say the opposite; the guidance plan "
                               "differs from the settings")
        self.step, self.step_guided = j, bool(guided)
        if (self.last_guided_step is None or j > self.last_guided_step) and not self.state["uncond"].freed:
            self._free("uncond")

    def _free(self, branch: str) -> None:
        state = self.state[branch]
        state.kv.clear()
        state.kv_step = None
        state.freed = True
        if self.region is not None:
            self.region.free(branch)

    def free_all(self) -> None:
        """Free each branch cache not freed yet: the request is over. Without ReAL its last call already freed both;
        with ReAL the last call may come before the last grid step (ReAL's last segment can reach the end)."""
        for branch in BRANCHES:
            if not self.state[branch].freed:
                self._free(branch)

    def begin_call(self, branch: str, n: int, layout: tuple, inputs: dict[str, Any] | None = None) -> None:
        """Start a transformer call; ``inputs`` (the call's kwargs) are for the region controller only."""
        if self.current is not None or self.step is None:
            raise RuntimeError(f"{SECTION}: a transformer call begins "
                               f"{'inside another call' if self.current else 'outside a step'}")
        if branch not in BRANCHES:
            raise RuntimeError(f"{SECTION}: unknown branch {branch!r}")
        if self.state[branch].freed:
            raise RuntimeError(f"{SECTION}: {branch} call at step {self.step} after the {branch} cache was freed "
                               f"(last guided step {self.last_guided_step}); the guidance plan differs from the "
                               "settings")
        self.current = CallContext(self.step, self.sigmas[self.step], branch, self.step_guided, n, tuple(layout))
        if self.region is not None:
            try:
                self.region.begin_call(self.current, inputs or {})
            except BaseException:
                self.current = None  # no call context without a call
                raise

    def _context(self) -> CallContext:
        if self.current is None:
            raise RuntimeError(f"{SECTION}: no transformer call in progress")
        return self.current

    def _ages(self, state: BranchState, j: int) -> tuple[float | None, int | None]:
        if state.j_r is None:
            return None, None
        return self.sigmas[state.j_r] - self.sigmas[j], j - state.j_r

    def on_computed(self) -> str:
        """The mode of this call, decided once at its first computing block: a later block gets the same answer. At a
        step the region owns, the region's mode (never refresh or reuse: those read or write the branch caches)."""
        call = self._context()
        if call.mode is not None:
            return call.mode
        if self.owned(call.step):
            mode = self.region.mode(call)
            if not isinstance(mode, str) or mode in (REFRESH, REUSE, CACHED):
                raise RuntimeError(f"{SECTION}: the region gave the {call.branch} call at step {call.step}, a step it "
                                   f"owns, the mode {mode!r}; its calls take its own modes and never read or write "
                                   "the branch caches")
            call.mode = mode
            self._age = (None, None)
            return call.mode
        state, j = self.state[call.branch], call.step
        call.mode = decide(self.settings, state, j, self.sigmas, self.guided, call.layout)
        if call.mode == REUSE:
            self._age = self._ages(state, j)
            return call.mode
        call.capture = should_capture(self.settings, call.branch, j, self.sigmas, self.num_steps,
                                      self.last_guided_step, self.guided,
                                      self.owned if self.region is not None else None)
        self._age = (0.0, 0)
        state.kv.clear()
        state.kv_step = j if call.capture else None
        state.j_r, state.layout = j, call.layout
        return call.mode

    def store_kv(self, index: int, kv: Any) -> None:
        call = self._context()
        if not call.capture:
            raise RuntimeError(f"{SECTION}: block {index} stores K/V in a {call.branch} call at step {call.step} "
                               f"that does not capture (mode {call.mode!r})")
        self.state[call.branch].kv[index] = kv

    def kv(self, index: int) -> Any:
        call = self._context()
        state = self.state[call.branch]
        if state.kv_step is None or index not in state.kv:
            raise RuntimeError(f"{SECTION}: {call.branch} block {index} has no captured K/V from step "
                               f"{state.kv_step} (last refresh step {state.j_r}) for the call at step {call.step}")
        return state.kv[index]

    def note(self, key: str, value: float) -> None:
        """Keep the call's largest value of key (a NaN sticks); end_call puts it into the call's record."""
        call = self._context()
        call.notes[key] = _largest(call.notes.get(key), value)

    def abort_call(self) -> None:
        """Drop the call in progress without a record (the transformer raised)."""
        self.current = None
        self._age = (None, None)

    def end_call(self) -> dict[str, Any]:
        """The call's record (an owned call's has no age or K/V origin of the branch cache; the region may add to
        it before it is kept)."""
        call = self._context()
        state = self.state[call.branch]
        region_step = self.owned(call.step)
        if call.mode is None:
            call.mode = CACHED
            self._age = (None, None) if region_step else self._ages(state, call.step)
        age_sigma, age_steps = self._age
        record = {"step": call.step, "sigma": call.sigma, "branch": call.branch, "guided": call.guided,
                  "computed": call.mode != CACHED, "mode": call.mode, "age_sigma": age_sigma, "age_steps": age_steps,
                  "kv_from_step": None if region_step else state.kv_step, "captured": call.capture, **call.notes}
        if self.region is not None:
            self.region.end_call(call, record)
        self.records.append(record)
        self.current = None
        self._age = (None, None)
        if call.step == self.num_steps - 1 and (call.branch == BRANCHES[1] or not call.guided):
            for branch in BRANCHES:  # the request's last call: no later call reads K/V
                self._free(branch)
        return record


def _planned_calls(guided_steps: Sequence[int], num_steps: int) -> list[tuple[int, str]]:
    """(step, branch) of every transformer call: cond and uncond at guided steps, cond alone elsewhere."""
    guided = set(guided_steps)
    return [(step, branch) for step in range(num_steps) for branch in (BRANCHES if step in guided else BRANCHES[:1])]


def summarize(records: list[dict[str, Any]], guidance_report: dict[str, Any], settings: RefReuseSettings,
              sigmas: Sequence[float], num_steps: int, uncond_ranges: list[list[int]],
              owned: Callable[[int], bool] | None = None,
              eval_indices: Sequence[int] | None = None) -> dict[str, Any]:
    """Per-branch counts of the request's calls, refused unless the records agree with the guidance trace and the
    policy: the same (step, branch) calls as guidance's cachedit_calls (without cache-dit, as its call plan, where
    every call computes), the same computed flags, no uncond call after the last guided step, every branch's first
    computed call a refresh, and every mode, captured flag and K/V origin what ``decide`` / ``should_capture``
    give over the recorded computed flags (the layout is constant within a request).

    With ``owned`` (the steps a region controller decided, region_omni), an owned record must be computed in a mode
    other than refresh / reuse / cached, or cached; region_omni's summary checks its mode. The policy's replay, its
    first-refresh rule and ``should_capture`` skip the owned steps, and each branch's counts gain ``owned`` (its
    owned computed calls). ``captured`` and the math-check maxima are then those of reference reuse's own calls (the
    steps outside the region): the region's captures and its compact math check are region_omni's summary's.

    With ``eval_indices`` (ReAL's evaluated grid indices, from its summary: ReAL + guidance truncation + reference
    reuse) the calls must be a cond call at each of them, followed by an
    uncond call at those inside uncond_ranges, every one computed (no cache and no region run with ReAL, so a guidance
    trace with cache-dit's calls, or ``owned``, is refused): guidance's own plan counts the grid steps ReAL skipped. The
    policy replay is the one above over the records' grid steps, ``should_capture`` over the full grid."""
    last_guided = _last_guided(uncond_ranges)
    for record in records:
        if record["branch"] == "uncond" and (last_guided is None or record["step"] > last_guided):
            raise RuntimeError(f"{SECTION} trace refused: uncond call at step {record['step']} after the last guided "
                               f"step ({last_guided})")
    seen = [(r["step"], r["branch"]) for r in records]
    guidance_calls = guidance_report.get("cachedit_calls")
    if eval_indices is not None:
        if owned is not None or guidance_calls is not None:
            raise RuntimeError(f"{SECTION} trace refused: ReAL's eval_indices with "
                               f"{'a region' if owned is not None else 'cache-dit calls in the guidance trace'}; "
                               "reference reuse runs with ReAL without a cache or a region")
        expected = [(j, branch) for j in eval_indices
                    for branch in (BRANCHES if _in_ranges(j, uncond_ranges) else BRANCHES[:1])]
        if seen != expected:
            raise RuntimeError(f"{SECTION} trace refused: {len(seen)} calls differ from the {len(expected)} of ReAL's "
                               f"eval_indices {list(eval_indices)} (a cond call at each, then an uncond call inside "
                               f"uncond_ranges {uncond_ranges}; first difference: "
                               f"{next((a, b) for a, b in zip(seen + [None], expected + [None]) if a != b)})")
        flags = [True] * len(expected)  # without a cache every call computes
    elif guidance_calls is not None:
        expected = [(c["step"], c["branch"]) for c in guidance_calls]
        flags = [c["computed"] for c in guidance_calls]
    else:
        indices = guidance_report.get("uncond_indices")
        expected = _planned_calls(indices if indices is not None else
                                  [j for j in range(num_steps) if _in_ranges(j, uncond_ranges)], num_steps)
        flags = [True] * len(expected)  # without cache-dit every call computes
    if seen != expected:
        raise RuntimeError(f"{SECTION} trace refused: {len(seen)} calls differ from the guidance trace's "
                           f"{len(expected)} (first difference: "
                           f"{next((a, b) for a, b in zip(seen + [None], expected + [None]) if a != b)})")
    for record, computed in zip(records, flags):
        if record["computed"] != computed:
            raise RuntimeError(f"{SECTION} trace refused: step {record['step']} {record['branch']} computed "
                               f"{record['computed']} here, {computed} in the guidance trace")
    guided = lambda j: _in_ranges(j, uncond_ranges)  # noqa: E731
    replay = {branch: BranchState() for branch in BRANCHES}
    first_seen: set[str] = set()
    for record in records:
        branch, j = record["branch"], record["step"]
        if owned is not None and owned(j):
            computed, mode = record["computed"], record["mode"]
            if mode in (REFRESH, REUSE, CACHED) if computed else mode != CACHED:
                raise RuntimeError(f"{SECTION} trace refused: step {j} {branch}, a step the region owns, is "
                                   f"{'computed' if computed else 'cached'} with mode {mode!r}; its computed calls "
                                   "take the region's modes, its cached ones 'cached'")
            continue  # the region's call: no policy, the branch cache untouched
        state = replay[branch]
        if record["computed"] and branch not in first_seen:
            first_seen.add(branch)
            if record["mode"] != REFRESH:
                raise RuntimeError(f"{SECTION} trace refused: the first computed {branch} call (step {j}) is "
                                   f"{record['mode']!r}, not a refresh")
        if not record["computed"]:
            mode, capture, origin = CACHED, False, state.kv_step
        else:
            mode = decide(settings, state, j, sigmas, guided, ())
            capture = mode == REFRESH and should_capture(settings, branch, j, sigmas, num_steps, last_guided, guided,
                                                         owned)
            origin = j if capture else (state.kv_step if mode == REUSE else None)
            if mode == REFRESH:
                state.j_r, state.layout, state.kv_step = j, (), origin
        for key, want in (("mode", mode), ("captured", capture), ("kv_from_step", origin)):
            if record[key] != want:
                raise RuntimeError(f"{SECTION} trace refused: step {j} {branch} {key} is {record[key]!r}, the policy "
                                   f"({settings.to_dict()}) gives {want!r}")
    out: dict[str, Any] = {}
    own = records if owned is None else [r for r in records if not owned(r["step"])]  # reference reuse's calls
    for branch in BRANCHES:
        rows = [r for r in records if r["branch"] == branch]
        out[branch] = {"calls": len(rows), "computed": sum(r["computed"] for r in rows),
                       **{mode: sum(r["mode"] == mode for r in rows) for mode in (REFRESH, REUSE, CACHED)},
                       "captured": sum(r["captured"] for r in own if r["branch"] == branch)}
        if owned is not None:
            out[branch]["owned"] = sum(bool(r["computed"] and owned(r["step"])) for r in rows)
    ages = [r["age_sigma"] for r in records if r["mode"] == REUSE]
    out["reuse_age_sigma"] = {"median": statistics.median(ages) if ages else None, "max": max(ages) if ages else None}
    for record in own:  # the math check (ref_reuse_omni_block, env-gated): the request's largest errors
        for key, value in record.items():
            if key.startswith(MATH_CHECK_PREFIX):
                out[key] = _largest(out.get(key), value)
    return out


# --- the block dispatcher -------------------------------------------------------------------------------------------
@dataclass
class BlockFns:
    """The block functions of one block (the compiled ones in ref_reuse_omni_block; fakes in the tests):
    capture(args, kwargs, n) -> the block's reference K/V from the block input, reuse(args, kwargs, kv, n) -> the
    block's output computed from the target and text rows only against the cached reference K/V, and the optional
    math check, check(args, kwargs, n, original) -> {record key: error} at a reuse call (off unless the env asks).
    The region controller's (region_omni; None without it): compact(args, kwargs, kv, edited) -> (encoder, hidden),
    the block's output with only the edited target rows as image queries against the cached K/V;
    capture_rows(args, kwargs, rows | None, cache | None) -> (key, value), the K/V of every image row (rows None) or
    of ``rows`` written into ``cache``; and its math check, compact_check(args, kwargs, edited, original)
    -> {record key: error}."""
    reuse: Callable
    capture: Callable
    check: Callable | None = None
    compact: Callable | None = None
    capture_rows: Callable | None = None
    compact_check: Callable | None = None


class BlockDispatcher:
    """What replaces ``block.forward``: called with the block's own arguments, returns the block's own output."""

    def __init__(self, index: int, original: Callable, controller: RefReuseController, fns: BlockFns,
                 fn_blocks: int) -> None:
        self.index, self.original, self.controller = index, original, controller
        self.fns, self.fn_blocks = fns, fn_blocks

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        controller = self.controller
        if controller.current is None or self.index < self.fn_blocks:
            return self.original(*args, **kwargs)
        mode = controller.on_computed()
        call = controller.current
        if mode == REUSE:
            out = self.fns.reuse(args, kwargs, controller.kv(self.index), call.n)
            if self.fns.check is not None:
                for key, value in self.fns.check(args, kwargs, call.n, self.original).items():
                    controller.note(key, value)
            return out
        if mode != REFRESH:  # a mode of the region controller, at a step it owns
            out, notes = controller.region.run_block(self.index, call, args, kwargs, self.original, self.fns)
            for key, value in notes.items():
                controller.note(key, value)
            return out
        out = self.original(*args, **kwargs)
        if call.capture:
            controller.store_kv(self.index, self.fns.capture(args, kwargs, call.n))
        return out


def install_dispatchers(transformer: Any, controller: RefReuseController, fns_factory: Callable[[Any, int], BlockFns],
                        fn_blocks: int) -> None:
    """Replace ``forward`` of every block of ``transformer.transformer_blocks`` (the instance attribute region compile
    set, or the bound method) by a dispatcher over it. A block whose dispatcher already serves this controller is
    left alone; one of another controller (the pipeline attached again) is rewrapped around the block's own forward."""
    for index, block in enumerate(transformer.transformer_blocks):
        existing = vars(block).get("forward")
        if isinstance(existing, BlockDispatcher):
            if existing.controller is controller:
                continue
            original = existing.original
        else:
            original = block.forward
        block.forward = BlockDispatcher(index, original, controller, fns_factory(block, index), fn_blocks)


def _real_fns_factory(pipeline: Any, sections: tuple[str, ...]) -> Callable[[Any, int], BlockFns]:
    """The compiled block functions of ref_reuse_omni_block (needs torch), after its source check; their refusals name
    ``sections`` (the controller's)."""
    module = importlib.import_module(f"{__package__}.ref_reuse_omni_block")
    module.check_sources(sections)
    enforce_eager = bool(getattr(getattr(pipeline, "od_config", None), "enforce_eager", False))
    return lambda block, index: module.make_block_fns(block, enforce_eager, sections)


# --- the pipeline wrappers ------------------------------------------------------------------------------------------
_MARKER = "_ref_reuse_omni_original"
_ORIGINALS = "_ref_reuse_omni_originals"
_WRAPPED = ("forward", "predict_noise_maybe_with_cfg", "predict_noise")


def _check_plan(uncond_ranges: Any, fn_blocks: Any, cache_dit: Any = False,
                real_steps: Any = False) -> tuple[list[list[int]], int]:
    if not isinstance(cache_dit, bool):
        raise ValueError(f"{SECTION}: cache_dit must be a bool, got {cache_dit!r}")
    if not isinstance(real_steps, bool):
        raise ValueError(f"{SECTION}: {REAL_STEPS} must be a bool, got {real_steps!r}")
    if real_steps and cache_dit:
        raise ValueError(f"{SECTION}: {REAL_STEPS} with cache_dit; reference reuse runs with ReAL without a cache "
                         "")
    if isinstance(fn_blocks, bool) or not isinstance(fn_blocks, int) or fn_blocks < 1:
        raise ValueError(f"{SECTION}: fn_blocks must be an integer >= 1, got {fn_blocks!r}")
    if not isinstance(uncond_ranges, (list, tuple)) or not all(
            isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(v, int) and not isinstance(v, bool)
                                                                 for v in r) and 0 <= r[0] <= r[1]
            for r in uncond_ranges):
        raise ValueError(f"{SECTION}: uncond_ranges must be a list of [start, end) integer pairs, "
                         f"got {uncond_ranges!r}")
    return [list(r) for r in uncond_ranges], fn_blocks


def settings_payload(settings: RefReuseSettings, uncond_ranges: Sequence[Sequence[int]], fn_blocks: int,
                     cache_dit: bool = False, real_steps: bool = False) -> dict[str, Any]:
    """What the backend exports for the worker: the settings, guidance's uncond_ranges, cache-dit's Fn (1 without
    cache-dit) and whether cache-dit is on (the install checks the transformer against it); with ReAL also
    ``real_steps: true`` (the key is absent otherwise, so a payload without ReAL is the one it always was)."""
    ranges, fn_blocks = _check_plan(uncond_ranges, fn_blocks, cache_dit, real_steps)
    payload = {"settings": settings.to_dict(), "uncond_ranges": ranges, "fn_blocks": fn_blocks, "cache_dit": cache_dit}
    if real_steps:
        payload[REAL_STEPS] = True
    return payload


def activate(settings: RefReuseSettings, uncond_ranges: Sequence[Sequence[int]], fn_blocks: int, cache_dit: bool,
             backend_kwargs: dict[str, Any], environ: dict[str, str] | None = None,
             real_steps: bool = False) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, settings_payload(settings, uncond_ranges, fn_blocks,
                                                                               cache_dit, real_steps),
                                       backend_kwargs, environ)


def check_install(pipeline: Any, cache_dit: bool, fn_blocks: int = 1) -> None:
    """Before the dispatchers go onto the blocks: the transformer is wrapped by cache-dit exactly when the settings say
    so (its Fn and the cached-call handling were read from that config), every cache-dit context of the transformer
    runs Fn_compute_blocks = fn_blocks and Bn_compute_blocks = 0 (the live config cache-dit's adapter put on the
    transformer, cache_adapter.py:422-423, after the runner's refresh), and, unless the pipeline runs eager, region
    compile has already replaced every block's forward by an instance attribute (the dispatcher would otherwise
    replace the method region compile is about to wrap, and be compiled into the block)."""
    transformer = pipeline.transformer
    cached = bool(getattr(transformer, "_is_cached", False))
    if cached != cache_dit:
        raise RuntimeError(f"{SECTION}: the settings say cache_dit={cache_dit} but the transformer is "
                           f"{'' if cached else 'not '}wrapped by cache-dit; the Fn blocks the dispatchers skip came "
                           "from the config")
    if cached:
        manager, names = getattr(transformer, "_context_manager", None), getattr(transformer, "_context_names", None)
        if manager is None or not names:
            raise RuntimeError(f"{SECTION}: the transformer is wrapped by cache-dit but has no cache-dit context to "
                               "read its Fn_compute_blocks / Bn_compute_blocks from")
        for name in names:
            config = manager.get_context(name).cache_config
            live = (getattr(config, "Fn_compute_blocks", None), getattr(config, "Bn_compute_blocks", None))
            if live != (fn_blocks, 0):
                raise RuntimeError(f"{SECTION}: cache-dit's context {name!r} runs Fn_compute_blocks={live[0]}, "
                                   f"Bn_compute_blocks={live[1]}; the settings say Fn {fn_blocks} (the blocks the "
                                   "dispatchers leave alone) and Bn 0")
    if not bool(getattr(getattr(pipeline, "od_config", None), "enforce_eager", False)):
        plain = [i for i, block in enumerate(transformer.transformer_blocks) if "forward" not in vars(block)]
        if plain:
            raise RuntimeError(f"{SECTION}: region compile has not replaced forward of {len(plain)} of "
                               f"{len(transformer.transformer_blocks)} blocks (first {plain[0]}); installing before "
                               "compile would compile the dispatcher")


class _RequestState:
    """What the wrappers of one pipeline share within a request."""

    def __init__(self) -> None:
        self.installed = False
        self.begin_request()

    def begin_request(self, active: bool = False) -> None:
        self.active = active  # a request without true CFG (the runner's warm-up) is not tracked
        self.fresh = True  # the controller is reset at the request's first step, when the scheduler has its sigmas
        self.steps = 0
        self.call_index = 0
        self.last_step: int | None = None  # with ReAL: the grid step of the request's previous evaluated index


def attach(pipeline: Any, settings: RefReuseSettings, uncond_ranges: Sequence[Sequence[int]], fn_blocks: int,
           fns_factory: Callable[[Any, int], BlockFns] | None = None, cache_dit: bool = False,
           real_steps: bool = False) -> None:
    """Replace forward, predict_noise_maybe_with_cfg and predict_noise of the pipeline instance. The dispatchers go onto
    the blocks at the first ``forward`` (region compile has replaced the blocks' forward by then and would compile our
    Python wrapper otherwise). With no fns_factory the compiled block functions of ref_reuse_omni_block are used.

    ``real_steps`` (ReAL outside these wrappers): each call's grid step is
    the scheduler's step_index (None before its first step: 0), which must rise strictly inside [0, num_steps) from
    call to call; the request need not see every grid step (the backend checks the steps against ReAL's eval_indices),
    and both caches are freed when the request ends, also when it raises."""
    uncond_ranges, fn_blocks = _check_plan(uncond_ranges, fn_blocks, cache_dit, real_steps)
    originals = omni_patch.keep_originals(pipeline, _ORIGINALS, _WRAPPED)
    controller = RefReuseController(settings)
    state = _RequestState()

    def predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        if state.active:
            scheduler = pipeline.scheduler
            if state.fresh:
                controller.reset([float(sigma) for sigma in scheduler.sigmas], len(scheduler.timesteps), uncond_ranges)
                state.fresh = False
            if real_steps:
                # ReAL calls this only at the grid indices it evaluates and steps the scheduler at every one
                index = scheduler.step_index
                try:
                    step = 0 if index is None else operator.index(index)  # diffusers' is an int; any integer type
                except TypeError:
                    step = -1  # not an integer: refused
                if (isinstance(index, bool) or not 0 <= step < controller.num_steps
                        or (state.last_step is not None and step <= state.last_step)):
                    raise RuntimeError(f"{SECTION}: scheduler step_index {index!r} after grid step {state.last_step} "
                                       f"of the request; with ReAL the evaluated grid steps rise strictly inside "
                                       f"[0, {controller.num_steps})")
            else:
                step = state.steps  # the request's own count; the scheduler's index is None before its first step
                if scheduler.step_index not in (None, step):
                    raise RuntimeError(f"{SECTION}: scheduler step_index {scheduler.step_index} != step {step} of the "
                                       "request")
            # do_true_cfg is guidance's decision for this step (guidance wraps outside this wrapper)
            controller.begin_step(step, bool(do_true_cfg))
            state.steps += 1
            state.last_step = step
            state.call_index = 0
        return originals["predict_noise_maybe_with_cfg"](
            do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize, output_slice, kwargs)

    def predict_noise(*args, **kwargs):
        if not state.active:
            return originals["predict_noise"](*args, **kwargs)
        index, guided = state.call_index, controller.step_guided
        if index > 1 or (index == 1 and not guided):
            raise RuntimeError(f"{SECTION}: transformer call {index} at step {controller.step} "
                               f"({'guided' if guided else 'unguided'}); sequential CFG makes one call per step, two "
                               "at a guided step")
        branch = BRANCHES[index]  # sequential CFG: cond first (cfg_parallel.py:141-142)
        state.call_index += 1
        n = math.prod(kwargs["img_shapes"][0][0])
        layout = (n, kwargs["hidden_states"].shape[1], kwargs["encoder_hidden_states"].shape[1])
        controller.begin_call(branch, n, layout, kwargs)
        try:
            result = originals["predict_noise"](*args, **kwargs)
            controller.end_call()
        except BaseException:
            controller.abort_call()  # also after a failing end_call: no stale call context
            raise
        return result

    def forward(req, *args, **kwargs):
        if not state.installed:
            check_install(pipeline, cache_dit, fn_blocks)
            factory = fns_factory or _real_fns_factory(pipeline, controller.sections)
            install_dispatchers(pipeline.transformer, controller, factory, fn_blocks)
            state.installed = True
        # OmniDiffusionSamplingParams.true_cfg_scale defaults to None (the warm-up's): untracked, like scale <= 1
        scale = getattr(req.sampling_params, "true_cfg_scale", None)
        state.begin_request(active=float(scale or 0) > 1)
        controller.reset([], 0, [])
        try:
            result = originals["forward"](req, *args, **kwargs)
        finally:
            if real_steps:  # ReAL may skip the last grid step, whose last call frees the caches otherwise
                controller.free_all()
        if state.active:
            total = len(pipeline.scheduler.timesteps)
            if not real_steps and state.steps != total:  # with ReAL: the backend checks the steps (eval_indices)
                raise RuntimeError(f"{SECTION} saw {state.steps} of {total} denoising steps; refusing a partial run")
            rank, world_size = omni_patch.distributed()
            report = {"num_steps": total, "sigmas": controller.sigmas, "records": list(controller.records),
                      "world_size": world_size}
            omni_patch.write_trace(req, TRACE_ARG, settings_payload(settings, uncond_ranges, fn_blocks, cache_dit,
                                                                    real_steps), report, rank)
        return result

    pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    pipeline.predict_noise = predict_noise
    pipeline.forward = forward
    pipeline._ref_reuse_omni_controller = controller
    # what the dispatchers run with (region_omni's attach checks its own against it)
    pipeline._ref_reuse_omni_plan = {"uncond_ranges": uncond_ranges, "fn_blocks": fn_blocks, "cache_dit": cache_dit}


def install_from_env(environ: dict[str, str] | None = None, pipeline_cls: type | None = None) -> dict[str, Any] | None:
    """In a diffusion worker: patch every pipeline built from now on with the settings payload in the environment;
    returns the payload, None without one."""
    raw = (os.environ if environ is None else environ).get(SETTINGS_ENV)
    if not raw:
        return None
    payload = json.loads(raw)
    if not isinstance(payload, dict) or set(payload) - {REAL_STEPS} != {"settings", "uncond_ranges", "fn_blocks",
                                                                         "cache_dit"}:
        raise ValueError(f"{SETTINGS_ENV} must hold settings, uncond_ranges, fn_blocks and cache_dit, "
                         f"got {payload!r}")
    if payload.get(REAL_STEPS, True) is not True:
        raise ValueError(f"{SETTINGS_ENV}: {REAL_STEPS} is true when present (the backend sets it with ReAL only), "
                         f"got {payload[REAL_STEPS]!r}")
    settings = validate(payload["settings"])
    cache_dit, real_steps = payload["cache_dit"], REAL_STEPS in payload
    ranges, fn_blocks = _check_plan(payload["uncond_ranges"], payload["fn_blocks"], cache_dit, real_steps)
    omni_patch.install_init_hook(
        pipeline_cls, _MARKER, lambda pipeline: attach(pipeline, settings, ranges, fn_blocks, cache_dit=cache_dit,
                                                       real_steps=real_steps))
    return payload


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace(SECTION, trace_path)


def summarize_telemetry(telemetry: dict[str, Any], expected: dict[str, Any], guidance_report: dict[str, Any],
                        settings: RefReuseSettings, uncond_ranges: Sequence[Sequence[int]], num_steps: int,
                        num_gpus: int, owned: Callable[[int], bool] | None = None,
                        eval_indices: Sequence[int] | None = None) -> dict[str, Any]:
    """The request's report, refused unless the worker ran the settings payload ``expected`` (what the backend
    exported) over num_steps steps on num_gpus ranks; the sigma grid is the worker's own (the scheduler's, recorded in
    the trace), and ``guidance_report`` is the guidance trace's raw report (see ``summarize``, also for ``owned``).
    ``eval_indices`` (ReAL's, from its summary) must be given exactly when ``expected`` carries real_steps: a ReAL
    request's records are checked against them (``summarize``)."""
    report = telemetry["report"]
    if telemetry.get("settings") != expected:
        raise RuntimeError(f"{SECTION} trace does not match the config: expected settings {expected}, the worker ran "
                           f"{telemetry.get('settings')}")
    if bool(expected.get(REAL_STEPS)) != (eval_indices is not None):
        raise RuntimeError(f"{SECTION}: ReAL's eval_indices {'missing' if eval_indices is None else 'given'} for a "
                           f"settings payload {'with' if expected.get(REAL_STEPS) else 'without'} {REAL_STEPS}; a "
                           "ReAL request's records are checked against them, the others' against every grid step")
    if report.get("world_size") != num_gpus:
        raise RuntimeError(f"{SECTION} trace world size {report.get('world_size')} != num_gpus {num_gpus}")
    if report.get("num_steps") != num_steps:
        raise RuntimeError(f"{SECTION} trace has {report.get('num_steps')} steps, the request {num_steps}")
    return summarize(report["records"], guidance_report, settings, report["sigmas"], num_steps,
                     [list(r) for r in uncond_ranges], owned, eval_indices)
