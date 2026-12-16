"""RegionE (arXiv 2510.25590) for Qwen-Image-Edit-2511 on vLLM-Omni 0.26, one GPU: the part that imports no torch.

Ports ``region_e`` (the Diffusers implementation) onto the vLLM-Omni loop and the block dispatcher of
``ref_reuse_omni`` . This module holds:

* the settings of the config section ``region_omni`` (``validate``): the ``RegionESettings`` fields warmup_step,
  post_step, refresh_step, threshold, erosion_dilation, cache_threshold and gamma, parsed by
  ``region_e.RegionESettings.from_config`` (so the official assertions on the stage boundaries hold), plus
  ``compute``. AVDCache is not ported: cache-dit's TaylorSeer does the temporal caching, and two temporal caches
  would compete for the same steps, so cache_threshold must be 0 and gamma null. One refresh step.
* the plan. With N steps, W = warmup_step, P = post_step and R = refresh_step[0] (1-based), the steps are
  ``region_e.stage_plan``'s: dense steps 0..W-2, the partition step W-1 (``partition_step``), the window W..N-P-1,
  whose refresh is the first computed cond call from step R-1 on (``refresh_from``; cache-dit may cache that step's
  call), and dense steps from N-P on (``smooth_from``). The region owns the steps W-1 <= j < N-P (``owns``). The
  main section (W 4, R [9], P 2) at 16 steps: dense 0-2, partition 3, window 4-13 with the refresh from 8, dense
  14-15, matched to the 40-step paper plan by sigma.
* the mode of an owned call (``region_mode``): ``full`` (the original blocks), ``region_capture`` (the original
  blocks, then the image rows' K/V kept per block and branch) or ``compact`` (the edited rows are the only image
  queries, against the cached K/V). By ``compute``:

      compute   partition step, refresh   other window steps
      dense     region_capture            full       (re0: partitions and captures, changes no latent)
      region    region_capture            compact
      freeze    full                      full       (the unedited rows' straight-line walk alone)

  A call the region does not handle (``active`` False: an image it cannot partition, or a request whose partition
  step was cached) is full. Only owned steps have a mode here; the others are reference reuse's.
* the guidance check (``check_guidance``): guidance_omni exactly {"uncond_ranges": [[0, k]]} with
  1 <= k <= refresh_from. The refresh computes the cond branch alone, so it must come after the last guided step
  (a refresh inside the guided steps would need both branches computed at one step, which cache-dit does not
  guarantee). ``cfg_cache_end`` is refused: v1 is built on the truncation alone, where the prediction of every step
  after the cut is the positive branch's, the velocity the refresh freezes; a CFG-cache step's c + (w - 1) D is not.
* ``OFF``: the reference-reuse policy the dispatcher runs outside the owned steps when the config has no
  ref_reuse_omni section (a sigma budget of 0: it never reuses and never captures).
* the region controller (``RegionController``), which reference reuse's controller hands every call
  of the owned steps (``RefReuseController.region``). At the request's first call it checks that the image can be
  partitioned: exactly one reference on the target's grid, batch 1; otherwise every owned call is full and
  ``skip_reason`` says why (``region_e.py:470-473``). Per block from Fn on of a computed owned call it runs the
  original block (full), the original block and then the block's K/V capture (region_capture: every image row at
  the partition step; the unedited and reference rows written into the cond cache at the refresh), or the compact
  block against the branch's cache (compact; with no edited row the block returns its inputs, no compiled function
  runs). Its caches are freed with reference reuse's: uncond at the first unguided step, both when the request's
  last call ends.
* ``attach``: the instance wrappers of ``scheduler_step_maybe_with_cfg`` and ``forward``. The scheduler wrapper gets
  the step's combined, normalized velocity v (``noise_pred``, after the CFG combine and its rescale to ||c||). After
  the partition step's scheduler step it partitions: x0 = x + (sigma_last - sigma_3) v against the reference latents
  of that step's cond input, through ``region_e.partition``, once per request. It then freezes the unedited rows of
  v. Before the scheduler step of every window step except the refresh, it replaces v's unedited rows (out of place)
  by the frozen velocity. So those rows walk a straight line, which ends where RegionE's one jump would land
  (approved design: a straight line every step, not jump-and-hold). At the refresh the frozen velocity becomes that
  step's. At a smoothing step whose cond call cache-dit cached, it falls back to the frozen velocity and records the
  step (``fallback_steps``). A cached call at the partition step puts the request on the full path from the next
  step. ``compute: dense`` partitions and captures but never replaces a row. Without a ref_reuse_omni section,
  attach first attaches reference reuse with ``OFF``. With one, reference reuse must already be attached with the
  same settings, guidance ranges, Fn and cache-dit flag (the worker installs it first, from the same backend plan);
  its dispatchers and block functions run, so ``fns_factory`` is not used then. The forward wrapper frees the region
  K/V when the request ends, also when it raised, and rank 0 writes the trace of a tracked request: the settings
  payload, the reference-reuse controller's records (one per transformer call, with the region's ``edited`` and
  ``kv_from_step`` on the owned ones), the scheduler's sigmas, the world size and the region's ``report``.
* the worker plumbing: ``settings_payload`` (the settings, the step count, reference reuse's settings or None,
  guidance's uncond_ranges, cache-dit's Fn and flag), ``activate`` (exported in QWEN_REGION_OMNI_CONFIG),
  ``install_from_env`` (validates the payload again and patches every pipeline built afterwards), ``trace_extra_args``
  and ``read_telemetry``.
* ``summarize``: reference reuse's summary of the records (``owned`` = the region's steps, cross-checked against the
  guidance trace), then a replay of the region's plan over the owned records (I3): each record's mode,
  capture, K/V origin and E, the refresh step, the full path and the smoothing fallbacks must be what the plan and
  the recorded cache-dit decisions give. ``summarize_telemetry`` first checks the trace's settings, world size and
  step count.

Errors of the settings are ValueErrors starting ``region_omni``; errors of a request are RuntimeErrors.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import region_e
from . import omni_patch
from . import ref_reuse_omni as rr
from .magcache_qwen import BRANCHES
from .ref_reuse_omni import CallContext, RefReuseSettings
from .sections import SectionSpec, Tag, is_number

SECTION = "region_omni"
SETTINGS_ENV = "QWEN_REGION_OMNI_CONFIG"
TRACE_ARG = "region_omni_trace_path"
COMPUTES = ("dense", "region", "freeze")
# the RegionESettings fields the section takes, in the order of the main section (to_dict)
_REGION_FIELDS = ("warmup_step", "refresh_step", "post_step", "threshold", "erosion_dilation", "cache_threshold",
                  "gamma")
FIELDS = frozenset({*_REGION_FIELDS, "compute"})  # what validate accepts (all required)
FULL, REGION_CAPTURE, COMPACT = "full", "region_capture", "compact"
OFF = RefReuseSettings("sigma", budget=0.0)
# RegionController.report, as the trace keeps it; the worker's settings payload (settings_payload)
REPORT_KEYS = ("full_from", "skip_reason", "n", "rows", "cols", "decision", "refresh_at", "fallback_steps")
# how far a trace's edited_fraction may lie from edited_tokens / n (summarize): region_e.partition takes it as an
# fp32 mean, off the exact ratio by its rounding (<= 3e-8 on grids of ~4096 tokens that are no power of two), while
# one token more or less moves it by 1/n >= 6e-5 for n <= 16384
EDITED_FRACTION_TOL = 1e-6
PAYLOAD_KEYS = frozenset({"settings", "num_steps", "ref_reuse", "uncond_ranges", "fn_blocks", "cache_dit"})

SPEC = SectionSpec(SECTION, fields=FIELDS, settings_env=SETTINGS_ENV, tags=(
    Tag("token", "region_omni with compute region or freeze (RegionE on vLLM-Omni)",
        off=lambda raw: raw.get("compute") == "dense"),))


@dataclass(frozen=True)
class RegionOmniSettings:
    region: region_e.RegionESettings
    compute: str
    num_steps: int

    @property
    def partition_step(self) -> int:
        """The 0-based step after which the region is partitioned (RegionE's ARP step)."""
        return self.region.warmup_step - 1

    @property
    def refresh_from(self) -> int:
        """The 0-based step from which the first computed cond call is the refresh."""
        return self.region.refresh_step[0] - 1

    @property
    def smooth_from(self) -> int:
        """The first 0-based step of the dense smoothing stage."""
        return self.num_steps - self.region.post_step

    def owns(self, j: int) -> bool:
        """Whether the region decides the calls of grid step j (the partition step and the window)."""
        return self.partition_step <= j < self.smooth_from

    def to_dict(self) -> dict[str, Any]:
        """The section this was validated from."""
        region = self.region.to_dict()
        return {**{key: region[key] for key in _REGION_FIELDS}, "compute": self.compute}


def validate(raw: dict[str, Any], num_steps: int) -> RegionOmniSettings:
    """The settings of a ``region_omni`` section for a run of num_steps; ValueError on anything else."""
    if not isinstance(raw, dict):
        raise ValueError(f"{SECTION} must be a dict, got {type(raw).__name__}")
    unknown, missing = set(raw) - FIELDS, FIELDS - set(raw)
    if unknown or missing:
        raise ValueError(f"{SECTION} takes exactly {sorted(FIELDS)}; unknown {sorted(unknown)}, "
                         f"missing {sorted(missing)}")
    compute = raw["compute"]
    if not isinstance(compute, str) or compute not in COMPUTES:
        raise ValueError(f"{SECTION}.compute must be one of {list(COMPUTES)}, got {compute!r}")
    if not is_number(raw["cache_threshold"], 0) or raw["gamma"] is not None:
        raise ValueError(f"{SECTION} needs cache_threshold 0 and gamma null, got {raw['cache_threshold']!r} and "
                         f"{raw['gamma']!r}: AVDCache is not ported (cache-dit TaylorSeer does the temporal caching)")
    refresh = raw["refresh_step"]
    if not isinstance(refresh, list) or len(refresh) != 1:
        raise ValueError(f"{SECTION}.refresh_step must hold one 1-based step number (one refresh), got {refresh!r}")
    try:
        region = region_e.RegionESettings.from_config({key: raw[key] for key in _REGION_FIELDS}, num_steps)
    except ValueError as exc:  # RegionESettings names a field region_e.<field>; the user's key is region_omni.<field>
        message, prefix = str(exc), "region_e."
        raise ValueError(f"{SECTION}.{message.removeprefix(prefix)}" if message.startswith(prefix)
                         else f"{SECTION}: {message}") from exc
    return RegionOmniSettings(region, compute, num_steps)


def region_mode(settings: RegionOmniSettings, step: int, active: bool, refresh: bool) -> str:
    """The mode of a computed call at a region-owned step: full when the region does not handle the request
    (``active`` False); at the partition step and the refresh (``refresh``) region_capture, or full under freeze; at
    the other window steps compact under region, else full."""
    if not settings.owns(step):
        raise ValueError(f"{SECTION}: step {step} is not a region-owned step "
                         f"({settings.partition_step} <= step < {settings.smooth_from})")
    if not active:
        return FULL
    if step == settings.partition_step or refresh:
        return FULL if settings.compute == "freeze" else REGION_CAPTURE
    return COMPACT if settings.compute == "region" else FULL


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_guidance(settings: RegionOmniSettings, guidance: Any) -> None:
    """Refuse a guidance_omni section other than exactly {"uncond_ranges": [[0, k]]} with 1 <= k <= the refresh
    step: the refresh computes the cond branch alone, after the last guided step k - 1."""
    shape = '{"uncond_ranges": [[0, k]]}'
    if not isinstance(guidance, dict):
        raise ValueError(f"{SECTION} needs a guidance_omni section {shape}, got {type(guidance).__name__}")
    unknown, missing = set(guidance) - {"uncond_ranges"}, {"uncond_ranges"} - set(guidance)
    if unknown or missing:
        raise ValueError(f"{SECTION} needs guidance_omni to be exactly {shape} (no CFG cache: every step after the "
                         f"cut must be the positive branch's prediction); unknown {sorted(unknown)}, "
                         f"missing {sorted(missing)}")
    ranges = guidance["uncond_ranges"]
    if not (isinstance(ranges, (list, tuple)) and len(ranges) == 1 and isinstance(ranges[0], (list, tuple))
            and len(ranges[0]) == 2 and all(_is_int(edge) for edge in ranges[0]) and ranges[0][0] == 0):
        raise ValueError(f"{SECTION} needs guidance_omni.uncond_ranges [[0, k]] (one range from step 0), "
                         f"got {ranges!r}")
    k, last = ranges[0][1], settings.refresh_from
    if k < 1:
        raise ValueError(f"{SECTION} needs guidance_omni.uncond_ranges [[0, k]] with 1 <= k, got {ranges!r}")
    if k > last:
        raise ValueError(f"{SECTION}: the refresh (cond only, from step {last}) must come after the last guided "
                         f"step: guidance_omni.uncond_ranges [[0, k]] needs k <= {last}, got {ranges!r}")


# --- the region controller ------------------------------------------------------------------------------------------
def _block_inputs(args: tuple, kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """A block's (encoder_hidden_states, hidden_states), its output order, from its arguments (positional or
    keyword)."""
    hidden = args[0] if args else kwargs["hidden_states"]
    encoder = args[1] if len(args) > 1 else kwargs["encoder_hidden_states"]
    return encoder, hidden


class RegionController:
    """Per-request RegionE state of one patched pipeline, driven by reference reuse's controller (the protocol of
    ``RefReuseController.region``) and by the scheduler wrapper of ``attach`` (``velocity`` before the scheduler step,
    ``after_step`` after it, ``steps_seen`` counted there).

    Per request: ``reset`` twice (``([], 0)`` from reference reuse's forward wrapper, then the scheduler's grid at the
    first step; only a tracked request gets the second), per transformer call ``begin_call``, ``mode`` at its first
    computing block (owned steps only), ``run_block`` per block from Fn on, ``end_call`` with the record before it is
    kept; ``free(branch)`` with reference reuse's (it may run twice for a branch). ``inputs`` of ``begin_call`` are the
    call's live transformer kwargs: never written, and only a copy of the reference rows is kept.

    State (all cleared by ``reset``): ``sigmas``; ``n``, ``rows``, ``cols`` of the target; ``full_from`` (the first
    step of the full path; 0 for an image that cannot be partitioned) and ``skip_reason``; ``reference`` (step 3's
    reference latents until the partition); ``edited``, ``unedited``, ``context_rows`` (the unedited target rows and
    every reference row: what the refresh captures) and ``decision`` (the partition's info and ``edited_tokens``);
    ``refresh_at``; ``frozen`` (the velocity of the unedited rows the walk uses); ``kv`` / ``kv_step`` (per branch, the
    region cache per block and the step it was captured at); ``partition_computed`` (per branch, whether its call at
    the partition step computed); ``smooth_cached`` (per smoothing step, whether its cond call was cached);
    ``fallback_steps``; ``steps_seen``."""

    def __init__(self, settings: RegionOmniSettings) -> None:
        self.settings = settings
        self.reset([], 0)

    def reset(self, sigmas: Sequence[float], num_steps: int) -> None:
        """Start a request: the empty grid, or the request's own, which must be the settings' step count."""
        if num_steps not in (0, self.settings.num_steps):
            raise RuntimeError(f"{SECTION}: the request runs {num_steps} steps, the settings were validated for "
                               f"{self.settings.num_steps} (the plan's stage boundaries are steps of that grid)")
        if num_steps and len(sigmas) != num_steps + 1:
            raise RuntimeError(f"{SECTION}: {len(sigmas)} sigmas for {num_steps} steps; the partition needs the "
                               "sigma after the last step")
        self.sigmas = [float(sigma) for sigma in sigmas]
        self.n = self.rows = self.cols = 0
        self.full_from: int | None = None
        self.skip_reason: str | None = None
        self.reference: Any = None
        self.edited: Any = None
        self.unedited: Any = None
        self.context_rows: Any = None
        self.frozen: Any = None
        self.decision: dict[str, Any] = {}
        self.refresh_at: int | None = None
        self.kv: dict[str, dict[int, Any]] = {branch: {} for branch in BRANCHES}
        self.kv_step: dict[str, int | None] = dict.fromkeys(BRANCHES)
        self.partition_computed: dict[str, bool] = {}
        self.smooth_cached: dict[int, bool] = {}
        self.fallback_steps: list[int] = []
        self.steps_seen = 0
        self._checked = False  # the image was checked at the request's first call

    def _check_image(self, call: CallContext, inputs: dict[str, Any]) -> None:
        img_shapes, hidden = inputs["img_shapes"], inputs["hidden_states"]
        shapes = img_shapes[0]
        self.n = call.n
        _, self.rows, self.cols = shapes[0]
        if len(img_shapes) != 1:
            reason = f"batch size must be 1, img_shapes holds {len(img_shapes)} images"
        elif len(shapes) != 2 or tuple(shapes[1]) != tuple(shapes[0]):
            reason = f"needs exactly one reference image on the target grid, got {[tuple(s) for s in shapes]}"
        elif hidden.shape[0] != 1:
            reason = f"batch size must be 1, hidden_states holds {hidden.shape[0]}"
        elif call.layout[1] != 2 * call.n:
            reason = (f"needs the image rows to be the target and one reference on its grid (2 x {call.n}), "
                      f"hidden_states holds {call.layout[1]}")
        else:
            return
        self.full_from, self.skip_reason = 0, reason

    def begin_call(self, call: CallContext, inputs: dict[str, Any]) -> None:
        """At the request's first call, whether the image can be partitioned; at the partition step's cond call, a copy
        of the reference latents (rows n..2n of the image stream)."""
        if not self._checked:
            self._checked = True
            self._check_image(call, inputs)
        if call.step == self.settings.partition_step and call.branch == "cond" and self.full_from is None:
            self.reference = inputs["hidden_states"][:, self.n:2 * self.n].clone()

    def mode(self, call: CallContext) -> str:
        """The mode of a computed call at an owned step. The first computed cond call from refresh_from on is the
        refresh (``refresh_at``); a region_capture call captures into its branch's region cache."""
        s = self.settings
        active = self.full_from is None or call.step < self.full_from
        refresh = active and call.branch == "cond" and call.step >= s.refresh_from and self.refresh_at is None
        if refresh:
            self.refresh_at = call.step
        mode = region_mode(s, call.step, active, refresh)
        if mode == REGION_CAPTURE:
            call.capture = True
            self.kv_step[call.branch] = call.step
        return mode

    def _kv(self, call: CallContext, index: int) -> Any:
        cache = self.kv[call.branch]
        if index not in cache:
            raise RuntimeError(f"{SECTION}: {call.branch} block {index} has no region K/V (captured at step "
                               f"{self.kv_step[call.branch]}) for the {call.mode} call at step {call.step}")
        return cache[index]

    def run_block(self, index: int, call: CallContext, args: tuple, kwargs: dict[str, Any], original: Callable,
                  fns: rr.BlockFns) -> tuple[Any, dict[str, float]]:
        """One block (index >= Fn) of a computed owned call: (the block's output, notes for the call's record)."""
        if call.mode == FULL:
            return original(*args, **kwargs), {}
        if call.mode == REGION_CAPTURE:
            out = original(*args, **kwargs)
            if call.step == self.settings.partition_step:  # every image row: the edit region is not known yet
                self.kv[call.branch][index] = fns.capture_rows(args, kwargs, None, None)
            elif call.step == self.refresh_at:  # the unedited and reference rows, into the cache of step 3
                self.kv[call.branch][index] = fns.capture_rows(args, kwargs, self.context_rows,
                                                               self._kv(call, index))
            else:
                raise RuntimeError(f"{SECTION}: a region_capture call at step {call.step}, neither the partition "
                                   f"step {self.settings.partition_step} nor the refresh {self.refresh_at}")
            return out, {}
        if call.mode == COMPACT:
            kv = self._kv(call, index)
            if self.edited is None:
                raise RuntimeError(f"{SECTION}: a compact call at step {call.step} before the partition")
            if self.edited.numel() == 0:  # nothing to generate: the block passes its inputs on
                return _block_inputs(args, kwargs), {}
            out = fns.compact(args, kwargs, kv, self.edited)
            notes = {} if fns.compact_check is None else fns.compact_check(args, kwargs, self.edited, original)
            return out, notes
        raise RuntimeError(f"{SECTION}: block {index} of the {call.branch} call at step {call.step} has the mode "
                           f"{call.mode!r}, not one of the region's")

    def end_call(self, call: CallContext, record: dict[str, Any]) -> None:
        """Note what the scheduler wrapper reads (the partition step's computed flags, the smoothing steps' cached
        cond calls); an owned record gets ``edited`` (E once partitioned, else None) and its region cache's step."""
        s, step = self.settings, call.step
        if step == s.partition_step:
            self.partition_computed[call.branch] = bool(record["computed"])
        if call.branch == "cond" and step >= s.smooth_from:
            self.smooth_cached[step] = not record["computed"]
        if s.owns(step):
            record["edited"] = None if self.edited is None else int(self.edited.numel())
            if record["mode"] == COMPACT:
                record["kv_from_step"] = self.kv_step[call.branch]
            elif record["mode"] == REGION_CAPTURE:
                record["kv_from_step"] = step

    def free(self, branch: str) -> None:
        """Drop the branch's region cache (again is fine)."""
        self.kv[branch].clear()
        self.kv_step[branch] = None

    def velocity(self, step: int, noise_pred: Any) -> Any:
        """What the scheduler step gets: noise_pred, with the unedited rows replaced (out of place) by the frozen
        velocity at the window steps other than the refresh and at a smoothing step whose cond call was cached."""
        s = self.settings
        if s.compute == "dense" or self.full_from is not None or self.unedited is None:
            return noise_pred
        window = s.partition_step < step < s.smooth_from and step != self.refresh_at
        fallback = step >= s.smooth_from and self.smooth_cached.get(step, False)
        if fallback:
            self.fallback_steps.append(step)
        return noise_pred.index_copy(1, self.unedited, self.frozen) if window or fallback else noise_pred

    def after_step(self, step: int, noise_pred: Any, latents: Any) -> None:
        """After the scheduler step: the partition at the partition step (or the full path from the next step when
        one of its calls was cached), the refresh's velocity as the frozen one at the refresh."""
        import torch

        s = self.settings
        if self.full_from is not None:
            return
        if step == s.partition_step:
            if not all(self.partition_computed.values()):
                self.full_from, self.skip_reason = step + 1, "a transformer call of the partition step was cached"
                for branch in BRANCHES:
                    self.free(branch)
                self.reference = None
                return
            x0 = latents.float() + (self.sigmas[-1] - self.sigmas[step]) * noise_pred
            edited, unedited, _, info = region_e.partition(x0, self.reference, s.region.threshold, self.rows,
                                                          self.cols, s.region.erosion_dilation)
            self.edited, self.unedited, self.reference = edited, unedited, None
            self.context_rows = torch.cat([unedited, torch.arange(self.n, 2 * self.n, device=unedited.device)])
            self.decision = {**info, "edited_tokens": int(edited.numel())}
            self.frozen = noise_pred.index_select(1, unedited)
        elif step == self.refresh_at:
            self.frozen = noise_pred.index_select(1, self.unedited)

    def report(self) -> dict[str, Any]:
        """What the trace keeps of the request (``REPORT_KEYS``, JSON values): the full path (``full_from``,
        ``skip_reason``), the target grid, the partition's ``decision``, ``refresh_at`` and ``fallback_steps``."""
        return {"full_from": self.full_from, "skip_reason": self.skip_reason, "n": int(self.n), "rows": int(self.rows),
                "cols": int(self.cols), "decision": dict(self.decision), "refresh_at": self.refresh_at,
                "fallback_steps": list(self.fallback_steps)}


# --- the pipeline wrappers ------------------------------------------------------------------------------------------
_ORIGINALS = "_region_omni_originals"
_WRAPPED = ("forward", "scheduler_step_maybe_with_cfg")


def attach(pipeline: Any, settings: RegionOmniSettings, ref_reuse: RefReuseSettings | None,
           uncond_ranges: Sequence[Sequence[int]], fn_blocks: int,
           fns_factory: Callable[[Any, int], rr.BlockFns] | None = None, cache_dit: bool = False) -> None:
    """Hand the owned steps of the pipeline's reference-reuse controller to a new RegionController
    (``pipeline._region_omni_controller``) and replace scheduler_step_maybe_with_cfg and forward of the instance (the
    originals kept in ``pipeline._region_omni_originals``). Without ``ref_reuse`` (no ref_reuse_omni section) reference
    reuse is attached here first with ``OFF``, ``fns_factory`` and ``cache_dit``. With it, reference reuse must
    already be attached with those settings, uncond_ranges, fn_blocks and cache_dit (refused otherwise: the trace
    names what the dispatchers run); its dispatchers keep the block functions it was attached with, and
    ``fns_factory`` is not used. A tracked request carrying ``TRACE_ARG`` gets the trace (rank 0)."""
    uncond_ranges, fn_blocks = rr._check_plan(uncond_ranges, fn_blocks, cache_dit)
    payload = settings_payload(settings, ref_reuse, uncond_ranges, fn_blocks, cache_dit)
    existing = vars(pipeline).get("_ref_reuse_omni_controller")
    if ref_reuse is None:
        if existing is not None:
            raise RuntimeError(f"{SECTION}: reference reuse is already attached; without a ref_reuse_omni section "
                               f"the region attaches the block dispatcher itself, with the policy {OFF.to_dict()}")
        rr.attach(pipeline, OFF, uncond_ranges, fn_blocks, fns_factory, cache_dit)
    elif existing is None:
        raise RuntimeError(f"{SECTION} with a ref_reuse_omni section needs reference reuse attached first (the worker "
                           "installs ref_reuse_omni, then region_omni)")
    elif existing.settings != ref_reuse:
        raise RuntimeError(f"{SECTION}: reference reuse runs the settings {existing.settings.to_dict()}, the region "
                           f"was given {ref_reuse.to_dict()}")
    else:
        plan = {"uncond_ranges": uncond_ranges, "fn_blocks": fn_blocks, "cache_dit": cache_dit}
        running = vars(pipeline).get("_ref_reuse_omni_plan") or {}
        differ = [key for key in plan if running.get(key) != plan[key]]
        if differ:
            raise RuntimeError(f"{SECTION}: reference reuse runs "
                               + ", ".join(f"{key} {running.get(key)!r}" for key in differ)
                               + ", the region was given " + ", ".join(f"{plan[key]!r}" for key in differ)
                               + " (the worker installs both from the backend's one plan)")
    controller = pipeline._ref_reuse_omni_controller
    region = RegionController(settings)
    originals = omni_patch.keep_originals(pipeline, _ORIGINALS, _WRAPPED)

    def scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                      generator=None):
        j = controller.step
        if j is None:  # an untracked request (the warm-up): reference reuse began no step
            return originals["scheduler_step_maybe_with_cfg"](noise_pred, t, latents, do_true_cfg,
                                                              per_request_scheduler, generator)
        index = pipeline.scheduler.step_index
        if index not in (None, j):
            raise RuntimeError(f"{SECTION}: scheduler step_index {index} != step {j} of the request")
        out = originals["scheduler_step_maybe_with_cfg"](region.velocity(j, noise_pred), t, latents, do_true_cfg,
                                                         per_request_scheduler, generator)
        region.after_step(j, noise_pred, latents)
        region.steps_seen += 1
        return out

    def forward(req, *args, **kwargs):
        try:
            result = originals["forward"](req, *args, **kwargs)
            if controller.step is not None:  # a tracked request
                total = len(pipeline.scheduler.timesteps)
                if region.steps_seen != total:
                    raise RuntimeError(f"{SECTION} saw {region.steps_seen} of {total} scheduler steps; refusing a "
                                       "partial run")
                rank, world_size = omni_patch.distributed()
                report = {"num_steps": total, "sigmas": list(controller.sigmas), "records": list(controller.records),
                          "world_size": world_size, "region": region.report()}
                omni_patch.write_trace(req, TRACE_ARG, payload, report, rank)
            return result
        finally:  # the request's last call frees them; a request that raised must not hold them (~12 GB at 1024^2)
            for branch in BRANCHES:
                region.free(branch)

    pipeline.scheduler_step_maybe_with_cfg = scheduler_step_maybe_with_cfg
    pipeline.forward = forward
    controller.region = region
    # what the block functions' refusals name: the region alone runs reference reuse's dispatcher with OFF
    controller.sections = (SECTION,) if ref_reuse is None else (rr.SECTION, SECTION)
    pipeline._region_omni_controller = region


# --- the worker plumbing --------------------------------------------------------------------------------------------
_MARKER = "_region_omni_original"


def settings_payload(settings: RegionOmniSettings, ref_reuse: RefReuseSettings | None,
                     uncond_ranges: Sequence[Sequence[int]], fn_blocks: int, cache_dit: bool) -> dict[str, Any]:
    """What the backend exports for the worker (``PAYLOAD_KEYS``): the section, the step count it was validated for,
    reference reuse's settings (None without a ref_reuse_omni section: the dispatcher runs ``OFF``), guidance's
    uncond_ranges, cache-dit's Fn (1 without cache-dit) and whether cache-dit is on."""
    ranges, fn_blocks = rr._check_plan(uncond_ranges, fn_blocks, cache_dit)
    return {"settings": settings.to_dict(), "num_steps": settings.num_steps,
            "ref_reuse": None if ref_reuse is None else ref_reuse.to_dict(), "uncond_ranges": ranges,
            "fn_blocks": fn_blocks, "cache_dit": cache_dit}


def activate(payload: dict[str, Any], backend_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export the settings payload for the worker and return Omni kwargs that load the patch."""
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, payload, backend_kwargs, environ)


def install_from_env(environ: dict[str, str] | None = None, pipeline_cls: type | None = None) -> dict[str, Any] | None:
    """In a diffusion worker: patch every pipeline built from now on with the settings payload in the environment,
    validated again (the section for its step count, reference reuse's settings, the plan, the guidance check);
    returns the payload, None without one. Reference reuse's install runs first (with a ref_reuse_omni section)."""
    raw = (os.environ if environ is None else environ).get(SETTINGS_ENV)
    if not raw:
        return None
    payload = json.loads(raw)
    if not isinstance(payload, dict) or set(payload) != PAYLOAD_KEYS:
        raise ValueError(f"{SETTINGS_ENV} must hold exactly {sorted(PAYLOAD_KEYS)}, got {payload!r}")
    num_steps = payload["num_steps"]
    if not _is_int(num_steps) or num_steps < 1:
        raise ValueError(f"{SETTINGS_ENV}: num_steps must be an integer >= 1, got {num_steps!r}")
    settings = validate(payload["settings"], num_steps)
    ref_reuse = None if payload["ref_reuse"] is None else rr.validate(payload["ref_reuse"])
    cache_dit = payload["cache_dit"]
    ranges, fn_blocks = rr._check_plan(payload["uncond_ranges"], payload["fn_blocks"], cache_dit)
    check_guidance(settings, {"uncond_ranges": ranges})
    omni_patch.install_init_hook(
        pipeline_cls, _MARKER,
        lambda pipeline: attach(pipeline, settings, ref_reuse, ranges, fn_blocks, cache_dit=cache_dit))
    return payload


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace(SECTION, trace_path)


# --- the summary ----------------------------------------------------------------------------------------------------
def _refused(why: str) -> RuntimeError:
    return RuntimeError(f"{SECTION} trace refused: {why}")


def _full_from(settings: RegionOmniSettings, records: list[dict[str, Any]],
               region_report: dict[str, Any]) -> int | None:
    """The report's full_from, refused unless the run gives it: None (partitioned, no skip_reason), 0 (an image the
    region cannot partition; a cached call at the partition step changes nothing then) or partition_step + 1 (an image
    it could partition, a call of the partition step cached), both with a skip_reason."""
    s, full_from, reason = settings, region_report["full_from"], region_report["skip_reason"]
    after = s.partition_step + 1
    cached = [r["branch"] for r in records if r["step"] == s.partition_step and not r["computed"]]
    if not (full_from is None or (_is_int(full_from) and full_from in (0, after))):
        raise _refused(f"full_from {full_from!r} is none of None (partitioned), 0 (an image the region cannot "
                       f"partition) and {after} (a cached call at the partition step {s.partition_step})")
    if (full_from is None) != (reason is None):
        raise _refused(f"skip_reason {reason!r} with full_from {full_from!r}: a request on the full path says why, a "
                       "partitioned one has no skip_reason")
    if cached and full_from not in (0, after):
        raise _refused(f"the {' and '.join(cached)} call of the partition step {s.partition_step} was cached, "
                       f"full_from is {full_from!r}, not {after} (the full path from the next step)")
    if full_from == after and not cached:
        raise _refused(f"full_from {after} without a cached call at the partition step {s.partition_step}")
    return full_from


def summarize(records: list[dict[str, Any]], guidance_report: dict[str, Any], settings: RegionOmniSettings,
              ref_reuse: RefReuseSettings | None, sigmas: Sequence[float], num_steps: int,
              uncond_ranges: list[list[int]], region_report: dict[str, Any]) -> dict[str, Any]:
    """The request's region report, refused (``region_omni trace refused``) unless the records agree with the plan.

    First reference reuse's summary (``calls``): the records against the guidance trace and, outside the owned steps,
    its policy (``ref_reuse`` or ``OFF``). The report's grid must hold its tokens (rows x cols = n, integers) and a
    partitioned request's decision must add up: edited_tokens in [0, n], edited_fraction = edited_tokens / n to within
    ``EDITED_FRACTION_TOL`` (rho feeds the speed re-simulation). Then a replay of the owned records in order: the region
    runs while ``full_from`` (checked against the partition step's computed flags, ``_full_from``) has not come; the
    refresh is the first computed cond record from refresh_from on while it runs; each computed record's mode is
    ``region_mode``'s and a cached one's ``cached``; ``captured`` is set exactly on region_capture; ``kv_from_step`` is
    the record's own step at a region_capture, at a compact the refresh step for a cond call after it and the partition
    step otherwise, None for full and cached; ``edited`` is E after the partition step of a partitioned request, else
    None. The report's refresh step must be the replay's, and ``fallback_steps`` the smoothing steps whose cond call was
    cached (none under ``compute: dense`` or on the full path).

    Returns ``eligible`` (False only for an image the region cannot partition; a request whose partition step was
    cached is eligible, with its skip_reason), ``skip_reason``, the partition's ``edited_fraction`` and
    ``edited_tokens`` (None unpartitioned), ``refresh_step``, ``fallback_steps``, ``modes`` (counts over the owned
    records), ``calls`` and, from the env-gated math check, the largest ``math_check_*`` value of each key over the
    owned records (the compact check's)."""
    s = settings
    calls = rr.summarize(records, guidance_report, ref_reuse or OFF, sigmas, num_steps, uncond_ranges, owned=s.owns)
    if not isinstance(region_report, dict) or set(region_report) != set(REPORT_KEYS):
        raise _refused(f"the region's report must hold exactly {list(REPORT_KEYS)}, got {region_report!r}")
    full_from = _full_from(s, records, region_report)
    n, rows, cols = region_report["n"], region_report["rows"], region_report["cols"]
    if not (all(_is_int(value) for value in (n, rows, cols)) and rows * cols == n):
        raise _refused(f"rows {rows!r} x cols {cols!r} is not n {n!r}: the target grid holds the n target tokens")
    decision, partitioned = region_report["decision"], full_from is None
    edited = decision.get("edited_tokens") if isinstance(decision, dict) else None
    if (partitioned and not _is_int(edited)) or (not partitioned and decision != {}):
        raise _refused(f"the decision {decision!r} with full_from {full_from!r}: a partitioned request has its "
                       "edited_tokens, one on the full path no decision")
    if partitioned:
        if not 0 <= edited <= n:
            raise _refused(f"edited_tokens {edited} is outside [0, n {n}]")
        fraction = decision.get("edited_fraction")
        if not (_is_number(fraction) and n > 0 and abs(fraction - edited / n) <= EDITED_FRACTION_TOL):
            raise _refused(f"edited_fraction {fraction!r} is not edited_tokens / n = {edited} / {n} = "
                           f"{edited / n if n else None!r} (to within {EDITED_FRACTION_TOL}); the speed re-simulation "
                           "reads it")
    refresh_at = None
    modes = dict.fromkeys((FULL, REGION_CAPTURE, COMPACT, rr.CACHED), 0)
    out: dict[str, Any] = {}
    for record in records:
        j, branch = record["step"], record["branch"]
        if not s.owns(j):
            continue
        active = full_from is None or j < full_from
        if record["computed"]:
            refresh = active and branch == "cond" and j >= s.refresh_from and refresh_at is None
            if refresh:
                refresh_at = j
            mode = region_mode(s, j, active, refresh)
        else:
            mode = rr.CACHED
        if mode == REGION_CAPTURE:
            origin = j
        elif mode == COMPACT:
            origin = refresh_at if branch == "cond" and refresh_at is not None and j > refresh_at else s.partition_step
        else:
            origin = None
        want = {"mode": mode, "captured": mode == REGION_CAPTURE, "kv_from_step": origin,
                "edited": edited if partitioned and j > s.partition_step else None}
        for key, value in want.items():
            if key not in record or record[key] != value:
                raise _refused(f"step {j} {branch} {key} is {record.get(key, 'absent')!r}, the region's plan "
                               f"({s.to_dict()}; full_from {full_from}, refresh {refresh_at}) gives {value!r}")
        modes[mode] += 1
        for key, value in record.items():  # the compact math check (env-gated): the request's largest errors
            if key.startswith(rr.MATH_CHECK_PREFIX):
                out[key] = rr._largest(out.get(key), value)
    if region_report["refresh_at"] != refresh_at:
        raise _refused(f"the region says the refresh was at step {region_report['refresh_at']!r}, the first computed "
                       f"cond call from step {s.refresh_from} while the region runs is at {refresh_at!r}")
    fallback = [] if s.compute == "dense" or not partitioned else [
        r["step"] for r in records if r["branch"] == "cond" and r["step"] >= s.smooth_from and not r["computed"]]
    if region_report["fallback_steps"] != fallback:
        raise _refused(f"fallback_steps {region_report['fallback_steps']!r}, the cached cond calls of the smoothing "
                       f"steps from {s.smooth_from} give {fallback!r} (none under compute dense or on the full path)")
    return {"eligible": full_from != 0, "skip_reason": region_report["skip_reason"],
            "edited_fraction": decision.get("edited_fraction"), "edited_tokens": decision.get("edited_tokens"),
            "refresh_step": refresh_at, "fallback_steps": fallback, "modes": modes, "calls": calls, **out}


def summarize_telemetry(telemetry: dict[str, Any], expected: dict[str, Any], guidance_report: dict[str, Any],
                        settings: RegionOmniSettings, ref_reuse: RefReuseSettings | None,
                        uncond_ranges: Sequence[Sequence[int]], num_steps: int, num_gpus: int) -> dict[str, Any]:
    """The request's report, refused unless the worker ran the settings payload ``expected`` (what the backend
    exported) over num_steps steps on num_gpus ranks; then ``summarize`` over the trace's records, sigmas and region
    report, ``guidance_report`` being the guidance trace's raw report."""
    report = telemetry["report"]
    if telemetry.get("settings") != expected:
        raise RuntimeError(f"{SECTION} trace does not match the config: expected settings {expected}, the worker ran "
                           f"{telemetry.get('settings')}")
    if report.get("world_size") != num_gpus:
        raise RuntimeError(f"{SECTION} trace world size {report.get('world_size')} != num_gpus {num_gpus}")
    if report.get("num_steps") != num_steps:
        raise RuntimeError(f"{SECTION} trace has {report.get('num_steps')} steps, the request {num_steps}")
    return summarize(report["records"], guidance_report, settings, ref_reuse, report["sigmas"], num_steps,
                     [list(r) for r in uncond_ranges], report["region"])
