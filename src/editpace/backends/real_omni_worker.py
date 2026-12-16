"""Diffusion-worker entry point for the vLLM-Omni loop patches (real_omni, guidance_omni, ref_reuse_omni,
region_omni, solver_omni, shift_omni).

vLLM-Omni resolves worker_extension_cls by importing this module inside each
spawned diffusion worker, before the pipeline is built. Importing it

* serialises writes to the worker's result MessageQueue (omni_worker_lock);
* wraps QwenImageEditPlusPipeline.__init__ with the ReAL settings in
  QWEN_REAL_CONFIG, if any, so the pipeline this worker builds is hooked;
* does the same with the guidance-truncation settings in
  QWEN_GUIDANCE_OMNI_CONFIG, if any; with their teacache_branch flag (TeaCache
  on one GPU, no ReAL) the guidance wrappers also set transformer.do_true_cfg
  per step and record TeaCache's state per call, with their cachedit_branch
  flag (cache-dit or its TaylorSeer mode on one GPU, no ReAL, no solver) they
  turn cache-dit's separate-CFG mode off for each conditional-only call and
  record cache-dit's state and step per call (guidance_omni);
* and with the solver settings in QWEN_FLOW_SOLVER_OMNI_CONFIG, if any
  (solver_omni: UniPC or Euler in place of the scheduler update).

The worker installs the patches in the order shift, ref_reuse, region, ReAL,
guidance, solver. A later install_init_hook wraps outside an earlier one, so each
patch attaches its instance wrappers after those installed before it, outside
them: the solver attaches last. The backend exports the ReAL and
guidance-truncation settings together only on one GPU with a ReAL barrier at every
guidance switch. Their order is load-bearing then: guidance, installed after ReAL,
attaches its instance wrappers after ReAL's and they sit outside them. Guidance
then sees every grid index of diffuse and decides the mode by it (its step count
is the scheduler index), and ReAL's wrapper inside skips the model or calls it
with that flag. The other order would count model calls; guidance's
scheduler-index check refuses it at the first evaluated index after a skip.

Reference reuse (ref_reuse_omni, settings in QWEN_REF_REUSE_OMNI_CONFIG) is installed before both, so it is inside
them (only the shift is inside it): its pipeline wrappers see guidance's decision for each step (do_true_cfg) and the
transformer calls under it, with guidance's wrappers outside. The backend exports it only with guidance truncation on
one GPU, with cache-dit or none, never with the solver; it attaches its block dispatchers at the first forward,
after region compile. With ReAL it is exported only with guidance
truncation, no cache and no region; inside ReAL its
wrapper sees only the grid indices ReAL evaluates (lookaheads included, so reuse shapes what ReAL measures, by design)
and takes each one from the scheduler's step_index, as the payload's real_steps flag tells it.

RegionE (region_omni, settings in QWEN_REGION_OMNI_CONFIG) is installed right after reference reuse, so its wrappers
(scheduler_step_maybe_with_cfg and forward) sit outside reference reuse's and inside guidance's: it hands the region
the calls of its steps through reference reuse's controller, which must already be attached (with the same plan: the
backend exports both from one plan); without a ref_reuse_omni payload it attaches reference reuse itself with the
never-reuse policy region_omni.OFF. The backend exports it under the same rules as reference reuse, with guidance
truncation exactly [[0, k]] ending by the refresh.

The solver is installed last, never with ReAL (the backend refuses the pair: both
replace the scheduler update). It wraps scheduler_step_maybe_with_cfg, which guidance
does not wrap, and forward outside guidance's; its restarts are the grid indices where
the guidance mode switches, and it keeps the pipeline's scheduler stepping, so the
guidance patch's scheduler-index check holds.

The sigma shift (shift_omni, settings in QWEN_SIGMA_SHIFT_OMNI_CONFIG) is installed first of all, so it is the
innermost. It alone wraps prepare_timesteps, which no other patch wraps, so the order does not change the grid or the
result; innermost, its forward ends first, so it checks and records the request's grid before the patches outside it
finish theirs. The backend exports it on one GPU only, never with ReAL, the solver, MagCache or a compute reducer.
"""
from __future__ import annotations

from . import guidance_omni, ref_reuse_omni, region_omni, shift_omni, solver_omni
from .omni_worker_lock import install_result_queue_lock
from .real_omni import install_from_env

install_result_queue_lock()
INSTALLED_SHIFT = shift_omni.install_from_env()  # first: innermost; it alone wraps prepare_timesteps
INSTALLED_REF_REUSE = ref_reuse_omni.install_from_env()  # reference reuse next: inside guidance (and ReAL)
INSTALLED_REGION = region_omni.install_from_env()  # the region on reference reuse's controller: outside it
INSTALLED_SETTINGS = install_from_env()  # ReAL (never with the region): outside reference reuse
INSTALLED_GUIDANCE = guidance_omni.install_from_env()  # guidance after ReAL: outside it
INSTALLED_SOLVER = solver_omni.install_from_env()  # the solver last: its forward outside guidance's


class RealOmniWorkerExtension:
    """Empty mixin; the imports above are the extension's whole effect."""
