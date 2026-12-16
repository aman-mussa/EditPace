"""region_omni: RegionE (arXiv 2510.25590) on vLLM-Omni for Qwen-Image-Edit-2511 (backends/region_omni.py).

SettingsTest pins the torch-free part: the section's settings, the 16-step plan of the main section (partition 3,
window 4-13 with the refresh from step 8, smoothing 14-15), the mode of an owned call by ``compute``, the guidance
check and the never-reuse policy the dispatcher runs when the config has no ref_reuse_omni section. The sigma grid,
guidance ranges and layout are those of test_ref_reuse_omni (the design's table).

RegionRunTest runs the region controller, its scheduler wrapper and attach on a fake of vLLM-Omni's loop on float64
tensors (a 4 x 4 target grid, one reference on the same grid, 3 text rows, 4 channels) under the real guidance and
reference-reuse wrappers, with cache-dit's skip pattern of the design's table and fake block functions; the partition
is patched to fixed edited rows unless a test says otherwise.

TraceTest and SummarizeTest run the same loop with the region's trace path, read the trace back and summarize it (the
guidance trace's report built from the recorded calls, as in test_ref_reuse_omni); WorkerSettingsTest covers the
settings payload, its export and its install in the worker.

RegionBackendTest runs VllmOmniBackend on the fake vllm_omni of the stack tests with stack_omni:s16_first8_taylorseer
plus the section (and ref_reuse_omni's): the refusals before any export, the exported payload, a config without the
section unchanged, and the request's traces (written by a fake worker from a RegionRunTest run) summarized into the
metrics. WorkerImportTest imports the worker extension with the three payloads: reference reuse, then the region, then
guidance.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:  # pragma: no cover - the Mac and CI have CPU torch
    torch = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editpace import region_e  # noqa: E402
from editpace.backends import compute_reducers, magcache_qwen, omni_patch, shift_omni, solver_omni  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import ref_reuse_omni as rr  # noqa: E402
from editpace.backends import region_omni as reo  # noqa: E402
from editpace.backends import vllm_omni_backend as omni  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from test_ref_reuse_omni import (COND_COMPUTED, LAYOUT, RANGES, RULES, STEPS, UNCOND_COMPUTED, S,  # noqa: E402
                                 guidance_report, guided, plan_computes, request, run_request)
from test_stack_omni import _FakeOmniTest  # noqa: E402
from helpers import built  # noqa: E402

RE_P = {"warmup_step": 4, "refresh_step": [9], "post_step": 2, "threshold": 0.8, "erosion_dilation": True,
        "cache_threshold": 0.0, "gamma": None, "compute": "region"}


class SettingsTest(unittest.TestCase):
    def test_the_main_section_gives_the_16_step_plan(self) -> None:
        s = reo.validate(RE_P, 16)
        self.assertEqual((s.partition_step, s.refresh_from, s.smooth_from), (3, 8, 14))
        self.assertEqual([j for j in range(16) if s.owns(j)], list(range(3, 14)))
        self.assertEqual(region_e.stage_plan(s.region, 16),
                         (["sts"] * 3 + ["arp"] + ["rags"] * 4 + ["refresh"] + ["rags"] * 5 + ["sms"] * 2, [8, 14]))
        self.assertEqual(s.to_dict(), RE_P)
        self.assertEqual(reo.validate(s.to_dict(), 16), s)

    def test_the_settings_keep_the_section_and_the_step_count(self) -> None:
        s = reo.validate({**RE_P, "threshold": 0.9, "compute": "freeze"}, 16)
        self.assertEqual((s.compute, s.num_steps, s.region.threshold, s.region.refresh_step), ("freeze", 16, 0.9, (9,)))
        self.assertIsInstance(s.to_dict()["refresh_step"], list)
        self.assertEqual(list(s.to_dict()), ["warmup_step", "refresh_step", "post_step", "threshold",
                                             "erosion_dilation", "cache_threshold", "gamma", "compute"])
        with self.assertRaises(AttributeError):  # frozen
            s.compute = "region"  # type: ignore[misc]

    def test_the_mode_table(self) -> None:
        want = {"dense": ("region_capture", "region_capture", "full"),
                "region": ("region_capture", "region_capture", "compact"), "freeze": ("full", "full", "full")}
        for compute, (partition, refresh, window) in want.items():
            with self.subTest(compute=compute):
                s = reo.validate({**RE_P, "compute": compute}, 16)
                self.assertEqual(reo.region_mode(s, 3, True, False), partition)
                self.assertEqual(reo.region_mode(s, 9, True, True), refresh)
                self.assertEqual(reo.region_mode(s, 5, True, False), window)
                self.assertEqual({reo.region_mode(s, j, False, j == 9) for j in (3, 5, 9)}, {"full"})

    def test_region_mode_refuses_a_step_the_region_does_not_own(self) -> None:
        s = reo.validate(RE_P, 16)
        for step in (0, 2, 14, 15):
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, r"^region_omni.*not a region-owned step"):
                    reo.region_mode(s, step, True, False)

    def test_validate_refuses_bad_sections(self) -> None:
        cases = [
            ("region", "must be a dict"),
            ({key: value for key, value in RE_P.items() if key != "gamma"}, "missing ['gamma']"),
            ({**RE_P, "rikv": True}, "unknown ['rikv']"),
            ({**RE_P, "compute": "sparse"}, "compute"),
            ({**RE_P, "cache_threshold": 0.03}, "AVDCache is not ported"),
            ({**RE_P, "gamma": [1.0] * 15}, "AVDCache is not ported"),
            ({**RE_P, "refresh_step": [9, 12]}, "refresh_step"),
            ({**RE_P, "refresh_step": [5]}, "refresh_step"),
            ({**RE_P, "warmup_step": 0}, "warmup_step"),
            ({**RE_P, "threshold": 1.5}, "threshold"),
        ]
        for section, reason in cases:
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, "^region_omni") as caught:
                    reo.validate(section, 16)
                self.assertIn(reason, str(caught.exception))
        # RegionESettings' errors name the user's key: region_omni.<field>, not region_e.<field>
        for section, message in (
                ({**RE_P, "refresh_step": [5]}, r"region_omni.refresh_step must lie in (5, 13]"),
                ({**RE_P, "warmup_step": 0}, "region_omni.warmup_step must be an integer >= 1"),
                ({**RE_P, "post_step": -1}, "region_omni.post_step must be an integer >= 0"),
                ({**RE_P, "threshold": 1.5}, "region_omni.threshold is a cosine similarity in [-1, 1]"),
                ({**RE_P, "erosion_dilation": 1}, "region_omni.erosion_dilation must be boolean")):
            with self.subTest(section=section):
                with self.assertRaises(ValueError) as caught:
                    reo.validate(section, 16)
                self.assertEqual(str(caught.exception), message)
                self.assertNotIn("region_e", str(caught.exception))

    def test_check_guidance_needs_one_range_from_0_that_ends_by_the_refresh(self) -> None:
        s = reo.validate(RE_P, 16)
        for ranges in ([[0, 8]], [[0, 3]], [[0, 1]]):
            with self.subTest(ranges=ranges):
                self.assertIsNone(reo.check_guidance(s, {"uncond_ranges": ranges}))
        cases = [
            ({"uncond_ranges": [[0, 9]]}, "refresh"),
            ({"uncond_ranges": [[0, 2], [4, 6]]}, "one range from step 0"),
            ({"uncond_ranges": [[1, 8]]}, "one range from step 0"),
            ({"uncond_ranges": []}, "one range from step 0"),
            ({"uncond_ranges": [[0, 0]]}, "1 <= k"),
            ({"uncond_ranges": [[0, 3]], "cfg_cache_end": 8}, "cfg_cache_end"),
            ({}, "missing ['uncond_ranges']"),
            (None, "guidance_omni"),
        ]
        for guidance, reason in cases:
            with self.subTest(guidance=guidance):
                with self.assertRaisesRegex(ValueError, "^region_omni") as caught:
                    reo.check_guidance(s, guidance)
                self.assertIn(reason, str(caught.exception))

    def test_check_guidance_reads_the_refresh_of_the_settings(self) -> None:
        s = reo.validate({**RE_P, "refresh_step": [11]}, 16)
        self.assertIsNone(reo.check_guidance(s, {"uncond_ranges": [[0, 10]]}))
        with self.assertRaisesRegex(ValueError, "^region_omni.*refresh"):
            reo.check_guidance(s, {"uncond_ranges": [[0, 11]]})

    def test_the_tag_is_token_unless_dense(self) -> None:
        (tag,) = reo.SPEC.tags
        self.assertEqual((reo.SPEC.key, reo.SPEC.fields, reo.SPEC.settings_env, tag.tag),
                         ("region_omni", frozenset(RE_P), "QWEN_REGION_OMNI_CONFIG", "token"))
        for compute, off in (("region", False), ("freeze", False), ("dense", True)):
            with self.subTest(compute=compute):
                self.assertIs(tag.off({**RE_P, "compute": compute}), off)

    def test_the_names_the_other_parts_use(self) -> None:
        self.assertEqual((reo.SECTION, reo.SETTINGS_ENV, reo.TRACE_ARG),
                         ("region_omni", "QWEN_REGION_OMNI_CONFIG", "region_omni_trace_path"))
        self.assertEqual(reo.COMPUTES, ("dense", "region", "freeze"))
        self.assertEqual(reo.FIELDS, frozenset(RE_P))
        self.assertEqual((reo.FULL, reo.REGION_CAPTURE, reo.COMPACT), ("full", "region_capture", "compact"))

    def test_off_never_reuses_and_never_captures(self) -> None:
        self.assertEqual(reo.OFF, rr.RefReuseSettings("sigma", budget=0.0))
        self.assertEqual(rr.validate(reo.OFF.to_dict()), reo.OFF)
        # the first call of a branch has no cache (j_r None); BranchState(-1) would read sigmas[-1]
        self.assertEqual(rr.decide(reo.OFF, rr.BranchState(), 0, S, guided, LAYOUT), "refresh")
        for j in range(1, 16):
            with self.subTest(j=j):
                self.assertEqual(rr.decide(reo.OFF, rr.BranchState(j - 1, LAYOUT), j, S, guided, LAYOUT), "refresh")
        for j in range(16):
            for branch in ("cond", "uncond"):
                with self.subTest(j=j, branch=branch):
                    self.assertFalse(rr.should_capture(reo.OFF, branch, j, S, 16, 7, guided))

    def test_the_module_imports_without_torch(self) -> None:
        code = ("import sys; sys.modules['torch'] = None; "
                f"sys.path.insert(0, {str(PROJECT_ROOT / 'src')!r}); "
                "import editpace.backends.region_omni")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


# --- the region on a fake vLLM-Omni loop over tensors ---------------------------------------------------------------
N_T = 16  # target tokens: the 4 x 4 grid
SHAPES = [[(1, 4, 4), (1, 4, 4)]]
EDITED = [1, 2, 5, 6, 9, 10]
N_TEXT, CHANNELS, N_BLOCKS = 3, 4, 60
WINDOW = range(4, 14)
UNEDITED = [i for i in range(N_T) if i not in EDITED]


def _in(j, ranges):
    return any(start <= j < end for start, end in ranges)


class TensorBlock:
    """A transformer block on tensors: the call goes Module.__call__ -> the instance's forward, as in torch."""

    def __init__(self, index):
        self.index, self.invocations, self.original_runs = index, 0, 0

    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        self.original_runs += 1
        return encoder_hidden_states, hidden_states * 1.001 + 0.001 * self.index

    def __call__(self, *args, **kwargs):
        self.invocations += 1
        return self.forward(*args, **kwargs)


class TensorTransformer:
    """cache-dit around the blocks with Fn 1 and Bn 0: block 0 always runs, the rest only when the call computes.
    Which (step, branch) call it is comes from its own call counter against the loop's plan."""

    def __init__(self, computes, fn=1):
        self.blocks = [TensorBlock(i) for i in range(N_BLOCKS)]
        self.transformer_blocks = self.blocks
        self.computes, self.fn = computes, fn
        self.plan, self.call_index = [], 0

    def __call__(self, hidden_states, encoder_hidden_states, img_shapes, **kwargs):
        step, branch = self.plan[self.call_index]
        self.call_index += 1
        computed = self.computes(step, branch)
        h, enc = hidden_states, encoder_hidden_states
        for block in self.blocks:
            if block.index < self.fn or computed:
                enc, h = block(h, enc, temb=None)
        return h


class EulerScheduler:
    """FlowMatchEulerDiscreteScheduler's step without its casts; logs what every step got."""

    def __init__(self, steps=STEPS):
        self.steps = steps
        self.set_timesteps()

    def set_timesteps(self):
        self.sigmas = (S + [0.0])[:self.steps] + [0.0]
        self.timesteps = [1000 * s for s in self.sigmas[:-1]]
        self.step_index = None
        self.log = []

    def step(self, model_output, timestep, sample, return_dict=False):
        i = self.step_index or 0
        self.log.append({"step": i, "sample": sample, "model_output": model_output})
        self.step_index = i + 1
        return (sample + (self.sigmas[i + 1] - self.sigmas[i]) * model_output,)


class TensorPipeline:
    """QwenImageEditPlusPipeline's loop in vLLM-Omni 0.26 on tensors: per step the transformer input is
    [latents; image latents], sequential CFG (cond first) sliced to the target rows and combined u + w (c - u),
    rescaled per token to ||c|| (cfg_parallel.py:162-176), then scheduler_step_maybe_with_cfg -> scheduler.step.
    ``on_call(step, branch)`` runs inside every transformer call; ``noise_preds`` keeps what the loop handed the
    scheduler wrapper."""

    def __init__(self, computes=plan_computes, shapes=SHAPES, steps=STEPS, ranges=RANGES):
        gen = torch.Generator().manual_seed(7)
        n_ref = sum(math.prod(shape) for shape in shapes[0][1:])
        self.initial_latents = torch.randn(1, N_T, CHANNELS, generator=gen, dtype=torch.float64)
        self.image_latents = torch.randn(1, n_ref, CHANNELS, generator=gen, dtype=torch.float64)
        self.cond_text = torch.randn(1, N_TEXT, CHANNELS, generator=gen, dtype=torch.float64)
        self.uncond_text = torch.randn(1, N_TEXT, CHANNELS, generator=gen, dtype=torch.float64)
        self.shapes, self.ranges = shapes, ranges
        self.scheduler = EulerScheduler(steps)
        self.od_config = SimpleNamespace(enforce_eager=True)  # no region compile: the blocks keep their own forward
        self.transformer = TensorTransformer(computes)
        self.on_call = None
        self.loop_step = self.loop_branch = None
        self.noise_preds = []

    def predict_noise(self, **kwargs):
        if self.on_call is not None:
            self.on_call(self.loop_step, self.loop_branch)
        return self.transformer(**kwargs)

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        self.loop_branch = "cond"
        cond = self.predict_noise(**positive_kwargs)[:, :output_slice]
        if not do_true_cfg:
            return cond
        self.loop_branch = "uncond"
        uncond = self.predict_noise(**negative_kwargs)[:, :output_slice]
        comb = uncond + true_cfg_scale * (cond - uncond)
        if cfg_normalize:
            comb = comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        return comb

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                      generator=None):
        return self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    def forward(self, req):
        self.scheduler.set_timesteps()
        self.noise_preds = []
        scale = req.sampling_params.true_cfg_scale or 4.0
        cfg = scale > 1 and req.negative
        steps = len(self.scheduler.timesteps)
        guided_steps = {j for j in range(steps) if _in(j, self.ranges)} if cfg else set()
        self.transformer.plan = [(j, b) for j in range(steps)
                                 for b in (("cond", "uncond") if j in guided_steps else ("cond",))]
        self.transformer.call_index = 0
        latents = self.initial_latents
        for j, t in enumerate(self.scheduler.timesteps):
            self.loop_step = j
            hidden = torch.cat([latents, self.image_latents], dim=1)
            positive = {"hidden_states": hidden, "encoder_hidden_states": self.cond_text, "img_shapes": self.shapes}
            negative = {"hidden_states": hidden, "encoder_hidden_states": self.uncond_text, "img_shapes": self.shapes}
            noise_pred = self.predict_noise_maybe_with_cfg(cfg, scale, positive, negative, True, latents.size(1))
            self.noise_preds.append(noise_pred)
            latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, cfg)
        return latents


class RegionLog:
    def __init__(self):
        self.captures, self.reuses, self.capture_rows, self.compacts = [], [], [], []


class RegionFns:
    """Block functions that leave a trace (BlockFns' fields): reference reuse's reuse / capture, and the region's
    capture_rows (a tag per call and block) and compact (the edited rows of the image stream + 2.0)."""

    check = compact_check = None

    def __init__(self, index, log, context):
        self.index, self.log, self.context = index, log, context

    def reuse(self, args, kwargs, kv, n):
        call = self.context()
        self.log.reuses.append({"step": call.step, "branch": call.branch, "index": self.index, "kv": kv})
        return args[1], args[0] + 0.5

    def capture(self, args, kwargs, n):
        call = self.context()
        self.log.captures.append({"step": call.step, "branch": call.branch, "index": self.index})
        return ("ref", call.branch, call.step, self.index)

    def capture_rows(self, args, kwargs, rows, cache):
        call = self.context()
        self.log.capture_rows.append({"step": call.step, "branch": call.branch, "index": self.index, "rows": rows,
                                      "cache": cache})
        return ("kv", call.branch, call.step, self.index)

    def compact(self, args, kwargs, kv, edited):
        call = self.context()
        self.log.compacts.append({"step": call.step, "branch": call.branch, "index": self.index, "kv": kv,
                                  "edited": edited})
        hidden = args[0]
        return args[1], hidden.index_copy(1, edited, hidden.index_select(1, edited) + 2.0)


def region_built(section=RE_P, rr_section=None, computes=plan_computes, shapes=SHAPES, steps=STEPS):
    """A tensor pipeline with, as in the worker, reference reuse (when rr_section), the region, then guidance."""
    log = RegionLog()
    pipeline = TensorPipeline(computes=computes, shapes=shapes, steps=steps)

    def factory(block, index):
        return RegionFns(index, log, lambda: pipeline._ref_reuse_omni_controller.current)

    ref_reuse = None if rr_section is None else rr.validate(rr_section)
    if ref_reuse is not None:
        rr.attach(pipeline, ref_reuse, RANGES, 1, factory)
    reo.attach(pipeline, reo.validate(section, STEPS), ref_reuse, RANGES, 1, factory)
    go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": RANGES}, STEPS))
    return pipeline, log


def guidance_only(computes=plan_computes, shapes=SHAPES):
    """The same loop with guidance alone: what the region must not change."""
    pipeline = TensorPipeline(computes=computes, shapes=shapes)
    go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": RANGES}, STEPS))
    return pipeline


@contextlib.contextmanager
def partitioned(edited=EDITED):
    """region_e.partition patched to the fixed edited rows; yields the list of its calls' arguments."""
    calls = []
    chosen = sorted(edited)

    def partition(x0, reference, threshold, rows, cols, erosion_dilation):
        calls.append({"x0": x0, "reference": reference, "rest": (threshold, rows, cols, erosion_dilation)})
        rest = [i for i in range(rows * cols) if i not in chosen]
        return (torch.tensor(chosen, dtype=torch.long), torch.tensor(rest, dtype=torch.long), None,
                {"edited_fraction": len(chosen) / (rows * cols)})

    with mock.patch.object(region_e, "partition", partition):
        yield calls


def owned_computed(pipeline, after=None):
    """The computed records of the steps the region owns (3-13), from step ``after + 1`` on when given."""
    return [r for r in pipeline._ref_reuse_omni_controller.records
            if r["computed"] and 3 <= r["step"] < 14 and (after is None or r["step"] > after)]


def unedited_velocity(pipeline, step, rows=UNEDITED):
    entry = next(e for e in pipeline.scheduler.log if e["step"] == step)
    return entry["model_output"].index_select(1, torch.tensor(rows))


@unittest.skipUnless(torch is not None, "needs torch")
class RegionRunTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(omni_patch, "distributed", return_value=(0, 1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_walk(self, pipeline, sources, rows=UNEDITED):
        """At every step of ``sources`` the rows' velocity is the one of step sources[step]."""
        for step, source in sources.items():
            with self.subTest(walk_step=step, source=source):
                self.assertTrue(torch.equal(unedited_velocity(pipeline, step, rows),
                                            unedited_velocity(pipeline, source, rows)))

    def assert_no_row_replaced(self, pipeline):
        self.assertEqual(len(pipeline.scheduler.log), len(pipeline.noise_preds))
        for entry, received in zip(pipeline.scheduler.log, pipeline.noise_preds):
            with self.subTest(step=entry["step"]):
                self.assertTrue(torch.equal(entry["model_output"], received))

    def test_the_main_variant_modes_on_the_design_skip_pattern(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned():
            pipeline.forward(request())
        records = pipeline._ref_reuse_omni_controller.records
        got = {(r["step"], r["branch"]): (r["mode"], r["captured"], r["kv_from_step"])
               for r in records if r["computed"]}
        self.assertEqual(got, {
            (0, "cond"): ("refresh", True, 0), (1, "cond"): ("reuse", False, 0), (2, "cond"): ("refresh", False, None),
            (3, "cond"): ("region_capture", True, 3), (5, "cond"): ("compact", False, 3),
            (7, "cond"): ("compact", False, 3),
            (9, "cond"): ("region_capture", True, 9), (11, "cond"): ("compact", False, 9),
            (13, "cond"): ("compact", False, 9),
            (14, "cond"): ("refresh", True, 14), (15, "cond"): ("reuse", False, 14),
            (0, "uncond"): ("refresh", True, 0), (1, "uncond"): ("reuse", False, 0),
            (2, "uncond"): ("refresh", False, None),
            (3, "uncond"): ("region_capture", True, 3), (5, "uncond"): ("compact", False, 3),
            (7, "uncond"): ("compact", False, 3)})
        self.assertEqual(pipeline._region_omni_controller.refresh_at, 9)
        # the records of the owned steps carry E after the partition (none before it), the others no such key
        for record in records:
            with self.subTest(step=record["step"], branch=record["branch"]):
                if 3 <= record["step"] < 14:
                    self.assertEqual(record["edited"], None if record["step"] == 3 else len(EDITED))
                else:
                    self.assertNotIn("edited", record)
        region = pipeline._region_omni_controller
        self.assertEqual((region.full_from, region.skip_reason, region.n, region.rows, region.cols),
                         (None, None, N_T, 4, 4))
        self.assertEqual(region.decision, {"edited_fraction": len(EDITED) / N_T, "edited_tokens": len(EDITED)})
        self.assertEqual((region.fallback_steps, region.steps_seen), ([], STEPS))

    def test_unedited_rows_walk_the_straight_line_to_where_the_jump_lands(self):
        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned():
            pipeline.forward(request())
        steps = {e["step"]: e for e in pipeline.scheduler.log}
        un = torch.tensor([i for i in range(N_T) if i not in EDITED])
        v3, v9 = steps[3]["model_output"].index_select(1, un), steps[9]["model_output"].index_select(1, un)
        jump = steps[3]["sample"].index_select(1, un) + (S[9] - S[3]) * v3
        torch.testing.assert_close(steps[9]["sample"].index_select(1, un), jump, rtol=0, atol=1e-12)
        for j in (4, 5, 6, 7, 8):
            self.assertTrue(torch.equal(steps[j]["model_output"].index_select(1, un), v3))
        for j in (10, 11, 12, 13):
            self.assertTrue(torch.equal(steps[j]["model_output"].index_select(1, un), v9))
        for j in (14, 15):
            self.assertFalse(torch.equal(steps[j]["model_output"].index_select(1, un), v9))
        # the edited rows and every row outside the window keep the velocity the loop handed the scheduler
        ed = torch.tensor(EDITED)
        for j in range(STEPS):
            with self.subTest(step=j):
                self.assertTrue(torch.equal(steps[j]["model_output"].index_select(1, ed),
                                            pipeline.noise_preds[j].index_select(1, ed)))
                if j not in WINDOW or j == 9:
                    self.assertIs(steps[j]["model_output"], pipeline.noise_preds[j])
        # replaced out of place: the loop's own velocity keeps its rows
        self.assertFalse(torch.equal(pipeline.noise_preds[5].index_select(1, un), v3))

    def test_the_partition_reads_the_guided_velocity_and_the_reference_latents(self):
        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned() as calls:
            pipeline.forward(request())
        (call,) = calls
        step3 = pipeline.scheduler.log[3]
        self.assertEqual(step3["step"], 3)
        self.assertIs(step3["model_output"], pipeline.noise_preds[3])  # the combined, normalized velocity
        self.assertTrue(torch.equal(call["x0"], step3["sample"].float() + (0.0 - S[3]) * step3["model_output"]))
        self.assertTrue(torch.equal(call["reference"], pipeline.image_latents))
        self.assertIsNone(call["reference"]._base)  # the region's own copy, no view of the live call inputs
        self.assertEqual(call["rest"], (0.8, 4, 4, True))
        region = pipeline._region_omni_controller
        self.assertIsNone(region.reference)  # dropped once the partition is made
        self.assertTrue(torch.equal(region.edited, torch.tensor(EDITED)))
        self.assertTrue(torch.equal(region.unedited, torch.tensor(UNEDITED)))
        self.assertTrue(torch.equal(region.context_rows, torch.tensor(UNEDITED + list(range(N_T, 2 * N_T)))))

    def test_re0_changes_no_latent_and_still_partitions_and_captures(self):
        pipeline, log = region_built({**RE_P, "compute": "dense"})
        with partitioned():
            latents = pipeline.forward(request())
        self.assertTrue(torch.equal(latents, guidance_only().forward(request())))
        self.assert_no_row_replaced(pipeline)
        region = pipeline._region_omni_controller
        self.assertEqual((region.refresh_at, region.decision["edited_tokens"], region.fallback_steps), (9, 6, []))
        by_call = {}
        for entry in log.capture_rows:
            by_call.setdefault((entry["step"], entry["branch"]), []).append(entry)
        self.assertEqual(sorted(by_call), [(3, "cond"), (3, "uncond"), (9, "cond")])
        for (step, branch), entries in by_call.items():
            with self.subTest(step=step, branch=branch):
                self.assertEqual([e["index"] for e in entries], list(range(1, N_BLOCKS)))
                for entry in entries:
                    if step == 3:
                        self.assertEqual((entry["rows"], entry["cache"]), (None, None))
                    else:  # the refresh writes the unedited and reference rows into the step-3 cache
                        self.assertIs(entry["rows"], region.context_rows)
                        self.assertEqual(entry["cache"], ("kv", "cond", 3, entry["index"]))
        self.assertEqual(log.compacts, [])
        modes = {(r["step"], r["branch"]): r["mode"] for r in owned_computed(pipeline)}
        self.assertEqual({key: modes.pop(key) for key in by_call}, dict.fromkeys(by_call, "region_capture"))
        self.assertEqual(set(modes.values()), {"full"})

    def test_freeze_walks_the_line_without_capture_or_compact(self):
        pipeline, log = region_built({**RE_P, "compute": "freeze"}, rr_section=RULES["p05c20"])
        with partitioned():
            pipeline.forward(request())
        self.assertEqual((log.capture_rows, log.compacts), ([], []))
        self.assert_walk(pipeline, {**dict.fromkeys(range(4, 9), 3), **dict.fromkeys(range(10, 14), 9)})
        self.assertEqual(pipeline._region_omni_controller.refresh_at, 9)
        self.assertEqual({r["mode"] for r in owned_computed(pipeline)}, {"full"})
        self.assertFalse(any(r["captured"] for r in owned_computed(pipeline)))

    def test_re_p_alone_runs_the_off_policy_outside_the_window(self):
        pipeline, log = region_built(RE_P)
        with partitioned():
            pipeline.forward(request())
        controller = pipeline._ref_reuse_omni_controller
        self.assertEqual(controller.settings, reo.OFF)
        outside = {(r["mode"], r["captured"]) for r in controller.records
                   if r["computed"] and not 3 <= r["step"] < 14}
        self.assertEqual(outside, {("refresh", False)})
        self.assertEqual((log.captures, log.reuses), ([], []))
        self.assertEqual(Counter((c["step"], c["branch"]) for c in log.compacts),
                         {**{(j, "cond"): 59 for j in (5, 7, 11, 13)}, **{(j, "uncond"): 59 for j in (5, 7)}})
        self.assertEqual(pipeline._region_omni_controller.refresh_at, 9)

    def test_an_empty_edit_region_passes_every_compact_block_through_and_walks_every_target_row(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned([]):
            pipeline.forward(request())
        region = pipeline._region_omni_controller
        self.assertEqual(log.compacts, [])
        every = list(range(N_T))
        self.assert_walk(pipeline, {**dict.fromkeys(range(4, 9), 3), **dict.fromkeys(range(10, 14), 9)}, every)
        for j in range(4, 14):
            if j != 9:
                self.assertTrue(torch.equal(pipeline.scheduler.log[j]["model_output"],
                                            pipeline.scheduler.log[3 if j < 9 else 9]["model_output"]))
        # a compact call's blocks returned their inputs: its output is block 0's (u = c, so the combine is c)
        for j in (5, 7, 11, 13):
            with self.subTest(compact_step=j):
                self.assertTrue(torch.equal(pipeline.noise_preds[j], pipeline.scheduler.log[j]["sample"] * 1.001))
        records = owned_computed(pipeline, after=3)
        self.assertTrue(records)
        self.assertEqual({r["edited"] for r in records}, {0})
        self.assertTrue(torch.equal(region.context_rows, torch.arange(2 * N_T)))
        self.assertEqual(region.decision["edited_tokens"], 0)
        blocks = pipeline.transformer.blocks
        self.assertEqual({(b.invocations, b.original_runs) for b in blocks[1:]}, {(17, 8)})

    def test_the_refresh_lands_on_the_first_computed_cond_call_from_step_8(self):
        cases = {"design pattern": (COND_COMPUTED, 9), "step 9 cached": (COND_COMPUTED - {9} | {10}, 10),
                 "none in 8-13": ({0, 1, 2, 3, 5, 7, 14, 15}, None)}
        for name, (cond, want) in cases.items():
            with self.subTest(name):
                def computes(step, branch, cond=cond):
                    return step in (cond if branch == "cond" else UNCOND_COMPUTED)

                pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"], computes=computes)
                with partitioned():
                    pipeline.forward(request())
                region = pipeline._region_omni_controller
                self.assertEqual(region.refresh_at, want)
                by = {(r["step"], r["branch"]): r for r in pipeline._ref_reuse_omni_controller.records}
                refreshes = {e["step"] for e in log.capture_rows if e["step"] > 3}
                if want is None:
                    self.assertEqual(refreshes, set())
                    self.assert_walk(pipeline, dict.fromkeys(WINDOW, 3))
                    self.assertEqual({by[(j, "cond")]["kv_from_step"] for j in (5, 7)}, {3})
                    continue
                self.assertEqual(refreshes, {want})
                self.assertEqual((by[(want, "cond")]["mode"], by[(want, "cond")]["kv_from_step"]),
                                 ("region_capture", want))
                for j in range(want + 1, 14):
                    if by[(j, "cond")]["computed"]:
                        self.assertEqual((by[(j, "cond")]["mode"], by[(j, "cond")]["kv_from_step"]), ("compact", want))
                self.assert_walk(pipeline, {**dict.fromkeys(range(4, want), 3),
                                            **dict.fromkeys(range(want + 1, 14), want)})
                self.assertFalse(torch.equal(unedited_velocity(pipeline, want), unedited_velocity(pipeline, 3)))
                if want == 10:
                    self.assertEqual(by[(11, "cond")]["kv_from_step"], 10)

    def test_a_full_edit_region_replaces_no_velocity_row_and_keeps_only_the_reference_rows_at_the_refresh(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned(range(N_T)):
            pipeline.forward(request())
        self.assert_no_row_replaced(pipeline)
        refresh = [e for e in log.capture_rows if e["step"] == 9]
        self.assertEqual([e["index"] for e in refresh], list(range(1, N_BLOCKS)))
        for entry in refresh:
            self.assertTrue(torch.equal(entry["rows"], torch.arange(N_T, 2 * N_T)))
        self.assertTrue(log.compacts)
        for entry in log.compacts:
            self.assertTrue(torch.equal(entry["edited"], torch.arange(N_T)))
        self.assertEqual(pipeline._region_omni_controller.decision["edited_tokens"], N_T)

    def test_an_ineligible_image_runs_the_full_path_and_says_why(self):
        for shapes in ([[(1, 4, 4), (1, 2, 8)]], [[(1, 4, 4), (1, 4, 4), (1, 4, 4)]]):
            with self.subTest(shapes=shapes):
                pipeline, log = region_built(RE_P, shapes=shapes)
                with partitioned() as calls:
                    latents = pipeline.forward(request())
                region = pipeline._region_omni_controller
                self.assertEqual(region.full_from, 0)
                self.assertIn("reference", region.skip_reason)
                self.assertEqual((calls, log.capture_rows, log.compacts), ([], [], []))
                self.assertEqual({r["mode"] for r in owned_computed(pipeline)}, {"full"})
                self.assertFalse(any(r["captured"] for r in owned_computed(pipeline)))
                self.assertEqual({r["edited"] for r in owned_computed(pipeline)}, {None})
                self.assertEqual((region.decision, region.refresh_at, region.fallback_steps), ({}, None, []))
                self.assert_no_row_replaced(pipeline)
                self.assertTrue(torch.equal(latents, guidance_only(shapes=shapes).forward(request())))

    def test_a_batch_of_two_or_rows_off_the_grid_take_the_full_path(self):
        settings = reo.validate(RE_P, STEPS)
        cases = [("batch", [SHAPES[0], SHAPES[0]], torch.zeros(2, 2 * N_T, CHANNELS), 2 * N_T),
                 ("batch", SHAPES, torch.zeros(2, 2 * N_T, CHANNELS), 2 * N_T),
                 ("reference", SHAPES, torch.zeros(1, 2 * N_T + 1, CHANNELS), 2 * N_T + 1)]
        for reason, shapes, hidden, rows in cases:
            with self.subTest(shapes=shapes, hidden=tuple(hidden.shape)):
                region = reo.RegionController(settings)
                region.reset(S + [0.0], STEPS)
                call = rr.CallContext(0, S[0], "cond", True, N_T, (N_T, rows, N_TEXT))
                inputs = {"img_shapes": shapes, "hidden_states": hidden}
                region.begin_call(call, inputs)
                self.assertEqual(region.full_from, 0)
                self.assertIn(reason, region.skip_reason)
                for step in (3, 5, 9):  # the partition step, a window step, the refresh
                    owned = rr.CallContext(step, S[step], "cond", step < 8, N_T, (N_T, rows, N_TEXT))
                    self.assertEqual((region.mode(owned), owned.capture), ("full", False))
                self.assertEqual((region.refresh_at, region.reference), (None, None))
                self.assertEqual(set(inputs), {"img_shapes", "hidden_states"})  # the live kwargs are not written

    def test_a_cached_smoothing_call_falls_back_to_the_frozen_velocity_and_is_recorded(self):
        def computes(step, branch):
            return step in (COND_COMPUTED - {14} if branch == "cond" else UNCOND_COMPUTED)

        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"], computes=computes)
        with partitioned():
            pipeline.forward(request())
        region = pipeline._region_omni_controller
        self.assertEqual(region.fallback_steps, [14])
        self.assertEqual(region.smooth_cached, {14: True, 15: False})
        self.assertTrue(torch.equal(unedited_velocity(pipeline, 14), unedited_velocity(pipeline, 9)))
        self.assertFalse(torch.equal(unedited_velocity(pipeline, 15), unedited_velocity(pipeline, 9)))
        self.assertIs(pipeline.scheduler.log[15]["model_output"], pipeline.noise_preds[15])
        ed = torch.tensor(EDITED)
        self.assertTrue(torch.equal(pipeline.scheduler.log[14]["model_output"].index_select(1, ed),
                                    pipeline.noise_preds[14].index_select(1, ed)))
        dense, _ = region_built({**RE_P, "compute": "dense"}, rr_section=RULES["p05c20"], computes=computes)
        with partitioned():
            dense.forward(request())
        self.assertEqual(dense._region_omni_controller.fallback_steps, [])
        self.assert_no_row_replaced(dense)
        # freeze walks the same line, so it takes the same fallback at a cached smoothing call (14 or 15) and records it
        for cached in (14, 15):
            with self.subTest(compute="freeze", cached=cached):
                freeze, _ = region_built({**RE_P, "compute": "freeze"}, rr_section=RULES["p05c20"],
                                         computes=computes_with(cond=COND_COMPUTED - {cached}))
                with partitioned():
                    freeze.forward(request())
                region = freeze._region_omni_controller
                self.assertEqual((region.fallback_steps, region.smooth_cached),
                                 ([cached], {14: cached == 14, 15: cached == 15}))
                self.assertTrue(torch.equal(unedited_velocity(freeze, cached), unedited_velocity(freeze, 9)))
                other = 29 - cached
                self.assertIs(freeze.scheduler.log[other]["model_output"], freeze.noise_preds[other])

    def test_a_cached_call_at_the_partition_step_runs_the_full_path_from_step_4(self):
        def computes(step, branch):
            return step in (COND_COMPUTED if branch == "cond" else UNCOND_COMPUTED - {3})

        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"], computes=computes)
        region = pipeline._region_omni_controller
        seen = {}
        pipeline.on_call = lambda step, branch: seen.setdefault((step, branch),
                                                                {b: len(kv) for b, kv in region.kv.items()})
        with partitioned() as calls:
            pipeline.forward(request())
        self.assertEqual(region.full_from, 4)
        self.assertIn("partition step", region.skip_reason)
        self.assertEqual(calls, [])
        self.assertEqual(region.partition_computed, {"cond": True, "uncond": False})
        self.assertEqual(seen[(3, "uncond")], {"cond": 59, "uncond": 0})  # step 3's cond call captured
        self.assertEqual(seen[(4, "cond")], {"cond": 0, "uncond": 0})  # both region caches emptied after step 3
        self.assertIsNone(region.reference)
        by = {(r["step"], r["branch"]): r["mode"] for r in pipeline._ref_reuse_omni_controller.records}
        self.assertEqual((by[(3, "cond")], by[(3, "uncond")]), ("region_capture", "cached"))
        self.assertEqual({r["mode"] for r in owned_computed(pipeline, after=3)}, {"full"})
        self.assertEqual(region.refresh_at, None)
        self.assertEqual([e["step"] for e in log.capture_rows], [3] * 59)
        self.assertEqual(log.compacts, [])
        self.assert_no_row_replaced(pipeline)

    def test_compact_calls_send_blocks_1_to_59_to_the_region_and_cached_calls_touch_block_0_only(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned():
            pipeline.forward(request())
        self.assertEqual(Counter((c["step"], c["branch"]) for c in log.compacts),
                         {**{(j, "cond"): 59 for j in (5, 7, 11, 13)}, **{(j, "uncond"): 59 for j in (5, 7)}})
        for entry in log.compacts:
            with self.subTest(step=entry["step"], branch=entry["branch"], index=entry["index"]):
                source = 9 if entry["branch"] == "cond" and entry["step"] > 9 else 3
                self.assertEqual(entry["kv"], ("kv", entry["branch"], source, entry["index"]))
                self.assertTrue(torch.equal(entry["edited"], torch.tensor(EDITED)))
        blocks = pipeline.transformer.blocks
        self.assertEqual((blocks[0].invocations, blocks[0].original_runs), (24, 24))
        self.assertEqual((blocks[1].invocations, blocks[1].original_runs), (17, 8))
        self.assertEqual({(b.invocations, b.original_runs) for b in blocks[1:]}, {(17, 8)})

    def test_the_uncond_cache_goes_at_step_8_and_everything_after_the_last_call(self):
        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"])
        region = pipeline._region_omni_controller
        seen = {}
        pipeline.on_call = lambda step, branch: seen.setdefault((step, branch), dict(region.kv["uncond"]))
        with partitioned():
            pipeline.forward(request())
        self.assertEqual(len(seen[(7, "cond")]), 59)
        self.assertEqual(len(seen[(7, "uncond")]), 59)
        self.assertEqual(seen[(8, "cond")], {})
        self.assertEqual(region.kv, {"cond": {}, "uncond": {}})
        self.assertEqual(region.kv_step, {"cond": None, "uncond": None})

    def test_free_can_run_twice(self):
        region = reo.RegionController(reo.validate(RE_P, STEPS))
        region.reset(S + [0.0], STEPS)
        region.kv["uncond"][1], region.kv_step["uncond"] = ("kv",), 3
        region.free("uncond")
        region.free("uncond")  # step 8, then the request's last call
        self.assertEqual((region.kv, region.kv_step), ({"cond": {}, "uncond": {}}, {"cond": None, "uncond": None}))

    def test_the_default_block_functions_name_the_sections_that_run_on_them(self):
        # without a ref_reuse_omni section the region attaches reference reuse's dispatcher itself (never reusing): the
        # block functions' refusals (masks, sequence parallel, the source pins) then say region_omni, with it both
        for rr_section, sections in ((None, (reo.SECTION,)), (RULES["p05c20"], (rr.SECTION, reo.SECTION))):
            with self.subTest(sections=sections):
                calls = []
                module = types.ModuleType("editpace.backends.ref_reuse_omni_block")
                module.check_sources = lambda names: calls.append(("check", names))

                def make_block_fns(block, enforce_eager, names):
                    calls.append(("make", block.index, enforce_eager, names))
                    return RegionFns(block.index, RegionLog(), lambda: None)

                module.make_block_fns = make_block_fns
                pipeline = TensorPipeline()
                ref_reuse = None if rr_section is None else rr.validate(rr_section)
                with mock.patch.dict(sys.modules, {module.__name__: module}):
                    if ref_reuse is not None:
                        rr.attach(pipeline, ref_reuse, RANGES, 1)
                    reo.attach(pipeline, reo.validate(RE_P, STEPS), ref_reuse, RANGES, 1)
                    self.assertEqual(calls, [])
                    pipeline.forward(request(scale=1.0))
                self.assertEqual(pipeline._ref_reuse_omni_controller.sections, sections)
                self.assertEqual(calls, [("check", sections), *(("make", i, True, sections) for i in range(N_BLOCKS))])

    def test_the_warm_up_request_passes_through(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"], steps=1)
        with partitioned() as calls:
            pipeline.forward(request(scale=1.0))
        region = pipeline._region_omni_controller
        self.assertEqual(pipeline._ref_reuse_omni_controller.records, [])
        self.assertEqual((region.decision, region.steps_seen, calls), ({}, 0, []))
        self.assertIs(pipeline.scheduler.log[0]["model_output"], pipeline.noise_preds[0])
        self.assertEqual((log.capture_rows, log.compacts), ([], []))

    def test_each_request_starts_with_a_fresh_region(self):
        pipeline, log = region_built(RE_P, rr_section=RULES["p05c20"])
        with partitioned():
            pipeline.forward(request())
        first = len(log.compacts)
        with partitioned([3]):
            pipeline.forward(request())
        region = pipeline._region_omni_controller
        self.assertEqual((region.decision["edited_tokens"], region.refresh_at, region.steps_seen), (1, 9, STEPS))
        second = log.compacts[first:]
        self.assertEqual(len(second), 6 * 59)
        for entry in second:
            self.assertTrue(torch.equal(entry["edited"], torch.tensor([3])))
        self.assertEqual({r["edited"] for r in owned_computed(pipeline, after=3)}, {1})

    def test_reset_takes_the_request_grid_or_the_empty_one(self):
        region = reo.RegionController(reo.validate(RE_P, STEPS))
        region.reset([], 0)  # the forward wrapper's, then the one with the scheduler's grid
        region.reset(S + [0.0], STEPS)
        self.assertEqual(region.sigmas, S + [0.0])
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*8 steps"):
            region.reset(S[:8] + [0.0], 8)
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*sigmas"):
            region.reset(S, STEPS)

    def test_a_compact_block_without_region_kv_raises_and_an_empty_region_returns_the_inputs(self):
        region = reo.RegionController(reo.validate(RE_P, STEPS))
        region.reset(S + [0.0], STEPS)
        call = rr.CallContext(5, S[5], "cond", True, N_T, (N_T, 2 * N_T, N_TEXT), mode="compact")
        hidden, encoder = torch.ones(1, 2 * N_T, CHANNELS), torch.zeros(1, N_TEXT, CHANNELS)
        original = mock.Mock(side_effect=AssertionError("the compiled block ran"))
        fns = SimpleNamespace(compact=mock.Mock(side_effect=AssertionError("compact ran")), compact_check=None)
        region.edited = torch.tensor([], dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*cond block 4.*step 5"):
            region.run_block(4, call, (hidden, encoder), {}, original, fns)
        region.kv["cond"][4] = ("kv", "cond", 3, 4)
        for args, kwargs in (((hidden, encoder), {"temb": None}), ((hidden,), {"encoder_hidden_states": encoder}),
                             ((), {"hidden_states": hidden, "encoder_hidden_states": encoder})):
            with self.subTest(args=len(args), kwargs=sorted(kwargs)):
                out, notes = region.run_block(4, call, args, kwargs, original, fns)
                self.assertIs(out[0], encoder)
                self.assertIs(out[1], hidden)
                self.assertEqual(notes, {})
        original.assert_not_called()
        fns.compact.assert_not_called()

    def test_compact_notes_come_from_the_compact_check(self):
        region = reo.RegionController(reo.validate(RE_P, STEPS))
        region.reset(S + [0.0], STEPS)
        call = rr.CallContext(5, S[5], "uncond", True, N_T, (N_T, 2 * N_T, N_TEXT), mode="compact")
        region.edited, region.kv["uncond"][2] = torch.tensor([1, 2]), ("kv", "uncond", 3, 2)
        args, kwargs, original = (torch.ones(1, 2 * N_T, CHANNELS), torch.zeros(1, N_TEXT, CHANNELS)), {}, object()
        check = mock.Mock(return_value={"math_check_compact_max_rel_err": 0.125})
        fns = SimpleNamespace(compact=mock.Mock(return_value="out"), compact_check=check)
        self.assertEqual(region.run_block(2, call, args, kwargs, original, fns),
                         ("out", {"math_check_compact_max_rel_err": 0.125}))
        fns.compact.assert_called_once_with(args, kwargs, ("kv", "uncond", 3, 2), region.edited)
        check.assert_called_once_with(args, kwargs, region.edited, original)
        fns.compact_check = None
        self.assertEqual(region.run_block(2, call, args, kwargs, original, fns), ("out", {}))

    def test_attach_needs_reference_reuse_attached_first_with_the_same_settings(self):
        settings, p05c20 = reo.validate(RE_P, STEPS), rr.validate(RULES["p05c20"])
        log = RegionLog()

        def factory(block, index):
            return RegionFns(index, log, lambda: None)

        # without a ref_reuse_omni section the region attaches the dispatcher itself, never over an attached one
        attached = TensorPipeline()
        rr.attach(attached, p05c20, RANGES, 1, factory)
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*already attached"):
            reo.attach(attached, settings, None, RANGES, 1, factory)
        self.assertNotIn("_region_omni_originals", vars(attached))
        # with one, reference reuse must be attached first, with the same settings
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*attached first"):
            reo.attach(TensorPipeline(), settings, p05c20, RANGES, 1)
        other = TensorPipeline()
        rr.attach(other, rr.validate(RULES["s10"]), RANGES, 1, factory)
        with self.assertRaisesRegex(RuntimeError, "^region_omni.*settings"):
            reo.attach(other, settings, p05c20, RANGES, 1)
        self.assertIsNone(other._ref_reuse_omni_controller.region)
        with self.assertRaises(ValueError):
            reo.attach(TensorPipeline(), settings, None, RANGES, 0, factory)
        # the region on top of a matching one, and alone with the never-reuse policy
        for ref_reuse in (p05c20, None):
            with self.subTest(ref_reuse=ref_reuse):
                pipeline = TensorPipeline()
                if ref_reuse is not None:
                    rr.attach(pipeline, ref_reuse, RANGES, 1, factory)
                reo.attach(pipeline, settings, ref_reuse, RANGES, 1, factory)
                controller = pipeline._ref_reuse_omni_controller
                self.assertEqual(controller.settings, ref_reuse or reo.OFF)
                self.assertIs(controller.region, pipeline._region_omni_controller)
                self.assertIs(controller.region.settings, settings)
                self.assertEqual(set(pipeline._region_omni_originals), {"forward", "scheduler_step_maybe_with_cfg"})
                self.assertIn("scheduler_step_maybe_with_cfg", vars(pipeline))

    def test_a_scheduler_index_that_differs_from_the_request_step_raises(self):
        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"])

        def jump(step, branch):
            if (step, branch) == (5, "uncond"):
                pipeline.scheduler.step_index = 7

        pipeline.on_call = jump
        with partitioned(), self.assertRaisesRegex(RuntimeError, "^region_omni.*step_index 7 != step 5"):
            pipeline.forward(request())

    def test_a_request_whose_scheduler_steps_bypass_the_region_is_refused(self):
        pipeline, _ = region_built(RE_P, rr_section=RULES["p05c20"])
        wrapped, own = pipeline.scheduler_step_maybe_with_cfg, type(pipeline).scheduler_step_maybe_with_cfg

        def step(noise_pred, t, latents, do_true_cfg, *args):
            if pipeline.loop_step == STEPS - 1:
                return own(pipeline, noise_pred, t, latents, do_true_cfg, *args)
            return wrapped(noise_pred, t, latents, do_true_cfg, *args)

        pipeline.scheduler_step_maybe_with_cfg = step
        with partitioned(), self.assertRaisesRegex(RuntimeError, "^region_omni saw 15 of 16 scheduler steps"):
            pipeline.forward(request())


# --- the trace, the replayed summary and the worker plumbing --------------------------------------------------------
P05C20 = RULES["p05c20"]
REPORT_KEYS = {"full_from", "skip_reason", "n", "rows", "cols", "decision", "refresh_at", "fallback_steps"}
SUMMARY_KEYS = {"eligible", "skip_reason", "edited_fraction", "edited_tokens", "refresh_step", "fallback_steps",
                "modes", "calls"}
MAIN_MODES = {"full": 0, "region_capture": 3, "compact": 6, "cached": 7}


def region_request(trace=None, scale=4.0):
    """A request whose sampling extra_args name the region's trace file (when given)."""
    extra_args = {reo.TRACE_ARG: str(trace)} if trace else {}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args), negative=True)


def computes_with(cond=COND_COMPUTED, uncond=UNCOND_COMPUTED):
    """cache-dit's skip: the call of (step, branch) computes when its step is in the branch's set."""
    return lambda step, branch: step in (cond if branch == "cond" else uncond)


def traced(section=RE_P, rr_section=None, edited=EDITED, **kwargs):
    """One request with the region's trace path through region_built; (pipeline, the telemetry read back)."""
    pipeline, _ = region_built(section, rr_section=rr_section, **kwargs)
    with tempfile.TemporaryDirectory() as tmp, partitioned(edited):
        trace = Path(tmp) / "region_omni.json"
        pipeline.forward(region_request(trace))
        telemetry = reo.read_telemetry(trace)
    return pipeline, telemetry


def record_of(records, step, branch):
    return next(r for r in records if (r["step"], r["branch"]) == (step, branch))


@unittest.skipUnless(torch is not None, "needs torch")
class TraceTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(omni_patch, "distributed", return_value=(0, 1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_trace_carries_the_payload_records_and_report(self):
        settings = reo.validate(RE_P, STEPS)
        for rr_section in (P05C20, None):
            with self.subTest(rr_section=rr_section):
                pipeline, telemetry = traced(RE_P, rr_section)
                ref_reuse = None if rr_section is None else rr.validate(rr_section)
                self.assertEqual(telemetry["status"], "passed")
                self.assertEqual(telemetry["settings"], reo.settings_payload(settings, ref_reuse, RANGES, 1, False))
                self.assertEqual(telemetry["settings"]["ref_reuse"], rr_section and {**rr_section,
                                                                                     "capture": "when_reusable"})
                report = telemetry["report"]
                self.assertEqual(set(report), {"num_steps", "sigmas", "records", "world_size", "region"})
                self.assertEqual((report["num_steps"], report["sigmas"], report["world_size"]), (STEPS, S + [0.0], 1))
                self.assertEqual(report["records"], pipeline._ref_reuse_omni_controller.records)
                region = pipeline._region_omni_controller
                self.assertEqual(set(region.report()), REPORT_KEYS)
                self.assertEqual(report["region"], region.report())
                self.assertEqual(report["region"], {
                    "full_from": None, "skip_reason": None, "n": N_T, "rows": 4, "cols": 4,
                    "decision": {"edited_fraction": len(EDITED) / N_T, "edited_tokens": len(EDITED)},
                    "refresh_at": 9, "fallback_steps": []})

    def test_the_report_of_a_request_on_the_full_path(self):
        _, telemetry = traced(RE_P, shapes=[[(1, 4, 4), (1, 2, 8)]])
        region = telemetry["report"]["region"]
        self.assertEqual({k: v for k, v in region.items() if k != "skip_reason"},
                         {"full_from": 0, "n": N_T, "rows": 4, "cols": 4, "decision": {}, "refresh_at": None,
                          "fallback_steps": []})
        self.assertIn("reference", region["skip_reason"])

    def test_the_warm_up_and_a_request_without_the_trace_path_write_nothing(self):
        pipeline, _ = region_built(RE_P, rr_section=P05C20, steps=1)
        with tempfile.TemporaryDirectory() as tmp, partitioned():
            trace = Path(tmp) / "region_omni.json"
            pipeline.forward(region_request(trace, scale=1.0))
            self.assertFalse(trace.exists())
        pipeline, _ = region_built(RE_P, rr_section=P05C20)
        with mock.patch.object(omni_patch, "write_trace") as write, partitioned():
            pipeline.forward(region_request())
        # reference reuse's own call, then the region's: write_trace finds no path in the extra_args and writes nothing
        (req, arg, payload, report, rank), = [c.args for c in write.call_args_list if c.args[1] == reo.TRACE_ARG]
        self.assertEqual((rank, req.sampling_params.extra_args, set(report)),
                         (0, {}, {"num_steps", "sigmas", "records", "world_size", "region"}))

    def test_a_request_that_raises_frees_the_region_kv_and_writes_no_trace(self):
        def jump(pipeline):
            pipeline.scheduler.step_index = 7

        def fail(pipeline):
            raise RuntimeError("a block failed")

        cases = {"scheduler index": ((5, "uncond"), jump, "step_index 7 != step 5"),
                 "a failing call": ((7, "cond"), fail, "a block failed")}
        for name, (at, action, pattern) in cases.items():
            with self.subTest(name):
                pipeline, _ = region_built(RE_P, rr_section=P05C20)
                region, held = pipeline._region_omni_controller, {}

                def on_call(step, branch, pipeline=pipeline, region=region, at=at, action=action):
                    if (step, branch) == at:
                        held.update({b: len(kv) for b, kv in region.kv.items()})
                        action(pipeline)

                pipeline.on_call = on_call
                with tempfile.TemporaryDirectory() as tmp, partitioned():
                    trace = Path(tmp) / "region_omni.json"
                    with self.assertRaisesRegex(RuntimeError, pattern):
                        pipeline.forward(region_request(trace))
                    self.assertFalse(trace.exists())
                self.assertEqual(held, {"cond": N_BLOCKS - 1, "uncond": N_BLOCKS - 1})  # held when it raised
                self.assertEqual((region.kv, region.kv_step), ({"cond": {}, "uncond": {}},
                                                               {"cond": None, "uncond": None}))


@unittest.skipUnless(torch is not None, "needs torch")
class SummarizeTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(omni_patch, "distributed", return_value=(0, 1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def summary(self, section=RE_P, rr_section=None, mutate=None, **kwargs):
        """Run one request, read its trace back and summarize it; guidance's report is built from the recorded calls
        before ``mutate(records, region_report)`` changes the trace."""
        _, telemetry = traced(section, rr_section, **kwargs)
        report = telemetry["report"]
        records, region = report["records"], report["region"]
        guidance = guidance_report(SimpleNamespace(records=records))
        if mutate is not None:
            mutate(records, region)
        ref_reuse = None if rr_section is None else rr.validate(rr_section)
        return reo.summarize(records, guidance, reo.validate(section, STEPS), ref_reuse, report["sigmas"],
                             report["num_steps"], RANGES, region)

    def assert_refused(self, pattern="^region_omni trace refused", **kwargs):
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.summary(**kwargs)

    def test_summarize_counts_the_main_variant(self):
        out = self.summary(RE_P, RULES["p05c20"])  # run, read the trace, summarize
        self.assertEqual(out["modes"], {"full": 0, "region_capture": 3, "compact": 6, "cached": 7})
        self.assertEqual((out["refresh_step"], out["fallback_steps"], out["eligible"], out["edited_tokens"]),
                         (9, [], True, 6))
        self.assertEqual((out["calls"]["cond"]["owned"], out["calls"]["uncond"]["owned"]), (6, 3))
        self.assertEqual(set(out), SUMMARY_KEYS)
        self.assertEqual((out["skip_reason"], out["edited_fraction"]), (None, len(EDITED) / N_T))
        # reference reuse's counts are its own calls': the region's captures (3 and 9 cond, 3 uncond) are in modes
        keys = ("refresh", "reuse", "captured")
        self.assertEqual({branch: tuple(out["calls"][branch][key] for key in keys) for branch in ("cond", "uncond")},
                         {"cond": (3, 2, 2), "uncond": (2, 1, 1)})

    def test_summarize_accepts_each_variant_and_path(self):
        ineligible = [[(1, 4, 4), (1, 2, 8)]]
        full_path = {"full": 9, "region_capture": 0, "compact": 0, "cached": 7}
        dense = {"full": 6, "region_capture": 3, "compact": 0, "cached": 7}
        cases = {  # name: (run, modes, (refresh_step, fallback_steps, eligible, edited_tokens), in skip_reason)
            "re0": ({"section": {**RE_P, "compute": "dense"}}, dense, (9, [], True, 6), None),
            "re0, step 14 cached": ({"section": {**RE_P, "compute": "dense"},
                                     "computes": computes_with(cond=COND_COMPUTED - {14})},
                                    dense, (9, [], True, 6), None),
            "re_p": ({"section": RE_P}, MAIN_MODES, (9, [], True, 6), None),
            "freeze": ({"section": {**RE_P, "compute": "freeze"}, "rr_section": P05C20},
                       {"full": 9, "region_capture": 0, "compact": 0, "cached": 7}, (9, [], True, 6), None),
            "the ineligible grid": ({"section": RE_P, "shapes": ineligible}, full_path, (None, [], False, None),
                                    "reference"),
            "the ineligible grid, step 3 cached": (
                {"section": RE_P, "shapes": ineligible, "computes": computes_with(uncond=UNCOND_COMPUTED - {3})},
                {"full": 8, "region_capture": 0, "compact": 0, "cached": 8}, (None, [], False, None), "reference"),
            "the cached partition call": (
                {"section": RE_P, "rr_section": P05C20, "computes": computes_with(uncond=UNCOND_COMPUTED - {3})},
                {"full": 7, "region_capture": 1, "compact": 0, "cached": 8}, (None, [], True, None), "partition step"),
            "fallback at 14": ({"section": RE_P, "rr_section": P05C20,
                                "computes": computes_with(cond=COND_COMPUTED - {14})},
                               MAIN_MODES, (9, [14], True, 6), None),
            "freeze, fallback at 15": ({"section": {**RE_P, "compute": "freeze"}, "rr_section": P05C20,
                                        "computes": computes_with(cond=COND_COMPUTED - {15})},
                                       {"full": 9, "region_capture": 0, "compact": 0, "cached": 7},
                                       (9, [15], True, 6), None),
            "refresh at 10": ({"section": RE_P, "rr_section": P05C20,
                               "computes": computes_with(cond=COND_COMPUTED - {9} | {10})},
                              MAIN_MODES, (10, [], True, 6), None),
            "no refresh in 8-13": ({"section": RE_P, "rr_section": P05C20,
                                    "computes": computes_with(cond={0, 1, 2, 3, 5, 7, 14, 15})},
                                   {"full": 0, "region_capture": 2, "compact": 4, "cached": 10}, (None, [], True, 6),
                                   None),
            "E = 0": ({"section": RE_P, "rr_section": P05C20, "edited": []}, MAIN_MODES, (9, [], True, 0), None),
        }
        for name, (run, modes, got, reason) in cases.items():
            with self.subTest(name):
                out = self.summary(**run)
                self.assertEqual(out["modes"], modes)
                self.assertEqual((out["refresh_step"], out["fallback_steps"], out["eligible"], out["edited_tokens"]),
                                 got)
                self.assertEqual(set(out), SUMMARY_KEYS)
                if reason is None:
                    self.assertIsNone(out["skip_reason"])
                else:
                    self.assertIn(reason, out["skip_reason"])
                self.assertEqual(out["edited_fraction"], None if got[3] is None else got[3] / N_T)

    def test_summarize_refuses_a_refresh_off_the_first_computed_cond_call(self):
        def report_11(records, region):
            region["refresh_at"] = 11

        def records_11(records, region):  # the records say the refresh was at 11 and step 9's call compact
            region["refresh_at"] = 11
            record_of(records, 9, "cond").update(mode="compact", captured=False, kv_from_step=3)
            record_of(records, 11, "cond").update(mode="region_capture", captured=True, kv_from_step=11)
            record_of(records, 13, "cond")["kv_from_step"] = 11

        for mutate, pattern in ((report_11, "the region says the refresh was at step 11, .* is at 9$"),
                                (records_11, "step 9 cond mode is 'compact'")):
            with self.subTest(mutate.__name__):
                self.assert_refused(f"^region_omni trace refused: {pattern}", rr_section=P05C20, mutate=mutate)

    def test_summarize_refuses_a_mode_the_plan_does_not_give(self):
        # None and a list: modes that are no region mode (on_computed refuses them; the region's summary does too)
        for mode in ("full", "region_capture", None, ["compact"]):
            with self.subTest(mode=mode):
                self.assert_refused("^region_omni trace refused: step 5 cond mode", rr_section=P05C20,
                                    mutate=lambda records, region, mode=mode: record_of(records, 5, "cond").update(
                                        mode=mode))

    def test_summarize_refuses_a_kv_origin_the_plan_does_not_give(self):
        self.assert_refused("^region_omni trace refused: step 11 cond kv_from_step", rr_section=P05C20,
                            mutate=lambda records, region: record_of(records, 11, "cond").update(kv_from_step=3))
        self.assert_refused("^region_omni trace refused: step 5 uncond captured", rr_section=P05C20,
                            mutate=lambda records, region: record_of(records, 5, "uncond").update(captured=True))
        self.assert_refused("^region_omni trace refused: step 7 cond edited", rr_section=P05C20,
                            mutate=lambda records, region: record_of(records, 7, "cond").update(edited=5))

    def test_summarize_refuses_fallback_steps_that_differ_from_the_cached_smoothing_calls(self):
        cached_14 = computes_with(cond=COND_COMPUTED - {14})
        cases = {"none where step 14 is cached": (RE_P, cached_14, []),
                 "14 where nothing is cached": (RE_P, plan_computes, [14]),
                 "14 under dense": ({**RE_P, "compute": "dense"}, cached_14, [14])}
        for name, (section, computes, fallback) in cases.items():
            with self.subTest(name):
                self.assert_refused("^region_omni trace refused: fallback_steps", section=section, rr_section=P05C20,
                                    computes=computes,
                                    mutate=lambda records, region, fallback=fallback: region.update(
                                        fallback_steps=fallback))

    def test_summarize_refuses_a_cached_partition_call_without_the_full_path(self):
        cached_3 = computes_with(uncond=UNCOND_COMPUTED - {3})
        decision = {"edited_fraction": len(EDITED) / N_T, "edited_tokens": len(EDITED)}
        cases = {"partitioned anyway": (cached_3, {"full_from": None, "skip_reason": None, "decision": decision},
                                        "the uncond call of the partition step 3 was cached, full_from is None, not 4"),
                 "full path from another step": (cached_3, {"full_from": 5}, "full_from 5 is none of"),
                 "full path without a cached call": (plan_computes, {"full_from": 4, "skip_reason": "cached"},
                                                     "full_from 4 without a cached call"),
                 "a skip reason without the full path": (plan_computes, {"skip_reason": "cached"},
                                                         "skip_reason 'cached' with full_from None")}
        for name, (computes, change, pattern) in cases.items():
            with self.subTest(name):
                self.assert_refused(f"^region_omni trace refused: {pattern}", rr_section=P05C20, computes=computes,
                                    mutate=lambda records, region, change=change: region.update(change))
        self.assert_refused(r"^region_omni trace refused: the decision \{\} with full_from None", rr_section=P05C20,
                            mutate=lambda records, region: region.update(decision={}))

    def test_summarize_refuses_a_grid_or_partition_that_does_not_add_up(self):
        # rho = edited_fraction feeds the GPU-stage speed re-simulation and its 1.10x stop rule
        def report(**change):
            return lambda records, region: region.update(change)

        def decision(**change):
            return lambda records, region: region["decision"].update(change)

        def drop_fraction(records, region):
            del region["decision"]["edited_fraction"]

        ineligible = {"section": RE_P, "shapes": [[(1, 4, 4), (1, 2, 8)]]}
        cases = {  # name: (run, mutate, pattern after "region_omni trace refused: ")
            "rows x cols below n": ({}, report(rows=3), r"rows 3 x cols 4 is not n 16"),
            "n off the grid": ({}, report(n=15), r"rows 4 x cols 4 is not n 15"),
            "a grid that is no integer": ({}, report(cols=4.0), r"rows 4 x cols 4\.0 is not n 16"),
            "the grid on the full path": (ineligible, report(cols=8), r"rows 4 x cols 8 is not n 16"),
            "edited_tokens above n": ({}, decision(edited_tokens=17, edited_fraction=17 / N_T),
                                      r"edited_tokens 17 is outside \[0, n 16\]"),
            "edited_tokens below 0": ({}, decision(edited_tokens=-1, edited_fraction=-1 / N_T),
                                      r"edited_tokens -1 is outside \[0, n 16\]"),
            "edited_fraction of another E": ({}, decision(edited_fraction=7 / N_T),
                                             r"edited_fraction 0\.4375 is not edited_tokens / n = 6 / 16 = 0\.375"),
            "edited_fraction off by 2e-6": ({}, decision(edited_fraction=6 / N_T + 2e-6),
                                            r"edited_fraction 0\.375002 is not edited_tokens / n"),
            "edited_fraction missing": ({}, drop_fraction, r"edited_fraction None is not edited_tokens / n"),
            "edited_fraction a bool": ({"edited": []}, decision(edited_fraction=False),
                                       r"edited_fraction False is not edited_tokens / n = 0 / 16 = 0\.0"),
        }
        for name, (run, mutate, pattern) in cases.items():
            with self.subTest(name):
                self.assert_refused(f"^region_omni trace refused: {pattern}", **{"rr_section": P05C20, **run},
                                    mutate=mutate)
        # the partition's mean is fp32 (region_e.partition): off by its rounding (<= 3e-8 on grids of ~4096 tokens
        # that are no power of two) is the same fraction
        out = self.summary(RE_P, P05C20, mutate=decision(edited_fraction=6 / N_T + 3e-8))
        self.assertEqual((out["edited_tokens"], out["edited_fraction"]), (6, 6 / N_T + 3e-8))

    def test_summarize_refuses_records_the_guidance_trace_does_not_have(self):
        def drop(records, region):
            records.remove(record_of(records, 6, "cond"))

        self.assert_refused("^ref_reuse_omni trace refused", rr_section=P05C20, mutate=drop)

    def test_the_compact_math_check_is_the_region_s_and_reference_reuse_keeps_its_own(self):
        def notes(records, region):
            for record in records:
                if record["mode"] == "compact":
                    record["math_check_compact_max_rel_err"] = 0.001 * record["step"]
                elif record["mode"] == "reuse":
                    record["math_check_max_rel_err"] = 0.0001 * record["step"]

        out = self.summary(RE_P, P05C20, mutate=notes)
        self.assertEqual(out["math_check_compact_max_rel_err"], 0.001 * 13)
        self.assertEqual(out["calls"]["math_check_max_rel_err"], 0.0001 * 15)
        self.assertNotIn("math_check_compact_max_rel_err", out["calls"])
        self.assertNotIn("math_check_max_rel_err", out)
        plain = self.summary(RE_P, P05C20)
        self.assertFalse([key for key in (*plain, *plain["calls"]) if key.startswith("math_check")])

    def test_summarize_telemetry_refuses_other_settings_world_or_steps(self):
        settings, ref_reuse = reo.validate(RE_P, STEPS), rr.validate(P05C20)
        expected = reo.settings_payload(settings, ref_reuse, RANGES, 1, False)
        _, telemetry = traced(RE_P, P05C20)
        report = telemetry["report"]
        guidance = guidance_report(SimpleNamespace(records=report["records"]))
        out = reo.summarize_telemetry(telemetry, expected, guidance, settings, ref_reuse, RANGES, STEPS, 1)
        self.assertEqual(out, reo.summarize(report["records"], guidance, settings, ref_reuse, report["sigmas"], STEPS,
                                            RANGES, report["region"]))
        other = {"threshold 0.9": reo.settings_payload(reo.validate({**RE_P, "threshold": 0.9}, STEPS), ref_reuse,
                                                       RANGES, 1, False),
                 "no reference reuse": reo.settings_payload(settings, None, RANGES, 1, False),
                 "Fn 2": reo.settings_payload(settings, ref_reuse, RANGES, 2, False)}
        for name, payload in other.items():
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, "^region_omni trace does not match"):
                reo.summarize_telemetry(telemetry, payload, guidance, settings, ref_reuse, RANGES, STEPS, 1)
        with self.assertRaisesRegex(RuntimeError, "^region_omni trace world size 1 != num_gpus 2"):
            reo.summarize_telemetry(telemetry, expected, guidance, settings, ref_reuse, RANGES, STEPS, 2)
        with self.assertRaisesRegex(RuntimeError, "^region_omni trace has 16 steps, the request 15"):
            reo.summarize_telemetry(telemetry, expected, guidance, settings, ref_reuse, RANGES, 15, 1)


class StandInPipeline:
    """The methods attach wraps, nothing else (no torch)."""

    def forward(self, req):
        return None

    def predict_noise_maybe_with_cfg(self, *args, **kwargs):
        return None

    def predict_noise(self, *args, **kwargs):
        return None

    def scheduler_step_maybe_with_cfg(self, *args, **kwargs):
        return None


class WorkerSettingsTest(unittest.TestCase):
    def test_settings_round_trip_through_the_worker_environment(self):
        cases = [(reo.validate(RE_P, STEPS), rr.validate(P05C20), RANGES, 1, True),
                 (reo.validate({**RE_P, "compute": "dense", "threshold": 0.9}, STEPS), None, [[0, 3]], 2, False)]
        for settings, ref_reuse, ranges, fn, cache_dit in cases:
            with self.subTest(compute=settings.compute, ref_reuse=ref_reuse):
                payload = reo.settings_payload(settings, ref_reuse, ranges, fn, cache_dit)
                self.assertEqual(payload, {"settings": settings.to_dict(), "num_steps": STEPS,
                                           "ref_reuse": None if ref_reuse is None else ref_reuse.to_dict(),
                                           "uncond_ranges": ranges, "fn_blocks": fn, "cache_dit": cache_dit})
                self.assertEqual(json.loads(json.dumps(payload)), payload)
                environ = {}
                kwargs = reo.activate(payload, {"enforce_eager": False}, environ)
                self.assertEqual(kwargs, {"enforce_eager": False, "worker_extension_cls": omni_patch.WORKER_EXTENSION})
                self.assertEqual(environ, {reo.SETTINGS_ENV: json.dumps(payload)})
                attached = []

                class Pipeline:
                    def __init__(self):
                        self.built = True

                def spy(pipeline, settings, ref_reuse, uncond_ranges, fn_blocks, fns_factory=None, cache_dit=False):
                    attached.append((pipeline, settings, ref_reuse, uncond_ranges, fn_blocks, fns_factory, cache_dit))

                with mock.patch.object(reo, "attach", spy):
                    installed = reo.install_from_env(environ, Pipeline)
                    pipeline = Pipeline()
                self.assertEqual(installed, payload)
                self.assertEqual(attached, [(pipeline, settings, ref_reuse, ranges, fn, None, cache_dit)])
                self.assertTrue(pipeline.built)
                self.assertTrue(hasattr(Pipeline.__init__, "_region_omni_original"))

    def test_no_settings_install_nothing(self):
        class Pipeline:
            def __init__(self):
                pass

        original = Pipeline.__init__
        for environ in ({}, {reo.SETTINGS_ENV: ""}):
            with self.subTest(environ=environ):
                self.assertIsNone(reo.install_from_env(environ, Pipeline))
                self.assertIs(Pipeline.__init__, original)

    def test_bad_payloads_are_refused(self):
        good = reo.settings_payload(reo.validate(RE_P, STEPS), rr.validate(P05C20), RANGES, 1, False)
        cases = {
            "no num_steps": {key: value for key, value in good.items() if key != "num_steps"},
            "an extra key": {**good, "extra": 1},
            "compute sparse": {**good, "settings": {**good["settings"], "compute": "sparse"}},
            "ref_reuse rule x": {**good, "ref_reuse": {"rule": "x"}},
            "8 steps for refresh 9": {**good, "num_steps": 8},
            "num_steps true": {**good, "num_steps": True},
            "Fn 0": {**good, "fn_blocks": 0},
            "the refresh inside the guided steps": {**good, "uncond_ranges": [[0, 9]]},
            "not an object": [good],
        }

        class Pipeline:
            def __init__(self):
                pass

        original = Pipeline.__init__
        for name, payload in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                reo.install_from_env({reo.SETTINGS_ENV: json.dumps(payload)}, Pipeline)
            self.assertIs(Pipeline.__init__, original)

    def test_trace_extra_args_name_the_trace_file(self):
        path = Path("trace.json")
        self.assertEqual(reo.trace_extra_args(path), {"region_omni_trace_path": str(path.resolve())})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "region_omni worker telemetry missing"):
                reo.read_telemetry(Path(tmp) / "missing.json")

    def test_attach_refuses_reference_reuse_attached_with_another_plan(self):
        settings, p05c20 = reo.validate(RE_P, STEPS), rr.validate(P05C20)
        cases = {"uncond_ranges": ([[0, 4]], 1, False), "fn_blocks": (RANGES, 2, False),
                 "cache_dit": (RANGES, 1, True)}
        for name, (ranges, fn, cache_dit) in cases.items():
            with self.subTest(name):
                pipeline = StandInPipeline()
                rr.attach(pipeline, p05c20, ranges, fn, cache_dit=cache_dit)
                with self.assertRaisesRegex(RuntimeError, f"^region_omni: reference reuse runs .*{name}"):
                    reo.attach(pipeline, settings, p05c20, RANGES, 1)
                self.assertIsNone(pipeline._ref_reuse_omni_controller.region)
                self.assertNotIn("_region_omni_originals", vars(pipeline))
        pipeline = StandInPipeline()
        rr.attach(pipeline, p05c20, RANGES, 1, cache_dit=True)
        reo.attach(pipeline, settings, p05c20, RANGES, 1, cache_dit=True)
        self.assertIs(pipeline._ref_reuse_omni_controller.region, pipeline._region_omni_controller)


# --- the backend and the worker -------------------------------------------------------------------------------------
BASE_REF = "stack_omni:s16_first8_taylorseer"  # one GPU, 16 steps, guidance on 0-7, cache-dit TaylorSeer (Fn 1, Bn 0)
RR_REF = "stack_omni:s16_first8_taylorseer_rr_p05c20"
GUIDED = [[0, 8]]
GUIDANCE_SETTINGS = {"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True}  # what the base stack exports for guidance
EXPORTED = (reo.SETTINGS_ENV, rr.SETTINGS_ENV, go.SETTINGS_ENV, ro.SETTINGS_ENV, solver_omni.SETTINGS_ENV,
            magcache_qwen.SETTINGS_ENV, shift_omni.SETTINGS_ENV)


def guidance_trace(records, world_size=1):
    """The guidance trace of a request of the base stack whose transformer calls are ``records``."""
    return {"settings": GUIDANCE_SETTINGS, "status": "passed",
            "report": {**guidance_report(SimpleNamespace(records=records)), "uncond_forwards": 8, "cond_only_steps": 8,
                       "world_size": world_size}}


def ref_reuse_trace(section, records, sigmas):
    return {"settings": rr.settings_payload(rr.validate(section), GUIDED, 1, True), "status": "passed",
            "report": {"num_steps": STEPS, "sigmas": sigmas, "records": records, "world_size": 1}}


class RegionBackendTest(_FakeOmniTest):
    """stack_omni:s16_first8_taylorseer plus the region_omni section (and ref_reuse_omni's when given), on the fake
    vllm_omni of the stack tests."""

    def setUp(self):
        super().setUp()
        for env in (*EXPORTED, rr.CHECK_MATH_ENV):
            os.environ.pop(env, None)

    def built_config(self, ref):
        config = copy.deepcopy(built(ref))
        config["model_path"] = str(self.tmp)
        return config

    def region_config(self, section=RE_P, rr_section=None, **backend_kwargs):
        config = self.built_config(BASE_REF)
        if rr_section is not None:
            config[rr.SECTION] = dict(rr_section)
        config[reo.SECTION] = copy.deepcopy(section)
        config["backend_kwargs"].update(backend_kwargs)
        return config

    def assert_refused(self, config, pattern, error=ValueError):
        with self.assertRaisesRegex(error, pattern) as caught:
            VllmOmniBackend(config).initialize()
        self.assertEqual(self.omnis, [])  # no Omni, so nothing was started
        for env in EXPORTED:
            self.assertNotIn(env, os.environ)  # nothing was exported
        return caught.exception

    def refused(self, mutate, pattern, **backend_kwargs):
        config = self.region_config(**backend_kwargs)
        mutate(config)
        return self.assert_refused(config, f"{reo.SECTION}.*{pattern}")

    # the refusals of check_ref_reuse, named region_omni (check_region, plan_layout)
    def test_refuses_num_gpus_other_than_one(self):
        self.refused(lambda c: None, "one GPU", num_gpus=2)

    def test_refuses_cfg_parallel(self):
        self.refused(lambda c: None, "CFG parallel", parallel_config={"cfg_parallel_size": 2})
        self.refused(lambda c: None, "CFG parallel", num_gpus=2, parallel_config={"cfg_parallel_size": 2})

    def test_refuses_sequence_parallel(self):
        for key in ("ulysses_degree", "ring_degree"):
            with self.subTest(key):
                self.refused(lambda c: None, "sequence parallel", parallel_config={key: 2})
                self.refused(lambda c: None, "sequence parallel", num_gpus=2, parallel_config={key: 2})

    def test_refuses_full_compile_granularity(self):
        self.refused(lambda c: c["backend_kwargs"].update(diffusion_compile_granularity="full"), "granularity")

    def test_refuses_an_attention_backend_other_than_torch_sdpa(self):
        for backend in ("FLASH_ATTN_HUB", None):
            with self.subTest(backend):
                def mutate(config, backend=backend):
                    if backend is None:
                        del config["backend_kwargs"]["diffusion_attention_backend"]
                    else:
                        config["backend_kwargs"]["diffusion_attention_backend"] = backend
                self.refused(mutate, "TORCH_SDPA")

    def test_refuses_cache_dit_with_bn_blocks(self):
        error = self.refused(lambda c: c["backend_kwargs"]["cache_config"].update(Bn_compute_blocks=1),
                             "Bn_compute_blocks")
        self.assertEqual(getattr(error, omni.CHECK), "check_region")

    def test_refuses_cache_backends_other_than_none_and_cache_dit(self):
        for cache_backend in ("tea_cache", "mag_cache"):
            with self.subTest(cache_backend):
                self.refused(lambda c, cb=cache_backend: c["backend_kwargs"].update(cache_backend=cb), "cache_backend")

    def test_refuses_real_sampler(self):
        self.refused(lambda c: c.update({ro.SECTION: {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25,
                                                      "barriers": [8]}}), ro.SECTION)

    def test_refuses_flow_solver(self):
        self.refused(lambda c: c.update({solver_omni.SECTION: {"name": "unipc"}}), solver_omni.SECTION)

    def test_refuses_an_enabled_magcache(self):
        self.refused(lambda c: c.update({magcache_qwen.SECTION: {"enabled": True}}), magcache_qwen.SECTION)

    def test_refuses_a_compute_reducer(self):
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        config = self.region_config()
        config[reducer.name] = {"enabled": True}
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused(config, f"{reo.SECTION}.*{reducer.name}")

    def test_refuses_a_missing_guidance_section(self):
        self.refused(lambda c: c.pop(go.SECTION), go.SECTION)

    # the region's own refusals (region_omni settings, plan_patches)
    def test_refuses_a_refresh_before_the_cut(self):
        error = self.refused(lambda c: c[go.SECTION].update(uncond_ranges=[[0, 10]]), "refresh")
        self.assertEqual(getattr(error, omni.CHECK), "region_omni settings")

    def test_refuses_guidance_other_than_one_range_from_0(self):
        self.refused(lambda c: c[go.SECTION].update(uncond_ranges=[[0, 2], [4, 6]]), "one range from step 0")

    def test_refuses_cfg_cache_end(self):
        # k = 3 <= max_warmup_steps 4: the CFG cache's own check (check_cfg_cache, which runs first) passes, so the
        # region's refusal is the one that fires
        error = self.refused(lambda c: c[go.SECTION].update(uncond_ranges=[[0, 3]], cfg_cache_end=8), "cfg_cache_end")
        self.assertEqual(getattr(error, omni.CHECK), "region_omni settings")
        # k = 6 > 4 is refused by the CFG cache's check before the region's: still before any export
        config = self.region_config()
        config[go.SECTION].update(uncond_ranges=[[0, 6]], cfg_cache_end=8)
        error = self.assert_refused(config, f"{go.SECTION}.{go.CFG_CACHE_END} with cache_dit")
        self.assertEqual(getattr(error, omni.CHECK), "check_cfg_cache")

    def test_refuses_a_sigma_shift(self):
        # check_shift (plan_patches): the shift was not checked with the region, with or without reference reuse
        for name, rr_section in (("re_p", None), ("rr_p05c20_re_p", P05C20)):
            with self.subTest(name):
                config = self.region_config(RE_P, rr_section)
                config[shift_omni.SECTION] = {"shift": 3.0}
                error = self.assert_refused(
                    config, rf"^{shift_omni.SECTION} cannot be combined with {reo.SECTION} \(not checked\)$")
                self.assertEqual(getattr(error, omni.CHECK), "check_shift")

    def test_refuses_a_bad_section(self):
        for change, pattern in (({"compute": "sparse"}, "compute"), ({"cache_threshold": 0.03}, "cache_threshold"),
                                ({"refresh_step": [9, 12]}, "refresh_step")):
            with self.subTest(change):
                self.refused(lambda c, change=change: c[reo.SECTION].update(change), pattern)

    def test_refuses_an_inherited_settings_env(self):
        for config in (self.region_config(), self.built_config(BASE_REF)):  # the worker would install it either way
            with self.subTest(region=reo.SECTION in config):
                os.environ[reo.SETTINGS_ENV] = "{}"
                with self.assertRaisesRegex(RuntimeError, f"inherit {reo.SETTINGS_ENV}"):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])
                for env in EXPORTED[1:]:
                    self.assertNotIn(env, os.environ)

    def test_plan_patches_gives_a_missing_guidance_section_the_region_s_refusal(self):
        # plan_layout's check_region refuses it first; plan_patches alone must not fail on a missing key either
        config = self.region_config()
        del config[go.SECTION]
        with self.assertRaisesRegex(ValueError, f"^{reo.SECTION} needs a {go.SECTION} section") as caught:
            omni.plan_patches(config, omni.OmniLayout(1, None, 1, True))
        self.assertEqual(getattr(caught.exception, omni.CHECK), "region_omni settings")

    # the valid stacks
    def test_the_valid_stacks_initialize_and_export_the_payload(self):
        p05c20 = rr.validate(P05C20)
        cases = {"re0": ({**RE_P, "compute": "dense"}, None), "re_p": (RE_P, None), "rr_p05c20_re_p": (RE_P, P05C20)}
        for name, (section, rr_section) in cases.items():
            with self.subTest(name):
                self.omnis.clear()
                config = self.region_config(section, rr_section)
                before = dict(os.environ)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni_engine,) = self.omnis
                ref_reuse = None if rr_section is None else p05c20
                settings = reo.validate(section, STEPS)
                payload = reo.settings_payload(settings, ref_reuse, GUIDED, 1, True)
                rr_payload = None if ref_reuse is None else rr.settings_payload(ref_reuse, GUIDED, 1, True)
                exported = {reo.SETTINGS_ENV: json.dumps(payload), go.SETTINGS_ENV: json.dumps(GUIDANCE_SETTINGS)}
                if rr_payload is not None:
                    exported[rr.SETTINGS_ENV] = json.dumps(rr_payload)
                self.assertEqual({k: v for k, v in os.environ.items() if before.get(k) != v}, exported)
                self.assertEqual(omni_engine.kwargs,
                                 {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual((info[reo.SECTION], info[rr.SECTION], info[go.SECTION]),
                                 (payload, rr_payload, GUIDANCE_SETTINGS))
                plan, exports = omni.plan_omni(config)
                self.assertEqual((plan.region, plan.region_payload, exports.environ), (settings, payload, exported))
                backend.close()
                self.assertEqual(dict(os.environ), before)

    def plain_worker(self, rr_section):
        """The worker of a request without the region: the guidance trace (and reference reuse's)."""
        ctl = run_request(rr_section or P05C20)
        records = copy.deepcopy(ctl.records)

        def run(sampling):
            args = sampling.extra_args
            Path(args[go.TRACE_ARG]).write_text(json.dumps(guidance_trace(records)), encoding="utf-8")
            if rr_section is not None:
                trace = ref_reuse_trace(rr_section, records, ctl.sigmas)
                Path(args[rr.TRACE_ARG]).write_text(json.dumps(trace), encoding="utf-8")
        return run

    def test_without_the_section_nothing_changes(self):
        for ref, rr_section in ((BASE_REF, None), (RR_REF, P05C20)):
            with self.subTest(ref):
                self.omnis.clear()
                config = self.built_config(ref)
                before = dict(os.environ)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni_engine,) = self.omnis
                exported = {go.SETTINGS_ENV: json.dumps(GUIDANCE_SETTINGS)}
                rr_payload = None
                if rr_section is not None:
                    rr_payload = rr.settings_payload(rr.validate(rr_section), GUIDED, 1, True)
                    exported[rr.SETTINGS_ENV] = json.dumps(rr_payload)
                self.assertEqual(omni_engine.kwargs,
                                 {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual({k: v for k, v in os.environ.items() if before.get(k) != v}, exported)
                self.assertEqual({k: v for k, v in before.items() if k not in os.environ}, {})
                self.assertIsNone(info[reo.SECTION])
                self.assertEqual((info[rr.SECTION], info[go.SECTION]), (rr_payload, GUIDANCE_SETTINGS))
                plan, _ = omni.plan_omni(config)
                self.assertEqual((plan.region, plan.region_payload), (None, None))
                # a request: no region trace path asked for, no region metrics
                self.worker = self.plain_worker(rr_section)
                output = backend.generate(self.inference_request())
                traced_sections = [go.SECTION] + ([] if rr_section is None else [rr.SECTION])
                self.assertEqual(set(self.samplings[-1].extra_args),
                                 {go.TRACE_ARG, *([] if rr_section is None else [rr.TRACE_ARG])})
                self.assertEqual(set(output.metrics),
                                 {key for section in traced_sections for key in (section, f"{section}_trace_path")})
                if rr_section is not None:
                    self.assertNotIn("owned", output.metrics[rr.SECTION]["cond"])
                backend.close()
                self.assertEqual(dict(os.environ), before)

    # the request's traces
    def region_worker(self, rr_section=None, section=RE_P, payload=None, world_size=1, write_region=True):
        """The diffusion worker of one request: the traces a RegionRunTest run of the section leaves (its records and
        region report under the settings payload the backend exports, cache-dit on); (worker, the region trace, the
        guidance trace)."""
        with mock.patch.object(omni_patch, "distributed", return_value=(0, 1)):
            _, telemetry = traced(section, rr_section)
        report = telemetry["report"]
        records, sigmas = report["records"], report["sigmas"]
        ref_reuse = None if rr_section is None else rr.validate(rr_section)
        expected = reo.settings_payload(reo.validate(section, STEPS), ref_reuse, GUIDED, 1, True)
        region = {"settings": expected if payload is None else payload, "status": "passed",
                  "report": {**report, "world_size": world_size}}
        guidance = guidance_trace(records)

        def run(sampling):
            args = sampling.extra_args
            Path(args[go.TRACE_ARG]).write_text(json.dumps(guidance), encoding="utf-8")
            if rr_section is not None:
                trace = ref_reuse_trace(rr_section, records, sigmas)
                Path(args[rr.TRACE_ARG]).write_text(json.dumps(trace), encoding="utf-8")
            if write_region:
                Path(args[reo.TRACE_ARG]).write_text(json.dumps(region), encoding="utf-8")
        return run, region, guidance

    def generate(self, worker, config):
        backend = VllmOmniBackend(config)
        backend.initialize()
        self.worker = worker
        try:
            return backend.generate(self.inference_request())
        finally:
            backend.close()

    @unittest.skipUnless(torch is not None, "needs torch")
    def test_each_request_carries_the_region_trace_path(self):
        for rr_section in (None, P05C20):
            with self.subTest(rr_section=rr_section):
                worker, _, _ = self.region_worker(rr_section)
                output = self.generate(worker, self.region_config(RE_P, rr_section))
                args = self.samplings[-1].extra_args
                sections = [go.SECTION, reo.SECTION] + ([] if rr_section is None else [rr.SECTION])
                self.assertEqual(set(args), {f"{section}_trace_path" for section in sections})
                self.assertEqual(reo.TRACE_ARG, f"{reo.SECTION}_trace_path")
                self.assertEqual(len(set(args.values())), len(args))
                path = Path(args[reo.TRACE_ARG])
                self.assertEqual((path.parent, path.name[:len(reo.SECTION) + 1]), (self.tmp.resolve(), "region_omni-"))
                self.assertEqual(Path(output.metrics[f"{reo.SECTION}_trace_path"]).resolve(), path)

    @unittest.skipUnless(torch is not None, "needs torch")
    def test_metrics_carry_the_region_summary(self):
        settings = reo.validate(RE_P, STEPS)
        for rr_section in (None, P05C20):
            with self.subTest(rr_section=rr_section):
                worker, region, guidance = self.region_worker(rr_section)
                output = self.generate(worker, self.region_config(RE_P, rr_section))
                report, raw = region["report"], guidance["report"]
                ref_reuse = None if rr_section is None else rr.validate(rr_section)
                expected = reo.summarize(report["records"], raw, settings, ref_reuse, report["sigmas"], STEPS, GUIDED,
                                         report["region"])
                self.assertEqual(output.metrics[reo.SECTION], expected)
                self.assertEqual((expected["modes"], expected["refresh_step"], expected["edited_tokens"]),
                                 (MAIN_MODES, 9, len(EDITED)))
                self.assertTrue(Path(output.metrics[f"{reo.SECTION}_trace_path"]).is_file())
                self.assertIn(go.SECTION, output.metrics)
                if rr_section is None:
                    self.assertNotIn(rr.SECTION, output.metrics)
                    continue
                # reference reuse's summary skips the region's steps (owned) and counts them
                self.assertEqual(output.metrics[rr.SECTION],
                                 rr.summarize(report["records"], raw, ref_reuse, report["sigmas"], STEPS, GUIDED,
                                              owned=settings.owns))
                self.assertEqual(output.metrics[rr.SECTION]["cond"]["owned"], 6)
                self.assertEqual(output.metrics[rr.SECTION]["uncond"]["owned"], 3)

    @unittest.skipUnless(torch is not None, "needs torch")
    def test_missing_region_trace_is_refused(self):
        for rr_section in (None, P05C20):
            with self.subTest(rr_section=rr_section):
                worker, _, _ = self.region_worker(rr_section, write_region=False)
                with self.assertRaisesRegex(RuntimeError, f"{reo.SECTION} worker telemetry missing"):
                    self.generate(worker, self.region_config(RE_P, rr_section))

    @unittest.skipUnless(torch is not None, "needs torch")
    def test_a_region_trace_of_other_settings_is_refused(self):
        p05c20 = rr.validate(P05C20)
        others = {"threshold 0.9": reo.settings_payload(reo.validate({**RE_P, "threshold": 0.9}, STEPS), p05c20,
                                                        GUIDED, 1, True),
                  "no reference reuse": reo.settings_payload(reo.validate(RE_P, STEPS), None, GUIDED, 1, True),
                  "cache-dit off": reo.settings_payload(reo.validate(RE_P, STEPS), p05c20, GUIDED, 1, False)}
        for name, payload in others.items():
            with self.subTest(name):
                worker, _, _ = self.region_worker(P05C20, payload=payload)
                with self.assertRaisesRegex(RuntimeError, f"^{reo.SECTION} trace does not match the config"):
                    self.generate(worker, self.region_config(RE_P, P05C20))
        worker, _, _ = self.region_worker(P05C20, world_size=2)
        with self.assertRaisesRegex(RuntimeError, f"^{reo.SECTION} trace world size 2 != num_gpus 1"):
            self.generate(worker, self.region_config(RE_P, P05C20))

    @unittest.skipUnless(torch is not None, "needs torch")
    def test_region_records_that_the_plan_does_not_give_are_refused(self):
        worker, region, _ = self.region_worker(P05C20)
        record_of(region["report"]["records"], 5, "cond")["mode"] = "full"  # compact in the plan
        with self.assertRaisesRegex(RuntimeError, f"^{reo.SECTION} trace refused: step 5 cond mode is 'full'"):
            self.generate(worker, self.region_config(RE_P, P05C20))


class WorkerImportTest(unittest.TestCase):
    def test_region_is_installed_after_reference_reuse_and_before_guidance(self):
        """Importing the worker extension with the three payloads (what each diffusion worker does) installs
        ref_reuse_omni, then region_omni, then guidance_omni: the region's wrappers sit outside reference reuse's and
        inside guidance's."""
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline:
            def __init__(self):
                self.built = True

        names = ("vllm", "vllm.distributed", "vllm.distributed.device_communicators",
                 "vllm.distributed.device_communicators.shm_broadcast", "vllm_omni", "vllm_omni.diffusion",
                 "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
                 "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus")
        modules = {name: types.ModuleType(name) for name in names}
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        modules[names[-1]].QwenImageEditPlusPipeline = QwenImageEditPlusPipeline
        environ: dict[str, str] = {}
        p05c20 = rr.validate(P05C20)
        kwargs = rr.activate(p05c20, GUIDED, 1, True, {"num_gpus": 1}, environ)
        kwargs = reo.activate(reo.settings_payload(reo.validate(RE_P, STEPS), p05c20, GUIDED, 1, True), kwargs,
                              environ)
        go.activate(CfgSchedule.from_config({"uncond_ranges": GUIDED}, STEPS), kwargs, environ,
                    cache_branch=go.CACHEDIT)
        self.assertEqual(kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        order = []
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ), \
                mock.patch.object(rr, "attach", lambda pipeline, *a, **k: order.append("ref_reuse_omni")), \
                mock.patch.object(reo, "attach", lambda pipeline, *a, **k: order.append("region_omni")), \
                mock.patch.object(go, "attach", lambda pipeline, *a, **k: order.append("guidance_omni")):
            for env in (ro.SETTINGS_ENV, solver_omni.SETTINGS_ENV, shift_omni.SETTINGS_ENV):
                os.environ.pop(env, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual(worker.INSTALLED_REF_REUSE, json.loads(environ[rr.SETTINGS_ENV]))
            self.assertEqual(worker.INSTALLED_REGION, json.loads(environ[reo.SETTINGS_ENV]))
            self.assertEqual((worker.INSTALLED_SHIFT, worker.INSTALLED_SETTINGS, worker.INSTALLED_SOLVER),
                             (None, None, None))
            QwenImageEditPlusPipeline()
        self.assertEqual(order, ["ref_reuse_omni", "region_omni", "guidance_omni"])

    def test_without_the_region_payload_the_worker_installs_no_region(self):
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        names = ("vllm", "vllm.distributed", "vllm.distributed.device_communicators",
                 "vllm.distributed.device_communicators.shm_broadcast")
        modules = {name: types.ModuleType(name) for name in names}
        modules[names[-1]].MessageQueue = MessageQueue
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ), \
                mock.patch.object(omni_patch, "install_init_hook") as hook:
            for env in EXPORTED:
                os.environ.pop(env, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertIsNone(worker.INSTALLED_REGION)
        hook.assert_not_called()


if __name__ == "__main__":
    unittest.main()
