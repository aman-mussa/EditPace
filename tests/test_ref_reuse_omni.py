"""ref_reuse_omni, the torch-free part: settings, the refresh / reuse policy, the per-request controller, the trace
summary with its cross-check against the guidance trace, the block dispatcher, the pipeline wrappers and the lazy
install (four-category design, sections 2.2 and 3.1-3.6). The dispatcher tests run a fake of vLLM-Omni's loop and of
cache-dit's skip (plain Python numbers for tensors) under the real guidance wrappers.

The sigma grid and the cache-dit skip pattern are the ones of the design's table: 16 steps, guidance on steps 0-7,
the cond branch computed at 0, 1, 2, 3, 5, 7, 9, 11, 13, 14, 15 and the uncond branch at 0, 1, 2, 3, 5, 7.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editpace.backends import compute_reducers, magcache_qwen, omni_patch  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import ref_reuse_omni as rr  # noqa: E402
from editpace.backends import solver_omni  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from test_cachedit_guidance import CACHE_CONFIGS  # noqa: E402
from test_stack_omni import _FakeOmniTest  # noqa: E402

S = [1.0, 0.964, 0.926, 0.885, 0.841, 0.794, 0.744, 0.689, 0.630, 0.565, 0.495, 0.418, 0.333, 0.240, 0.136, 0.020]
STEPS = 16
RANGES = [[0, 8]]
LAYOUT = (4060, 4100, 40)
COND_COMPUTED = {0, 1, 2, 3, 5, 7, 9, 11, 13, 14, 15}
UNCOND_COMPUTED = {0, 1, 2, 3, 5, 7}

RULES = {
    "s10": {"rule": "sigma", "budget": 0.10},
    "p05c20": {"rule": "sigma_split", "budget_guided": 0.05, "budget_unguided": 0.20},
    "g3": {"rule": "grid", "every": 3},
    "s05": {"rule": "sigma", "budget": 0.05},
}


def guided(j: int) -> bool:
    return any(start <= j < end for start, end in RANGES)


def run_request(section, cond=COND_COMPUTED, uncond=UNCOND_COMPUTED, layout=LAYOUT, controller=None, ranges=RANGES,
                after_call=None):
    """One request through the controller the way the block dispatcher drives it: per call begin_call, on_computed
    at the first block >= Fn when the call computes, store_kv (blocks 1..3 here) on a capturing refresh, kv on a
    reuse, end_call (then after_call(controller), if given)."""
    settings = rr.validate(section)
    ctl = controller or rr.RefReuseController(settings)
    ctl.reset(S, STEPS, ranges)
    for j in range(STEPS):
        is_guided = _in(j, ranges)
        ctl.begin_step(j, is_guided)
        for branch in ("cond", "uncond") if is_guided else ("cond",):
            ctl.begin_call(branch, layout[0], layout)
            if j in (cond if branch == "cond" else uncond):
                for block in (1, 2, 3):
                    mode = ctl.on_computed()
                    if mode == "refresh" and ctl.current.capture:
                        ctl.store_kv(block, ("kv", j, block))
                    elif mode == "reuse":
                        assert ctl.kv(block) == ("kv", ctl.state[branch].kv_step, block)
            ctl.end_call()
            if after_call:
                after_call(ctl)
    return ctl


def pattern(ctl, branch):
    return " ".join(f"{r['step']}{'R' if r['mode'] == 'refresh' else 'U'}"
                    for r in ctl.records if r["branch"] == branch and r["computed"])


def guidance_report(ctl, **overrides):
    """The guidance trace's report for the same request: one cachedit_calls entry per call."""
    calls = [{"step": r["step"], "branch": r["branch"], "state": "non_cfg" if r["branch"] == "cond" else "cfg",
              "cache_step": r["step"], "computed": r["computed"]} for r in ctl.records]
    report = {"steps_total": STEPS, "uncond_indices": list(range(8)), "cachedit_calls": calls}
    report.update(overrides)
    return report


class DesignTableTest(unittest.TestCase):
    def check(self, name, cond, uncond, reuses):
        ctl = run_request(RULES[name])
        self.assertEqual(pattern(ctl, "cond"), cond)
        self.assertEqual(pattern(ctl, "uncond"), uncond)
        self.assertEqual(sum(r["mode"] == "reuse" for r in ctl.records), reuses)

    def test_rr_s10_matches_the_design_table(self):
        self.check("s10", "0R 1U 2U 3R 5U 7R 9R 11R 13R 14R 15R", "0R 1U 2U 3R 5U 7R", 6)

    def test_rr_p05c20_matches_the_design_table(self):
        self.check("p05c20", "0R 1U 2R 3U 5R 7R 9U 11R 13U 14R 15U", "0R 1U 2R 3U 5R 7R", 7)

    def test_rr_g3_matches_the_design_table(self):
        self.check("g3", "0R 1U 2U 3R 5U 7R 9U 11R 13U 14R 15U", "0R 1U 2U 3R 5U 7R", 9)

    def test_rr_s05_matches_the_design_table(self):
        self.check("s05", "0R 1U 2R 3U 5R 7R 9R 11R 13R 14R 15R", "0R 1U 2R 3U 5R 7R", 4)

    def test_records_carry_age_and_origin(self):
        ctl = run_request(RULES["s10"])
        by = {(r["step"], r["branch"]): r for r in ctl.records}
        reuse = by[(5, "cond")]
        self.assertEqual((reuse["mode"], reuse["kv_from_step"], reuse["age_steps"]), ("reuse", 3, 2))
        self.assertAlmostEqual(reuse["age_sigma"], 0.885 - 0.794)
        self.assertEqual(set(reuse), {"step", "sigma", "branch", "guided", "computed", "mode", "age_sigma",
                                      "age_steps", "kv_from_step", "captured"})
        self.assertEqual(by[(3, "cond")]["kv_from_step"], 3)
        self.assertTrue(by[(3, "cond")]["captured"])


class BudgetTest(unittest.TestCase):
    def test_budget_at_follows_the_guidance_of_the_step(self):
        split = rr.validate(RULES["p05c20"])
        self.assertEqual([rr.budget_at(split, j, guided) for j in (0, 7, 8, 15)], [0.05, 0.05, 0.20, 0.20])
        self.assertEqual(rr.budget_at(rr.validate(RULES["s10"]), 9, guided), 0.10)
        self.assertIsNone(rr.budget_at(rr.validate(RULES["g3"]), 9, guided))

    def test_budget_zero_always_refreshes_and_capture_always_captures(self):
        ctl = run_request({"rule": "sigma", "budget": 0.0, "capture": "always"})
        computed = [r for r in ctl.records if r["computed"]]
        self.assertEqual({r["mode"] for r in computed}, {"refresh"})
        self.assertTrue(all(r["captured"] for r in computed))
        # also the calls that could never reuse: uncond's last guided step, cond's last step
        self.assertTrue(any(r["step"] == 15 and r["branch"] == "cond" for r in computed))
        self.assertTrue(any(r["step"] == 7 and r["branch"] == "uncond" for r in computed))


class CaptureTest(unittest.TestCase):
    def capture_steps(self, section, branch):
        ctl = run_request(section)
        return [r["step"] for r in ctl.records if r["branch"] == branch and r["mode"] == "refresh" and r["captured"]]

    def test_capture_skipped_when_never_reusable(self):
        # cond 13 and 14: the next step is already 0.104 / 0.116 >= 0.10 away, later ones are older; cond 15 is the
        # last step; uncond 7 is the last guided step
        self.assertEqual(self.capture_steps(RULES["s10"], "cond"), [0, 3, 7, 9, 11])
        self.assertEqual(self.capture_steps(RULES["s10"], "uncond"), [0, 3])
        # step 8 is unguided: budget 0.20 against 0.059, so cond 7 is captured
        self.assertIn(7, self.capture_steps(RULES["p05c20"], "cond"))

    def test_capture_looks_at_every_later_budget_not_only_the_next(self):
        # guided budget 0.05 at step 6 (next step 0.055 away) but 0.20 at step 8, 0.114 away: still reusable there
        settings = rr.validate(RULES["p05c20"])
        self.assertTrue(rr.should_capture(settings, "cond", 6, S, STEPS, 7, guided))
        self.assertFalse(rr.should_capture(rr.validate(RULES["s05"]), "cond", 6, S, STEPS, 7, guided))

    def test_grid_rule_captures_until_the_last_step(self):
        settings = rr.validate(RULES["g3"])
        self.assertTrue(rr.should_capture(settings, "cond", 14, S, STEPS, 7, guided))
        self.assertFalse(rr.should_capture(settings, "cond", 15, S, STEPS, 7, guided))
        self.assertTrue(rr.should_capture(settings, "uncond", 6, S, STEPS, 7, guided))
        self.assertFalse(rr.should_capture(settings, "uncond", 7, S, STEPS, 7, guided))

    def test_uncond_capture_counts_only_later_steps_the_branch_still_runs(self):
        # ranges [[0, 4], [6, 8]]: the uncond branch does not run at steps 4 and 5. At step 3, step 4 is 0.044 away
        # (inside a 0.10 budget) but unguided; the later guided steps 6 and 7 are 0.141 and 0.196 away.
        gapped = lambda j: j < 4 or 6 <= j < 8  # noqa: E731
        settings = rr.validate(RULES["s10"])
        self.assertFalse(rr.should_capture(settings, "uncond", 3, S, STEPS, 7, gapped))
        self.assertTrue(rr.should_capture(settings, "cond", 3, S, STEPS, 7, gapped))  # cond runs at step 4
        self.assertTrue(rr.should_capture(settings, "uncond", 3, S, STEPS, 7, guided))  # no gap: step 4 counts
        grid = rr.validate(RULES["g3"])
        self.assertFalse(rr.should_capture(grid, "uncond", 3, S, STEPS, 7, gapped))  # steps 4 and 5 are within 3
        self.assertTrue(rr.should_capture(grid, "uncond", 4, S, STEPS, 7, gapped))  # step 6 is within 3 of 4

    def test_no_guided_step_means_no_uncond_capture(self):
        self.assertFalse(rr.should_capture(rr.validate(RULES["s10"]), "uncond", 0, S, STEPS, None, guided))


class ControllerTest(unittest.TestCase):
    def test_cached_calls_neither_refresh_nor_reuse(self):
        ctl = run_request(RULES["s10"])
        cached = [r for r in ctl.records if not r["computed"]]
        self.assertTrue(cached)
        self.assertEqual({r["mode"] for r in cached}, {"cached"})
        self.assertFalse(any(r["captured"] for r in cached))
        # cond step 4 sits between computed 3 and 5: j_r stays 3 through it, and step 5 reuses step 3's K/V
        self.assertEqual({r["step"]: r["kv_from_step"] for r in ctl.records if r["branch"] == "cond"}[4], 3)
        by = {(r["step"], r["branch"]): r for r in ctl.records}
        self.assertEqual((by[(5, "cond")]["mode"], by[(5, "cond")]["kv_from_step"]), ("reuse", 3))

    def test_cached_call_leaves_j_r_unchanged(self):
        settings = rr.validate(RULES["s10"])
        ctl = rr.RefReuseController(settings)
        ctl.reset(S, STEPS, RANGES)
        ctl.begin_step(0, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        ctl.on_computed()
        ctl.end_call()
        ctl.begin_step(1, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        record = ctl.end_call()
        self.assertEqual(record["mode"], "cached")
        self.assertFalse(record["computed"])
        self.assertEqual(ctl.state["cond"].j_r, 0)
        self.assertIsNone(ctl.current)

    def test_later_blocks_of_a_call_share_the_mode(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        for j in (0, 1):
            ctl.begin_step(j, True)
            ctl.begin_call("cond", LAYOUT[0], LAYOUT)
            modes = [ctl.on_computed() for _ in range(3)]
            self.assertEqual(len(set(modes)), 1)
            if modes[0] == "refresh":
                ctl.store_kv(1, "kv")
            ctl.end_call()
        self.assertEqual(ctl.records[-1]["mode"], "reuse")

    def test_layout_change_forces_refresh(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        for j, layout in ((0, LAYOUT), (1, (4060, 4100, 41))):
            ctl.begin_step(j, True)
            ctl.begin_call("cond", LAYOUT[0], layout)
            ctl.on_computed()
            if ctl.current.mode == "refresh":
                ctl.store_kv(1, "kv")
            ctl.end_call()
        self.assertEqual([r["mode"] for r in ctl.records], ["refresh", "refresh"])

    def test_a_new_request_starts_with_empty_caches(self):
        ctl = run_request(RULES["s10"])
        ctl = run_request(RULES["s10"], layout=(2000, 2040, 40), controller=ctl)
        self.assertEqual(len(ctl.records), 24)
        self.assertEqual(ctl.records[0]["mode"], "refresh")
        self.assertEqual(ctl.records[0]["step"], 0)
        self.assertEqual(sum(1 for r in ctl.records if r["step"] == 0), 2)
        ctl.reset(S, STEPS, RANGES)
        self.assertEqual((ctl.records, ctl.state["cond"].j_r, ctl.state["uncond"].freed), ([], None, False))

    def test_first_computed_call_of_a_branch_refreshes(self):
        # cond skips steps 0 and 1 (cached), so its first computed call is step 2; it must refresh, and the uncond
        # branch's first computed call too, whatever the other branch did
        ctl = run_request(RULES["s10"], cond=COND_COMPUTED - {0, 1}, uncond=UNCOND_COMPUTED - {0})
        first = {b: next(r for r in ctl.records if r["branch"] == b and r["computed"]) for b in ("cond", "uncond")}
        self.assertEqual((first["cond"]["step"], first["cond"]["mode"]), (2, "refresh"))
        self.assertEqual((first["uncond"]["step"], first["uncond"]["mode"]), (1, "refresh"))

    def test_uncond_cache_is_freed_after_the_last_guided_step(self):
        seen = {}

        def after_call(ctl):
            if ctl.records[-1]["step"] == 8:  # the first unguided step: cond is cached, its step-7 K/V stay
                seen.update({b: (ctl.state[b].freed, dict(ctl.state[b].kv)) for b in ("cond", "uncond")})

        run_request(RULES["s10"], after_call=after_call)
        self.assertEqual(seen["uncond"], (True, {}))
        self.assertEqual(seen["cond"], (False, {block: ("kv", 7, block) for block in (1, 2, 3)}))

    def test_both_caches_are_freed_when_the_last_call_ends(self):
        # rr0 and the rules that capture at step 14 would otherwise hold a branch's K/V through the VAE decode and
        # into the next request; the records still say where each call's K/V came from
        rr0 = {"rule": "sigma", "budget": 0.0, "capture": "always"}
        for name, section in (("rr0", rr0), ("p05c20", RULES["p05c20"]), ("g3", RULES["g3"])):
            with self.subTest(name):
                held = []
                ctl = run_request(section, after_call=lambda c: held.append(len(c.state["cond"].kv)))
                self.assertGreater(held[-2], 0)  # cond held K/V before the last call
                for branch in ("cond", "uncond"):
                    state = ctl.state[branch]
                    self.assertEqual((state.kv, state.kv_step, state.freed), ({}, None, True))
        self.assertEqual(run_request(rr0).records[-1]["kv_from_step"], 15)
        # every step guided: the last step's cond call leaves the uncond K/V to the uncond call that reads them
        snapshots = []
        every = set(range(STEPS))
        ctl = run_request({"rule": "grid", "every": 2}, cond=every, uncond=every, ranges=[[0, STEPS]],
                          after_call=lambda c: snapshots.append({b: dict(c.state[b].kv) for b in ("cond", "uncond")}))
        last_cond, last_uncond = ctl.records[-2:]
        self.assertEqual([(r["step"], r["branch"], r["mode"]) for r in (last_cond, last_uncond)],
                         [(15, "cond", "reuse"), (15, "uncond", "reuse")])
        self.assertEqual(snapshots[-2]["uncond"], {block: ("kv", 14, block) for block in (1, 2, 3)})
        self.assertEqual(snapshots[-1], {"cond": {}, "uncond": {}})

    def test_notes_keep_the_largest_value_of_the_call_and_a_nan(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        with self.assertRaises(RuntimeError):
            ctl.note("err", 1.0)  # outside a call
        ctl.begin_step(0, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        for value in (0.2, 0.5, 0.1):
            ctl.note("err", value)
        for value in (0.1, float("nan"), 0.3):
            ctl.note("bad", value)
        record = ctl.end_call()
        self.assertEqual(record["err"], 0.5)
        self.assertTrue(math.isnan(record["bad"]))
        ctl.begin_call("uncond", LAYOUT[0], LAYOUT)
        self.assertNotIn("err", ctl.end_call())  # notes belong to their call

    def test_uncond_call_after_free_raises(self):
        ctl = run_request(RULES["s10"])
        ctl.begin_step(8, False)  # already freed; a guidance plan that still calls uncond must not reuse
        with self.assertRaisesRegex(RuntimeError, "uncond"):
            ctl.begin_call("uncond", LAYOUT[0], LAYOUT)
        self.assertIsNone(ctl.current)

    def test_kv_from_another_step_raises(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        ctl.begin_step(0, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        ctl.on_computed()
        ctl.store_kv(1, "kv0")
        ctl.store_kv(2, "kv0")
        ctl.end_call()
        ctl.begin_step(3, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        self.assertEqual(ctl.on_computed(), "refresh")
        ctl.store_kv(1, "kv3")  # block 2 keeps step 0's K/V: a partial capture
        ctl.end_call()
        ctl.begin_step(5, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        self.assertEqual(ctl.on_computed(), "reuse")
        self.assertEqual(ctl.kv(1), "kv3")
        with self.assertRaisesRegex(RuntimeError, "block 2"):
            ctl.kv(2)

    def test_kv_without_capture_raises(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        ctl.begin_step(13, False)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        ctl.on_computed()
        self.assertFalse(ctl.current.capture)
        with self.assertRaises(RuntimeError):
            ctl.kv(1)

    def test_a_step_whose_guidance_differs_from_the_settings_raises(self):
        # the wrapper passes guidance's do_true_cfg: a mismatch means guidance's plan and uncond_ranges differ
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        for j, wrong in ((0, False), (7, False), (8, True), (15, True)):
            with self.subTest(step=j), self.assertRaisesRegex(RuntimeError, "guidance"):
                ctl.begin_step(j, wrong)
        self.assertIsNone(ctl.step)  # a refused step is not begun
        ctl.begin_step(8, False)

    def test_calls_are_refused_outside_the_protocol(self):
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        with self.assertRaises(RuntimeError):
            ctl.on_computed()
        with self.assertRaises(RuntimeError):
            ctl.end_call()
        with self.assertRaises(RuntimeError):
            ctl.store_kv(1, "kv")
        ctl.begin_step(0, True)
        ctl.begin_call("cond", LAYOUT[0], LAYOUT)
        with self.assertRaises(RuntimeError):
            ctl.store_kv(1, "kv")  # before on_computed decided to capture
        with self.assertRaises(RuntimeError):
            ctl.begin_call("uncond", LAYOUT[0], LAYOUT)


class ValidateTest(unittest.TestCase):
    def test_validate_returns_the_settings_and_round_trips(self):
        for section in RULES.values():
            settings = rr.validate({**section})
            self.assertEqual(rr.RefReuseSettings.from_dict(settings.to_dict()), settings)
        s10 = rr.validate(RULES["s10"])
        self.assertEqual((s10.rule, s10.budget, s10.every, s10.capture), ("sigma", 0.10, None, "when_reusable"))
        self.assertEqual(rr.validate({"rule": "grid", "every": 3, "capture": "always"}).capture, "always")

    def test_validate_refuses_bad_sections(self):
        bad = [{"rule": "magic", "budget": 0.1},
               {"rule": "sigma", "budget": 0.1, "extra": 1},
               {"rule": "sigma", "budget": -0.1},
               {"rule": "sigma"},
               {"rule": "sigma", "budget": 0.1, "every": 3},
               {"rule": "sigma_split", "budget_guided": 0.05},
               {"rule": "sigma_split", "budget_guided": -0.05, "budget_unguided": 0.2},
               {"rule": "grid", "every": 1},
               {"rule": "grid", "every": 2.5},
               {"rule": "grid", "every": True},
               {"rule": "sigma", "budget": 0.1, "capture": "sometimes"},
               {"budget": 0.1},
               {"rule": ["sigma"], "budget": 0.1},
               {"rule": {"sigma": 1}, "budget": 0.1},
               "sigma", None]
        for section in bad:
            with self.subTest(section=section), self.assertRaises(ValueError):
                rr.validate(section)


class SummarizeTest(unittest.TestCase):
    def setUp(self):
        self.settings = rr.validate(RULES["s10"])
        self.ctl = run_request(RULES["s10"])
        self.records = copy.deepcopy(self.ctl.records)
        self.report = guidance_report(self.ctl)

    def summarize(self, records=None, report=None, settings=None):
        return rr.summarize(self.records if records is None else records, self.report if report is None else report,
                            settings or self.settings, S, STEPS, RANGES)

    def test_summarize_cross_checks_against_the_guidance_trace(self):
        out = self.summarize()
        self.assertEqual(out["cond"], {"calls": 16, "computed": 11, "refresh": 8, "reuse": 3, "cached": 5,
                                       "captured": 5})
        self.assertEqual(out["uncond"], {"calls": 8, "computed": 6, "refresh": 3, "reuse": 3, "cached": 2,
                                         "captured": 2})
        self.assertEqual(out["reuse_age_sigma"]["max"], max(r["age_sigma"] for r in self.records
                                                           if r["mode"] == "reuse"))
        self.assertAlmostEqual(out["reuse_age_sigma"]["median"], 0.074, places=3)

    def test_summarize_without_cachedit_checks_against_the_call_plan(self):
        ctl = run_request(RULES["s10"], cond=set(range(16)), uncond=set(range(8)))
        out = rr.summarize(ctl.records, {"steps_total": STEPS, "uncond_indices": list(range(8))}, self.settings, S,
                           STEPS, RANGES)
        self.assertEqual((out["cond"]["calls"], out["uncond"]["calls"], out["cond"]["cached"]), (16, 8, 0))
        with self.assertRaisesRegex(RuntimeError, "call"):
            rr.summarize(ctl.records[:-1], {"steps_total": STEPS, "uncond_indices": list(range(8))}, self.settings,
                         S, STEPS, RANGES)

    def test_no_reuse_has_no_age_summary(self):
        settings = rr.validate({"rule": "sigma", "budget": 0.0, "capture": "always"})
        ctl = run_request({"rule": "sigma", "budget": 0.0, "capture": "always"})
        out = rr.summarize(ctl.records, guidance_report(ctl), settings, S, STEPS, RANGES)
        self.assertEqual(out["reuse_age_sigma"], {"median": None, "max": None})

    def test_a_missing_or_reordered_call_raises(self):
        with self.assertRaisesRegex(RuntimeError, "calls"):
            self.summarize(records=self.records[:-1])
        swapped = copy.deepcopy(self.records)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        with self.assertRaisesRegex(RuntimeError, "calls"):
            self.summarize(records=swapped)

    def test_a_computed_flag_that_differs_from_the_guidance_trace_raises(self):
        records = copy.deepcopy(self.records)
        row = next(r for r in records if r["step"] == 4 and r["branch"] == "cond")
        row["computed"] = True
        with self.assertRaisesRegex(RuntimeError, "computed"):
            self.summarize(records=records)

    def test_a_mode_that_differs_from_the_policy_raises(self):
        records = copy.deepcopy(self.records)
        row = next(r for r in records if r["step"] == 5 and r["branch"] == "cond")
        row["mode"] = "refresh"
        with self.assertRaisesRegex(RuntimeError, "mode"):
            self.summarize(records=records)
        records = copy.deepcopy(self.records)
        next(r for r in records if r["step"] == 13 and r["branch"] == "cond")["captured"] = True
        with self.assertRaisesRegex(RuntimeError, "captured"):
            self.summarize(records=records)

    def test_settings_of_another_rule_do_not_match_the_modes(self):
        with self.assertRaisesRegex(RuntimeError, "mode"):
            self.summarize(settings=rr.validate(RULES["s05"]))

    def test_an_uncond_record_after_the_last_guided_step_raises(self):
        records = copy.deepcopy(self.records)
        late = dict(next(r for r in records if r["step"] == 7 and r["branch"] == "uncond"), step=8, guided=False)
        records.insert(records.index(next(r for r in records if r["step"] == 8)) + 1, late)
        calls = [{"step": r["step"], "branch": r["branch"], "state": "x", "cache_step": r["step"],
                  "computed": r["computed"]} for r in records]
        with self.assertRaisesRegex(RuntimeError, "after the last guided step"):
            self.summarize(records=records, report=dict(self.report, cachedit_calls=calls))

    def test_a_first_computed_record_that_is_not_a_refresh_raises(self):
        records = copy.deepcopy(self.records)
        row = next(r for r in records if r["step"] == 0 and r["branch"] == "cond")
        row.update(mode="reuse", captured=False)
        with self.assertRaisesRegex(RuntimeError, "first computed"):
            self.summarize(records=records)


# --- the dispatcher, the wrappers and the install, on a fake vLLM-Omni loop ----------------------------------------
N_BLOCKS = 60
N_TARGET, N_REF, N_TEXT = 4, 4, 3


class Rows:
    """A stand-in for a tensor: a value and the shape the wrappers read."""

    def __init__(self, value, rows):
        self.value, self.shape = value, (1, rows, 8)


class FakeBlock:
    """A transformer block: the call goes Module.__call__ -> the instance's forward, as in torch."""

    def __init__(self, index):
        self.index, self.invocations, self.original_runs = index, 0, 0

    def forward(self, hidden, encoder, temb=None):
        self.original_runs += 1
        return encoder, hidden + 1.0

    def __call__(self, *args, **kwargs):
        self.invocations += 1
        return self.forward(*args, **kwargs)


class FakeTransformer:
    """cache-dit around the blocks with Bn = 0: blocks below fn always run, the rest only when the call computes.
    Which (step, branch) call it is comes from its own call counter against the loop's plan."""

    def __init__(self, fn, plan, computes, fail_at=None):
        self.blocks = [FakeBlock(i) for i in range(N_BLOCKS)]
        self.transformer_blocks = self.blocks
        self.fn, self.plan, self.computes, self.fail_at = fn, plan, computes, fail_at
        self.call_index = 0

    def __call__(self, hidden_states, encoder_hidden_states, img_shapes, **kwargs):
        step, branch = self.plan[self.call_index]
        if self.call_index == self.fail_at:
            raise ValueError("transformer failed")
        self.call_index += 1
        computed = self.computes(step, branch)
        h, enc = hidden_states.value, encoder_hidden_states.value
        for block in self.blocks:
            if block.index < self.fn or computed:
                enc, h = block(h, enc, temb=0.0)
        return h


class FakeScheduler:
    def __init__(self, steps):
        self.steps = steps
        self.set_timesteps()

    def set_timesteps(self):
        self.sigmas = (S + [0.0])[:self.steps] + [0.0]
        self.timesteps = [1000 * s for s in self.sigmas[:-1]]
        self.step_index = None

    def step(self):
        self.step_index = (self.step_index or 0) + 1


class FakePipeline:
    """QwenImageEditPlusPipeline's loop in vLLM-Omni 0.26: forward -> diffuse over the scheduler's steps, per step
    predict_noise_maybe_with_cfg, which calls predict_noise for the cond branch and, with true CFG, the uncond one."""

    def __init__(self, steps=STEPS, fn=1, computes=lambda step, branch: True, n_target=N_TARGET, fail_at=None,
                 run_steps=None, ranges=RANGES):
        self.scheduler = FakeScheduler(steps)
        self.od_config = SimpleNamespace(enforce_eager=True)  # no region compile: the blocks keep their own forward
        self.n_target, self.run_steps, self.ranges = n_target, run_steps, ranges
        self.computes, self.fn, self.fail_at = computes, fn, fail_at
        self.transformer = FakeTransformer(fn, [], computes, fail_at)

    def predict_noise(self, **kwargs):
        return self.transformer(**kwargs)

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        cond = self.predict_noise(**positive_kwargs)
        if not do_true_cfg:
            return cond
        uncond = self.predict_noise(**negative_kwargs)
        return uncond + true_cfg_scale * (cond - uncond)

    def branch_kwargs(self, j):
        shapes = [[(1, 2, self.n_target // 2), (1, 2, N_REF // 2)]]
        rows = self.n_target + N_REF
        return ({"hidden_states": Rows(1.0 + j, rows), "encoder_hidden_states": Rows(0.5, N_TEXT),
                 "img_shapes": shapes},
                {"hidden_states": Rows(100.0 + j, rows), "encoder_hidden_states": Rows(0.25, N_TEXT),
                 "img_shapes": shapes})

    def forward(self, req):
        self.scheduler.set_timesteps()
        # as QwenImageEditPlusPipeline.forward: scale None means 4.0; true CFG needs a negative prompt
        scale = req.sampling_params.true_cfg_scale or 4.0
        cfg = scale > 1 and req.negative
        guided = [j for j in range(len(self.scheduler.timesteps)) if _in(j, self.ranges)] if cfg else []
        self.transformer.plan = [(j, b) for j in range(len(self.scheduler.timesteps))
                                 for b in (("cond", "uncond") if j in guided else ("cond",))]
        self.transformer.call_index = 0
        total = 0.0
        for j in range(self.run_steps or len(self.scheduler.timesteps)):
            positive, negative = self.branch_kwargs(j)
            total += self.predict_noise_maybe_with_cfg(cfg, scale, positive, negative, True, None)
            self.scheduler.step()
        return total


class ExtraCallPipeline(FakePipeline):
    """A loop that makes one transformer call more than sequential CFG at the steps extra_at(do_true_cfg) picks."""

    def __init__(self, extra_at, **kwargs):
        super().__init__(**kwargs)
        self.extra_at = extra_at

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        out = super().predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                                   cfg_normalize, output_slice, kwargs)
        if self.extra_at(do_true_cfg):
            self.predict_noise(**positive_kwargs)
        return out


def _in(j, ranges):
    return any(start <= j < end for start, end in ranges)


class Log:
    def __init__(self):
        self.captures, self.reuses = [], []
        self.request = 0  # TaggedFns tag every K/V with it


class FakeFns:
    """Block functions that leave a trace: capture returns a K/V tagged with its branch, step and block."""

    check = None  # as BlockFns: no math check

    def __init__(self, index, log, context):
        self.index, self.log, self.context = index, log, context

    def capture(self, args, kwargs, n):
        call = self.context()
        kv = (call.branch, call.step, self.index)
        self.log.captures.append({"kv": kv, "args": args, "kwargs": dict(kwargs), "n": n})
        return kv

    def reuse(self, args, kwargs, kv, n):
        call = self.context()
        self.log.reuses.append({"branch": call.branch, "step": call.step, "index": self.index, "kv": kv, "n": n})
        return args[1], args[0] + 1000.0 + kv[1] + (10.0 if kv[0] == "uncond" else 0.0)


class TaggedFns(FakeFns):
    """FakeFns whose K/V also carry the request that captured them (log.request)."""

    def capture(self, args, kwargs, n):
        return super().capture(args, kwargs, n) + (self.log.request,)


def request(trace=None, scale=4.0, negative=True):
    extra_args = {rr.TRACE_ARG: str(trace)} if trace else {}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args),
                           negative=negative)


def plan_computes(step, branch):
    return step in (COND_COMPUTED if branch == "cond" else UNCOND_COMPUTED)


def built(section=RULES["s10"], fn=1, ranges=RANGES, factory=None, guidance_ranges=RANGES,
          pipeline_cls=FakePipeline, **kwargs):
    """A fake pipeline with ref_reuse attached (fake block functions) and, as in the worker, guidance outside."""
    log = Log()
    pipeline = pipeline_cls(fn=fn, ranges=guidance_ranges, **kwargs)

    def context():
        return pipeline._ref_reuse_omni_controller.current

    factory = factory or (lambda block, index: FakeFns(index, log, context))
    rr.attach(pipeline, rr.validate(section), ranges, fn, factory)
    go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": guidance_ranges}, STEPS))
    return pipeline, log


def built_alone(section=RULES["s10"], ranges=RANGES, **kwargs):
    """ref_reuse without guidance: the loop runs true CFG at every step, so ranges must cover every step."""
    log = Log()
    pipeline = FakePipeline(ranges=ranges, **kwargs)
    rr.attach(pipeline, rr.validate(section), ranges, 1,
              lambda block, index: FakeFns(index, log, lambda: pipeline._ref_reuse_omni_controller.current))
    return pipeline, log


def blocks_of(pipeline):
    return pipeline.transformer.blocks


class DispatcherTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(omni_patch, "distributed", return_value=(0, 1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def dispatch(self, fn_blocks=1):
        """One block with a dispatcher, driven by hand."""
        ctl = rr.RefReuseController(rr.validate(RULES["s10"]))
        ctl.reset(S, STEPS, RANGES)
        log = Log()
        block = FakeBlock(5)
        fns = FakeFns(5, log, lambda: ctl.current)
        block.forward = rr.BlockDispatcher(5, block.forward, ctl, fns, fn_blocks)
        return ctl, block, log

    def test_dispatcher_passes_through_without_a_call_context(self):
        ctl, block, log = self.dispatch()
        self.assertEqual(block(1.0, 0.5), (0.5, 2.0))
        self.assertEqual((block.original_runs, log.captures, log.reuses, ctl.records), (1, [], [], []))

    def test_the_warm_up_request_runs_untracked(self):
        # the runner's warm-up: one step, no true CFG, no trace path; ranges [[0, 8]] would call step 0 guided
        pipeline, log = built(steps=1)
        pipeline.forward(request(scale=1.0))
        self.assertEqual((log.captures, log.reuses, pipeline._ref_reuse_omni_controller.records), ([], [], []))
        self.assertEqual([block.original_runs for block in blocks_of(pipeline)], [1] * N_BLOCKS)

    def test_refresh_calls_run_the_original_block_and_capture_from_the_block_input(self):
        ctl, block, log = self.dispatch()
        ctl.begin_step(0, True)
        ctl.begin_call("cond", N_TARGET, LAYOUT)
        out = block(3.0, 0.5, temb=0.7)
        self.assertEqual(out, (0.5, 4.0))  # the original block's own output
        self.assertEqual(block.original_runs, 1)
        (capture,) = log.captures
        self.assertEqual((capture["args"], capture["kwargs"], capture["n"]), ((3.0, 0.5), {"temb": 0.7}, N_TARGET))
        self.assertEqual(ctl.state["cond"].kv, {5: ("cond", 0, 5)})
        self.assertEqual(ctl.current.mode, "refresh")
        # no capture when no later call could reuse the K/V (cond at the last step)
        ctl.end_call()
        ctl.reset(S, STEPS, RANGES)
        ctl.begin_step(15, False)
        ctl.begin_call("cond", N_TARGET, LAYOUT)
        block(3.0, 0.5)
        self.assertEqual((len(log.captures), ctl.state["cond"].kv), (1, {}))

    def reuse_setup(self):
        ctl, block, log = self.dispatch()
        ctl.begin_step(0, True)
        for branch, hidden in (("cond", 1.0), ("uncond", 100.0)):
            ctl.begin_call(branch, N_TARGET, LAYOUT)
            block(hidden, 0.5)
            ctl.end_call()
        ctl.begin_step(1, True)
        return ctl, block, log

    def test_reuse_calls_use_the_cached_kv_of_the_same_branch_and_block(self):
        ctl, block, log = self.reuse_setup()
        runs = block.original_runs
        for branch, want in (("cond", ("cond", 0, 5)), ("uncond", ("uncond", 0, 5))):
            ctl.begin_call(branch, N_TARGET, LAYOUT)
            out = block(2.0, 0.5)
            ctl.end_call()
            self.assertEqual(out, (0.5, 1002.0 if branch == "cond" else 1012.0))  # the fake's h + 1000 + tags of the kv
            self.assertEqual(log.reuses[-1]["kv"], want)
            self.assertEqual((log.reuses[-1]["index"], log.reuses[-1]["n"]), (5, N_TARGET))
        self.assertEqual(block.original_runs, runs)  # a reuse call never runs the original block
        self.assertEqual([r["mode"] for r in ctl.records], ["refresh", "refresh", "reuse", "reuse"])

    def test_swapping_branch_caches_changes_the_output(self):
        outputs = []
        for swap in (False, True):
            ctl, block, log = self.reuse_setup()
            if swap:
                cond, uncond = ctl.state["cond"], ctl.state["uncond"]
                cond.kv, uncond.kv = uncond.kv, cond.kv
            ctl.begin_call("cond", N_TARGET, LAYOUT)
            outputs.append(block(2.0, 0.5))
            self.assertEqual(log.reuses[-1]["kv"], ("uncond", 0, 5) if swap else ("cond", 0, 5))
        self.assertNotEqual(outputs[0], outputs[1])

    def test_blocks_below_fn_always_run_the_original(self):
        pipeline, log = built(fn=2, computes=plan_computes)
        pipeline.forward(request())
        records = pipeline._ref_reuse_omni_controller.records
        self.assertGreater(sum(r["mode"] == "reuse" for r in records), 0)
        for block in blocks_of(pipeline)[:2]:
            self.assertEqual(block.original_runs, block.invocations)  # every call, reuse calls too
            self.assertEqual(block.invocations, 24)
        self.assertEqual({c["kv"][2] for c in log.captures} | {r["index"] for r in log.reuses},
                         set(range(2, N_BLOCKS)))
        refreshes = sum(r["mode"] == "refresh" for r in records)
        self.assertEqual([b.original_runs for b in blocks_of(pipeline)[2:]], [refreshes] * (N_BLOCKS - 2))

    def test_cached_calls_only_touch_blocks_below_fn(self):
        pipeline, log = built(fn=1, computes=plan_computes)
        pipeline.forward(request())
        records = pipeline._ref_reuse_omni_controller.records
        computed = sum(r["computed"] for r in records)
        self.assertEqual((len(records), computed), (24, 17))
        blocks = blocks_of(pipeline)
        self.assertEqual(blocks[0].invocations, 24)  # block 0 sees every call, cached ones too
        self.assertEqual({b.invocations for b in blocks[1:]}, {computed})  # blocks 1-59 only the computing calls
        self.assertEqual(sum(r["mode"] == "cached" for r in records), 7)

    def test_branch_labels_follow_the_per_step_call_order_across_the_cut(self):
        pipeline, log = built(computes=lambda step, branch: True)
        pipeline.forward(request())
        records = pipeline._ref_reuse_omni_controller.records
        want = [(j, b) for j in range(16) for b in (("cond", "uncond") if j < 8 else ("cond",))]
        self.assertEqual([(r["step"], r["branch"]) for r in records], want)
        self.assertEqual(len(records), 24)
        self.assertEqual([r["guided"] for r in records], [j < 8 for j, _ in want])
        # the K/V a call reuses is its own branch's (every refresh and reuse of a branch tags its own branch)
        self.assertTrue(log.reuses)
        for reuse in log.reuses:
            self.assertEqual(reuse["kv"][0], reuse["branch"])
        self.assertEqual({c["kv"][0] for c in log.captures if c["kv"][1] == 3}, {"cond", "uncond"})

    def test_reuse_follows_the_policy_end_to_end(self):
        pipeline, log = built(computes=plan_computes)
        pipeline.forward(request())
        controller = pipeline._ref_reuse_omni_controller
        self.assertEqual(pattern(controller, "cond"), "0R 1U 2U 3R 5U 7R 9R 11R 13R 14R 15R")
        self.assertEqual(pattern(controller, "uncond"), "0R 1U 2U 3R 5U 7R")
        for reuse in log.reuses:
            record = next(r for r in controller.records if (r["step"], r["branch"]) == (reuse["step"], reuse["branch"]))
            self.assertEqual(reuse["kv"], (reuse["branch"], record["kv_from_step"], reuse["index"]))

    def test_call_context_is_cleared_when_the_call_raises(self):
        pipeline, log = built(computes=lambda step, branch: True, fail_at=5)
        controller = pipeline._ref_reuse_omni_controller
        with self.assertRaisesRegex(ValueError, "transformer failed"):
            pipeline.forward(request())
        self.assertIsNone(controller.current)
        self.assertEqual(len(controller.records), 5)  # the failed call leaves no record
        runs = [b.original_runs for b in blocks_of(pipeline)]
        self.assertEqual(blocks_of(pipeline)[3](1.0, 0.5), (0.5, 2.0))  # outside a call: the original block
        self.assertEqual(blocks_of(pipeline)[3].original_runs, runs[3] + 1)
        pipeline.transformer.fail_at = None
        pipeline.forward(request())  # the next request starts clean
        self.assertEqual(len(controller.records), 24)

    def test_each_request_starts_with_empty_caches(self):
        # the same image size twice, so only the per-request reset (not the layout check) keeps the second request
        # from reading the first request's K/V; every K/V is tagged with the request that captured it
        log = Log()

        def factory(block, index):
            return TaggedFns(index, log, lambda: pipeline._ref_reuse_omni_controller.current)

        pipeline, _ = built(computes=plan_computes, factory=factory)
        controller = pipeline._ref_reuse_omni_controller
        log.request = 1
        pipeline.forward(request())
        first = copy.deepcopy(controller.records)
        reuses = len(log.reuses)
        log.request = 2
        pipeline.forward(request())
        self.assertEqual(len(controller.records), 24)
        self.assertEqual([r["mode"] for r in controller.records], [r["mode"] for r in first])
        self.assertEqual(controller.records[0]["mode"], "refresh")
        second = log.reuses[reuses:]
        self.assertEqual(len(second), reuses)
        self.assertEqual({r["kv"][3] for r in log.reuses[:reuses]}, {1})
        self.assertEqual({r["kv"][3] for r in second}, {2})  # never the first request's K/V

    def test_no_kv_is_held_through_the_decode(self):
        # QwenImageEditPlusPipeline.forward decodes the latents after the loop, inside the forward the wrapper calls:
        # the K/V must be gone by then (rr0 captures at the last step's cond call)
        class DecodingPipeline(FakePipeline):
            def forward(self, req):
                total = super().forward(req)
                state = self._ref_reuse_omni_controller.state
                self.held_at_decode = {branch: len(state[branch].kv) for branch in ("cond", "uncond")}
                return total

        rr0 = {"rule": "sigma", "budget": 0.0, "capture": "always"}
        pipeline, log = built(rr0, computes=plan_computes, pipeline_cls=DecodingPipeline)
        pipeline.forward(request())
        self.assertEqual({c["kv"][2] for c in log.captures if c["kv"][:2] == ("cond", 15)}, set(range(1, N_BLOCKS)))
        self.assertEqual(pipeline.held_at_decode, {"cond": 0, "uncond": 0})
        pipeline.forward(request())  # the next request refreshes and captures as the first did
        self.assertEqual(pipeline.held_at_decode, {"cond": 0, "uncond": 0})
        self.assertEqual(pipeline._ref_reuse_omni_controller.records[0]["mode"], "refresh")

    def test_a_new_image_size_refreshes_with_its_own_kv(self):
        pipeline, log = built(computes=plan_computes)
        controller = pipeline._ref_reuse_omni_controller
        pipeline.forward(request())
        captures = len(log.captures)
        pipeline.n_target = 6  # another image size: another layout and n
        pipeline.forward(request())
        self.assertEqual(controller.records[0]["mode"], "refresh")
        self.assertEqual(len(log.captures), 2 * captures)
        self.assertEqual({c["n"] for c in log.captures[captures:]}, {6})
        self.assertEqual({r["n"] for r in log.reuses[len(log.reuses) // 2:]}, {6})

    def test_attaching_again_rebinds_the_dispatchers_to_the_new_controller(self):
        # ref reuse alone (guidance keeps the wrappers it first wrapped, so it would still call the first attach's)
        everywhere = [[0, STEPS]]
        pipeline, _ = built_alone(ranges=everywhere)
        originals = [block.forward for block in blocks_of(pipeline)]  # the blocks' own bound methods
        pipeline.forward(request())
        first = pipeline._ref_reuse_omni_controller
        first_records = copy.deepcopy(first.records)
        log = Log()
        rr.attach(pipeline, rr.validate(RULES["g3"]), everywhere, 1,
                  lambda block, index: FakeFns(index, log, lambda: pipeline._ref_reuse_omni_controller.current))
        second = pipeline._ref_reuse_omni_controller
        self.assertIsNot(second, first)
        pipeline.forward(request())
        dispatchers = [block.__dict__["forward"] for block in blocks_of(pipeline)]
        self.assertTrue(all(d.controller is second for d in dispatchers))
        self.assertFalse(any(isinstance(d.original, rr.BlockDispatcher) for d in dispatchers))  # not stacked
        self.assertEqual([d.original for d in dispatchers], originals)
        self.assertEqual(first.records, first_records)  # the old controller saw nothing of the second request
        self.assertEqual(len(second.records), 2 * STEPS)
        self.assertEqual(pattern(second, "cond"), " ".join(f"{j}{'R' if j % 3 == 0 else 'U'}" for j in range(STEPS)))
        self.assertTrue(log.reuses)  # the second attach's block functions

    def test_a_request_without_a_cfg_scale_runs_untracked(self):
        # vLLM-Omni's start-up warm-up: true_cfg_scale None (OmniDiffusionSamplingParams' default; the pipeline then
        # uses 4.0) and no negative prompt, so no true CFG
        pipeline, log = built(steps=1)
        pipeline.forward(request(scale=None, negative=False))
        self.assertEqual((log.captures, log.reuses, pipeline._ref_reuse_omni_controller.records), ([], [], []))
        self.assertEqual([block.original_runs for block in blocks_of(pipeline)], [1] * N_BLOCKS)

    def test_a_scheduler_index_that_differs_from_the_request_step_raises(self):
        pipeline, _ = built_alone(ranges=[[0, STEPS]])
        pipeline.scheduler.step = lambda: setattr(pipeline.scheduler, "step_index",
                                                  (pipeline.scheduler.step_index or 0) + 2)  # skips one
        with self.assertRaisesRegex(RuntimeError, "step_index 2 != step 1"):
            pipeline.forward(request())
        self.assertIsNone(pipeline._ref_reuse_omni_controller.current)

    def test_a_third_call_in_a_guided_step_raises(self):
        pipeline, _ = built(pipeline_cls=ExtraCallPipeline, extra_at=lambda do_true_cfg: do_true_cfg)
        with self.assertRaisesRegex(RuntimeError, "call 2 at step 0"):
            pipeline.forward(request())
        self.assertIsNone(pipeline._ref_reuse_omni_controller.current)

    def test_a_second_call_at_an_unguided_step_raises(self):
        # gapped ranges: at step 4 the uncond cache is not freed, so without the check the 2nd call would run as uncond
        gapped = [[0, 4], [6, 8]]
        pipeline, _ = built(ranges=gapped, guidance_ranges=gapped, pipeline_cls=ExtraCallPipeline,
                            extra_at=lambda do_true_cfg: not do_true_cfg)
        with self.assertRaisesRegex(RuntimeError, "call 1 at step 4 \\(unguided\\)"):
            pipeline.forward(request())

    def test_a_failing_end_call_leaves_no_call_context(self):
        pipeline, _ = built(computes=plan_computes)
        controller = pipeline._ref_reuse_omni_controller
        with mock.patch.object(controller, "end_call", side_effect=RuntimeError("protocol")):
            with self.assertRaisesRegex(RuntimeError, "protocol"):
                pipeline.forward(request())
        self.assertIsNone(controller.current)
        pipeline.forward(request())  # the next request runs clean
        self.assertEqual(len(controller.records), 24)

    def test_the_trace_asks_for_the_rank_once(self):
        pipeline, _ = built_alone(ranges=[[0, STEPS]])
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "ref_reuse.json"
            pipeline.forward(request(trace))
            self.assertEqual(rr.read_telemetry(trace)["report"]["world_size"], 1)
        self.assertEqual(omni_patch.distributed.call_count, 1)

    def test_the_math_check_notes_the_largest_error_of_a_reuse_call(self):
        seen = []

        class CheckedFns(FakeFns):
            def check(self, args, kwargs, n, original):
                seen.append((self.index, original))
                return {"math_check_max_rel_err": 0.001 * self.index, "math_check_max_rel_err_text": 0.5,
                        "math_check_max_update_rel_err": 0.01 * self.index, "math_check_max_update_rel_err_text": 0.7}

        log = Log()

        def factory(block, index):
            fns = CheckedFns(index, log, lambda: pipeline._ref_reuse_omni_controller.current)
            return rr.BlockFns(fns.reuse, fns.capture, check=fns.check)

        pipeline, _ = built(computes=plan_computes, factory=factory)
        originals = {i: block.forward for i, block in enumerate(blocks_of(pipeline))}
        pipeline.forward(request())
        records = pipeline._ref_reuse_omni_controller.records
        reuse = [r for r in records if r["mode"] == "reuse"]
        self.assertTrue(reuse)
        keys = ("math_check_max_rel_err", "math_check_max_rel_err_text", "math_check_max_update_rel_err",
                "math_check_max_update_rel_err_text")
        largest = (0.001 * (N_BLOCKS - 1), 0.5, 0.01 * (N_BLOCKS - 1), 0.7)
        for record in reuse:
            self.assertEqual(tuple(record[key] for key in keys), largest)
        self.assertFalse(any("math_check_max_rel_err" in r for r in records if r["mode"] != "reuse"))
        self.assertEqual(len(seen), len(reuse) * (N_BLOCKS - 1))  # every block >= Fn of every reuse call
        self.assertTrue(all(original == originals[index] for index, original in seen))  # the block's own forward
        out = rr.summarize(records, guidance_report(pipeline._ref_reuse_omni_controller),
                           rr.validate(RULES["s10"]), S, STEPS, RANGES)
        self.assertEqual(tuple(out[key] for key in keys), largest)
        unchecked = run_request(RULES["s10"])
        out = rr.summarize(unchecked.records, guidance_report(unchecked), rr.validate(RULES["s10"]), S, STEPS, RANGES)
        self.assertFalse(any(key.startswith("math_check") for key in out))  # off by default: nothing added

    def test_install_is_lazy_and_happens_once(self):
        made = []

        def factory(block, index):
            made.append(index)
            return FakeFns(index, Log(), lambda: pipeline._ref_reuse_omni_controller.current)

        pipeline = FakePipeline(computes=plan_computes)
        original = [block.forward for block in blocks_of(pipeline)]
        rr.attach(pipeline, rr.validate(RULES["s10"]), RANGES, 1, factory)
        go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": RANGES}, STEPS))
        self.assertEqual(made, [])
        self.assertEqual([block.__dict__.get("forward") for block in blocks_of(pipeline)], [None] * N_BLOCKS)
        pipeline.forward(request())
        dispatchers = [block.__dict__["forward"] for block in blocks_of(pipeline)]
        self.assertTrue(all(isinstance(d, rr.BlockDispatcher) for d in dispatchers))
        self.assertEqual(made, list(range(N_BLOCKS)))
        self.assertEqual([d.original for d in dispatchers], original)
        pipeline.forward(request())
        self.assertEqual([block.__dict__["forward"] for block in blocks_of(pipeline)], dispatchers)
        self.assertEqual(made, list(range(N_BLOCKS)))
        rr.install_dispatchers(pipeline.transformer, pipeline._ref_reuse_omni_controller, factory, 1)  # a no-op
        self.assertEqual(made, list(range(N_BLOCKS)))

    def test_the_default_factory_imports_the_block_module_at_the_first_forward(self):
        calls = []
        module = types.ModuleType("editpace.backends.ref_reuse_omni_block")
        module.check_sources = lambda sections: calls.append(("check", sections))

        def make_block_fns(block, enforce_eager, sections):
            calls.append(("make", block.index, enforce_eager, sections))
            return FakeFns(block.index, Log(), lambda: None)

        module.make_block_fns = make_block_fns
        pipeline = FakePipeline()
        pipeline.od_config = SimpleNamespace(enforce_eager=True)
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            rr.attach(pipeline, rr.validate(RULES["s10"]), RANGES, 1)
            self.assertEqual(calls, [])
            pipeline.forward(request(scale=1.0))
        # reference reuse alone: its refusals name it (region_omni sets the controller's sections when it attaches)
        self.assertEqual(pipeline._ref_reuse_omni_controller.sections, (rr.SECTION,))
        self.assertEqual(calls[0], ("check", (rr.SECTION,)))
        self.assertEqual(calls[1:], [("make", i, True, (rr.SECTION,)) for i in range(N_BLOCKS)])

    def test_the_trace_carries_the_records_and_what_summarize_needs(self):
        pipeline, log = built(computes=lambda step, branch: True)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "ref_reuse.json"
            pipeline.forward(request(trace))
            telemetry = rr.read_telemetry(trace)
        controller = pipeline._ref_reuse_omni_controller
        self.assertEqual(telemetry["settings"], rr.settings_payload(rr.validate(RULES["s10"]), RANGES, 1))
        report = telemetry["report"]
        self.assertEqual((report["records"], report["num_steps"], report["world_size"]),
                         (controller.records, STEPS, 1))
        self.assertEqual(report["sigmas"], S[:STEPS] + [0.0])
        out = rr.summarize(report["records"], {"steps_total": STEPS, "uncond_indices": list(range(8))},
                           rr.validate(RULES["s10"]), report["sigmas"], report["num_steps"], RANGES)
        self.assertEqual((out["cond"]["calls"], out["uncond"]["calls"]), (16, 8))

    def test_a_guidance_plan_that_differs_from_the_settings_refuses_the_request(self):
        pipeline, _ = built(ranges=[[0, 4]])  # settings say guided 0-3, guidance runs 0-7
        with self.assertRaisesRegex(RuntimeError, "guidance"):
            pipeline.forward(request())

    def test_a_partial_run_is_refused(self):
        pipeline, _ = built(run_steps=3)
        with self.assertRaisesRegex(RuntimeError, "partial"):
            pipeline.forward(request())


# --- the region hook (region_omni,  ----------
REGION_STEPS = range(3, 14)  # what the main region_omni section owns at 16 steps: partition step 3, window 4-13


def owned(j):
    return j in REGION_STEPS


class StubRegion:
    """The region protocol RefReuseController.region follows (region_omni's RegionController is the real one): owns
    steps 3-13, gives every owned computed call ``mode_name`` (compact), and logs what it is told. With ``controller``
    set, end_call also logs whether the record it gets is already in the controller's trace."""

    def __init__(self, mode_name="compact", controller=None):
        self.settings = SimpleNamespace(owns=lambda j: 3 <= j < 14)
        self.mode_name, self.controller = mode_name, controller
        self.events, self.blocks = [], []

    def reset(self, sigmas, num_steps):
        self.events.append(("reset", list(sigmas), num_steps))

    def begin_call(self, call, inputs):
        self.events.append(("begin", call.step, call.branch, inputs))

    def mode(self, call):
        return self.mode_name

    def run_block(self, index, call, args, kwargs, original, fns):
        self.blocks.append((call.step, call.branch, index))
        return (args[1], args[0] + 7.0), {"math_check_compact_max_rel_err": 0.25}

    def end_call(self, call, record):
        appended = self.controller is not None and any(r is record for r in self.controller.records)
        self.events.append(("end", call.step, call.branch, appended))
        record["region_end"] = True

    def free(self, branch):
        self.events.append(("free", branch))

    def trace(self):
        """The events without their payloads: ("reset", num_steps), ("begin" / "end", step, branch), ("free", b)."""
        return [(e[0], e[2]) if e[0] == "reset" else e[:3] for e in self.events]


class RegionHookTest(unittest.TestCase):
    """The steps a region controller owns (3-13 here) leave the reference-reuse policy: their calls take the region's
    mode and blocks, never touch the branch caches, and the capture rule and the summary's replay skip them."""

    def setUp(self):
        patcher = mock.patch.object(omni_patch, "distributed", return_value=(0, 1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def region_request(self, section, region=None, **kwargs):
        ctl = rr.RefReuseController(rr.validate(section))
        ctl.region = region or StubRegion(controller=ctl)
        return run_request(section, controller=ctl, **kwargs)

    def test_rr_p05c20_outside_steps_3_to_13(self):
        ctl = rr.RefReuseController(rr.validate(RULES["p05c20"]))
        ctl.region = StubRegion()
        j_r = []
        run_request(RULES["p05c20"], controller=ctl,
                    after_call=lambda c: j_r.append((c.records[-1]["step"], c.state["cond"].j_r)))
        rows = {(r["step"], r["branch"]): (r["mode"], r["captured"]) for r in ctl.records if r["computed"]}
        self.assertEqual({k: v for k, v in rows.items() if not 3 <= k[0] < 14},
                         {(0, "cond"): ("refresh", True), (1, "cond"): ("reuse", False),
                          (2, "cond"): ("refresh", False), (14, "cond"): ("refresh", True),
                          (15, "cond"): ("reuse", False), (0, "uncond"): ("refresh", True),
                          (1, "uncond"): ("reuse", False), (2, "uncond"): ("refresh", False)})
        self.assertEqual({v for k, v in rows.items() if 3 <= k[0] < 14}, {("compact", False)})
        self.assertEqual({jr for step, jr in j_r if 3 <= step < 14}, {2})  # owned calls leave the branch cache alone
        self.assertTrue(all(r["age_sigma"] is None for r in ctl.records if 3 <= r["step"] < 14))

    def test_owned_records_carry_no_age_or_origin_of_the_branch_cache(self):
        # capture "always": step 2's refresh keeps K/V, which no owned call reads; step 14 refreshes against step 2
        ctl = self.region_request({**RULES["p05c20"], "capture": "always"})
        by = {(r["step"], r["branch"]): r for r in ctl.records}
        self.assertEqual((by[(2, "cond")]["captured"], by[(2, "cond")]["kv_from_step"]), (True, 2))
        for (step, branch), record in by.items():
            if owned(step):
                with self.subTest(step=step, branch=branch):
                    self.assertEqual((record["age_sigma"], record["age_steps"], record["kv_from_step"]),
                                     (None, None, None))
                    self.assertEqual(record["mode"], "compact" if record["computed"] else "cached")
        self.assertEqual((by[(14, "cond")]["mode"], by[(15, "cond")]["kv_from_step"]), ("refresh", 14))
        self.assertEqual(by[(15, "cond")]["age_steps"], 1)

    def test_off_with_a_region_refreshes_and_never_captures_outside_the_window(self):
        off = {"rule": "sigma", "budget": 0.0}
        ctl = self.region_request(off)
        outside = {(r["step"], r["branch"]): (r["mode"], r["captured"]) for r in ctl.records
                   if r["computed"] and not owned(r["step"])}
        self.assertEqual(sorted(outside), [(0, "cond"), (0, "uncond"), (1, "cond"), (1, "uncond"), (2, "cond"),
                                           (2, "uncond"), (14, "cond"), (15, "cond")])
        self.assertEqual(set(outside.values()), {("refresh", False)})
        self.assertEqual({len(state.kv) for state in ctl.state.values()}, {0})
        out = rr.summarize(ctl.records, guidance_report(ctl), rr.validate(off), S, STEPS, RANGES, owned=owned)
        self.assertEqual((out["cond"]["refresh"], out["cond"]["captured"], out["cond"]["owned"]), (5, 0, 6))

    def test_should_capture_skips_owned_later_steps(self):
        p05c20 = rr.validate(RULES["p05c20"])
        # step 2: the next call (step 3, 0.041 away, inside the guided 0.05) is owned; steps 14-15 are too far
        for branch in ("cond", "uncond"):
            self.assertTrue(rr.should_capture(p05c20, branch, 2, S, STEPS, 7, guided))
            self.assertFalse(rr.should_capture(p05c20, branch, 2, S, STEPS, 7, guided, owned=owned))
        self.assertTrue(rr.should_capture(p05c20, "cond", 0, S, STEPS, 7, guided, owned=owned))  # step 1 counts
        self.assertTrue(rr.should_capture(p05c20, "cond", 14, S, STEPS, 7, guided, owned=owned))  # step 15
        always = rr.validate({**RULES["p05c20"], "capture": "always"})
        self.assertTrue(rr.should_capture(always, "uncond", 2, S, STEPS, 7, guided, owned=owned))
        grid = rr.validate({"rule": "grid", "every": 2})
        self.assertFalse(rr.should_capture(grid, "cond", 2, S, STEPS, 7, guided, owned=owned))
        self.assertTrue(rr.should_capture(grid, "cond", 2, S, STEPS, 7, guided))

    def test_the_dispatcher_sends_region_modes_to_the_region_and_keeps_block_0_original(self):
        pipeline, log = built(RULES["p05c20"], computes=plan_computes)
        controller = pipeline._ref_reuse_omni_controller
        region = controller.region = StubRegion()
        pipeline.forward(request())
        calls = {}
        for step, branch, index in region.blocks:
            calls.setdefault((step, branch), []).append(index)
        want = [(j, "cond") for j in (3, 5, 7, 9, 11, 13)] + [(j, "uncond") for j in (3, 5, 7)]
        self.assertEqual(sorted(calls), sorted(want))
        for key in want:
            self.assertEqual(calls[key], list(range(1, N_BLOCKS)), key)  # blocks 1-59, once each
        blocks = blocks_of(pipeline)
        self.assertEqual((blocks[0].invocations, blocks[0].original_runs), (24, 24))
        # blocks >= 1 see the 17 computed calls; only the 5 refreshes outside the region run the original block
        self.assertEqual({(b.invocations, b.original_runs) for b in blocks[1:]}, {(17, 5)})
        self.assertFalse({c["kv"][1] for c in log.captures} & set(REGION_STEPS))
        self.assertFalse({r["step"] for r in log.reuses} & set(REGION_STEPS))
        for record in controller.records:
            region_call = record["computed"] and owned(record["step"])
            with self.subTest(step=record["step"], branch=record["branch"]):
                self.assertEqual(record.get("math_check_compact_max_rel_err"), 0.25 if region_call else None)
                if region_call:
                    self.assertEqual(record["mode"], "compact")

    def test_the_region_sees_resets_inputs_and_frees(self):
        pipeline, _ = built(RULES["p05c20"], computes=plan_computes)
        controller = pipeline._ref_reuse_omni_controller
        region = controller.region = StubRegion(controller=controller)
        for _ in range(2):  # every request
            del region.events[:]
            pipeline.forward(request())
            trace = region.trace()
            # the forward wrapper's reset, then the one with the scheduler's grid before the first call
            self.assertEqual([e for e in region.events if e[0] == "reset"],
                             [("reset", [], 0), ("reset", S + [0.0], STEPS)])
            self.assertEqual(trace[:3], [("reset", 0), ("reset", STEPS), ("begin", 0, "cond")])
            begins = [e for e in region.events if e[0] == "begin"]
            self.assertEqual(len(begins), 24)
            self.assertEqual([e[1:3] for e in begins], [(r["step"], r["branch"]) for r in controller.records])
            for _, step, branch, inputs in begins:  # the call's own transformer kwargs
                self.assertEqual(inputs["img_shapes"], [[(1, 2, 2), (1, 2, 2)]])
                self.assertEqual(inputs["hidden_states"].value, (1.0 if branch == "cond" else 100.0) + step)
            # end_call gets the record before the controller appends it; what it adds lands in the trace
            self.assertEqual([e[3] for e in region.events if e[0] == "end"], [False] * 24)
            self.assertTrue(all(r["region_end"] for r in controller.records))
            at_8 = trace.index(("begin", 8, "cond"))
            self.assertEqual(trace[at_8 - 2:at_8], [("end", 7, "uncond"), ("free", "uncond")])
            self.assertEqual(trace[-3:], [("end", 15, "cond"), ("free", "cond"), ("free", "uncond")])
            self.assertEqual([e for e in trace if e[0] == "free"],
                             [("free", "uncond"), ("free", "cond"), ("free", "uncond")])

    def test_a_failing_region_begin_call_leaves_no_call_context(self):
        ctl = rr.RefReuseController(rr.validate(RULES["p05c20"]))
        ctl.region = StubRegion()
        ctl.region.begin_call = mock.Mock(side_effect=RuntimeError("region"))
        ctl.reset(S, STEPS, RANGES)
        ctl.begin_step(0, True)
        with self.assertRaisesRegex(RuntimeError, "region"):
            ctl.begin_call("cond", LAYOUT[0], LAYOUT, {"img_shapes": []})
        self.assertIsNone(ctl.current)
        (call, inputs), _ = ctl.region.begin_call.call_args
        self.assertEqual((call.step, call.branch, inputs), (0, "cond", {"img_shapes": []}))

    def test_an_owned_call_in_a_reference_reuse_mode_is_refused(self):
        # the region's modes are its own: a refresh or reuse would read or write the branch caches
        for mode in ("refresh", "reuse", "cached", None):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "region.*step 3"):
                self.region_request(RULES["p05c20"], region=StubRegion(mode))

    def test_summarize_skips_the_policy_on_owned_steps_and_counts_them(self):
        ctl = self.region_request(RULES["p05c20"])
        settings, report = rr.validate(RULES["p05c20"]), guidance_report(ctl)
        out = rr.summarize(ctl.records, report, settings, S, STEPS, RANGES, owned=owned)
        self.assertEqual(out["cond"], {"calls": 16, "computed": 11, "refresh": 3, "reuse": 2, "cached": 5,
                                       "captured": 2, "owned": 6})
        self.assertEqual(out["uncond"], {"calls": 8, "computed": 6, "refresh": 2, "reuse": 1, "cached": 2,
                                         "captured": 1, "owned": 3})
        self.assertAlmostEqual(out["reuse_age_sigma"]["max"], S[14] - S[15])
        expected = rr.settings_payload(settings, RANGES, 1)
        telemetry = {"settings": expected, "report": {"num_steps": STEPS, "sigmas": S, "records": ctl.records,
                                                      "world_size": 1}}
        self.assertEqual(rr.summarize_telemetry(telemetry, expected, report, settings, RANGES, STEPS, 1, owned=owned),
                         out)
        with self.assertRaisesRegex(RuntimeError, "trace refused"):
            rr.summarize_telemetry(telemetry, expected, report, settings, RANGES, STEPS, 1)

    def test_summarize_refuses_a_reuse_on_an_owned_step_and_region_modes_without_owned(self):
        ctl = self.region_request(RULES["p05c20"])
        settings, report = rr.validate(RULES["p05c20"]), guidance_report(ctl)
        for mode in ("reuse", "refresh", "cached"):
            records = copy.deepcopy(ctl.records)
            next(r for r in records if (r["step"], r["branch"]) == (5, "cond"))["mode"] = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "trace refused.*step 5 cond"):
                rr.summarize(records, report, settings, S, STEPS, RANGES, owned=owned)
        records = copy.deepcopy(ctl.records)
        next(r for r in records if (r["step"], r["branch"]) == (4, "cond"))["mode"] = "compact"  # a cached call
        with self.assertRaisesRegex(RuntimeError, "trace refused.*step 4 cond"):
            rr.summarize(records, report, settings, S, STEPS, RANGES, owned=owned)
        with self.assertRaisesRegex(RuntimeError, "trace refused"):
            rr.summarize(ctl.records, report, settings, S, STEPS, RANGES)
        # a policy mismatch outside the region is still refused
        records = copy.deepcopy(ctl.records)
        next(r for r in records if (r["step"], r["branch"]) == (14, "cond"))["captured"] = False
        with self.assertRaisesRegex(RuntimeError, "step 14 cond captured"):
            rr.summarize(records, report, settings, S, STEPS, RANGES, owned=owned)

    def test_summarize_takes_the_first_refresh_from_the_steps_outside_the_region(self):
        # cond cached at 0-2 and uncond computed only inside the region: cond's first computed call is owned
        # (compact); its first call outside, step 14, is the one that must refresh
        cond, uncond = COND_COMPUTED - {0, 1, 2}, UNCOND_COMPUTED - {0, 1, 2}
        ctl = self.region_request(RULES["p05c20"], cond=cond, uncond=uncond)
        settings, report = rr.validate(RULES["p05c20"]), guidance_report(ctl)
        out = rr.summarize(ctl.records, report, settings, S, STEPS, RANGES, owned=owned)
        self.assertEqual((out["cond"]["refresh"], out["cond"]["reuse"], out["cond"]["owned"]), (1, 1, 6))
        self.assertEqual((out["uncond"]["computed"], out["uncond"]["refresh"], out["uncond"]["owned"]), (3, 0, 3))
        records = copy.deepcopy(ctl.records)
        next(r for r in records if (r["step"], r["branch"]) == (14, "cond")).update(mode="reuse", captured=False)
        with self.assertRaisesRegex(RuntimeError, "first computed cond call \\(step 14\\)"):
            rr.summarize(records, report, settings, S, STEPS, RANGES, owned=owned)

    def test_with_owned_the_captures_and_math_check_maxima_are_reference_reuse_s_own(self):
        # a region whose computed calls capture (region_omni's region_capture) and carry its compact math check:
        # region_omni's summary counts and reports those; reference reuse's keeps its own calls'
        class CapturingRegion(StubRegion):
            def mode(self, call):
                call.capture = True
                return "region_capture"

        ctl = self.region_request(RULES["p05c20"], region=CapturingRegion())
        records = copy.deepcopy(ctl.records)
        for record in records:
            if record["computed"] and owned(record["step"]):
                self.assertTrue(record["captured"])
                record["math_check_compact_max_rel_err"] = 0.5
            elif record["mode"] == "reuse":
                record["math_check_max_rel_err"] = 1e-3 * record["step"]
        out = rr.summarize(records, guidance_report(ctl), rr.validate(RULES["p05c20"]), S, STEPS, RANGES, owned=owned)
        self.assertEqual((out["cond"]["captured"], out["uncond"]["captured"]), (2, 1))  # steps 0 and 14; step 0
        self.assertEqual((out["cond"]["owned"], out["uncond"]["owned"]), (6, 3))
        self.assertEqual(out["math_check_max_rel_err"], 1e-3 * 15)
        self.assertNotIn("math_check_compact_max_rel_err", out)

    def test_without_owned_the_summary_keys_are_unchanged(self):
        ctl = run_request(RULES["p05c20"])
        settings, report = rr.validate(RULES["p05c20"]), guidance_report(ctl)
        out = rr.summarize(ctl.records, report, settings, S, STEPS, RANGES)
        for branch in ("cond", "uncond"):
            self.assertEqual(set(out[branch]), {"calls", "computed", "refresh", "reuse", "cached", "captured"})
        self.assertEqual(rr.summarize(ctl.records, report, settings, S, STEPS, RANGES, owned=None), out)


class WorkerSettingsTest(unittest.TestCase):
    def test_settings_round_trip_through_the_worker_environment(self):
        for section in RULES.values():
            settings = rr.validate(section)
            payload = rr.settings_payload(settings, RANGES, 2)
            self.assertEqual(json.loads(json.dumps(payload)), payload)
            attached = []

            class Pipeline:
                def __init__(self):
                    self.forward = lambda req: None
                    self.predict_noise_maybe_with_cfg = lambda *a, **k: None
                    self.predict_noise = lambda *a, **k: None
                    self.transformer = SimpleNamespace(transformer_blocks=[])

            real_attach = rr.attach

            def spy(pipeline, *args, **kwargs):
                attached.append(args)
                return real_attach(pipeline, *args, **kwargs)

            environ = {rr.SETTINGS_ENV: json.dumps(payload)}
            with mock.patch.object(rr, "attach", spy):
                installed = rr.install_from_env(environ, Pipeline)
                pipeline = Pipeline()
            self.assertEqual(installed, payload)
            self.assertEqual(attached, [(settings, RANGES, 2)])
            self.assertEqual(pipeline._ref_reuse_omni_controller.settings, settings)
            self.assertIn("forward", pipeline.__dict__)

    def test_no_settings_install_nothing(self):
        class Pipeline:
            def __init__(self):
                pass

        original = Pipeline.__init__
        self.assertIsNone(rr.install_from_env({}, Pipeline))
        self.assertIs(Pipeline.__init__, original)

    def test_bad_settings_are_refused(self):
        settings = rr.validate(RULES["s10"])
        for fn in (0, -1, 1.5, True, None):
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                rr.settings_payload(settings, RANGES, fn)
        for ranges in ([[0]], [[3, 1]], [["a", 2]], [[0, 8, 9]], "x", None):
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                rr.settings_payload(settings, ranges, 1)
        good = rr.settings_payload(settings, RANGES, 1)
        for bad in ({**good, "fn_blocks": 0}, {**good, "extra": 1}, {"settings": good["settings"]},
                    {**good, "settings": {"rule": "magic"}}):
            with self.subTest(payload=bad), self.assertRaises(ValueError):
                rr.install_from_env({rr.SETTINGS_ENV: json.dumps(bad)}, type("P", (), {"__init__": lambda self: None}))

    def test_trace_extra_args_name_the_trace_file(self):
        path = Path("trace.json")
        self.assertEqual(rr.trace_extra_args(path), {rr.TRACE_ARG: str(path.resolve())})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "telemetry missing"):
                rr.read_telemetry(Path(tmp) / "missing.json")


class InstallCheckTest(unittest.TestCase):
    """The first forward checks what the dispatchers sit on (FCD 2.2) before it installs them."""

    def build(self, cache_dit, is_cached=None, eager=True, compiled=None, live=None, fn=1):
        """live: cache-dit's context name -> its config's (Fn_compute_blocks, Bn_compute_blocks); a cached transformer
        gets one context of Fn 1, Bn 0 unless given."""
        pipeline = FakePipeline()
        pipeline.od_config = SimpleNamespace(enforce_eager=eager)
        if is_cached is not None:
            pipeline.transformer._is_cached = is_cached
        if is_cached and live is None:
            live = {"transformer_blocks_0": (1, 0)}
        if live is not None:  # what cache-dit's adapter sets on the transformer (cache_adapter.py:422-423)
            configs = {name: SimpleNamespace(Fn_compute_blocks=f, Bn_compute_blocks=b) for name, (f, b) in live.items()}
            pipeline.transformer._context_manager = SimpleNamespace(
                get_context=lambda name: SimpleNamespace(cache_config=configs[name]))
            pipeline.transformer._context_names = list(configs)
        for block in pipeline.transformer.blocks[:compiled]:
            block.forward = block.forward  # what region compile does: an instance attribute
        rr.attach(pipeline, rr.validate(RULES["s10"]), RANGES, fn,
                  lambda block, index: FakeFns(index, Log(), lambda: None), cache_dit=cache_dit)
        return pipeline

    def assert_not_installed(self, pipeline):
        self.assertFalse(any(isinstance(vars(b).get("forward"), rr.BlockDispatcher)
                             for b in pipeline.transformer.blocks))

    def test_cache_dit_live_fn_and_bn_must_be_the_payload_fn_and_zero(self):
        refused = {"live Fn 2, payload Fn 1": ({"blocks": (2, 0)}, 1, "Fn_compute_blocks=2"),
                   "live Fn 1, payload Fn 3": ({"blocks": (1, 0)}, 3, "Fn_compute_blocks=1"),
                   "live Bn 1": ({"blocks": (1, 1)}, 1, "Bn_compute_blocks=1"),
                   "one of two contexts": ({"a": (1, 0), "b": (1, 2)}, 1, "'b'.*Bn_compute_blocks=2"),
                   "no context": ({}, 1, "no cache-dit context")}
        for label, (live, fn, pattern) in refused.items():
            with self.subTest(label):
                pipeline = self.build(True, True, live=live, fn=fn)
                with self.assertRaisesRegex(RuntimeError, f"{rr.SECTION}.*{pattern}"):
                    pipeline.forward(request(scale=1.0))
                self.assert_not_installed(pipeline)
        for live, fn in (({"blocks": (3, 0)}, 3), ({"a": (1, 0), "b": (1, 0)}, 1)):
            with self.subTest(live=live, fn=fn):
                pipeline = self.build(True, True, live=live, fn=fn)
                pipeline.forward(request(scale=1.0))
                self.assertTrue(all(isinstance(vars(b).get("forward"), rr.BlockDispatcher)
                                    for b in pipeline.transformer.blocks))

    def test_cache_dit_must_match_the_payload(self):
        for cache_dit, is_cached in ((True, None), (True, False), (False, True)):
            with self.subTest(cache_dit=cache_dit, is_cached=is_cached):
                pipeline = self.build(cache_dit, is_cached)
                with self.assertRaisesRegex(RuntimeError, "cache-dit"):
                    pipeline.forward(request())
                self.assertFalse(any(isinstance(vars(b).get("forward"), rr.BlockDispatcher)
                                     for b in pipeline.transformer.blocks))
        for cache_dit in (True, False):
            with self.subTest(cache_dit=cache_dit, matches=True):
                self.build(cache_dit, cache_dit).forward(request(scale=1.0))

    def test_region_compile_must_have_replaced_every_forward(self):
        for compiled in (0, 5, N_BLOCKS - 1):
            with self.subTest(compiled=compiled):
                with self.assertRaisesRegex(RuntimeError, "compile"):
                    self.build(False, eager=False, compiled=compiled).forward(request())
        self.build(False, eager=False, compiled=N_BLOCKS).forward(request(scale=1.0))  # all compiled: installs
        self.build(False, eager=True, compiled=0).forward(request(scale=1.0))  # eager: nothing to compile

    def test_payload_carries_cache_dit_and_the_worker_refuses_a_bad_flag(self):
        settings = rr.validate(RULES["s10"])
        for flag in (True, False):
            payload = rr.settings_payload(settings, RANGES, 1, flag)
            self.assertEqual((payload["cache_dit"], list(payload)), (flag, ["settings", "uncond_ranges", "fn_blocks",
                                                                          "cache_dit"]))
        self.assertIs(rr.settings_payload(settings, RANGES, 1)["cache_dit"], False)
        good = rr.settings_payload(settings, RANGES, 1, True)
        stub = type("P", (), {"__init__": lambda self: None})
        for bad in ({**good, "cache_dit": 1}, {**good, "cache_dit": "yes"}, {k: v for k, v in good.items()
                                                                              if k != "cache_dit"}):
            with self.subTest(payload=bad), self.assertRaises(ValueError):
                rr.install_from_env({rr.SETTINGS_ENV: json.dumps(bad)}, stub)
        with self.assertRaises(ValueError):
            rr.settings_payload(settings, RANGES, 1, "yes")


GUIDED = [[0, 8]]


class RefReuseBackendTest(_FakeOmniTest):
    """stack_omni:s16_first8_taylorseer plus the ref_reuse_omni section, on the fake vllm_omni of the stack tests."""

    def setUp(self):
        super().setUp()
        for env in (rr.SETTINGS_ENV, rr.CHECK_MATH_ENV):
            os.environ.pop(env, None)

    def rr_config(self, section=None, taylorseer=True, **backend_kwargs):
        config = self.config(**backend_kwargs)
        del config[ro.SECTION]
        config["sampling_params"]["num_inference_steps"] = STEPS
        config[go.SECTION] = {"uncond_ranges": GUIDED}
        config[rr.SECTION] = dict(RULES["s10"] if section is None else section)
        config["backend_kwargs"].update(
            cache_backend="cache_dit", cache_config=dict(CACHE_CONFIGS[taylorseer]), enforce_eager=False,
            diffusion_attention_backend="TORCH_SDPA", diffusion_compile_granularity="regional", **backend_kwargs)
        return config

    def assert_refused(self, config, pattern, error=ValueError):
        with self.assertRaisesRegex(error, pattern):
            VllmOmniBackend(config).initialize()
        self.assertEqual(self.omnis, [])  # no Omni, so nothing was started
        for env in (rr.SETTINGS_ENV, go.SETTINGS_ENV, ro.SETTINGS_ENV, solver_omni.SETTINGS_ENV,
                    magcache_qwen.SETTINGS_ENV):
            self.assertNotIn(env, os.environ)  # nothing was exported

    def refused(self, mutate, pattern, **backend_kwargs):
        config = self.rr_config(**backend_kwargs)
        mutate(config)
        self.assert_refused(config, f"{rr.SECTION}.*{pattern}")

    def test_the_valid_stack_initializes(self):
        backend = VllmOmniBackend(self.rr_config())
        backend.initialize()
        self.assertEqual(len(self.omnis), 1)
        backend.close()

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
        for backend in ("FLASH_ATTN_HUB", "CUDNN_ATTN", None):
            with self.subTest(backend):
                def mutate(config, backend=backend):
                    if backend is None:
                        del config["backend_kwargs"]["diffusion_attention_backend"]
                    else:
                        config["backend_kwargs"]["diffusion_attention_backend"] = backend
                self.refused(mutate, "TORCH_SDPA")

    def test_refuses_cache_dit_with_bn_blocks(self):
        def mutate(config):
            config["backend_kwargs"]["cache_config"]["Bn_compute_blocks"] = 1
        self.refused(mutate, "Bn_compute_blocks")

    def test_refuses_cache_dit_without_explicit_fn_and_bn(self):
        for key in ("Fn_compute_blocks", "Bn_compute_blocks"):
            with self.subTest(key):
                self.refused(lambda c, key=key: c["backend_kwargs"]["cache_config"].pop(key), key)
        self.refused(lambda c: c["backend_kwargs"].pop("cache_config"), "Fn_compute_blocks")
        for fn in (0, True, 1.5):
            with self.subTest(fn=fn):
                self.refused(lambda c, fn=fn: c["backend_kwargs"]["cache_config"].update(Fn_compute_blocks=fn),
                             "Fn_compute_blocks")

    def test_refuses_cache_backends_other_than_none_and_cache_dit(self):
        for cache_backend in ("tea_cache", "mag_cache"):
            with self.subTest(cache_backend):
                self.refused(lambda c, cb=cache_backend: c["backend_kwargs"].update(cache_backend=cb), "cache_backend")

    def test_refuses_real_sampler(self):
        self.refused(lambda c: c.update({ro.SECTION: {**{"max_span": 12, "q_loc": 0.125, "q_seg": 0.25},
                                                      "barriers": [8]}}), ro.SECTION)

    def test_refuses_flow_solver(self):
        self.refused(lambda c: c.update({solver_omni.SECTION: {"name": "unipc"}}), solver_omni.SECTION)

    def test_refuses_an_enabled_magcache(self):
        self.refused(lambda c: c.update({magcache_qwen.SECTION: {"enabled": True}}), magcache_qwen.SECTION)

    def test_refuses_a_compute_reducer(self):
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        config = self.rr_config()
        config[reducer.name] = {"enabled": True}
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused(config, f"{rr.SECTION}.*{reducer.name}")

    def test_refuses_a_missing_guidance_section(self):
        self.refused(lambda c: c.pop(go.SECTION), go.SECTION)

    def test_refuses_a_bad_section(self):
        self.refused(lambda c: c.update({rr.SECTION: {"rule": "magic"}}), "rule")

    def test_refuses_an_inherited_settings_env(self):
        os.environ[rr.SETTINGS_ENV] = "{}"
        with self.assertRaisesRegex(RuntimeError, f"inherit {rr.SETTINGS_ENV}"):
            VllmOmniBackend(self.rr_config()).initialize()
        self.assertEqual(self.omnis, [])
        self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_without_a_cache_the_blocks_below_one_stay_original(self):
        for cache_backend in ("none", None):
            with self.subTest(cache_backend):
                self.omnis.clear()
                config = self.rr_config()
                config["backend_kwargs"].pop("cache_config")
                config["backend_kwargs"]["cache_backend"] = cache_backend
                backend = VllmOmniBackend(config)
                backend.initialize()
                self.assertEqual(json.loads(os.environ[rr.SETTINGS_ENV]),
                                 rr.settings_payload(rr.validate(RULES["s10"]), GUIDED, 1, False))
                self.assertNotIn(go.CACHEDIT_BRANCH, json.loads(os.environ[go.SETTINGS_ENV]))
                backend.close()

    def test_exports_settings_and_installs_before_guidance(self):
        config = self.rr_config()
        backend = VllmOmniBackend(config)
        info = backend.initialize()
        (omni,) = self.omnis
        payload = rr.settings_payload(rr.validate(RULES["s10"]), GUIDED, 1, True)
        self.assertEqual(json.loads(os.environ[rr.SETTINGS_ENV]), payload)
        self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), {"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True})
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertEqual((info[rr.SECTION], info[go.SECTION]),
                         (payload, {"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True}))
        backend.close()
        for env in (rr.SETTINGS_ENV, go.SETTINGS_ENV):
            self.assertNotIn(env, os.environ)

    def test_a_non_default_fn_reaches_the_payload(self):
        config = self.rr_config()
        config["backend_kwargs"]["cache_config"]["Fn_compute_blocks"] = 3
        VllmOmniBackend(config).initialize()
        self.assertEqual(json.loads(os.environ[rr.SETTINGS_ENV])["fn_blocks"], 3)

    def test_the_math_check_env_is_not_touched_and_not_in_the_kwargs(self):
        os.environ[rr.CHECK_MATH_ENV] = "1"
        config = self.rr_config()
        backend = VllmOmniBackend(config)
        info = backend.initialize()
        (omni,) = self.omnis
        self.assertEqual(os.environ[rr.CHECK_MATH_ENV], "1")  # the worker inherits it
        self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertNotIn("CHECK_MATH", json.dumps(info) + os.environ[rr.SETTINGS_ENV] + json.dumps(omni.kwargs))
        backend.close()
        self.assertEqual(os.environ[rr.CHECK_MATH_ENV], "1")

    def test_without_the_section_nothing_changes(self):
        for taylorseer in (False, True):
            with self.subTest(taylorseer=taylorseer):
                self.omnis.clear()
                config = self.rr_config(taylorseer=taylorseer)
                del config[rr.SECTION]
                before = dict(os.environ)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual({k: v for k, v in os.environ.items() if before.get(k) != v},
                                 {go.SETTINGS_ENV: json.dumps({"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True})})
                self.assertEqual({k: v for k, v in before.items() if k not in os.environ}, {})
                self.assertIsNone(info[rr.SECTION])
                self.assertEqual(info[go.SECTION], {"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True})
                backend.close()
                self.assertEqual(dict(os.environ), before)

    def make_worker(self, mutate_records=None, write_guidance=True, write_ref=True, ref_settings=None, world_size=1):
        """The diffusion worker: the traces a request of this stack leaves (24 transformer calls: 16 cond, 8 uncond)."""
        def run(sampling):
            ctl = run_request(RULES["s10"])
            records = copy.deepcopy(ctl.records)
            if mutate_records:
                mutate_records(records)
            guidance = {"settings": {"uncond_ranges": GUIDED, go.CACHEDIT_BRANCH: True}, "status": "passed",
                        "report": {**guidance_report(ctl), "uncond_forwards": 8, "cond_only_steps": 8,
                                   "world_size": 1}}
            payload = rr.settings_payload(rr.validate(RULES["s10"] if ref_settings is None else ref_settings),
                                          GUIDED, 1, True)
            ref = {"settings": payload, "status": "passed",
                   "report": {"num_steps": STEPS, "sigmas": ctl.sigmas, "records": records, "world_size": world_size}}
            if write_guidance:
                Path(sampling.extra_args[go.TRACE_ARG]).write_text(json.dumps(guidance), encoding="utf-8")
            if write_ref:
                Path(sampling.extra_args[rr.TRACE_ARG]).write_text(json.dumps(ref), encoding="utf-8")
        return run

    def generate(self, worker, config=None):
        backend = VllmOmniBackend(config or self.rr_config())
        backend.initialize()
        self.worker = worker
        try:
            return backend.generate(self.inference_request())
        finally:
            backend.close()

    def test_each_request_carries_both_trace_paths(self):
        self.generate(self.make_worker())
        (sampling,) = self.samplings
        self.assertEqual(set(sampling.extra_args), {go.TRACE_ARG, rr.TRACE_ARG})
        self.assertNotEqual(sampling.extra_args[go.TRACE_ARG], sampling.extra_args[rr.TRACE_ARG])

    def test_metrics_carry_the_summary(self):
        output = self.generate(self.make_worker())
        ctl = run_request(RULES["s10"])
        expected = rr.summarize(ctl.records, guidance_report(ctl), rr.validate(RULES["s10"]), ctl.sigmas, STEPS, GUIDED)
        self.assertEqual(output.metrics[rr.SECTION], expected)
        self.assertEqual((expected["cond"]["calls"], expected["uncond"]["calls"]), (16, 8))
        self.assertEqual((expected["cond"]["reuse"], expected["uncond"]["reuse"]), (3, 3))
        self.assertTrue(Path(output.metrics[f"{rr.SECTION}_trace_path"]).is_file())
        self.assertTrue(Path(output.metrics[f"{go.SECTION}_trace_path"]).is_file())
        self.assertIn(go.SECTION, output.metrics)

    def test_metrics_keep_the_math_check_keys(self):
        def check(records):
            for record in records:
                if record["mode"] == "reuse":
                    record["math_check_max_rel_err"] = 1e-4 * (1 + record["step"])
                    record["math_check_max_update_rel_err"] = 1e-3 * (1 + record["step"])
                    record["math_check_max_abs_err"] = 1e-3
        output = self.generate(self.make_worker(check))
        summary = output.metrics[rr.SECTION]
        reuse_steps = [r["step"] for r in run_request(RULES["s10"]).records if r["mode"] == "reuse"]
        self.assertEqual(summary["math_check_max_rel_err"], 1e-4 * (1 + max(reuse_steps)))
        self.assertEqual(summary["math_check_max_update_rel_err"], 1e-3 * (1 + max(reuse_steps)))
        self.assertEqual(summary["math_check_max_abs_err"], 1e-3)

    def test_missing_trace_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, f"{rr.SECTION} worker telemetry missing"):
            self.generate(self.make_worker(write_ref=False))

    def test_a_trace_of_other_settings_or_world_is_refused(self):
        other = {"rule": "sigma", "budget": 0.05}
        with self.assertRaisesRegex(RuntimeError, "settings"):
            self.generate(self.make_worker(ref_settings=other))
        with self.assertRaisesRegex(RuntimeError, "world size"):
            self.generate(self.make_worker(world_size=2))

    def test_records_that_disagree_with_the_guidance_trace_are_refused(self):
        def drop(records):
            del records[3]
        with self.assertRaisesRegex(RuntimeError, "trace refused"):
            self.generate(self.make_worker(drop))


class WorkerImportTest(unittest.TestCase):
    def test_ref_reuse_is_installed_before_guidance(self):
        """Importing the worker extension with both payloads (what each diffusion worker does) installs ref_reuse_omni
        first, so its wrappers sit inside guidance's."""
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
        settings = rr.validate(RULES["s10"])
        kwargs = rr.activate(settings, GUIDED, 1, True, {"num_gpus": 1}, environ)
        go.activate(CfgSchedule.from_config({"uncond_ranges": GUIDED}, STEPS), kwargs, environ,
                    cache_branch=go.CACHEDIT)
        self.assertEqual(kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        order = []
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ), \
                mock.patch.object(rr, "attach", lambda pipeline, *a, **k: order.append("ref_reuse_omni")), \
                mock.patch.object(go, "attach", lambda pipeline, *a, **k: order.append("guidance_omni")):
            for env in (ro.SETTINGS_ENV, solver_omni.SETTINGS_ENV):
                os.environ.pop(env, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual(worker.INSTALLED_REF_REUSE, json.loads(environ[rr.SETTINGS_ENV]))
            self.assertEqual((worker.INSTALLED_SETTINGS, worker.INSTALLED_SOLVER), (None, None))
            QwenImageEditPlusPipeline()
        self.assertEqual(order, ["ref_reuse_omni", "guidance_omni"])


if __name__ == "__main__":
    unittest.main()
