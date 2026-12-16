"""cache-dit (and its TaylorSeer mode) with guidance truncation on one GPU: stack_omni s16_first8_cachedit,
s20_first10_cachedit and s20_first10_taylorseer.

vLLM-Omni 0.26 runs cache-dit on the 2511 transformer through cache-dit's built-in QwenImage adapter, which declares
separate CFG (cache_dit 1.3.0 caching/block_adapters/adapters.py:277-285), so the context runs with
enable_separate_cfg=True (cache_adapters/cache_adapter.py:138-160). In that mode cache-dit tells the branches apart by
the parity of its transformer-call counter (the CFG state on odd calls, cfg_compute_first False;
cache_contexts/cache_context.py:300-307) and counts a denoising step only at the non-CFG calls (143-163). After the
guidance cut the loop calls the conditional branch alone, once per step, so every other conditional call lands in the
CFG state, which holds the negative branch's buffers and counters, and the step count advances every other step.

With cache-dit configured, the guidance patch turns that mode off for each conditional-only call and back on after it
(guidance_omni.CACHEDIT_BRANCH): cache-dit then counts the call as one step of a single stream in its non-CFG state,
which is the conditional branch's state at guided steps. The patch records every call (step, branch, cache-dit's state
and step, computed or cached), and the backend refuses a request whose record does not follow the branch. The Mac
tests use a fake of cache-dit's counters; the test with the real cache-dit (CacheDitHookTest) runs the real cache-dit through
vLLM-Omni's CacheDiTBackend on a toy transformer inside the real QwenImageEditPlusPipeline.diffuse.
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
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

try:
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None

from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import solver_omni as so  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
import test_solver_omni as solver_tests  # noqa: E402  (a module import: unittest collects its tests once)
from test_guidance_omni import MAIN, _CombineMixin, cc_patched  # noqa: E402
from test_real_omni import _params  # noqa: E402
from test_stack_omni import (  # noqa: E402
    FIRST8,
    L0125,
    STEPS,
    T2,
    _BranchRecordingPipeline,
    _FakeOmniTest,
    expected_calls,
    request,
    tea_schedule,
)
from helpers import built  # noqa: E402

NON_CFG, CFG = "non_cfg", "cfg"  # cache-dit's state of a call: is_separate_cfg_step() False / True
CONTEXT = "transformer_blocks_0"  # the transformer's one cache context (transformer._context_names)
PAIR = f"{go.SECTION} with backend_kwargs.cache_backend='cache_dit'"
# the cache_config of cache-dit and of its TaylorSeer mode, by enable_taylorseer; built at import, before a test patches
# sys.modules (mock.patch.dict drops modules imported meanwhile, and the method registry must be loaded only once)
CACHE_CONFIGS = {taylorseer: built(ref)["backend_kwargs"]["cache_config"]
                 for taylorseer, ref in ((False, "cache_dit:conservative"), (True, "taylorseer:default"))}
# the registered CFG-cache variants with cache-dit (TaylorSeer, max_warmup_steps 4), built at import for the same reason
CFG_CACHE_VARIANTS = {name: built(f"stack_omni:{name}") for name in (
    "s16_first3_taylorseer_cc8", "s16_first4_taylorseer_cc8", "s14_first3_taylorseer_cc7", "s16_first8_taylorseer_cc8")}


class _FakeCacheDitContext:
    """CachedContext's counters as cache-dit 1.3.0 keeps them (caching/cache_contexts/cache_context.py): the call
    counter and the step counter (mark_step_begin, 143-163), the state of a call (is_separate_cfg_step, 300-307) and
    each state's cached steps (add_cached_step, 244-271). A state caches on its odd calls, a stand-in for the threshold
    rule. parity_only: a cache-dit that ignores enable_separate_cfg (splits by parity whatever the flag)."""

    def __init__(self, enable_separate_cfg=True, cfg_compute_first=False, parity_only=False) -> None:
        self.cache_config = SimpleNamespace(enable_separate_cfg=enable_separate_cfg,
                                            cfg_compute_first=cfg_compute_first)
        self.parity_only = parity_only
        self.transformer_executed_steps = 0
        self.executed_steps = 0
        self.cached_steps: list[int] = []
        self.cfg_cached_steps: list[int] = []
        self.counts = {NON_CFG: 0, CFG: 0}
        self.buffers: dict = {}

    def get_current_step(self) -> int:
        return self.executed_steps - 1

    def get_current_transformer_step(self) -> int:
        return self.transformer_executed_steps - 1

    def get_cached_steps(self) -> list[int]:
        return list(self.cached_steps)

    def get_cfg_cached_steps(self) -> list[int]:
        return list(self.cfg_cached_steps)

    def _separate(self) -> bool:
        return self.parity_only or bool(self.cache_config.enable_separate_cfg)

    def is_separate_cfg_step(self) -> bool:
        if not self._separate():
            return False
        odd = self.get_current_transformer_step() % 2 != 0
        return not odd if self.cache_config.cfg_compute_first else odd

    def mark_step_begin(self) -> None:
        self.transformer_executed_steps += 1
        if not self._separate() or self.is_separate_cfg_step() == bool(self.cache_config.cfg_compute_first):
            self.executed_steps += 1

    def run(self, compute):
        self.mark_step_begin()
        state = CFG if self.is_separate_cfg_step() else NON_CFG
        cache = self.counts[state] % 2 == 1
        self.counts[state] += 1
        if cache:
            (self.cfg_cached_steps if state == CFG else self.cached_steps).append(self.get_current_step())
            return self.buffers[state], state, False
        output = compute()
        self.buffers[state] = output.clone()
        return output, state, True


class _FakeContextManager:
    """CachedContextManager: contexts by name, the current one set at every cached-blocks forward
    (cache_manager.py:115-191, pattern_base.py:231); refresh() rebuilds the context from a deep copy of its config, as
    cache_dit.refresh_context does (cache_adapter.py:702-754), which vLLM-Omni's runner calls before every request."""

    def __init__(self, context: _FakeCacheDitContext) -> None:
        self._contexts = {CONTEXT: context}
        self.current_context = None

    def get_context(self, name=None):
        return self.current_context if name is None else self._contexts[name]

    def set_context(self, name):
        self.current_context = self._contexts[name]
        return self.current_context

    def refresh(self) -> None:
        old = self._contexts[CONTEXT]
        config = copy.deepcopy(old.cache_config)
        self._contexts[CONTEXT] = _FakeCacheDitContext(config.enable_separate_cfg, config.cfg_compute_first,
                                                       old.parity_only)


class _CacheDitPipeline(_BranchRecordingPipeline):
    """The fake loop with cache-dit on its transformer: forward refreshes the context as the runner does per request,
    every predict_noise runs through the context. calls records each call's (state, cache-dit step, computed)."""

    def __init__(self, cachedit: bool = True, enable_separate_cfg=True, cfg_compute_first=False,
                 parity_only=False, refresh_at_call: int | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.manager = _FakeContextManager(_FakeCacheDitContext(enable_separate_cfg, cfg_compute_first, parity_only))
        attrs = {"_context_manager": self.manager, "_context_names": [CONTEXT]} if cachedit else {}
        self.transformer = SimpleNamespace(do_true_cfg=False, **attrs)
        self.refresh_at_call = refresh_at_call  # a refresh inside that call (cache-dit's own, set_context)
        self.calls: list[tuple[str, int, bool]] = []

    def predict_noise(self, hidden_states, timestep, encoder_hidden_states):
        base = super().predict_noise
        if len(self.calls) == self.refresh_at_call:
            self.manager.refresh()
        context = self.manager.set_context(CONTEXT)
        output, state, computed = context.run(lambda: base(hidden_states, timestep, encoder_hidden_states))
        self.calls.append((state, context.get_current_step(), computed))
        return output

    def forward(self, req):
        self.manager.refresh()
        self.calls = []
        return super().forward(req)

    def flag(self) -> bool:
        return self.manager.get_context(CONTEXT).cache_config.enable_separate_cfg


def cachedit_run(ranges, handling: bool = True, trace: Path | None = None, scale: float = 4.0, steps: int = T2,
                 **pipeline_kwargs):
    """One request through the fake cache-dit loop; ranges None: no guidance patch (the native loop)."""
    pipeline = _CacheDitPipeline(steps=steps, **pipeline_kwargs)
    if ranges is not None:
        go.attach(pipeline, tea_schedule(ranges, steps), cache_branch=go.CACHEDIT if handling else None)
    return pipeline, pipeline.forward(request(guidance_trace=trace, scale=scale))


def record(pipeline) -> list[dict]:
    return pipeline._guidance_omni_hook.report()["cachedit_calls"]


@unittest.skipIf(torch is None, "torch is required")
class CacheDitBranchTest(unittest.TestCase):
    def test_after_the_cut_every_conditional_call_is_one_step_of_the_non_cfg_state(self) -> None:
        pipeline, _ = cachedit_run(FIRST8)
        self.assertEqual([state for state, _, _ in pipeline.calls], [NON_CFG, CFG] * 8 + [NON_CFG] * 8)
        # cache-dit's own step of every call is the denoising step it belongs to
        self.assertEqual([step for _, step, _ in pipeline.calls], [step for step, _ in expected_calls(FIRST8)])
        context = pipeline.manager.get_context(CONTEXT)
        self.assertEqual(context.counts, {NON_CFG: T2, CFG: 8})  # the CFG state is not touched after the cut
        self.assertEqual(context.executed_steps, T2)
        self.assertEqual(pipeline.predicted, [(j, j < 8) for j in range(T2)])
        self.assertIs(pipeline.flag(), True)  # cache-dit's own mode is back on after every call
        rows = record(pipeline)
        self.assertEqual([(c["step"], c["branch"]) for c in rows], expected_calls(FIRST8))
        self.assertEqual([(c["state"], c["cache_step"], c["computed"]) for c in rows], pipeline.calls)
        self.assertEqual(pipeline.model_calls, sum(computed for _, _, computed in pipeline.calls))

    def test_without_the_handling_the_call_parity_splits_the_conditional_branch(self) -> None:
        """The native behaviour the handling replaces: separate CFG stays on, so from the cut the one conditional call
        per step alternates between the two states and cache-dit counts a step every other call."""
        pipeline, _ = cachedit_run(FIRST8, handling=False)
        self.assertEqual([state for state, _, _ in pipeline.calls], [NON_CFG, CFG] * 8 + [NON_CFG, CFG] * 4)
        self.assertEqual([step for _, step, _ in pipeline.calls][16:], [8, 8, 9, 9, 10, 10, 11, 11])
        self.assertEqual(pipeline.manager.get_context(CONTEXT).counts, {NON_CFG: 12, CFG: 12})
        self.assertNotIn("cachedit_calls", pipeline._guidance_omni_hook.report())
        self.assertNotIn("predict_noise", pipeline.__dict__)  # no recording wrapper without the handling

    def test_with_full_guidance_the_handling_is_the_native_loop(self) -> None:
        # full CFG; and vLLM-Omni's start-up run (one step, no negative prompt)
        for scale, ranges, steps in ((4.0, [[0, T2]], T2), (1.0, [[0, 1]], 1)):
            with self.subTest(scale=scale):
                native, expected = cachedit_run(None, scale=scale, steps=steps)
                pipeline, got = cachedit_run(ranges, scale=scale, steps=steps)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(pipeline.calls, native.calls)
                self.assertEqual(pipeline.model_calls, native.model_calls)
                self.assertEqual([(c["state"], c["cache_step"], c["computed"]) for c in record(pipeline)],
                                 native.calls)
                self.assertIs(pipeline.flag(), True)
        self.assertEqual(native.calls, [(NON_CFG, 0, True)])

    def test_a_guided_step_after_an_odd_number_of_conditional_steps_breaks_the_parity(self) -> None:
        """Before the cut cache-dit still tells the branches apart by call parity: aligned only if an even number of
        conditional-only steps precede every guided step. The backend refuses the other shapes; the trace check
        catches them too."""
        for ranges, aligned in (([[0, 4], [6, 10]], True), ([[0, 4], [5, 10]], False)):
            with self.subTest(ranges=ranges):
                with tempfile.TemporaryDirectory() as tmp:
                    trace = Path(tmp) / "guidance.json"
                    pipeline, _ = cachedit_run(ranges, trace=trace)
                    telemetry = go.read_telemetry(trace)
                if aligned:
                    summary = go.summarize(telemetry, tea_schedule(ranges), T2, 1, cache_branch=go.CACHEDIT)
                    self.assertEqual(summary["cachedit"]["uncond"]["forwards"], 8)
                else:
                    self.assertEqual(pipeline.calls[9][0], CFG)  # step 5's conditional call
                    with self.assertRaisesRegex(RuntimeError, "cache-dit state did not follow the branch"):
                        go.summarize(telemetry, tea_schedule(ranges), T2, 1, cache_branch=go.CACHEDIT)

    def test_summarize_checks_every_call_and_counts_the_cached_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "guidance.json"
            pipeline, _ = cachedit_run(FIRST8, trace=trace)
            telemetry = go.read_telemetry(trace)
            cachedit_run(FIRST8, handling=False, trace=trace)
            without = go.read_telemetry(trace)
        self.assertEqual(telemetry["settings"], {"uncond_ranges": FIRST8, go.CACHEDIT_BRANCH: True})
        summary = go.summarize(telemetry, tea_schedule(FIRST8), T2, 1, cache_branch=go.CACHEDIT)
        # the fake caches on the odd calls of each state: the cond branch at odd steps, the uncond one at 1, 3, 5, 7
        self.assertEqual(summary["cachedit"], {
            "forwards": 24, "computed": 12,
            "cond": {"forwards": 16, "computed": 8, "skipped_steps": list(range(1, T2, 2))},
            "uncond": {"forwards": 8, "computed": 4, "skipped_steps": [1, 3, 5, 7]}})
        self.assertEqual(pipeline.model_calls, 12)
        self.assertEqual({key: summary[key] for key in summary if key != "cachedit"},
                         go.summarize(without, tea_schedule(FIRST8), T2, 1))
        report = telemetry["report"]
        calls = report["cachedit_calls"]
        bad = {
            "worker without the handling": (without, "does not match"),
            "handling not configured": (None, "does not match"),
            "TeaCache handling instead": (None, "does not match"),
            "a conditional call in the CFG state": (
                [{**c, "state": CFG} if i == 16 else c for i, c in enumerate(calls)], "did not follow the branch"),
            "a call counted at another step": (
                [{**c, "cache_step": 8} if i == 17 else c for i, c in enumerate(calls)], "did not follow the branch"),
            "a call missing": (calls[:-1], "did not follow the branch"),
            "no record": ("drop", "did not follow the branch"),
        }
        for label, (change, pattern) in bad.items():
            with self.subTest(label):
                if label == "handling not configured":
                    with self.assertRaisesRegex(RuntimeError, f"{go.SECTION} trace {pattern}"):
                        go.summarize(telemetry, tea_schedule(FIRST8), T2, 1)
                    continue
                if label == "TeaCache handling instead":
                    with self.assertRaisesRegex(RuntimeError, f"{go.SECTION} trace {pattern}"):
                        go.summarize(telemetry, tea_schedule(FIRST8), T2, 1, teacache_branch=True)
                    continue
                if isinstance(change, dict):
                    data = change
                elif change == "drop":
                    data = {**telemetry, "report": {k: v for k, v in report.items() if k != "cachedit_calls"}}
                else:
                    data = {**telemetry, "report": {**report, "cachedit_calls": change}}
                with self.assertRaisesRegex(RuntimeError, pattern):
                    go.summarize(data, tea_schedule(FIRST8), T2, 1, cache_branch=go.CACHEDIT)

    def test_the_handling_refuses_a_transformer_without_cache_dit_or_in_another_cfg_mode(self) -> None:
        cases = {"no cache-dit context": ({"cachedit": False}, f"{go.SECTION}: no cache-dit context"),
                 "separate CFG off": ({"enable_separate_cfg": False}, "enable_separate_cfg=False"),
                 "CFG branch first": ({"cfg_compute_first": True}, "cfg_compute_first=True")}
        for label, (kwargs, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    cachedit_run(FIRST8, **kwargs)

    def test_a_context_cache_dit_replaced_during_a_call_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "cache-dit replaced its context during transformer call 17"):
            cachedit_run(FIRST8, refresh_at_call=17)

    def test_the_mode_is_restored_when_the_call_raises(self) -> None:
        pipeline = _CacheDitPipeline(steps=T2)
        # the 9th computed call: step 8's, the first conditional-only call (the fake computes every other call of a
        # state, so 8 of the 16 guided calls)
        pipeline.fail_at_call = 9
        go.attach(pipeline, tea_schedule(FIRST8), cache_branch=go.CACHEDIT)
        with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
            pipeline.forward(request())
        self.assertIs(pipeline.flag(), True)

    def test_attach_again_rewraps_the_class_methods(self) -> None:
        pipeline, first = cachedit_run(FIRST8)
        go.attach(pipeline, tea_schedule(FIRST8), cache_branch=go.CACHEDIT)
        self.assertIs(pipeline._guidance_omni_originals["predict_noise"].__func__, _CacheDitPipeline.predict_noise)
        again = pipeline.forward(request())
        self.assertTrue(torch.equal(again, first))
        self.assertEqual([state for state, _, _ in pipeline.calls], [NON_CFG, CFG] * 8 + [NON_CFG] * 8)

    def test_settings_round_trip_through_the_worker_environment(self) -> None:
        class Pipeline(_CacheDitPipeline):
            pass

        environ: dict[str, str] = {}
        kwargs = go.activate(tea_schedule(FIRST8), {"num_gpus": 1}, environ, cache_branch=go.CACHEDIT)
        self.assertEqual(kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        payload = {"uncond_ranges": FIRST8, go.CACHEDIT_BRANCH: True}
        self.assertEqual(json.loads(environ[go.SETTINGS_ENV]), payload)
        self.assertEqual(go.settings(tea_schedule(FIRST8), cache_branch=go.CACHEDIT), payload)
        self.assertEqual(go.install_from_env(environ, Pipeline), tea_schedule(FIRST8))
        pipeline = Pipeline(steps=T2)
        hook = pipeline._guidance_omni_hook
        self.assertEqual((hook.cache_branch, hook.teacache_branch), (go.CACHEDIT, False))
        pipeline.forward(request())
        self.assertEqual([state for state, _, _ in pipeline.calls], [NON_CFG, CFG] * 8 + [NON_CFG] * 8)
        both = json.dumps({"uncond_ranges": FIRST8, go.CACHEDIT_BRANCH: True, go.TEACACHE_BRANCH: True})
        with self.assertRaisesRegex(ValueError, "one cache"):
            go.install_from_env({go.SETTINGS_ENV: both}, Pipeline)
        for bad in ({"cache_branch": "mag_cache"}, {"cache_branch": go.CACHEDIT, "teacache_branch": True}):
            with self.subTest(bad):
                with self.assertRaisesRegex(ValueError, "cache_branch"):
                    go.settings(tea_schedule(FIRST8), **bad)


class _CombineCacheDitPipeline(_CombineMixin, _CacheDitPipeline):
    """The fake cache-dit loop with CFGParallelMixin's sequential combine (test_guidance_omni._CombineMixin)."""


def cfg_cache_run(end, trace: Path | None = None, ranges=MAIN):
    """One request through the fake cache-dit loop with the cache-dit branch handling and the CFG cache up to end."""
    pipeline = _CombineCacheDitPipeline(steps=T2)
    go.attach(pipeline, tea_schedule(ranges), cache_branch=go.CACHEDIT, cfg_cache_end=end)
    return pipeline, pipeline.forward(request(guidance_trace=trace))


@unittest.skipIf(torch is None, "torch is required")
class CfgCacheCacheDitTest(unittest.TestCase):
    """The CFG cache's cached steps are conditional-only calls for cache-dit; a cached negative-branch call is refused
    while the cache is on (spec 3.5, 3.6: in the contiguous mode the negative branch runs in cache-dit's warm-up)."""

    def test_cached_steps_are_conditional_only_calls_of_the_non_cfg_state(self) -> None:
        pipeline, _ = cfg_cache_run(8)
        rows = record(pipeline)
        self.assertEqual([c["state"] for c in rows], [NON_CFG, CFG] * 3 + [NON_CFG] * 13)
        self.assertEqual([(c["step"], c["branch"]) for c in rows], expected_calls(MAIN))
        self.assertTrue(all(c["cache_step"] == c["step"] for c in rows), rows)
        self.assertIs(pipeline.flag(), True)
        self.assertEqual(pipeline.manager.get_context(CONTEXT).counts, {NON_CFG: T2, CFG: 3})
        self.assertEqual([r["mode"] for r in pipeline._guidance_omni_hook.report()["cfg_cache"]],
                         ["cfg"] * 3 + ["cached"] * 5 + ["cond"] * 8)

    def test_the_identity_mode_is_the_truncation_alone(self) -> None:
        identity, got = cfg_cache_run(8, ranges=FIRST8)
        alone, expected = cfg_cache_run(None, ranges=FIRST8)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(identity.calls, alone.calls)  # cache-dit's state, step and decision of every call
        self.assertEqual(record(identity), record(alone))

    def test_a_negative_branch_call_cached_by_cache_dit_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "guidance.json"
            pipeline, _ = cfg_cache_run(8, trace)
            telemetry = go.read_telemetry(trace)
            cfg_cache_run(None, trace)  # the same pipeline without the end: plain truncation MAIN
            without = go.read_telemetry(trace)
        # the fake caches a state on its odd calls: the negative branch's second call, at step 1
        self.assertEqual([(c["step"], c["computed"]) for c in record(pipeline) if c["branch"] == "uncond"],
                         [(0, True), (1, False), (2, True)])
        with self.assertRaisesRegex(RuntimeError, "cache-dit cached the negative branch at step 1 while the CFG cache"):
            go.summarize(telemetry, tea_schedule(MAIN), T2, 1, cache_branch=go.CACHEDIT, cfg_cache_end=8)
        summary = go.summarize(without, tea_schedule(MAIN), T2, 1, cache_branch=go.CACHEDIT)
        self.assertEqual(summary["cachedit"]["uncond"]["skipped_steps"], [1])
        self.assertNotIn("cfg_cache", summary)
        report = telemetry["report"]
        computed = [{**c, "computed": True} if c["branch"] == "uncond" else c for c in report["cachedit_calls"]]
        passed = go.summarize({**telemetry, "report": {**report, "cachedit_calls": computed}}, tea_schedule(MAIN), T2,
                              1, cache_branch=go.CACHEDIT, cfg_cache_end=8)
        self.assertEqual(passed["cfg_cache"], {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2})
        self.assertEqual(passed["cachedit"]["uncond"], {"forwards": 3, "computed": 3, "skipped_steps": []})

    def test_a_cached_negative_branch_call_is_refused_only_when_a_step_uses_d(self) -> None:
        """With uncond_ranges [[0, k]] and k == cfg_cache_end (the identity) no step uses D, so the negative branch's
        calls are the truncation's own, cached or not; with k < cfg_cache_end any cached one is refused."""

        def traced(ranges, end, uncond_cached):
            """The fake run's trace with the negative-branch calls cached at uncond_cached and computed elsewhere."""
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "guidance.json"
                cfg_cache_run(end, trace, ranges)
                telemetry = go.read_telemetry(trace)
            report = telemetry["report"]
            calls = [{**c, "computed": c["step"] not in uncond_cached} if c["branch"] == "uncond" else c
                     for c in report["cachedit_calls"]]
            return {**telemetry, "report": {**report, "cachedit_calls": calls}}

        identity = go.summarize(traced(FIRST8, 8, {4, 5, 7}), tea_schedule(FIRST8), T2, 1, cache_branch=go.CACHEDIT,
                                cfg_cache_end=8)  # the real cache-dit's decisions (CacheDitHookTest)
        self.assertEqual(identity["cfg_cache"], {"cached_steps": [], "delta_from": None})
        self.assertEqual(identity["cachedit"]["uncond"], {"forwards": 8, "computed": 5, "skipped_steps": [4, 5, 7]})
        for ranges, cached in ((MAIN, {1}), ([[0, 6]], {4})):
            with self.subTest(ranges=ranges, cached=cached):
                (step,) = cached
                with self.assertRaisesRegex(RuntimeError, f"cache-dit cached the negative branch at step {step} while "
                                                          "the CFG cache is on"):
                    go.summarize(traced(ranges, 8, cached), tea_schedule(ranges), T2, 1, cache_branch=go.CACHEDIT,
                                 cfg_cache_end=8)


class CacheDitBackendTest(_FakeOmniTest):
    def cachedit_config(self, steps: int = T2, ranges=None, taylorseer: bool = False, **backend_kwargs) -> dict:
        """One GPU, uniform steps, guidance truncation and cache-dit (stack_omni:s16_first8_cachedit's sections)."""
        config = self.config(**backend_kwargs)
        del config[ro.SECTION]
        config["sampling_params"]["num_inference_steps"] = steps
        config[go.SECTION] = {"uncond_ranges": FIRST8 if ranges is None else ranges}
        config["backend_kwargs"].update(cache_backend="cache_dit", cache_config=CACHE_CONFIGS[taylorseer])
        return config

    def cfg_cache_config(self, ranges=MAIN, end=8, steps: int = T2, cache_backend: str = "cache_dit",
                         **backend_kwargs) -> dict:
        """cachedit_config's TaylorSeer sections with guidance_omni.cfg_cache_end and another cache backend: TeaCache
        with its threshold, or no cache config for "none"."""
        config = self.cachedit_config(steps, ranges, taylorseer=True)
        config[go.SECTION][go.CFG_CACHE_END] = end
        kwargs = config["backend_kwargs"]
        kwargs["cache_backend"] = cache_backend
        if cache_backend == go.TEACACHE:
            kwargs["cache_config"] = {"rel_l1_thresh": 0.1}
        elif cache_backend == "none":
            del kwargs["cache_config"]
        kwargs.update(backend_kwargs)
        return config

    def test_guidance_with_cachedit_on_one_gpu_loads_the_branch_handling(self) -> None:
        for taylorseer in (False, True):
            for ranges in (FIRST8, [[0, 10]], [[0, 4], [6, 10]], [[0, T2]], []):
                with self.subTest(taylorseer=taylorseer, ranges=ranges):
                    self.omnis.clear()
                    config = self.cachedit_config(ranges=ranges, taylorseer=taylorseer)
                    backend = VllmOmniBackend(config)
                    info = backend.initialize()
                    (omni,) = self.omnis
                    self.assertEqual(omni.kwargs,
                                     {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                    self.assertEqual(omni.kwargs["cache_config"]["enable_taylorseer"], taylorseer)
                    payload = {"uncond_ranges": ranges, go.CACHEDIT_BRANCH: True}
                    self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), payload)
                    self.assertNotIn(ro.SETTINGS_ENV, os.environ)
                    self.assertEqual((info[go.SECTION], info[ro.SECTION]), (payload, None))
                    backend.close()
                    self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_cachedit_with_guidance_is_refused_off_one_gpu_with_real_or_with_broken_parity(self) -> None:
        real = self.cachedit_config(steps=STEPS, ranges=[[0, 10]])
        real[ro.SECTION] = {**L0125, "barriers": [10]}
        mag = self.cachedit_config()
        mag["backend_kwargs"].update(cache_backend="mag_cache", cache_config={"num_inference_steps": T2})
        cases = {
            "two GPUs (ulysses)": (self.cachedit_config(num_gpus=2, parallel_config={"ulysses_degree": 2}),
                                   f"{PAIR} runs on one GPU only, got num_gpus=2"),
            "cfg parallel": (self.cachedit_config(num_gpus=2, parallel_config={"cfg_parallel_size": 2}),
                             "cache_backend='cache_dit' cannot be combined with parallel_config.cfg_parallel_size=2"),
            "odd conditional steps before a guided step": (
                self.cachedit_config(ranges=[[0, 4], [5, 10]]),
                rf"{PAIR} needs an even number of conditional-only steps before every guided step: step 5 follows 1"),
            "ReAL + guidance + cache-dit": (real, f"{ro.SECTION} cannot be combined with backend_kwargs.cache_backend="
                                                  "'cache_dit'"),
            "MagCache": (mag, f"{go.SECTION} cannot be combined with backend_kwargs.cache_backend='mag_cache'"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, pattern):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])
                self.assertNotIn(go.SETTINGS_ENV, os.environ)
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_checks_the_cachedit_state_of_every_call(self) -> None:
        backend = VllmOmniBackend(self.cachedit_config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(handling: bool = True, parity_only: bool = False):
            def run(sampling):
                pipeline = _CacheDitPipeline(steps=T2, parity_only=parity_only)
                go.attach(pipeline, tea_schedule(FIRST8), cache_branch=go.CACHEDIT if handling else None)
                pipeline.forward(SimpleNamespace(sampling_params=sampling))
            return run

        self.worker = worker()
        metrics = backend.generate(request_).metrics
        trace = Path(metrics[f"{go.SECTION}_trace_path"])
        summary = go.summarize(go.read_telemetry(trace), tea_schedule(FIRST8), T2, 1, cache_branch=go.CACHEDIT)
        self.assertEqual(metrics[go.SECTION], summary)
        self.assertEqual(summary["cachedit"]["uncond"]["forwards"], 8)
        self.assertEqual(summary["uncond_indices"], list(range(8)))
        for run, pattern in ((worker(handling=False), "guidance_omni trace does not match"),
                             (worker(parity_only=True), "cache-dit state did not follow the branch")):
            with self.subTest(pattern):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)

    def test_cfg_cache_exports_the_end_with_the_branch_handling(self) -> None:
        backend = VllmOmniBackend(self.cfg_cache_config())
        info = backend.initialize()
        payload = {"uncond_ranges": MAIN, go.CACHEDIT_BRANCH: True, go.CFG_CACHE_END: 8}
        self.assertEqual((json.loads(os.environ[go.SETTINGS_ENV]), info[go.SECTION]), (payload, payload))
        self.assertEqual(backend._cfg_cache_end, 8)
        backend.close()
        backend = VllmOmniBackend(self.cachedit_config())  # without the end: the plain truncation's settings
        info = backend.initialize()
        payload = {"uncond_ranges": FIRST8, go.CACHEDIT_BRANCH: True}
        self.assertEqual((json.loads(os.environ[go.SETTINGS_ENV]), info[go.SECTION]), (payload, payload))
        self.assertIsNone(backend._cfg_cache_end)
        backend.close()

    def test_cfg_cache_refusals_raise_at_initialize_before_any_export(self) -> None:
        real = self.config(barriers=[3], ranges=MAIN)  # 40 steps, no cache, a ReAL barrier at the cut
        real[go.SECTION][go.CFG_CACHE_END] = 8
        solver = self.cfg_cache_config(cache_backend="none")
        solver[so.SECTION] = {"name": "unipc"}
        without_warmup = {key: value for key, value in CACHE_CONFIGS[True].items() if key != "max_warmup_steps"}
        end = f"{go.SECTION}.{go.CFG_CACHE_END}"
        cases = {
            "not from 0": (self.cfg_cache_config([[1, 3]]), f"{end} needs uncond_ranges"),
            "two ranges": (self.cfg_cache_config([[0, 2], [4, 6]]), f"{end} needs uncond_ranges"),
            "before k": (self.cfg_cache_config(end=2), f"{end} 2 is before the end 3"),
            "past N": (self.cfg_cache_config(end=17), f"{end} 17 is past num_inference_steps 16"),
            "float": (self.cfg_cache_config(end=8.0), f"{end} must be an integer"),
            "ReAL": (real, f"{end} cannot be combined with {ro.SECTION}"),
            "solver": (solver, f"{end} cannot be combined with {so.SECTION}"),
            "TeaCache": (self.cfg_cache_config(cache_backend=go.TEACACHE),
                         f"{end} cannot be combined with backend_kwargs.cache_backend='tea_cache'; allowed: None, "
                         "'none', 'cache_dit'"),
            "two GPUs": (self.cfg_cache_config(cache_backend="none", num_gpus=2, parallel_config={"ulysses_degree": 2}),
                         f"{end} runs on one GPU only, got num_gpus=2"),
            "past cache-dit's warm-up": (
                self.cfg_cache_config([[0, 6]], 8),
                rf"^{end} with cache_dit needs uncond_ranges \[\[0, k\]\] with k <= max_warmup_steps 4, got k=6: past "
                "the warm-up cache-dit caches the negative branch and every request would be refused$"),
            "warm-up unknown": (self.cfg_cache_config(cache_config=without_warmup),
                                f"{end} with cache_dit .*max_warmup_steps unknown"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, pattern):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])
                self.assertNotIn(go.SETTINGS_ENV, os.environ)
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)

    def test_cfg_cache_with_cache_dit_accepts_a_negative_branch_inside_the_warm_up(self) -> None:
        """k <= max_warmup_steps when the plan has a cached step (k < cfg_cache_end); without a cached step (the
        identity, k == cfg_cache_end) or without cache-dit, k past the warm-up is accepted."""
        configs = {name: {**copy.deepcopy(config), "model_path": str(self.tmp)}
                   for name, config in CFG_CACHE_VARIANTS.items()}
        configs.update({"identity k=6, E=6": self.cfg_cache_config([[0, 6]], 6),
                        "k=6, E=8 without a cache": self.cfg_cache_config([[0, 6]], 8, cache_backend="none"),
                        "k=6, E=8 with max_warmup_steps 6": self.cfg_cache_config(
                            [[0, 6]], 8, cache_config={**CACHE_CONFIGS[True], "max_warmup_steps": 6})})
        for label, config in configs.items():
            with self.subTest(label):
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                self.assertEqual(info[go.SECTION][go.CFG_CACHE_END], config[go.SECTION][go.CFG_CACHE_END])
                backend.close()

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_checks_the_cfg_cache_trace_of_every_request(self) -> None:
        request_ = self.inference_request()
        backend = VllmOmniBackend(self.cfg_cache_config(cache_backend="none"))
        backend.initialize()
        self.worker = lambda sampling: cc_patched(MAIN, 8).forward(SimpleNamespace(sampling_params=sampling))
        metrics = backend.generate(request_).metrics
        trace = Path(metrics[f"{go.SECTION}_trace_path"])
        self.assertEqual(metrics[go.SECTION], go.summarize(go.read_telemetry(trace), tea_schedule(MAIN), T2, 1,
                                                           cfg_cache_end=8))
        self.assertEqual(metrics[go.SECTION]["cfg_cache"], {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2})
        self.assertEqual(metrics[go.SECTION]["uncond_indices"], [0, 1, 2])
        self.worker = lambda sampling: cc_patched(MAIN, None).forward(SimpleNamespace(sampling_params=sampling))
        with self.assertRaisesRegex(RuntimeError, f"{go.SECTION} trace does not match the config"):
            backend.generate(request_)  # a worker without the end ran the plain truncation
        backend.close()
        backend = VllmOmniBackend(self.cfg_cache_config())
        backend.initialize()
        self.addCleanup(backend.close)

        def cachedit_worker(sampling):
            pipeline = _CombineCacheDitPipeline(steps=T2)
            go.attach(pipeline, tea_schedule(MAIN), cache_branch=go.CACHEDIT, cfg_cache_end=8)
            pipeline.forward(SimpleNamespace(sampling_params=sampling))

        self.worker = cachedit_worker
        with self.assertRaisesRegex(RuntimeError, "cache-dit cached the negative branch at step 1 while the CFG cache"):
            backend.generate(request_)  # the fake caches each state on its odd calls: the negative branch at step 1


@unittest.skipIf(torch is None, "torch is required")
class CacheDitWorkerTest(unittest.TestCase):
    def test_worker_installs_guidance_with_the_cachedit_handling(self) -> None:
        """Importing the worker extension with the cache-dit payload (what each diffusion worker does) installs the
        guidance patch with the handling and no ReAL."""
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline(_CacheDitPipeline):
            pass

        modules = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.distributed", "vllm.distributed.device_communicators",
            "vllm.distributed.device_communicators.shm_broadcast",
            "vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
            "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus")}
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        modules["vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"].QwenImageEditPlusPipeline = (
            QwenImageEditPlusPipeline)
        environ: dict[str, str] = {}
        go.activate(tea_schedule(FIRST8), {"num_gpus": 1}, environ, cache_branch=go.CACHEDIT)
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ):
            os.environ.pop(ro.SETTINGS_ENV, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual((worker.INSTALLED_SETTINGS, worker.INSTALLED_GUIDANCE), (None, tea_schedule(FIRST8)))
            pipeline = QwenImageEditPlusPipeline(steps=T2)
        self.assertEqual(pipeline._guidance_omni_hook.cache_branch, go.CACHEDIT)
        self.assertNotIn("_real_omni_originals", pipeline.__dict__)
        pipeline.forward(request())
        self.assertEqual([state for state, _, _ in pipeline.calls], [NON_CFG, CFG] * 8 + [NON_CFG] * 8)


# --- the real cache-dit (server, CPU only) -------------------------------------------------------------------------
HAS_CACHEDIT = (torch is not None and importlib.util.find_spec("vllm_omni") is not None
                and importlib.util.find_spec("cache_dit") is not None)
TOY = "QwenImageToyTransformer"  # cache-dit picks its built-in QwenImage adapter by this class-name prefix


def _toy_cachedit_transformer(dim: int = 8) -> "torch.nn.Module":
    class Block(torch.nn.Module):
        """A dual-stream block in cache-dit's Pattern_1 (in: hidden_states, encoder_hidden_states; out:
        (encoder_hidden_states, hidden_states)), as the 2511 transformer blocks. The first block (cache-dit's Fn block,
        whose residual decides caching) adds a term of the text and the timestep only, so a branch's residuals do not
        depend on the latents and differ strongly between the branches; the others are nonlinear in the latents."""

        def __init__(self, seed: int, first: bool) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
            self.first = first
            self.runs = 0

        def forward(self, hidden_states, encoder_hidden_states, temb):
            self.runs += 1
            text = encoder_hidden_states.float().mean(dim=1, keepdim=True)
            scale = (1 + temb.float()).view(-1, 1, 1)
            h = hidden_states.float()
            update = torch.tanh(3 * text @ self.a) if self.first else torch.tanh(h @ self.a + text)
            return encoder_hidden_states, (h + 0.5 * update * scale).to(hidden_states.dtype)

    class QwenImageToyTransformer(torch.nn.Module):
        """The transformer as diffuse calls it (the 2511 keyword arguments, a tuple back), its blocks in
        transformer_blocks, which cache-dit replaces with its cached blocks for the call (cache_adapter.py:425-436)."""

        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([Block(1, True), Block(2, False), Block(3, False)])

        def forward(self, hidden_states, timestep, guidance, encoder_hidden_states_mask, encoder_hidden_states,
                    img_shapes, txt_seq_lens):
            for block in self.transformer_blocks:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=timestep)
            return (hidden_states,)

    assert QwenImageToyTransformer.__name__ == TOY
    return QwenImageToyTransformer()


@unittest.skipUnless(HAS_CACHEDIT, "needs vllm_omni, cache_dit and torch")
class CacheDitHookTest(unittest.TestCase):
    """The real cache-dit 1.3.0 through vLLM-Omni 0.26's CacheDiTBackend (cache/cachedit/backend.py: the built-in
    QwenImage adapter, separate CFG) on a toy transformer inside the real QwenImageEditPlusPipeline.diffuse, sequential
    CFG as on one GPU (server, CPU only), with the cache keys of the registered stack_omni variants. The handling must
    leave full CFG call for call and bit for bit native, and with truncation keep every conditional call in the non-CFG
    state with cache-dit's step equal to the denoising step; without it the call parity splits the conditional branch
    and cache-dit counts half the steps after the cut."""

    REFS = ("stack_omni:s16_first8_cachedit", "stack_omni:s20_first10_taylorseer")

    def setUp(self) -> None:
        from vllm_omni.diffusion.distributed import cfg_parallel
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline

        self.P = QwenImageEditPlusPipeline
        # CFG world size 1: one GPU, sequential CFG (cfg_parallel.py:107-160); torch.distributed stays uninitialised,
        # so cache-dit's cross-rank all-reduce of the residual diff does not run (pattern_base.py:368-380)
        patcher = mock.patch.object(cfg_parallel, "get_classifier_free_guidance_world_size", return_value=1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_request(self, ref: str, ranges=None, handling: bool = False, do_true_cfg: bool = True,
                    steps: int | None = None, cfg_cache_end: int | None = None):
        """One request: a real-class pipeline without weights, the toy transformer with the real cache-dit enabled and
        refreshed as the runner does (diffusion_model_runner.py:292-304, 411-437), the guidance patch attached unless
        ranges is None (with the CFG cache up to cfg_cache_end when given). Returns the output, each transformer call's
        (cache-dit state, cache-dit step, computed) as observed on the context after the call, the context and the
        pipeline."""
        from cache_dit.caching.block_adapters.block_adapters import FakeDiffusionPipeline
        from diffusers import FlowMatchEulerDiscreteScheduler
        from vllm_omni.diffusion.cache.cachedit.backend import CacheDiTBackend
        from test_real_omni import QWEN_SCHEDULER

        config = built(ref)
        steps = config["sampling_params"]["num_inference_steps"] if steps is None else steps
        pipeline = self.P.__new__(self.P)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _toy_cachedit_transformer()
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler(**QWEN_SCHEDULER)
        pipeline._interrupt = False
        pipeline.set_progress_bar_config(disable=True)
        backend = CacheDiTBackend(config["backend_kwargs"]["cache_config"])
        # cache-dit marks its transformer-only wrapper class as cached (cache_adapter.py:242); unmark it after enabling
        # so that every request of the test enables a fresh transformer
        with mock.patch.object(FakeDiffusionPipeline, "_is_cached", False, create=True):
            backend.enable(pipeline)
        transformer = pipeline.transformer
        manager, (name,) = transformer._context_manager, transformer._context_names
        if ranges is not None:
            go.attach(pipeline, tea_schedule(ranges, steps), cache_branch=go.CACHEDIT if handling else None,
                      cfg_cache_end=cfg_cache_end)
        calls: list[tuple[str, int, bool]] = []
        second = transformer.transformer_blocks[1]  # runs only when cache-dit computes the call
        runs = [0]

        def observe(module, args, output):
            context = manager.current_context
            state = CFG if context.is_separate_cfg_step() else NON_CFG
            step = context.get_current_step()
            cached = context.get_cfg_cached_steps() if state == CFG else context.get_cached_steps()
            computed = not (cached and cached[-1] == step)
            self.assertEqual(computed, second.runs != runs[0])
            runs[0] = second.runs
            calls.append((state, step, computed))

        transformer.register_forward_hook(observe)
        backend.refresh(pipeline, steps, verbose=False)
        gen = torch.Generator().manual_seed(5)
        latents, image_latents = (torch.randn(1, 6, 8, generator=gen) for _ in range(2))
        prompt, negative = (torch.randn(1, 3, 8, generator=gen) for _ in range(2))
        timesteps, _ = pipeline.prepare_timesteps(steps, None, latents.size(1))
        out = pipeline.diffuse(prompt, None, negative, None, latents, None, None, None, timesteps, do_true_cfg, None,
                               4.0, image_latents)
        return out, calls, manager.get_context(name), pipeline

    def recorded(self, pipeline) -> list[tuple[str, int, bool]]:
        return [(c["state"], c["cache_step"], c["computed"]) for c in record(pipeline)]

    def test_the_variants_run_cache_dit_in_its_separate_cfg_mode(self) -> None:
        for ref, taylorseer in zip(self.REFS, (False, True)):
            with self.subTest(ref):
                _, _, context, _ = self.run_request(ref)
                config = context.cache_config
                self.assertEqual((config.enable_separate_cfg, config.cfg_compute_first), (True, False))
                self.assertEqual(context.calibrator is not None and context.cfg_calibrator is not None, taylorseer)

    def test_full_cfg_through_the_handling_is_the_native_cache_dit(self) -> None:
        for ref in self.REFS:
            with self.subTest(ref):
                steps = built(ref)["sampling_params"]["num_inference_steps"]
                native, native_calls, _, _ = self.run_request(ref)  # cache-dit alone, full CFG
                got, calls, context, pipeline = self.run_request(ref, [[0, steps]], handling=True)
                self.assertTrue(torch.equal(got, native))
                self.assertEqual(calls, native_calls)  # the same state, step and compute/cache decision for every call
                self.assertEqual([(s, j) for s, j, _ in calls],
                                 [(state, j) for j in range(steps) for state in (NON_CFG, CFG)])
                computed = [c for _, _, c in calls]
                self.assertTrue(all(computed[:8]) and not all(computed))  # warm-up computed; cache-dit cached some
                self.assertEqual(self.recorded(pipeline), calls)  # the patch's own record is what cache-dit did
                self.assertIs(context.cache_config.enable_separate_cfg, True)
                # vLLM-Omni's start-up run (one step, no negative prompt): the native loop too. The 2511 scheduler's
                # shift_terminal stretch divides by zero at one step, so the latents are NaN in both runs: compare
                # bit for bit with NaN equal to NaN.
                native, native_calls, _, _ = self.run_request(ref, steps=1, do_true_cfg=False)
                got, calls, _, _ = self.run_request(ref, [[0, 1]], handling=True, steps=1, do_true_cfg=False)
                torch.testing.assert_close(got, native, rtol=0, atol=0, equal_nan=True)
                self.assertEqual(calls, native_calls)
                self.assertEqual(calls, [(NON_CFG, 0, True)])

    def test_after_the_cut_every_conditional_call_is_one_step_of_the_non_cfg_state(self) -> None:
        for ref in self.REFS:
            with self.subTest(ref):
                config = built(ref)
                steps = config["sampling_params"]["num_inference_steps"]
                ranges = config[go.SECTION]["uncond_ranges"]
                cut = ranges[0][1]
                self.assertEqual(ranges, [[0, steps // 2]])
                _, full_calls, full_context, _ = self.run_request(ref, [[0, steps]], handling=True)
                out, calls, context, pipeline = self.run_request(ref, ranges, handling=True)
                self.assertEqual([(s, j) for s, j, _ in calls], [(NON_CFG if b == "cond" else CFG, j)
                                                                 for j, b in expected_calls(ranges, steps)])
                self.assertEqual((context.get_current_step(), context.get_current_transformer_step()),
                                 (steps - 1, steps + cut - 1))
                # The toy's decision residuals do not depend on the latents, so the non-CFG state sees the same
                # residuals as under full CFG: its decisions are the full-CFG conditional ones, and the CFG state's
                # are the first `cut` of full CFG's.
                def decisions(rows, state):
                    return [computed for s, _, computed in rows if s == state]

                self.assertEqual(decisions(calls, NON_CFG), decisions(full_calls, NON_CFG))
                self.assertEqual(decisions(calls, CFG), decisions(full_calls, CFG)[:cut])
                self.assertTrue(all(j < cut for j in context.get_cfg_cached_steps()))
                self.assertEqual(context.get_cached_steps(), full_context.get_cached_steps())
                if context.calibrator is not None:  # TaylorSeer: the CFG calibrator stops at the cut
                    def last(calibrator):
                        return [state.current_step for state in calibrator.states.values()]
                    self.assertEqual(last(context.calibrator), last(full_context.calibrator))
                    self.assertEqual(last(context.cfg_calibrator),
                                     [s - (steps - cut) for s in last(full_context.cfg_calibrator)])
                self.assertEqual(self.recorded(pipeline), calls)
                self.assertTrue(torch.isfinite(out.float()).all())
                telemetry = {"status": "passed", "settings": go.settings(tea_schedule(ranges, steps),
                                                                         cache_branch=go.CACHEDIT),
                             "report": pipeline._guidance_omni_hook.report()}
                summary = go.summarize(telemetry, tea_schedule(ranges, steps), steps, 1,
                                       cache_branch=go.CACHEDIT)["cachedit"]
                self.assertEqual((summary["cond"]["forwards"], summary["uncond"]["forwards"]), (steps, cut))
                self.assertEqual(summary["computed"], pipeline.transformer.transformer_blocks[1].runs)

    def test_without_the_handling_the_call_parity_splits_the_conditional_branch(self) -> None:
        for ref in self.REFS:
            with self.subTest(ref):
                config = built(ref)
                steps = config["sampling_params"]["num_inference_steps"]
                ranges = config[go.SECTION]["uncond_ranges"]
                cut = ranges[0][1]
                handled, handled_calls, _, _ = self.run_request(ref, ranges, handling=True)
                out, calls, context, _ = self.run_request(ref, ranges, handling=False)
                after = steps - cut
                self.assertEqual([s for s, _, _ in calls], [NON_CFG, CFG] * cut + [NON_CFG, CFG] * (after // 2))
                # cache-dit counts a step only at the non-CFG calls: half the steps after the cut
                self.assertEqual([j for _, j, _ in calls][2 * cut:],
                                 [cut + k // 2 for k in range(after)])
                self.assertEqual(context.get_current_step(), cut + after // 2 - 1)
                # the second conditional call after the cut is compared with the negative branch's residual in the CFG
                # state, so cache-dit recomputes it
                self.assertEqual(calls[2 * cut + 1], (CFG, cut, True))
                self.assertNotEqual([c for _, _, c in calls[2 * cut:]], [c for _, _, c in handled_calls[2 * cut:]])
                self.assertFalse(torch.equal(out, handled))

    CFG_CACHE_REF = "stack_omni:s16_first8_taylorseer"  # the base of the CFG-cache variants

    def test_cfg_cache_identity_with_the_real_cache_dit_is_the_truncation_alone(self) -> None:
        ref = self.CFG_CACHE_REF
        got, calls, _, pipeline = self.run_request(ref, FIRST8, handling=True, cfg_cache_end=8)
        want, want_calls, _, alone = self.run_request(ref, FIRST8, handling=True)
        self.assertTrue(torch.equal(got, want))
        self.assertEqual(calls, want_calls)  # cache-dit's state, step and decision of every call
        self.assertEqual(self.recorded(pipeline), self.recorded(alone))
        report = pipeline._guidance_omni_hook.report()
        self.assertEqual([r["mode"] for r in report["cfg_cache"]], ["cfg"] * 8 + ["cond"] * 8)
        # Past cache-dit's warm-up (max_warmup_steps 4) the negative branch is cached as in the truncation alone, at
        # steps 4, 5 and 7 here. No step uses D (k == cfg_cache_end), so summarize accepts those calls (the identity
        # variant s16_first8_taylorseer_cc8); with a cached step it would refuse them.
        self.assertEqual([(j, computed) for state, j, computed in calls if state == CFG],
                         [(0, True), (1, True), (2, True), (3, True), (4, False), (5, False), (6, True), (7, False)])
        telemetry = {"status": "passed", "report": report,
                     "settings": go.settings(tea_schedule(FIRST8), cache_branch=go.CACHEDIT, cfg_cache_end=8)}
        summary = go.summarize(telemetry, tea_schedule(FIRST8), T2, 1, cache_branch=go.CACHEDIT, cfg_cache_end=8)
        self.assertEqual(summary["cfg_cache"], {"cached_steps": [], "delta_from": None})
        self.assertEqual(summary["cachedit"]["uncond"], {"forwards": 8, "computed": 5, "skipped_steps": [4, 5, 7]})
        alone_telemetry = {"status": "passed", "report": alone._guidance_omni_hook.report(),
                           "settings": go.settings(tea_schedule(FIRST8), cache_branch=go.CACHEDIT)}
        self.assertEqual(summary["cachedit"], go.summarize(alone_telemetry, tea_schedule(FIRST8), T2, 1,
                                                           cache_branch=go.CACHEDIT)["cachedit"])

    def test_cfg_cache_main_mode_keeps_the_negative_branch_in_the_warm_up(self) -> None:
        """Spec 3.6: with uncond_ranges [[0, 3]] the negative branch runs in cache-dit's warm-up, so its state never
        caches and TaylorSeer never extrapolates it; the cached steps are conditional-only calls."""
        ref = self.CFG_CACHE_REF
        out, calls, context, pipeline = self.run_request(ref, MAIN, handling=True, cfg_cache_end=8)
        self.assertEqual([(s, j) for s, j, _ in calls],
                         [(NON_CFG if b == "cond" else CFG, j) for j, b in expected_calls(MAIN, T2)])
        self.assertEqual([(j, computed) for s, j, computed in calls if s == CFG], [(0, True), (1, True), (2, True)])
        self.assertEqual(context.get_cfg_cached_steps(), [])
        self.assertEqual(self.recorded(pipeline), calls)
        self.assertTrue(torch.isfinite(out.float()).all())
        truncation, _, _, _ = self.run_request(ref, MAIN, handling=True)
        self.assertFalse(torch.equal(out, truncation))  # the cached steps add (w - 1) D
        telemetry = {"status": "passed", "report": pipeline._guidance_omni_hook.report(),
                     "settings": go.settings(tea_schedule(MAIN), cache_branch=go.CACHEDIT, cfg_cache_end=8)}
        summary = go.summarize(telemetry, tea_schedule(MAIN), T2, 1, cache_branch=go.CACHEDIT, cfg_cache_end=8)
        self.assertEqual(summary["cachedit"]["uncond"], {"forwards": 3, "computed": 3, "skipped_steps": []})
        self.assertEqual(summary["cachedit"]["cond"]["forwards"], T2)
        self.assertEqual(summary["cfg_cache"], {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2})


@unittest.skipUnless(HAS_CACHEDIT, "needs vllm_omni, cache_dit and torch")
class CfgCacheOmniClassTest(unittest.TestCase):
    """The CFG cache inside the real vLLM-Omni 0.26 QwenImageEditPlusPipeline (server, CPU only, no cache):
    test_solver_omni's real-class instance without weights (toy transformer, the 2511 scheduler from the model's own
    config) and the real diffuse loop with sequential CFG, so predict_noise_maybe_with_cfg, combine_cfg_noise and
    cfg_normalize_function are CFGParallelMixin's own. A pass-through recorder on predict_noise, installed before the
    patch, keeps every branch output (cond first in each step); one on scheduler_step_maybe_with_cfg keeps the
    prediction the scheduler gets."""

    setUp = solver_tests.OmniClassTest.setUp
    bare_pipeline = solver_tests.OmniClassTest.bare_pipeline
    inputs = staticmethod(solver_tests.OmniClassTest.inputs)
    loop = solver_tests.OmniClassTest.loop

    def patched(self, ranges, end, steps: int = T2, do_true_cfg: bool = True, configured: int | None = None):
        """A bare pipeline whose forward runs self.loop for `steps` steps (with or without true CFG), the recorders and
        the guidance patch with the CFG cache up to end (None: the truncation alone), its schedule that of a
        `configured`-step run (default `steps`), as the backend sets it."""
        pipeline = self.bare_pipeline()
        pipeline.forward = lambda req: self.loop(pipeline, steps, do_true_cfg)
        predict, pipeline.branches = pipeline.predict_noise, []

        def predict_noise(*args, **kwargs):
            out = predict(*args, **kwargs)
            pipeline.branches.append(out)
            return out

        pipeline.predict_noise = predict_noise
        go.attach(pipeline, tea_schedule(ranges, steps if configured is None else configured), cfg_cache_end=end)
        step, pipeline.stepped = pipeline.scheduler_step_maybe_with_cfg, []

        def scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                          generator=None):
            pipeline.stepped.append(noise_pred)
            return step(noise_pred, t, latents, do_true_cfg, per_request_scheduler, generator)

        pipeline.scheduler_step_maybe_with_cfg = scheduler_step_maybe_with_cfg
        return pipeline

    def branch_outputs(self, pipeline, ranges, steps: int = T2) -> dict:
        """(step, branch) -> the recorded branch output sliced to the noise latents, as the loop slices it."""
        planned = expected_calls(ranges, steps)
        self.assertEqual(len(pipeline.branches), len(planned))
        return {call: out[:, :solver_tests.LATENT_TOKENS] for call, out in zip(planned, pipeline.branches)}

    def test_combine_and_normalize_are_the_mixins_and_their_sources_are_pinned(self) -> None:
        from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin

        for name in ("combine_cfg_noise", "cfg_normalize_function"):
            self.assertIs(getattr(self.P, name), getattr(CFGParallelMixin, name), name)
        go.check_cfg_cache_sources()
        for name in go.CFG_CACHE_SOURCE_HASHES:
            with self.subTest(name), mock.patch.dict(go.CFG_CACHE_SOURCE_HASHES, {name: "0" * 64}):
                with self.assertRaisesRegex(RuntimeError, f"{go.SECTION}: the installed sources of .* differ"):
                    go.check_cfg_cache_sources()
        with mock.patch.object(self.P, "cfg_normalize_function", lambda self, noise_pred, comb_pred: comb_pred):
            with self.assertRaisesRegex(RuntimeError, r"cfg_normalize_function.*not CFGParallelMixin's"):
                go.check_cfg_cache_sources()

    def test_the_combine_wrapper_has_the_mixins_signature_and_gets_the_loops_call(self) -> None:
        """The real loop calls self.combine_cfg_noise(p, n, w, cfg_normalize) with 1-tuples of the sliced branch
        outputs, at the guided steps only; the wrapper takes the mixin's parameters and hands kwargs through."""
        from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin

        mixin = CFGParallelMixin.combine_cfg_noise
        self.assertEqual(_params(mixin), ["self", "positive_noise_pred", "negative_noise_pred", "true_cfg_scale",
                                          "cfg_normalize=False", "kwargs=None"])
        pipeline = self.patched(MAIN, 8)
        wrapper = pipeline.__dict__["combine_cfg_noise"]
        self.assertEqual(_params(wrapper), _params(mixin)[1:])
        self.assertIs(pipeline._guidance_omni_combine_original["combine_cfg_noise"].__func__, mixin)
        seen = []

        def recorder(*args, **kwargs):
            seen.append((args, kwargs))
            return wrapper(*args, **kwargs)

        pipeline.combine_cfg_noise = recorder
        pipeline.forward(request())
        self.assertEqual(len(seen), 3)  # steps 0, 1 and 2
        outputs = self.branch_outputs(pipeline, MAIN)
        for j, (args, kwargs) in enumerate(seen):
            self.assertEqual((len(args), kwargs), (4, {}))
            positive, negative, scale, normalize = args
            for pred, branch in ((positive, "cond"), (negative, "uncond")):
                self.assertIsInstance(pred, tuple)
                self.assertEqual(len(pred), 1)
                self.assertTrue(torch.equal(pred[0], outputs[j, branch]), (j, branch))
            self.assertEqual((scale, normalize), (4.0, True))
            self.assertIsInstance(pipeline.stepped[j], torch.Tensor)  # the mixin unwraps the 1-tuple
        # plain tensors and kwargs, as the mixin accepts them: the wrapper returns the mixin's result
        gen = torch.Generator().manual_seed(3)
        p, n = (torch.randn(1, 6, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        for args, kwargs in (((p, n, 4.0, True), {}), (((p,), (n,), 4.0, False), {"kwargs": {"extra": 1}})):
            with self.subTest(kwargs=kwargs):
                self.assertTrue(torch.equal(wrapper(*args, **kwargs), mixin(pipeline, *args, **kwargs)))
                self.assertTrue(torch.equal(pipeline._guidance_omni_hook.delta, p - n))

    def test_the_cached_formula_on_random_bf16_tensors_is_the_real_combine_within_rounding(self) -> None:
        gen = torch.Generator().manual_seed(0)
        p, n = (torch.randn(1, 4100, 64, generator=gen).to(torch.bfloat16) for _ in range(2))
        pipe = self.bare_pipeline()
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                with mock.patch.object(pipe, "cfg_normalize_function", wraps=pipe.cfg_normalize_function) as norm:
                    got = go.cached_combine(pipe, p, p - n, 4.0, normalize)
                self.assertEqual(norm.call_count, int(normalize))  # the real instance's normalisation
                want = pipe.combine_cfg_noise((p,), (n,), 4.0, normalize)
                self.assertEqual((got.dtype, got.shape), (torch.bfloat16, want.shape))
                self.assertLessEqual(((got.float() - want.float()).norm() / want.float().norm()).item(), 1e-2)

    def test_identity_modes_are_bit_identical_in_the_real_loop(self) -> None:
        full = self.patched([[0, T2]], T2)
        self.assertTrue(torch.equal(full.forward(request()), self.loop(self.bare_pipeline(), T2)))
        self.assertEqual(full.transformer.calls, 2 * T2)
        identity, alone = self.patched(FIRST8, 8), self.patched(FIRST8, None)
        self.assertNotIn("combine_cfg_noise", alone.__dict__)
        self.assertTrue(torch.equal(identity.forward(request()), alone.forward(request())))
        self.assertEqual((identity.transformer.calls, alone.transformer.calls), (T2 + 8, T2 + 8))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(identity.stepped, alone.stepped, strict=True)))

    def test_the_one_step_start_up_run_passes_on_the_real_class(self) -> None:
        """Review focus 1: vLLM-Omni's start-up dummy run (one step, no negative prompt, no trace path) through the CFG
        cache of a 16-step first3_cc8 run passes through, writes nothing and keeps no D."""
        expected = self.loop(self.bare_pipeline(), 1, do_true_cfg=False)
        self.assertTrue(torch.isnan(expected.float()).all())  # the one-step 2511 grid is [nan, 0]
        pipeline = self.patched(MAIN, 8, steps=1, do_true_cfg=False, configured=T2)
        combine = pipeline.combine_cfg_noise = mock.Mock(wraps=pipeline.combine_cfg_noise)
        with mock.patch.object(Path, "write_text") as write_text:
            got = pipeline.forward(request())
        torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
        combine.assert_not_called()
        write_text.assert_not_called()
        hook = pipeline._guidance_omni_hook
        self.assertEqual(hook.cfg_cache, [{"step": 0, "mode": "cond", "delta_from": None}])
        self.assertIsNone(hook.delta)
        self.assertEqual(hook.uncond_indices, [])
        self.assertEqual((len(pipeline.branches), pipeline.transformer.calls), (1, 1))

    def test_cached_steps_in_the_real_loop_use_the_last_delta_and_the_mixins_normalize(self) -> None:
        pipeline = self.patched(MAIN, 8)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "guidance.json"
            got = pipeline.forward(request(guidance_trace=trace))
            telemetry = go.read_telemetry(trace)
        outputs = self.branch_outputs(pipeline, MAIN)
        d2 = outputs[2, "cond"] - outputs[2, "uncond"]
        self.assertEqual(len(pipeline.stepped), T2)
        for j, noise_pred in enumerate(pipeline.stepped):
            c = outputs[j, "cond"]
            want = (self.P.combine_cfg_noise(pipeline, (c,), (outputs[j, "uncond"],), 4.0, True) if j < 3 else
                    pipeline.cfg_normalize_function(c, c + (4.0 - 1) * d2) if j < 8 else c)
            self.assertTrue(torch.equal(noise_pred, want), j)
            self.assertEqual(noise_pred.dtype, torch.bfloat16)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertEqual(pipeline.transformer.calls, T2 + 3)
        summary = go.summarize(telemetry, tea_schedule(MAIN), T2, 1, cfg_cache_end=8)
        self.assertEqual(summary["cfg_cache"], {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2})
        truncation = self.patched(MAIN, None)
        self.assertFalse(torch.equal(got, truncation.forward(request())))


if __name__ == "__main__":
    unittest.main()
