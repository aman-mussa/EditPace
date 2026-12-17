"""TeaCache and cache-dit with one state per guidance branch on FLUX.2-klein-base-9B (backends/cache_branch.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.backends import cache_branch as cb  # noqa: E402
from editpace.flux2.common import load_json  # noqa: E402

GENERATED = PROJECT_ROOT / "configs" / "base" / "generated"


def with_section(file_name: str, section: dict | None = None) -> dict:
    config = load_json(GENERATED / file_name)
    for key in ("candidate_family", "admission_role", "candidate_method", "compile_shapes"):
        config.pop(key, None)
    config["config_role"] = "baseline"
    config["backend_kwargs"][cb.SECTION] = {} if section is None else section
    return config


class SettingsTest(unittest.TestCase):



    def test_activate_exports_settings(self) -> None:
        environ: dict[str, str] = {}
        settings = cb.CacheBranchSettings("cache_dit")
        kwargs = cb.activate(settings, {"num_gpus": 1}, environ)
        self.assertEqual(kwargs["worker_extension_cls"], cb.WORKER_EXTENSION)
        self.assertEqual(cb.CacheBranchSettings.from_dict(json.loads(environ[cb.SETTINGS_ENV])), settings)
        self.assertIsNone(cb.install_from_env({}))


class FakeStateManager:
    def __init__(self) -> None:
        self._context = "default"


class FakeTeaCacheHook:
    """The parts of vLLM-Omni's TeaCacheHook the patch touches: state from do_true_cfg and call parity."""

    def __init__(self, transformer) -> None:
        self.transformer = transformer
        self.state_manager = FakeStateManager()
        self.states: dict[str, SimpleNamespace] = {}
        self._forward_cnt = 0

    def _should_compute_full_transformer(self, state, modulated_inp):
        return state.cnt % 2 == 0

    def __call__(self):
        if getattr(self.transformer, "do_true_cfg", False):
            branch = "negative" if self._forward_cnt % 2 == 1 else "positive"
        else:
            branch = "positive"
        self.state_manager._context = f"teacache_{branch}"
        state = self.states.setdefault(branch, SimpleNamespace(cnt=0, previous_residual=None))
        computed = self._should_compute_full_transformer(state, None)
        if computed or state.previous_residual is None:
            state.previous_residual = object()
        state.cnt += 1
        self._forward_cnt += 1
        return branch


class FakePipeline:
    def __init__(self) -> None:
        self.transformer = SimpleNamespace()
        self.hook = FakeTeaCacheHook(self.transformer)
        self.transformer._hook_registry = SimpleNamespace(get_hook=lambda name: self.hook if name == "teacache" else None)

    def predict_noise(self, **kwargs):
        return self.hook()

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, **kwargs):
        return self.predict_noise(**positive_kwargs), self.predict_noise(**negative_kwargs)

    def forward(self, req):
        return [self.predict_noise_maybe_with_cfg(do_true_cfg=True, true_cfg_scale=4.0, positive_kwargs={},
                                                  negative_kwargs={}) for _ in range(req.sampling_params.steps)]


class TeaCacheAttachTest(unittest.TestCase):
    def run_pipeline(self, branch_state: str):
        pipeline = FakePipeline()
        cb.attach(pipeline, cb.CacheBranchSettings("tea_cache", branch_state))
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "t.json"
            req = SimpleNamespace(sampling_params=SimpleNamespace(steps=4, extra_args={cb.TRACE_ARG: str(trace)}))
            outputs = pipeline.forward(req)
            return outputs, json.loads(trace.read_text())

    def test_shared_state_is_the_shipped_behaviour(self) -> None:
        outputs, telemetry = self.run_pipeline("shared")
        self.assertEqual({branch for pair in outputs for branch in pair}, {"positive"})
        self.assertEqual(telemetry["summary"]["states"], ["teacache_positive"])

    def test_per_branch_sets_do_true_cfg_and_uses_two_states(self) -> None:
        outputs, telemetry = self.run_pipeline("per_branch")
        self.assertEqual(outputs, [("positive", "negative")] * 4)
        summary = telemetry["summary"]
        self.assertEqual(summary["cond"]["states"], ["teacache_positive"])
        self.assertEqual(summary["uncond"]["states"], ["teacache_negative"])
        self.assertEqual((summary["forwards"], summary["computed"]), (8, 4))
        self.assertEqual(summary["cond"]["skipped_steps"], [1, 3])


class CacheDitTest(unittest.TestCase):
    def test_separate_cfg_is_set_on_the_instance_only(self) -> None:
        @dataclass(frozen=True)
        class AdapterConfig:
            block_forward_patterns: dict
            has_separate_cfg: bool = False

        class Transformer:
            _cache_dit_adapter_config = AdapterConfig({"transformer_blocks": 1})

        transformer = Transformer()
        cb.separate_cfg_adapter(transformer)
        self.assertTrue(transformer._cache_dit_adapter_config.has_separate_cfg)
        self.assertFalse(Transformer._cache_dit_adapter_config.has_separate_cfg)

    def test_install_patches_enable_before_the_adapter_is_built(self) -> None:
        @dataclass(frozen=True)
        class AdapterConfig:
            has_separate_cfg: bool = False

        seen = {}

        class Backend:
            def enable(self, pipeline):
                seen["flag"] = pipeline.transformer._cache_dit_adapter_config.has_separate_cfg

        class Context:
            def __init__(self, name):
                self.name = name

            def add_cached_step(self):
                return "cached"

        pipeline = FakePipeline()
        transformer = type("Flux2Transformer2DModel", (), {"_cache_dit_adapter_config": AdapterConfig()})()
        pipeline.transformer = transformer
        cb.install(cb.CacheBranchSettings("cache_dit", "per_branch"), backend_cls=Backend, context_cls=Context)
        Backend().enable(pipeline)
        self.assertTrue(seen["flag"])
        # every reuse is recorded on the current call; the shipped method still runs
        recorder = cb._Recorder()
        ref = {"recorder": recorder}
        cb.trace_cached_steps(Context, ref)
        self.assertEqual(Context("single_transformer_blocks_1").add_cached_step(), "cached")
        self.assertEqual(recorder.current["reused_contexts"], ["single_transformer_blocks_1"])
        cb.install(cb.CacheBranchSettings("cache_dit", "shared"), backend_cls=Backend, context_cls=Context)
        pipeline.transformer = type("Flux2Transformer2DModel", (), {"_cache_dit_adapter_config": AdapterConfig()})()
        Backend().enable(pipeline)
        self.assertFalse(seen["flag"])

    def test_summary_counts_cached_calls_per_group(self) -> None:
        forwards = [{"step": s, "branch": b, "computed": True} for s in range(4) for b in ("cond", "uncond")]
        before = [{"name": "transformer_blocks", "cached": 10, "cfg_cached": 4, "transformer_calls": 30},
                  {"name": "single_transformer_blocks", "cached": 7, "cfg_cached": 0, "transformer_calls": 30}]
        after = [{"name": "transformer_blocks", "cached": 12, "cfg_cached": 5, "transformer_calls": 38,
                  "cached_steps": [3], "cfg_cached_steps": [3]},  # the lists may have been cleared mid-request
                 {"name": "single_transformer_blocks", "cached": 0, "cfg_cached": 0, "transformer_calls": 8}]
        groups = [cb.group_delta(b, a) for b, a in zip(before, after)]
        self.assertEqual((groups[0]["cached"], groups[0]["cfg_cached"], groups[0]["transformer_calls"]), (2, 1, 8))
        self.assertEqual(groups[1]["cached"], 0)  # counter reset in between: the value itself is the count
        for forward in forwards:  # per call: was each group's output reused
            forward["groups_reused"] = [(forward["step"], forward["branch"]) in {(2, "cond"), (3, "cond"),
                                                                                  (3, "uncond")}, False]
        summary = cb.summarize_cache_dit(forwards, groups)
        self.assertEqual(summary["computed"], 5)
        self.assertEqual(summary["groups"][0]["uncond_cached_steps"], 1)
        self.assertEqual(summary["groups"][1]["computed_calls"], 8)


if __name__ == "__main__":
    unittest.main()
