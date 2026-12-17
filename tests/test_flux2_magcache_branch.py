"""Per-branch MagCache with an image-token residual for FLUX.2-klein-base-9B on vLLM-Omni 0.26.

The pure-Python parts (settings, contract, telemetry, schedule simulation) run everywhere; the residual
functions need torch; the tests against the runtime's own MagCache hooks need vllm_omni (run on the server).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.backends import magcache_branch as mb  # noqa: E402
from editpace.flux2.common import load_json  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_OMNI = HAS_TORCH and importlib.util.find_spec("vllm_omni") is not None
BASE = PROJECT_ROOT / "configs" / "base"


def v0_with(section: dict | None = None, steps: int = 50, cache_steps: int | None = None, **cache) -> dict:
    config = load_json(BASE / "v0.json")
    config["backend_kwargs"]["cache_backend"] = "mag_cache"
    config["backend_kwargs"]["cache_config"] = {
        "mag_threshold": 0.24, "mag_max_skip_steps": 5, "mag_retention_ratio": 0.1, "mag_calibrate": False,
        "num_inference_steps": cache_steps or steps, "mag_ratios": [1.05] * (cache_steps or steps), **cache}
    config["sampling_params"]["num_inference_steps"] = steps
    if section is not None:
        config["backend_kwargs"][mb.SECTION] = section
    return config














class TelemetryTest(unittest.TestCase):
    def test_summary_counts_computed_calls_per_branch(self) -> None:
        forwards = [
            {"step": 0, "branch": "cond", "computed": True},
            {"step": 0, "branch": "uncond", "computed": True},
            {"step": 1, "branch": "cond", "computed": False, "residual_applied": True},
            {"step": 1, "branch": "uncond", "computed": False, "residual_applied": False},
        ]
        summary = mb.summarize_forwards(forwards)
        self.assertEqual((summary["forwards"], summary["computed"], summary["skipped"]), (4, 2, 2))
        self.assertEqual(summary["cond"], {"forwards": 2, "computed": 1, "skipped_steps": [1]})
        self.assertEqual(summary["skipped_without_residual"], 1)

    def test_read_telemetry_refuses_missing_or_failed_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "missing"):
                mb.read_telemetry(path)
            path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                mb.read_telemetry(path)


class ScheduleTest(unittest.TestCase):
    """simulate() replays the runtime head hook's decision, which depends only on the ratio curve."""

    def test_retention_and_threshold(self) -> None:
        computed = mb.simulate([1.0] + [1.02] * 9, threshold=0.05, max_skip=5, retention_ratio=0.2, steps=10)
        # steps 0, 1 retained; err 0.02, 0.0604 -> skip at 2, compute at 3 (reset), ...
        self.assertEqual(computed[:2], [True, True])
        self.assertEqual(computed[2:5], [False, True, False])

    def test_max_skip_bounds_consecutive_skips(self) -> None:
        computed = mb.simulate([1.0] * 10, threshold=1.0, max_skip=2, retention_ratio=0.1, steps=10)
        self.assertEqual(computed, [True, False, False, True, False, False, True, False, False, True])

    def test_no_skip_before_a_residual_exists_and_tiny_threshold_skips_nothing(self) -> None:
        computed = mb.simulate([1.0, 1.01, 1.02, 0.99], threshold=1e-6, max_skip=5, retention_ratio=0.1, steps=4)
        self.assertEqual(computed, [True] * 4)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class ImageResidualTest(unittest.TestCase):
    def test_residual_is_taken_on_the_image_tokens_at_the_end_of_the_joint_sequence(self) -> None:
        import torch

        head_input = torch.randn(1, 5, 4)
        text = torch.randn(1, 3, 4)
        image = torch.randn(1, 5, 4)
        tail_output = torch.cat([text, image], dim=1)
        residual = mb.image_residual(tail_output, head_input)
        self.assertTrue(torch.equal(residual, image - head_input))
        self.assertTrue(torch.allclose(mb.apply_image_residual(head_input, residual), image))

    def test_a_residual_that_does_not_fit_is_an_error_not_a_pass_through(self) -> None:
        import torch

        with self.assertRaisesRegex(RuntimeError, "shape"):
            mb.apply_image_residual(torch.zeros(1, 5, 4), torch.zeros(1, 8, 4))


@unittest.skipUnless(HAS_OMNI, "needs vllm_omni and torch")
class NativeHookTest(unittest.TestCase):
    """The runtime's own MagCache backend and hooks on a toy transformer with the Flux2 layout: dual-stream
    blocks on (image, text), then the text tokens are put in front of the image tokens for the single-stream
    blocks, and the image tokens are cut out at the end. The text stream differs between the branches."""

    STEPS = 8

    def setUp(self) -> None:
        import torch
        from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
        from vllm_omni.diffusion.cache.magcache.strategy import MagCacheStrategyRegistry

        self.torch = torch
        self.backend_cls = MagCacheBackend
        self.original_enable = MagCacheBackend.enable
        self.registry = MagCacheStrategyRegistry
        self.original_strategy = MagCacheStrategyRegistry.get_if_exists(mb.TRANSFORMER)

    def tearDown(self) -> None:
        self.backend_cls.enable = self.original_enable
        self.registry.register(mb.TRANSFORMER, self.original_strategy)

    def build(self, settings: mb.MagCacheBranchSettings | None, cache_steps: int, threshold: float = 0.24,
              max_skip: int = 3, retention: float = 0.25, calibrate: bool = False, ratios: list | None = None,
              hooked: bool = True):
        torch = self.torch
        from vllm_omni.diffusion.data import DiffusionCacheConfig

        class Flux2TransformerBlock(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, hidden_states, encoder_hidden_states, temb):
                update = self.scale * (temb + encoder_hidden_states.mean() + hidden_states)
                return encoder_hidden_states + 0.1 * temb, hidden_states + update

        class Flux2SingleTransformerBlock(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, hidden_states, encoder_hidden_states, temb):
                assert encoder_hidden_states is None
                return hidden_states + self.scale * (temb + hidden_states.mean(dim=1, keepdim=True))

        class Flux2Transformer2DModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList([Flux2TransformerBlock(0.1), Flux2TransformerBlock(0.2)])
                self.single_transformer_blocks = torch.nn.ModuleList(
                    [Flux2SingleTransformerBlock(0.1), Flux2SingleTransformerBlock(0.3)])

            def forward(self, hidden_states, encoder_hidden_states, temb):
                num_txt = encoder_hidden_states.shape[1]
                for block in self.transformer_blocks:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=temb)
                hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                for block in self.single_transformer_blocks:
                    hidden_states = block(hidden_states=hidden_states, encoder_hidden_states=None, temb=temb)
                return (hidden_states[:, num_txt:],)

        class Pipeline:
            def __init__(self) -> None:
                self.transformer = Flux2Transformer2DModel()
                self.outputs: list[tuple] = []

            def predict_noise(self, **kwargs):
                return self.transformer(**kwargs)[0]

            def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                             cfg_normalize=False, output_slice=None):
                return self.predict_noise(**positive_kwargs), self.predict_noise(**negative_kwargs)

            def forward(self, req):
                x = torch.linspace(-1.0, 1.0, 8).reshape(1, 4, 2)
                for step in range(req.sampling_params.num_inference_steps):
                    temb = torch.tensor(1.0 - 0.05 * step)
                    self.outputs.append(self.predict_noise_maybe_with_cfg(
                        True, 4.0,
                        {"hidden_states": x, "encoder_hidden_states": torch.full((1, 3, 2), 1.0), "temb": temb},
                        {"hidden_states": x, "encoder_hidden_states": torch.full((1, 3, 2), -1.0), "temb": temb}))
                return self.outputs

        if settings is not None:
            mb.install(settings)
        cache_config = DiffusionCacheConfig(
            mag_ratios=None if calibrate else (ratios or [1.0] + [1.01] * (cache_steps - 1)),
            num_inference_steps=cache_steps, mag_threshold=threshold, mag_max_skip_steps=max_skip,
            mag_retention_ratio=retention, mag_calibrate=calibrate)
        backend = self.backend_cls(cache_config)
        pipeline = Pipeline()
        if hooked:
            backend.enable(pipeline)
        return backend, pipeline

    def run_request(self, backend, pipeline, trace: Path | None = None):
        backend.refresh(pipeline, self.STEPS)
        extra_args = {mb.TRACE_ARG: str(trace)} if trace else {}
        req = SimpleNamespace(sampling_params=SimpleNamespace(num_inference_steps=self.STEPS, extra_args=extra_args))
        pipeline.outputs = []
        return pipeline.forward(req)

    def traced(self, settings, **build):
        backend, pipeline = self.build(settings, **build)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            outputs = self.run_request(backend, pipeline, trace)
            telemetry = json.loads(trace.read_text(encoding="utf-8"))
        return outputs, telemetry

    def reference(self):
        """Every call computed: the same toy without any MagCache hook."""
        _, pipeline = self.build(None, cache_steps=2 * self.STEPS, hooked=False)
        req = SimpleNamespace(sampling_params=SimpleNamespace(num_inference_steps=self.STEPS, extra_args={}))
        return pipeline.forward(req)

    def test_stock_strategy_turns_a_skipped_call_into_an_identity(self) -> None:
        # Shipped behaviour: the tail output holds text + image tokens, the head input image tokens only, so the
        # stored "residual" is the whole tail output and Flux2MagCacheStrategy.apply_residual drops it on a
        # skipped call: the transformer returns its own input.
        native_backend, native_pipeline = self.build(None, cache_steps=2 * self.STEPS)
        native = copy.deepcopy(self.run_request(native_backend, native_pipeline))
        outputs, telemetry = self.traced(mb.MagCacheBranchSettings(branch_state="shared", image_residual=False),
                                         cache_steps=2 * self.STEPS)
        x = self.torch.linspace(-1.0, 1.0, 8).reshape(1, 4, 2)
        for (a, b), (c, d) in zip(native, outputs):  # tracing changes nothing
            self.assertTrue(self.torch.equal(a, c) and self.torch.equal(b, d))
        skipped = [f for f in telemetry["forwards"] if not f["computed"]]
        self.assertTrue(skipped)
        for forward in skipped:
            self.assertFalse(forward["residual_applied"])
            self.assertTrue(self.torch.equal(outputs[forward["step"]][mb.BRANCHES.index(forward["branch"])], x))
        self.assertEqual(telemetry["summary"]["skipped_without_residual"], len(skipped))
        shapes = telemetry["residual_shapes"]
        self.assertEqual((shapes["head_input"], shapes["residual"]), ([1, 4, 2], [1, 7, 2]))

    def test_image_residual_reproduces_computed_calls_and_reuses_the_branch_residual(self) -> None:
        outputs, telemetry = self.traced(mb.MagCacheBranchSettings(), cache_steps=self.STEPS)
        reference = self.reference()
        x = self.torch.linspace(-1.0, 1.0, 8).reshape(1, 4, 2)
        summary = telemetry["summary"]
        self.assertGreater(summary["forwards"], summary["computed"])
        self.assertEqual(summary["skipped_without_residual"], 0)
        last = {}
        for forward in telemetry["forwards"]:
            index = mb.BRANCHES.index(forward["branch"])
            out = outputs[forward["step"]][index]
            if forward["computed"]:
                self.assertTrue(self.torch.allclose(out, reference[forward["step"]][index]))
                last[forward["branch"]] = out - x
            else:  # input plus the last residual of the same branch
                self.assertTrue(self.torch.allclose(out, x + last[forward["branch"]]))

    def test_per_branch_state_counts_steps_per_branch_and_keeps_guidance(self) -> None:
        outputs, telemetry = self.traced(mb.MagCacheBranchSettings(), cache_steps=self.STEPS)
        for branch in mb.BRANCHES:
            rows = [f for f in telemetry["forwards"] if f["branch"] == branch]
            self.assertEqual([f["cache_step"] for f in rows], list(range(self.STEPS)))
            self.assertTrue(all(f["computed"] for f in rows[:2]))  # retention round(0.25 x 8) = 2 per branch
        for step in telemetry["summary"]["uncond"]["skipped_steps"]:
            cond, uncond = outputs[step]
            self.assertFalse(self.torch.allclose(cond, uncond))
        # the decisions are the simulated schedule of each branch's ratio curve
        expected = mb.simulate([1.0] + [1.01] * (self.STEPS - 1), 0.24, 3, 0.25, self.STEPS)
        for branch in mb.BRANCHES:
            self.assertEqual([f["computed"] for f in telemetry["forwards"] if f["branch"] == branch], expected)

    def test_uncond_branch_reads_its_own_ratio_curve(self) -> None:
        settings = mb.MagCacheBranchSettings(uncond_mag_ratios=tuple([1.0] + [1.5] * (self.STEPS - 1)))
        _, telemetry = self.traced(settings, cache_steps=self.STEPS)
        self.assertTrue(telemetry["summary"]["cond"]["skipped_steps"])
        self.assertEqual(telemetry["summary"]["uncond"]["skipped_steps"], [])

    def test_tiny_threshold_computes_every_call_and_matches_no_cache(self) -> None:
        outputs, telemetry = self.traced(mb.MagCacheBranchSettings(), cache_steps=self.STEPS, threshold=1e-6)
        self.assertEqual(telemetry["summary"]["computed"], 2 * self.STEPS)
        for (a, b), (c, d) in zip(self.reference(), outputs):
            self.assertTrue(self.torch.equal(a, c) and self.torch.equal(b, d))

    def test_calibration_records_per_branch_ratios_of_the_image_residual(self) -> None:
        _, telemetry = self.traced(mb.MagCacheBranchSettings(), cache_steps=self.STEPS, calibrate=True)
        rows = telemetry["forwards"]
        self.assertEqual(len(rows), 2 * self.STEPS)
        self.assertTrue(all(f["computed"] for f in rows))
        for branch in mb.BRANCHES:
            ratios = [f["ratio"] for f in rows if f["branch"] == branch]
            self.assertEqual(len(ratios), self.STEPS)
            self.assertEqual(ratios[0], 1.0)  # no previous residual in this branch
            self.assertTrue(all(r != 1.0 for r in ratios[1:]))

    def test_enable_twice_does_not_wrap_twice(self) -> None:
        backend, pipeline = self.build(mb.MagCacheBranchSettings(), cache_steps=self.STEPS)
        first = pipeline._magcache_branch_originals
        backend.enable(pipeline)
        self.assertIs(pipeline._magcache_branch_originals, first)
        self.assertEqual(len(self.run_request(backend, pipeline)), self.STEPS)


if __name__ == "__main__":
    unittest.main()
