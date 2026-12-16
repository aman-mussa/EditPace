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

from editpace.backends import magcache_qwen as mq  # noqa: E402

HAS_OMNI = importlib.util.find_spec("vllm_omni") is not None and importlib.util.find_spec("torch") is not None


def config(branch_state: str = "per_branch", steps: int = 4, cache_steps: int | None = None, **section) -> dict:
    return {
        "backend_kwargs": {
            "num_gpus": 1,
            "cache_backend": "mag_cache",
            "cache_config": {
                "mag_ratios": [1.0] * (cache_steps or steps),
                "num_inference_steps": cache_steps or steps,
                "mag_threshold": 0.24,
                "mag_max_skip_steps": 5,
                "mag_retention_ratio": 0.1,
                "mag_calibrate": False,
            },
        },
        "sampling_params": {"num_inference_steps": steps},
        mq.SECTION: {"enabled": True, "branch_state": branch_state, **section},
    }


class ValidateTest(unittest.TestCase):
    def test_per_branch_counts_steps(self) -> None:
        self.assertEqual(mq.validate(config()).branch_state, "per_branch")
        with self.assertRaisesRegex(ValueError, "must equal"):
            mq.validate(config(cache_steps=8))

    def test_shared_accepts_forward_counts_and_the_original_step_count(self) -> None:
        self.assertEqual(mq.validate(config("shared", cache_steps=8)).branch_state, "shared")
        self.assertEqual(mq.validate(config("shared")).branch_state, "shared")
        with self.assertRaisesRegex(ValueError, "per_branch"):
            mq.validate(config("shared", uncond_mag_ratios=[1.0] * 4))

    def test_ratio_lengths_must_match_steps(self) -> None:
        self.assertEqual(mq.validate(config(uncond_mag_ratios=[1.0] * 4)).uncond_mag_ratios, (1.0,) * 4)
        with self.assertRaisesRegex(ValueError, "uncond_mag_ratios"):
            mq.validate(config(uncond_mag_ratios=[1.0] * 3))
        bad = config()
        bad["backend_kwargs"]["cache_config"]["mag_ratios"] = [1.0] * 8
        with self.assertRaisesRegex(ValueError, "mag_ratios"):
            mq.validate(bad)

    def test_guards(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown"):
            mq.validate(config(threshold=0.1))
        with self.assertRaisesRegex(ValueError, "branch_state"):
            mq.validate(config("both"))
        other = config()
        other["backend_kwargs"]["cache_backend"] = "tea_cache"
        with self.assertRaisesRegex(ValueError, "mag_cache"):
            mq.validate(other)
        multi = config()
        multi["backend_kwargs"]["num_gpus"] = 2
        with self.assertRaisesRegex(ValueError, "single GPU"):
            mq.validate(multi)
        with self.assertRaisesRegex(ValueError, "mag_calibrate"):
            mq.validate(config(record_residuals=True))
        disabled = config()
        disabled[mq.SECTION] = {"enabled": False}
        disabled["backend_kwargs"]["cache_backend"] = "none"
        self.assertFalse(mq.validate(disabled).enabled)

    def test_activate_exports_settings_and_loads_the_worker_extension(self) -> None:
        settings = mq.validate(config(uncond_mag_ratios=[0.9] * 4))
        environ: dict[str, str] = {}
        kwargs = mq.activate(settings, {"num_gpus": 1}, environ)
        self.assertEqual(kwargs["worker_extension_cls"], mq.WORKER_EXTENSION)
        self.assertEqual(mq.MagCacheQwenSettings.from_dict(json.loads(environ[mq.SETTINGS_ENV])), settings)
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            mq.activate(settings, {"worker_extension_cls": "x.Y"}, {})
        self.assertIsNone(mq.install_from_env({}))

    def test_summary_counts_skips_per_branch(self) -> None:
        forwards = [
            {"step": 0, "branch": "cond", "computed": True},
            {"step": 0, "branch": "uncond", "computed": True},
            {"step": 1, "branch": "cond", "computed": True},
            {"step": 1, "branch": "uncond", "computed": False},
        ]
        summary = mq.summarize_forwards(forwards)
        self.assertEqual((summary["forwards"], summary["computed"]), (4, 3))
        self.assertEqual(summary["uncond"], {"forwards": 2, "computed": 1, "skipped_steps": [1]})

    def test_read_telemetry_refuses_missing_or_failed_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "missing"):
                mq.read_telemetry(path)
            path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                mq.read_telemetry(path)


@unittest.skipUnless(HAS_OMNI, "needs vllm_omni and torch")
class NativeHookTest(unittest.TestCase):
    """Runs the real vLLM-Omni MagCache hooks on a three-block toy transformer whose
    residual depends on the text stream, so cond and uncond residuals differ."""

    STEPS = 6

    def setUp(self) -> None:
        import torch
        from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend

        self.torch = torch
        self.backend_cls = MagCacheBackend
        self.original_enable = MagCacheBackend.enable

    def tearDown(self) -> None:
        self.backend_cls.enable = self.original_enable

    def build(self, branch_state: str | None, cache_steps: int, retention: float = 0.3,
              calibrate: bool = False):
        torch = self.torch
        from vllm_omni.diffusion.data import DiffusionCacheConfig

        class Block(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, hidden_states, encoder_hidden_states, temb):
                update = self.scale * (temb + encoder_hidden_states.mean())
                return encoder_hidden_states, hidden_states + update

        class Transformer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList([Block(0.1), Block(0.2), Block(0.3)])

            def forward(self, hidden_states, encoder_hidden_states, temb):
                for block in self.transformer_blocks:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=temb)
                return hidden_states

        class Pipeline:
            def __init__(self) -> None:
                self.transformer = Transformer()
                self.outputs: list[tuple] = []

            def predict_noise(self, **kwargs):
                return self.transformer(**kwargs)

            def predict_noise_maybe_with_cfg(self, positive, negative):
                return self.predict_noise(**positive), self.predict_noise(**negative)

            def forward(self, req):
                x = torch.ones(1, 4, 2)
                for step in range(req.sampling_params.num_inference_steps):
                    temb = torch.tensor(1.0 - 0.01 * step)
                    cond, uncond = self.predict_noise_maybe_with_cfg(
                        {"hidden_states": x, "encoder_hidden_states": torch.full((1, 2, 2), 1.0), "temb": temb},
                        {"hidden_states": x, "encoder_hidden_states": torch.full((1, 2, 2), -1.0), "temb": temb})
                    self.outputs.append((cond, uncond))
                return self.outputs

        if branch_state is not None:
            settings = mq.MagCacheQwenSettings(enabled=True, branch_state=branch_state,
                                               record_residuals=calibrate)
            mq.install(settings)
        cache_config = DiffusionCacheConfig(
            mag_ratios=None if calibrate else [1.0] * cache_steps, num_inference_steps=cache_steps,
            mag_threshold=0.24, mag_max_skip_steps=50, mag_retention_ratio=retention,
            mag_calibrate=calibrate)
        backend = self.backend_cls(cache_config)
        pipeline = Pipeline()
        backend.enable(pipeline)
        return backend, pipeline

    def run_request(self, backend, pipeline, trace: Path | None = None):
        backend.refresh(pipeline, self.STEPS)
        extra_args = {mq.TRACE_ARG: str(trace)} if trace else {}
        req = SimpleNamespace(sampling_params=SimpleNamespace(num_inference_steps=self.STEPS, extra_args=extra_args))
        pipeline.outputs = []
        return pipeline.forward(req)

    def test_shared_state_reuses_the_cond_residual_for_uncond(self) -> None:
        # Native behaviour (no patch): skipped uncond forwards return the cond output.
        backend, pipeline = self.build(None, cache_steps=2 * self.STEPS)
        outputs = self.run_request(backend, pipeline)
        cond, uncond = outputs[-1]
        self.assertTrue(self.torch.equal(cond, uncond))

    def test_shared_mode_only_records_and_keeps_native_outputs(self) -> None:
        backend, pipeline = self.build(None, cache_steps=2 * self.STEPS)
        native = copy.deepcopy(self.run_request(backend, pipeline))
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            backend, pipeline = self.build("shared", cache_steps=2 * self.STEPS)
            shared = self.run_request(backend, pipeline, trace)
            telemetry = json.loads(trace.read_text(encoding="utf-8"))
        for (a, b), (c, d) in zip(native, shared):
            self.assertTrue(self.torch.equal(a, c) and self.torch.equal(b, d))
        cache_steps = [f["cache_step"] for f in telemetry["forwards"]]
        self.assertEqual(cache_steps[1:], list(range(1, 2 * self.STEPS)))  # one counter for both branches
        self.assertGreater(telemetry["summary"]["forwards"], telemetry["summary"]["computed"])

    def test_per_branch_state_keeps_cfg_and_counts_steps(self) -> None:
        backend, pipeline = self.build("per_branch", cache_steps=self.STEPS)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            outputs = self.run_request(backend, pipeline, trace)
            telemetry = json.loads(trace.read_text(encoding="utf-8"))
        # Each branch reuses its own residual, so a skipped step keeps cond != uncond.
        summary = telemetry["summary"]
        self.assertTrue(summary["uncond"]["skipped_steps"])
        for step in summary["uncond"]["skipped_steps"]:
            cond, uncond = outputs[step]
            self.assertFalse(self.torch.equal(cond, uncond))
        # Counters advance once per step in each branch and the retention window
        # (round(0.3 x 6) = 2 steps) is honoured per branch.
        for branch in mq.BRANCHES:
            rows = [f for f in telemetry["forwards"] if f["branch"] == branch]
            self.assertEqual([f["cache_step"] for f in rows][1:], list(range(1, self.STEPS)))
            self.assertTrue(all(f["computed"] for f in rows[:2]))
        # The skipped uncond output is the uncond input plus the last computed uncond residual.
        last_uncond = max(s for s in range(self.STEPS) if s not in summary["uncond"]["skipped_steps"])
        x = self.torch.ones(1, 4, 2)
        residual = outputs[last_uncond][1] - x
        self.assertTrue(self.torch.allclose(outputs[-1][1], x + residual))

    def test_refresh_reattaches_without_double_wrapping(self) -> None:
        backend, pipeline = self.build("per_branch", cache_steps=self.STEPS)
        first = pipeline._magcache_qwen_originals
        backend.enable(pipeline)
        self.assertIs(pipeline._magcache_qwen_originals, first)
        self.assertEqual(len(self.run_request(backend, pipeline)), self.STEPS)

    def test_calibration_records_branch_and_shared_ratios(self) -> None:
        backend, pipeline = self.build("per_branch", cache_steps=self.STEPS, calibrate=True)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            self.run_request(backend, pipeline, trace)
            telemetry = json.loads(trace.read_text(encoding="utf-8"))
        rows = telemetry["forwards"]
        self.assertEqual(len(rows), 2 * self.STEPS)
        self.assertTrue(all(f["computed"] and "residual" in f for f in rows))
        self.assertNotIn("branch_ratio", rows[0]["residual"])
        self.assertNotIn("branch_ratio", rows[1]["residual"])
        self.assertIn("shared_ratio", rows[1]["residual"])
        # The toy residual is temb + mean(text) per block: ratios follow temb.
        cond_ratio = rows[2]["residual"]["branch_ratio"]
        expected = (0.6 * (0.99 + 1.0)) / (0.6 * (1.0 + 1.0))
        self.assertAlmostEqual(cond_ratio, expected, places=5)


@unittest.skipUnless(HAS_OMNI, "needs vllm")
class ResultQueueLockTest(unittest.TestCase):
    def test_enqueue_runs_under_the_process_lock_once(self) -> None:
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        from editpace.backends import omni_worker_lock as worker

        original = MessageQueue.enqueue
        held: list[bool] = []

        def fake(self, obj, timeout=None):
            held.append(worker._ENQUEUE_LOCK.locked())
            return obj

        try:
            MessageQueue.enqueue = fake
            worker.install_result_queue_lock()
            patched = MessageQueue.enqueue
            self.assertEqual(MessageQueue.enqueue(None, "x"), "x")
            self.assertEqual(held, [True])
            self.assertFalse(worker._ENQUEUE_LOCK.locked())
            worker.install_result_queue_lock()
            self.assertIs(MessageQueue.enqueue, patched)
        finally:
            MessageQueue.enqueue = original


if __name__ == "__main__":
    unittest.main()
