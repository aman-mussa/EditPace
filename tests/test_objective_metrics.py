from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-metrics.txt to test objective metrics") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.analysis.objective_metrics import evaluate_run, metric_summary, psnr_rgb
from editpace.common import sha256_file, write_json


class FakeLPIPS:
    metadata = {"test_metric": True}

    def __call__(self, left, right):
        return 0.25


def make_run(root, name, value=0, seed=1, instruction="edit", size=(64, 64)):
    run = root / name
    sample = run / "samples/s1"
    sample.mkdir(parents=True)
    image = sample / "candidate.png"
    Image.new("RGB", size, (value, value, value)).save(image)
    write_json(sample / "judge_input.json", {"instruction": instruction})
    record = {
        "sample_id": "s1", "backend": "diffusers" if name == "d0" else "vllm_omni",
        "engine_config_id": name, "status": "passed", "dataset_index": 0, "key": "key",
        "task_type": "color_change", "instruction_language": "en",
        "input_file_sha256": "input", "sampling_params": {"seed": seed},
        "candidate_path": "/old/server/path/candidate.png",
        "candidate_sha256": sha256_file(image),
    }
    (run / "results").mkdir()
    (run / "results/inference.jsonl").write_text(json.dumps(record) + "\n")
    return run


class ObjectiveMetricsTest(unittest.TestCase):
    def test_psnr_rejects_invalid_dtype_and_channels(self):
        for array in (np.zeros((8, 8, 3), dtype=np.float32),
                      np.zeros((8, 8), dtype=np.uint8),
                      np.zeros((8, 8, 4), dtype=np.uint8)):
            with self.subTest(shape=array.shape, dtype=array.dtype):
                with self.assertRaises(ValueError):
                    psnr_rgb(array, array)

    def test_psnr_averages_channels_and_responds_to_error(self):
        reference = np.zeros((8, 8, 3), dtype=np.uint8)
        candidate = reference.copy()
        candidate[:, :, 0] = 3
        self.assertAlmostEqual(psnr_rgb(reference, candidate), 10 * math.log10(255**2 / 3))
        self.assertGreater(psnr_rgb(reference, reference + 1),
                           psnr_rgb(reference, reference + 2))

    def test_empty_summary_and_finite_quantiles(self):
        self.assertIsNone(metric_summary([])["lpips"]["mean"])
        rows = [dict(status="passed", psnr_db=value, lpips=value / 100)
                for value in (10, 20, 30)]
        result = metric_summary(rows)
        self.assertEqual(result["psnr_db"]["mean"], 20)
        self.assertEqual(result["psnr_db"]["p05"], 11)
        self.assertEqual(result["psnr_db"]["p95"], 29)

    def test_bad_records_rejected_before_calculation(self):
        variants = [dict(sample_id="unknown"), dict(input_file_sha256="other"),
                    dict(input_file_sha256=None), dict(sampling_params={})]
        for changes in variants:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                d0, candidate = make_run(root, "d0"), make_run(root, "v0")
                path = candidate / "results/inference.jsonl"
                record = json.loads(path.read_text())
                record.update(changes)
                path.write_text(json.dumps(record) + "\n")
                with self.assertRaises(ValueError):
                    evaluate_run(d0, candidate, FakeLPIPS())
                self.assertFalse((candidate / "results/objective_metrics.jsonl").exists())

    def test_reference_may_be_any_diffusers_backend_but_not_vllm(self):
        # Qwen-Image-2.1 runs through its own Diffusers backend; its D0 must still be accepted as the reference.
        for backend, accepted in (("diffusers", True), ("diffusers_qwen21", True), ("diffusers_flux3", True),
                                  ("vllm_omni", False)):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                d0, candidate = make_run(root, "d0"), make_run(root, "v0")
                path = d0 / "results/inference.jsonl"
                record = json.loads(path.read_text())
                record["backend"] = backend
                path.write_text(json.dumps(record) + "\n")
                if accepted:
                    result = evaluate_run(d0, candidate, FakeLPIPS())
                    self.assertEqual(result["overall"]["failed"], 0)
                else:
                    with self.assertRaisesRegex(ValueError, "Diffusers"):
                        evaluate_run(d0, candidate, FakeLPIPS())

    def test_missing_image_and_failed_inference_are_counted(self):
        for failure in ("missing_image", "failed_inference"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                d0, candidate = make_run(root, "d0"), make_run(root, "v0")
                if failure == "missing_image":
                    (candidate / "samples/s1/candidate.png").rename(candidate / "samples/s1/hidden.png")
                else:
                    path = candidate / "results/inference.jsonl"
                    record = json.loads(path.read_text())
                    record["status"] = "failed"
                    path.write_text(json.dumps(record) + "\n")
                result = evaluate_run(d0, candidate, FakeLPIPS())
                self.assertEqual(result["overall"]["failed"], 1)
                self.assertIsNone(result["overall"]["psnr_db"]["mean"])

    def test_resume_reuses_success_without_metric_call(self):
        class MustNotRun(FakeLPIPS):
            def __call__(self, left, right):
                raise AssertionError("Successful cached sample was recalculated")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            d0, candidate = make_run(root, "d0"), make_run(root, "v0")
            evaluate_run(d0, candidate, FakeLPIPS())
            result = evaluate_run(d0, candidate, MustNotRun(), resume=True)
            self.assertEqual(result["overall"]["passed"], 1)
            self.assertEqual(len((candidate / "results/objective_metrics.jsonl").read_text().splitlines()), 1)

    def test_psnr_known_values_and_identical(self):
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        white = np.full_like(black, 255)
        self.assertEqual(psnr_rgb(black, white), 0)
        self.assertTrue(math.isinf(psnr_rgb(black, black)))
        self.assertAlmostEqual(psnr_rgb(black, black + 1), 20 * math.log10(255))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            psnr_rgb(black, white[:4])

    def test_summary_does_not_discard_infinity_or_failures(self):
        rows = [dict(status="passed", psnr_db="Infinity", lpips=0),
                dict(status="passed", psnr_db=20, lpips=0.2), dict(status="failed")]
        summary = metric_summary(rows)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["psnr_db"]["mean"], "Infinity")
        self.assertEqual(summary["psnr_db"]["finite_mean"], 20)
        self.assertAlmostEqual(summary["lpips"]["mean"], 0.1)
        json.dumps(summary, allow_nan=False)

    def test_local_relocation_resume_and_corrupt_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            d0 = make_run(root, "d0")
            candidate = make_run(root, "v0", 255)
            snapshots = []
            result = evaluate_run(d0, candidate, FakeLPIPS(), progress=snapshots.append)
            self.assertEqual(result["overall"]["passed"], 1)
            self.assertEqual(snapshots[0]["processed"], 1)
            self.assertEqual(result["overall"]["psnr_db"]["mean"], 0)
            resumed = evaluate_run(d0, candidate, FakeLPIPS(), resume=True)
            self.assertEqual(result, resumed)
            Image.new("RGB", (64, 64), "red").save(candidate / "samples/s1/candidate.png")
            result = evaluate_run(d0, candidate, FakeLPIPS(), resume=True)
            self.assertEqual(result["overall"]["failed"], 1)

    def test_seed_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            d0 = make_run(root, "d0")
            candidate = make_run(root, "v0", seed=2)
            with self.assertRaisesRegex(ValueError, "pairing mismatch"):
                evaluate_run(d0, candidate, FakeLPIPS())

    def test_instruction_or_size_mismatch_is_reported(self):
        for kwargs in ({"instruction": "different"}, {"size": (32, 64)}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                d0 = make_run(root, "d0")
                candidate = make_run(root, "v0", **kwargs)
                result = evaluate_run(d0, candidate, FakeLPIPS())
                self.assertEqual(result["overall"]["failed"], 1)
                self.assertIsNone(result["overall"]["lpips"]["mean"])

    def test_changed_protocol_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            d0 = make_run(root, "d0")
            candidate = make_run(root, "v0")
            evaluate_run(d0, candidate, FakeLPIPS())
            metric = FakeLPIPS()
            metric.metadata = {"test_metric": "changed"}
            with self.assertRaisesRegex(ValueError, "protocol"):
                evaluate_run(d0, candidate, metric, resume=True)



class SamplingChangePairingTest(unittest.TestCase):
    def test_cfg_scale_change_needs_explicit_opt_in(self):
        from editpace.analysis.pairing import validate_pairing

        base = {"dataset_index": 1, "key": "k", "task_type": "t", "instruction_language": "en",
                "input_file_sha256": "h", "sampling_params": {"seed": 1, "true_cfg_scale": 4.0}}
        cand = {**base, "sampling_params": {"seed": 1, "true_cfg_scale": 1.0}}
        with self.assertRaisesRegex(ValueError, "true_cfg_scale"):
            validate_pairing({"s": base}, {"s": cand}, "test")
        validate_pairing({"s": base}, {"s": cand}, "test", frozenset({"true_cfg_scale"}))
        other = {**cand, "sampling_params": {"seed": 2, "true_cfg_scale": 1.0}}
        with self.assertRaisesRegex(ValueError, "seed"):
            validate_pairing({"s": base}, {"s": other}, "test", frozenset({"true_cfg_scale"}))

if __name__ == "__main__":
    unittest.main()
