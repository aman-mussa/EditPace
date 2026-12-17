from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.backends.base import InferenceBackend
from editpace.flux2.backends.diffusers_backend import DiffusersBackend
from editpace.flux2.backends.factory import create_backend
from editpace.flux2.backends.vllm_omni_backend import (
    VllmOmniBackend,
    build_omni_prompt,
    build_omni_sampling_kwargs,
)
from editpace.flux2.common import load_json, sha256_file
from editpace.flux2.contracts import InferenceRequest, validate_benchmark_config
from editpace.flux2.runner import (
    BenchmarkRunner,
    archive_failed_attempt,
    load_resumable_inference_records,
    select_warmup_records,
)
from editpace.flux2.gpu_monitor import GpuMemoryMonitor


class FakeVllmBackend(InferenceBackend):
    name = "vllm_omni"

    def initialize(self):
        return {}

    def generate(self, request):
        raise NotImplementedError

    def close(self):
        pass


class CommonRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.d0 = load_json(PROJECT_ROOT / "src/editpace/configs/flux2/d0.json")
        self.v0 = load_json(PROJECT_ROOT / "src/editpace/configs/flux2/v0.json")

    def test_backend_factory(self) -> None:
        self.assertIsInstance(create_backend(self.d0), DiffusersBackend)
        self.assertIsInstance(create_backend(self.v0), VllmOmniBackend)

    def test_rejects_backend_config_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "Backend/config mismatch"):
            BenchmarkRunner(self.d0, backend=FakeVllmBackend(self.v0))


    def test_rejects_multicard_or_qwen_sampling_contracts(self) -> None:
        import copy

        config = copy.deepcopy(self.v0)
        config["batch_size"] = 2
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            validate_benchmark_config(config)
        config = copy.deepcopy(self.d0)
        config["sampling_params"]["true_cfg_scale"] = 4.0
        with self.assertRaisesRegex(ValueError, "Qwen-only"):
            validate_benchmark_config(config)

    def test_allows_steps_change_only_for_fast_preview(self) -> None:
        import copy

        config = copy.deepcopy(self.v0)
        config["sampling_params"]["num_inference_steps"] = 3
        with self.assertRaisesRegex(ValueError, "frozen 4-step"):
            validate_benchmark_config(config)
        config["experiment_track"] = "fast_preview"
        validate_benchmark_config(config)
        config["sampling_params"]["num_inference_steps"] = 4
        with self.assertRaisesRegex(ValueError, "2 or 3"):
            validate_benchmark_config(config)


    def test_vllm_prompt_and_sampling_mapping_without_runtime_import(self) -> None:
        request = InferenceRequest(
            sample_id="gedit-0031",
            instruction="背景换成夜景的都市",
            input_image=object(),
            input_path=Path("/tmp/input.png"),
            seed=1081814857,
            width=800,
            height=1312,
        )
        prompt = build_omni_prompt(request)
        self.assertEqual(prompt["prompt"], request.instruction)
        self.assertNotIn("negative_prompt", prompt)
        self.assertEqual(prompt["multi_modal_data"]["image"], "/tmp/input.png")

        params = build_omni_sampling_kwargs(request, self.v0["sampling_params"])
        self.assertEqual(params["seed"], 1081814857)
        self.assertEqual((params["width"], params["height"]), (800, 1312))
        self.assertEqual(params["num_inference_steps"], 4)
        self.assertNotIn("true_cfg_scale", params)
        self.assertEqual(params["guidance_scale"], 1.0)
        self.assertEqual(params["num_outputs_per_prompt"], 1)
        self.assertEqual(params["generator_device"], "cuda")

    def test_selects_one_warmup_record_per_shape(self) -> None:
        records = [
            {"sample_id": "a", "target_width": 800, "target_height": 1312},
            {"sample_id": "b", "target_width": 800, "target_height": 1312},
            {"sample_id": "c", "target_width": 1024, "target_height": 1024},
        ]
        self.assertEqual(
            [r["sample_id"] for r in select_warmup_records(records, per_shape=False)],
            ["a"],
        )
        self.assertEqual(
            [r["sample_id"] for r in select_warmup_records(records, per_shape=True)],
            ["a", "c"],
        )

    def test_gpu_monitor_recognizes_current_process_tree(self) -> None:
        import os

        monitor = GpuMemoryMonitor("0")
        self.assertTrue(monitor._belongs_to_benchmark(os.getpid()))
        self.assertFalse(monitor._belongs_to_benchmark(999999999))

    def test_gpu_monitor_keeps_previously_owned_reparented_pid(self) -> None:
        from unittest.mock import patch

        monitor = GpuMemoryMonitor("0")
        with patch.object(monitor, "_query_stats", return_value=(1, 10.0)), patch.object(
            monitor, "_query_compute_pids", return_value={123}
        ), patch.object(monitor, "_belongs_to_benchmark", return_value=True):
            monitor.sample_now()
        with patch.object(monitor, "_query_stats", return_value=(1, 10.0)), patch.object(
            monitor, "_query_compute_pids", return_value={123}
        ), patch.object(monitor, "_belongs_to_benchmark", return_value=False):
            monitor.sample_now()
        self.assertEqual(monitor._owned_compute_pids, {123})
        self.assertEqual(monitor._foreign_compute_pids, set())

    def test_loads_only_valid_resumable_inference_records(self) -> None:
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.png"
            candidate_path = root / "candidate.png"
            judge_path = root / "judge_input.json"
            input_path.write_bytes(b"input")
            candidate_path.write_bytes(b"candidate")
            judge_path.write_text("{}", encoding="utf-8")
            manifest_record = {
                "sample_id": "sample-001",
                "dataset_index": 1,
                "seed": 42,
                "target_width": 1024,
                "target_height": 1024,
            }
            inference_record = {
                "status": "passed",
                "sample_id": "sample-001",
                "dataset_index": 1,
                "engine_config_id": self.v0["config_id"],
                "backend": self.v0["backend"],
                "sampling_params": {
                    **self.v0["sampling_params"],
                    "seed": 42,
                    "width": 1024,
                    "height": 1024,
                },
                "input_path": str(input_path),
                "input_file_sha256": sha256_file(input_path),
                "candidate_path": str(candidate_path),
                "candidate_sha256": sha256_file(candidate_path),
                "judge_payload_path": str(judge_path),
                "judge_payload_sha256": sha256_file(judge_path),
            }
            checkpoint = root / "inference.partial.jsonl"
            checkpoint.write_text(json.dumps(inference_record) + "\n", encoding="utf-8")

            self.assertEqual(
                load_resumable_inference_records(
                    checkpoint, [manifest_record], self.v0
                ),
                {"sample-001": inference_record},
            )

            candidate_path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                load_resumable_inference_records(
                    checkpoint, [manifest_record], self.v0
                )

    def test_archives_failed_attempt_without_losing_audit_files(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory) / "results"
            results_dir.mkdir()
            for name in ("inference.jsonl", "run_metadata.json", "summary.json"):
                (results_dir / name).write_text(name, encoding="utf-8")
            archive_dir = archive_failed_attempt(results_dir / "inference.jsonl")
            self.assertEqual(
                {path.name for path in archive_dir.iterdir()},
                {"inference.jsonl", "run_metadata.json", "summary.json"},
            )
            self.assertFalse((results_dir / "inference.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
