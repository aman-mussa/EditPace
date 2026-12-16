from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.backends.base import InferenceBackend
from editpace.backends.diffusers_backend import DiffusersBackend
from editpace.backends.factory import create_backend
from editpace.backends.vllm_omni_backend import (
    VllmOmniBackend,
    build_omni_prompt,
    build_omni_sampling_kwargs,
    parallel_world_size,
)
from PIL import Image

from editpace.common import load_json, read_jsonl, sha256_file, stable_image_sha256, write_jsonl
from editpace.contracts import InferenceRequest, validate_benchmark_config
from editpace.runner import (
    BenchmarkRunner,
    archive_failed_attempt,
    cleanup_limits,
    load_resumable_inference_records,
    select_warmup_records,
)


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
        self.d0 = load_json(PROJECT_ROOT / "src/editpace/configs/qwen/d0.json")
        self.v0 = load_json(PROJECT_ROOT / "src/editpace/configs/qwen/v0.json")

    def test_jsonl_round_trip_is_atomic_and_missing_file_is_empty(self) -> None:
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "nested" / "rows.jsonl"
        self.assertEqual(read_jsonl(path), [])
        write_jsonl(path, [{"b": 1, "a": "é"}, {"c": None}])
        self.assertEqual(read_jsonl(path), [{"a": "é", "b": 1}, {"c": None}])
        self.assertEqual(path.read_text(encoding="utf-8").splitlines()[0], '{"a": "é", "b": 1}')
        self.assertFalse(path.with_suffix(".jsonl.tmp").exists())

    def test_backend_factory(self) -> None:
        self.assertIsInstance(create_backend(self.d0), DiffusersBackend)
        self.assertIsInstance(create_backend(self.v0), VllmOmniBackend)

    def test_rejects_backend_config_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "Backend/config mismatch"):
            BenchmarkRunner(self.d0, backend=FakeVllmBackend(self.v0))

    def test_d0_and_v0_configs_are_unaccelerated(self) -> None:
        validate_benchmark_config(self.d0)
        validate_benchmark_config(self.v0)
        self.assertEqual(self.d0["backend_kwargs"], {"torch_dtype": "bfloat16"})
        kwargs = self.v0["backend_kwargs"]
        self.assertEqual(kwargs["num_gpus"], 1)
        self.assertTrue(kwargs["enforce_eager"])
        self.assertEqual(kwargs["diffusion_attention_backend"], "TORCH_SDPA")
        self.assertEqual(kwargs["cache_backend"], "none")
        self.assertNotIn("diffusion_quantization_config", kwargs)
        self.assertNotIn("diffusion_compile_granularity", kwargs)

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
        prompt = build_omni_prompt(request, " ")
        self.assertEqual(prompt["prompt"], request.instruction)
        self.assertEqual(prompt["negative_prompt"], " ")
        self.assertEqual(prompt["multi_modal_data"]["image"], "/tmp/input.png")

        params = build_omni_sampling_kwargs(request, self.v0["sampling_params"])
        self.assertEqual(params["seed"], 1081814857)
        self.assertEqual((params["width"], params["height"]), (800, 1312))
        self.assertEqual(params["num_inference_steps"], 40)
        self.assertEqual(params["true_cfg_scale"], 4.0)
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


    def test_cleanup_limits_scale_with_gpu_count(self) -> None:
        self.assertEqual(cleanup_limits(self.v0), (1024, 60.0))
        four = {**self.v0, "backend_kwargs": {**self.v0["backend_kwargs"], "num_gpus": 4}}
        self.assertEqual(cleanup_limits(four), (4096, 240.0))

    def test_parallel_world_size(self) -> None:
        self.assertEqual(parallel_world_size(self.v0["backend_kwargs"]), 1)
        self.assertEqual(parallel_world_size({"parallel_config": {"cfg_parallel_size": 2}}), 2)
        self.assertEqual(
            parallel_world_size({"parallel_config": {"cfg_parallel_size": 2, "ulysses_degree": 4}}), 8
        )

    def test_instruction_override_is_validated_against_source_instruction(self) -> None:
        import tempfile



        image = Image.new("RGB", (16, 16), (40, 80, 120))
        row = {"key": "k1", "instruction": "change the action of the man to running", "input_image": image}
        record = {
            "sample_id": "showcase-0001",
            "dataset_index": 0,
            "key": "k1",
            "instruction": "make the man play basketball",
            "source_instruction": "change the action of the man to running",
            "input_sha256": stable_image_sha256(image),
            "seed": 7,
            "target_width": 16,
            "target_height": 16,
        }
        runner = BenchmarkRunner(self.d0, backend=DiffusersBackend(self.d0))
        with tempfile.TemporaryDirectory() as directory:
            request = runner._materialize_request([row], record, Path(directory))
            self.assertEqual(request.instruction, "make the man play basketball")
            with self.assertRaisesRegex(ValueError, "instruction mismatch"):
                runner._materialize_request(
                    [row], {**record, "source_instruction": "something else"}, Path(directory)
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
