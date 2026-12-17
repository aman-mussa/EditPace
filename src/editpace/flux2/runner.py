from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import InferenceBackend, create_backend
from .common import (
    configured_gpu_count,
    json_safe,
    require_visible_gpus,
    sha256_file,
    stable_image_sha256,
    write_json,
)
from .contracts import InferenceRequest, validate_benchmark_config
from .gpu_monitor import GpuMemoryMonitor
from ..toolkit.paths import load_gedit_bench
from .validation import JUDGE_RUBRIC, image_health, validate_judge_payload


def cleanup_limits(config: dict[str, Any]) -> tuple[int, float]:
    """Memory tolerance and wait for the post-run cleanup check.

    The monitor sums memory over every visible GPU, and multi-GPU vLLM-Omni workers take longer to exit,
    so both limits scale with the GPU count (unchanged for single-GPU configs).
    """
    gpus = configured_gpu_count(config)
    return (
        int(config.get("cleanup_tolerance_mib", 1024)) * gpus,
        float(config.get("cleanup_timeout_seconds", 45)) * gpus,
    )


def load_manifest_records(
    manifest_path: str | Path, split: str, limit: int | None = None
) -> list[dict[str, Any]]:
    records = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if split in record["splits"]:
                records.append(record)
                if limit is not None and len(records) >= limit:
                    break
    if not records:
        raise ValueError(f"Manifest has no records for split {split!r}")
    return records


def select_warmup_records(
    records: list[dict[str, Any]], *, per_shape: bool
) -> list[dict[str, Any]]:
    if not per_shape:
        return records[:1]
    selected = []
    seen_shapes = set()
    for record in records:
        shape = (record["target_width"], record["target_height"])
        if shape not in seen_shapes:
            selected.append(record)
            seen_shapes.add(shape)
    return selected


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(json_safe(record), ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def load_resumable_inference_records(
    path: str | Path,
    selected_records: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    allow_failed: bool = False,
) -> dict[str, dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return {}
    selected = {record["sample_id"]: record for record in selected_records}
    resumed: dict[str, dict[str, Any]] = {}
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid resume checkpoint JSON at line {line_number}: {error}"
                ) from error
            sample_id = record.get("sample_id")
            if sample_id not in selected:
                raise ValueError(f"Resume checkpoint contains unexpected sample {sample_id!r}")
            if sample_id in resumed:
                raise ValueError(f"Resume checkpoint contains duplicate sample {sample_id!r}")
            if record.get("status") != "passed" and allow_failed:
                continue
            if record.get("status") != "passed":
                raise ValueError(
                    f"Resume checkpoint sample {sample_id!r} is not successful"
                )
            if record.get("engine_config_id") != config["config_id"]:
                raise ValueError(
                    f"Resume checkpoint config mismatch for sample {sample_id!r}"
                )
            if record.get("backend") != config["backend"]:
                raise ValueError(
                    f"Resume checkpoint backend mismatch for sample {sample_id!r}"
                )
            manifest_record = selected[sample_id]
            if record.get("dataset_index") != manifest_record["dataset_index"]:
                raise ValueError(
                    f"Resume checkpoint dataset index mismatch for sample {sample_id!r}"
                )
            sampling = record.get("sampling_params", {})
            expected_sampling = {
                **config["sampling_params"],
                "seed": manifest_record["seed"],
                "height": manifest_record["target_height"],
                "width": manifest_record["target_width"],
            }
            if sampling != expected_sampling:
                raise ValueError(
                    f"Resume checkpoint sampling mismatch for sample {sample_id!r}"
                )
            for path_key, hash_key in (
                ("input_path", "input_file_sha256"),
                ("candidate_path", "candidate_sha256"),
                ("judge_payload_path", "judge_payload_sha256"),
            ):
                artifact_path = Path(record.get(path_key, ""))
                if not artifact_path.is_file():
                    raise ValueError(
                        f"Resume checkpoint artifact is missing for sample {sample_id!r}: "
                        f"{path_key}"
                    )
                if sha256_file(artifact_path) != record.get(hash_key):
                    raise ValueError(
                        f"Resume checkpoint artifact hash mismatch for sample {sample_id!r}: "
                        f"{path_key}"
                    )
            resumed[sample_id] = record
    return resumed


def archive_failed_attempt(results_path: Path) -> Path:
    results_dir = results_path.parent
    attempt_root = results_dir / "attempts"
    attempt_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive_dir = attempt_root / timestamp
    archive_dir.mkdir()
    for name in ("inference.jsonl", "run_metadata.json", "summary.json"):
        source = results_dir / name
        if source.exists():
            source.replace(archive_dir / name)
    return archive_dir


class BenchmarkRunner:
    def __init__(
        self,
        config: dict[str, Any],
        backend: InferenceBackend | None = None,
    ) -> None:
        validate_benchmark_config(config)
        self.config = config
        self.backend = backend or create_backend(config)
        if self.backend.name != config["backend"]:
            raise ValueError(
                f"Backend/config mismatch: adapter={self.backend.name!r}, "
                f"config={config['backend']!r}"
            )

    def _materialize_request(
        self,
        dataset: Any,
        record: dict[str, Any],
        sample_dir: Path,
    ) -> InferenceRequest:
        row = dataset[record["dataset_index"]]
        if row["key"] != record["key"]:
            raise ValueError(f"Manifest key mismatch for {record['sample_id']}")
        # An example may carry a new instruction; it is still checked against the dataset through the one it replaces.
        if row["instruction"] != record.get("source_instruction", record["instruction"]):
            raise ValueError(f"Manifest instruction mismatch for {record['sample_id']}")
        input_image = row["input_image"].convert("RGB")
        if stable_image_sha256(input_image) != record["input_sha256"]:
            raise ValueError(f"Input image hash mismatch for {record['sample_id']}")
        sample_dir.mkdir(parents=True, exist_ok=True)
        input_path = sample_dir / "input.png"
        input_image.save(input_path)
        return InferenceRequest(
            sample_id=record["sample_id"],
            instruction=record["instruction"],
            input_image=input_image,
            input_path=input_path.resolve(),
            seed=record["seed"],
            width=record["target_width"],
            height=record["target_height"],
        )

    def _run_one(
        self,
        request: InferenceRequest,
        record: dict[str, Any],
        sample_dir: Path,
        monitor: GpuMemoryMonitor,
        warmup: bool = False,
    ) -> dict[str, Any]:
        monitor.set_phase("warmup" if warmup else "inference")
        started = time.perf_counter()
        output = self.backend.generate(request)
        wall_seconds = time.perf_counter() - started
        monitor.sample_now()
        monitor.assert_isolated()

        candidate = output.image.convert("RGB")
        health = image_health(candidate)
        if not health["nonblank"]:
            raise RuntimeError(f"Generated blank image for {request.sample_id}")
        if (health["width"], health["height"]) != (request.width, request.height):
            raise RuntimeError(
                f"Output size mismatch for {request.sample_id}: "
                f"actual={health['width']}x{health['height']}, "
                f"expected={request.width}x{request.height}"
            )
        if warmup:
            return {"wall_seconds": wall_seconds}

        output_path = sample_dir / "candidate.png"
        candidate.save(output_path)
        judge_payload = {
            "schema_version": 1,
            "sample_id": record["sample_id"],
            "key": record["key"],
            "task_type": record["task_type"],
            "instruction_language": record["instruction_language"],
            "instruction": record["instruction"],
            "input_images": [str(request.input_path)],
            "candidate_image": str(output_path.resolve()),
            "backend": self.config["backend"],
            "engine_config_id": self.config["config_id"],
            "rubric": JUDGE_RUBRIC,
        }
        judge_path = sample_dir / "judge_input.json"
        write_json(judge_path, judge_payload)
        judge_validation = validate_judge_payload(judge_payload)
        return {
            "schema_version": 1,
            "status": "passed",
            "sample_id": record["sample_id"],
            "dataset_index": record["dataset_index"],
            "key": record["key"],
            "task_type": record["task_type"],
            "instruction_language": record["instruction_language"],
            "backend": self.config["backend"],
            "engine_config_id": self.config["config_id"],
            "engine_kwargs": self.config["backend_kwargs"],
            "sampling_params": {
                **self.config["sampling_params"],
                "seed": request.seed,
                "height": request.height,
                "width": request.width,
            },
            "timing": {"inference_wall_seconds": wall_seconds},
            "backend_metrics": output.metrics,
            "stage_durations": output.stage_durations,
            "backend_peak_memory_mb": output.peak_memory_mb,
            "image_health": health,
            "input_path": str(request.input_path),
            "input_file_sha256": sha256_file(request.input_path),
            "candidate_path": str(output_path.resolve()),
            "candidate_sha256": sha256_file(output_path),
            "input_contract": {
                "track": "standard_image_edit",
                "input_role": "image",
                "input_image_count": 1,
                "ordered_input_sha256": [sha256_file(request.input_path)],
            },
            "judge_payload_path": str(judge_path.resolve()),
            "judge_payload_sha256": sha256_file(judge_path),
            "judge_validation": judge_validation,
        }

    def run(
        self,
        manifest_path: str | Path,
        output_directory: str | Path,
        *,
        split: str,
        limit: int | None = None,
        warmup_runs: int = 0,
        warmup_per_shape: bool = False,
        shape_prime_runs: int = 0,
        fail_fast: bool = False,
        resume: bool = False,
    ) -> dict[str, Any]:
        gpu = require_visible_gpus(configured_gpu_count(self.config))
        records = load_manifest_records(manifest_path, split, limit)
        output_dir = Path(output_directory).resolve()
        results_path = output_dir / "results" / "inference.jsonl"
        checkpoint_path = output_dir / "results" / "inference.partial.jsonl"
        if results_path.exists():
            if not resume:
                raise FileExistsError(f"Refusing to overwrite completed run: {results_path}")
            summary_path = output_dir / "results" / "summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("status") == "passed":
                    raise FileExistsError(
                        f"Refusing to overwrite completed run: {results_path}"
                    )
            archived = archive_failed_attempt(results_path)
            archived_records = load_resumable_inference_records(
                archived / "inference.jsonl",
                records,
                self.config,
                allow_failed=True,
            )
            checkpoint_records = load_resumable_inference_records(
                checkpoint_path, records, self.config
            )
            merged_records = {
                **archived_records,
                **checkpoint_records,
            }
            _write_jsonl(
                checkpoint_path,
                [
                    merged_records[record["sample_id"]]
                    for record in records
                    if record["sample_id"] in merged_records
                ],
            )
        if checkpoint_path.exists() and not resume:
            raise FileExistsError(
                f"Refusing to overwrite resumable run checkpoint: {checkpoint_path}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        resumed_records = load_resumable_inference_records(
            checkpoint_path, records, self.config
        )

        monitor = GpuMemoryMonitor(
            gpu["physical_device_token"],
            float(self.config.get("gpu_poll_interval_seconds", 0.25)),
        )
        initial_gpu_mib = monitor.start()
        max_initial_gpu_mib = int(
            self.config.get("max_initial_gpu_memory_mib", 1024)
        )
        cleanup_tolerance_mib, cleanup_timeout_seconds = cleanup_limits(self.config)
        inference_records: list[dict[str, Any]] = []
        warmup_timings: list[float] = []
        warmup_details: list[dict[str, Any]] = []
        shape_prime_details: list[dict[str, Any]] = []
        backend_metadata: dict[str, Any] = {}
        initialization_seconds: float | None = None
        run_error: BaseException | None = None
        close_error: BaseException | None = None
        torch_memory_after_cleanup: dict[str, int] | None = None
        dataset = None

        try:
            if initial_gpu_mib > max_initial_gpu_mib:
                raise RuntimeError(
                    "GPU is not idle at benchmark start: "
                    f"used={initial_gpu_mib} MiB, limit={max_initial_gpu_mib} MiB"
                )
            dataset = load_gedit_bench()
            monitor.set_phase("initialization")
            started = time.perf_counter()
            backend_metadata = self.backend.initialize()
            initialization_seconds = time.perf_counter() - started
            monitor.sample_now()
            monitor.assert_isolated()

            warmup_records = select_warmup_records(
                records, per_shape=warmup_per_shape
            )
            for warmup_record in warmup_records:
                warmup_dir = output_dir / "samples" / warmup_record["sample_id"]
                warmup_request = self._materialize_request(
                    dataset, warmup_record, warmup_dir
                )
                for run_index in range(shape_prime_runs):
                    timing = self._run_one(
                        warmup_request,
                        warmup_record,
                        warmup_dir,
                        monitor,
                        warmup=True,
                    )
                    shape_prime_details.append(
                        {
                            "sample_id": warmup_record["sample_id"],
                            "width": warmup_request.width,
                            "height": warmup_request.height,
                            "run_index": run_index,
                            "wall_seconds": timing["wall_seconds"],
                        }
                    )
                for run_index in range(warmup_runs):
                    timing = self._run_one(
                        warmup_request,
                        warmup_record,
                        warmup_dir,
                        monitor,
                        warmup=True,
                    )
                    warmup_timings.append(timing["wall_seconds"])
                    warmup_details.append(
                        {
                            "sample_id": warmup_record["sample_id"],
                            "width": warmup_request.width,
                            "height": warmup_request.height,
                            "run_index": run_index,
                            "wall_seconds": timing["wall_seconds"],
                        }
                    )

            for record in records:
                if record["sample_id"] in resumed_records:
                    inference_records.append(resumed_records[record["sample_id"]])
                    continue
                sample_dir = output_dir / "samples" / record["sample_id"]
                try:
                    e2e_started = time.perf_counter()
                    request = self._materialize_request(dataset, record, sample_dir)
                    inference_record = self._run_one(
                        request, record, sample_dir, monitor
                    )
                    inference_record["timing"]["e2e_wall_seconds"] = (
                        time.perf_counter() - e2e_started
                    )
                    inference_records.append(inference_record)
                    _write_jsonl(
                        checkpoint_path,
                        [
                            result
                            for result in inference_records
                            if result.get("status") == "passed"
                        ],
                    )
                except Exception as error:
                    inference_records.append(
                        {
                            "schema_version": 1,
                            "status": "failed",
                            "sample_id": record["sample_id"],
                            "dataset_index": record["dataset_index"],
                            "backend": self.config["backend"],
                            "engine_config_id": self.config["config_id"],
                            "engine_kwargs": self.config["backend_kwargs"],
                            "sampling_params": self.config["sampling_params"],
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                    if fail_fast:
                        raise
        except BaseException as error:
            run_error = error
        finally:
            monitor.set_phase("cleanup")
            try:
                self.backend.close()
            except BaseException as error:
                close_error = error
            dataset = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch_memory_after_cleanup = {
                        "allocated": torch.cuda.memory_allocated(0),
                        "reserved": torch.cuda.memory_reserved(0),
                    }
            except Exception:
                pass
            cleanup_ok, cleanup_gpu_mib = monitor.wait_until_at_most(
                initial_gpu_mib + cleanup_tolerance_mib,
                cleanup_timeout_seconds,
            )
            gpu_memory = monitor.stop()

        _write_jsonl(results_path, inference_records)
        passed = sum(record["status"] == "passed" for record in inference_records)
        failed = len(inference_records) - passed
        isolation_ok = bool(gpu_memory.get("isolation_ok", False))
        status = (
            "passed"
            if run_error is None
            and close_error is None
            and cleanup_ok
            and isolation_ok
            and failed == 0
            else "failed"
        )
        metadata = {
            "schema_version": 1,
            "status": status,
            "config": self.config,
            "config_id": self.config["config_id"],
            "backend": self.config["backend"],
            "backend_metadata": backend_metadata,
            "gpu_guard": gpu,
            "manifest_path": str(Path(manifest_path).resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "split": split,
            "limit": limit,
            "selected_sample_ids": [record["sample_id"] for record in records],
            "initialization_wall_seconds": initialization_seconds,
            "warmup_runs": warmup_runs,
            "warmup_per_shape": warmup_per_shape,
            "warmup_wall_seconds": warmup_timings,
            "warmup_details": warmup_details,
            "shape_prime_runs": shape_prime_runs,
            "shape_prime_details": shape_prime_details,
            "fail_fast": fail_fast,
            "resume": resume,
            "resumed_sample_count": len(resumed_records),
            "gpu_memory_mib": {
                **gpu_memory,
                "initial": initial_gpu_mib,
                "cleanup": cleanup_gpu_mib,
                "cleanup_tolerance": cleanup_tolerance_mib,
                "cleanup_timeout_seconds": cleanup_timeout_seconds,
                "max_initial_gpu_memory_mib": max_initial_gpu_mib,
            },
            "isolation_ok": isolation_ok,
            "inference_joules_per_image": (
                gpu_memory.get("phase_energy_joules", {}).get("inference", 0.0)
                / passed
                if passed
                else None
            ),
            "cleanup_ok": cleanup_ok,
            "torch_memory_bytes_after_cleanup": torch_memory_after_cleanup,
            "close_error": None
            if close_error is None
            else {"type": type(close_error).__name__, "message": str(close_error)},
            "run_error": None
            if run_error is None
            else {"type": type(run_error).__name__, "message": str(run_error)},
        }
        write_json(output_dir / "results" / "run_metadata.json", json_safe(metadata))
        summary = {
            "schema_version": 1,
            "status": status,
            "config_id": self.config["config_id"],
            "backend": self.config["backend"],
            "selected": len(records),
            "passed": passed,
            "failed": failed,
            "cleanup_ok": cleanup_ok,
            "inference_results_path": str(results_path),
            "run_metadata_path": str(output_dir / "results" / "run_metadata.json"),
        }
        write_json(output_dir / "results" / "summary.json", summary)

        if status == "passed":
            checkpoint_path.unlink(missing_ok=True)

        if run_error is not None:
            raise run_error
        if close_error is not None:
            raise close_error
        if not cleanup_ok:
            raise RuntimeError(
                f"GPU cleanup retained {cleanup_gpu_mib} MiB; "
                f"limit is {initial_gpu_mib + cleanup_tolerance_mib} MiB"
            )
        if not isolation_ok:
            raise RuntimeError(
                "Foreign GPU compute processes overlapped the benchmark: "
                f"{gpu_memory.get('foreign_compute_pids', [])}"
            )
        if failed:
            raise RuntimeError(f"Benchmark completed with {failed} failed sample(s)")
        return summary


def run_benchmark(
    config: dict[str, Any],
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    split: str,
    limit: int | None = None,
    warmup_runs: int = 0,
    warmup_per_shape: bool = False,
    shape_prime_runs: int = 0,
    fail_fast: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    return BenchmarkRunner(config).run(
        manifest_path,
        output_directory,
        split=split,
        limit=limit,
        warmup_runs=warmup_runs,
        warmup_per_shape=warmup_per_shape,
        shape_prime_runs=shape_prime_runs,
        fail_fast=fail_fast,
        resume=resume,
    )
