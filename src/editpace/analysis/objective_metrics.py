from __future__ import annotations

import json
import math
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Any, Callable

import numpy as np
from PIL import Image

from .pairing import load_inference, quantile, validate_pairing
from ..common import sha256_file, write_json


def psnr_rgb(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape:
        raise ValueError("Image dimensions differ; resizing is not permitted")
    if reference.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError("PSNR expects uint8 RGB arrays")
    if reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("PSNR expects three RGB channels")
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(difference * difference))
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


class LPIPSMetric:
    def __init__(self, device: str = "cpu") -> None:
        import lpips
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="alex", version="0.1", verbose=False)
        self.model.to(self.device).eval()
        self.metadata = {
            "lpips_package": version("lpips"),
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "numpy": np.__version__,
            "pillow": version("Pillow"),
            "lpips_network": "alex",
            "lpips_version": "0.1",
            "pretrained": True,
            "device": str(self.device),
        }

    def __call__(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        def tensor(array: np.ndarray):
            return (
                self.torch.from_numpy(array.copy())
                .permute(2, 0, 1).unsqueeze(0)
                .to(device=self.device, dtype=self.torch.float32)
                / 127.5 - 1.0
            )

        with self.torch.inference_mode():
            result = float(self.model(tensor(reference), tensor(candidate)).item())
        if not math.isfinite(result):
            raise ValueError("LPIPS returned a non-finite value")
        return result


def sample_file(run: Path, record: dict[str, Any], filename: str) -> Path:
    sample_id = record["sample_id"]
    if not isinstance(sample_id, str) or Path(sample_id).name != sample_id:
        raise ValueError("Invalid sample_id")
    # Prefer the selected run's copy; recorded absolute paths may predate rsync.
    local = run / "samples" / sample_id / filename
    if local.is_file():
        return local
    field = {"candidate.png": "candidate_path", "input.png": "input_path",
             "judge_input.json": "judge_payload_path"}[filename]
    recorded = Path(record.get(field) or local)
    if recorded.is_file():
        return recorded
    shards = list(run.glob(f"shards/*/samples/{sample_id}/{filename}"))
    if len(shards) == 1:
        return shards[0]
    raise FileNotFoundError(f"Cannot uniquely resolve {filename} for {sample_id} in {run}")


def instruction(run: Path, record: dict[str, Any]) -> str:
    value = record.get("instruction")
    if value is None:
        payload = json.loads(sample_file(run, record, "judge_input.json").read_text())
        value = payload.get("instruction")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing instruction for {record['sample_id']}")
    return value


def metric_summary(rows: list[dict[str, Any]], fields=("psnr_db", "lpips")) -> dict[str, Any]:
    passed = [row for row in rows if row["status"] == "passed"]
    result: dict[str, Any] = {
        "selected": len(rows), "passed": len(passed), "failed": len(rows) - len(passed),
    }
    for field in fields:
        values = [math.inf if row[field] == "Infinity" else row[field] for row in passed]
        finite = [value for value in values if math.isfinite(value)]

        def percentile(p: float):
            if not values:
                return None
            ordered = sorted(values)
            position = (len(ordered) - 1) * p
            if math.isinf(ordered[math.ceil(position)]):
                return "Infinity"
            return quantile(ordered, p)

        result[field] = {
            "mean": "Infinity" if len(finite) < len(values) else mean(values) if values else None,
            "median": percentile(0.5), "p05": percentile(0.05), "p95": percentile(0.95),
            "infinite_count": len(values) - len(finite),
            "finite_mean": mean(finite) if finite else None,
        }
    return result


# Backends whose output is a Diffusers reference run (Qwen-Image-2.1 and FLUX.3 have their own pipeline wrappers).
DIFFUSERS_BACKENDS = frozenset({"diffusers", "diffusers_qwen21", "diffusers_flux3"})

def evaluate_run(
    d0_run: Path, candidate_run: Path, metric: Any, *, resume: bool = False,
    allowed_sampling_changes: frozenset[str] = frozenset(),
    progress: Callable[[dict[str, Any]], None] | None = None,
    structural: bool = False,
) -> dict[str, Any]:
    d0_run, candidate_run = d0_run.resolve(), candidate_run.resolve()
    d0 = load_inference(d0_run, "D0")
    candidate = load_inference(candidate_run, "candidate")
    if not candidate:
        raise ValueError("Candidate inference is empty")
    missing = set(candidate) - set(d0)
    if missing:
        raise ValueError(f"D0 is missing {len(missing)} candidate samples")
    paired_d0 = {sample_id: d0[sample_id] for sample_id in candidate}
    if any(row.get("backend") not in DIFFUSERS_BACKENDS for row in paired_d0.values()):
        raise ValueError(f"D0 reference must come from a Diffusers backend ({sorted(DIFFUSERS_BACKENDS)})")
    for record in [*paired_d0.values(), *candidate.values()]:
        if not record.get("input_file_sha256") or record.get("sampling_params", {}).get("seed") is None:
            raise ValueError("Pairing requires an input SHA256 and seed for every sample")
    validate_pairing(paired_d0, candidate, "objective metrics D0/candidate", allowed_sampling_changes)
    protocol = {
        "schema_version": 1,
        "reference": "D0 output (acceleration fidelity, not editing success)",
        "d0_run": str(d0_run), "candidate_run": str(candidate_run),
        "allowed_sampling_changes": sorted(allowed_sampling_changes),
        "d0_inference_sha256": sha256_file(d0_run / "results/inference.jsonl"),
        "candidate_inference_sha256": sha256_file(candidate_run / "results/inference.jsonl"),
        "image_policy": "RGB uint8, original size, no resize/crop/alignment",
        "psnr_data_range": 255, "lpips_input_range": [-1, 1],
        "aggregation": "arithmetic mean of per-image values; Infinity encoded as string",
        **metric.metadata,
    }
    fields = ("ssim", "dists") if structural else ("psnr_db", "lpips")
    if structural:
        protocol.update(schema_version=2, metrics=list(fields))
        protocol["image_policy"] = "RGB uint8 original-size inputs; metric-internal preprocessing recorded per metric"
        protocol.pop("psnr_data_range")
        protocol.pop("lpips_input_range")
    stem = "structural_metrics" if structural else "objective_metrics"
    results_dir = candidate_run / "results"
    rows_path = results_dir / f"{stem}.jsonl"
    metadata_path = results_dir / f"{stem}_metadata.json"
    cached = {}
    if resume and rows_path.exists():
        if not metadata_path.exists() or json.loads(metadata_path.read_text()) != protocol:
            raise ValueError("Cannot resume: metric protocol or inference records changed")
        for line in rows_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["sample_id"]] = row
    write_json(metadata_path, protocol)
    rows = []
    # Append on resume so interrupted work remains recoverable. The final file
    # is compacted to one row per sample after all samples have been visited.
    with rows_path.open("a" if resume else "w") as handle:
        for index, sample_id in enumerate(sorted(candidate), 1):
            left, right = d0[sample_id], candidate[sample_id]
            row = {
                "sample_id": sample_id, "task_type": right["task_type"],
                "instruction_language": right["instruction_language"],
                "status": "failed", **dict.fromkeys(fields),
            }
            try:
                if left.get("status") != "passed" or right.get("status") != "passed":
                    raise ValueError("Reference or candidate inference did not pass")
                if instruction(d0_run, left) != instruction(candidate_run, right):
                    raise ValueError("Instruction mismatch")
                paths = [sample_file(run, record, "candidate.png") for run, record in
                         ((d0_run, left), (candidate_run, right))]
                hashes = [sha256_file(path) for path in paths]
                for record, digest in zip((left, right), hashes):
                    if digest != record.get("candidate_sha256"):
                        raise ValueError("Output file SHA256 does not match inference record")
                previous = cached.get(sample_id)
                if previous and previous["status"] == "passed" and previous["image_sha256"] == hashes:
                    rows.append(previous)
                    continue
                arrays = []
                for path in paths:
                    with Image.open(path) as image:
                        arrays.append(np.asarray(image.convert("RGB")))
                if structural:
                    scores = metric(*arrays)
                else:
                    score = psnr_rgb(*arrays)
                    scores = dict(psnr_db="Infinity" if math.isinf(score) else score, lpips=metric(*arrays))
                row.update(status="passed", **scores, image_sha256=hashes,
                           width=arrays[0].shape[1], height=arrays[0].shape[0])
            except (OSError, ValueError, KeyError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            if index % 50 == 0 or index == len(candidate):
                print(f"{candidate_run.name}: {index}/{len(candidate)}", flush=True)
                if progress is not None:
                    snapshot = metric_summary(rows, fields)
                    snapshot.update(processed=len(rows), selected=len(candidate))
                    progress(snapshot)
    temporary = rows_path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(rows_path)
    summary = {
        "protocol": protocol,
        "config_id": next(iter(candidate.values()))["engine_config_id"],
        "overall": metric_summary(rows, fields),
        "tasks": {key: metric_summary([r for r in rows if r["task_type"] == key], fields)
                  for key in sorted({r["task_type"] for r in rows})},
        "languages": {key: metric_summary([r for r in rows if r["instruction_language"] == key], fields)
                      for key in sorted({r["instruction_language"] for r in rows})},
    }
    write_json(results_dir / f"{stem}_summary.json", summary)
    return summary
