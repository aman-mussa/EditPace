"""What every config must hold, and what a backend takes and returns."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_BACKENDS = frozenset({"diffusers", "vllm_omni", "diffusers_qwen21", "diffusers_flux3"})
REQUIRED = frozenset({"config_id", "backend", "model_path", "batch_size", "sampling_seed", "backend_kwargs",
                      "sampling_params"})


@dataclass(frozen=True)
class InferenceRequest:
    sample_id: str
    instruction: str
    input_image: Any
    input_path: Path
    seed: int
    width: int
    height: int


@dataclass
class BackendOutput:
    image: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    stage_durations: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float | None = None


def validate_benchmark_config(config: dict[str, Any]) -> None:
    missing = sorted(REQUIRED - set(config))
    if missing:
        raise ValueError(f"The config is missing fields: {missing}")
    if config["backend"] not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend: {config['backend']!r}")
    if not isinstance(config["backend_kwargs"], dict):
        raise ValueError("backend_kwargs must be an object")
    if not isinstance(config["sampling_params"], dict):
        raise ValueError("sampling_params must be an object")
    if config["batch_size"] != 1:
        raise ValueError("Every request edits one photo: batch_size must be 1")
    if config["sampling_params"].get("num_outputs_per_prompt", 1) != 1:
        raise ValueError("Every request returns one image: num_outputs_per_prompt must be 1")
