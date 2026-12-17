"""Models the toolkit can run.

A model profile says which base configs its methods start from (one per backend), which run every other run on a split
is compared with (its D0), and which environment runs it. Every method belongs to exactly one model (``Method.model``).

A frozen model (``frozen``) is no acceleration target any more: its variants stay registered and run when they are
named, but ``--method all`` leaves them out, stack() refuses them as parts, and the matrix's combination tables leave
them out (``taxonomy.frozen_reason``, which also freezes every variant on other weights). The flag is in no config, so
it changes no hash.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    title: str
    templates: dict[str, Path]  # backend -> base config the model's methods start from
    reference: str  # "<method>:<variant>" every run on a split is compared with (D0)
    sampling_changes: tuple[str, ...] = ()  # sampling parameters a method may change and still be paired with D0
    venv: str = "imgedit"  # the environment whose Python runs the model
    frozen: bool = False
    package: str = "editpace"  # the package whose contracts check the model's configs and whose runner runs them
    warmup_runs: int = 1  # untimed generations before the first timed one

    def validate(self, config: dict[str, Any]) -> None:
        importlib.import_module(f"{self.package}.contracts").validate_benchmark_config(config)

    @property
    def runner(self) -> str:
        """The module that generates a run's images."""
        return f"{self.package}.run_benchmark" if self.package != "editpace" else "editpace.jobs.run_benchmark"


MODELS: dict[str, ModelProfile] = {
    "qwen": ModelProfile(
        name="qwen", title="Qwen-Image-Edit-2511",
        templates={"diffusers": CONFIGS / "qwen" / "d0.json", "vllm_omni": CONFIGS / "qwen" / "v0.json"},
        reference="d0:default",
        sampling_changes=("true_cfg_scale",),
    ),
    # The undistilled FLUX.2 model: 50 steps with a guidance branch. FLUX.2 has its own runner, backends and config
    # contract (editpace.flux2).
    "flux_base": ModelProfile(
        name="flux_base", title="FLUX.2-klein-base-9B",
        templates={"diffusers": CONFIGS / "flux2_base" / "d0.json", "vllm_omni": CONFIGS / "flux2_base" / "v0.json"},
        reference="fluxb_d0:default",
        # guidance_scale: the 4-step distilled model (guidance 1) is measured against the base reference
        sampling_changes=("max_sequence_length", "guidance_scale"),
        package="editpace.flux2", warmup_runs=3,
    ),
    # The 4-step distilled FLUX.2 model: no step or guidance left to remove, so no acceleration target (frozen).
    "flux": ModelProfile(
        name="flux", title="FLUX.2-klein-9B (4-step distilled)",
        templates={"diffusers": CONFIGS / "flux2" / "d0.json", "vllm_omni": CONFIGS / "flux2" / "v0.json"},
        reference="flux_d0:default",
        sampling_changes=("max_sequence_length",),
        package="editpace.flux2", warmup_runs=3, frozen=True,
    ),
    # One stream, 40 steps, no guidance branch; text and reference keys and values are cached after step 0.
    "qwen21": ModelProfile(
        name="qwen21", title="Qwen-Image-2.1",
        templates={"diffusers_qwen21": CONFIGS / "qwen21" / "d0.json"},
        reference="q21_d0:default",
        # the guidance variant adds a branch and its empty negative prompt
        sampling_changes=("true_cfg_scale", "negative_prompt"),
        venv="qwen21",
    ),
    # 50 steps with guidance 3.5 (two forwards per step) at a fixed shift of 6.93. Its official prompt upsampler
    # rewrites each instruction into a long caption; the caption is cached once per sample and every configuration
    # generates from it with the upsampler removed.
    "flux3": ModelProfile(
        name="flux3", title="FLUX.3 Image Klein base",
        templates={"diffusers_flux3": CONFIGS / "flux3" / "d0.json"},
        reference="f3_d0:default",
        venv="qwen21",
    ),
}
DEFAULT_MODEL = "qwen"


def get_model(name: str) -> ModelProfile:
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]
