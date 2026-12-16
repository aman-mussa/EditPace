"""Models the toolkit can run.

A model profile says which base configs its methods start from (one per backend), which run every other run on a split
is compared with (its D0), and which environment runs it. Every method belongs to exactly one model (``Method.model``).

A frozen model (``frozen``) is no acceleration target any more: its variants stay registered and run when they are
named, but ``--method all`` leaves them out, stack() refuses them as parts, and the matrix's combination tables leave
them out (``taxonomy.frozen_reason``, which also freezes every variant on other weights). The flag is in no config, so
it changes no hash.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


MODELS: dict[str, ModelProfile] = {
    "qwen": ModelProfile(
        name="qwen", title="Qwen-Image-Edit-2511",
        templates={"diffusers": CONFIGS / "qwen" / "d0.json", "vllm_omni": CONFIGS / "qwen" / "v0.json"},
        reference="d0:default",
        sampling_changes=("true_cfg_scale",),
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
