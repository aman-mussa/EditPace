"""FLUX.3 Image Klein base on Diffusers (modular ``Flux3ModularPipeline``, diffusers >= 0.43, the ``qwen21`` environment).

The pipeline's first block, the official prompt upsampler, rewrites the edit instruction into a long caption. The
benchmark computes that caption once per sample (``editpace.jobs.flux3_captions``) and generates with the block
removed, so every configuration of a sample starts from the same caption and the timed call holds only text encoding,
the reference VAE encoding, denoising and decoding. With the cached caption, 50 steps reproduce the full pipeline bit
for bit. The default samples 50 Euler steps of a fixed-shift (6.93) schedule with classifier-free guidance 3.5
(two transformer forwards per step) at the manifest's target size; the noise comes from a CPU generator seeded from
the manifest. The acceleration methods ported to FLUX.3 are hooks (``flux3_hooks``): each
owns one config key, is set up after the loaded scheduler and guider were checked, and adds its own per-sample record.
So are the execution-level factors (``flux3_runtime``: one GPU per guidance branch, the per-mode block cache, regional
compilation); a transformer copy they run a branch on counts towards the forwards.
"""
from __future__ import annotations

import hashlib
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..common import load_json, sha256_file, write_json
from ..contracts import BackendOutput, InferenceRequest
from ..toolkit.paths import artifacts_root, resolve_model
from ..flux3_captions import CACHE_SCRIPT, cached_caption, read_caption_cache, upsampler_model_path
from . import flux3_hooks
from .base import InferenceBackend

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
# Every top-level key a FLUX.3 config may have (configs/flux3/d0.json, what the toolkit adds and the keys of the
# FLUX.3 hooks). Any other key, e.g. a hook of another backend or a misspelt one, would be ignored: it is refused
# instead.
CONFIG_KEYS = frozenset({"config_id", "config_role", "toolkit", "backend", "model_path", "caption_cache",
                         "batch_size", "sampling_seed", "backend_kwargs", "sampling_params", *flux3_hooks.HOOK_KEYS})
SAMPLING_KEYS = ("num_inference_steps", "guidance_scale", "shift", "num_outputs_per_prompt", "output_type")
BACKEND_KWARGS = {"torch_dtype": "bfloat16", "vae_dtype": "float32"}
GPU_COUNTS = (2,)  # backend_kwargs.num_gpus, only with f3_branch_parallel (the toolkit schedules that many GPUs)
# Guidance on every step, as the pipeline's guider is created by default (ClassifierFreeGuidance).
GUIDER_DEFAULTS = {"enabled": True, "start": 0.0, "stop": 1.0, "guidance_rescale": 0.0,
                   "use_original_formulation": False}
# A fixed shift: no resolution-dependent shift, no terminal stretch, no alternative sigma spacing.
SCHEDULER_DEFAULTS = {"use_dynamic_shifting": False, "shift_terminal": None, "invert_sigmas": False,
                      "use_karras_sigmas": False, "use_exponential_sigmas": False, "use_beta_sigmas": False,
                      "stochastic_sampling": False}
SIGMA_TOLERANCE = 1e-5  # the scheduler computes in float32


def caption_sha256(caption: str) -> str:
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()


def loader_path(path: str | Path) -> Path:
    """The folder of the pipeline's component index: an absolute path, or one relative to this package."""
    path = Path(path)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def local_loader(loader: Path) -> Path:
    """The component index to load from. The package's index names the public models; when one of them is downloaded
    under EDITPACE_MODELS, a copy of the index that points there is written to the artifacts folder."""
    index = load_json(loader / "modular_model_index.json")
    found = False
    for entry in index.values():
        if isinstance(entry, list) and len(entry) == 3 and (name := entry[2].get("pretrained_model_name_or_path")):
            entry[2]["pretrained_model_name_or_path"] = resolve_model(name)
            found |= entry[2]["pretrained_model_name_or_path"] != name
    if not found:
        return loader
    target = artifacts_root() / "flux3" / "loader"
    write_json(target / "modular_model_index.json", index)
    return target


def caption_path(path: str | Path) -> Path:
    """The caption cache: an absolute path, or one relative to the artifacts folder (paths.artifacts_root)."""
    path = Path(path)
    return path if path.is_absolute() else artifacts_root() / path


def check_config_keys(config: dict[str, Any]) -> None:
    unknown = sorted(set(config) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"The FLUX.3 backend does not support the config keys {unknown}")


def check_captions_ready(config: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    """Every manifest entry has a cached caption written for its instruction, so a run cannot fail sample by sample."""
    loader = loader_path(config["model_path"])
    cache = read_caption_cache(caption_path(config["caption_cache"]), upsampler_model_path(loader))
    missing = []
    for entry in entries:
        try:
            cached_caption(cache, entry["sample_id"], entry["instruction"])
        except (KeyError, ValueError):
            missing.append(entry["sample_id"])
    if missing:
        raise ValueError(f"{len(missing)} of {len(entries)} samples have no cached caption for their instruction "
                         f"({missing[:5]}); run {CACHE_SCRIPT} for the split first")


def check_backend_kwargs(kwargs: dict[str, Any]) -> None:
    """The transformer and text encoder run in bfloat16, the VAE in float32; a second GPU is asked
    for as ``num_gpus: 2``."""
    extra = sorted(set(kwargs) - set(BACKEND_KWARGS) - {"num_gpus"})
    if extra:
        raise ValueError(f"Unsupported FLUX.3 backend kwargs: {extra}")
    for key, value in BACKEND_KWARGS.items():
        if kwargs.get(key) != value:
            raise ValueError(f"FLUX.3 needs {key} = {value!r}, received {kwargs.get(key)!r}")
    if "num_gpus" in kwargs:
        gpus = kwargs["num_gpus"]
        if not (isinstance(gpus, int) and not isinstance(gpus, bool) and gpus in GPU_COUNTS):
            raise ValueError(f"FLUX.3 num_gpus must be one of {GPU_COUNTS}, received {gpus!r}")


def check_sampling_params(params: dict[str, Any]) -> None:
    unknown = sorted(set(params) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"Unsupported FLUX.3 sampling parameters: {unknown}")
    missing = [key for key in SAMPLING_KEYS if key not in params]
    if missing:
        raise ValueError(f"FLUX.3 sampling parameters are missing {missing}")
    if params["num_outputs_per_prompt"] != 1:
        raise ValueError("The benchmark requires exactly one output per prompt")


def pipeline_call_kwargs(params: dict[str, Any], request: InferenceRequest, caption: str,
                         generator: Any) -> dict[str, Any]:
    """Arguments of one call of the no-upsampler pipeline; guidance and the schedule live on its components."""
    check_sampling_params(params)
    return {
        "prompt": caption,
        "image": request.input_image,
        "height": request.height,
        "width": request.width,
        "generator": generator,
        "num_inference_steps": params["num_inference_steps"],
        "output_type": params["output_type"],
    }


def check_call_inputs(kwargs: dict[str, Any], accepted: frozenset[str]) -> None:
    """A modular pipeline only warns about an input no block reads and then ignores it; here that is an error."""
    ignored = sorted(set(kwargs) - accepted)
    if ignored:
        raise ValueError(f"The FLUX.3 pipeline would ignore {ignored}")


def check_guider(config: dict[str, Any], guidance_scale: float) -> None:
    """The loaded guider must apply classifier-free guidance at ``guidance_scale`` on every step."""
    wrong = {key: config.get(key) for key, value in {**GUIDER_DEFAULTS, "guidance_scale": guidance_scale}.items()
             if config.get(key) != value}
    if wrong:
        raise ValueError(f"The pipeline's guider differs from guidance {guidance_scale} on every step: {wrong}")


def check_scheduler(config: dict[str, Any], shift: float) -> None:
    """The loaded scheduler must shift every sigma by the same constant ``shift``."""
    wrong = {key: config.get(key) for key, value in {**SCHEDULER_DEFAULTS, "shift": shift}.items()
             if config.get(key, SCHEDULER_DEFAULTS.get(key)) != value}
    if wrong:
        raise ValueError(f"The pipeline's scheduler is not the fixed-shift {shift} schedule: {wrong}")


def expected_sigmas(steps: int, shift: float) -> list[float]:
    """Sigmas of an n-step run: linspace(1, 1/n, n) shifted by ``shift``, then the final 0."""
    base = [1.0 - i * (1.0 - 1.0 / steps) / (steps - 1) for i in range(steps)] if steps > 1 else [1.0]
    return [shift * s / (1 + (shift - 1) * s) for s in base] + [0.0]


def check_sigmas(sigmas: list[float], steps: int, shift: float) -> None:
    """After a call, the scheduler must hold the schedule its step count and shift imply."""
    expected = expected_sigmas(steps, shift)
    if len(sigmas) != len(expected) or any(abs(a - b) > SIGMA_TOLERANCE for a, b in zip(sigmas, expected)):
        raise RuntimeError(f"The pipeline sampled another schedule than {steps} steps at shift {shift}")


def expected_forwards(params: dict[str, Any], hooks: Sequence[Any] = ()) -> int:
    """Two forwards per step with guidance (conditional and unconditional branch), one without; a guidance schedule
    runs the unconditional branch only on its steps."""
    steps = params["num_inference_steps"]
    expected = steps * (2 if params["guidance_scale"] > 1 else 1)
    for hook in hooks:
        count = getattr(hook, "expected_forwards", None)
        if count is not None:
            expected = count(steps)
    return expected


def check_forwards(params: dict[str, Any], forwards: int, hooks: Sequence[Any] = ()) -> None:
    expected = expected_forwards(params, hooks)
    if forwards != expected:
        raise RuntimeError(f"The pipeline ran {forwards} transformer forwards, the config implies {expected}")


class ForwardCounter:
    """Counts transformer calls (one per branch and step) with a forward pre-hook, on the
    pipeline's transformer and on any copy a hook runs a branch on.

    Replacing ``transformer.forward`` with a counting wrapper is not possible here: the FLUX.3 denoise step reads the
    signature of ``transformer.forward`` to decide which inputs (``img_ids``, the reference-image fields) to pass.
    """

    def __init__(self, transformer: Any, *copies: Any) -> None:
        self.count = 0
        self._lock = threading.Lock()  # a copy may be called from a worker thread
        self._handles = [module.register_forward_pre_hook(self._count) for module in (transformer, *copies)]

    def _count(self, module: Any, args: Any) -> None:
        with self._lock:
            self.count += 1

    def reset(self) -> None:
        self.count = 0

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


class Flux3DiffusersBackend(InferenceBackend):
    name = "diffusers_flux3"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._pipeline: Any | None = None
        self._counter: ForwardCounter | None = None
        self._captions: dict[str, dict[str, Any]] = {}
        self._accepted: frozenset[str] = frozenset()
        self._hooks: list[Any] = []

    @staticmethod
    def _load_pipeline(loader: Path) -> Any:
        """The FLUX.3 pipeline without its prompt-upsampler block, as the FLUX.3 README removes it."""
        import torch
        from diffusers import ModularPipeline

        blocks = ModularPipeline.from_pretrained(str(loader)).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        pipeline = blocks.init_pipeline(str(loader))
        pipeline.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
        pipeline.to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        return pipeline

    def initialize(self) -> dict[str, Any]:
        import torch

        check_config_keys(self.config)
        check_backend_kwargs(dict(self.config["backend_kwargs"]))
        params = self.config["sampling_params"]
        check_sampling_params(params)
        self._hooks = flux3_hooks.hooks_for(self.config)  # validates the hook settings before the weights load
        loader = loader_path(self.config["model_path"])
        upsampler = upsampler_model_path(loader)
        cache_dir = caption_path(self.config["caption_cache"])
        self._captions = read_caption_cache(cache_dir, upsampler)  # before the weights: a missing cache fails fast
        self._pipeline = self._load_pipeline(local_loader(loader))
        blocks = list(self._pipeline.blocks.sub_blocks)
        if "prompt_upsampler" in blocks:
            raise RuntimeError("The generation pipeline still runs the prompt_upsampler block")
        scheduler_config, guider_config = dict(self._pipeline.scheduler.config), dict(self._pipeline.guider.config)
        check_scheduler(scheduler_config, params["shift"])
        check_guider(guider_config, params["guidance_scale"])
        for hook in self._hooks:  # after the checks: a hook may replace the scheduler or the guider
            hook.setup(self._pipeline)
        self._accepted = frozenset(param.name for param in self._pipeline.blocks.inputs if param.name)
        self._counter = ForwardCounter(self._pipeline.transformer, *flux3_hooks.extra_transformers(self._hooks))
        torch.cuda.synchronize()
        return {
            "pipeline_class": type(self._pipeline).__name__,
            "diffusers_version": getattr(sys.modules.get("diffusers"), "__version__", None),
            **BACKEND_KWARGS,
            "loader": str(loader),
            "loader_index_sha256": sha256_file(loader / "modular_model_index.json"),
            "blocks": blocks,
            "scheduler_config": scheduler_config,
            "guider_config": guider_config,
            **{key: active.describe() if (active := self._hook(key)) is not None else None
               for key in flux3_hooks.HOOK_KEYS},
            "generator_device": "cpu",
            "prompt": "cached prompt-upsampler caption",
            "caption_cache": str(cache_dir),
            "caption_files": {path.name: sha256_file(path) for path in sorted(cache_dir.glob("*.jsonl"))},
            "cached_captions": len(self._captions),
            "upsampler_model_path": upsampler,
        }

    def _hook(self, key: str) -> Any:
        return next((hook for hook in self._hooks if hook.key == key), None)

    def check_resumed(self, records: list[dict[str, Any]]) -> None:
        """A resumed sample is kept only if it was generated from the caption the cache holds now."""
        for record in records:
            cached = self._captions.get(record["sample_id"])
            current = None if cached is None else caption_sha256(cached["caption"])
            if current is None or (record.get("backend_metrics") or {}).get("caption_sha256") != current:
                raise ValueError(f"The resumed sample {record['sample_id']} was not generated from its cached "
                                 "caption; rerun the configuration without --resume")

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._pipeline is None or self._counter is None:
            raise RuntimeError("FLUX.3 backend is not initialized")

        import torch

        params = self.config["sampling_params"]
        cached = cached_caption(self._captions, request.sample_id, request.instruction)
        generator = torch.Generator().manual_seed(request.seed)
        kwargs = pipeline_call_kwargs(params, request, cached["caption"], generator)
        check_call_inputs(kwargs, self._accepted)
        for hook in self._hooks:
            hook.reset()
        self._counter.reset()
        torch.cuda.reset_peak_memory_stats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        images = self._pipeline(**kwargs, output="images")
        end_event.record()
        torch.cuda.synchronize()
        if not isinstance(images, list) or len(images) != 1:
            raise RuntimeError(f"Expected one image from the pipeline, received {type(images).__name__}")
        check_forwards(params, self._counter.count, self._hooks)
        # with a solver these are its own sigmas: the same grid, sigma_0 = 1 - 1e-6 for UniPC (within the tolerance)
        check_sigmas([float(sigma) for sigma in self._pipeline.scheduler.sigmas], params["num_inference_steps"],
                     params["shift"])
        metrics = {
            "cuda_seconds": start_event.elapsed_time(end_event) / 1000.0,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            "transformer_forwards": self._counter.count,
            "caption_sha256": caption_sha256(cached["caption"]),  # pairing and resume compare it across configs
            "caption_tokens": cached["caption_tokens"],
            "upsampler_seconds": cached["upsampler_seconds"],  # measured once when the cache was built; not timed here
        }
        for hook in self._hooks:
            metrics.update(hook.sample_metrics(request) or {})
        return BackendOutput(image=images[0], metrics=metrics)

    def close(self) -> None:
        if self._counter is not None:
            self._counter.remove()
        self._pipeline = None
        self._counter = None
        self._captions = {}
        self._hooks = []
