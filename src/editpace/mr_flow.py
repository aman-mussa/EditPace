"""MrFlow: multi-resolution staged sampling (arXiv 2607.01642) on Qwen-Image-Edit-2511.

Official code: github.com/Xingyu-Zheng/MrFlow @ 108837b (``qwen_image_mrflow.py``,
``mrflow_utils.py``; Real-ESRGAN = submodule ai-forever/Real-ESRGAN @ 362a031). The
official scripts are text-to-image (QwenImagePipeline + QwenImageImg2ImgPipeline); this
module ports the same four stages to the instruction-edit pipeline:

1. low-resolution sampling: the stock pipeline at (W/2, H/2) with ``low_res_steps`` and the
   pipeline's own (resolution-shifted) schedule, true CFG, the request's generator;
2. pixel-space super-resolution of the decoded low-res image with Real-ESRGAN x2
   (the official ``RealESRGAN.predict``: 192 px patches, 24 px overlap, 15 px reflect pad, fp16);
3. VAE re-encode + low-strength noise z = (1 - s) E(x_SR) + s eps with eps from a
   generator seeded ``seed + 1`` and the scheduler's ``scale_noise`` (as the official
   img2img refiner with strength 1.0);
4. high-resolution refinement from s to 0 on the official direct-sigma schedule
   ``linspace(s, 0, K_H + 1)`` (no resolution shift), true CFG.

The prompt (Qwen2.5-VL over the 384^2 condition image) is encoded once and reused by
both stages, as the official script does.

What is new for editing is the reference image. Qwen-Image-Edit concatenates the
reference latent tokens to the target tokens and gives both grids centred RoPE
positions, so a half-size target next to the full-size (1024^2-area) reference would
see the reference at twice its own scale. ``low_res_reference``:

* ``matched`` (default): the reference is VAE-encoded at exactly the low-res target size
  in stage 1, so target and reference grids coincide (the edit task is simply solved at
  half resolution; 1/4 of both token groups);
* ``full``: stage 1 keeps the D0 reference (the stock pipeline's behaviour whenever the
  requested output size differs from the reference size).

Stage 4 always uses the D0 reference (full size, aligned with the full-size target).

How it plugs in: the backend calls ``pipeline(...)`` once per sample. The hook swaps the
pipeline instance's class for a subclass whose ``__call__`` runs the stages by calling the
original ``__call__`` twice; nothing in the backend, runner, transformer or scheduler code
changes. With ``enabled: false`` the subclass encodes the prompt once and calls the
original ``__call__`` with those embeddings at full resolution and 40 steps, which must
reproduce D0 byte for byte (the passthrough check).
"""
from __future__ import annotations

import contextlib
import importlib
import sys
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .toolkit.paths import resolve_file
from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, get, number, on, settings_fields

SR_METHODS = ("realesrgan", "bicubic")
REFERENCE_MODES = ("matched", "full")
OFFICIAL_COMMIT = "108837b95e93fc1f69a69413109ba505dac0f9ab"
REALESRGAN_COMMIT = "362a0316878f41dbdfbb23657b450c3353de5acf"


@dataclass(frozen=True)
class MrFlowConfig:
    enabled: bool = True
    low_res_steps: int = 12  # K_L (official 12plus1 / 20plus1)
    refine_steps: int = 1  # K_H
    refine_sigma: float = 0.12  # direct sigma of the HR refinement (official 0.12)
    upscale: int = 2  # per side
    super_resolution: str = "realesrgan"
    sr_weights: str = "Real-ESRGAN/RealESRGAN_x2.pth"
    sr_code: str = "Real-ESRGAN-ai-forever-362a031"
    low_res_reference: str = "matched"
    refine_seed_offset: int = 1  # official: refine generator seeded seed + 1
    save_stages: bool = False  # write the low-res and SR images next to the sample (adds I/O to the timing)

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "MrFlowConfig":
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unsupported mr_flow keys: {unknown}")
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        if not self.enabled:
            return
        for name in ("low_res_steps", "refine_steps", "upscale"):
            value = getattr(self, name)
            if int(value) != value or value < 1:
                raise ValueError(f"mr_flow.{name} must be a positive integer")
        if self.upscale < 2:
            raise ValueError("mr_flow.upscale must be >= 2")
        if not 0.0 < float(self.refine_sigma) < 1.0:
            raise ValueError("mr_flow.refine_sigma must be in (0, 1)")
        if self.super_resolution not in SR_METHODS:
            raise ValueError(f"mr_flow.super_resolution must be one of {SR_METHODS}")
        if self.super_resolution == "realesrgan" and self.upscale != 2:
            raise ValueError("mr_flow: the Real-ESRGAN weights are x2; use upscale 2")
        if self.low_res_reference not in REFERENCE_MODES:
            raise ValueError(f"mr_flow.low_res_reference must be one of {REFERENCE_MODES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def low_res_size(width: int, height: int, upscale: int) -> tuple[int, int]:
    """Official ComfyUI preset: round(target / factor / 16) * 16 per side (>= 16)."""
    def side(value: int) -> int:
        return max(16, int(round(value / upscale / 16.0)) * 16)

    return side(width), side(height)


def direct_sigma_nodes(first_sigma: float, steps: int) -> Any:
    """Official ``examples/direct_sigma_refine.py``: linspace(sigma, 0, steps + 1) in fp32."""
    import torch

    if steps < 1:
        raise ValueError("steps must be >= 1")
    return torch.linspace(float(first_sigma), 0.0, steps + 1, dtype=torch.float32)


@contextlib.contextmanager
def direct_sigma_schedule(scheduler: Any, first_sigma: float, steps: int, device: Any) -> Iterator[None]:
    """Official ``force_direct_sigma_set_timesteps``: any set_timesteps call yields the direct schedule."""
    original = scheduler.set_timesteps
    shadowed = "set_timesteps" in vars(scheduler)  # already an instance attribute (e.g. another wrapper)
    force_device = device

    def set_timesteps(self: Any, sigmas: Any = None, device: Any = None, **kwargs: Any) -> None:
        _ = sigmas, kwargs
        nodes = direct_sigma_nodes(first_sigma, steps).to(device or force_device)
        self.num_inference_steps = steps
        self.timesteps = nodes[:-1] * self.config.num_train_timesteps
        self.sigmas = nodes
        self._step_index = None
        self._begin_index = None
        if hasattr(self, "set_begin_index"):
            self.set_begin_index(0)

    scheduler.set_timesteps = types.MethodType(set_timesteps, scheduler)
    try:
        yield
    finally:
        if shadowed:
            scheduler.set_timesteps = original
        else:  # drop the instance attribute so the class method is found again
            del scheduler.set_timesteps


@contextlib.contextmanager
def vae_reference_size(module: Any, width: int, height: int) -> Iterator[None]:
    """Make the edit pipeline VAE-encode the reference at exactly (width, height).

    QwenImageEditPlusPipeline sizes the VAE reference with
    ``calculate_dimensions(VAE_IMAGE_SIZE, ratio)`` (1024^2 area, multiples of 32); the
    condition image for the text encoder uses ``CONDITION_IMAGE_SIZE`` and is left alone.
    """
    original = module.calculate_dimensions
    vae_area = module.VAE_IMAGE_SIZE

    def calculate_dimensions(target_area: float, ratio: float) -> tuple[int, int]:
        if target_area == vae_area:
            return width, height
        return original(target_area, ratio)

    module.calculate_dimensions = calculate_dimensions
    try:
        yield
    finally:
        module.calculate_dimensions = original


class RealESRGANx2:
    """The official ``RealESRGAN`` class (ai-forever @ 362a031) without its import-time extras.

    ``RealESRGAN/model.py`` imports ``cached_download``, which huggingface_hub >= 0.26 no
    longer has, so the package cannot be imported in the inference env. The network
    (``rrdbnet_arch.RRDBNet``) and the patch helpers (``utils``) are loaded from the same
    source files; ``predict`` is the official method line for line.
    """

    def __init__(self, code_dir: str, weights: str, device: Any) -> None:
        import torch

        package = _load_realesrgan_package(Path(code_dir))
        self._utils = package.utils
        self.device = device
        self.scale = 2
        self.model = package.rrdbnet_arch.RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                                                  num_grow_ch=32, scale=2)
        loadnet = torch.load(weights, map_location="cpu", weights_only=True)
        if "params" in loadnet:
            self.model.load_state_dict(loadnet["params"], strict=True)
        elif "params_ema" in loadnet:
            self.model.load_state_dict(loadnet["params_ema"], strict=True)
        else:
            self.model.load_state_dict(loadnet, strict=True)
        self.model.eval()
        self.model.to(device)

    def predict(self, lr_image: Any, batch_size: int = 4, patches_size: int = 192, padding: int = 24,
                pad_size: int = 15) -> Any:
        import numpy as np
        import torch
        from PIL import Image

        u = self._utils
        scale, device = self.scale, self.device
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"):
            lr = np.array(lr_image)
            lr = u.pad_reflect(lr, pad_size)
            patches, p_shape = u.split_image_into_overlapping_patches(lr, patch_size=patches_size,
                                                                      padding_size=padding)
            img = torch.FloatTensor(patches / 255).permute((0, 3, 1, 2)).to(device).detach()
            with torch.no_grad():
                res = self.model(img[0:batch_size])
                for i in range(batch_size, img.shape[0], batch_size):
                    res = torch.cat((res, self.model(img[i:i + batch_size])), 0)
            sr_image = res.permute((0, 2, 3, 1)).clamp_(0, 1).cpu()
        np_sr = sr_image.numpy()
        padded_scaled = tuple(np.multiply(p_shape[0:2], scale)) + (3,)
        scaled_shape = tuple(np.multiply(lr.shape[0:2], scale)) + (3,)
        np_sr = u.stich_together(np_sr, padded_image_shape=padded_scaled, target_shape=scaled_shape,
                                 padding_size=padding * scale)
        sr = (np_sr * 255).astype(np.uint8)
        sr = u.unpad_image(sr, pad_size * scale)
        return Image.fromarray(sr)


def _load_realesrgan_package(code_dir: Path) -> Any:
    """Import RealESRGAN.{arch_utils, rrdbnet_arch, utils} from ``code_dir`` without its __init__."""
    name = "_mrflow_realesrgan"
    source = code_dir / "RealESRGAN"
    if not (source / "rrdbnet_arch.py").exists():
        raise FileNotFoundError(f"Real-ESRGAN source not found under {source}")
    package = sys.modules.get(name)
    if package is None:
        package = types.ModuleType(name)
        package.__path__ = [str(source)]  # a package whose __init__ is never executed
        sys.modules[name] = package
    for sub in ("arch_utils", "rrdbnet_arch", "utils"):
        setattr(package, sub, importlib.import_module(f"{name}.{sub}"))
    return package


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class MrFlowSampler:
    """Runs the stages for one ``pipeline(...)`` call. ``base_call`` is the original __call__."""

    def __init__(self, config: MrFlowConfig, sr_factory: Callable[[Any], Any] | None = None,
                 clock: Callable[[], float] = time.perf_counter, sync: Callable[[], None] = _sync) -> None:
        self.config = config
        self._sr_factory = sr_factory
        self._sr: Any | None = None
        self._clock = clock
        self._sync = sync
        self.reset()

    def reset(self) -> None:
        self.record: dict[str, Any] = {}
        self.stage_images: dict[str, Any] = {}

    # -- helpers on the pipeline -------------------------------------------------------
    @staticmethod
    def pipeline_module(base: type) -> Any:
        """The Diffusers module whose globals __call__ reads (calculate_dimensions, VAE_IMAGE_SIZE, ...)."""
        return sys.modules[base.__module__]

    def encode_once(self, pipeline: Any, base: type, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Encode prompt and negative prompt exactly as __call__ does, and pass the embeddings in."""
        import torch

        module = self.pipeline_module(base)
        images = kwargs["image"] if isinstance(kwargs["image"], list) else [kwargs["image"]]
        condition = []
        for img in images:
            w, h = img.size
            cw, ch = module.calculate_dimensions(module.CONDITION_IMAGE_SIZE, w / h)
            condition.append(pipeline.image_processor.resize(img, ch, cw))
        device = pipeline._execution_device
        common = {"image": condition, "device": device, "num_images_per_prompt": 1,
                  "max_sequence_length": kwargs.get("max_sequence_length", 512)}
        out = dict(kwargs)

        def encode(prompt: Any) -> tuple[Any, Any]:
            embeds, mask = pipeline.encode_prompt(prompt=prompt, **common)
            if mask is None:  # batch 1 has no padding; an all-ones mask is turned back into None inside __call__
                mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
            return embeds, mask

        out["prompt_embeds"], out["prompt_embeds_mask"] = encode(kwargs["prompt"])
        out["prompt"] = None
        negative = kwargs.get("negative_prompt")
        if float(kwargs.get("true_cfg_scale", 4.0)) > 1 and negative is not None:
            out["negative_prompt_embeds"], out["negative_prompt_embeds_mask"] = encode(negative)
            out["negative_prompt"] = None
        return out

    def super_resolve(self, low: Any, device: Any) -> Any:
        from PIL import Image

        if self.config.super_resolution == "bicubic":
            return low.resize((low.width * self.config.upscale, low.height * self.config.upscale), Image.BICUBIC)
        if self._sr is None:
            factory = self._sr_factory or (lambda dev: RealESRGANx2(resolve_file(self.config.sr_code), resolve_file(self.config.sr_weights), dev))
            self._sr = factory(device)
        return self._sr.predict(low)

    def noised_latents(self, pipeline: Any, image: Any, width: int, height: int, generator: Any) -> Any:
        """Official img2img refiner with strength 1.0: encode (argmax), transpose, randn, scale_noise, pack."""
        from diffusers.utils.torch_utils import randn_tensor

        device = pipeline._execution_device
        dtype = pipeline.text_encoder.dtype
        channels = pipeline.transformer.config.in_channels // 4
        h = 2 * (int(height) // (pipeline.vae_scale_factor * 2))
        w = 2 * (int(width) // (pipeline.vae_scale_factor * 2))
        pixels = pipeline.image_processor.preprocess(image, height=height, width=width)
        pixels = pixels.unsqueeze(2).to(device=device, dtype=dtype)
        latents = pipeline._encode_vae_image(image=pixels, generator=generator).transpose(1, 2)
        noise = randn_tensor((1, 1, channels, h, w), generator=generator, device=device, dtype=dtype)
        scheduler = pipeline.scheduler
        latents = scheduler.scale_noise(latents, scheduler.timesteps[:1], noise)
        return pipeline._pack_latents(latents, 1, channels, h, w)

    # -- the staged call ---------------------------------------------------------------
    def __call__(self, pipeline: Any, base: type, kwargs: dict[str, Any]) -> Any:
        import torch

        call = base.__call__
        self.reset()
        cfg = self.config
        clock, sync = self._clock, self._sync
        sync()
        t0 = clock()
        staged = self.encode_once(pipeline, base, kwargs)
        sync()
        t_encode = clock()
        if not cfg.enabled:
            out = call(pipeline, **staged)
            self.record = {"enabled": False, "prompt_encode_s": t_encode - t0}
            return out

        width, height = int(kwargs["width"]), int(kwargs["height"])
        low_w, low_h = low_res_size(width, height, cfg.upscale)
        generator = kwargs["generator"]
        device = pipeline._execution_device
        module = self.pipeline_module(base)

        # Stage 1: low-resolution sampling with the pipeline's own schedule.
        low_kwargs = {**staged, "width": low_w, "height": low_h, "num_inference_steps": cfg.low_res_steps,
                      "output_type": "pil"}
        reference = (vae_reference_size(module, low_w, low_h) if cfg.low_res_reference == "matched"
                     else contextlib.nullcontext())
        with reference:
            low = call(pipeline, **low_kwargs).images[0]
        sync()
        t_low = clock()

        # Stage 2: pixel-space super-resolution.
        sr = self.super_resolve(low, device)
        if sr.size != (width, height):
            sr = sr.resize((width, height))
        sync()
        t_sr = clock()

        # Stages 3-4: re-encode, inject low-strength noise, refine on the direct-sigma schedule.
        seed = int(generator.initial_seed())
        refine_gen = torch.Generator(device=generator.device).manual_seed(seed + cfg.refine_seed_offset)
        with direct_sigma_schedule(pipeline.scheduler, cfg.refine_sigma, cfg.refine_steps, device):
            pipeline.scheduler.set_timesteps(device=device)  # patched: the direct schedule, begin index 0
            latents = self.noised_latents(pipeline, sr, width, height, refine_gen)
            sync()
            t_noise = clock()
            out = call(pipeline, **{**staged, "latents": latents, "num_inference_steps": cfg.refine_steps,
                                    "generator": refine_gen})
        sync()
        t_end = clock()

        patch = pipeline.vae_scale_factor * 2
        ref = kwargs["image"][-1] if isinstance(kwargs["image"], list) else kwargs["image"]
        ref_w, ref_h = (low_w, low_h) if cfg.low_res_reference == "matched" else module.calculate_dimensions(
            module.VAE_IMAGE_SIZE, ref.size[0] / ref.size[1])
        self.record = {
            "enabled": True,
            "low_res_size": [low_w, low_h],
            "target_size": [width, height],
            "low_res_target_tokens": (low_w // patch) * (low_h // patch),
            "low_res_reference_tokens": (ref_w // patch) * (ref_h // patch),
            "high_res_tokens": (width // patch) * (height // patch),
            "low_res_steps": cfg.low_res_steps,
            "refine_steps": cfg.refine_steps,
            "refine_sigma": cfg.refine_sigma,
            "refine_seed": seed + cfg.refine_seed_offset,
            "forwards": {"low_res": cfg.low_res_steps * 2, "high_res": cfg.refine_steps * 2},
            "seconds": {"prompt_encode": t_encode - t0, "low_res_stage": t_low - t_encode,
                        "super_resolution": t_sr - t_low, "encode_and_noise": t_noise - t_sr,
                        "high_res_stage": t_end - t_noise, "total": t_end - t0},
        }
        if cfg.save_stages:
            self.stage_images = {"low": low, "sr": sr}
        return out


def install(pipeline: Any, sampler: MrFlowSampler) -> type:
    """Swap ``pipeline``'s class for a subclass whose __call__ runs ``sampler``; returns the original class."""
    base = type(pipeline)
    if getattr(base, "_mr_flow_base", None) is not None:
        raise RuntimeError("MrFlow is already installed on this pipeline")

    def __call__(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args:
            raise RuntimeError("MrFlow expects keyword arguments only")
        return sampler(self, base, kwargs)

    pipeline.__class__ = type(base.__name__, (base,), {"__call__": __call__, "_mr_flow_base": base,
                                                       "__module__": base.__module__})
    return base


def _fewer_steps(config: dict[str, Any], ctx: Any) -> bool:
    """MrFlow samples low_res_steps at low resolution plus refine_steps at full resolution: fewer than D0's steps."""
    raw = get(config, "mr_flow")
    if not (on(raw) and isinstance(raw, dict)):
        return False
    defaults = MrFlowConfig()
    evaluations = (number(raw.get("low_res_steps"), defaults.low_res_steps)
                   + number(raw.get("refine_steps"), defaults.refine_steps))
    return evaluations < ctx.steps(ctx.d0)


@register_hook
class MrFlowBackendHook(DiffusersHook):
    """MrFlow staged low-to-high-resolution sampling."""

    key = "mr_flow"
    models = QWEN  # wraps QwenImageEditPlusPipeline.__call__
    fields = settings_fields(MrFlowConfig)
    tags = (Tag("steps", "mr_flow: low-res + refine steps < D0's steps", test=_fewer_steps),
            Tag("token", "mr_flow (low-resolution stage)"))
    order = 60
    group = FORWARD  # owns the sampling loop; exclusive with every transformer-forward controller

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.settings = MrFlowConfig.from_config(config[self.key])
        if self.settings.enabled and int(config["batch_size"]) != 1:
            raise ValueError("mr_flow supports batch_size 1 only")
        self.sampler = MrFlowSampler(self.settings)

    def setup(self, pipeline: Any) -> None:
        install(pipeline, self.sampler)

    def describe(self) -> Any:
        return self.settings.to_dict()

    def reset(self) -> None:
        self.sampler.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        record = dict(self.sampler.record)
        if self.sampler.stage_images:
            folder = Path(request.input_path).parent
            for name, image in self.sampler.stage_images.items():
                path = folder / f"mr_flow_{name}.png"
                image.save(path)
                record[f"{name}_path"] = str(path)
        return {self.key: record}
