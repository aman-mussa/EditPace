"""A 3-block Qwen-Image-2.1 transformer and the pipeline's denoising loop (diffusers 0.43), on the CPU.

Used by ``tests/test_qwen21_methods_diffusers.py``. Everything here needs
diffusers >= 0.43 (Qwen-Image-2.1); where it is missing ``QwenImage21Transformer2DModel`` is None and the tests
skip, unless ``QWEN21_REQUIRE_DIFFUSERS=1``, which makes the import fail instead.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

try:
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps
except ImportError:  # diffusers < 0.43 (imgedit) or no diffusers (Mac)
    if os.environ.get("QWEN21_REQUIRE_DIFFUSERS") == "1":
        raise
    QwenImage21Transformer2DModel = None

from editpace.backends.hooks import hooks_for  # noqa: E402

# 2.1's scheduler_config.json (~/models/Qwen-Image-2.1/scheduler)
EULER_CONFIG = {"base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 8192,
                "max_shift": 0.9, "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": 0.02,
                "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
                "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False}
D0 = json.loads((PACKAGE / "configs" / "qwen21" / "d0.json").read_text(encoding="utf-8"))


class FakePipeline:
    vae_scale_factor = 16
    config = SimpleNamespace(sample_sigmas=None)

    def __init__(self, transformer=None):
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(EULER_CONFIG)
        self.transformer = transformer


def pipeline_grid(scheduler, steps: int, seq_len: int, device: str = "cpu"):
    """What QwenImage21Pipeline.__call__ does: linspace sigmas, mu from the scheduler config, retrieve_timesteps."""
    sigmas = np.linspace(1.0, 1 / steps, steps)
    mu = calculate_shift(seq_len, scheduler.config.get("base_image_seq_len", 256),
                         scheduler.config.get("max_image_seq_len", 4096), scheduler.config.get("base_shift", 0.5),
                         scheduler.config.get("max_shift", 1.15))
    timesteps, _ = retrieve_timesteps(scheduler, steps, device, sigmas=sigmas, mu=mu)
    scheduler.set_begin_index(0)
    return timesteps


# ----------------------------------------------------------------------------------- a 3-block Qwen-Image-2.1
CTX, CH = 16, 8


def tiny_transformer(layers: int = 3, std: float = 0.2, slow_time: bool = False):
    """Random weights large enough for the blocks to matter.

    With random weights every sinusoid of the timestep embedding (up to 1000 sigma rad) reaches the modulation, so
    the block residuals change by about 100% from one step to the next and a step cache never fires. ``slow_time``
    keeps only the frequencies below 2 rad over the whole schedule, which makes the trajectory as smooth as a step
    cache expects of a trained model.
    """
    torch.manual_seed(0)
    model = QwenImage21Transformer2DModel(in_channels=CH, out_channels=CH, num_layers=layers, attention_head_dim=16,
                                          num_attention_heads=2, context_in_dim=CTX, axes_dims_rope=(4, 6, 6))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=std)
    if slow_time:
        weight = model.time_text_embed.timestep_embedder.linear_1.weight  # input: [cos(1000 sigma f), sin(...)]
        fast = (1000 * model.time_text_embed.time_proj.freqs > 2).nonzero().flatten()
        with torch.no_grad():
            weight[:, fast] = 0
            weight[:, weight.shape[1] // 2 + fast] = 0
    return model.eval()


class Case:
    """One edit: a condition image (``cond`` latent grid) and the target (rows x cols latent tokens).

    The vision-language sequence has three text slots, the condition image, one text slot and the target; each image
    slot stands for a 2x2 group of latent tokens, so both grids need even sides. ``text_mask`` marks the last text
    slot as right padding (``encoder_hidden_states_mask``), as the pipeline does for a padded prompt.
    """

    def __init__(self, rows: int = 2, cols: int = 2, cond: tuple[int, int] | None = None, text_mask: bool = False):
        cond_rows, cond_cols = cond or (rows, cols)
        self.rows, self.cols, self.n = rows, cols, rows * cols
        self.img_shapes = [[(1, cond_rows, cond_cols), (1, rows, cols)]]
        cond_slots, target_slots = cond_rows * cond_cols // 4, self.n // 4
        self.img_mask = torch.tensor([[False] * 3 + [True] * cond_slots + [False] + [True] * target_slots])
        self.text_len = 4 + cond_slots
        generator = torch.Generator().manual_seed(1)
        self.text = torch.randn(1, self.text_len, CTX, generator=generator)
        self.condition = torch.randn(1, cond_rows * cond_cols, CH, generator=generator)
        self.noise = torch.randn(1, self.n, CH, generator=generator)
        self.text_mask = None
        if text_mask:
            self.text_mask = torch.ones(1, self.text_len, dtype=torch.bool)
            self.text_mask[0, -1] = False

    def kwargs(self, latents, t, cache, mode) -> dict:
        """The keyword arguments QwenImage21Pipeline passes to the transformer at one step."""
        return dict(hidden_states=torch.cat([self.condition, latents], dim=1), timestep=t.expand(1) / 1000,
                    encoder_hidden_states=self.text, encoder_hidden_states_mask=self.text_mask,
                    img_shapes=self.img_shapes, img_mask=self.img_mask, attention_kwargs={}, kv_cache=cache,
                    kv_cache_mode=mode, return_dict=False)


def tiny_inputs():
    case = Case()
    return case.text, case.condition, case.noise


def denoise(pipeline, steps: int, use_kv_cache: bool = True, case: Case | None = None):
    """The denoising loop of QwenImage21Pipeline.__call__ (diffusers 0.43), without text encoder and VAE."""
    case = case or Case()
    latents = case.noise.clone()
    transformer, scheduler = pipeline.transformer, pipeline.scheduler
    timesteps = pipeline_grid(scheduler, steps, latents.shape[1])
    cache = QwenImage21KVCache(len(transformer.transformer_blocks)) if use_kv_cache else None
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            mode = ("extract" if i == 0 else "cached") if use_kv_cache else None
            with transformer.cache_context("cond"):
                out = transformer(**case.kwargs(latents, t, cache, mode))[0]
            latents = scheduler.step(out[:, -latents.shape[1]:], t, latents, return_dict=False)[0]
    return latents


def install(config: dict, transformer):
    pipeline = FakePipeline(transformer)
    hooks = hooks_for({**D0, **config})
    for hook in hooks:
        hook.setup(pipeline)
    return pipeline, hooks
