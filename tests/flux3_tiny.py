"""A tiny FLUX.3 transformer and the modular pipeline's denoising loop (diffusers 0.43), on the CPU.

``denoise`` decides, as the text-encoder step does before the loop, whether the negative prompt is encoded (the
pipeline's ``requires_unconditional_embeds``, which asks the guider), sets the timesteps as
``Flux3SetTimestepsStep`` does and then runs the sub-blocks of diffusers' own ``Flux3DenoiseStep``
(``Flux3LoopDenoiser``, ``Flux3LoopAfterDenoiser``) step by step, as its ``loop_step`` does, with the guider and the
scheduler the FLUX.3 pipeline creates by default. The loop is the components' ``_blocks``, where the real pipeline
keeps its block tree, so a hook that replaces a loop block is exercised the same way. A hook therefore sees the calls of a real run: per step ``guider.set_state``, one transformer
call per guidance batch (conditional first, then the negative branch while guidance is on), the guider's combination
and ``scheduler.step``. The negative prompt is shorter than the prompt, as the empty prompt is in a real run.

Everything here needs diffusers >= 0.43 (FLUX.3); where it is missing ``Flux3Transformer2DModel`` is None and the
tests skip, unless ``FLUX3_REQUIRE_DIFFUSERS=1``, which makes the import fail instead.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

try:
    import numpy as np
    import torch
    from diffusers import ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel
    from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids, retrieve_timesteps
    from diffusers.modular_pipelines.flux3.denoise import Flux3DenoiseStep, Flux3LoopAfterDenoiser, Flux3LoopDenoiser
    from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3ModularPipeline
    from diffusers.modular_pipelines.modular_pipeline import BlockState
except ImportError:  # diffusers < 0.43 (imgedit) or no diffusers (Mac)
    if os.environ.get("FLUX3_REQUIRE_DIFFUSERS") == "1":
        raise
    Flux3Transformer2DModel = None

from editpace.backends import flux3_hooks  # noqa: E402

D0 = json.loads((PACKAGE / "configs" / "flux3" / "d0.json").read_text(encoding="utf-8"))
SHIFT = 6.93  # Flux3SetTimestepsStep's scheduler config
CFG = 3.5  # Flux3LoopDenoiser's guider config
CH, CTX = 8, 16


class Components:
    """What the loop blocks read from the pipeline, and ``update_components`` (a hook swaps the scheduler or guider)."""

    def __init__(self, transformer=None) -> None:
        self.transformer = transformer
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=SHIFT)
        self.guider = ClassifierFreeGuidance(guidance_scale=CFG)
        self._blocks = Flux3DenoiseStep()  # the pipeline's block tree (here only the denoising loop)

    def update_components(self, **components) -> None:
        for name, component in components.items():
            setattr(self, name, component)


def tiny_transformer(single_layers: int = 3, std: float = 0.2):
    """Two per-mode blocks per mode, ``single_layers`` joint blocks; random weights large enough to matter."""
    torch.manual_seed(0)
    model = Flux3Transformer2DModel(in_channels=CH, cond_in_channels=CH, num_layers=2, num_single_layers=single_layers,
                                    attention_head_dim=16, num_attention_heads=2, joint_attention_dim=CTX,
                                    timestep_channels=32, axes_dims_rope=(4, 4, 4, 4))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=std)
    return model.eval()


def text_ids(length: int):
    """``Flux3TextRoPEInputsStep._prepare_text_ids``: text advances along the l axis."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length)).float()


class Case:
    """One edit: a rows x cols target, a reference image on the same grid, a prompt and a shorter negative prompt."""

    def __init__(self, rows: int = 4, cols: int = 4, text: int = 5, negative: int = 3) -> None:
        generator = torch.Generator().manual_seed(1)
        self.noise = torch.randn(1, rows * cols, CH, generator=generator)
        self.fields = {
            "prompt_embeds": torch.randn(1, text, CTX, generator=generator),
            "negative_prompt_embeds": torch.randn(1, negative, CTX, generator=generator),
            "txt_ids": text_ids(text),
            "negative_txt_ids": text_ids(negative),
            "img_ids": _prepare_image_ids(rows, cols, 0.5),
            "image_cond_hidden_states": torch.randn(1, rows * cols, CH, generator=generator),
            "image_cond_ids": _prepare_image_ids(rows, cols, 0.5, l_coord=-1),
        }


def set_timesteps(scheduler, steps: int, device: str = "cpu"):
    """``Flux3SetTimestepsStep``: linspace sigmas, the scheduler shifts them, the loop starts at index 0."""
    timesteps, steps = retrieve_timesteps(scheduler, steps, device, sigmas=np.linspace(1.0, 1 / steps, steps))
    scheduler.set_begin_index(0)
    return timesteps, steps


def requires_unconditional_embeds(components: Components) -> bool:
    """``Flux3ModularPipeline.requires_unconditional_embeds``: the text-encoder step asks it before the loop."""
    return Flux3ModularPipeline.requires_unconditional_embeds.fget(components)


def denoise(components: Components, steps: int, case: Case | None = None):
    """The text encoder's negative-prompt decision, then ``Flux3DenoiseLoopWrapper`` over diffusers' own
    ``Flux3LoopDenoiser`` and ``Flux3LoopAfterDenoiser``."""
    case = case or Case()
    fields = dict(case.fields)
    if not requires_unconditional_embeds(components):  # Flux3TextEncoderStep leaves the negative prompt out
        fields["negative_prompt_embeds"] = fields["negative_txt_ids"] = None
    timesteps, steps = set_timesteps(components.scheduler, steps)
    state = BlockState(latents=case.noise.clone(), denoiser_input_fields=fields,
                       num_inference_steps=steps, timesteps=timesteps)
    blocks = list(components._blocks.sub_blocks.values())
    denoiser, after = blocks  # Flux3DenoiseStep's loop (a hook may have replaced the denoiser by a subclass)
    assert isinstance(denoiser, Flux3LoopDenoiser) and isinstance(after, Flux3LoopAfterDenoiser)
    for i, t in enumerate(timesteps):
        for block in blocks:  # Flux3DenoiseLoopWrapper.loop_step
            components, state = block(components, state, i, t)
    return state.latents


def config(steps: int, **hook) -> dict:
    out = json.loads(json.dumps(D0))
    out["sampling_params"]["num_inference_steps"] = steps
    return {**out, **hook}


def install(steps: int, transformer=None, **hook):
    """Components with the hooks of ``config(steps, **hook)`` set up, as the backend sets them up."""
    components = Components(transformer)
    hooks = flux3_hooks.hooks_for(config(steps, **hook))
    for item in hooks:
        item.setup(components)
        item.reset()
    return components, hooks


class CallCounter:
    """Transformer calls per step and branch (a forward pre-hook, as the backend counts them)."""

    def __init__(self, components: Components) -> None:
        self.calls: list[tuple[int, bool]] = []
        components.transformer.register_forward_pre_hook(
            lambda module, args: self.calls.append((components.guider._step, components.guider.is_conditional)))
