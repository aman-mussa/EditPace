"""FreezePlan (arXiv 2610.34177) for Qwen-Image-Edit-2511 with true CFG, on Diffusers.

FreezePlan splits a speed-up budget between region freezing and step caching:

* the first ``decision_step`` (tau) steps run dense; for every target token the
  distance ``||x0_hat - ref||`` between the one-step estimate and the reference
  latent is averaged over them, tokens above ``median + mad_scale * MAD`` become
  active and the active set is dilated by ``dilate`` tokens; if the median
  distance exceeds ``fallback_median`` (a global edit) nothing is frozen;
* frozen tokens get the velocity ``(x - c) / sigma`` towards the anchor
  ``c = x0_hat(sigma_{tau-1})`` (Prop. 1: they land exactly on ``c`` at sigma=0),
  their per-layer K/V from step tau-1 are appended to every later attention;
* one forced full step at ``refresh_step`` renews the anchors and the K/V;
* active tokens use DBCache F1B0 with first-order TaylorSeer (cache-dit semantics).

Qwen-Image-Edit-2511 differs from the paper's Qwen-Image-2.1 in two ways that
this module has to handle:

1. True CFG = 4: every step runs a cond and an uncond forward, combined as
   ``u + w (c - u)`` and rescaled per token to ``||c||``. Frozen tokens return the
   same velocity in both branches, so the combination is that velocity exactly
   (rescale factor 1). Each branch keeps its own frozen K/V and its own cache state
   (cache-dit ``enable_separate_cfg`` with ``cfg_diff_compute_separate``).
2. No native prefix KV cache: text and reference-image tokens are recomputed every
   step and attend to the target tokens. ``context="live"`` keeps that (exact 2511
   semantics apart from the frozen target tokens); ``context="cached"`` also freezes
   the text and reference K/V at the decision / refresh step, which emulates the
   prefix cache Qwen-Image-2.1 has natively (an extra approximation on 2511).

The controller wraps ``transformer.forward`` like :mod:`cfg_schedule` and runs its
own copy of the transformer forward so that it can drop frozen tokens (keeping the
RoPE frequencies of the remaining tokens), capture / append K/V and skip blocks.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, section, settings_fields

CONTEXT_MODES = ("live", "cached")
ANCHORS = ("x0", "reference")
_ZERO_VELOCITY = 1e-6


# --------------------------------------------------------------------------- settings
def _check_keys(raw: dict[str, Any], allowed: set[str], name: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")


def _int(raw: dict[str, Any], key: str, default: int, minimum: int) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class CacheSettings:
    """DBCache Fn/B0 with an order-n TaylorSeer calibrator, cache-dit semantics."""

    threshold: float
    warmup_steps: int = 4
    max_cached_steps: int = -1
    max_continuous_cached_steps: int = -1
    taylor_order: int = 1
    fn_blocks: int = 1

    FIELDS = ("threshold", "warmup_steps", "max_cached_steps", "max_continuous_cached_steps", "taylor_order", "fn_blocks")

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "CacheSettings":
        _check_keys(raw, set(cls.FIELDS), "freeze_plan.cache")
        threshold = raw.get("threshold")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ValueError("freeze_plan.cache.threshold is required and must be a number")
        return cls(
            threshold=float(threshold),
            warmup_steps=_int(raw, "warmup_steps", 4, 0),
            max_cached_steps=_int(raw, "max_cached_steps", -1, -1),
            max_continuous_cached_steps=_int(raw, "max_continuous_cached_steps", -1, -1),
            taylor_order=_int(raw, "taylor_order", 1, 0),
            fn_blocks=_int(raw, "fn_blocks", 1, 1),
        )

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.FIELDS}


@dataclass(frozen=True)
class FreezePlanSettings:
    freeze: bool = True
    decision_step: int = 4
    refresh_step: int | None = 21
    mad_scale: float = 2.0
    dilate: int = 1
    fallback_median: float | None = 0.5
    anchor: str = "x0"
    context: str = "live"
    cache: CacheSettings | None = None
    save_maps: bool = False

    FIELDS = ("freeze", "decision_step", "refresh_step", "mad_scale", "dilate", "fallback_median",
              "anchor", "context", "cache", "save_maps")

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "FreezePlanSettings":
        _check_keys(raw, set(cls.FIELDS), "freeze_plan")
        freeze = raw.get("freeze", True)
        save_maps = raw.get("save_maps", False)
        if not isinstance(freeze, bool) or not isinstance(save_maps, bool):
            raise ValueError("freeze_plan.freeze and save_maps must be boolean")
        decision = _int(raw, "decision_step", 4, 1)
        if decision >= num_steps:
            raise ValueError(f"decision_step must be < num_inference_steps ({num_steps})")
        refresh = raw.get("refresh_step", 21)
        if refresh is not None:
            if not isinstance(refresh, int) or isinstance(refresh, bool) or not decision <= refresh < num_steps:
                raise ValueError(f"refresh_step must be null or an integer in [decision_step, {num_steps})")
        mad_scale = raw.get("mad_scale", 2.0)
        if not isinstance(mad_scale, (int, float)) or isinstance(mad_scale, bool) or mad_scale < 0:
            raise ValueError("mad_scale must be a number >= 0")
        fallback = raw.get("fallback_median", 0.5)
        if fallback is not None and (not isinstance(fallback, (int, float)) or isinstance(fallback, bool) or fallback <= 0):
            raise ValueError("fallback_median must be null or a positive number")
        anchor = raw.get("anchor", "x0")
        context = raw.get("context", "live")
        if anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {ANCHORS}")
        if context not in CONTEXT_MODES:
            raise ValueError(f"context must be one of {CONTEXT_MODES}")
        cache = raw.get("cache")
        return cls(
            freeze=freeze,
            decision_step=decision,
            refresh_step=refresh,
            mad_scale=float(mad_scale),
            dilate=_int(raw, "dilate", 1, 0),
            fallback_median=None if fallback is None else float(fallback),
            anchor=anchor,
            context=context,
            cache=None if cache is None else CacheSettings.from_config(cache),
            save_maps=save_maps,
        )

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.FIELDS}
        out["cache"] = None if self.cache is None else self.cache.to_dict()
        return out


# --------------------------------------------------------------------------- pure math
def guided_velocity(cond: Any, uncond: Any, scale: float) -> Any:
    """QwenImageEditPlusPipeline's true-CFG combination with per-token norm rescale."""
    import torch

    comb = uncond + scale * (cond - uncond)
    return comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))


def frozen_velocity(x: Any, anchor: Any, sigma: float) -> Any:
    """Velocity that moves ``x`` straight to ``anchor`` under Euler steps (Prop. 1), in float32.

    A token already sitting on its anchor would make the pipeline's per-token CFG
    rescale divide 0 by 0, so its velocity is set to a negligible constant instead.
    """
    import torch

    velocity = (x.float() - anchor) / sigma
    at_anchor = velocity.abs().amax(dim=-1, keepdim=True) == 0
    return torch.where(at_anchor, torch.full_like(velocity, _ZERO_VELOCITY), velocity)


def select_active(distance: Any, rows: int, cols: int, mad_scale: float, dilate: int,
                  fallback_median: float | None) -> tuple[Any, dict[str, Any]]:
    """Active (edited) tokens: ``distance > median + mad_scale * MAD``, dilated; all tokens on fallback."""
    import torch

    if distance.numel() != rows * cols:
        raise ValueError("distance map does not match the token grid")
    median = distance.median()
    mad = (distance - median).abs().median()
    threshold = median + mad_scale * mad
    info = {"median": float(median), "mad": float(mad), "threshold": float(threshold), "fallback": False}
    if fallback_median is not None and float(median) > fallback_median:
        info["fallback"] = True
        active = torch.ones_like(distance, dtype=torch.bool)
    else:
        active = distance > threshold
        info["selected_fraction"] = float(active.float().mean())
        if dilate > 0:
            grid = active.view(1, 1, rows, cols).float()
            grid = torch.nn.functional.max_pool2d(grid, 2 * dilate + 1, stride=1, padding=dilate)
            active = grid.view(-1) > 0
    info["active_fraction"] = float(active.float().mean())
    return active, info


class TaylorSeer:
    """cache-dit's TaylorSeerState (order n), indexed by the denoising step.

    Same arithmetic as ``cache_dit.caching.cache_contexts.calibrators.taylorseer``:
    finite differences over the steps since the last full computation, and the
    forecast ``sum_i d_i * elapsed**i / i!``.
    """

    def __init__(self, order: int) -> None:
        self.order = order
        self.reset()

    def reset(self) -> None:
        self.terms: list[Any] = [None] * (self.order + 1)
        self.last_step = -1

    @property
    def ready(self) -> bool:
        return self.terms[0] is not None

    def update(self, value: Any, step: int) -> None:
        terms: list[Any] = [None] * (self.order + 1)
        terms[0] = value
        if self.terms[0] is not None and self.terms[0].shape != value.shape:
            raise RuntimeError("TaylorSeer layout changed without gather()")
        window = step - self.last_step
        for i in range(self.order):
            if self.terms[i] is not None and step > 1:
                terms[i + 1] = (terms[i] - self.terms[i]) / window
            else:
                break
        self.terms = terms
        self.last_step = step

    def approximate(self, step: int) -> Any:
        elapsed = step - self.last_step
        output = 0
        for i, derivative in enumerate(self.terms):
            if derivative is not None:
                output += (1 / math.factorial(i)) * derivative * (elapsed**i)
            else:
                break
        return output

    def gather(self, index: Any, dim: int = 1) -> None:
        self.terms = [None if t is None else t.index_select(dim, index) for t in self.terms]


class BranchCache:
    """DBCache state of one CFG branch (cache-dit with separate CFG diff and calibrators)."""

    def __init__(self, settings: CacheSettings) -> None:
        self.settings = settings
        self.fn_residual: Any = None
        self.hidden = TaylorSeer(settings.taylor_order)
        self.encoder = TaylorSeer(settings.taylor_order)
        self.cached_steps: list[int] = []
        self.continuous = 0
        self.diffs: dict[int, float] = {}

    def can_cache(self, step: int, residual: Any) -> bool:
        s = self.settings
        if step < s.warmup_steps:
            return False
        if s.max_cached_steps >= 0 and len(self.cached_steps) >= s.max_cached_steps:
            return False
        if s.max_continuous_cached_steps >= 0 and self.continuous >= s.max_continuous_cached_steps:
            self.continuous = 0
            return False
        if s.threshold <= 0.0 or self.fn_residual is None:
            return False
        if s.threshold >= 1.0:
            self.diffs[step] = -1.0
            return True
        if self.fn_residual.shape != residual.shape:
            self.diffs[step] = -2.0
            return False
        diff = ((self.fn_residual - residual).abs().mean() / self.fn_residual.abs().mean()).item()
        self.diffs[step] = diff
        return diff < s.threshold

    def add_cached_step(self, step: int) -> None:
        if self.cached_steps:
            if step - self.cached_steps[-1] == 1:
                self.continuous += 2 if self.continuous == 0 else 1
        else:
            self.continuous += 1
        self.cached_steps.append(step)

    def gather(self, index: Any, drop_encoder: bool) -> None:
        """Move the image-token state to a compact layout (rows ``index`` of the image stream)."""
        if self.fn_residual is not None:
            self.fn_residual = self.fn_residual.index_select(1, index)
        self.hidden.gather(index)
        if drop_encoder:
            self.encoder.reset()


# --------------------------------------------------------------------------- attention hook
class _AttnState:
    """What the attention processors do during one forward."""

    def __init__(self) -> None:
        self.capture: Callable[..., None] | None = None  # (layer, txt_k, txt_v, img_k, img_v) after RoPE
        self.context: list[Any] | None = None  # per layer: (k, v) appended to every query


class FreezeAttnProcessor:
    """Copy of diffusers' QwenDoubleStreamAttnProcessor2_0 with K/V capture and append hooks.

    With both hooks idle it performs exactly the same operations as the original.
    """

    def __init__(self, base: Any, state: _AttnState, layer: int) -> None:
        self.base = base
        self.state = state
        self.layer = layer

    def __call__(self, attn: Any, hidden_states: Any, encoder_hidden_states: Any = None,
                 encoder_hidden_states_mask: Any = None, attention_mask: Any = None,
                 image_rotary_emb: Any = None) -> Any:
        import torch
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

        if encoder_hidden_states is None:
            raise ValueError("FreezeAttnProcessor requires encoder_hidden_states (text stream)")
        seq_txt = encoder_hidden_states.shape[1]

        img_query = attn.to_q(hidden_states)
        img_key = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)
        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
            if seq_txt:  # empty when the text stream is served from the cached context
                txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
                txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)

        if self.state.capture is not None:
            self.state.capture(self.layer, txt_key, txt_value, img_key, img_value)

        keys, values = [txt_key, img_key], [txt_value, img_value]
        if self.state.context is not None:
            context_key, context_value = self.state.context[self.layer]
            keys.append(context_key)
            values.append(context_value)
        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat(keys, dim=1)
        joint_value = torch.cat(values, dim=1)

        joint_hidden_states = dispatch_attention_fn(
            joint_query,
            joint_key,
            joint_value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self.base._attention_backend,
            parallel_config=self.base._parallel_config,
        )
        joint_hidden_states = joint_hidden_states.flatten(2, 3)
        joint_hidden_states = joint_hidden_states.to(joint_query.dtype)

        txt_attn_output = joint_hidden_states[:, :seq_txt, :]
        img_attn_output = joint_hidden_states[:, seq_txt:, :]

        img_attn_output = attn.to_out[0](img_attn_output.contiguous())
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)
        txt_attn_output = attn.to_add_out(txt_attn_output.contiguous())
        return img_attn_output, txt_attn_output


# --------------------------------------------------------------------------- controller
@dataclass
class _Layout:
    """Image-stream rows computed in a compact forward."""

    keep: Any  # LongTensor of image-stream rows (active target rows, then reference rows if live)
    active: Any  # LongTensor of active target rows
    frozen: Any  # LongTensor of frozen target rows
    drop_text: bool
    modulate_index: Any = None


@dataclass
class _Request:
    num_target: int = 0
    rows: int = 0
    cols: int = 0
    eligible: bool = False
    skip_reason: str | None = None
    distance_sum: Any = None
    distance_steps: int = 0
    decision: dict[str, Any] = field(default_factory=dict)
    layout: _Layout | None = None
    anchor_full: Any = None  # float32 [1, target, C]; only the frozen rows are read
    sigmas: list[float] = field(default_factory=list)
    context: list[Any] = field(default_factory=lambda: [None, None])  # per branch: per layer (k, v)
    captures: list[Any] = field(default_factory=lambda: [None, None])
    maps: dict[str, Any] = field(default_factory=dict)
    forwards: list[dict[str, Any]] = field(default_factory=list)


class FreezePlanController:
    def __init__(self, transformer: Any, settings: FreezePlanSettings, true_cfg_scale: float,
                 sigmas: Callable[[], Any], num_steps: int) -> None:
        if true_cfg_scale <= 1:
            raise ValueError("freeze_plan expects true CFG (true_cfg_scale > 1)")
        if settings.cache is not None and settings.cache.fn_blocks >= len(transformer.transformer_blocks):
            raise ValueError("cache.fn_blocks must be smaller than the number of transformer blocks")
        self.transformer = transformer
        self.settings = settings
        self.scale = float(true_cfg_scale)
        self.sigmas = sigmas
        self.num_steps = num_steps
        self._attn = _AttnState()
        for layer, block in enumerate(transformer.transformer_blocks):
            base = block.attn.processor
            base = base.base if isinstance(base, FreezeAttnProcessor) else base  # re-installation
            block.attn.set_processor(FreezeAttnProcessor(base, self._attn, layer))
        self.reset()

    @staticmethod
    def settings_for(raw: dict[str, Any], sampling_params: dict[str, Any]) -> FreezePlanSettings:
        """The settings install uses, parsed without the pipeline (also the hook's preflight check)."""
        return FreezePlanSettings.from_config(raw, int(sampling_params["num_inference_steps"]))

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "FreezePlanController":
        steps = int(sampling_params["num_inference_steps"])
        settings = cls.settings_for(raw, sampling_params)
        controller = cls(pipeline.transformer, settings, sampling_params["true_cfg_scale"],
                         lambda: pipeline.scheduler.sigmas, steps)
        pipeline.transformer.forward = controller.wrap(pipeline.transformer.forward)
        return controller

    def reset(self) -> None:
        self._calls = 0
        self._kind = "full"
        self._cond_output: Any = None
        self.request = _Request()
        cache = self.settings.cache
        self.caches = None if cache is None else [BranchCache(cache), BranchCache(cache)]

    # ------------------------------------------------------------------ call routing
    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        del forward  # the controller runs its own copy of the forward

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("freeze_plan expects keyword arguments, as QwenImageEditPlusPipeline passes them")
            return self(**kwargs)

        return controlled

    def __call__(self, **kwargs: Any) -> Any:
        step, branch = divmod(self._calls, 2)
        self._calls += 1
        if step >= self.num_steps:
            raise RuntimeError("more transformer calls than 2 x num_inference_steps; is true CFG enabled?")
        if branch == 0:
            self._begin_step(step, kwargs)
        output = self._forward(step, branch, kwargs)
        if branch == 0:
            self._cond_output = output
        else:
            self._end_step(step, kwargs, self._cond_output, output)
            self._cond_output = None
            if step == self.num_steps - 1:
                self._release()
        if kwargs.get("return_dict", True):
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        return (output,)

    def _sigma(self, step: int) -> float:
        return self.request.sigmas[step]

    def _begin_step(self, step: int, kwargs: dict[str, Any]) -> None:
        req, s = self.request, self.settings
        if step == 0:
            req.sigmas = [float(v) for v in self.sigmas()]
            self._setup_request(kwargs)
        sigma = self._sigma(step)
        if abs(float(kwargs["timestep"].flatten()[0]) - sigma) > 1e-2:
            raise RuntimeError(f"transformer timestep does not match scheduler sigma {sigma} at step {step}")
        refresh = s.refresh_step is not None and step == s.refresh_step and step >= s.decision_step
        if req.layout is not None:
            self._kind = "refresh" if refresh else "compact"
        elif refresh:
            self._kind = "refresh"  # also under fallback: the paper's schedule keeps the forced full step
        elif req.eligible and step == s.decision_step - 1:
            self._kind = "decision"
        else:
            self._kind = "full"

    def _setup_request(self, kwargs: dict[str, Any]) -> None:
        req, s = self.request, self.settings
        shapes = kwargs["img_shapes"][0]
        req.num_target = int(math.prod(shapes[0]))
        _, req.rows, req.cols = shapes[0]
        if not s.freeze:
            req.skip_reason = "freeze disabled"
        elif len(shapes) != 2 or tuple(shapes[1]) != tuple(shapes[0]):
            req.skip_reason = f"needs exactly one reference image on the target grid, got {shapes}"
        elif kwargs["hidden_states"].shape[0] != 1:
            req.skip_reason = "batch size must be 1"
        elif s.context == "cached" and kwargs.get("encoder_hidden_states_mask") is not None:
            req.skip_reason = "cached context needs an all-ones text mask"
        else:
            req.eligible = True

    # ------------------------------------------------------------------ forwards
    def _forward(self, step: int, branch: int, kwargs: dict[str, Any]) -> Any:
        req = self.request
        kind = self._kind
        cache = None if self.caches is None else self.caches[branch]
        capture = kind == "decision" or (kind == "refresh" and req.layout is not None)
        forced = capture or kind == "refresh"
        if kind != "compact":
            store_index = req.layout.keep if req.layout is not None else None
            drop_encoder = req.layout is not None and req.layout.drop_text
            capture_fn, filled = self._capture_fn(branch, kind) if capture else (None, None)
            output, record = self._run(kwargs, step, None, False, None, capture_fn, cache, forced, store_index,
                                       drop_encoder)
            if capture and any(item is None for item in filled):
                raise RuntimeError("K/V capture incomplete; the capture step must run all blocks")
            record.update(step=step, branch=branch, kind=kind)
            req.forwards.append(record)
            return output
        layout = req.layout
        output, record = self._run(kwargs, step, layout, layout.drop_text, req.context[branch], None, cache,
                                   False, None, layout.drop_text)
        record.update(step=step, branch=branch, kind=kind)
        req.forwards.append(record)
        x = kwargs["hidden_states"][:, : req.num_target]
        target = frozen_velocity(x, req.anchor_full, self._sigma(step)).to(output.dtype)
        target.index_copy_(1, layout.active, output[:, : layout.active.numel()])
        return target

    def _capture_fn(self, branch: int, kind: str) -> tuple[Callable[..., None], list[Any]]:
        """K/V capture for one full forward.

        Decision step: keep what any decision might need (target rows; text and reference
        rows too in cached-context mode) for :meth:`_build_context`. Refresh step: the
        frozen set is known, so the new context replaces the old one layer by layer.
        """
        import torch

        req = self.request
        n = req.num_target
        layers = len(self.transformer.transformer_blocks)
        cached = self.settings.context == "cached"
        if kind == "decision":
            store: list[Any] = [None] * layers
            req.captures[branch] = store

            def keep_all(layer: int, txt_k: Any, txt_v: Any, img_k: Any, img_v: Any) -> None:
                if cached:
                    store[layer] = (txt_k, txt_v, img_k, img_v)
                else:
                    store[layer] = (None, None, img_k[:, :n].clone(), img_v[:, :n].clone())

            return keep_all, store
        layout = req.layout
        rows = layout.frozen if not layout.drop_text else torch.cat(
            [layout.frozen, torch.arange(n, 2 * n, device=layout.frozen.device)])
        store = req.context[branch]
        filled: list[Any] = [None] * layers

        def replace(layer: int, txt_k: Any, txt_v: Any, img_k: Any, img_v: Any) -> None:
            k, v = img_k.index_select(1, rows), img_v.index_select(1, rows)
            if layout.drop_text:
                k, v = torch.cat([txt_k, k], dim=1), torch.cat([txt_v, v], dim=1)
            store[layer] = (k, v)
            filled[layer] = True

        return replace, filled

    def _run(self, kwargs: dict[str, Any], step: int, layout: _Layout | None, drop_text: bool, context: Any,
             capture: Callable[..., None] | None, cache: BranchCache | None, forced: bool, store_index: Any, drop_encoder: bool) -> Any:
        """The transformer forward of diffusers 0.38, over the rows of ``layout`` (all rows if None)."""
        import torch
        from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask

        tr = self.transformer
        if kwargs.get("guidance") is not None or kwargs.get("controlnet_block_samples") is not None:
            raise ValueError("freeze_plan does not support guidance embeddings or ControlNet")
        hidden_states = kwargs["hidden_states"]
        if layout is not None:
            hidden_states = hidden_states.index_select(1, layout.keep)
        hidden_states = tr.img_in(hidden_states)

        timestep = kwargs["timestep"].to(hidden_states.dtype)
        img_shapes = kwargs["img_shapes"]
        if tr.zero_cond_t:
            timestep = torch.cat([timestep, timestep * 0], dim=0)
            if layout is None:
                modulate_index = torch.tensor(
                    [[0] * math.prod(sample[0]) + [1] * sum([math.prod(s) for s in sample[1:]]) for sample in img_shapes],
                    device=timestep.device,
                    dtype=torch.int,
                )
            else:
                modulate_index = layout.modulate_index
        else:
            modulate_index = None

        encoder_hidden_states = tr.txt_norm(kwargs["encoder_hidden_states"])
        encoder_hidden_states = tr.txt_in(encoder_hidden_states)
        text_seq_len, _, encoder_mask = compute_text_seq_len_from_mask(
            encoder_hidden_states, kwargs.get("encoder_hidden_states_mask")
        )
        temb = tr.time_text_embed(timestep, hidden_states, kwargs.get("additional_t_cond"))
        img_freqs, txt_freqs = tr.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hidden_states.device)
        if layout is not None:
            # RoPE positions of the kept rows stay those of the full grid.
            img_freqs = img_freqs.index_select(0, layout.keep)
        if drop_text:
            if encoder_mask is not None:
                raise ValueError("cached context needs an all-ones text mask")
            encoder_hidden_states = encoder_hidden_states[:, :0]
            txt_freqs = txt_freqs[:0]
        image_rotary_emb = (img_freqs, txt_freqs)

        block_kwargs = dict(kwargs.get("attention_kwargs") or {})
        if encoder_mask is not None:
            batch_size, image_seq_len = hidden_states.shape[:2]
            extra = 0 if context is None else context[0][0].shape[1]
            image_mask = torch.ones((batch_size, image_seq_len + extra), dtype=torch.bool, device=hidden_states.device)
            block_kwargs["attention_mask"] = torch.cat([encoder_mask, image_mask], dim=1)[:, None, None, :]

        def run_blocks(blocks: Any, hs: Any, ehs: Any) -> tuple[Any, Any]:
            for block in blocks:
                ehs, hs = block(
                    hidden_states=hs,
                    encoder_hidden_states=ehs,
                    encoder_hidden_states_mask=None,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=block_kwargs,
                    modulate_index=modulate_index,
                )
            return hs, ehs

        record: dict[str, Any] = {
            "image_rows": int(hidden_states.shape[1]),
            "text_rows": int(encoder_hidden_states.shape[1]),
            "context_rows": 0 if context is None else int(context[0][0].shape[1]),
        }
        self._attn.capture, self._attn.context = capture, context
        try:
            blocks = tr.transformer_blocks
            if cache is None:
                hidden_states, encoder_hidden_states = run_blocks(blocks, hidden_states, encoder_hidden_states)
                record["blocks"] = len(blocks)
            else:
                fn = cache.settings.fn_blocks
                original = hidden_states
                hidden_states, encoder_hidden_states = run_blocks(blocks[:fn], hidden_states, encoder_hidden_states)
                fn_residual = hidden_states - original
                del original
                use_cache = not forced and cache.can_cache(step, fn_residual)
                record["diff"] = cache.diffs.get(step) if not forced else None
                if use_cache:
                    cache.add_cached_step(step)
                    hidden_states = (cache.hidden.approximate(step) + hidden_states).contiguous()
                    if encoder_hidden_states.shape[1] and cache.encoder.ready:
                        encoder_hidden_states = (cache.encoder.approximate(step) + encoder_hidden_states).contiguous()
                    record["blocks"] = fn
                else:
                    cache.fn_residual = fn_residual if store_index is None else fn_residual.index_select(1, store_index)
                    del fn_residual
                    start, start_encoder = hidden_states, encoder_hidden_states
                    hidden_states, encoder_hidden_states = run_blocks(blocks[fn:], hidden_states, encoder_hidden_states)
                    hidden_states = hidden_states.contiguous()
                    residual = hidden_states - start
                    cache.hidden.update(residual if store_index is None else residual.index_select(1, store_index), step)
                    if encoder_hidden_states.shape[1] and not drop_encoder:
                        encoder_hidden_states = encoder_hidden_states.contiguous()
                        cache.encoder.update(encoder_hidden_states - start_encoder, step)
                    record["blocks"] = len(blocks)
                record["cached"] = use_cache
        finally:
            self._attn.capture, self._attn.context = None, None

        if tr.zero_cond_t:
            temb = temb.chunk(2, dim=0)[0]
        hidden_states = tr.norm_out(hidden_states, temb)
        return tr.proj_out(hidden_states), record

    # ------------------------------------------------------------------ plan updates
    def _end_step(self, step: int, kwargs: dict[str, Any], cond: Any, uncond: Any) -> None:
        import torch

        req, s = self.request, self.settings
        kind = self._kind
        if not req.eligible or (step >= s.decision_step and kind != "refresh"):
            return
        if kind == "refresh" and req.layout is None:
            return  # fallback: nothing frozen, the refresh step only renewed the cache
        n = req.num_target
        hidden = kwargs["hidden_states"]
        x = hidden[:, :n].float()
        reference = hidden[:, n: 2 * n].float()
        velocity = guided_velocity(cond[:, :n].float(), uncond[:, :n].float(), self.scale)
        x0 = x - self._sigma(step) * velocity
        if step < s.decision_step:
            distance = torch.norm(x0 - reference, dim=-1)[0]
            req.distance_sum = distance if req.distance_sum is None else req.distance_sum + distance
            req.distance_steps += 1
        if kind == "decision":
            self._decide(x0, reference)
        elif kind == "refresh":
            if s.anchor == "x0":
                req.anchor_full = x0

    def _decide(self, x0: Any, reference: Any) -> None:
        import torch

        req, s = self.request, self.settings
        distance = req.distance_sum / req.distance_steps
        active, info = select_active(distance, req.rows, req.cols, s.mad_scale, s.dilate, s.fallback_median)
        info["distance_steps"] = req.distance_steps
        req.decision = info
        if s.save_maps:
            req.maps["distance"] = distance.to(torch.float16).cpu().numpy()
            req.maps["active"] = active.cpu().numpy()
        if bool(active.all()):
            req.captures = [None, None]
            return
        device = distance.device
        active_rows = active.nonzero().flatten()
        frozen_rows = (~active).nonzero().flatten()
        n = req.num_target
        drop_text = s.context == "cached"
        keep = active_rows if drop_text else torch.cat([active_rows, torch.arange(n, 2 * n, device=device)])
        modulate = [0] * active_rows.numel() + ([] if drop_text else [1] * n)
        req.layout = _Layout(
            keep=keep,
            active=active_rows,
            frozen=frozen_rows,
            drop_text=drop_text,
            modulate_index=torch.tensor([modulate], device=device, dtype=torch.int),
        )
        # Frozen rows use the anchor; active rows of anchor_full are never read.
        req.anchor_full = x0 if s.anchor == "x0" else reference
        info["frozen_tokens"] = int(frozen_rows.numel())
        self._build_context()
        if self.caches is not None:
            for cache in self.caches:
                cache.gather(keep, drop_encoder=drop_text)

    def _build_context(self) -> None:
        import torch

        req = self.request
        layout = req.layout
        n = req.num_target
        for branch in (0, 1):
            capture = req.captures[branch]
            if capture is None or any(item is None for item in capture):
                raise RuntimeError("K/V capture incomplete; the capture step must run all blocks")
            context = []
            for layer in range(len(capture)):
                txt_k, txt_v, img_k, img_v = capture[layer]
                capture[layer] = None  # free as we go: captures and context must not coexist in memory
                frozen_k, frozen_v = img_k.index_select(1, layout.frozen), img_v.index_select(1, layout.frozen)
                if layout.drop_text:
                    context.append((torch.cat([txt_k, frozen_k, img_k[:, n:]], dim=1),
                                    torch.cat([txt_v, frozen_v, img_v[:, n:]], dim=1)))
                else:
                    context.append((frozen_k, frozen_v))
            req.context[branch] = context
        req.captures = [None, None]

    def _release(self) -> None:
        """Free the per-request tensors (K/V context, anchors, cache buffers); telemetry stays."""
        req = self.request
        req.context, req.captures, req.anchor_full, req.distance_sum = [None, None], [None, None], None, None
        if req.layout is not None:
            req.layout.keep = req.layout.modulate_index = None
        cache = self.settings.cache
        self.caches = None if cache is None else [BranchCache(cache), BranchCache(cache)]

    # ------------------------------------------------------------------ telemetry
    def report(self, output_dir: Path | None = None) -> dict[str, Any]:
        req = self.request
        forwards = req.forwards
        total_rows = None
        for record in forwards:
            if record["kind"] != "compact":
                total_rows = record["image_rows"] + record["text_rows"]
                break
        summary: dict[str, Any] = {
            "settings": self.settings.to_dict(),
            "eligible": req.eligible,
            "skip_reason": req.skip_reason,
            "decision": req.decision,
            "num_target_tokens": req.num_target,
            "forwards": len(forwards),
            "full_forwards": sum(1 for r in forwards if r["kind"] != "compact" and r["blocks"] > (self._fn() or 0)),
            "compact_forwards": sum(1 for r in forwards if r["kind"] == "compact" and r["blocks"] > (self._fn() or 0)),
            "cached_full_forwards": sum(1 for r in forwards if r["kind"] != "compact" and r.get("cached")),
            "cached_compact_forwards": sum(1 for r in forwards if r["kind"] == "compact" and r.get("cached")),
            "branch_cache_disagreements": self._disagreements(),
            "query_fraction_compact": None,
            "steps": [
                {k: r.get(k) for k in ("step", "branch", "kind", "image_rows", "text_rows", "context_rows", "blocks",
                                       "cached", "diff")}
                for r in forwards
            ],
        }
        compact = [r for r in forwards if r["kind"] == "compact"]
        if compact and total_rows:
            summary["query_fraction_compact"] = sum((r["image_rows"] + r["text_rows"]) / total_rows for r in compact) / len(compact)
        if req.maps and output_dir is not None:
            import numpy as np

            path = Path(output_dir) / "freeze_plan_maps.npz"
            np.savez_compressed(path, rows=req.rows, cols=req.cols, **req.maps)
            summary["maps_path"] = str(path)
        return summary

    def _fn(self) -> int | None:
        return None if self.settings.cache is None else self.settings.cache.fn_blocks

    def _disagreements(self) -> int:
        by_step: dict[int, list[bool]] = {}
        for record in self.request.forwards:
            if "cached" in record:
                by_step.setdefault(record["step"], []).append(bool(record["cached"]))
        return sum(1 for flags in by_step.values() if len(set(flags)) > 1)



@register_hook
class FreezePlanBackendHook(DiffusersHook):
    """FreezePlan region freezing + DBCache/TaylorSeer; it runs its own transformer forward."""

    key = "freeze_plan"
    models = QWEN  # 2.1 has its own port, freeze_plan_q21
    fields = settings_fields(FreezePlanSettings)
    nested = {"cache": settings_fields(CacheSettings)}
    tags = (Tag("cache", "freeze_plan block cache", test=section("freeze_plan.cache")),
            Tag("token", "freeze_plan region freezing", off=lambda s: s.get("freeze", True) is not True))
    order = 50
    group = FORWARD

    @staticmethod
    def check(config: dict[str, Any]) -> Any:
        return FreezePlanController.settings_for(config["freeze_plan"], config["sampling_params"])

    def setup(self, pipeline: Any) -> None:
        self.controller = FreezePlanController.install(pipeline, self.config[self.key], self.config["sampling_params"])

    def describe(self) -> Any:
        return self.controller.settings.to_dict()

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        return {self.key: self.controller.report(request.input_path.parent)}
