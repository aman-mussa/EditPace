"""FreezePlan (arXiv 2610.34177) on its home model, Qwen-Image-2.1, on Diffusers 0.43 (config key ``freeze_plan_q21``).

The method is that of :mod:`freeze_plan` (the 2511 port), whose model-independent parts are reused unchanged:
settings and their validation, ``select_active`` (median + k MAD, dilation, fallback), ``frozen_velocity`` (Prop. 1)
and ``BranchCache`` (cache-dit DBCache F1B0 with a TaylorSeer calibrator). What changes is the transformer path:

* no guidance: 2.1 samples with one forward per step, so there is one branch, one frozen K/V set and one cache state;
* native prefix KV cache: step 0 (``kv_cache_mode="extract"``) runs text, condition image and target through the
  32 single-stream blocks and stores the text and condition K/V in ``QwenImage21KVCache``; every later step
  (``"cached"``) runs only the target tokens. Text and reference K/V therefore never need emulating;
* token order: condition image first, target last (``hidden_states[:, :n]`` is the reference, ``[:, -n:]`` the
  target). The condition image is resized to the target grid; if it is not on it, nothing is frozen.

Schedule (paper defaults, 40 steps): steps 0..tau-1 run dense (step 0 is the stock prefill), the distance
``||x0_hat - ref||`` is averaged over them; at step tau-1 (a cached step) every layer's target K/V is captured after
RoPE and the frozen set is chosen. From step tau on, only active target tokens enter the blocks; the frozen tokens'
K/V from step tau-1 are appended to each layer's prefix cache (``store(cat[prefix, frozen])``), which the stock
cached-mode attention then reads like any prefix key (keys carry their RoPE, so positions stay right), and frozen
tokens get the velocity ``(x - c) / sigma`` towards the anchor ``c = x0_hat(sigma_{tau-1})``. At ``refresh_step``
all target tokens run once more against the original prefix, their K/V and the anchors are renewed. On fallback
(median distance above ``fallback_median``, a global edit) nothing is frozen and the refresh step stays a forced
full step. With ``cache`` the blocks after the first run under DBCache F1B0 on the active tokens (hidden stream
only; 2.1 has a single stream); the cache state starts at step 1, after the prefill, and is gathered to the active
rows at the decision step with its Taylor history.

With freezing and caching both off the controller only checks and counts the calls of the stock forward. Otherwise
every cached step runs a copy of the cached branch of ``QwenImage21Transformer2DModel.forward``, which over all
target rows is bit-identical to the stock forward; the attention processors are replaced by a subclass of 2.1's
default SDPA processor that, on a capture step, also hands each layer's own K/V to the controller.

Timing: the stock cached forward recomputes, every step, work whose result it discards or that does not change
within an edit (the text projection, the RoPE table and the token metadata of the whole sequence). The copied
forward does it once per edit, about 2.2 ms per cached step by review estimate (~0.1 s, 0.5-1% of D0's 17.3 s).
FreezePlan's speed-up is therefore about 1% optimistic against methods that keep the stock forward, and the
``fallback`` identity variant's time is not the controller's overhead.

Samples whose condition image is not on the target grid are not frozen and run as D0. Each sample's metrics carry
``eligible`` / ``skip_reason`` and the run's counts so far (``run_counts``), and the run log gets a warning per
skipped sample, so such samples are never averaged in silently.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .backends.hooks import FORWARD, QWEN21, DiffusersHook, register_hook
from .backends.sections import Tag, section, settings_fields
from .freeze_plan import BranchCache, CacheSettings, FreezePlanSettings, frozen_velocity, select_active

KEY = "freeze_plan_q21"
LOG = logging.getLogger(__name__)
_EULER = "Prop. 1 needs 2.1's own Euler steps on scheduler.sigmas"
_EXCLUSIVE = {
    "flow_solver": _EULER,
    "scheduler_overrides": _EULER,
    # each active-token count is a new shape: recompiles per edit, or a silent eager fallback that corrupts timing
    "torch_compile": "the compact forward's shape changes with every edit's active-token count",
}
# 2.1 defaults that differ from the 2511 settings' defaults: the context is always the native prefix cache, and the
# fallback starts from the value the 2511 port used (4.0 = 0.5 * sqrt(64) for 64 latent channels)
_Q21_DEFAULTS = {"context": "cached", "fallback_median": 4.0}


def settings_from_config(raw: Any, num_steps: int) -> FreezePlanSettings:
    if not isinstance(raw, dict):
        raise ValueError(f"{KEY} must be an object")
    settings = FreezePlanSettings.from_config({**_Q21_DEFAULTS, **raw}, num_steps)
    if settings.context != "cached":
        raise ValueError(f"{KEY}.context is always 'cached': Qwen-Image-2.1 caches the text and reference K/V itself")
    if settings.decision_step < 2:
        raise ValueError(f"{KEY}.decision_step must be >= 2: the capture step has to be a cached step, step 0 is "
                         "the prefill")
    return settings


def check_sampling(params: dict[str, Any]) -> None:
    if params.get("true_cfg_scale", 1.0) > 1:
        raise ValueError(f"{KEY} runs Qwen-Image-2.1 without guidance (one forward per step)")
    if not params.get("use_kv_cache", True):
        raise ValueError(f"{KEY} needs use_kv_cache: frozen K/V are appended to 2.1's prefix KV cache")


# --------------------------------------------------------------------------- attention
class _AttnState:
    def __init__(self) -> None:
        self.capture: Callable[[int, Any, Any], None] | None = None  # (layer, own K, own V) after RoPE


@lru_cache(maxsize=None)
def _processor_class() -> type:
    from diffusers.models.transformers import transformer_qwenimage21 as q21

    class FreezeQ21AttnProcessor(q21.QwenImage21AttnProcessor):
        """2.1's default SDPA processor; on a capture step it also hands the layer's own K/V to ``state.capture``.

        Without a capture it is the parent processor. With one it runs the decode branch of
        ``QwenImage21AttnProcessor.__call__`` (diffusers 0.43) with the capture added after the K/V bookkeeping.
        Being a subclass, the model's prefill still sends it the per-segment boundaries it sends the parent.
        """

        layer: int = -1
        state: _AttnState | None = None

        def __call__(self, attn: Any, hidden_states: Any, attention_mask: Any = None, rotary_emb: Any = None,
                     layer_cache: Any = None, kv_cache_mode: str | None = None, cache_write_slice: Any = None,
                     segments: Any = None, key_valid: Any = None) -> Any:
            capture = None if self.state is None else self.state.capture
            if capture is None:
                return super().__call__(attn, hidden_states, attention_mask=attention_mask, rotary_emb=rotary_emb,
                                        layer_cache=layer_cache, kv_cache_mode=kv_cache_mode,
                                        cache_write_slice=cache_write_slice, segments=segments, key_valid=key_valid)
            if kv_cache_mode != "cached" or segments is not None:
                raise RuntimeError(f"{KEY}: K/V are captured only on cached (decode) steps")
            query, key, value, seq_len_q = q21._qwenimage21_prepare_qkv(
                attn, hidden_states, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice)
            capture(self.layer, key[:, -seq_len_q:], value[:, -seq_len_q:])  # keys = [prefix, own tokens]
            hidden_states = q21.dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                                                      backend=self._attention_backend,
                                                      parallel_config=self._parallel_config)
            hidden_states = hidden_states[:, :seq_len_q]
            hidden_states = hidden_states.flatten(2, 3).type_as(query)
            hidden_states = attn.to_out[0](hidden_states)
            return attn.to_out[1](hidden_states)

    return FreezeQ21AttnProcessor


def _install_processors(transformer: Any, state: _AttnState) -> None:
    cls = _processor_class()
    default = cls.__mro__[1]
    for layer, block in enumerate(transformer.transformer_blocks):
        base = block.attn.processor
        if type(base) is not default and not isinstance(base, cls):
            raise ValueError(f"{KEY} needs 2.1's default {default.__name__}, block {layer} has {type(base).__name__}")
        processor = cls()
        processor.__dict__.update(base.__dict__)  # an attention backend set on the instance
        processor.layer, processor.state = layer, state
        block.attn.set_processor(processor)


# --------------------------------------------------------------------------- controller
@dataclass
class _Request:
    num_target: int = 0
    rows: int = 0
    cols: int = 0
    prefix_len: int = 0
    eligible: bool = False
    skip_reason: str | None = None
    sigmas: list[float] = field(default_factory=list)
    kv_cache: Any = None  # the pipeline's QwenImage21KVCache; holds [prefix, frozen] K/V while tokens are frozen
    rotary: Any = None  # RoPE of the target rows
    attention_mask: Any = None  # padding mask over [prefix, target] keys (None without a text mask)
    distance_sum: Any = None
    distance_steps: int = 0
    decision: dict[str, Any] = field(default_factory=dict)
    active: Any = None  # LongTensor of active target rows; None while nothing is frozen
    frozen: Any = None
    active_rotary: Any = None
    anchor: Any = None  # float32 [1, n, C]; only frozen rows are read
    captures: list[Any] | None = None  # per layer (K, V) of all target rows at the decision step
    maps: dict[str, Any] = field(default_factory=dict)
    forwards: list[dict[str, Any]] = field(default_factory=list)


class Qwen21FreezePlanController:
    def __init__(self, transformer: Any, settings: FreezePlanSettings, sigmas: Callable[[], Any],
                 num_steps: int) -> None:
        if not transformer.config.causal_condition:
            raise ValueError(f"{KEY} needs causal_condition (2.1's prefix KV cache)")
        if settings.cache is not None and settings.cache.fn_blocks >= len(transformer.transformer_blocks):
            raise ValueError("cache.fn_blocks must be smaller than the number of transformer blocks")
        self.transformer = transformer
        self.settings = settings
        self.sigmas = sigmas
        self.num_steps = num_steps
        self.passive = not settings.freeze and settings.cache is None
        self._state = _AttnState()
        self._stock: Callable[..., Any] | None = None
        if not self.passive:
            _install_processors(transformer, self._state)
        self.reset()

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "Qwen21FreezePlanController":
        check_sampling(sampling_params)
        steps = int(sampling_params["num_inference_steps"])
        controller = cls(pipeline.transformer, settings_from_config(raw, steps), lambda: pipeline.scheduler.sigmas,
                         steps)
        pipeline.transformer.forward = controller.wrap(pipeline.transformer.forward)
        return controller

    def reset(self) -> None:
        self._calls = 0
        self.skipped_calls = 0
        self.request = _Request()
        self.cache = None if self.settings.cache is None else BranchCache(self.settings.cache)

    # ------------------------------------------------------------------ call routing
    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        self._stock = forward

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError(f"{KEY} expects keyword arguments, as QwenImage21Pipeline passes them")
            return self(**kwargs)

        return controlled

    def __call__(self, **kwargs: Any) -> Any:
        step = self._calls
        self._calls += 1
        if step >= self.num_steps:
            raise RuntimeError(f"{KEY}: more transformer calls than num_inference_steps; is guidance enabled?")
        if step == 0:
            self._setup_request(kwargs)
        self._check_call(step, kwargs)
        kind = self._kind(step)
        n = self.request.num_target
        if kind == "extract" or self.passive:
            result = self._stock(**kwargs)
            output = result.sample if kwargs.get("return_dict", True) else result[0]
            self._record({"step": step, "kind": kind, "rows": n, "blocks": len(self.transformer.transformer_blocks)})
        else:
            output = self._forward(step, kind, kwargs)
            if kwargs.get("return_dict", True):
                from diffusers.models.modeling_outputs import Transformer2DModelOutput

                result = Transformer2DModelOutput(sample=output)
            else:
                result = (output,)
        if self.request.eligible:
            self._update_plan(step, kind, kwargs, output)
        if step == self.num_steps - 1:
            self._release()
        return result

    def _sigma(self, step: int) -> float:
        return self.request.sigmas[step]

    def _setup_request(self, kwargs: dict[str, Any]) -> None:
        req, s = self.request, self.settings
        req.sigmas = [float(v) for v in self.sigmas()]
        shapes = kwargs["img_shapes"][0]
        req.num_target = int(math.prod(shapes[-1]))
        _, req.rows, req.cols = shapes[-1]
        req.kv_cache = kwargs.get("kv_cache")
        if not s.freeze:
            req.skip_reason = "freeze disabled"
        elif len(shapes) != 2 or tuple(shapes[0]) != tuple(shapes[-1]):
            req.skip_reason = f"needs exactly one condition image on the target grid, got {shapes}"
        elif kwargs["hidden_states"].shape[0] != 1:
            req.skip_reason = "batch size must be 1"
        else:
            req.eligible = True

    def _check_call(self, step: int, kwargs: dict[str, Any]) -> None:
        req = self.request
        expected = "extract" if step == 0 else "cached"
        if kwargs.get("kv_cache_mode") != expected or kwargs.get("kv_cache") is None:
            raise RuntimeError(f"{KEY} needs 2.1's prefix KV cache: step {step} must run with kv_cache_mode="
                               f"{expected!r}, got {kwargs.get('kv_cache_mode')!r}")
        if kwargs["kv_cache"] is not req.kv_cache:
            raise RuntimeError(f"{KEY}: the KV cache changed within one edit")
        sigma = self._sigma(step)
        if abs(float(kwargs["timestep"].flatten()[0]) - sigma) > 1e-2:
            raise RuntimeError(f"transformer timestep does not match scheduler sigma {sigma} at step {step}")

    def _kind(self, step: int) -> str:
        req, s = self.request, self.settings
        if step == 0:
            return "extract"
        if self.passive:
            return "full"
        if s.refresh_step is not None and step == s.refresh_step:
            return "refresh"  # also under fallback: the paper's schedule keeps the forced full step
        if req.active is not None:
            return "compact"
        if req.eligible and step == s.decision_step - 1:
            return "decision"
        return "full"

    def _record(self, record: dict[str, Any]) -> None:
        self.request.forwards.append(record)

    # ------------------------------------------------------------------ forwards
    def _forward(self, step: int, kind: str, kwargs: dict[str, Any]) -> Any:
        req = self.request
        n = req.num_target
        if kind == "compact":
            x = kwargs["hidden_states"][:, -n:]
            if req.active.numel() == 0:  # every token frozen: nothing to compute
                self.skipped_calls += 1
                self._record({"step": step, "kind": kind, "rows": 0, "blocks": 0, "cached": False})
                return frozen_velocity(x, req.anchor, self._sigma(step)).to(x.dtype)
            output, record = self._run(kwargs, step, req.active, None, False, None)
            velocity = frozen_velocity(x, req.anchor, self._sigma(step)).to(output.dtype)
            velocity.index_copy_(1, req.active, output)
            self._record({"step": step, "kind": kind, **record})
            return velocity
        capture, filled = None, None
        if kind == "decision":
            capture, filled = self._capture_all()
            req.captures = filled
        elif kind == "refresh" and req.active is not None:
            self._restore_prefix()
            capture, filled = self._capture_frozen()
        forced = kind in ("decision", "refresh")
        store_index = req.active if kind == "refresh" else None
        output, record = self._run(kwargs, step, None, capture, forced, store_index)
        if filled is not None and any(item is None for item in filled):
            raise RuntimeError(f"{KEY}: K/V capture incomplete; the capture step must run all blocks")
        self._record({"step": step, "kind": kind, **record})
        return output

    def _prepare(self, kwargs: dict[str, Any], device: Any) -> None:
        """RoPE of the target rows and the key padding mask, as the stock forward builds them (once per edit)."""
        import torch

        tr, req = self.transformer, self.request
        img_mask, img_shapes = kwargs["img_mask"], kwargs["img_shapes"]
        repeats = torch.where(img_mask, 4, 1)[0]  # each vision-language image slot is 2x2 latent tokens
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)
        rotary = tr.pos_embed(img_shapes[0], image_pad_mask, device=device)
        _, target_token_mask = tr.build_token_metadata(image_pad_mask, img_shapes[0])
        prefix_len = int((~target_token_mask).sum())
        cached = req.kv_cache.get_layer(0).k
        if cached is None or cached.shape[1] != prefix_len:
            raise RuntimeError(f"{KEY}: the prefix cache holds {None if cached is None else cached.shape[1]} keys, "
                               f"the sequence has {prefix_len} prefix tokens")
        req.prefix_len = prefix_len
        req.rotary = rotary[prefix_len:]
        text_mask = kwargs.get("encoder_hidden_states_mask")
        req.attention_mask = None
        if text_mask is not None:
            batch = kwargs["hidden_states"].shape[0]
            key_valid = torch.ones(batch, image_pad_mask.shape[0], dtype=torch.bool, device=device)
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: text_mask.shape[1]]
            key_valid[:, text_positions] = text_mask.bool()[:, vlm_text_positions]
            req.attention_mask = key_valid[:, None, None, :]

    def _run(self, kwargs: dict[str, Any], step: int, rows: Any, capture: Callable[..., None] | None, forced: bool,
             store_index: Any) -> tuple[Any, dict[str, Any]]:
        """The cached branch of ``QwenImage21Transformer2DModel.forward`` (diffusers 0.43) over target ``rows``.

        ``rows=None`` runs every target row and equals the stock forward bit for bit: ``img_in`` sees the same
        tensor, the blocks the same rows, RoPE, modulation mask and padding mask. The text projection, which a
        cached step computes and discards, is skipped.
        """
        import torch

        tr, req, cache = self.transformer, self.request, self.cache
        if kwargs.get("attention_kwargs"):
            raise ValueError(f"{KEY} does not support attention_kwargs (LoRA scale)")
        n = req.num_target
        hidden = tr.img_in(kwargs["hidden_states"])[:, -n:]
        if req.rotary is None:
            self._prepare(kwargs, hidden.device)
        rotary = req.rotary
        if rows is not None:
            hidden = hidden.index_select(1, rows)
            rotary = req.active_rotary if rows is req.active else req.rotary.index_select(0, rows)
        timestep = kwargs["timestep"].to(hidden.dtype)
        timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)  # causal_condition: the t = 0 row
        temb = tr.time_text_embed(timestep, hidden)
        modulation = tr.modulation(temb)
        target_mask = torch.ones(hidden.shape[1], dtype=torch.bool, device=hidden.device)
        layers = req.kv_cache

        def run_blocks(start: int, stop: int, hs: Any) -> Any:
            for index in range(start, stop):
                hs = tr.transformer_blocks[index](
                    hidden_states=hs, modulation=modulation, rotary_emb=rotary, attention_mask=req.attention_mask,
                    target_token_mask=target_mask, layer_cache=layers.get_layer(index), kv_cache_mode="cached",
                    cache_write_slice=None, segments=None, key_valid=None)
            return hs

        total = len(tr.transformer_blocks)
        record: dict[str, Any] = {"rows": int(hidden.shape[1])}
        self._state.capture = capture
        try:
            if cache is None:
                hidden = run_blocks(0, total, hidden)
                record["blocks"] = total
            else:
                fn = cache.settings.fn_blocks
                original = hidden
                hidden = run_blocks(0, fn, hidden)
                fn_residual = hidden - original
                del original
                use_cache = not forced and cache.can_cache(step, fn_residual)
                record["diff"] = None if forced else cache.diffs.get(step)
                if use_cache:
                    cache.add_cached_step(step)
                    hidden = (cache.hidden.approximate(step) + hidden).contiguous()
                    record["blocks"] = fn
                else:
                    cache.fn_residual = fn_residual if store_index is None else fn_residual.index_select(1, store_index)
                    del fn_residual
                    start = hidden
                    hidden = run_blocks(fn, total, hidden).contiguous()
                    residual = hidden - start
                    cache.hidden.update(residual if store_index is None else residual.index_select(1, store_index),
                                        step)
                    record["blocks"] = total
                record["cached"] = use_cache
        finally:
            self._state.capture = None
        hidden = tr.norm_out(hidden, temb, target_mask)
        return tr.proj_out(hidden), record

    # ------------------------------------------------------------------ K/V of the frozen tokens
    def _capture_all(self) -> tuple[Callable[..., None], list[Any]]:
        """Decision step: keep every layer's K/V of all target rows until the frozen set is known."""
        store: list[Any] = [None] * len(self.transformer.transformer_blocks)

        def keep(layer: int, key: Any, value: Any) -> None:
            store[layer] = (key.clone(), value.clone())  # not views: they would pin [prefix, target] per layer

        return keep, store

    def _capture_frozen(self) -> tuple[Callable[..., None], list[Any]]:
        """Refresh step: the frozen set is known, so each layer's [prefix, frozen] K/V is rebuilt as it is computed.

        The layer has already read its prefix for this step when the capture runs, so replacing it is safe.
        """
        import torch

        req = self.request
        filled: list[Any] = [None] * len(self.transformer.transformer_blocks)

        def replace(layer: int, key: Any, value: Any) -> None:
            layer_cache = req.kv_cache.get_layer(layer)
            prefix_k, prefix_v = layer_cache.get()
            layer_cache.store(torch.cat([prefix_k, key.index_select(1, req.frozen)], dim=1),
                              torch.cat([prefix_v, value.index_select(1, req.frozen)], dim=1))
            filled[layer] = True

        return replace, filled

    def _restore_prefix(self) -> None:
        """Back to the original prefix (views of the first ``prefix_len`` keys) for the refresh step's full forward."""
        req = self.request
        for layer_cache in req.kv_cache.layer_caches:
            key, value = layer_cache.get()
            layer_cache.store(key[:, : req.prefix_len], value[:, : req.prefix_len])

    def _freeze(self, active: Any, frozen: Any, captures: list[Any]) -> None:
        """Freeze ``frozen`` rows: append their captured K/V to every layer's prefix and move the cache to ``active``."""
        import torch

        req = self.request
        if any(item is None for item in captures):
            raise RuntimeError(f"{KEY}: K/V capture incomplete; the capture step must run all blocks")
        req.active, req.frozen = active, frozen
        req.active_rotary = req.rotary.index_select(0, active)
        frozen_bytes = 0
        for layer, (key, value) in enumerate(captures):
            captures[layer] = None  # free as we go: captures and appended K/V must not coexist in memory
            frozen_k, frozen_v = key.index_select(1, frozen), value.index_select(1, frozen)
            frozen_bytes += frozen_k.numel() * frozen_k.element_size() + frozen_v.numel() * frozen_v.element_size()
            layer_cache = req.kv_cache.get_layer(layer)
            prefix_k, prefix_v = layer_cache.get()
            layer_cache.store(torch.cat([prefix_k, frozen_k], dim=1), torch.cat([prefix_v, frozen_v], dim=1))
        req.decision["frozen_kv_bytes"] = frozen_bytes
        if self.cache is not None:
            self.cache.gather(active, drop_encoder=True)

    # ------------------------------------------------------------------ plan updates
    def _update_plan(self, step: int, kind: str, kwargs: dict[str, Any], output: Any) -> None:
        req, s = self.request, self.settings
        if step >= s.decision_step and not (kind == "refresh" and req.active is not None):
            return
        n = req.num_target
        hidden = kwargs["hidden_states"]
        x = hidden[:, -n:].float()
        reference = hidden[:, :n].float()  # the condition image, on the target grid (checked in _setup_request)
        x0 = x - self._sigma(step) * output[:, -n:].float()
        if step < s.decision_step:
            import torch

            distance = torch.norm(x0 - reference, dim=-1)[0]
            req.distance_sum = distance if req.distance_sum is None else req.distance_sum + distance
            req.distance_steps += 1
        if kind == "decision":
            self._decide(x0, reference)
        elif kind == "refresh" and s.anchor == "x0":
            req.anchor = x0

    def _decide(self, x0: Any, reference: Any) -> None:
        import torch

        req, s = self.request, self.settings
        distance = req.distance_sum / req.distance_steps
        active, info = select_active(distance, req.rows, req.cols, s.mad_scale, s.dilate, s.fallback_median)
        info.update(distance_steps=req.distance_steps, frozen_tokens=0, frozen_kv_bytes=0)
        req.decision = info
        if s.save_maps:
            req.maps["distance"] = distance.to(torch.float16).cpu().numpy()
            req.maps["active"] = active.cpu().numpy()
        captures, req.captures = req.captures, None
        if bool(active.all()):
            return  # fallback, or every token active: nothing frozen, the captured K/V are dropped
        # Frozen rows move to the anchor; active rows of the anchor are never read.
        req.anchor = x0 if s.anchor == "x0" else reference
        frozen = (~active).nonzero().flatten()
        info["frozen_tokens"] = int(frozen.numel())
        self._freeze(active.nonzero().flatten(), frozen, captures)

    def _release(self) -> None:
        """Free the per-edit tensors (the reference to the K/V cache, anchors, cache buffers); telemetry stays."""
        req = self.request
        req.kv_cache = req.rotary = req.active_rotary = req.attention_mask = None
        req.anchor = req.captures = req.distance_sum = None
        self.cache = None if self.settings.cache is None else BranchCache(self.settings.cache)

    # ------------------------------------------------------------------ telemetry
    def report(self, output_dir: Path | None = None) -> dict[str, Any]:
        req = self.request
        total = len(self.transformer.transformer_blocks)
        forwards = req.forwards

        def count(compact: bool, cached: bool) -> int:
            return sum(1 for r in forwards if (r["kind"] == "compact") == compact
                       and (bool(r.get("cached")) if cached else r["blocks"] == total))

        compact = [r for r in forwards if r["kind"] == "compact"]
        summary: dict[str, Any] = {
            "settings": self.settings.to_dict(),
            "eligible": req.eligible,
            "skip_reason": req.skip_reason,
            "decision": req.decision,
            "fallback": bool(req.decision.get("fallback", False)),
            "frozen_tokens": int(req.decision.get("frozen_tokens", 0)),
            "frozen_kv_bytes": int(req.decision.get("frozen_kv_bytes", 0)),
            "num_target_tokens": req.num_target,
            "prefix_tokens": req.prefix_len,
            "forwards": len(forwards),
            "full_forwards": count(False, False),
            "compact_forwards": count(True, False),
            "cached_full_forwards": count(False, True),
            "cached_compact_forwards": count(True, True),
            "skipped_forwards": sum(1 for r in compact if r["blocks"] == 0),
            "query_fraction_compact": (sum(r["rows"] for r in compact) / (len(compact) * req.num_target)
                                       if compact and req.num_target else None),
            "steps": [{k: r.get(k) for k in ("step", "kind", "rows", "blocks", "cached", "diff")} for r in forwards],
        }
        if req.maps and output_dir is not None:
            import numpy as np

            path = Path(output_dir) / "freeze_plan_maps.npz"
            np.savez_compressed(path, rows=req.rows, cols=req.cols, **req.maps)
            summary["maps_path"] = str(path)
        return summary


@register_hook
class Qwen21FreezePlanHook(DiffusersHook):
    """FreezePlan region freezing + DBCache/TaylorSeer on Qwen-Image-2.1; runs its own cached-step forward."""

    key = KEY
    models = QWEN21
    fields = settings_fields(FreezePlanSettings)  # the 2511 settings (settings_from_config); cache: its block cache
    nested = {"cache": settings_fields(CacheSettings)}
    tags = (Tag("cache", "freeze_plan_q21 block cache", test=section(f"{KEY}.cache")),
            Tag("token", "freeze_plan_q21 region freezing", off=lambda s: s.get("freeze", True) is not True))
    order = 50
    group = FORWARD

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        for other, reason in _EXCLUSIVE.items():
            if other in config:
                raise ValueError(f"{KEY} and {other} cannot be combined: {reason}")
        params = config["sampling_params"]
        check_sampling(params)
        self.settings = settings_from_config(config[KEY], int(params["num_inference_steps"]))
        self.controller: Qwen21FreezePlanController | None = None
        # over the backend's life (one run), warm-up generations included
        self.counts = {"generations": 0, "eligible": 0, "skipped": 0, "fallback": 0}

    def setup(self, pipeline: Any) -> None:
        self.controller = Qwen21FreezePlanController.install(pipeline, self.config[KEY], self.config["sampling_params"])

    def describe(self) -> Any:
        return self.settings.to_dict()

    def reset(self) -> None:
        if self.controller is not None:
            self.controller.reset()

    def skipped_calls(self) -> int:
        """Calls answered without the transformer: compact steps with every target token frozen (normally 0)."""
        return 0 if self.controller is None else self.controller.skipped_calls

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        input_path = getattr(request, "input_path", None)
        report = self.controller.report(None if input_path is None else Path(input_path).parent)
        counts = self.counts
        counts["generations"] += 1
        if report["eligible"]:
            counts["eligible"] += 1
            counts["fallback"] += int(report["fallback"])
        elif self.settings.freeze:  # freezing is on but this sample cannot be frozen: it runs as D0
            counts["skipped"] += 1
            LOG.warning("%s: %s not frozen (%s), it runs as D0; %d of %d generations skipped so far", KEY,
                        getattr(request, "sample_id", "sample"), report["skip_reason"], counts["skipped"],
                        counts["generations"])
        report["run_counts"] = dict(counts)
        return {self.key: report}
