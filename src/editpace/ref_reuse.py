"""RefAdapt-DiT: depth-adaptive reuse of the reference stream (arXiv 2609.32415).

In QwenImageEditPlusPipeline the image stream of every MMDiT block is
``[target rows (n), reference rows (R)]``; ``img_shapes[0][0]`` is the target grid
and the remaining grids are the reference latents. Qwen-Image-Edit-2511 sets
``zero_cond_t``, so reference rows are modulated with the t = 0 embedding at every
step: their block-0 input is constant and they change across steps only through
joint attention with the target and the text.

Per denoising step and per block the controller chooses one of three modes:

* ``compute``: the original block (byte-identical ops); reference K/V and the
  reference block input are cached;
* ``reuse``: reference rows are dropped from the block; target and text queries
  attend to ``[text K/V, target K/V, cached reference K/V]``; the reference
  hidden state is not propagated;
* ``reactivate``: the first block whose score reaches the threshold restores its
  cached reference input and runs as ``compute``; every deeper block then
  computes (one monotone switch per step, Algorithm 1 of the paper).

The score of block b at step t is the head mean of
``D_t,b(Q_target,h) * M_{t-1},b,h``: the consecutive relative change of sampled
post-RoPE target queries times the target->reference attention mass those
queries put on the keys executed at the previous step. A full refresh (every
block computes) happens on the first step and whenever ``refresh_interval``
steps have passed since the last one. ``threshold = None`` never reactivates,
which is the fixed-interval baseline; ``refresh_interval = 1`` computes every
step, which must reproduce the unmodified model exactly.

With true CFG the pipeline calls the transformer twice per step (cond, uncond);
each branch keeps its own cache because the text differs.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields

SIGNALS = ("q_x_exposure", "q", "exposure")
EPS = 1e-6


@dataclass(frozen=True)
class RefReuseConfig:
    refresh_interval: int = 1  # Delta_max; full refresh when step - last_full >= refresh_interval
    threshold: float | None = None  # theta; None never reactivates (fixed-interval reuse)
    signal: str = "q_x_exposure"  # trigger cue; "q" and "exposure" are the paper's ablations
    query_samples: int = 256  # target query rows sampled for D(Q) and the exposure mass
    diagnostics: bool = False  # record drift / exposure / stale-K/V impact per block and head

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "RefReuseConfig":
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown ref_reuse fields: {sorted(unknown)}")
        config = cls(**raw)
        if not (isinstance(config.refresh_interval, int) and config.refresh_interval >= 1):
            raise ValueError("ref_reuse.refresh_interval must be an integer >= 1")
        if config.threshold is not None and not (
            isinstance(config.threshold, (int, float)) and config.threshold >= 0
        ):
            raise ValueError("ref_reuse.threshold must be null or a number >= 0")
        if config.signal not in SIGNALS:
            raise ValueError(f"ref_reuse.signal must be one of {SIGNALS}")
        if not (isinstance(config.query_samples, int) and config.query_samples >= 1):
            raise ValueError("ref_reuse.query_samples must be a positive integer")
        if not isinstance(config.diagnostics, bool):
            raise ValueError("ref_reuse.diagnostics must be boolean")
        return config

    @property
    def adaptive(self) -> bool:
        return self.threshold is not None


def first_crossing(scores: list[float], threshold: float | None) -> int | None:
    """Reactivation boundary: the first block whose score reaches the threshold (Eq. 13)."""
    if threshold is None:
        return None
    return next((block for block, score in enumerate(scores) if score >= threshold), None)


def is_full_step(step: int, last_full: int | None, refresh_interval: int) -> bool:
    return last_full is None or step - last_full >= refresh_interval


def _relative_change(current: Any, previous: Any) -> Any:
    """Per-head ||X_t - X_{t-1}||_F / ||X_{t-1}||_F over rows and channels; inputs [..., rows, heads, dim]."""
    dims = tuple(d for d in range(current.dim()) if d != current.dim() - 2)
    num = (current.float() - previous.float()).pow(2).sum(dim=dims).sqrt()
    return num / (previous.float().pow(2).sum(dim=dims).sqrt() + EPS)


def _scores(query: Any, key: Any, mask: Any) -> Any:
    """Attention logits [B, H, S, L] in float32 for query [B, S, H, D] and key [B, L, H, D]."""
    import torch

    logits = torch.einsum("bshd,blhd->bhsl", query, key).float() * (query.shape[-1] ** -0.5)
    if mask is not None:
        if mask.dtype == torch.bool:
            logits = logits.masked_fill(~mask, float("-inf"))
        else:
            logits = logits + mask.float()
    return logits


def exposure_mass(query: Any, key: Any, ref_start: int, mask: Any = None) -> Any:
    """Eq. 4: per-head mean over sampled target queries of the softmax mass on keys[ref_start:]."""
    probs = _scores(query, key, mask).softmax(dim=-1)
    return probs[..., ref_start:].sum(dim=-1).mean(dim=-1)[0]


def reference_indicator(key: Any, ref_start: int) -> Any:
    """Value tensor [1, H, L, D] that is 1 on reference keys and 0 elsewhere."""
    import torch

    _, length, heads, dim = key.shape
    indicator = torch.zeros(1, heads, length, dim, dtype=key.dtype, device=key.device)
    indicator[:, :, ref_start:] = 1
    return indicator


def exposure_mass_fused(query: Any, key: Any, indicator: Any) -> Any:
    """Same mass as exposure_mass without materializing logits: attention over an indicator value."""
    import torch.nn.functional as F

    out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), indicator)
    return out[0, :, :, 0].float().mean(dim=-1)


class _BlockCache:
    __slots__ = ("key", "value", "ref_input", "age_step", "tgt_key", "tgt_value")

    def __init__(self) -> None:
        self.key = self.value = self.ref_input = None
        self.age_step: int | None = None
        self.tgt_key = self.tgt_value = None  # diagnostics only


class _BranchState:
    def __init__(self, num_blocks: int) -> None:
        self.caches = [_BlockCache() for _ in range(num_blocks)]
        self.prev_query: list[Any] = [None] * num_blocks
        self.prev_mass: list[Any] = [None] * num_blocks
        self.last_full: int | None = None
        self.layout: tuple[int, ...] | None = None
        self.indicator = None  # reference-key indicator for the fused exposure probe


class RefReuseController:
    def __init__(self, config: RefReuseConfig, branches: int = 1) -> None:
        if branches not in (1, 2):
            raise ValueError("branches must be 1 (no CFG) or 2 (true CFG)")
        self.config = config
        self.branches = branches
        self._num_blocks = 0
        self._installed = False
        self.reset()

    @classmethod
    def from_backend_config(cls, config: dict[str, Any]) -> "RefReuseController":
        if "cfg_schedule" in config:
            raise ValueError("ref_reuse and cfg_schedule cannot be combined")
        branches = 2 if float(config["sampling_params"]["true_cfg_scale"]) > 1 else 1
        return cls(RefReuseConfig.from_config(config["ref_reuse"]), branches)

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._calls = 0
        self._states = [_BranchState(self._num_blocks) for _ in range(self.branches)]
        self._state: _BranchState | None = None
        self._mode: str | None = None  # None: pass-through (no reference rows or outside a forward)
        self._step = 0
        self._full = True
        self._reactivated = False
        self._n_target = 0
        self._sample_index = None
        self._block_scores: list[float] = []
        self._block_modes: list[str] = []
        self._modulation: dict[int, tuple[Any, Any]] = {}
        self.steps: list[dict[str, Any]] = []
        self._diag: list[dict[str, Any]] = []

    @property
    def _needs_cues(self) -> bool:
        return self.config.adaptive or self.config.diagnostics

    # ---------------------------------------------------------------- install
    def install(self, transformer: Any) -> "RefReuseController":
        if self._installed:
            raise RuntimeError("RefReuseController is already installed")
        blocks = transformer.transformer_blocks
        self._num_blocks = len(blocks)
        for index, block in enumerate(blocks):
            block.forward = self._wrap_block(index, block, block.forward)
            block.img_mod.forward = self._memo_modulation(index, block.img_mod.forward)
            block.attn.set_processor(processor_class()(self, index))
        transformer.forward = self.wrap(transformer.forward)
        self._installed = True
        self.reset()
        return self

    def wrap(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        def controlled(*args: Any, **kwargs: Any) -> Any:
            self._begin_forward(kwargs)
            try:
                return forward(*args, **kwargs)
            finally:
                self._end_forward()

        return controlled

    def _begin_forward(self, kwargs: dict[str, Any]) -> None:
        import torch

        step, branch = divmod(self._calls, self.branches)
        self._calls += 1
        self._step, self._branch = step, branch
        state = self._states[branch]
        self._state = state
        hidden = kwargs["hidden_states"]
        n = int(math.prod(kwargs["img_shapes"][0][0]))
        if hidden.shape[0] != 1 or hidden.shape[1] <= n:
            self._mode = None  # no reference rows (or batched CFG): leave the model untouched
            return
        layout = (n, int(hidden.shape[1]), int(kwargs["encoder_hidden_states"].shape[1]))
        if state.layout != layout:
            state.__init__(self._num_blocks)
            state.layout = layout
        self._n_target = n
        samples = min(self.config.query_samples, n)
        self._sample_index = torch.linspace(0, n - 1, samples, device=hidden.device).round().long()
        self._full = is_full_step(step, state.last_full, self.config.refresh_interval)
        if self._full:
            state.last_full = step
        self._reactivated = self._full
        self._block_scores = []
        self._block_modes = []
        self._mode = "compute"

    def _end_forward(self) -> None:
        if self._mode is None:
            self.steps.append({"step": self._step, "branch": self._branch, "passthrough": True})
            return
        modes = self._block_modes
        boundary = modes.index("reactivate") if "reactivate" in modes else None
        self.steps.append({
            "step": self._step,
            "branch": self._branch,
            "full": self._full,
            "boundary": boundary,
            "ref_blocks_computed": sum(mode != "reuse" for mode in modes),
            "blocks": len(modes),
        })
        self._mode = None
        self._state = None
        self._modulation = {}

    def _memo_modulation(self, index: int, forward: Callable[..., Any]) -> Callable[..., Any]:
        """img_mod(temb) is computed once per block and forward: the cue path and the block share it."""
        def memo(temb: Any) -> Any:
            cached = self._modulation.get(index)
            if cached is not None and cached[0] is temb:
                return cached[1]
            out = forward(temb)
            if self._mode is not None:
                self._modulation[index] = (temb, out)
            return out

        return memo

    # ------------------------------------------------------------ block wrap
    def _wrap_block(self, index: int, block: Any, forward: Callable[..., Any]) -> Callable[..., Any]:
        def block_forward(hidden_states: Any, encoder_hidden_states: Any, encoder_hidden_states_mask: Any = None,
                          temb: Any = None, image_rotary_emb: Any = None, joint_attention_kwargs: Any = None,
                          modulate_index: Any = None) -> Any:
            if self._mode is None:
                return forward(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                               encoder_hidden_states_mask=encoder_hidden_states_mask, temb=temb,
                               image_rotary_emb=image_rotary_emb, joint_attention_kwargs=joint_attention_kwargs,
                               modulate_index=modulate_index)
            mode = self._decide(index, block, hidden_states, temb, image_rotary_emb)
            self._mode = mode
            self._block_modes.append(mode)
            n = self._n_target
            cache = self._state.caches[index]
            call = dict(encoder_hidden_states=encoder_hidden_states,
                        encoder_hidden_states_mask=encoder_hidden_states_mask, temb=temb,
                        image_rotary_emb=image_rotary_emb, joint_attention_kwargs=joint_attention_kwargs)
            if mode == "reuse":
                index_target = None if modulate_index is None else modulate_index[:, :n]
                text, target = forward(hidden_states=hidden_states[:, :n], modulate_index=index_target, **call)
                import torch

                return text, torch.cat([target, hidden_states[:, n:]], dim=1)
            if mode == "reactivate":
                import torch

                hidden_states = torch.cat([hidden_states[:, :n], cache.ref_input], dim=1)
            else:
                cache.ref_input = hidden_states[:, n:].clone()
            return forward(hidden_states=hidden_states, modulate_index=modulate_index, **call)

        return block_forward

    def _decide(self, index: int, block: Any, hidden_states: Any, temb: Any, image_rotary_emb: Any) -> str:
        state = self._state
        query = None
        if self._needs_cues:
            query = self._sample_query(block, hidden_states, temb, image_rotary_emb)
        change = None
        if query is not None and state.prev_query[index] is not None:
            change = _relative_change(query, state.prev_query[index])  # [H]
        if query is not None:
            state.prev_query[index] = query
        if self.config.diagnostics:
            self._diag_record(index, "dq", change)
        if self._reactivated:
            return "compute"
        if not self.config.adaptive:
            return "reuse"
        score = self._score(change, state.prev_mass[index])
        self._block_scores.append(score)
        if self.config.diagnostics:
            self._diag_record(index, "score", score)
        if score >= self.config.threshold:
            self._reactivated = True
            return "reactivate"
        return "reuse"

    def _score(self, change: Any, mass: Any) -> float:
        if change is None or mass is None:
            return math.inf  # no history for this block: be safe and reactivate
        signal = self.config.signal
        if signal == "q":
            value = change.mean()
        elif signal == "exposure":
            value = mass.mean()
        else:
            value = (change * mass).mean()  # per-head product, then head mean (Eq. 12, 13)
        return float(value)

    def _sample_query(self, block: Any, hidden_states: Any, temb: Any, image_rotary_emb: Any) -> Any:
        """Post-RoPE target queries at the sampled rows, computed as the block computes them."""
        from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

        rows = self._sample_index
        x = hidden_states[:, rows]
        img_mod1 = block.img_mod(temb).chunk(2, dim=-1)[0]
        shift, scale, _ = img_mod1.chunk(3, dim=-1)
        if block.zero_cond_t:  # first half is the denoising-timestep modulation used by target rows
            shift, scale = shift[: x.shape[0]], scale[: x.shape[0]]
        x = block.img_norm1(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        attn = block.attn
        query = attn.to_q(x).unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if image_rotary_emb is not None:
            query = apply_rotary_emb_qwen(query, image_rotary_emb[0][rows], use_real=False)
        return query

    # ------------------------------------------------------ processor hooks
    def _after_projection(self, index: int, img_query: Any, img_key: Any, img_value: Any,
                          joint_key: Any, joint_value: Any, ref_start: int, mask: Any) -> None:
        """Called by the processor once joint K/V exist (all modes)."""
        state = self._state
        cache = state.caches[index]
        n = self._n_target
        if self._needs_cues:
            query = img_query[:, self._sample_index]
            if mask is None and not self.config.diagnostics:
                if state.indicator is None or state.indicator.shape[2] != joint_key.shape[1]:
                    state.indicator = reference_indicator(joint_key, ref_start)
                mass = exposure_mass_fused(query, joint_key, state.indicator)
            else:
                mass = exposure_mass(query, joint_key, ref_start, mask)
            state.prev_mass[index] = mass
            if self.config.diagnostics:
                self._diag_record(index, "mass", mass)
                if self._mode != "reuse":
                    self._diag_compute(index, query, img_key, img_value, joint_key, joint_value, ref_start, mask)
        if self._mode != "reuse":
            cache.key = img_key[:, n:].clone()
            cache.value = img_value[:, n:].clone()
            cache.age_step = self._step

    def _diag_compute(self, index: int, query: Any, img_key: Any, img_value: Any, joint_key: Any,
                      joint_value: Any, ref_start: int, mask: Any) -> None:
        """Fresh reference/target K/V drift and the stale-reference-K/V counterfactual (Eq. 1, 7-10)."""
        import torch

        cache = self._state.caches[index]
        n = self._n_target
        ref_key, ref_value = img_key[:, n:], img_value[:, n:]
        tgt_key, tgt_value = img_key[:, :n], img_value[:, :n]
        if cache.key is not None:
            self._diag_record(index, "dk_ref", _relative_change(ref_key, cache.key))
            self._diag_record(index, "dv_ref", _relative_change(ref_value, cache.value))
            self._diag_record(index, "anchor_age", float(self._step - cache.age_step))
            q = query.float()
            fresh = _scores(q, joint_key.float(), mask).softmax(-1)
            out_fresh = torch.einsum("bhsl,blhd->bhsd", fresh, joint_value.float())
            stale_key = torch.cat([joint_key[:, :ref_start], cache.key], dim=1).float()
            stale_value = torch.cat([joint_value[:, :ref_start], cache.value], dim=1).float()
            stale = _scores(q, stale_key, mask).softmax(-1)
            out_stale = torch.einsum("bhsl,blhd->bhsd", stale, stale_value)
            impact = (out_stale - out_fresh).pow(2).sum(dim=(0, 2, 3)).sqrt()
            impact = impact / (out_fresh.pow(2).sum(dim=(0, 2, 3)).sqrt() + EPS)
            self._diag_record(index, "impact", impact)
            self._diag_record(index, "mass_stale", stale[..., ref_start:].sum(-1).mean(-1)[0])
        if cache.tgt_key is not None:
            self._diag_record(index, "dk_tgt", _relative_change(tgt_key, cache.tgt_key))
            self._diag_record(index, "dv_tgt", _relative_change(tgt_value, cache.tgt_value))
        cache.tgt_key, cache.tgt_value = tgt_key.clone(), tgt_value.clone()

    # ------------------------------------------------------------ reporting
    def _diag_record(self, index: int, name: str, value: Any) -> None:
        forward = self._calls - 1
        while len(self._diag) <= forward:
            self._diag.append({"step": self._step, "branch": self._branch})
        if value is None:
            return
        if not isinstance(value, float):
            value = value.detach().float().cpu()
        self._diag[forward].setdefault(name, {})[index] = value

    def save_diagnostics(self, directory: Path) -> str | None:
        if not self.config.diagnostics or not self._diag:
            return None
        import numpy as np

        names = sorted({name for record in self._diag for name in record if name not in ("step", "branch")})
        heads = max((len(v) for r in self._diag for name in names if name in r for v in r[name].values()
                     if not isinstance(v, float)), default=1)
        arrays: dict[str, Any] = {
            "step": np.array([r["step"] for r in self._diag], dtype=np.int32),
            "branch": np.array([r["branch"] for r in self._diag], dtype=np.int32),
        }
        for name in names:
            scalar = name in ("score", "anchor_age")
            shape = (len(self._diag), self._num_blocks) + (() if scalar else (heads,))
            array = np.full(shape, np.nan, dtype=np.float32)
            for f, record in enumerate(self._diag):
                for block, value in record.get(name, {}).items():
                    array[f, block] = value if scalar else value.numpy()
            arrays[name] = array
        path = Path(directory) / "ref_reuse_diagnostics.npz"
        np.savez_compressed(path, **arrays)
        return str(path)

    def report(self) -> dict[str, Any]:
        active = [s for s in self.steps if not s.get("passthrough")]
        computed = sum(s["ref_blocks_computed"] for s in active)
        total = sum(s["blocks"] for s in active)
        return {
            "config": asdict(self.config),
            "branches": self.branches,
            "forwards": len(self.steps),
            "full_forwards": sum(bool(s.get("full")) for s in active),
            "reactivated_forwards": sum(s["boundary"] is not None for s in active),
            "ref_block_fraction": computed / total if total else None,
            "steps": self.steps,
        }


_PROCESSOR_CLASS = None


def processor_class() -> type:
    """Build the processor class on first use so importing this module does not import Diffusers."""
    global _PROCESSOR_CLASS
    if _PROCESSOR_CLASS is None:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_qwenimage import (
            QwenDoubleStreamAttnProcessor2_0,
            apply_rotary_emb_qwen,
        )

        _PROCESSOR_CLASS = _make_processor_class(
            QwenDoubleStreamAttnProcessor2_0, apply_rotary_emb_qwen, dispatch_attention_fn
        )
    return _PROCESSOR_CLASS


def _make_processor_class(base: type, _apply_rope: Callable[..., Any], _dispatch: Callable[..., Any]) -> type:
    class RefReuseAttnProcessor(base):
        """QwenDoubleStreamAttnProcessor2_0 (Diffusers 0.38) with reference-K/V reuse.

        The ``compute`` path performs exactly the same operations, in the same order,
        as the original processor; caching and the exposure probe only read its
        tensors. ``reuse`` receives target rows only and appends cached reference K/V.
        """

        def __init__(self, controller: RefReuseController, index: int) -> None:
            super().__init__()
            self.controller = controller
            self.index = index

        def __call__(self, attn: Any, hidden_states: Any, encoder_hidden_states: Any = None,
                     encoder_hidden_states_mask: Any = None, attention_mask: Any = None,
                     image_rotary_emb: Any = None) -> Any:
            import torch

            if encoder_hidden_states is None:
                raise ValueError("RefReuseAttnProcessor requires encoder_hidden_states (text stream)")
            controller = self.controller
            mode = controller._mode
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
                if mode == "reuse":
                    img_freqs = img_freqs[: hidden_states.shape[1]]
                img_query = _apply_rope(img_query, img_freqs, use_real=False)
                img_key = _apply_rope(img_key, img_freqs, use_real=False)
                txt_query = _apply_rope(txt_query, txt_freqs, use_real=False)
                txt_key = _apply_rope(txt_key, txt_freqs, use_real=False)

            if mode == "reuse":
                cache = controller._state.caches[self.index]
                attn_key = torch.cat([img_key, cache.key], dim=1)
                attn_value = torch.cat([img_value, cache.value], dim=1)
            else:
                attn_key, attn_value = img_key, img_value

            joint_query = torch.cat([txt_query, img_query], dim=1)
            joint_key = torch.cat([txt_key, attn_key], dim=1)
            joint_value = torch.cat([txt_value, attn_value], dim=1)

            if mode is not None:
                controller._after_projection(self.index, img_query, img_key, img_value, joint_key, joint_value,
                                             seq_txt + controller._n_target, attention_mask)

            joint_hidden_states = _dispatch(
                joint_query,
                joint_key,
                joint_value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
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

    return RefReuseAttnProcessor



@register_hook
class RefReuseBackendHook(DiffusersHook):
    """RefAdapt-DiT reference-stream reuse."""

    key = "ref_reuse"
    models = QWEN
    fields = settings_fields(RefReuseConfig)
    tags = (Tag("token", "ref_reuse with refresh_interval > 1 (reference reuse)",
                off=lambda s: s.get("refresh_interval", 1) == 1),)
    check = staticmethod(RefReuseController.from_backend_config)
    order = 20
    group = FORWARD

    def setup(self, pipeline: Any) -> None:
        self.controller = RefReuseController.from_backend_config(self.config).install(pipeline.transformer)

    def describe(self) -> Any:
        return self.controller.report()["config"]

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics = {self.key: {**self.controller.report(),
                              "diagnostics_path": self.controller.save_diagnostics(request.input_path.parent)}}
        self.controller.reset()  # release the per-sample reference caches
        return metrics
