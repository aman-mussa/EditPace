"""Reference-stream reuse and RegionE on vLLM-Omni 0.26, one GPU: the block math (needs torch and vllm_omni).

ref_reuse_omni imports this module at the first ``pipeline.forward`` only (after region compile and cache-dit), runs
``check_sources`` and builds every block's functions with ``make_block_fns``. Four-category , reference-reuse -2.3 and 3.1, RegionE :

* ``reuse_forward``: ``QwenImageTransformerBlock.forward`` (vllm_omni/diffusion/models/qwen_image/
  qwen_image_transformer.py:827-900) with ``QwenImageCrossAttention.forward`` (613-713) copied, changed in four places:
  the image stream is the target rows ``hidden_states[:, :n]`` with ``modulate_index[:, :n]`` and ``vid_freqs[:n]``;
  the joint attention is ``[text, target]`` queries against ``[text, target, cached reference]`` keys and values; the
  image MLP runs on the target rows; the image output is ``cat([target_out, hidden_states[:, n:]])``, so the reference
  rows pass through unchanged and the sequence shape (cache-dit's residuals, TaylorSeer's buffers) never changes.
* ``capture_forward`` (scheme A): the reference rows' K and V exactly as the block's attention computes them, from the
  block input (``img_mod(temb)``, the reference rows' modulation (index 1), ``img_norm1``, ``to_qkv``, ``norm_k``, RoPE
  with ``vid_freqs[n:]``), in the layout ``reuse_forward`` concatenates: [batch, R, kv heads, head dim].
* ``compact_forward`` (region_omni's compact mode): ``reuse_forward``'s copy with the edited target rows ``edited``
  (ascending indices of the image stream, all < n) as the image stream: ``hidden_states.index_select(1, edited)`` with
  ``modulate_index.index_select(1, edited)`` and ``vid_freqs.index_select(0, edited)`` (the RoPE of their own
  positions); the joint attention is ``[text, edited]`` queries against ``[text, target, reference]`` keys and values
  (the original's order, 656-658) taken from the region cache (every image row, [batch, n + R, kv heads, head dim])
  with the edited rows' live K/V written at their own places into that new tensor (the cache is not written); the
  image MLP runs on the edited rows; the image output is ``hidden_states.index_copy(1, edited, edited_out)``, a new
  tensor of the input's shape, the other rows passed through. The text stream is the original's, its queries seeing
  every key. An empty region never gets here (the region controller passes the block's inputs on, in eager); the
  compact entry refuses one (RuntimeError) before any tensor math, so the compiled function never runs with E = 0.
* ``capture_rows_forward``: the region cache. Every image row (rows None): ``capture_forward``'s math with n = 0, a
  new [batch, n + R, kv heads, head dim] pair; or the K/V of ``rows`` (the refresh: the unedited target rows and the
  reference rows) written in place into the given cache with ``index_copy_``, which it returns.
* ``make_block_fns``: per block, the tensor math under ``torch.compile(MethodType(fn, block), dynamic=True)`` unless
  enforce_eager; the call's arguments are bound by name and checked in eager, the whole ``hidden_states`` goes into the
  compiled function, which slices or selects its rows. The region's fields (compact, capture_rows and its check) are
  compiled lazily too: a run without the region never calls them.
* ``check_sources``: sha256 of the sources copied or relied on, pinned in ``SOURCE_HASHES``; a mismatch refuses.
* the refusals of the block functions (a mask, sequence parallelism, a source mismatch) name the sections whose patch
  installed them (``sections``, from the dispatcher's controller): ref_reuse_omni, region_omni (a region-only run
  attaches reference reuse's dispatcher with the never-reuse policy) or both.
* the math check (env ``QWEN_REF_REUSE_OMNI_CHECK_MATH=1``, off by default, not part of the config): at each reuse
  call every block also captures K/V from its current input, runs the reuse function with them and the original block,
  and the call's record carries the largest relative errors of the target rows and of the text rows (``_text``):
  ``||reuse - full|| / ||full||`` (``math_check_max_rel_err``), which the block input carried by the residual dilutes,
  and ``||reuse - full|| / ||full - input||`` (``math_check_max_update_rel_err``), relative to the block's update. At
  each compact call the same with the compact function, K/V of every image row captured from the current input, on
  the edited and text rows (``math_check_compact_max_rel_err`` ... ``math_check_compact_max_update_rel_err_text``).
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import os
from collections.abc import Callable
from types import MethodType
from typing import Any

import torch

from .ref_reuse_omni import MATH_CHECK_PREFIX, SECTION, BlockFns

MATH_CHECK_ENV = "QWEN_REF_REUSE_OMNI_CHECK_MATH"
_REGION = "region_omni"  # the section whose block functions compact and capture_rows are (region_omni.SECTION)
# the feature of each section the block functions serve, as their refusals name it
_FEATURES = {SECTION: "reference reuse", _REGION: "RegionE"}

# QwenImageTransformerBlock.forward's parameters in order (qwen_image_transformer.py:827-836): cache-dit passes the
# first two by position and the rest by keyword (cache_blocks/pattern_base.py:448-454), the transformer's own loop
# all by keyword (qwen_image_transformer.py:1196-1206)
_PARAMS = ("hidden_states", "encoder_hidden_states", "encoder_hidden_states_mask", "temb", "image_rotary_emb",
           "joint_attention_kwargs", "modulate_index", "hidden_states_mask")
_OPTIONAL = {"joint_attention_kwargs": None, "modulate_index": None, "hidden_states_mask": None}
_MASKS = ("encoder_hidden_states_mask", "hidden_states_mask")

_QI = "vllm_omni.diffusion.models.qwen_image.qwen_image_transformer"
_CD = "cache_dit.caching"
# "module:qualname" -> sha256 of inspect.getsource: what reuse_forward / capture_forward copy (the block and its
# attention), the transformer around the blocks (it drops an all-true text mask, qwen_image_transformer.py:1193-1194,
# and runs norm_out / proj_out per token, 1211-1212, so the reference rows a reuse call passes through stay out of the
# target's output), how cache-dit calls the blocks and takes their residual (forward, call_Mn_blocks), the TaylorSeer
# state that must keep its history, the pipeline that puts the target first in img_shapes
# (pipeline_qwen_image_edit_plus.py:749-757; the wrappers take n = prod(img_shapes[0][0])), and the loop whose call
# order and transformer kwargs the wrappers read (diffuse, predict_noise_maybe_with_cfg), and the scheduler step
# region_omni's wrapper hands the velocity to (scheduler_step_maybe_with_cfg -> scheduler_step -> diffusers'
# FlowMatchEulerDiscreteScheduler.step, the fp32 Euler x + (sigma_next - sigma) v with which the unedited rows walk
# their straight line). Computed from vLLM-Omni 0.26.0, cache-dit 1.3.0 and diffusers 0.38.0.
_CFG = "vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin"
SOURCE_HASHES: dict[str, str] = {
    f"{_QI}:QwenImageTransformerBlock.forward": "e202a832c7f8c3d4cf534a45fa7b12a0340a5c236cf87c070d41fc9657f1f644",
    f"{_QI}:QwenImageCrossAttention.forward": "82a344ae6de0ba288fe60b417750cd2f9ce2d4431d880ff21bcb1a0aed2baa88",
    f"{_QI}:QwenImageTransformer2DModel.forward": "43b6ce6ba027f9cf7f1439ebf18f35d97b95f8734df6dd80f5cfa747d1cb4027",
    f"{_CD}.cache_blocks.pattern_base:CachedBlocks_Pattern_Base.forward":
        "d2b21b8656db47ad7475ec5bf50aaf25bea5cc5966383b2113bb88712978a8f3",
    f"{_CD}.cache_blocks.pattern_base:CachedBlocks_Pattern_Base.call_Mn_blocks":
        "11d1ee595c09e5cf7ee99e9bc7e99a720d934bf4bedb09ce8f39b53e58e36170",
    f"{_CD}.cache_contexts.calibrators.taylorseer:TaylorSeerState":
        "15c7ac748b64503fd9b9acff52f6b6853e9b527b239a8450b465a7338f0160de",
    "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus:QwenImageEditPlusPipeline.forward":
        "b2dfa560f5c61e8b1569cbd0edec7c11cd911dcf95a43702d70eafc1b8cf753c",
    "vllm_omni.diffusion.models.qwen_image.cfg_parallel:QwenImageCFGParallelMixin.diffuse":
        "421f6df0219c3b5de6e38476a8015e07f2f3fa1148049450b1d42e8a629a7409",
    "vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin.predict_noise_maybe_with_cfg":
        "8622b72ad46ba6d6ebafd0a2bdad4a983929580e3b15d6524f1e85242d4f6134",
    f"{_CFG}.scheduler_step_maybe_with_cfg": "9cddc8a12cfd7d6619244788d59d91ef1c515563eb86a224edb76b1d6f4acf9e",
    f"{_CFG}.scheduler_step": "d2f21a70e68bcdda891b0e63c21c53c324e9b2cb6e68e5541a8c832c214e70dc",
    "diffusers.schedulers.scheduling_flow_match_euler_discrete:FlowMatchEulerDiscreteScheduler.step":
        "a44afa78dad951e4452dc0ad650f63e843a5f26be0b36b0e7ccc05032f7c96ff",
}


def source_hash(name: str) -> str:
    """sha256 of the source of "module:qualname"."""
    module_name, qualname = name.split(":")
    target: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return hashlib.sha256(inspect.getsource(target).encode("utf-8")).hexdigest()


def _check_sections(sections: tuple[str, ...]) -> tuple[str, ...]:
    """The sections whose patch installs the block functions: ref_reuse_omni, region_omni or both, in that order."""
    sections = tuple(sections)
    if sections not in ((SECTION,), (_REGION,), (SECTION, _REGION)):
        raise ValueError(f"{SECTION}: the block functions serve {SECTION}, {_REGION} or both, got {sections!r}")
    return sections


def _named(sections: tuple[str, ...]) -> tuple[str, str]:
    """A refusal's prefix and the feature it names: the sections joined by " / ", and their features likewise."""
    return " / ".join(sections), " / ".join(_FEATURES[section] for section in sections)


def check_sources(sections: tuple[str, ...] = (SECTION,)) -> None:
    """Refuse an installed vLLM-Omni / cache-dit whose sources differ from the pinned ones; the error names
    ``sections`` (the sections whose patch is installing the block functions)."""
    label, feature = _named(_check_sections(sections))
    changed = sorted(name for name, pinned in SOURCE_HASHES.items() if source_hash(name) != pinned)
    if changed:
        raise RuntimeError(f"{label}: the installed sources of {changed} differ from the ones the block functions "
                           "were written against (vLLM-Omni 0.26.0, cache-dit 1.3.0, diffusers 0.38.0); refusing "
                           f"{feature}")


def math_check_enabled() -> bool:
    return os.environ.get(MATH_CHECK_ENV) == "1"


# --- the tensor math (compiled per block) ---------------------------------------------------------------------------
def _qkv_sizes(attn: Any) -> tuple[list[int], list[int]]:
    img = [attn.query_num_heads * attn.head_dim] + [attn.kv_num_heads * attn.head_dim] * 2
    txt = [attn.add_query_num_heads * attn.head_dim] + [attn.add_kv_num_heads * attn.head_dim] * 2
    return img, txt


def _rope(attn: Any, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return attn.rope(x, freqs.real.to(x.dtype), freqs.imag.to(x.dtype))


def _reuse_attention(attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor,
                     vid_freqs: torch.Tensor, txt_freqs: torch.Tensor, ref_key: torch.Tensor,
                     ref_value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QwenImageCrossAttention.forward (613-713) on the target rows (hidden_states, vid_freqs of the target), one GPU
    and no masks: the target and text queries attend to [text, target, cached reference] keys and values."""
    img_sizes, txt_sizes = _qkv_sizes(attn)
    img_qkv, _ = attn.to_qkv(hidden_states)
    img_query, img_key, img_value = img_qkv.split(img_sizes, dim=-1)
    txt_qkv, _ = attn.add_kv_proj(encoder_hidden_states)
    txt_query, txt_key, txt_value = txt_qkv.split(txt_sizes, dim=-1)

    img_query = img_query.unflatten(-1, (attn.query_num_heads, attn.head_dim))
    img_key = img_key.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    img_value = img_value.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    txt_query = txt_query.unflatten(-1, (attn.add_query_num_heads, attn.head_dim))
    txt_key = txt_key.unflatten(-1, (attn.add_kv_num_heads, attn.head_dim))
    txt_value = txt_value.unflatten(-1, (attn.add_kv_num_heads, attn.head_dim))

    img_query = _rope(attn, attn.norm_q(img_query), vid_freqs)
    img_key = _rope(attn, attn.norm_k(img_key), vid_freqs)
    txt_query = _rope(attn, attn.norm_added_q(txt_query), txt_freqs)
    txt_key = _rope(attn, attn.norm_added_k(txt_key), txt_freqs)

    seq_len_txt = encoder_hidden_states.shape[1]
    joint_query = torch.cat([txt_query, img_query], dim=1)
    joint_key = torch.cat([txt_key, img_key, ref_key], dim=1)
    joint_value = torch.cat([txt_value, img_value, ref_value], dim=1)
    joint_hidden_states = attn.attn(joint_query, joint_key, joint_value, None)

    joint_hidden_states = joint_hidden_states.flatten(2, 3).to(joint_query.dtype)
    img_attn_output = attn.to_out(joint_hidden_states[:, seq_len_txt:, :])
    txt_attn_output = attn.to_add_out(joint_hidden_states[:, :seq_len_txt, :])
    return img_attn_output, txt_attn_output


def _reuse_math(self: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, temb: torch.Tensor,
                vid_freqs: torch.Tensor, txt_freqs: torch.Tensor, modulate_index: torch.Tensor | None,
                ref_key: torch.Tensor, ref_value: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """QwenImageTransformerBlock.forward (827-900) with the target rows as the image stream."""
    target = hidden_states[:, :n]
    index = None if modulate_index is None else modulate_index[:, :n]
    img_mod_params = self.img_mod(temb)
    if self.zero_cond_t:
        temb = torch.chunk(temb, 2, dim=0)[0]
    txt_mod_params = self.txt_mod(temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    img_scale1, img_shift1, img_gate1 = self._modulate(img_mod1, index)
    img_modulated = self.img_norm1(target, img_scale1, img_shift1)
    txt_scale1, txt_shift1, txt_gate1 = self._modulate(txt_mod1)
    txt_modulated = self.txt_norm1(encoder_hidden_states, txt_scale1, txt_shift1)

    img_attn_output, txt_attn_output = _reuse_attention(self.attn, img_modulated, txt_modulated, vid_freqs[:n],
                                                        txt_freqs, ref_key, ref_value)
    target = target + img_gate1 * img_attn_output
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output

    img_scale2, img_shift2, img_gate2 = self._modulate(img_mod2, index)
    img_modulated2 = self.img_norm2(target, img_scale2, img_shift2)
    target = target + img_gate2 * self.img_mlp(img_modulated2)

    txt_scale2, txt_shift2, txt_gate2 = self._modulate(txt_mod2)
    txt_modulated2 = self.txt_norm2(encoder_hidden_states, txt_scale2, txt_shift2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    if target.dtype == torch.float16:
        target = target.clip(-65504, 65504)
    return encoder_hidden_states, torch.cat([target, hidden_states[:, n:]], dim=1)


def _capture_math(self: Any, hidden_states: torch.Tensor, temb: torch.Tensor, vid_freqs: torch.Tensor,
                  modulate_index: torch.Tensor | None, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference rows' key (after norm_k and RoPE) and value, as the block's attention computes them."""
    reference = hidden_states[:, n:]
    index = None if modulate_index is None else modulate_index[:, n:]
    img_mod1 = self.img_mod(temb).chunk(2, dim=-1)[0]
    img_scale1, img_shift1, _ = self._modulate(img_mod1, index)
    modulated = self.img_norm1(reference, img_scale1, img_shift1)
    attn = self.attn
    img_sizes, _ = _qkv_sizes(attn)
    _, key, value = attn.to_qkv(modulated)[0].split(img_sizes, dim=-1)
    key = key.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    # a copy: the split view would keep the reference rows' whole Q/K/V projection (3x V) alive in the cache
    value = value.unflatten(-1, (attn.kv_num_heads, attn.head_dim)).contiguous()
    return _rope(attn, attn.norm_k(key), vid_freqs[n:]), value


def _compact_attention(attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor,
                       vid_freqs: torch.Tensor, txt_freqs: torch.Tensor, edited: torch.Tensor,
                       cache_key: torch.Tensor, cache_value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QwenImageCrossAttention.forward (613-713) on the edited target rows (hidden_states, vid_freqs of those rows),
    one GPU and no masks: the edited and text queries attend to [text, target, reference] keys and values, the image
    ones the region cache's with the edited rows' live K/V at their own places."""
    img_sizes, txt_sizes = _qkv_sizes(attn)
    img_qkv, _ = attn.to_qkv(hidden_states)
    img_query, img_key, img_value = img_qkv.split(img_sizes, dim=-1)
    txt_qkv, _ = attn.add_kv_proj(encoder_hidden_states)
    txt_query, txt_key, txt_value = txt_qkv.split(txt_sizes, dim=-1)

    img_query = img_query.unflatten(-1, (attn.query_num_heads, attn.head_dim))
    img_key = img_key.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    img_value = img_value.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    txt_query = txt_query.unflatten(-1, (attn.add_query_num_heads, attn.head_dim))
    txt_key = txt_key.unflatten(-1, (attn.add_kv_num_heads, attn.head_dim))
    txt_value = txt_value.unflatten(-1, (attn.add_kv_num_heads, attn.head_dim))

    img_query = _rope(attn, attn.norm_q(img_query), vid_freqs)
    img_key = _rope(attn, attn.norm_k(img_key), vid_freqs)
    txt_query = _rope(attn, attn.norm_added_q(txt_query), txt_freqs)
    txt_key = _rope(attn, attn.norm_added_k(txt_key), txt_freqs)

    seq_len_txt = encoder_hidden_states.shape[1]
    positions = edited + seq_len_txt  # the edited rows' own places among the keys
    joint_query = torch.cat([txt_query, img_query], dim=1)  # [text, edited]
    joint_key = torch.cat([txt_key, cache_key], dim=1)  # a new tensor: [text, target (n), reference (R)]
    joint_key.index_copy_(1, positions, img_key)  # the edited rows' live K; the cache is not written
    joint_value = torch.cat([txt_value, cache_value], dim=1)
    joint_value.index_copy_(1, positions, img_value)
    joint_hidden_states = attn.attn(joint_query, joint_key, joint_value, None)

    joint_hidden_states = joint_hidden_states.flatten(2, 3).to(joint_query.dtype)
    img_attn_output = attn.to_out(joint_hidden_states[:, seq_len_txt:, :])
    txt_attn_output = attn.to_add_out(joint_hidden_states[:, :seq_len_txt, :])
    return img_attn_output, txt_attn_output


def _compact_math(self: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, temb: torch.Tensor,
                  vid_freqs: torch.Tensor, txt_freqs: torch.Tensor, modulate_index: torch.Tensor | None,
                  edited: torch.Tensor, cache_key: torch.Tensor,
                  cache_value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QwenImageTransformerBlock.forward (827-900) with the edited target rows as the image stream; the output's image
    rows are the input's with the edited ones replaced (a new tensor)."""
    target = hidden_states.index_select(1, edited)
    index = None if modulate_index is None else modulate_index.index_select(1, edited)
    img_mod_params = self.img_mod(temb)
    if self.zero_cond_t:
        temb = torch.chunk(temb, 2, dim=0)[0]
    txt_mod_params = self.txt_mod(temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    img_scale1, img_shift1, img_gate1 = self._modulate(img_mod1, index)
    img_modulated = self.img_norm1(target, img_scale1, img_shift1)
    txt_scale1, txt_shift1, txt_gate1 = self._modulate(txt_mod1)
    txt_modulated = self.txt_norm1(encoder_hidden_states, txt_scale1, txt_shift1)

    img_attn_output, txt_attn_output = _compact_attention(self.attn, img_modulated, txt_modulated,
                                                          vid_freqs.index_select(0, edited), txt_freqs, edited,
                                                          cache_key, cache_value)
    target = target + img_gate1 * img_attn_output
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output

    img_scale2, img_shift2, img_gate2 = self._modulate(img_mod2, index)
    img_modulated2 = self.img_norm2(target, img_scale2, img_shift2)
    target = target + img_gate2 * self.img_mlp(img_modulated2)

    txt_scale2, txt_shift2, txt_gate2 = self._modulate(txt_mod2)
    txt_modulated2 = self.txt_norm2(encoder_hidden_states, txt_scale2, txt_shift2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    if target.dtype == torch.float16:
        target = target.clip(-65504, 65504)
    return encoder_hidden_states, hidden_states.index_copy(1, edited, target)


def _capture_rows_math(self: Any, hidden_states: torch.Tensor, temb: torch.Tensor, vid_freqs: torch.Tensor,
                       modulate_index: torch.Tensor | None, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """_capture_math over the image rows ``rows``: their key (after norm_k and RoPE at their positions) and value."""
    selected = hidden_states.index_select(1, rows)
    index = None if modulate_index is None else modulate_index.index_select(1, rows)
    img_mod1 = self.img_mod(temb).chunk(2, dim=-1)[0]
    img_scale1, img_shift1, _ = self._modulate(img_mod1, index)
    modulated = self.img_norm1(selected, img_scale1, img_shift1)
    attn = self.attn
    img_sizes, _ = _qkv_sizes(attn)
    _, key, value = attn.to_qkv(modulated)[0].split(img_sizes, dim=-1)
    key = key.unflatten(-1, (attn.kv_num_heads, attn.head_dim))
    value = value.unflatten(-1, (attn.kv_num_heads, attn.head_dim)).contiguous()
    return _rope(attn, attn.norm_k(key), vid_freqs.index_select(0, rows)), value


# --- the eager entry points -----------------------------------------------------------------------------------------
def _inputs(block: Any, args: tuple, kwargs: dict, sections: tuple[str, ...] = (SECTION,)) -> dict[str, Any]:
    """The block call's arguments by name. ValueError, naming ``sections``, when a mask is set or sequence parallelism
    is on: the reuse and compact attention is the one-GPU, mask-free path (one prompt: the transformer drops an
    all-true text mask, 1193-1194)."""
    if len(args) > len(_PARAMS):
        raise TypeError(f"{SECTION}: the block takes {len(_PARAMS)} arguments, got {len(args)} by position")
    bound = dict(zip(_PARAMS, args))
    for key, value in kwargs.items():
        if key not in _PARAMS or key in bound:
            raise TypeError(f"{SECTION}: unexpected or repeated block argument {key!r}")
        bound[key] = value
    missing = [key for key in _PARAMS if key not in bound and key not in _OPTIONAL]
    if missing:
        raise TypeError(f"{SECTION}: block arguments {missing} missing")
    bound = {**_OPTIONAL, **bound}
    masks = [key for key in _MASKS if bound[key] is not None]
    if masks:
        label, feature = _named(sections)
        raise ValueError(f"{label}: {masks} set; {feature} runs the mask-free joint attention only")
    parallel = getattr(block.attn, "parallel_config", None)
    if parallel is not None and parallel.sequence_parallel_size > 1:
        label, feature = _named(sections)
        raise ValueError(f"{label}: sequence parallelism is on; {feature} runs on one GPU only")
    return bound


def _reuse(math_fn: Callable, block: Any, args: tuple, kwargs: dict, ref_kv: tuple[torch.Tensor, torch.Tensor],
           n: int, sections: tuple[str, ...] = (SECTION,)) -> tuple[torch.Tensor, torch.Tensor]:
    x = _inputs(block, args, kwargs, sections)
    vid_freqs, txt_freqs = x["image_rotary_emb"]
    ref_key, ref_value = ref_kv
    return math_fn(x["hidden_states"], x["encoder_hidden_states"], x["temb"], vid_freqs, txt_freqs,
                   x["modulate_index"], ref_key, ref_value, n)


def _capture(math_fn: Callable, block: Any, args: tuple, kwargs: dict, n: int,
             sections: tuple[str, ...] = (SECTION,)) -> tuple[torch.Tensor, torch.Tensor]:
    x = _inputs(block, args, kwargs, sections)
    return math_fn(x["hidden_states"], x["temb"], x["image_rotary_emb"][0], x["modulate_index"], n)


def reuse_forward(block: Any, args: tuple, kwargs: dict, ref_kv: tuple[torch.Tensor, torch.Tensor],
                  n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The block's output (encoder_hidden_states, hidden_states) from its call's arguments, the first n image rows
    being the target, with the reference K/V of ref_kv instead of the input's reference rows (eager)."""
    return _reuse(MethodType(_reuse_math, block), block, args, kwargs, ref_kv, n)


def capture_forward(block: Any, args: tuple, kwargs: dict, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference K/V of the block's call: (key, value), each [batch, R, kv heads, head dim] (eager)."""
    return _capture(MethodType(_capture_math, block), block, args, kwargs, n)


def _compact(math_fn: Callable, block: Any, args: tuple, kwargs: dict, kv: tuple[torch.Tensor, torch.Tensor],
             edited: torch.Tensor, sections: tuple[str, ...] = (_REGION,)) -> tuple[torch.Tensor, torch.Tensor]:
    if edited.numel() == 0:  # the compiled function never runs with E = 0
        raise RuntimeError(f"{_REGION}: compact needs at least one edited row; an empty edit region passes the "
                           "block's inputs on (the region controller, in eager)")
    x = _inputs(block, args, kwargs, sections)
    vid_freqs, txt_freqs = x["image_rotary_emb"]
    cache_key, cache_value = kv
    return math_fn(x["hidden_states"], x["encoder_hidden_states"], x["temb"], vid_freqs, txt_freqs,
                   x["modulate_index"], edited, cache_key, cache_value)


def _capture_rows(capture_math: Callable, rows_math: Callable, block: Any, args: tuple, kwargs: dict,
                  rows: torch.Tensor | None, cache: tuple[torch.Tensor, torch.Tensor] | None,
                  sections: tuple[str, ...] = (_REGION,)) -> tuple[torch.Tensor, torch.Tensor]:
    x = _inputs(block, args, kwargs, sections)
    hidden_states, temb, vid_freqs, index = (x["hidden_states"], x["temb"], x["image_rotary_emb"][0],
                                             x["modulate_index"])
    if rows is None:
        if cache is not None:
            raise ValueError(f"{_REGION}: the capture of every image row (rows None) makes a new cache; got a cache "
                             "to write into")
        return capture_math(hidden_states, temb, vid_freqs, index, 0)
    if cache is None:
        raise ValueError(f"{_REGION}: the capture of a row set writes into the region cache; got none")
    key, value = rows_math(hidden_states, temb, vid_freqs, index, rows)
    cache_key, cache_value = cache
    cache_key.index_copy_(1, rows, key)
    cache_value.index_copy_(1, rows, value)
    return cache


def compact_forward(block: Any, args: tuple, kwargs: dict, kv: tuple[torch.Tensor, torch.Tensor],
                    edited: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The block's output (encoder_hidden_states, hidden_states) from its call's arguments with the edited target
    rows (``edited``, a non-empty int64 index of the image stream; empty is refused) as the only image queries,
    against the region cache ``kv`` (every image row's K/V, [batch, n + R, kv heads, head dim]) with the edited rows'
    live K/V (eager)."""
    return _compact(MethodType(_compact_math, block), block, args, kwargs, kv, edited)


def capture_rows_forward(block: Any, args: tuple, kwargs: dict, rows: torch.Tensor | None,
                         cache: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The region cache of the block's call (eager): rows None (cache None) every image row's (key, value), each
    [batch, n + R, kv heads, head dim]; else the K/V of the image rows ``rows`` written into ``cache`` in place, which
    is returned."""
    return _capture_rows(MethodType(_capture_math, block), MethodType(_capture_rows_math, block), block, args, kwargs,
                         rows, cache)


def _relative_error(got: torch.Tensor, want: torch.Tensor, base: torch.Tensor | None = None) -> float:
    """||got - want|| / ||want - base|| in fp32; without base / ||want||."""
    want = want.float()
    scale = want if base is None else want - base.float()
    return float(torch.linalg.vector_norm(got.float() - want) / torch.linalg.vector_norm(scale).clamp_min(1e-30))


def _math_check(block: Any, reuse: Callable, capture: Callable, sections: tuple[str, ...] = (SECTION,)) -> Callable:
    """The env-gated check: this block's reuse function with K/V captured from the same input against the original,
    relative to the original's output and to its update (output - input) of the target and text rows."""
    def check(args: tuple, kwargs: dict, n: int, original: Callable) -> dict[str, float]:
        x = _inputs(block, args, kwargs, sections)
        text, image = reuse(args, kwargs, capture(args, kwargs, n), n)
        full_text, full_image = original(*args, **kwargs)
        target, full_target = image[:, :n], full_image[:, :n]
        return {f"{MATH_CHECK_PREFIX}max_rel_err": _relative_error(target, full_target),
                f"{MATH_CHECK_PREFIX}max_rel_err_text": _relative_error(text, full_text),
                f"{MATH_CHECK_PREFIX}max_update_rel_err": _relative_error(target, full_target,
                                                                          x["hidden_states"][:, :n]),
                f"{MATH_CHECK_PREFIX}max_update_rel_err_text": _relative_error(text, full_text,
                                                                               x["encoder_hidden_states"])}

    return check


def _compact_check(block: Any, compact: Callable, capture_rows: Callable,
                   sections: tuple[str, ...] = (_REGION,)) -> Callable:
    """The env-gated check of a compact call: this block's compact function with every image row's K/V captured from
    the same input against the original, relative to the original's output and to its update of the edited and text
    rows (as _math_check)."""
    def check(args: tuple, kwargs: dict, edited: torch.Tensor, original: Callable) -> dict[str, float]:
        x = _inputs(block, args, kwargs, sections)
        text, image = compact(args, kwargs, capture_rows(args, kwargs, None, None), edited)
        full_text, full_image = original(*args, **kwargs)
        rows, full_rows = image.index_select(1, edited), full_image.index_select(1, edited)
        prefix = f"{MATH_CHECK_PREFIX}compact_"
        return {f"{prefix}max_rel_err": _relative_error(rows, full_rows),
                f"{prefix}max_rel_err_text": _relative_error(text, full_text),
                f"{prefix}max_update_rel_err": _relative_error(rows, full_rows,
                                                               x["hidden_states"].index_select(1, edited)),
                f"{prefix}max_update_rel_err_text": _relative_error(text, full_text, x["encoder_hidden_states"])}

    return check


def make_block_fns(block: Any, enforce_eager: bool, sections: tuple[str, ...] = (SECTION,)) -> BlockFns:
    """The block's reuse and capture functions and the region's compact and capture_rows, the tensor math compiled per
    block as region compile does (``torch.compile(MethodType(fn, block), dynamic=True)``) unless enforce_eager (the
    capture of every image row runs the compiled reference capture with n = 0); with the math check on, the checks.
    Their refusals name ``sections``, the sections whose patch installs them (ref_reuse_omni, region_omni or both)."""
    sections = _check_sections(sections)
    reuse_math, capture_math = MethodType(_reuse_math, block), MethodType(_capture_math, block)
    compact_math, rows_math = MethodType(_compact_math, block), MethodType(_capture_rows_math, block)
    if not enforce_eager:
        reuse_math = torch.compile(reuse_math, dynamic=True)
        capture_math = torch.compile(capture_math, dynamic=True)
        compact_math = torch.compile(compact_math, dynamic=True)
        rows_math = torch.compile(rows_math, dynamic=True)

    def reuse(args: tuple, kwargs: dict, ref_kv: tuple[torch.Tensor, torch.Tensor],
              n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _reuse(reuse_math, block, args, kwargs, ref_kv, n, sections)

    def capture(args: tuple, kwargs: dict, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _capture(capture_math, block, args, kwargs, n, sections)

    def compact(args: tuple, kwargs: dict, kv: tuple[torch.Tensor, torch.Tensor],
                edited: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _compact(compact_math, block, args, kwargs, kv, edited, sections)

    def capture_rows(args: tuple, kwargs: dict, rows: torch.Tensor | None,
                     cache: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, torch.Tensor]:
        return _capture_rows(capture_math, rows_math, block, args, kwargs, rows, cache, sections)

    checked = math_check_enabled()
    return BlockFns(reuse, capture, _math_check(block, reuse, capture, sections) if checked else None, compact,
                    capture_rows, _compact_check(block, compact, capture_rows, sections) if checked else None)
