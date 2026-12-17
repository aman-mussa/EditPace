"""Instance-local adapter for Omni's fused QKV QwenImageCrossAttention.

The inactive path calls the original method. Enabled dense steps retain the same
operator order and save normalized, pre-RoPE image K/V for each CFG branch.
"""
from __future__ import annotations

from types import MethodType

import torch

from ...fusion import fuse_in_place


def spot_attention(module, hidden_states, encoder_hidden_states, vid_freqs, txt_freqs,
                   hidden_states_mask=None, encoder_hidden_states_mask=None,
                   *, state, layer, config, metadata_factory):
    image_qkv, _ = module.to_qkv(hidden_states)
    qsize = module.query_num_heads * module.head_dim
    kvsize = module.kv_num_heads * module.head_dim
    iq, ik, iv = image_qkv.split([qsize, kvsize, kvsize], dim=-1)
    text_qkv, _ = module.add_kv_proj(encoder_hidden_states)
    tqsize = module.add_query_num_heads * module.head_dim
    tkvsize = module.add_kv_num_heads * module.head_dim
    tq, tk, tv = text_qkv.split([tqsize, tkvsize, tkvsize], dim=-1)
    iq = module.norm_q(iq.unflatten(-1, (module.query_num_heads, module.head_dim)))
    ik = module.norm_k(ik.unflatten(-1, (module.kv_num_heads, module.head_dim)))
    iv = iv.unflatten(-1, (module.kv_num_heads, module.head_dim))
    tq = module.norm_added_q(tq.unflatten(-1, (module.add_query_num_heads, module.head_dim)))
    tk = module.norm_added_k(tk.unflatten(-1, (module.add_kv_num_heads, module.head_dim)))
    tv = tv.unflatten(-1, (module.add_kv_num_heads, module.head_dim))

    cache_key = (state.branch, layer)
    if state.active is None:
        if cache_key not in state.cache:
            state.cache[cache_key] = (ik.clone(), iv.clone())
        else:
            stored_k, stored_v = state.cache[cache_key]
            stored_k.copy_(ik)
            stored_v.copy_(iv)
        full_freqs = vid_freqs
    else:
        if cache_key not in state.cache:
            raise RuntimeError("Sparse attention was entered without a dense cache refresh")
        stored_k, stored_v = state.cache[cache_key]
        stored_k.index_copy_(1, state.active, ik)
        stored_v.index_copy_(1, state.active, iv)
        if config.fusion == "paper_formula":
            fuse_in_place(stored_k, stored_v, state.reuse, state.output_tokens, state.sigma)
        ik, iv = stored_k, stored_v
        full_freqs = state.full_rope

    iq = module.rope(iq, vid_freqs.real.to(iq.dtype), vid_freqs.imag.to(iq.dtype))
    ik = module.rope(ik, full_freqs.real.to(ik.dtype), full_freqs.imag.to(ik.dtype))
    tq = module.rope(tq, txt_freqs.real.to(tq.dtype), txt_freqs.imag.to(tq.dtype))
    tk = module.rope(tk, txt_freqs.real.to(tk.dtype), txt_freqs.imag.to(tk.dtype))
    query = torch.cat([tq, iq], dim=1)
    key = torch.cat([tk, ik], dim=1)
    value = torch.cat([tv, iv], dim=1)
    metadata = None
    if hidden_states_mask is not None or encoder_hidden_states_mask is not None:
        if hidden_states_mask is not None and hidden_states_mask.shape[1] != ik.shape[1]:
            raise ValueError("Image key padding mask must cover the full KV sequence")
        text_mask = encoder_hidden_states_mask
        if text_mask is None:
            text_mask = torch.ones(tq.shape[:2], dtype=torch.bool, device=tq.device)
        image_mask = hidden_states_mask
        if image_mask is None:
            image_mask = torch.ones(ik.shape[:2], dtype=torch.bool, device=ik.device)
        metadata = metadata_factory(attn_mask=torch.cat([text_mask, image_mask], dim=1))
    output = module.attn(query, key, value, metadata).flatten(2,3).to(query.dtype)
    text_len = encoder_hidden_states.shape[1]
    return module.to_out(output[:,text_len:]), module.to_add_out(output[:,:text_len])


class AttentionAdapters:
    def __init__(self, transformer, state, config):
        from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
        self.originals = []
        for index, block in enumerate(transformer.transformer_blocks):
            module = block.attn
            original = module.forward
            self.originals.append((module, original))

            def forward(this, *args, _index=index, _original=original, **kwargs):
                if not state.enabled:
                    return _original(*args, **kwargs)
                return spot_attention(this, *args, **kwargs, state=state, layer=_index,
                                      config=config, metadata_factory=AttentionMetadata)
            module.forward = MethodType(forward, module)

    def close(self):
        for module, original in self.originals:
            module.forward = original
        self.originals.clear()
