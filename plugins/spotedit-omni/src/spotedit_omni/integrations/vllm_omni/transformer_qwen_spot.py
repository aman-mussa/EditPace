from __future__ import annotations

from .attention_qwen_spot import AttentionAdapters


class TransformerAdapter:
    """Retain native blocks and weight names; adapt only routing and attention."""
    def __init__(self, transformer, state, config):
        self.attention = AttentionAdapters(transformer, state, config)

        def rope_hook(module, args, output):
            hidden, image_freqs, text_freqs = output
            state.full_rope = image_freqs
            if state.enabled and state.active is not None:
                image_freqs = image_freqs.index_select(0, state.active)
            return hidden, image_freqs, text_freqs

        def modulation_hook(module, args, output):
            timestep, indices = output
            if state.enabled and state.active is not None and indices is not None:
                indices = indices.index_select(1, state.active)
            return timestep, indices

        self.hooks = [transformer.image_rope_prepare.register_forward_hook(rope_hook),
                      transformer.modulate_index_prepare.register_forward_hook(modulation_hook)]

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.attention.close()
