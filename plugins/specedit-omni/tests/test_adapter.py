import unittest
from types import SimpleNamespace

import torch
from torch import nn

from specedit_omni.resolution import Layout
from specedit_omni.integrations.vllm_omni.transformer_qwen_spec import TransformerAdapter


class Rope(nn.Module):
    def forward(self, hidden, shapes, text_lens):
        phases = torch.arange(48.).reshape(48, 1)/100
        return hidden, torch.polar(torch.ones_like(phases), phases), torch.ones(3, 1, dtype=torch.complex64)


class Modulation(nn.Module):
    def forward(self, t, shapes):
        return torch.cat([t, t*0]), torch.tensor([[0]*24+[1]*24], dtype=torch.int)


class AdapterTests(unittest.TestCase):
    def test_mixed_positions_and_condition_identity(self):
        transformer = SimpleNamespace(image_rope_prepare=Rope(), modulate_index_prepare=Modulation())
        adapter = TransformerAdapter(transformer)
        try:
            adapter.layout = Layout((4, 6), torch.tensor([True, False, False, False, False, False]))
            hidden = torch.randn(1, 9+24, 8)
            _, rope, text = transformer.image_rope_prepare(hidden, None, None)
            self.assertEqual(rope.shape, (33, 1))
            original = Rope()(hidden, None, None)[1]
            torch.testing.assert_close(rope[-24:], original[-24:])
            torch.testing.assert_close(rope[:4], original[adapter.layout.fine])
            t, ids = transformer.modulate_index_prepare(torch.tensor([.5]), None)
            self.assertEqual(ids.tolist(), [[0]*9+[1]*24])
            self.assertEqual(t.tolist(), [.5, 0])
            adapter.layout = Layout((4, 6), torch.ones(6, dtype=torch.bool))
            _, full, _ = transformer.image_rope_prepare(torch.randn(1, 48, 8), None, None)
            torch.testing.assert_close(full, original)
        finally:
            adapter.close()
        self.assertFalse(transformer.image_rope_prepare._forward_hooks)
        self.assertFalse(transformer.modulate_index_prepare._forward_hooks)


if __name__ == '__main__': unittest.main()
