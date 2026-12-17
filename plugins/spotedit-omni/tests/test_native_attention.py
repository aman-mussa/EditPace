"""Run on the target Omni environment; skipped on a CPU-only development setup."""
from __future__ import annotations

import importlib.util
import ast
import os
from pathlib import Path
import unittest

import torch

from test_core import MiniAttention
from spotedit_omni.config import SpotEditConfig
from spotedit_omni.state import RequestState
from spotedit_omni.integrations.vllm_omni.attention_qwen_spot import spot_attention


@unittest.skipUnless(importlib.util.find_spec("vllm_omni"), "native vLLM-Omni not installed")
class NativeAttentionTests(unittest.TestCase):
    @torch.no_grad()
    def test_native_dense_matches_adapter_with_padding(self):
        from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import QwenImageCrossAttention
        from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
        from types import SimpleNamespace
        torch.manual_seed(3)
        module=MiniAttention().eval()
        module.parallel_config=SimpleNamespace(sequence_parallel_size=1)
        image=torch.randn(1,8,8); text=torch.randn(1,3,8)
        theta=torch.arange(8).float()[:,None].expand(-1,4)/7
        rope=torch.polar(torch.ones_like(theta),theta)
        mask=torch.tensor([[True,True,False]])
        native=QwenImageCrossAttention.forward(module,image,text,rope,rope[:3],encoder_hidden_states_mask=mask)
        state=RequestState(enabled=True,output_tokens=4,image_tokens=8)
        adapted=spot_attention(module,image,text,rope,rope[:3],encoder_hidden_states_mask=mask,
                               state=state,layer=0,config=SpotEditConfig(),metadata_factory=AttentionMetadata)
        for a,b in zip(native,adapted):torch.testing.assert_close(a,b,atol=0,rtol=0)


@unittest.skipUnless(os.environ.get("SPOTEDIT_OMNI_SOURCE_ROOT"), "optional reviewed Omni source not supplied")
class ReviewedSourceTests(unittest.TestCase):
    def method(self,class_name,name):
        source=Path(os.environ["SPOTEDIT_OMNI_SOURCE_ROOT"])/"vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py"
        tree=ast.parse(source.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        from types import SimpleNamespace
        from math import prod
        scope={"torch":torch,"AttentionMetadata":SimpleNamespace,"prod":prod}
        code=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),method],type_ignores=[])
        exec(compile(ast.fix_missing_locations(code),str(source),"exec"),scope)
        return scope[name]

    @torch.no_grad()
    def test_reviewed_native_attention_dense_exact(self):
        from types import SimpleNamespace
        torch.manual_seed(4)
        module=MiniAttention().eval(); module.parallel_config=SimpleNamespace(sequence_parallel_size=1)
        image=torch.randn(1,8,8); text=torch.randn(1,3,8)
        theta=torch.arange(8).float()[:,None].expand(-1,4)/7
        rope=torch.polar(torch.ones_like(theta),theta)
        mask=torch.tensor([[True,True,False]])
        native=self.method("QwenImageCrossAttention","forward")(module,image,text,rope,rope[:3],encoder_hidden_states_mask=mask)
        adapted=spot_attention(module,image,text,rope,rope[:3],encoder_hidden_states_mask=mask,
                               state=RequestState(enabled=True,output_tokens=4,image_tokens=8),
                               layer=0,config=SpotEditConfig(),metadata_factory=SimpleNamespace)
        for a,b in zip(native,adapted):torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_zero_cond_modulation_preserves_original_identity(self):
        from types import SimpleNamespace
        module=SimpleNamespace(zero_cond_t=True)
        timestep,indices=self.method("ModulateIndexPrepare","forward")(module,torch.tensor([.7]),[[(1,2,2),(1,2,2)]])
        torch.testing.assert_close(timestep,torch.tensor([.7,0.]))
        # Both generated and reference tokens retained in no-reference-cache mode.
        self.assertEqual(indices.index_select(1,torch.tensor([1,3,4,5,6,7])).tolist(),[[0,0,1,1,1,1]])


if __name__ == "__main__":unittest.main()
