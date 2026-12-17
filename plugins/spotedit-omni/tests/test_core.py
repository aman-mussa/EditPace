from __future__ import annotations

from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from spotedit_omni.adapters.qwen2511 import unpack_tokens
from spotedit_omni.config import SpotEditConfig
from spotedit_omni.controller import active_image_indices, reconstruct_velocity
from spotedit_omni.engine import SpotDenoiseMixin
from spotedit_omni.fusion import paper_cache_weight
from spotedit_omni.selector import kmeans2_reuse, select_reuse
from spotedit_omni.state import RequestState
from spotedit_omni.integrations.vllm_omni.attention_qwen_spot import spot_attention


class TupleLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class MiniAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_num_heads = self.kv_num_heads = 2
        self.add_query_num_heads = self.add_kv_num_heads = 2
        self.head_dim = 4
        self.to_qkv = TupleLinear(8, 24)
        self.add_kv_proj = TupleLinear(8, 24)
        self.norm_q = self.norm_k = nn.LayerNorm(4)
        self.norm_added_q = self.norm_added_k = nn.LayerNorm(4)
        self.to_out = nn.Linear(8,8)
        self.to_add_out = nn.Linear(8,8)
        self.lengths = []

    @staticmethod
    def rope(x, cos, sin):
        a,b = x.chunk(2,dim=-1)
        rotated = torch.cat([-b,a],dim=-1)
        return x*cos[None,:,None,:] + rotated*sin[None,:,None,:]

    def attn(self, q,k,v,meta):
        self.lengths.append((q.shape[1],k.shape[1]))
        mask = None if meta is None else meta.attn_mask[:,None,None,:]
        return F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                             v.transpose(1,2), attn_mask=mask).transpose(1,2)


class CoreTests(unittest.TestCase):
    def test_exact_cluster_split(self):
        d = torch.tensor([.01,.03,.02,.8,.7,.9])
        self.assertEqual(kmeans2_reuse(d).tolist(), [True,True,True,False,False,False])

    def test_global_and_all_reuse_guards(self):
        cfg = SpotEditConfig(dilation_radius=0)
        mask,reason = select_reuse(torch.ones(16), (4,4), cfg)
        self.assertFalse(bool(mask.any()))
        self.assertEqual(reason,"insufficient_reuse")
        mask,reason = select_reuse(torch.zeros(16), (4,4), cfg)
        self.assertFalse(bool(mask.any()))
        self.assertEqual(reason,"all_reuse_guard")

    def test_dilation_protects_edit_boundary(self):
        scores = torch.zeros(25); scores[12]=1
        cfg = SpotEditConfig(selector="lpips", dilation_radius=1)
        mask,_ = select_reuse(scores, (5,5), cfg)
        self.assertEqual(int((~mask).sum()),9)

    def test_nonfinite_routes_dense(self):
        mask,reason = select_reuse(torch.tensor([0.,float("nan")]), (1,2), SpotEditConfig())
        self.assertEqual(reason,"nonfinite_scores")
        self.assertFalse(bool(mask.any()))

    def test_velocity_uses_sigma_and_preserves_active_prediction(self):
        x = torch.randn(1,4,8); ref=torch.randn_like(x)
        reuse=torch.tensor([True,False,True,False]); pred=torch.randn(1,2,8)
        velocity=reconstruct_velocity(x,ref,pred,reuse,.37)
        torch.testing.assert_close((x-.37*velocity)[:,reuse],ref[:,reuse])
        torch.testing.assert_close(velocity[:,~reuse],pred)
        self.assertEqual(active_image_indices(reuse,False).tolist(),[1,3,4,5,6,7])

    def test_unpack_roundtrip_and_single_time_axis(self):
        source=torch.arange(1*3*1*4*6).view(1,3,1,4,6)
        packed=source.squeeze(2).view(1,3,2,2,3,2).permute(0,2,4,1,3,5).reshape(1,6,12)
        torch.testing.assert_close(unpack_tokens(packed,(2,3)),source)

    def test_formula_endpoints(self):
        self.assertAlmostEqual(paper_cache_weight(1),0)
        self.assertAlmostEqual(paper_cache_weight(0),1)

    def test_config_rejects_bad_schedule_and_unknown_options(self):
        with self.assertRaises(ValueError): SpotEditConfig.from_dict({"reset_steps":[3]})
        with self.assertRaises(TypeError): SpotEditConfig.from_dict({"unknown":1})

    @torch.no_grad()
    def test_sparse_attention_matches_dense_frozen_context_and_branch_isolation(self):
        torch.manual_seed(13)
        attn=MiniAttention().eval()
        image=torch.randn(1,8,8); text=torch.randn(1,3,8)
        theta=torch.arange(8).float()[:,None].expand(-1,4)/7
        rope=torch.polar(torch.ones_like(theta),theta)
        txtrope=rope[:3]
        mask=torch.tensor([[True,True,False]])
        state=RequestState(output_tokens=4,image_tokens=8,enabled=True)
        cfg=SpotEditConfig()
        def call(x,t,frequency):
            return spot_attention(attn,x,t,frequency,txtrope,encoder_hidden_states_mask=mask,
                                  state=state,layer=0,config=cfg,metadata_factory=SimpleNamespace)
        dense_i,dense_t=call(image,text,rope)
        state.branch="uncond"
        call(image*2,text+1,rope)
        uncond=[v.clone() for v in state.cache[("uncond",0)]]
        state.branch="cond"
        state.active=torch.tensor([0,2]); state.reuse=torch.tensor([False,True,False,True])
        state.full_rope=rope
        sparse_i,sparse_t=call(image[:,state.active],text,rope[state.active])
        torch.testing.assert_close(sparse_i,dense_i[:,state.active],atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(sparse_t,dense_t,atol=2e-6,rtol=2e-5)
        self.assertEqual(attn.lengths[-1],(5,11))
        for before,after in zip(uncond,state.cache[("uncond",0)]):
            torch.testing.assert_close(before,after)
        state.clear(); self.assertFalse(state.cache)


class Scheduler:
    def __init__(self):
        # Deliberately differs from t/1000, to test the actual sigma path.
        self.sigmas=torch.tensor([1.,.7,.4,.1,0.])
        self.index=0
    def set_begin_index(self,i):self.index=i


class Progress:
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def update(self):pass


class DenseParent:
    def diffuse(self,*args,**kwargs):return "native_dense"


class MiniPipeline(SpotDenoiseMixin,DenseParent):
    def __init__(self,cfg):
        self.spot_config=cfg; self.spot_state=RequestState(); self.spot_report={}
        self.scheduler=Scheduler(); self.transformer=SimpleNamespace(); self.vae=None
        self.interrupt=False; self.calls=[]
    def progress_bar(self,total):return Progress()
    def predict_noise(self,**kwargs):
        self.calls.append((self.spot_state.branch,kwargs["hidden_states"].shape[1]))
        return kwargs["hidden_states"]*.1 + (1 if self.spot_state.branch=="cond" else .5)
    def combine_cfg_noise(self,p,n,scale,normalize):
        result=n+scale*(p-n)
        if normalize:result=result*p.norm(dim=-1,keepdim=True)/result.norm(dim=-1,keepdim=True)
        return result
    def scheduler_step_maybe_with_cfg(self,v,t,x,do_cfg):
        i=self.scheduler.index; self.scheduler.index+=1
        return x-(self.scheduler.sigmas[i]-self.scheduler.sigmas[i+1])*v


class FixedScorer:
    def __init__(self,*args):pass
    def __call__(self,x):return torch.tensor([0.,1.,0.,1.])


class LoopTests(unittest.TestCase):
    def run_pipe(self,pipe,shapes=None):
        return pipe.diffuse(torch.ones(1,2,8),None,torch.zeros(1,2,8),None,
                            torch.ones(1,4,8),shapes or [[(1,2,2),(1,2,2)]],
                            [2],[2],torch.tensor([990,650,300,50]),True,None,4.,
                            image_latents=torch.zeros(1,4,8))
    def test_cfg_twice_per_step_reset_and_sigma_restore(self):
        cfg=SpotEditConfig(initial_steps=1,reset_steps=(2,),dilation_radius=0)
        pipe=MiniPipeline(cfg)
        with patch("spotedit_omni.engine.QwenPerceptualScorer",FixedScorer):
            result=self.run_pipe(pipe)
        self.assertEqual(pipe.calls,[(b,n) for n in [8,2,8,2] for b in ["cond","uncond"]])
        torch.testing.assert_close(result[:,[0,2]],torch.zeros(1,2,8),atol=1e-6,rtol=0)
        self.assertEqual(pipe.spot_report["sparse_steps"],2)
        self.assertEqual(pipe.scheduler.index,4)
    def test_dense_passthrough_and_geometry_fallback(self):
        self.assertEqual(self.run_pipe(MiniPipeline(SpotEditConfig(mode="dense"))),"native_dense")
        pipe=MiniPipeline(SpotEditConfig(initial_steps=1,reset_steps=()))
        self.assertEqual(self.run_pipe(pipe,[[(1,2,2),(1,1,4)]]),"native_dense")
        self.assertEqual(pipe.spot_report["fallback"],"reference_geometry_mismatch")
    def test_selector_only_does_not_reduce_or_restore(self):
        pipe=MiniPipeline(SpotEditConfig(mode="selector_only",initial_steps=1,reset_steps=(),dilation_radius=0))
        with patch("spotedit_omni.engine.QwenPerceptualScorer",FixedScorer):
            self.run_pipe(pipe)
        self.assertTrue(all(n==8 for _,n in pipe.calls))
        self.assertFalse(pipe.spot_state.enabled)

    def test_cfg_cache_storage_released_before_native_decode(self):
        pipe = MiniPipeline(SpotEditConfig(initial_steps=1, reset_steps=(), dilation_radius=0))
        references = []
        original_predict = pipe.predict_noise

        def predict(**kwargs):
            key = (pipe.spot_state.branch, 0)
            if key not in pipe.spot_state.cache:
                pair = (torch.zeros(1, 8, 8), torch.zeros(1, 8, 8))
                references.extend(weakref.ref(t) for t in pair)
                pipe.spot_state.cache[key] = pair
            return original_predict(**kwargs)

        pipe.predict_noise = predict
        with patch("spotedit_omni.engine.QwenPerceptualScorer", FixedScorer):
            self.run_pipe(pipe)
        self.assertEqual(len(references), 4)
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(pipe.spot_report["cache_bytes"], 4 * 8 * 8 * 4)
        self.assertTrue(pipe.spot_report["cache_released_before_decode"])
        self.assertEqual(len(pipe.spot_state.steps), 4)
        self.assertFalse(pipe.spot_state.enabled)


if __name__ == "__main__":unittest.main()
