import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from specedit_omni.config import SpecEditConfig
from specedit_omni.resolution import Layout, children, expand, haar_matrix, noise_coefficients
from specedit_omni.selector import select
from specedit_omni.adapters.qwen2511 import unpack_tokens, pack_latent, resize_tokens
from specedit_omni.engine import SpecDenoiseMixin


class ResolutionTests(unittest.TestCase):
    def test_haar_orthogonality_and_noise_roundtrip(self):
        q = haar_matrix('cpu', torch.float64)
        torch.testing.assert_close(q @ q.T, torch.eye(4, dtype=q.dtype))
        grid = (8, 12)
        noise = torch.randn(2, 96, 8)
        coeff = noise_coefficients(noise, grid)
        layout = Layout(grid, torch.ones(24, dtype=torch.bool))
        restored = layout.from_coarse(coeff[:, :, 0], torch.zeros_like(coeff[:, :, 0]), 1., coeff[:, :, 1:])
        torch.testing.assert_close(restored, noise)

    def test_clean_signal_survives_expansion_and_mixed_scatter(self):
        grid = (4, 6)
        selected = torch.tensor([True, False, True, False, False, True])
        layout = Layout(grid, selected)
        coarse = torch.ones(1, 6, 4)*3
        velocity = torch.randn_like(coarse)
        details = torch.randn(1, 6, 3, 4)
        mixed = layout.from_coarse(coarse, velocity, 0., details)
        self.assertEqual(mixed.shape[1], 15)
        full = layout.restore(mixed, torch.zeros_like(mixed), 0., details)
        expected = torch.empty(1, 24, 4)
        expected[:, children(grid, 'cpu').flatten()] = coarse.repeat_interleave(4, dim=1)
        torch.testing.assert_close(full, expected)

    def test_clean_expansion_uses_spatial_latent_not_tiled_packed_patch(self):
        coarse = torch.arange(16.).reshape(1, 4, 4)
        layout = Layout((4, 4), torch.ones(4, dtype=torch.bool))
        actual = layout.from_coarse(coarse, torch.zeros_like(coarse), 0., torch.zeros(1, 4, 3, 4))
        expected = resize_tokens(coarse, (2, 2), (4, 4))
        torch.testing.assert_close(actual, expected)

    def test_noise_covariance_is_not_repeated_coarse_noise(self):
        torch.manual_seed(123)
        coarse = torch.randn(40000, 1, 1)
        details = torch.randn(40000, 1, 3, 1)
        noise = expand(coarse, torch.zeros_like(coarse), 1., details)[:, 0, :, 0]
        covariance = noise.T @ noise / noise.shape[0]
        torch.testing.assert_close(covariance, torch.eye(4), atol=.025, rtol=0)

    def test_packed_latent_roundtrip_and_resize(self):
        x = torch.randn(1, 96, 16)
        torch.testing.assert_close(pack_latent(unpack_tokens(x, (8, 12))), x)
        self.assertEqual(resize_tokens(x, (8, 12), (2, 3)).shape, (1, 6, 16))

    def test_all_fine_rope_identity_and_coarse_unit_magnitude(self):
        phases = torch.arange(24.).reshape(24, 1)/100
        rope = torch.polar(torch.ones_like(phases), phases)
        full = Layout((4, 6), torch.ones(6, dtype=torch.bool))
        torch.testing.assert_close(full.rope(rope), rope)
        coarse = Layout((4, 6), torch.zeros(6, dtype=torch.bool))
        torch.testing.assert_close(coarse.rope(rope).abs(), torch.ones(6, 1))

    def test_selector_refines_changed_parent_and_uniform_coverage(self):
        scores = torch.zeros(8, 8)
        scores[7, 7] = 1
        mask, metrics = select(scores, (8, 8), SpecEditConfig())
        self.assertTrue(mask[-1])
        self.assertTrue(mask[0])
        self.assertEqual(metrics['semantic_cells'], 1)
        with self.assertRaises(ValueError):
            select(scores*float('nan'), (8, 8), SpecEditConfig())

    def test_invalid_config(self):
        for kw in ({'draft_steps': 0}, {'threshold': float('nan')}, {'mode': 'sparse'},
                   {'selection': 'kmeans'}, {'uniform_stride': True}):
            with self.assertRaises(ValueError):
                SpecEditConfig.from_dict(kw)


class FlowMatchEulerDiscreteScheduler:
    def __init__(self, steps=10):
        self.sigmas = torch.linspace(1, 0, steps+1)
        self.index = 0

    def set_begin_index(self, index):
        self.index = index


class Progress:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def update(self): pass


class Native:
    def diffuse(self, *args, **kwargs):
        # Deterministic stand-in for native sampler; checks draft has not advanced it.
        assert self.scheduler.index == 0
        return args[4].clone()


class FakePipeline(SpecDenoiseMixin, Native):
    def __init__(self, **config):
        self.spec_config = SpecEditConfig.from_dict(dict(draft_steps=2, expand_step=2, restore_steps=2, **config))
        self.spec_report = {}
        self.spec_seed = 42
        self.spec_trace = None
        self.spec_adapter = SimpleNamespace(layout=None)
        self.transformer = SimpleNamespace(do_true_cfg=False)
        self.scheduler = FlowMatchEulerDiscreteScheduler()
        self.interrupt = False
        self.vae = None
        self.calls = []

    def progress_bar(self, total): return Progress()

    def prepare_timesteps(self, steps, sigmas, length):
        self.scheduler.sigmas = torch.linspace(1, 0, steps+1)
        return self.scheduler.sigmas[:-1]*1000, steps

    def predict_noise_maybe_with_cfg(self, cfg, scale, pos, neg, norm, count):
        assert cfg and scale == 4 and neg is not None
        assert torch.equal(pos['hidden_states'], neg['hidden_states'])
        self.calls.append(count)
        return pos['hidden_states'][:, :count] * .1

    def scheduler_step_maybe_with_cfg(self, v, t, x, cfg):
        i = self.scheduler.index
        self.scheduler.index += 1
        return x+(self.scheduler.sigmas[i+1]-self.scheduler.sigmas[i])*v


class FakeScorer:
    def __init__(self, *args): pass
    def __call__(self, x): return torch.zeros(x.shape[1])


def run_fake(pipe, x):
    embed = torch.zeros(1, 4, 8)
    return pipe.diffuse(embed, None, embed, None, x, [[(1, 8, 8), (1, 8, 8)]], [4], [4],
                        pipe.scheduler.sigmas[:-1]*1000, True, None, 4,
                        image_latents=torch.zeros_like(x))


class EngineTests(unittest.TestCase):
    @patch('specedit_omni.engine.QwenPerceptualScorer', FakeScorer)
    def test_actual_token_reduction_and_cfg_accounting(self):
        pipe = FakePipeline()
        scheduler = pipe.scheduler
        output = run_fake(pipe, torch.randn(1, 64, 16))
        self.assertEqual(output.shape, (1, 64, 16))
        self.assertIs(pipe.scheduler, scheduler)
        self.assertIsNone(pipe.spec_adapter.layout)
        self.assertEqual(pipe.spec_report['transformer_calls'], 24)
        steps = pipe.spec_report['steps']
        self.assertEqual([s['mode'] for s in steps], ['coarse']*2+['mixed']*6+['restored']*2)
        self.assertEqual([s['target_tokens'] for s in steps], [16]*2+[28]*6+[64]*2)

    @patch('specedit_omni.engine.QwenPerceptualScorer', FakeScorer)
    def test_selector_only_preserves_input_scheduler_and_global_rng(self):
        pipe = FakePipeline(mode='selector_only')
        x = torch.randn(1, 64, 16)
        state = torch.random.get_rng_state().clone()
        sigmas = pipe.scheduler.sigmas.clone()
        output = run_fake(pipe, x)
        torch.testing.assert_close(output, x)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        torch.testing.assert_close(pipe.scheduler.sigmas, sigmas)
        self.assertEqual(pipe.scheduler.index, 0)

    def test_dense_does_not_generate_draft(self):
        pipe = FakePipeline(mode='dense')
        x = torch.randn(1, 64, 16)
        torch.testing.assert_close(run_fake(pipe, x), x)
        self.assertFalse(pipe.calls)

    def test_one_step_worker_warmup_falls_back_to_native(self):
        pipe = FakePipeline()
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(1)
        x = torch.randn(1, 64, 16)
        torch.testing.assert_close(run_fake(pipe, x), x)
        self.assertEqual(pipe.spec_report['fallback'], 'short_schedule')
        self.assertFalse(pipe.calls)

    @patch('specedit_omni.engine.QwenPerceptualScorer', side_effect=RuntimeError('scoring failed'))
    def test_exception_restores_scheduler_and_layout(self, scorer):
        pipe = FakePipeline()
        scheduler = pipe.scheduler
        with self.assertRaisesRegex(RuntimeError, 'scoring failed'):
            run_fake(pipe, torch.randn(1, 64, 16))
        self.assertIs(pipe.scheduler, scheduler)
        self.assertIsNone(pipe.spec_adapter.layout)
        self.assertEqual(scheduler.index, 0)


if __name__ == '__main__':
    unittest.main()
