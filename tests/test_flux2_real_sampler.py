"""ReAL (arXiv 2609.33202) ported to FLUX.2-klein-base-9B: controller, pipeline wrapper, contract and configs."""
from __future__ import annotations

import contextlib
import itertools
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None

from editpace.flux2.backends.real_sampler import (  # noqa: E402
    PAPER_THRESHOLDS,
    RealConfig,
    RealController,
    RealSamplerHook,
    _advance,
    candidate_spans,
    install_real_sampler,
    sample,
)
from editpace.flux2.common import load_json  # noqa: E402

BASE = PROJECT_ROOT / "configs" / "base"


def flux_sigmas(steps: int, mu: float = 1.15) -> "torch.Tensor":
    """FLUX.2-klein-like schedule: linspace(1, 1/N), exponential time shift (dynamic mu), then 0."""
    s = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    s = math.exp(mu) / (math.exp(mu) + (1 / s - 1))
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)]).to(torch.float32)


def toy_field(dim: int = 16, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
    b = torch.randn(dim, generator=gen)

    def f(x: "torch.Tensor", sigma: float) -> "torch.Tensor":
        return (torch.tanh(x.to(torch.float32) @ a) * (0.5 + sigma) + b * sigma**2).to(x.dtype)

    return f


def algorithm1(f, x0, sigmas, cfg: RealConfig):
    """Direct transcription of Algorithm 1 (always-carry, exact tail) plus the paper's ablations."""
    T = len(sigmas) - 1
    i, carry, nfe, x = 0, None, 0, {0: x0}
    m_regular = fresh_starts = 0
    while i < T:
        if carry is None:
            u = f(x[i], float(sigmas[i]))
            nfe += 1
            fresh_starts += 1
        else:
            u, carry = carry, None
        ka = min(cfg.max_span, T - i)
        z = _advance(x[i], sigmas, i, i + 1, u)
        if ka < 3:
            x[i + 1] = z
            i += 1
            continue
        m_regular += 1
        w = f(z, float(sigmas[i + 1]))
        nfe += 1
        r_loc = math.sqrt(float(((u.float() - w.float()) ** 2).mean())) / (
            math.sqrt(float((u.float() ** 2).mean())) + cfg.eps_v)
        k_star = 1
        h = abs(float(sigmas[i + 1]) - float(sigmas[i]))
        if cfg.rule is not None:
            if i >= cfg.rule[0]:
                k_star = min(cfg.rule[1], ka)
        elif not cfg.force_fallback and r_loc <= cfg.q_loc:
            for k in candidate_spans(ka):
                if abs(float(sigmas[i + k]) - float(sigmas[i + 1])) / (h + cfg.eps_sigma) * r_loc <= cfg.q_seg:
                    k_star = k
                    break
        if k_star == 1:
            x[i + 1] = z
        elif cfg.correction:
            x[i + k_star] = _advance(z, sigmas, i + 1, i + k_star, w)
        else:
            x[i + k_star] = _advance(x[i], sigmas, i, i + k_star, u)
        if k_star == 1 or cfg.carry == "always":
            carry = w
        i += k_star
    return x[T], nfe, m_regular, fresh_starts


class RealConfigTest(unittest.TestCase):
    def test_equation_5_candidate_spans(self) -> None:
        self.assertEqual(candidate_spans(6), [6, 4, 3])
        self.assertEqual(candidate_spans(12), [12, 9, 6, 3])
        self.assertEqual(candidate_spans(8), [8, 6, 4, 3])
        self.assertEqual(candidate_spans(3), [3])
        self.assertEqual(candidate_spans(2), [])

    def test_config_validation(self) -> None:
        for bad in ({"max_span": 2}, {"q_seg": -1}, {"tolerance": 1}, {"carry": "never"}, {"max_span": 4.5},
                    {"rule": [3, 12], "force_fallback": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RealConfig.from_config(bad)
        self.assertEqual(RealConfig.from_config({"rule": [3, 12]}).rule, (3, 12))
        self.assertEqual(RealConfig.from_config({}).to_dict()["max_span"], 12)

    def test_paper_thresholds_are_the_published_editing_setting(self) -> None:
        self.assertEqual(PAPER_THRESHOLDS, {"max_span": 12, "q_loc": 0.05, "q_seg": 0.10})


@unittest.skipIf(torch is None, "torch is required")
class ControllerMatchesAlgorithm1Test(unittest.TestCase):
    def check(self, cfg: RealConfig, steps: int, seed: int = 0) -> RealController:
        sigmas = flux_sigmas(steps)
        f = toy_field(seed=seed)
        x0 = torch.randn(4, 16, generator=torch.Generator().manual_seed(seed + 1))
        expected, nfe, m_regular, fresh = algorithm1(f, x0, sigmas, cfg)
        got, controller = sample(lambda x, j: f(x, float(sigmas[j])), x0, sigmas, cfg)
        self.assertTrue(torch.equal(got, expected), (cfg, steps))
        self.assertEqual(controller.nfe, nfe)
        self.assertEqual(controller.nfe, m_regular + fresh)  # Eq. (6): N = M + F
        self.assertEqual(len(controller.iterations), m_regular)
        return controller

    def test_threshold_grid(self) -> None:
        accepted = 0
        for steps, k, (q_loc, q_seg) in itertools.product(
            (5, 7, 16, 50), (3, 4, 8, 12), ((0.05, 0.1), (0.3, 0.6), (1.0, 2.0), (10.0, 100.0))
        ):
            controller = self.check(RealConfig(max_span=k, q_loc=q_loc, q_seg=q_seg), steps, seed=steps + k)
            accepted += controller.report()["accepted_segments"]
        self.assertGreater(accepted, 0)

    def test_ablations_match_transcription(self) -> None:
        for steps, k in itertools.product((10, 50), (4, 12)):
            self.check(RealConfig(max_span=k, q_loc=1.0, q_seg=2.0, carry="fallback_only"), steps)
            self.check(RealConfig(max_span=k, q_loc=1.0, q_seg=2.0, correction=False), steps)
            self.check(RealConfig(max_span=k, rule=(3, k)), steps)

    def test_force_fallback_is_dense_euler_on_50_steps(self) -> None:
        steps = 50
        sigmas = flux_sigmas(steps)
        f = toy_field()
        x = x0 = torch.randn(4, 16, dtype=torch.bfloat16)
        for j in range(steps):
            x = _advance(x, sigmas, j, j + 1, f(x, float(sigmas[j])))
        got, controller = sample(lambda y, j: f(y, float(sigmas[j])), x0, sigmas,
                                 RealConfig(max_span=12, force_fallback=True))
        self.assertTrue(torch.equal(got, x))
        self.assertEqual(controller.nfe, steps)
        self.assertEqual(controller.eval_indices, list(range(steps)))
        self.assertEqual(len(controller.iterations), steps - 2)  # the last two intervals are the tail
        self.assertTrue(all(record["k"] == 1 for record in controller.iterations))

    def test_paper_rule_nfe_counts_at_50_steps(self) -> None:
        sigmas = flux_sigmas(50)
        f = toy_field()
        x0 = torch.randn(2, 16)
        for rule, nfe in (((2, 12), 7), ((3, 12), 8), ((3, 8), 10)):  # the paper's Table 17 / Table 10
            _, controller = sample(lambda x, j: f(x, float(sigmas[j])), x0, sigmas,
                                   RealConfig(max_span=rule[1], rule=rule))
            self.assertEqual(controller.nfe, nfe, rule)

    def test_constant_field_accepts_longest_span_and_is_exact(self) -> None:
        sigmas = flux_sigmas(50)
        c = torch.randn(3, 16)
        x0 = torch.randn(3, 16)
        got, controller = sample(lambda x, j: c.clone(), x0, sigmas, RealConfig(max_span=12, q_loc=0.0, q_seg=0.0))
        self.assertEqual(controller.report()["spans"], [12, 12, 12, 12])  # 1 + 48 intervals, then a tail of 2
        torch.testing.assert_close(got, x0 + (sigmas[-1] - sigmas[0]) * c, rtol=0, atol=1e-5)


class _FakeScheduler:
    """Mirrors FlowMatchEulerDiscreteScheduler.step (diffusers 0.38, no stochastic sampling) for CPU tests."""

    def __init__(self, sigmas: "torch.Tensor") -> None:
        self.sigmas = sigmas
        self.timesteps = sigmas[:-1] * 1000
        self._step_index = None
        self._begin_index = None

    @property
    def step_index(self):
        return self._step_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def step(self, model_output, timestep, sample, return_dict=True):
        if self._step_index is None:
            self._step_index = self._begin_index or 0
        sample = sample.to(torch.float32)
        dt = self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]
        prev = sample + dt * model_output
        self._step_index += 1
        return (prev.to(model_output.dtype),)


class _FakeTransformer:
    """Flux2Transformer2DModel call signature; a nonlinear map of [target; condition-image] tokens."""

    def __init__(self, dim: int) -> None:
        gen = torch.Generator().manual_seed(7)
        self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
        self.calls = 0
        self.contexts: list[str] = []
        self.dtype = torch.bfloat16

    @contextlib.contextmanager
    def cache_context(self, name: str):
        self.contexts.append(name)
        yield

    def forward(self, hidden_states, timestep, guidance, encoder_hidden_states, txt_ids, img_ids,
                joint_attention_kwargs, return_dict=True):
        self.calls += 1
        out = torch.tanh(hidden_states.float() @ self.a + encoder_hidden_states) * (1 + timestep)
        return (out.to(hidden_states.dtype),)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class _FakeKleinPipeline:
    """The Flux2KleinPipeline denoising loop (diffusers 0.38): cond, then uncond, neg + s * (cond - neg)."""

    def __init__(self, steps: int, guidance_scale: float = 4.0, n_target: int = 6, dim: int = 8) -> None:
        self.scheduler = _FakeScheduler(flux_sigmas(steps))
        self.transformer = _FakeTransformer(dim)
        self.guidance_scale = guidance_scale
        gen = torch.Generator().manual_seed(3)
        self.latents = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.image_latents = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.cond, self.uncond = torch.randn(dim, generator=gen), torch.randn(dim, generator=gen)

    def guided(self, latents, t):
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        model_input = torch.cat([latents, self.image_latents], dim=1).to(self.transformer.dtype)
        common = dict(hidden_states=model_input, timestep=timestep / 1000, guidance=None, txt_ids=None,
                      img_ids=None, joint_attention_kwargs=None, return_dict=False)
        with self.transformer.cache_context("cond"):
            noise_pred = self.transformer(encoder_hidden_states=self.cond, **common)[0]
        noise_pred = noise_pred[:, : latents.size(1):]
        if self.guidance_scale > 1:
            with self.transformer.cache_context("uncond"):
                neg = self.transformer(encoder_hidden_states=self.uncond, **common)[0]
            neg = neg[:, : latents.size(1):]
            noise_pred = neg + self.guidance_scale * (noise_pred - neg)
        return noise_pred

    def __call__(self):
        self.scheduler._step_index = None  # retrieve_timesteps -> set_timesteps resets the index per call
        self.scheduler.set_begin_index(0)
        latents = self.latents
        for t in self.scheduler.timesteps:
            latents = self.scheduler.step(self.guided(latents, t), t, latents, return_dict=False)[0]
        return latents


def sampling(guidance_scale: float = 4.0, **real) -> dict:
    return {"num_inference_steps": 50, "guidance_scale": guidance_scale, "real_sampler": real}


@unittest.skipIf(torch is None, "torch is required")
class KleinPipelineWrapperTest(unittest.TestCase):
    def hooked(self, steps: int, guidance_scale: float = 4.0, **real):
        pipe = _FakeKleinPipeline(steps, guidance_scale)
        hook = install_real_sampler(pipe, sampling(guidance_scale, **real))
        hook.reset()
        return pipe(), hook, pipe

    def test_pass_through_is_bit_identical_to_the_plain_loop(self) -> None:
        for steps in (3, 10, 50):
            reference = _FakeKleinPipeline(steps)()
            out, hook, pipe = self.hooked(steps, max_span=12, force_fallback=True)
            self.assertTrue(torch.equal(out, reference), steps)
            report = hook.report()
            self.assertEqual(report["nfe"], steps)
            self.assertEqual(report["transformer_forwards"], 2 * steps)
            self.assertEqual(report["skipped_transformer_calls"], 0)
            self.assertNotIn("accounting_error", report)

    def test_wrapper_matches_the_generic_sampler_on_the_guided_field(self) -> None:
        for steps, real in itertools.product(
            (16, 50),
            ({"max_span": 12, "q_loc": 0.5, "q_seg": 1.0}, {"max_span": 12, "q_loc": 2.0, "q_seg": 8.0},
             {"max_span": 6, "q_loc": 2.0, "q_seg": 8.0, "carry": "fallback_only"}, {"max_span": 12, "rule": [2, 12]}),
        ):
            out, hook, pipe = self.hooked(steps, **real)
            expected_pipe = _FakeKleinPipeline(steps)
            timesteps = expected_pipe.scheduler.timesteps
            expected, controller = sample(lambda x, j: expected_pipe.guided(x, timesteps[j]),
                                          expected_pipe.latents, expected_pipe.scheduler.sigmas,
                                          RealConfig.from_config(real))
            self.assertTrue(torch.equal(out, expected), (steps, real))
            report = hook.report()
            self.assertEqual(report["nfe"], controller.nfe)
            self.assertEqual(report["transformer_forwards"], 2 * controller.nfe)
            self.assertEqual(report["skipped_transformer_calls"], 2 * (steps - controller.nfe))
            self.assertEqual(pipe.transformer.calls, 2 * controller.nfe)
            self.assertNotIn("accounting_error", report)
            if real.get("q_seg") == 8.0 and steps == 50:
                self.assertLess(controller.nfe, steps)

    def test_one_branch_without_guidance(self) -> None:
        out, hook, pipe = self.hooked(16, guidance_scale=1.0, max_span=12, q_loc=2.0, q_seg=8.0)
        report = hook.report()
        self.assertEqual(report["cfg_branches"], 1)
        self.assertEqual(report["transformer_forwards"], report["nfe"])
        self.assertNotIn("accounting_error", report)

    def test_reset_between_images_reproduces_the_first_image(self) -> None:
        pipe = _FakeKleinPipeline(50)
        hook = install_real_sampler(pipe, sampling(max_span=12, q_loc=2.0, q_seg=8.0))
        hook.reset()
        first = pipe()
        nfe = hook.report()["nfe"]
        hook.reset()
        self.assertTrue(torch.equal(pipe(), first))
        self.assertEqual(hook.report()["nfe"], nfe)
        self.assertEqual(hook.report()["transformer_forwards"], 2 * nfe)

    def test_without_a_real_sampler_config_nothing_is_installed(self) -> None:
        pipe = _FakeKleinPipeline(4)
        forward, step = pipe.transformer.forward, pipe.scheduler.step
        self.assertIsNone(install_real_sampler(pipe, {"num_inference_steps": 4, "guidance_scale": 4.0}))
        self.assertEqual(pipe.transformer.forward, forward)
        self.assertEqual(pipe.scheduler.step, step)

    def test_cannot_be_installed_twice(self) -> None:
        pipe = _FakeKleinPipeline(4)
        hook = RealSamplerHook.from_sampling_params(sampling(max_span=3)).install(pipe)
        with self.assertRaises(RuntimeError):
            hook.install(pipe)


def base_d0() -> dict:
    return load_json(BASE / "d0.json")







if __name__ == "__main__":
    unittest.main()
