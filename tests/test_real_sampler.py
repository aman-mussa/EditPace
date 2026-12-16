from __future__ import annotations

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

from editpace.real_sampler import (  # noqa: E402
    RealConfig,
    RealController,
    RealSamplerHook,
    _advance,
    candidate_spans,
    sample,
)


def shifted_sigmas(steps: int, mu: float = 0.9, terminal: float | None = 0.02) -> "torch.Tensor":
    """A Qwen-like schedule: exponential time shift, stretched to `terminal`, then 0."""
    s = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    s = math.exp(mu) / (math.exp(mu) + (1 / s - 1))
    if terminal is not None:
        one_minus = 1 - s
        s = 1 - one_minus / (one_minus[-1] / (1 - terminal))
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


class CandidateSetTest(unittest.TestCase):
    def test_equation_5(self) -> None:
        self.assertEqual(candidate_spans(6), [6, 4, 3])  # the paper's example
        self.assertEqual(candidate_spans(12), [12, 9, 6, 3])
        self.assertEqual(candidate_spans(8), [8, 6, 4, 3])
        self.assertEqual(candidate_spans(4), [4, 3])
        self.assertEqual(candidate_spans(3), [3])
        self.assertEqual(candidate_spans(2), [])

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            RealConfig.from_config({"max_span": 2})
        with self.assertRaises(ValueError):
            RealConfig.from_config({"q_seg": -1})
        with self.assertRaises(ValueError):
            RealConfig.from_config({"tolerance": 1})
        with self.assertRaises(ValueError):
            RealConfig.from_config({"carry": "never"})
        self.assertEqual(RealConfig.from_config({"rule": [3, 12]}).rule, (3, 12))


@unittest.skipIf(torch is None, "torch is required")
class ControllerMatchesAlgorithm1Test(unittest.TestCase):
    def check(self, cfg: RealConfig, steps: int, seed: int = 0) -> RealController:
        sigmas = shifted_sigmas(steps)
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
            (5, 7, 10, 28, 40), (3, 4, 6, 8, 12), ((0.05, 0.1), (0.3, 0.6), (1.0, 2.0), (10.0, 100.0))
        ):
            controller = self.check(RealConfig(max_span=k, q_loc=q_loc, q_seg=q_seg), steps, seed=steps + k)
            accepted += controller.report()["accepted_segments"]
        self.assertGreater(accepted, 0)

    def test_ablations_match_transcription(self) -> None:
        for steps, k in itertools.product((10, 28, 40), (4, 8, 12)):
            self.check(RealConfig(max_span=k, q_loc=1.0, q_seg=2.0, carry="fallback_only"), steps)
            self.check(RealConfig(max_span=k, q_loc=1.0, q_seg=2.0, correction=False), steps)
            self.check(RealConfig(max_span=k, rule=(3, k)), steps)

    def test_force_fallback_is_dense_euler(self) -> None:
        steps = 40
        sigmas = shifted_sigmas(steps)
        f = toy_field()
        x = x0 = torch.randn(4, 16, dtype=torch.bfloat16)
        for j in range(steps):
            x = _advance(x, sigmas, j, j + 1, f(x, float(sigmas[j])))
        got, controller = sample(lambda y, j: f(y, float(sigmas[j])), x0, sigmas,
                                 RealConfig(max_span=12, force_fallback=True))
        self.assertTrue(torch.equal(got, x))
        self.assertEqual(controller.nfe, steps)
        self.assertEqual(controller.eval_indices, list(range(steps)))
        self.assertEqual(len(controller.iterations), steps - 2)  # last two intervals are the tail
        self.assertTrue(all(record["k"] == 1 for record in controller.iterations))

    def test_paper_nfe_counts(self) -> None:
        sigmas = shifted_sigmas(50, terminal=None)
        f = toy_field()
        x0 = torch.randn(2, 16)
        # Rule m:k NFE from the paper's Table 17 / Table 10 (T = 50): 2:12 -> 7, 3:12 -> 8, 3:8 -> 10.
        for rule, nfe in (((2, 12), 7), ((3, 12), 8), ((3, 8), 10), ((2, 24), 5), ((3, 24), 6)):
            _, controller = sample(lambda x, j: f(x, float(sigmas[j])), x0, sigmas,
                                   RealConfig(max_span=rule[1], rule=rule))
            self.assertEqual(controller.nfe, nfe, rule)
        # Accept-everything at T = 40: 0 -> 12 -> 24 -> 36 -> 40 is 1 + 4 evaluations.
        sigmas = shifted_sigmas(40)
        _, controller = sample(lambda x, j: f(x, float(sigmas[j])), x0, sigmas,
                               RealConfig(max_span=12, q_loc=math.inf, q_seg=math.inf))
        self.assertEqual(controller.nfe, 5)
        self.assertEqual(controller.report()["spans"], [12, 12, 12, 4])

    def test_constant_field_accepts_longest_span_and_is_exact(self) -> None:
        sigmas = shifted_sigmas(40)
        c = torch.randn(3, 16)
        x0 = torch.randn(3, 16)
        got, controller = sample(lambda x, j: c.clone(), x0, sigmas, RealConfig(max_span=8, q_loc=0.0, q_seg=0.0))
        self.assertTrue(all(record["r_loc"] == 0.0 for record in controller.iterations))
        self.assertEqual(controller.report()["spans"], [8, 8, 8, 8, 8])
        torch.testing.assert_close(got, x0 + (sigmas[-1] - sigmas[0]) * c, rtol=0, atol=1e-5)

    def test_span_scaled_score(self) -> None:
        sigmas = shifted_sigmas(40)
        controller = RealController(RealConfig(max_span=8, q_loc=1.0, q_seg=1.0))
        controller.begin(sigmas, 40)
        u = torch.ones(10)
        w = torch.ones(10) * 0.9  # r_loc = 0.1
        k, record = controller._select(5, u, w)
        h = float(sigmas[5] - sigmas[6])
        for span, score in record["scores"].items():
            expected = float(sigmas[6] - sigmas[5 + int(span)]) / (h + 1e-8) * record["r_loc"]
            self.assertAlmostEqual(score, expected, places=6)
        self.assertAlmostEqual(record["r_loc"], 0.1, places=6)
        self.assertEqual(k, max(int(s) for s, v in record["scores"].items() if v <= 1.0))


@unittest.skipIf(torch is None, "torch is required")
class AgreementHookTest(unittest.TestCase):
    """The per-decision agree(k, latents) -> k callback a multi-rank run all-reduces through."""

    def setUp(self) -> None:
        self.sigmas = shifted_sigmas(40)
        f = toy_field(seed=3)
        self.f = lambda x, j: f(x, float(self.sigmas[j]))
        self.x0 = torch.randn(4, 16, generator=torch.Generator().manual_seed(4))
        self.cfg = RealConfig(max_span=8, q_loc=0.1, q_seg=0.2)  # spans [8, 1, 6, 1, ...]

    def test_agree_sees_every_decision_and_identity_agree_changes_nothing(self) -> None:
        expected, plain = sample(self.f, self.x0, self.sigmas, self.cfg, agree=None)
        seen: list[tuple[int, tuple[int, ...]]] = []

        def agree(k: int, latents: "torch.Tensor") -> int:
            seen.append((k, tuple(latents.shape)))
            return k

        got, controller = sample(self.f, self.x0, self.sigmas, self.cfg, agree=agree)
        self.assertTrue(torch.equal(got, expected))
        report = controller.report()
        self.assertEqual(report, plain.report())
        self.assertGreater(report["accepted_segments"], 0)  # the field exercises both branches
        self.assertGreater(report["fallbacks"], 0)
        self.assertEqual(len(seen), report["regular_iterations"])
        self.assertEqual([k for k, _ in seen], report["spans"])
        self.assertTrue(all(shape == tuple(self.x0.shape) for _, shape in seen))

    def test_agree_exception_propagates(self) -> None:
        def agree(k: int, latents: "torch.Tensor") -> int:
            raise RuntimeError("disagree")

        with self.assertRaisesRegex(RuntimeError, "disagree"):
            sample(self.f, self.x0, self.sigmas, self.cfg, agree=agree)


@unittest.skipIf(torch is None, "torch is required")
class BarrierTest(unittest.TestCase):
    """Optional barriers (spec 5.9 stage 1, a guidance cut): no accepted segment crosses a barrier and the barrier
    index is evaluated afresh, so ReAL never compares or carries velocities across it."""

    ACCEPT_ALL = {"max_span": 12, "q_loc": math.inf, "q_seg": math.inf}
    CONFIGS = (ACCEPT_ALL, {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5},
               {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25}, {"max_span": 8, "q_loc": 0.1, "q_seg": 0.2},
               {"max_span": 12, "q_loc": 1.0, "q_seg": 2.0, "correction": False})

    def setUp(self) -> None:
        self.sigmas = shifted_sigmas(40)
        self.field = field = toy_field(seed=5)
        self.f = lambda x, j: field(x, float(self.sigmas[j]))
        self.x0 = torch.randn(4, 16, generator=torch.Generator().manual_seed(6))

    def run_real(self, cfg: dict, barriers: tuple[int, ...] | None = None):
        config = RealConfig(**cfg) if barriers is None else RealConfig(**cfg, barriers=barriers)
        return sample(self.f, self.x0, self.sigmas, config)

    def test_barrier_limits_spans_and_evaluates_the_barrier(self) -> None:
        # Without barriers, accept-everything runs 0 -> 12 -> 24 -> 36 -> 40: indices 10 and 20 lie inside segments.
        _, plain = self.run_real(self.ACCEPT_ALL)
        self.assertEqual((plain.report()["spans"], plain.eval_indices), ([12, 12, 12, 4], [0, 1, 13, 25, 37]))
        # With a barrier at 10: 0 -> 10 (cap 10), a fresh start at 10, then 10 -> 22 -> 34 -> 40.
        _, barred = self.run_real(self.ACCEPT_ALL, (10,))
        self.assertEqual((barred.report()["spans"], barred.eval_indices), ([10, 12, 12, 6], [0, 1, 10, 11, 23, 35]))
        crossed = 0
        for cfg, barriers in itertools.product(self.CONFIGS, ((10,), (20,), (10, 20), (5, 17, 30), (38,), (1,))):
            with self.subTest(cfg=cfg, barriers=barriers):
                _, unbarred = self.run_real(cfg)
                crossed += any(r["i"] < b < r["i"] + r["k"] for r in unbarred.iterations for b in barriers)
                _, controller = self.run_real(cfg, barriers)
                report = controller.report()
                for record in report["iterations"]:
                    i, k = record["i"], record["k"]
                    self.assertFalse([b for b in barriers if i < b < i + k], record)  # no accepted segment crosses
                    self.assertLessEqual(i + record["ka"], min([b for b in barriers if b > i] + [40]), record)
                    self.assertNotIn(i + 1, barriers, record)  # no lookahead at a barrier: u and w on one side
                self.assertLessEqual(set(barriers), set(report["eval_indices"]))
                self.assertEqual(report["nfe"], len(report["eval_indices"]))
        self.assertGreater(crossed, 0)  # the barriers changed runs whose segments crossed them

    def test_empty_barriers_are_todays_sampler_bit_for_bit(self) -> None:
        for cfg in self.CONFIGS:
            with self.subTest(cfg=cfg):
                expected, nfe, _, _ = algorithm1(self.field, self.x0, self.sigmas, RealConfig(**cfg))
                default_out, default = self.run_real(cfg)
                empty_out, empty = self.run_real(cfg, ())
                self.assertTrue(torch.equal(empty_out, expected))
                self.assertTrue(torch.equal(empty_out, default_out))
                self.assertEqual(empty.report(), default.report())
                self.assertEqual(empty.nfe, nfe)

    def test_barrier_restarts_real_at_the_barrier(self) -> None:
        """A run with barrier b is two independent ReAL runs, on [0, b] and on [b, T] from x_b, bit for bit: the
        segment that reaches b ends there (no carry across it) and b is a fresh start."""
        for cfg, b in itertools.product(self.CONFIGS, (10, 20, 37)):
            with self.subTest(cfg=cfg, barrier=b):
                got, controller = self.run_real(cfg, (b,))
                x_b, head = sample(self.f, self.x0, self.sigmas[: b + 1], RealConfig(**cfg))
                expected, tail = sample(lambda x, j: self.f(x, j + b), x_b, self.sigmas[b:], RealConfig(**cfg))
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(controller.eval_indices, head.eval_indices + [b + j for j in tail.eval_indices])
                self.assertEqual(controller.report()["spans"], head.report()["spans"] + tail.report()["spans"])

    def test_barrier_config(self) -> None:
        today = {"max_span", "q_loc", "q_seg", "eps_v", "eps_sigma", "carry", "correction", "force_fallback", "rule"}
        self.assertEqual(RealConfig().barriers, ())
        # Without barriers the settings dict is today's: existing traces and backend info stay comparable.
        self.assertEqual(set(RealConfig(max_span=12).to_dict()), today)
        self.assertEqual(set(RealConfig.from_config({"max_span": 12, "barriers": []}).to_dict()), today)
        real = RealConfig.from_config({"max_span": 12, "barriers": [10, 20]})
        self.assertEqual(real.barriers, (10, 20))
        self.assertEqual(real.to_dict()["barriers"], [10, 20])  # a list, as the JSON trace holds it
        self.assertEqual(RealConfig.from_config(real.to_dict()), real)
        for bad in ([0], [-1], [20, 10], [10, 10], [10.0], ["10"], [True], None, 10, "10"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "real_sampler.barriers"):
                    RealConfig.from_config({"barriers": bad})

    def test_barriers_at_or_past_the_end_of_a_run_have_no_effect(self) -> None:
        """A run shorter than a barrier (vLLM-Omni's one-step start-up dummy run through the patched pipeline) ignores
        it; the parent refuses such barriers for real requests (real_omni.validate) and summarize checks them."""
        for cfg in self.CONFIGS:
            for barriers, same_as in (((40,), ()), ((40, 41), ()), ((10, 41), (10,)), ((20, 40), (20,))):
                with self.subTest(cfg=cfg, barriers=barriers):
                    got, controller = self.run_real(cfg, barriers)
                    expected, reference = self.run_real(cfg, same_as)
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(controller.report(), reference.report())
            for steps in (1, 2, 5):  # every barrier past the end: today's sampler on the short grid
                with self.subTest(cfg=cfg, steps=steps):
                    sigmas = shifted_sigmas(steps)
                    f = lambda x, j, s=sigmas: self.field(x, float(s[j]))  # noqa: E731
                    got, controller = sample(f, self.x0, sigmas, RealConfig(**cfg, barriers=(10, 20)))
                    expected, nfe, _, _ = algorithm1(self.field, self.x0, sigmas, RealConfig(**cfg))
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(controller.nfe, nfe)


class _FakeScheduler:
    """Mirrors FlowMatchEulerDiscreteScheduler.step (diffusers 0.38) for the CPU tests."""

    def __init__(self, sigmas: "torch.Tensor") -> None:
        self.sigmas = sigmas
        self.timesteps = sigmas[:-1] * 1000
        self.step_index = None

    def step(self, model_output, timestep, sample, return_dict=True):
        if self.step_index is None:
            self.step_index = 0
        sample = sample.to(torch.float32)
        dt = self.sigmas[self.step_index + 1] - self.sigmas[self.step_index]
        prev = sample + dt * model_output
        self.step_index += 1
        return (prev.to(model_output.dtype),)


class _FakeTransformer:
    def __init__(self, dim: int) -> None:
        gen = torch.Generator().manual_seed(7)
        self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
        self.calls = 0

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=True):
        self.calls += 1
        out = torch.tanh(hidden_states.float() @ self.a + encoder_hidden_states) * (1 + timestep)
        return (out.to(hidden_states.dtype),)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class _FakePipeline:
    """The QwenImageEditPlusPipeline denoising loop: [target; reference] tokens, true CFG, norm rescale."""

    def __init__(self, steps: int, n_target: int = 6, dim: int = 8) -> None:
        self.scheduler = _FakeScheduler(shifted_sigmas(steps))
        self.transformer = _FakeTransformer(dim)
        gen = torch.Generator().manual_seed(3)
        self.latents = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.reference = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.cond, self.uncond = torch.randn(dim, generator=gen), torch.randn(dim, generator=gen)

    def guided(self, latents, t):
        inputs = torch.cat([latents, self.reference], dim=1)
        cond = self.transformer(hidden_states=inputs, timestep=t / 1000, encoder_hidden_states=self.cond,
                                return_dict=False)[0][:, : latents.size(1)]
        neg = self.transformer(hidden_states=inputs, timestep=t / 1000, encoder_hidden_states=self.uncond,
                               return_dict=False)[0][:, : latents.size(1)]
        comb = neg + 4.0 * (cond - neg)
        return comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))

    def __call__(self):
        latents = self.latents
        for t in self.scheduler.timesteps:
            latents = self.scheduler.step(self.guided(latents, t), t, latents, return_dict=False)[0]
        return latents


@unittest.skipIf(torch is None, "torch is required")
class PipelineHookTest(unittest.TestCase):
    backend = {"sampling_params": {"true_cfg_scale": 4.0}}

    def hooked(self, steps: int, **real) -> tuple["torch.Tensor", RealSamplerHook, _FakePipeline]:
        pipe = _FakePipeline(steps)
        hook = RealSamplerHook.from_backend_config({**self.backend, "real_sampler": real}).install(pipe)
        return pipe(), hook, pipe

    def test_force_fallback_is_bit_identical_to_the_plain_loop(self) -> None:
        for steps in (3, 10, 40):
            reference = _FakePipeline(steps)()
            out, hook, pipe = self.hooked(steps, max_span=8, force_fallback=True)
            self.assertTrue(torch.equal(out, reference), steps)
            report = hook.report()
            self.assertEqual(report["nfe"], steps)
            self.assertEqual(report["transformer_forwards"], 2 * steps)
            self.assertNotIn("accounting_error", report)

    def test_hook_matches_generic_sampler_on_the_guided_field(self) -> None:
        for steps, real in itertools.product(
            (10, 28, 40),
            ({"max_span": 8, "q_loc": 0.5, "q_seg": 1.0}, {"max_span": 12, "q_loc": 2.0, "q_seg": 8.0},
             {"max_span": 6, "q_loc": 2.0, "q_seg": 8.0, "carry": "fallback_only"}, {"max_span": 12, "rule": [2, 12]}),
        ):
            out, hook, pipe = self.hooked(steps, **real)
            expected_pipe = _FakePipeline(steps)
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
            if real.get("q_seg") == 8.0 and steps >= 28:
                self.assertLess(controller.nfe, steps)

    def test_hook_resets_between_samples(self) -> None:
        pipe = _FakePipeline(10)
        hook = RealSamplerHook.from_backend_config(
            {**self.backend, "real_sampler": {"max_span": 4, "q_loc": 2.0, "q_seg": 8.0}}).install(pipe)
        first = pipe()
        nfe = hook.report()["nfe"]
        hook.reset()
        pipe.scheduler.step_index = None
        self.assertTrue(torch.equal(pipe(), first))
        self.assertEqual(hook.report()["nfe"], nfe)

    def test_refuses_other_reducers(self) -> None:
        for other in ("cfg_schedule", "ref_reuse"):
            with self.assertRaises(ValueError):
                RealSamplerHook.from_backend_config({**self.backend, "real_sampler": {}, other: {}})



class RealSpecKCastExclusionTest(unittest.TestCase):
    def test_real_and_spec_kalman_refuse_each_other(self) -> None:
        from editpace.real_sampler import RealSamplerHook
        from editpace.spec_kalman import SpecKCastController

        config = {"sampling_params": {"true_cfg_scale": 4.0}, "real_sampler": {}, "spec_kalman": {}}
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            RealSamplerHook.from_backend_config(config)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            SpecKCastController.from_backend_config(config)


if __name__ == "__main__":
    unittest.main()
