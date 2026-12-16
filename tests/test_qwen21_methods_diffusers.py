"""Qwen-Image-2.1 ports against diffusers 0.43 on the CPU: solver schedules, solver arithmetic, and the cache and
ReAL hooks on a 3-block 2.1 transformer that runs the pipeline's prefix-KV-cache loop (step 0 "extract", later
steps "cached"); the tiny model and the loop live in ``tests/qwen21_tiny.py``.

Needs diffusers >= 0.43; skipped without it.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen21_tiny import (D0, EULER_CONFIG, FakePipeline, QwenImage21Transformer2DModel, denoise,  # noqa: E402
                         install, pipeline_grid, tiny_transformer)

if QwenImage21Transformer2DModel is not None:
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift

from editpace.backends.hooks import hooks_for  # noqa: E402
from editpace.backends import qwen21_solvers  # noqa: E402
from editpace.backends.qwen21_solvers import SOLVERS as SOLVER_NAMES  # noqa: E402

SIZES = ((800, 1312), (1024, 1024), (928, 1408))  # (width, height) of target images


def seq_len(width: int, height: int) -> int:
    """Target tokens of a width x height output (QwenImage21Pipeline.prepare_latents, vae_scale_factor 16)."""
    return (2 * (height // 32)) * (2 * (width // 32))


SEQ_LENS = tuple(seq_len(w, h) for w, h in SIZES)  # 4100, 4096, 5104


def needs_diffusers(cls):
    return unittest.skipIf(QwenImage21Transformer2DModel is None, "needs diffusers >= 0.43 (Qwen-Image-2.1)")(cls)


def solver_hook(name: str, steps: int = 40):
    pipeline = FakePipeline()
    config = {**D0, "flow_solver": {"name": name}}
    config["sampling_params"] = {**config["sampling_params"], "num_inference_steps": steps}
    (hook,) = hooks_for(config)
    hook.setup(pipeline)
    return hook, pipeline.scheduler


def solver_scheduler(name: str):
    return solver_hook(name)[1]


def target(width: int, height: int):
    return SimpleNamespace(width=width, height=height)


@needs_diffusers
class SolverScheduleTest(unittest.TestCase):
    def test_every_solver_evaluates_the_model_on_eulers_timesteps(self) -> None:
        for steps in (6, 8, 10, 13, 40):
            for seq_len in SEQ_LENS:
                euler = FlowMatchEulerDiscreteScheduler.from_config(EULER_CONFIG)
                reference = pipeline_grid(euler, steps, seq_len)
                self.assertAlmostEqual(float(euler.sigmas[-2]), 0.02, places=6)  # shift_terminal
                for name in ("euler", "dpmpp_2m", "unipc"):
                    with self.subTest(steps=steps, seq_len=seq_len, solver=name):
                        scheduler = solver_scheduler(name)
                        timesteps = pipeline_grid(scheduler, steps, seq_len)
                        self.assertTrue(torch.equal(timesteps, reference))  # float timesteps, same values
                        sigmas = scheduler.sigmas.to(euler.sigmas)
                        self.assertTrue(torch.equal(sigmas[1:], euler.sigmas[1:]))
                        # the multistep solvers keep log-SNR finite: sigma_0 = 1 - 1e-6 in their own arithmetic
                        self.assertLessEqual(abs(float(sigmas[0] - euler.sigmas[0])), 1.1e-6)
                with self.subTest(steps=steps, seq_len=seq_len, solver="heun"):
                    scheduler = solver_scheduler("heun")
                    timesteps = pipeline_grid(scheduler, steps, seq_len)
                    self.assertEqual(len(timesteps), 2 * steps - 1)
                    self.assertTrue(torch.equal(timesteps[0::2], reference))
                    self.assertTrue(torch.equal(timesteps[1::2], reference[1:]))
                    self.assertTrue(torch.equal(scheduler.sigmas.to(euler.sigmas).unique_consecutive(),
                                                euler.sigmas))

    def test_solvers_report_the_pipeline_config_keys(self) -> None:
        for name in ("heun", "dpmpp_2m", "unipc"):
            with self.subTest(name):
                config = solver_scheduler(name).config
                for key in ("base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift"):
                    self.assertEqual(config.get(key), EULER_CONFIG[key])

    def test_euler_through_the_hook_keeps_eulers_own_update(self) -> None:
        scheduler = solver_scheduler("euler")
        self.assertIsInstance(scheduler, FlowMatchEulerDiscreteScheduler)
        self.assertIs(type(scheduler).step, FlowMatchEulerDiscreteScheduler.step)  # no float32 upcast
        default = FlowMatchEulerDiscreteScheduler.from_config(EULER_CONFIG)
        self.assertEqual({k: v for k, v in dict(scheduler.config).items() if not k.startswith("_")},
                         {k: v for k, v in dict(default.config).items() if not k.startswith("_")})
        self.assertIsNotNone(scheduler.reference)  # the grid comes from the reference scheduler, as for the others
        x1 = torch.randn(1, 16, 8).to(torch.bfloat16)
        plain, _ = solve(FlowMatchEulerDiscreteScheduler.from_config(EULER_CONFIG), 10, x1, gaussian_flow(0.5))
        hooked, _ = solve(scheduler, 10, x1, gaussian_flow(0.5))
        self.assertTrue(torch.equal(hooked, plain))

    def test_every_solver_records_the_default_grid_of_the_image_size(self) -> None:
        for name in SOLVER_NAMES:
            for steps in (6, 13):
                for width, height in SIZES:
                    with self.subTest(solver=name, steps=steps, size=(width, height)):
                        hook, scheduler = solver_hook(name, steps)
                        timesteps = pipeline_grid(scheduler, steps, seq_len(width, height))
                        record = hook.sample_metrics(target(width, height))["flow_solver"]
                        expected_mu = calculate_shift(seq_len(width, height), 256, 8192, 0.5, 0.9)
                        self.assertEqual(record["image_seq_len"], seq_len(width, height))
                        self.assertAlmostEqual(record["mu"], expected_mu, places=12)
                        self.assertEqual(len(record["sigmas"]), steps + 1)
                        self.assertEqual(record["timesteps"], [float(t) for t in timesteps])
                        self.assertEqual(len(record["timesteps"]), qwen21_solvers.evaluations(name, steps))
                        self.assertTrue(record["grid_matches_default"])

    def test_a_shifted_grid_fails_the_run(self) -> None:
        # without max_shift in the solver's config the pipeline falls back to 1.15, so mu and every sigma move
        keys = tuple(k for k in qwen21_solvers.PIPELINE_KEYS if k != "max_shift")
        with mock.patch.object(qwen21_solvers, "PIPELINE_KEYS", keys):
            hook, scheduler = solver_hook("unipc", 8)
        pipeline_grid(scheduler, 8, seq_len(1024, 1024))
        with self.assertRaisesRegex(RuntimeError, "grid"):
            hook.sample_metrics(target(1024, 1024))
        hook, scheduler = solver_hook("unipc", 8)  # right grid, wrong image size: also caught
        pipeline_grid(scheduler, 8, seq_len(800, 1312))
        with self.assertRaisesRegex(RuntimeError, "grid"):
            hook.sample_metrics(target(1024, 1024))

    @unittest.skipUnless(QwenImage21Transformer2DModel is not None and torch.cuda.is_available(), "needs a GPU")
    def test_solver_sigmas_stay_on_the_cpu(self) -> None:
        for name in ("heun", "dpmpp_2m", "unipc"):  # a GPU sigma would sync the device at every evaluation
            with self.subTest(name):
                scheduler = solver_scheduler(name)
                timesteps = pipeline_grid(scheduler, 8, 4096, device="cuda")
                self.assertEqual((scheduler.sigmas.device.type, timesteps.device.type), ("cpu", "cuda"))


def gaussian_flow(scale: float):
    """Rectified flow of N(0, scale^2): x_sigma = (1 - sigma) x0 + sigma eps; exact x(0) = scale * x(1)."""
    def velocity(x, sigma):
        m2 = (1 - sigma) ** 2 * scale ** 2 + sigma ** 2
        return x * (sigma - (1 - sigma) * scale ** 2) / m2
    return velocity


def solve(scheduler, steps: int, x1, velocity, at_sigma: bool = False):
    """Run ``scheduler`` like the pipeline; the velocity sees timestep / 1000 (or the solver's own sigma)."""
    timesteps = pipeline_grid(scheduler, steps, 4096)
    x = x1.clone()
    for i, t in enumerate(timesteps):
        sigma = float(scheduler.sigmas[i]) if at_sigma else float(t) / 1000
        x = scheduler.step(velocity(x.double(), sigma).to(x.dtype), t, x, return_dict=False)[0]
    return x, len(timesteps)


def default_sigmas(steps: int) -> list[float]:
    euler = FlowMatchEulerDiscreteScheduler.from_config(EULER_CONFIG)
    pipeline_grid(euler, steps, 4096)
    return [float(s) for s in euler.sigmas]


def dpmpp_2m(x, sigmas, velocity):
    """DPM-Solver++(2M) written out (arXiv 2211.01095, Alg. 2) for alpha = 1 - sigma, first-order at both ends."""
    previous, h_previous = None, None
    for i in range(len(sigmas) - 1):
        s, t = min(sigmas[i], 1 - 1e-6), sigmas[i + 1]
        x0 = x - s * velocity(x, sigmas[i])
        if t == 0:
            return x0
        h = math.log((1 - t) / t) - math.log((1 - s) / s)
        d = x0 if previous is None else (1 + h / (2 * h_previous)) * x0 - h / (2 * h_previous) * previous
        x = t / s * x - (1 - t) * (math.exp(-h) - 1) * d
        previous, h_previous = x0, h
    return x


def heun(x, sigmas, velocity):
    """Heun's method (EDM Alg. 1 without churn); the last interval, to sigma = 0, is an Euler step."""
    for i in range(len(sigmas) - 1):
        d = velocity(x, sigmas[i])
        predicted = x + (sigmas[i + 1] - sigmas[i]) * d
        x = predicted if sigmas[i + 1] == 0 else x + (sigmas[i + 1] - sigmas[i]) * (
            d + velocity(predicted, sigmas[i + 1])) / 2
    return x


def native_unipc():
    """diffusers' own UniPC, which builds 2.1's grid itself from these settings (timesteps rounded to integers)."""
    from diffusers import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=1000, solver_order=2, prediction_type="flow_prediction", use_flow_sigmas=True,
        flow_shift=1.0, use_dynamic_shifting=True, time_shift_type="exponential", shift_terminal=0.02,
        predict_x0=True, solver_type="bh2", lower_order_final=True, final_sigmas_type="zero")
    scheduler.register_to_config(**{k: EULER_CONFIG[k] for k in ("base_image_seq_len", "max_image_seq_len",
                                                                 "base_shift", "max_shift")})
    return scheduler


@needs_diffusers
class SolverArithmeticTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.x1 = torch.randn(1, 64, 8, dtype=torch.float64)

    def test_solvers_match_independent_implementations_on_the_default_grid(self) -> None:
        for scale in (0.35, 0.8):
            velocity = gaussian_flow(scale)
            for steps in (5, 8, 13):
                sigmas = default_sigmas(steps)
                with self.subTest(scale=scale, steps=steps):
                    x, _ = solve(solver_scheduler("dpmpp_2m"), steps, self.x1, velocity)
                    torch.testing.assert_close(x, dpmpp_2m(self.x1, sigmas, velocity), rtol=0, atol=1e-4)
                    x, evals = solve(solver_scheduler("heun"), steps, self.x1, velocity)
                    self.assertEqual(evals, 2 * steps - 1)
                    torch.testing.assert_close(x, heun(self.x1, sigmas, velocity), rtol=0, atol=1e-4)
                    x, _ = solve(solver_scheduler("unipc"), steps, self.x1, velocity, at_sigma=True)
                    native, _ = solve(native_unipc(), steps, self.x1, velocity, at_sigma=True)
                    torch.testing.assert_close(x, native, rtol=0, atol=1e-4)

    def test_second_order_solvers_converge_faster_than_euler(self) -> None:
        velocity = gaussian_flow(0.35)
        error = {name: float((solve(solver_scheduler(name), 80, self.x1, velocity)[0] - 0.35 * self.x1).abs().max())
                 for name in SOLVER_NAMES}
        for name in ("heun", "dpmpp_2m", "unipc"):
            with self.subTest(name):
                self.assertLess(error[name], error["euler"] / 3)

    def test_solver_state_stays_in_the_latent_dtype(self) -> None:
        for name in ("heun", "dpmpp_2m", "unipc"):
            with self.subTest(name):
                x, _ = solve(solver_scheduler(name), 6, self.x1.to(torch.bfloat16), gaussian_flow(0.5))
                self.assertEqual(x.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(x.float()).all())


@needs_diffusers
class TinyModelTest(unittest.TestCase):
    STEPS = 8

    def reference(self, use_kv_cache: bool = True):
        return denoise(FakePipeline(tiny_transformer()), self.STEPS, use_kv_cache)

    def test_the_kv_cache_loop_matches_the_full_sequence(self) -> None:
        torch.testing.assert_close(self.reference(True), self.reference(False), rtol=1e-4, atol=1e-4)

    def test_first_block_cache_passthrough_is_exact_across_the_prefix_step(self) -> None:
        pipeline, (hook,) = install({"q21_cache": {"kind": "first_block", "threshold": 0.0}}, tiny_transformer())
        hook.reset()
        self.assertTrue(torch.equal(denoise(pipeline, self.STEPS), self.reference()))
        self.assertEqual(hook.sample_metrics(None)["q21_cache"]["full_steps"], self.STEPS)

    def test_first_block_cache_skips_from_step_two_on(self) -> None:
        pipeline, (hook,) = install({"q21_cache": {"kind": "first_block", "threshold": 1e9}}, tiny_transformer())
        hook.reset()
        out = denoise(pipeline, self.STEPS)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.equal(out, self.reference()))
        # step 0 (prefix + target) and step 1 (target only, the first comparable residual) always run in full
        self.assertEqual(hook.sample_metrics(None)["q21_cache"]["full_steps"], 2)
        hook.reset()
        self.assertTrue(torch.equal(denoise(pipeline, self.STEPS), out))  # no state leaks between samples

    def test_taylorseer_lite_forecasts_across_the_prefix_step(self) -> None:
        pipeline, (hook,) = install({"q21_cache": {"kind": "taylorseer_lite", "interval": 1}}, tiny_transformer())
        hook.reset()
        self.assertTrue(torch.equal(denoise(pipeline, self.STEPS), self.reference()))
        self.assertEqual(hook.sample_metrics(None)["q21_cache"]["full_steps"], self.STEPS)
        pipeline, (hook,) = install({"q21_cache": {"kind": "taylorseer_lite", "interval": 3}}, tiny_transformer())
        hook.reset()
        out = denoise(pipeline, self.STEPS)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(hook.sample_metrics(None)["q21_cache"]["full_steps"], len([0, 1, 2, 4, 7]))



if __name__ == "__main__":
    unittest.main()
