"""FLUX.3 ports against diffusers 0.43 on the CPU: the solver grid and arithmetic, and the cache and guidance hooks on a
tiny FLUX.3 transformer driven by diffusers' own denoising-loop blocks (``tests/flux3_tiny.py``).

These tests need diffusers >= 0.43 (FLUX.3) and skip anywhere else, so a green run without it
does not cover them. CPU only: ``CUDA_VISIBLE_DEVICES="" FLUX3_REQUIRE_DIFFUSERS=1 python -m unittest discover -s tests``.
With ``FLUX3_REQUIRE_DIFFUSERS=1`` a missing diffusers fails the module instead of skipping it.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flux3_tiny import (CFG, SHIFT, CallCounter, Components, Flux3Transformer2DModel, denoise,  # noqa: E402
                        install, requires_unconditional_embeds, set_timesteps, tiny_transformer)

if Flux3Transformer2DModel is not None:
    import torch
    from diffusers import ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler

from editpace.backends.flux3_backend import check_sigmas, expected_sigmas  # noqa: E402
from editpace.backends.flux3_hooks import SOLVERS  # noqa: E402


def needs_diffusers(cls):
    return unittest.skipIf(Flux3Transformer2DModel is None, "needs diffusers >= 0.43 (FLUX.3)")(cls)


def solver(name: str, steps: int):
    components, (hook,) = install(steps, flow_solver={"name": name})
    return hook, components.scheduler


@needs_diffusers
class SolverGridTest(unittest.TestCase):
    def test_every_solver_evaluates_the_model_on_eulers_timesteps(self) -> None:
        for steps in (5, 6, 8, 10, 12, 50):
            euler = FlowMatchEulerDiscreteScheduler(shift=SHIFT)
            reference, _ = set_timesteps(euler, steps)
            for name in SOLVERS:
                with self.subTest(steps=steps, solver=name):
                    _, scheduler = solver(name, steps)
                    timesteps, count = set_timesteps(scheduler, steps)
                    self.assertEqual(count, steps)
                    self.assertTrue(torch.equal(timesteps, reference))  # the transformer sees the same timesteps
                    sigmas = scheduler.sigmas.to(euler.sigmas)
                    self.assertTrue(torch.equal(sigmas[1:], euler.sigmas[1:]))
                    if name == "euler":
                        self.assertEqual(float(sigmas[0]), 1.0)
                    else:  # UniPC keeps log-SNR finite: sigma_0 = 1 - 1e-6 in its own arithmetic
                        self.assertTrue(0 < 1.0 - float(sigmas[0]) <= 1.1e-6)
                    check_sigmas([float(s) for s in scheduler.sigmas], steps, SHIFT)  # the backend's own check

    def test_euler_through_the_hook_is_the_plain_loop_bit_for_bit(self) -> None:
        components, _ = install(6, tiny_transformer(), flow_solver={"name": "euler"})
        self.assertIsInstance(components.scheduler, FlowMatchEulerDiscreteScheduler)
        self.assertIs(type(components.scheduler).step, FlowMatchEulerDiscreteScheduler.step)  # Euler's own update
        self.assertTrue(torch.equal(denoise(components, 6), denoise(Components(tiny_transformer()), 6)))

    def test_unipc_replaces_the_scheduler_and_keeps_the_latent_dtype(self) -> None:
        components, _ = install(6, tiny_transformer(), flow_solver={"name": "unipc"})
        self.assertIsInstance(components.scheduler, UniPCMultistepScheduler)
        self.assertEqual((components.scheduler.config.solver_type, components.scheduler.config.solver_order),
                         ("bh2", 2))
        out = denoise(components, 6)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.equal(out, denoise(Components(tiny_transformer()), 6)))

    def test_every_solver_records_its_grid_and_checks_it_against_plain_sampling(self) -> None:
        for name in SOLVERS:
            for steps in (6, 12):
                with self.subTest(solver=name, steps=steps):
                    hook, scheduler = solver(name, steps)
                    timesteps, _ = set_timesteps(scheduler, steps)
                    record = hook.sample_metrics(None)["flow_solver"]
                    self.assertEqual(record["name"], name)
                    self.assertEqual(len(record["sigmas"]), steps + 1)
                    for got, want in zip(record["sigmas"], expected_sigmas(steps, SHIFT)):
                        self.assertAlmostEqual(got, want, places=6)
                    self.assertEqual(record["timesteps"], [float(t) for t in timesteps])
                    self.assertTrue(record["grid_matches_default"])
                    hook.reset()
                    with self.assertRaisesRegex(RuntimeError, "never set"):
                        hook.sample_metrics(None)

    def test_a_grid_other_than_plain_n_step_sampling_fails_the_run(self) -> None:
        hook, scheduler = solver("unipc", 8)
        set_timesteps(scheduler, 10)  # the pipeline sampled another step count than the config
        with self.assertRaisesRegex(RuntimeError, "grid"):
            hook.sample_metrics(None)
        hook, scheduler = solver("unipc", 8)
        scheduler.reference = FlowMatchEulerDiscreteScheduler(shift=3.0)  # the solver took another shift
        set_timesteps(scheduler, 8)
        with self.assertRaisesRegex(RuntimeError, "grid"):
            hook.sample_metrics(None)

    def test_the_solver_starts_from_the_pipelines_euler_scheduler(self) -> None:
        components = Components()
        components.scheduler = UniPCMultistepScheduler()
        (hook,) = install(6, flow_solver={"name": "unipc"})[1]
        with self.assertRaisesRegex(ValueError, "FlowMatchEulerDiscreteScheduler"):
            hook.setup(components)

    @unittest.skipUnless(Flux3Transformer2DModel is not None and torch.cuda.is_available(), "needs a GPU")
    def test_solver_sigmas_stay_on_the_cpu(self) -> None:
        _, scheduler = solver("unipc", 8)  # a GPU sigma would sync the device at every evaluation
        timesteps, _ = set_timesteps(scheduler, 8, device="cuda")
        self.assertEqual((scheduler.sigmas.device.type, timesteps.device.type), ("cpu", "cuda"))


def gaussian_flow(scale: float):
    """Rectified flow of N(0, scale^2): x_sigma = (1 - sigma) x0 + sigma eps; exact x(0) = scale * x(1)."""
    def velocity(x, sigma):
        m2 = (1 - sigma) ** 2 * scale ** 2 + sigma ** 2
        return x * (sigma - (1 - sigma) * scale ** 2) / m2
    return velocity


def solve(scheduler, steps: int, x1, velocity, at_sigma: bool = False):
    """Run ``scheduler`` like the pipeline; the velocity sees timestep / 1000 (or the solver's own sigma)."""
    timesteps, _ = set_timesteps(scheduler, steps)
    x = x1.clone()
    for i, t in enumerate(timesteps):
        sigma = float(scheduler.sigmas[i]) if at_sigma else float(t) / 1000
        x = scheduler.step(velocity(x.double(), sigma).to(x.dtype), t, x, return_dict=False)[0]
    return x


def native_unipc():
    """diffusers' own UniPC-bh2, building FLUX.3's grid itself from the same linspace sigmas and shift."""
    return UniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2, prediction_type="flow_prediction",
                                   use_flow_sigmas=True, flow_shift=SHIFT, predict_x0=True, solver_type="bh2",
                                   lower_order_final=True, final_sigmas_type="zero")


@needs_diffusers
class SolverArithmeticTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.x1 = torch.randn(1, 64, 8, dtype=torch.float64)

    def test_unipc_matches_diffusers_native_unipc_on_the_same_grid(self) -> None:
        for scale in (0.35, 0.8):
            for steps in (5, 8, 12):
                with self.subTest(scale=scale, steps=steps):
                    velocity = gaussian_flow(scale)
                    ours = solve(solver("unipc", steps)[1], steps, self.x1, velocity, at_sigma=True)
                    torch.testing.assert_close(ours, solve(native_unipc(), steps, self.x1, velocity, at_sigma=True),
                                               rtol=0, atol=1e-4)

    def test_unipc_is_closer_to_the_exact_flow_than_euler_at_the_same_evaluations(self) -> None:
        velocity = gaussian_flow(0.35)
        for steps in (6, 8, 10, 12, 50):
            with self.subTest(steps=steps):
                error = {name: float((solve(solver(name, steps)[1], steps, self.x1, velocity)
                                      - 0.35 * self.x1).abs().max()) for name in SOLVERS}
                self.assertLess(error["unipc"], error["euler"])


@needs_diffusers
class FirstBlockCacheTest(unittest.TestCase):
    STEPS = 6

    def install(self, threshold: float):
        components, (hook,) = install(self.STEPS, tiny_transformer(),
                                      f3_cache={"kind": "first_block", "threshold": threshold})
        return components, hook

    def plain(self):
        return denoise(Components(tiny_transformer()), self.STEPS)

    def test_the_cache_runs_on_the_joint_blocks_and_leaves_the_per_mode_blocks_alone(self) -> None:
        components, hook = self.install(0.1)
        hooked = {name: sorted(module._diffusers_hook.hooks) for name, module in components.transformer.named_modules()
                  if getattr(module, "_diffusers_hook", None) is not None and module._diffusers_hook.hooks}
        self.assertEqual(hooked, {"single_transformer_blocks.0": ["fbc_leader_block_hook"],
                                  "single_transformer_blocks.1": ["fbc_block_hook"],
                                  "single_transformer_blocks.2": ["fbc_block_hook"]})
        self.assertEqual(hook.describe(), {"kind": "first_block", "threshold": 0.1,
                                           "head": "single_transformer_blocks.0", "cached_blocks": 2})

    def test_passthrough_is_the_plain_loop_bit_for_bit(self) -> None:
        components, hook = self.install(0.0)
        self.assertTrue(torch.equal(denoise(components, self.STEPS), self.plain()))
        record = hook.sample_metrics(None)["f3_cache"]
        self.assertEqual(record["full_steps"], {"cond": self.STEPS, "uncond": self.STEPS})
        self.assertEqual(record["pattern"], {"cond": "F" * self.STEPS, "uncond": "F" * self.STEPS})

    def test_each_guidance_branch_keeps_its_own_cache_state(self) -> None:
        components, hook = self.install(1e9)
        out = denoise(components, self.STEPS)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.equal(out, self.plain()))
        record = hook.sample_metrics(None)["f3_cache"]
        # each branch computes its first step in full and then reuses its own residual
        self.assertEqual(record["full_steps"], {"cond": 1, "uncond": 1})
        self.assertEqual(record["pattern"], {"cond": "F" + "R" * (self.STEPS - 1),
                                             "uncond": "F" + "R" * (self.STEPS - 1)})
        states = hook.states._state_cache
        self.assertEqual(set(states), {"cond", "uncond"})
        # the text residuals have the prompt's and the negative prompt's lengths (5 and 3 tokens)
        self.assertEqual([states[b].tail_block_residuals[1].shape[1] for b in ("cond", "uncond")], [5, 3])
        hook.reset()
        self.assertEqual(hook.states._state_cache, {})
        self.assertTrue(torch.equal(denoise(components, self.STEPS), out))  # no state leaks between samples

    def test_one_state_for_both_branches_would_mix_them(self) -> None:
        # the bug class of the released caches: with a shared state the negative branch of step 0 already reuses the
        # conditional residual, whose text part has the prompt's length
        components, hook = self.install(1e9)
        with mock.patch.object(type(hook), "branch", lambda self: "cond"), self.assertRaises(RuntimeError):
            denoise(components, self.STEPS)

    def test_the_branch_follows_the_guider(self) -> None:
        components, hook = self.install(0.0)
        counter = CallCounter(components)
        seen = []
        components.transformer.register_forward_pre_hook(lambda module, args: seen.append(hook.states.context.name))
        denoise(components, 2)
        self.assertEqual(counter.calls, [(0, True), (0, False), (1, True), (1, False)])
        self.assertEqual(seen, ["cond", "uncond", "cond", "uncond"])


@needs_diffusers
class GuidanceScheduleTest(unittest.TestCase):
    STEPS = 8

    def run_schedule(self, ranges):
        components, (hook,) = install(self.STEPS, tiny_transformer(), guidance_schedule={"guided_ranges": ranges})
        counter = CallCounter(components)
        out = denoise(components, self.STEPS)
        return out, hook, counter.calls

    @staticmethod
    def native(start: float = 0.0, stop: float = 1.0):
        components = Components(tiny_transformer())
        components.guider = ClassifierFreeGuidance(guidance_scale=CFG, start=start, stop=stop)
        return denoise(components, GuidanceScheduleTest.STEPS)

    def test_passthrough_is_the_plain_loop_bit_for_bit(self) -> None:
        out, hook, calls = self.run_schedule([[0, self.STEPS]])
        self.assertTrue(torch.equal(out, self.native()))
        self.assertEqual(len(calls), 2 * self.STEPS)
        record = hook.sample_metrics(None)["guidance_schedule"]
        self.assertEqual((record["guided_steps"], record["uncond_forwards"]), (list(range(self.STEPS)), self.STEPS))

    def test_truncation_and_interval_equal_diffusers_own_start_and_stop(self) -> None:
        for ranges, start, stop in (([[0, 4]], 0.0, 0.5), ([[2, 6]], 0.25, 0.75), ([[0, 1]], 0.0, 0.125)):
            with self.subTest(ranges):
                out, hook, calls = self.run_schedule(ranges)
                self.assertTrue(torch.equal(out, self.native(start, stop)))
                (a, b), = ranges
                self.assertEqual([step for step, cond in calls if not cond], list(range(a, b)))
                self.assertEqual(len(calls), self.STEPS + b - a)
                self.assertEqual(hook.sample_metrics(None)["guidance_schedule"]["guided_steps"], list(range(a, b)))

    def test_every_sample_encodes_the_negative_prompt(self) -> None:
        # the text-encoder step asks the guider before the loop whether the negative branch is needed; after a sample
        # the guider still holds its last step (outside [0, 4)), so without a reset the next sample would encode no
        # negative prompt and crash in its first guided step (found in the GPU smoke test)
        components, (hook,) = install(self.STEPS, tiny_transformer(), guidance_schedule={"guided_ranges": [[0, 4]]})
        self.assertTrue(requires_unconditional_embeds(components))
        first = denoise(components, self.STEPS)
        hook.reset()  # the backend resets every hook before every sample
        self.assertTrue(requires_unconditional_embeds(components))
        self.assertTrue(torch.equal(denoise(components, self.STEPS), first))
        self.assertEqual(hook.sample_metrics(None)["guidance_schedule"]["guided_steps"], [0, 1, 2, 3])

    def test_several_ranges(self) -> None:
        out, hook, calls = self.run_schedule([[6, 8], [0, 2]])
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual([step for step, cond in calls if not cond], [0, 1, 6, 7])
        self.assertEqual(hook.expected_forwards(self.STEPS), self.STEPS + 4)

    def test_the_guider_keeps_the_pipeline_config_and_checks_what_ran(self) -> None:
        components, (hook,) = install(self.STEPS, tiny_transformer(), guidance_schedule={"guided_ranges": [[0, 4]]})
        self.assertIsInstance(components.guider, ClassifierFreeGuidance)
        self.assertEqual(dict(components.guider.config), dict(ClassifierFreeGuidance(guidance_scale=CFG).config))
        with self.assertRaisesRegex(RuntimeError, "guidance_schedule"):
            hook.sample_metrics(None)  # nothing ran
        denoise(components, self.STEPS - 2)  # the pipeline ran other steps than the config
        with self.assertRaisesRegex(RuntimeError, "guidance_schedule"):
            hook.sample_metrics(None)
        hook.reset()
        denoise(components, self.STEPS)
        self.assertEqual(hook.sample_metrics(None)["guidance_schedule"]["guided_steps"], [0, 1, 2, 3])

    def test_the_schedule_starts_from_the_pipelines_default_guider(self) -> None:
        components = Components()
        components.guider = ClassifierFreeGuidance(guidance_scale=CFG, stop=0.5)
        (hook,) = install(self.STEPS, guidance_schedule={"guided_ranges": [[0, 4]]})[1]
        with self.assertRaisesRegex(ValueError, "guider"):
            hook.setup(components)


if __name__ == "__main__":
    unittest.main()
