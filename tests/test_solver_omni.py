"""flow_solver_omni on vLLM-Omni for Qwen-Image-Edit-2511: UniPC-bh2 (order 2, flow prediction) or Euler in place of
the scheduler update of the pipeline's denoising loop (backends/solver_omni.py).

The fake pipeline is test_real_omni's vLLM-Omni-shaped loop (0.26 signatures) with diffusers' own
FlowMatchEulerDiscreteScheduler and the 2511 scheduler config; its forward sets the grid as the pipeline's
prepare_timesteps does (linspace sigmas, mu from the latents' sequence length). The solvers are diffusers' own, so
every test that runs a loop needs diffusers and skips without it (the Mac's system python has none: run this module
with a python that has diffusers). ``SOLVER_OMNI_REQUIRE_DIFFUSERS=1`` makes a
missing diffusers fail the module instead. Settings, refusals and the worker wiring run everywhere.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None
try:
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
except ImportError:  # no diffusers (the Mac's system python)
    if os.environ.get("SOLVER_OMNI_REQUIRE_DIFFUSERS") == "1":
        raise
    FlowMatchEulerDiscreteScheduler = UniPCMultistepScheduler = None

from editpace.backends import compute_reducers, magcache_qwen  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import solver_omni as so  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from editpace.contracts import InferenceRequest  # noqa: E402

from test_real_omni import QWEN_SCHEDULER, _FakeOmniPipeline  # noqa: E402
from test_stack_omni import NEGATIVE, POSITIVE, _TeaCachePipeline  # noqa: E402

HAS_DIFFUSERS = torch is not None and FlowMatchEulerDiscreteScheduler is not None
needs_diffusers = unittest.skipUnless(HAS_DIFFUSERS, "needs torch and diffusers")

N = 10  # the e10 variants
CUT5 = [[0, 5]]  # unipc_e10_c1_int8_cut5
SIZE = (64, 64)  # (width, height) of the backend requests: (64 // 16) * (64 // 16) = 16 packed latent tokens
TOKENS = 16
SCHEDULER_CONFIG = {"_class_name": "FlowMatchEulerDiscreteScheduler", **QWEN_SCHEDULER}
# diffusers' UniPC-bh2 of order 2 with flow prediction: the settings of the 2.1 port (qwen21_solvers), written out
UNIPC = {"num_train_timesteps": 1000, "solver_order": 2, "prediction_type": "flow_prediction", "use_flow_sigmas": True,
         "flow_shift": 1.0, "use_dynamic_shifting": False, "predict_x0": True, "solver_type": "bh2",
         "lower_order_final": True, "final_sigmas_type": "zero"}


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    """diffusers' calculate_shift (pipelines/qwenimage/pipeline_qwenimage_edit_plus.py): the pipeline's mu."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def pipeline_mu(config, seq_len: int) -> float:
    return calculate_shift(seq_len, config.get("base_image_seq_len", 256), config.get("max_image_seq_len", 4096),
                           config.get("base_shift", 0.5), config.get("max_shift", 1.15))


class _PipelineGrid:
    """What the pipeline does before diffuse (prepare_timesteps): linspace sigmas and mu from the latents' sequence
    length, set on its FlowMatchEulerDiscreteScheduler. mu_seq_len replaces that length (a pipeline computing mu from
    another length); scheduler_overrides change the scheduler's config (a grid without the mu shift, another
    shift_terminal)."""

    def use_grid(self, steps: int, scheduler_overrides: dict | None = None, mu_seq_len: int | None = None) -> None:
        self.steps, self.mu_seq_len = steps, mu_seq_len
        self.scheduler = FlowMatchEulerDiscreteScheduler(**{**QWEN_SCHEDULER, **(scheduler_overrides or {})})

    def prepare_timesteps(self, num_inference_steps, sigmas, image_seq_len):
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        self.scheduler.set_timesteps(sigmas=sigmas, device="cpu", mu=pipeline_mu(self.scheduler.config, image_seq_len))
        # as diffusers' Qwen pipelines do before the loop: the first step is index 0 without a timestep lookup, which
        # finds no NaN timestep (the one-step grid; the real class passes it, test_real_omni.OmniClassTest)
        self.scheduler.set_begin_index(0)
        return self.scheduler.timesteps, len(self.scheduler.timesteps)

    def run_request(self, req):
        latents = self.initial_latents
        timesteps, _ = self.prepare_timesteps(self.steps, None, self.mu_seq_len or latents.size(1))
        scale = req.sampling_params.true_cfg_scale
        return self.diffuse(latents, timesteps, scale > 1, scale, True)


class _SolverPipeline(_PipelineGrid, _FakeOmniPipeline):
    """The fake loop on the 2511 scheduler; stepped records what the unwrapped scheduler step received per index
    (t, latents, noise_pred). jump_at steps the pipeline's own scheduler twice once (it falls out of sync)."""

    def __init__(self, steps: int = N, n_target: int = TOKENS, scheduler_overrides: dict | None = None,
                 mu_seq_len: int | None = None, jump_at: int | None = None) -> None:
        super().__init__(steps=steps, n_target=n_target)
        self.use_grid(steps, scheduler_overrides, mu_seq_len)
        self.jump_at = jump_at
        self.stepped: list[tuple] = []

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                      generator=None):
        self.stepped.append((t, latents, noise_pred))
        if self.jump_at is not None and self.scheduler.step_index == self.jump_at:
            self.scheduler.step(noise_pred, t, latents, return_dict=False)
        return super().scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler,
                                                     generator)

    def forward(self, req):
        self.stepped = []
        return self.run_request(req)


class _SolverTeaCachePipeline(_PipelineGrid, _TeaCachePipeline):
    """test_stack_omni's fake TeaCache loop (one state per branch, chosen like vLLM-Omni's hook) on the 2511
    scheduler; stepped as in _SolverPipeline."""

    def __init__(self, steps: int, n_target: int = TOKENS) -> None:
        super().__init__(steps=steps, n_target=n_target)
        self.use_grid(steps)
        self.stepped: list[tuple] = []

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                      generator=None):
        self.stepped.append((t, latents, noise_pred))
        return super().scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler,
                                                     generator)

    def forward(self, req):
        self.tea.reset_state()
        self.calls, self.stepped = [], []
        return self.run_request(req)


def schedule(ranges, steps: int = N) -> CfgSchedule:
    return CfgSchedule.from_config({"uncond_ranges": ranges}, steps)


def in_ranges(ranges) -> list[int]:
    return [step for start, end in ranges for step in range(start, end)]


def patched(name: str = "unipc", steps: int = N, ranges=None, restarts=None, pipeline=None, **pipeline_kwargs):
    """A pipeline with the guidance patch (ranges not None) and the solver patch attached in the worker's order:
    guidance first, the solver last. restarts default to the switches of the guidance mode, as the backend sets."""
    pipeline = _SolverPipeline(steps=steps, **pipeline_kwargs) if pipeline is None else pipeline
    guidance = None if ranges is None else schedule(ranges, steps)
    if guidance is not None:
        go.attach(pipeline, guidance, teacache_branch=isinstance(pipeline, _TeaCachePipeline))
    so.attach(pipeline, so.SolverOmniSettings(name, so.restart_indices(guidance, steps) if restarts is None
                                              else tuple(restarts)))
    return pipeline


def request(trace: Path | None = None, scale: float = 4.0, guidance_trace: Path | None = None) -> SimpleNamespace:
    extra_args = {**(so.trace_extra_args(trace) if trace else {}),
                  **(go.trace_extra_args(guidance_trace) if guidance_trace else {})}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args))


def plain(steps: int = N, **pipeline_kwargs):
    """An unpatched reference pipeline after the pipeline's own grid computation: (pipeline, sigmas, timesteps)."""
    reference = _SolverPipeline(steps=steps, **pipeline_kwargs)
    timesteps, _ = reference.prepare_timesteps(steps, None, reference.initial_latents.size(1))
    return reference, reference.scheduler.sigmas.clone(), timesteps.clone()


def field(reference, guided):
    """f(x, j, t) of the unpatched pipeline: the guided prediction where guided(j), the conditional one elsewhere."""
    def velocity(latents, j, t):
        positive, negative = reference.branch_kwargs(latents, t)
        return type(reference).predict_noise_maybe_with_cfg(reference, guided(j), 4.0, positive, negative, True,
                                                            latents.size(1))
    return velocity


def direct_unipc(velocity, latents, sigmas, timesteps, restarts=(), settings=None, clamp: bool = True):
    """The direct diffusers loop: UniPCMultistepScheduler(**UNIPC) on the pipeline's grid with sigma_0 at most 1 - 1e-6
    and the timesteps the model sees, a new scheduler from every restart index on (as at the start); float32 update,
    latents back in their own dtype. Returns the result and the (latents, velocity) of every index."""
    x, seen = latents, []
    bounds = [0, *restarts, len(timesteps)]
    for start, end in zip(bounds, bounds[1:]):
        scheduler = UniPCMultistepScheduler(**(UNIPC if settings is None else {**UNIPC, **settings}))
        scheduler.set_timesteps(num_inference_steps=len(timesteps) - start)
        segment = sigmas[start:].to(torch.float32).clone()
        if clamp:
            segment[0] = min(float(segment[0]), 1 - 1e-6)
        scheduler.sigmas, scheduler.timesteps = segment, timesteps[start:].clone()
        for j in range(start, end):
            v = velocity(x, j, timesteps[j])
            seen.append((x, v))
            x = scheduler.step(v.float(), timesteps[j], x.float(), return_dict=False)[0].to(x.dtype)
    return x, seen


def replayed(pipeline):
    """The recorded velocities of a patched run, as a velocity field for direct_unipc."""
    return lambda latents, j, t: pipeline.stepped[j][2]


def hook(pipeline):
    return pipeline._flow_solver_omni_hook


def trace_of(pipeline, scale: float = 4.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solver.json"
        pipeline.forward(request(path, scale))
        return so.read_telemetry(path)


@needs_diffusers
class UniPCArithmeticTest(unittest.TestCase):
    """Review focus 1: the patched loop is diffusers' UniPC on the same velocity sequence, bit for bit."""

    def test_the_patched_loop_is_a_direct_diffusers_unipc_loop_bit_for_bit(self) -> None:
        for steps in (8, 10, 12, 40):
            for scale in (4.0, 1.0):
                with self.subTest(steps=steps, scale=scale):
                    pipeline = patched("unipc", steps)
                    got = pipeline.forward(request(scale=scale))
                    reference, sigmas, timesteps = plain(steps)
                    expected, seen = direct_unipc(field(reference, lambda j: scale > 1), reference.initial_latents,
                                                  sigmas, timesteps)
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(got.dtype, torch.bfloat16)
                    # the same velocity sequence at the same timesteps, index by index
                    self.assertEqual(len(pipeline.stepped), steps)
                    for j, ((t, latents, noise_pred), (x, v)) in enumerate(zip(pipeline.stepped, seen)):
                        self.assertTrue(torch.equal(t, timesteps[j]), j)
                        self.assertTrue(torch.equal(latents, x), j)
                        self.assertTrue(torch.equal(noise_pred, v), j)

    def test_another_order_corrector_prediction_or_sigma_clamp_gives_another_result(self) -> None:
        """The bitwise check above is sensitive to each setting of the solver."""
        pipeline = patched("unipc", N)
        got = pipeline.forward(request())
        reference, sigmas, timesteps = plain(N)
        velocity = field(reference, lambda j: True)
        same, _ = direct_unipc(velocity, reference.initial_latents, sigmas, timesteps)
        self.assertTrue(torch.equal(got, same))
        for label, settings in {"order 1": {"solver_order": 1}, "order 3": {"solver_order": 3},
                                "no corrector": {"disable_corrector": list(range(N))}, "bh1": {"solver_type": "bh1"},
                                "v prediction": {"prediction_type": "v_prediction"},
                                "no lower-order final step": {"lower_order_final": False}}.items():
            with self.subTest(label):
                other, _ = direct_unipc(velocity, reference.initial_latents, sigmas, timesteps, settings=settings)
                self.assertFalse(torch.equal(got, other))
        unclamped, _ = direct_unipc(velocity, reference.initial_latents, sigmas, timesteps, clamp=False)
        self.assertFalse(torch.equal(got, unclamped))  # log-SNR is -inf at sigma = 1
        self.assertFalse(torch.equal(got, reference.forward(request())))  # and Euler's update is another one

    def test_the_solver_keeps_its_sigmas_on_the_cpu_with_the_first_clamped(self) -> None:
        pipeline = patched("unipc", N)
        pipeline.forward(request())
        solver, (_, sigmas, timesteps) = hook(pipeline).solver, plain(N)
        self.assertIsInstance(solver, UniPCMultistepScheduler)
        self.assertEqual(solver.sigmas.device.type, "cpu")
        self.assertEqual(float(sigmas[0]), 1.0)
        self.assertEqual(float(solver.sigmas[0]), float(torch.tensor(1 - 1e-6, dtype=torch.float32)))
        self.assertTrue(torch.equal(solver.sigmas[1:], sigmas[1:]))
        self.assertTrue(torch.equal(solver.timesteps, timesteps))  # the grid's float timesteps, not diffusers' integers


@needs_diffusers
class EulerIdentityTest(unittest.TestCase):
    """euler through the patch path is the unpatched loop, bit for bit (the CPU half of the v0:default identity)."""

    def test_euler_through_the_patch_is_the_unpatched_loop(self) -> None:
        for steps in (40, 10, 8):
            for scale in (4.0, 1.0):
                with self.subTest(steps=steps, scale=scale):
                    expected = _SolverPipeline(steps=steps).forward(request(scale=scale))
                    pipeline = patched("euler", steps)
                    got = pipeline.forward(request(scale=scale))
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(pipeline.scheduler.step_index, steps)  # the pipeline's own scheduler kept in step
                    solver = hook(pipeline).solver
                    self.assertIs(type(solver), FlowMatchEulerDiscreteScheduler)
                    self.assertIsNot(solver, pipeline.scheduler)  # a copy of the grid, not the pipeline's scheduler

    def test_euler_with_guidance_truncation_is_the_truncation_alone(self) -> None:
        for ranges in (CUT5, [[0, 3], [6, 8]], [[0, N]], []):
            with self.subTest(ranges=ranges):
                alone = _SolverPipeline()
                go.attach(alone, schedule(ranges))
                expected = alone.forward(request())
                pipeline = patched("euler", N, ranges=ranges)
                self.assertTrue(torch.equal(pipeline.forward(request()), expected))
                self.assertEqual(pipeline._guidance_omni_hook.report()["uncond_indices"], in_ranges(ranges))


@needs_diffusers
class GridTest(unittest.TestCase):
    """Review focus 2: every request records its grid; a grid other than plain N-step sampling is refused."""

    def test_the_trace_records_the_requests_grid_and_timesteps(self) -> None:
        telemetry = trace_of(patched("unipc", N))
        report = telemetry["report"]
        _, sigmas, timesteps = plain(N)
        self.assertEqual(telemetry["status"], "passed")
        self.assertEqual(telemetry["settings"], {"name": "unipc", "restarts": []})
        self.assertEqual((report["name"], report["solver_class"]), ("unipc", "UniPCMultistepScheduler"))
        self.assertEqual(report["image_seq_len"], TOKENS)
        self.assertEqual(report["mu"], calculate_shift(TOKENS, 256, 8192, 0.5, 0.9))
        self.assertEqual(report["sigmas"], [float(s) for s in sigmas])
        self.assertEqual(report["timesteps"], [float(t) for t in timesteps])
        self.assertEqual((report["steps"], report["restarts"], report["world_size"]), (N, [], 1))
        expected = so.expected_grid(SCHEDULER_CONFIG, N, *SIZE)
        summary = so.summarize(telemetry, so.SolverOmniSettings("unipc"), expected, 1)
        self.assertEqual(summary, {
            "name": "unipc", "solver_class": "UniPCMultistepScheduler", "image_seq_len": TOKENS, "mu": report["mu"],
            "sigmas": report["sigmas"], "timesteps": report["timesteps"], "restarts": [], "steps": N, "world_size": 1,
            "grid_matches_default": True})

    def test_the_backend_grid_is_the_pipelines_plain_grid(self) -> None:
        for steps in (8, 10, 12, 40):
            for tokens in (TOKENS, 4096, 4056):
                with self.subTest(steps=steps, tokens=tokens):
                    euler = FlowMatchEulerDiscreteScheduler(**QWEN_SCHEDULER)
                    euler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device="cpu",
                                        mu=calculate_shift(tokens, 256, 8192, 0.5, 0.9))
                    grid = so.plain_grid(SCHEDULER_CONFIG, steps, tokens)
                    self.assertEqual(grid["mu"], calculate_shift(tokens, 256, 8192, 0.5, 0.9))
                    self.assertEqual(grid["sigmas"], [float(s) for s in euler.sigmas])
                    self.assertEqual(grid["timesteps"], [float(t) for t in euler.timesteps])
                    self.assertAlmostEqual(grid["sigmas"][-2], 0.02, places=6)  # shift_terminal
        self.assertEqual(so.expected_grid(SCHEDULER_CONFIG, N, 1024, 1024)["image_seq_len"], 4096)

    def test_a_grid_other_than_plain_n_step_sampling_is_refused(self) -> None:
        expected = so.expected_grid(SCHEDULER_CONFIG, N, *SIZE)
        settings = so.SolverOmniSettings("unipc")
        cases = {
            "no mu shift": ({"scheduler_overrides": {"use_dynamic_shifting": False}}, "sigma grid differs"),
            "another shift terminal": ({"scheduler_overrides": {"shift_terminal": 0.05}}, "sigma grid differs"),
            "no shift terminal": ({"scheduler_overrides": {"shift_terminal": None}}, "sigma grid differs"),
            "mu from another length": ({"mu_seq_len": 2 * TOKENS}, "sigma grid differs"),
            "another image size": ({"n_target": 4 * TOKENS}, rf"latent sequence length {4 * TOKENS} != {TOKENS}"),
        }
        for label, (kwargs, pattern) in cases.items():
            with self.subTest(label):
                telemetry = trace_of(patched("unipc", N, **kwargs))
                with self.assertRaisesRegex(RuntimeError, f"{so.SECTION} trace refused: .*{pattern}"):
                    so.summarize(telemetry, settings, expected, 1)
        with self.assertRaisesRegex(RuntimeError, f"{so.SECTION} trace refused: .*8 scheduler steps, plain sampling "
                                                  f"has {N}"):
            so.summarize(trace_of(patched("unipc", 8)), settings, expected, 1)

    def test_a_trace_from_other_settings_or_another_world_size_is_refused(self) -> None:
        expected = so.expected_grid(SCHEDULER_CONFIG, N, *SIZE)
        unipc = trace_of(patched("unipc", N))
        with mock.patch.object(so.omni_patch, "distributed", return_value=(0, 2)):
            two_ranks = trace_of(patched("unipc", N))
        for telemetry, settings, gpus, pattern in (
                (unipc, so.SolverOmniSettings("euler"), 1, "settings"),
                (unipc, so.SolverOmniSettings("unipc", (5,)), 1, "settings"),
                (unipc, so.SolverOmniSettings("unipc"), 2, "world size 1 != num_gpus 2"),
                (two_ranks, so.SolverOmniSettings("unipc"), 1, "world size 2 != num_gpus 1")):
            with self.subTest(pattern, settings=settings):
                with self.assertRaisesRegex(RuntimeError, f"{so.SECTION} trace refused: .*{pattern}"):
                    so.summarize(telemetry, settings, expected, gpus)
        edited = {**unipc, "report": {**unipc["report"], "restarts": [5]}}
        with self.assertRaisesRegex(RuntimeError, r"restarts \[5\] != \[\]"):
            so.summarize(edited, so.SolverOmniSettings("unipc"), expected, 1)

    def test_read_telemetry_refuses_missing_or_failed_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, f"{so.SECTION} worker telemetry missing"):
                so.read_telemetry(path)
            path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                so.read_telemetry(path)


@needs_diffusers
class RestartTest(unittest.TestCase):
    """Review focus 3: with guidance truncation the multistep history restarts at every switch of the guidance mode
    (a fresh UniPC on the rest of the grid: no corrector with the prediction before the switch, a first-order step),
    and only there."""

    def test_the_history_restarts_at_every_switch(self) -> None:
        for ranges, restarts in ((CUT5, [5]), ([[2, 5]], [2, 5]), ([[0, 3], [6, 8]], [3, 6, 8])):
            with self.subTest(ranges=ranges):
                pipeline = patched("unipc", N, ranges=ranges)
                got = pipeline.forward(request())
                reference, sigmas, timesteps = plain(N)
                guided = set(in_ranges(ranges))
                velocity = field(reference, lambda j: j in guided)
                expected, seen = direct_unipc(velocity, reference.initial_latents, sigmas, timesteps, restarts)
                self.assertTrue(torch.equal(got, expected))
                for j, ((_, latents, noise_pred), (x, v)) in enumerate(zip(pipeline.stepped, seen)):
                    self.assertTrue(torch.equal(latents, x) and torch.equal(noise_pred, v), j)
                # without the restart the multistep update would mix guided and conditional predictions
                mixed, _ = direct_unipc(velocity, reference.initial_latents, sigmas, timesteps)
                self.assertFalse(torch.equal(got, mixed))
                self.assertEqual(hook(pipeline).report()["restarts"], restarts)
                self.assertEqual(pipeline._guidance_omni_hook.report()["uncond_indices"], sorted(guided))
                # the solver after the last switch runs on the rest of the grid
                self.assertTrue(torch.equal(hook(pipeline).solver.timesteps, timesteps[restarts[-1]:]))

    def test_no_switch_no_restart(self) -> None:
        reference, sigmas, timesteps = plain(N)
        for ranges, guided in (([[0, N]], True), ([], False), ([[0, 3], [3, N]], True)):  # adjacent ranges: no switch
            with self.subTest(ranges=ranges):
                pipeline = patched("unipc", N, ranges=ranges)
                got = pipeline.forward(request())
                expected, _ = direct_unipc(field(reference, lambda j: guided), reference.initial_latents, sigmas,
                                           timesteps)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(hook(pipeline).report()["restarts"], [])
        # a restart where the mode does not switch would change the result, so the check above would see it
        forced = patched("unipc", N, ranges=[[0, N]], restarts=[5]).forward(request())
        full, _ = direct_unipc(field(reference, lambda j: True), reference.initial_latents, sigmas, timesteps)
        self.assertFalse(torch.equal(forced, full))

    def test_euler_restarts_change_nothing(self) -> None:
        alone = _SolverPipeline()
        go.attach(alone, schedule(CUT5))
        expected = alone.forward(request())
        pipeline = patched("euler", N, ranges=CUT5)
        self.assertTrue(torch.equal(pipeline.forward(request()), expected))
        self.assertEqual(hook(pipeline).report()["restarts"], [5])


@needs_diffusers
class PerRequestTest(unittest.TestCase):
    """Review focus 4: every request builds its own solver; nothing carries over to the next request."""

    def test_every_request_builds_a_fresh_solver(self) -> None:
        for name in so.SOLVERS:
            for ranges in (None, CUT5):
                with self.subTest(name=name, ranges=ranges):
                    pipeline = patched(name, N, ranges=ranges)
                    state, begin = hook(pipeline), hook(pipeline).begin
                    solvers = []  # the solver each request starts with, at grid index 0

                    def spy(*args, begin=begin, state=state, solvers=solvers):
                        begin(*args)
                        solvers.append(state.solver)

                    state.begin = spy
                    with tempfile.TemporaryDirectory() as tmp:
                        first_trace, second_trace = Path(tmp) / "first.json", Path(tmp) / "second.json"
                        first = pipeline.forward(request(first_trace))
                        second = pipeline.forward(request(second_trace))
                        self.assertEqual(first_trace.read_text(encoding="utf-8"),
                                         second_trace.read_text(encoding="utf-8"))
                    self.assertEqual(len(solvers), 2)
                    self.assertIsNot(solvers[1], solvers[0])
                    self.assertTrue(torch.equal(first, second))

    def test_requests_with_other_step_counts_on_one_pipeline_are_each_their_own_loop(self) -> None:
        pipeline = patched("unipc", N)
        for steps in (N, 8, 12, N):
            with self.subTest(steps=steps):
                pipeline.steps = steps
                got = pipeline.forward(request())
                reference, sigmas, timesteps = plain(steps)
                expected, _ = direct_unipc(field(reference, lambda j: True), reference.initial_latents, sigmas,
                                           timesteps)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(hook(pipeline).report()["steps"], steps)

    def test_a_request_after_a_failed_one_starts_fresh(self) -> None:
        clean = patched("unipc", N).forward(request())
        pipeline = patched("unipc", N)
        pipeline.fail_at_call = 7  # step 3's negative branch
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())
        pipeline.fail_at_call = None
        self.assertTrue(torch.equal(pipeline.forward(request()), clean))

    def test_a_partial_loop_writes_no_trace_and_raises(self) -> None:
        pipeline = patched("unipc", N)
        pipeline.stop_after = N - 1
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, f"{so.SECTION} saw {N - 1} of {N} scheduler steps"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())

    def test_a_scheduler_out_of_step_or_a_loop_without_a_request_reset_raises(self) -> None:
        with self.assertRaisesRegex(RuntimeError, f"scheduler step_index 4 != {so.SECTION} index 3"):
            patched("unipc", N, jump_at=2).forward(request())
        pipeline = patched("unipc", N)
        pipeline.forward(request())
        timesteps, _ = pipeline.prepare_timesteps(N, None, TOKENS)  # a second loop outside forward: no reset
        with self.assertRaisesRegex(RuntimeError, f"{so.SECTION}: a new denoising loop began at index {N}"):
            pipeline.diffuse(pipeline.initial_latents, timesteps, True, 4.0, True)

    def test_attach_twice_does_not_double_wrap(self) -> None:
        pipeline = patched("unipc", N)
        so.attach(pipeline, so.SolverOmniSettings("unipc"))
        for name in ("forward", "scheduler_step_maybe_with_cfg"):
            self.assertIs(pipeline._flow_solver_omni_originals[name].__func__, getattr(_SolverPipeline, name))
        reference, sigmas, timesteps = plain(N)
        expected, _ = direct_unipc(field(reference, lambda j: True), reference.initial_latents, sigmas, timesteps)
        self.assertTrue(torch.equal(pipeline.forward(request()), expected))


@needs_diffusers
class StartUpRunTest(unittest.TestCase):
    """Review focus 5: vLLM-Omni's start-up dummy run (one step, no negative prompt, no trace path) passes."""

    def test_the_one_step_start_up_run_passes_without_a_trace(self) -> None:
        expected = _SolverPipeline(steps=1).forward(request(scale=1.0))
        # the 2511 scheduler's shift_terminal stretch divides by zero at one step: the grid is [nan, 0] and every loop
        # returns NaN latents
        self.assertTrue(torch.isnan(expected.float()).all())
        for name in so.SOLVERS:
            for ranges in (None, [[0, 10]]):
                with self.subTest(name=name, ranges=ranges), mock.patch.object(Path, "write_text") as write:
                    pipeline = _SolverPipeline(steps=1)
                    restarts = ()
                    if ranges is not None:  # the 40-step run's settings, as the worker installs them
                        guidance = schedule(ranges, 40)
                        go.attach(pipeline, guidance)
                        restarts = so.restart_indices(guidance, 40)
                    so.attach(pipeline, so.SolverOmniSettings(name, restarts))
                    got = pipeline.forward(request(scale=1.0))
                    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
                    write.assert_not_called()
                    report = hook(pipeline).report()
                    self.assertEqual((report["steps"], report["restarts"]), (1, []))
                    self.assertEqual(pipeline.model_calls, 1)


@needs_diffusers
class TeaCacheTest(unittest.TestCase):
    """UniPC with guidance truncation and TeaCache on one GPU (unipc_e10_c1_int8_cut5_tea010's patches): the guidance
    patch keeps each branch's TeaCache state, and the solver runs diffusers' UniPC on the predictions it is handed."""

    def test_unipc_with_guidance_and_teacache(self) -> None:
        steps, ranges = 16, [[0, 8]]
        pipeline = patched("unipc", steps, ranges=ranges, pipeline=_SolverTeaCachePipeline(steps))
        with tempfile.TemporaryDirectory() as tmp:
            solver_trace, guidance_trace = Path(tmp) / "solver.json", Path(tmp) / "guidance.json"
            got = pipeline.forward(request(solver_trace, guidance_trace=guidance_trace))
            solver_telemetry, guidance_telemetry = so.read_telemetry(solver_trace), go.read_telemetry(guidance_trace)
        self.assertEqual([state for state, _ in pipeline.calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)
        self.assertLess(pipeline.model_calls, len(pipeline.calls))  # TeaCache reused some calls
        guidance = go.summarize(guidance_telemetry, schedule(ranges, steps), steps, 1, teacache_branch=True)
        self.assertEqual(guidance["uncond_indices"], list(range(8)))
        summary = so.summarize(solver_telemetry, so.SolverOmniSettings("unipc", (8,)),
                               so.expected_grid(SCHEDULER_CONFIG, steps, *SIZE), 1)
        self.assertEqual(summary["restarts"], [8])
        _, sigmas, timesteps = plain(steps)
        expected, seen = direct_unipc(replayed(pipeline), pipeline.initial_latents, sigmas, timesteps, [8])
        self.assertTrue(torch.equal(got, expected))
        for j, ((_, latents, _), (x, _)) in enumerate(zip(pipeline.stepped, seen)):
            self.assertTrue(torch.equal(latents, x), j)


class SettingsTest(unittest.TestCase):
    def config(self, section, steps: int = N) -> dict:
        return {"sampling_params": {"num_inference_steps": steps, "true_cfg_scale": 4.0}, so.SECTION: section}

    def test_validate_returns_the_solver_and_the_restarts_of_the_guidance_schedule(self) -> None:
        for name in ("unipc", "euler"):
            self.assertEqual(so.validate(self.config({"name": name})), so.SolverOmniSettings(name, ()))
        self.assertEqual(so.validate(self.config({"name": "unipc"}), schedule(CUT5)),
                         so.SolverOmniSettings("unipc", (5,)))
        self.assertEqual(so.SOLVERS, ("euler", "unipc"))

    def test_validate_rejects_other_keys_and_solvers(self) -> None:
        for label, section in {"unknown key": {"name": "unipc", "order": 3}, "another solver": {"name": "dpmpp_2m"},
                               "heun": {"name": "heun"}, "no name": {}, "none": None, "a string": "unipc",
                               "name not a string": {"name": 2}}.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, so.SECTION):
                    so.validate(self.config(section))

    def test_restart_indices_are_the_switches_of_the_guidance_mode(self) -> None:
        cases = {((0, 5),): (5,), ((0, N),): (), (): (), ((2, 5),): (2, 5), ((0, 3), (3, 6)): (6,),
                 ((0, 3), (5, N)): (3, 5), ((0, 3), (6, 8)): (3, 6, 8)}
        for ranges, restarts in cases.items():
            with self.subTest(ranges=ranges):
                self.assertEqual(so.restart_indices(schedule([list(r) for r in ranges]), N), restarts)
        self.assertEqual(so.restart_indices(schedule([[0, 10]], 40), 40), (10,))
        self.assertEqual(so.restart_indices(None, N), ())

    def test_activate_exports_settings_and_sets_the_shared_worker_extension(self) -> None:
        environ: dict[str, str] = {}
        backend_kwargs = {"num_gpus": 1}
        kwargs = so.activate(so.SolverOmniSettings("unipc", (5,)), backend_kwargs, environ)
        self.assertEqual(kwargs, {**backend_kwargs, "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertNotIn("worker_extension_cls", backend_kwargs)
        self.assertEqual(json.loads(environ[so.SETTINGS_ENV]), {"name": "unipc", "restarts": [5]})
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            so.activate(so.SolverOmniSettings("unipc"), {"worker_extension_cls": "x.Y"}, {})

    def test_image_seq_len_is_the_packed_latent_length(self) -> None:
        for (width, height), tokens in (((64, 64), 16), ((1024, 1024), 4096), ((832, 1248), 52 * 78),
                                        ((1008, 1008), 63 * 63)):
            self.assertEqual(so.image_seq_len(width, height), tokens)

    def test_calculate_shift_is_the_pipelines(self) -> None:
        for tokens in (16, 256, 4056, 4096, 8192):
            self.assertEqual(so.calculate_shift(tokens, 256, 8192, 0.5, 0.9),
                             calculate_shift(tokens, 256, 8192, 0.5, 0.9))
        self.assertEqual(so.pipeline_mu({}, 4096), calculate_shift(4096))  # diffusers' defaults for missing keys


@unittest.skipIf(torch is None, "torch is required")
class InstallTest(unittest.TestCase):
    def test_install_attaches_after_init(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        settings = so.SolverOmniSettings("unipc", (5,))
        so.install(settings, Pipeline)
        so.install(settings, Pipeline)
        self.assertIs(Pipeline.__init__._flow_solver_omni_original, _FakeOmniPipeline.__init__)
        pipeline = Pipeline()
        for name in ("forward", "scheduler_step_maybe_with_cfg"):
            self.assertIs(pipeline._flow_solver_omni_originals[name].__func__, getattr(_FakeOmniPipeline, name))
        self.assertNotIn("predict_noise_maybe_with_cfg", pipeline.__dict__)  # the predictions are not touched
        self.assertEqual(hook(pipeline).settings, settings)
        self.assertNotIn("_flow_solver_omni_originals", _FakeOmniPipeline().__dict__)  # the base class is untouched

    def test_install_from_env(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        self.assertIsNone(so.install_from_env({}, Pipeline))
        self.assertIsNone(so.install_from_env({so.SETTINGS_ENV: ""}, Pipeline))
        self.assertNotIn("_flow_solver_omni_originals", Pipeline().__dict__)
        environ: dict[str, str] = {}
        so.activate(so.SolverOmniSettings("euler", (3, 6)), {}, environ)
        self.assertEqual(so.install_from_env(environ, Pipeline), so.SolverOmniSettings("euler", (3, 6)))
        self.assertIn("_flow_solver_omni_originals", Pipeline().__dict__)
        for payload in ({"name": "dpmpp_2m", "restarts": []}, {"name": "unipc"}, {"name": "unipc", "restarts": [0]},
                        {"name": "unipc", "restarts": [6, 3]}, {"name": "unipc", "restarts": [], "order": 3}):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, so.SECTION):
                    so.install_from_env({so.SETTINGS_ENV: json.dumps(payload)}, Pipeline)

    def test_worker_import_installs_the_solver_outside_guidance(self) -> None:
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        base = _SolverPipeline if HAS_DIFFUSERS else _FakeOmniPipeline

        class QwenImageEditPlusPipeline(base):
            pass

        modules = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.distributed", "vllm.distributed.device_communicators",
            "vllm.distributed.device_communicators.shm_broadcast",
            "vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
            "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus")}
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        modules["vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"].QwenImageEditPlusPipeline = (
            QwenImageEditPlusPipeline)
        settings, environ = so.SolverOmniSettings("unipc", (5,)), {}
        kwargs = go.activate(schedule(CUT5), {"num_gpus": 1}, environ)
        self.assertEqual(so.activate(settings, kwargs, environ), kwargs)  # the shared extension, set once
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ):
            os.environ.pop(ro.SETTINGS_ENV, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual((worker.INSTALLED_SETTINGS, worker.INSTALLED_GUIDANCE, worker.INSTALLED_SOLVER),
                             (None, schedule(CUT5), settings))
            pipeline = QwenImageEditPlusPipeline()
        # the solver, installed last, wraps guidance's forward; the scheduler step is only the solver's
        self.assertIn("attach.<locals>.forward", pipeline._flow_solver_omni_originals["forward"].__qualname__)
        self.assertIs(pipeline._flow_solver_omni_originals["scheduler_step_maybe_with_cfg"].__func__,
                      base.scheduler_step_maybe_with_cfg)
        self.assertNotIn("scheduler_step_maybe_with_cfg", pipeline._guidance_omni_originals)
        if not HAS_DIFFUSERS:
            return
        with tempfile.TemporaryDirectory() as tmp:
            solver_trace, guidance_trace = Path(tmp) / "solver.json", Path(tmp) / "guidance.json"
            got = pipeline.forward(request(solver_trace, guidance_trace=guidance_trace))
            so.summarize(so.read_telemetry(solver_trace), settings, so.expected_grid(SCHEDULER_CONFIG, N, *SIZE), 1)
            go.summarize(go.read_telemetry(guidance_trace), schedule(CUT5), N, 1)
        self.assertTrue(torch.equal(got, patched("unipc", N, ranges=CUT5).forward(request())))


class BackendTest(unittest.TestCase):
    """VllmOmniBackend with a fake vllm_omni package, as in test_real_omni.BackendTest; the model directory holds the
    2511 scheduler config the backend recomputes the plain grid from."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "model_index.json").write_text(
            json.dumps({"_class_name": "QwenImageEditPlusPipeline"}), encoding="utf-8")
        (self.tmp / "scheduler").mkdir()
        (self.tmp / "scheduler" / "scheduler_config.json").write_text(json.dumps(SCHEDULER_CONFIG), encoding="utf-8")
        self.omnis: list = []
        self.samplings: list = []
        self.worker = None
        test = self

        class Omni:
            def __init__(self, model: str, **kwargs) -> None:
                self.model, self.kwargs, self.closed = model, kwargs, False
                test.omnis.append(self)

            def generate(self, prompt, sampling, use_tqdm=True):
                test.samplings.append(sampling)
                if test.worker is not None:
                    test.worker(sampling)
                return SimpleNamespace(error=None, images=["image"], metrics={}, stage_durations={},
                                       peak_memory_mb=None)

            def close(self) -> None:
                self.closed = True

        modules = {name: types.ModuleType(name) for name in (
            "vllm_omni", "vllm_omni.inputs", "vllm_omni.inputs.data", "vllm_omni.outputs")}
        modules["vllm_omni"].Omni = Omni
        modules["vllm_omni.inputs.data"].OmniDiffusionSamplingParams = SimpleNamespace
        modules["vllm_omni.outputs"].OmniRequestOutput = SimpleNamespace(unwrap_result=lambda result: result)
        for patcher in (mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ)):
            patcher.start()
            self.addCleanup(patcher.stop)
        for env in self.envs():
            os.environ.pop(env, None)

    @staticmethod
    def envs() -> tuple[str, ...]:
        return (so.SETTINGS_ENV, go.SETTINGS_ENV, ro.SETTINGS_ENV, magcache_qwen.SETTINGS_ENV,
                *(reducer.settings_env for reducer in compute_reducers.registered_reducers()))

    def config(self, name: str = "unipc", steps: int = N, ranges=None, **backend_kwargs) -> dict:
        """One GPU, the solver section and, with ranges, guidance truncation; backend_kwargs override V0's."""
        config = {
            "model_path": str(self.tmp),
            "backend_kwargs": {"num_gpus": 1, "cache_backend": "none", **backend_kwargs},
            "sampling_params": {"num_inference_steps": steps, "true_cfg_scale": 4.0, "guidance_scale": 1.0,
                                "negative_prompt": " ", "max_sequence_length": 512, "num_outputs_per_prompt": 1,
                                "output_type": "pil"},
            so.SECTION: {"name": name},
        }
        if ranges is not None:
            config[go.SECTION] = {"uncond_ranges": ranges}
        return config

    def inference_request(self) -> InferenceRequest:
        return InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                input_path=self.tmp / "input.png", seed=0, width=SIZE[0], height=SIZE[1])

    def assert_refused(self, config: dict, error: type, pattern: str) -> None:
        with self.assertRaisesRegex(error, pattern):
            VllmOmniBackend(config).initialize()
        self.assertEqual(self.omnis, [])
        for env in self.envs():
            self.assertNotIn(env, os.environ)

    def test_the_section_loads_the_shared_worker_extension(self) -> None:
        for name in so.SOLVERS:
            with self.subTest(name):
                self.omnis.clear()
                config = self.config(name)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual(json.loads(os.environ[so.SETTINGS_ENV]), {"name": name, "restarts": []})
                self.assertEqual(info[so.SECTION], {"name": name, "restarts": []})
                self.assertNotIn(go.SETTINGS_ENV, os.environ)
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)
                backend.close()
                self.assertNotIn(so.SETTINGS_ENV, os.environ)
                self.assertTrue(omni.closed)
        config = self.config()
        del config[so.SECTION]
        backend = VllmOmniBackend(config)
        self.assertIsNone(backend.initialize()[so.SECTION])
        self.assertNotIn("worker_extension_cls", self.omnis[-1].kwargs)
        backend.close()

    def test_with_guidance_truncation_the_solver_restarts_at_its_switches(self) -> None:
        for ranges, restarts in ((CUT5, [5]), ([[0, N]], []), ([], []), ([[2, 5]], [2, 5])):
            with self.subTest(ranges=ranges):
                self.omnis.clear()
                config = self.config(ranges=ranges)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
                self.assertEqual(json.loads(os.environ[so.SETTINGS_ENV]), {"name": "unipc", "restarts": restarts})
                self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), {"uncond_ranges": ranges})
                self.assertEqual((info[so.SECTION], info[go.SECTION]),
                                 ({"name": "unipc", "restarts": restarts}, {"uncond_ranges": ranges}))
                backend.close()
                self.assertNotIn(so.SETTINGS_ENV, os.environ)
                self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_the_caches_it_runs_with_on_one_gpu(self) -> None:
        for cache_backend, ranges in (("tea_cache", None), ("cache_dit", None), ("tea_cache", CUT5)):
            with self.subTest(cache_backend=cache_backend, ranges=ranges):
                self.omnis.clear()
                config = self.config(ranges=ranges, cache_backend=cache_backend)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs["cache_backend"], cache_backend)
                self.assertEqual(omni.kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
                self.assertEqual(info[so.SECTION]["restarts"], [] if ranges is None else [5])
                if ranges is not None:  # guidance + TeaCache: the per-branch TeaCache handling
                    self.assertEqual(info[go.SECTION], {"uncond_ranges": ranges, go.TEACACHE_BRANCH: True})
                backend.close()

    def test_refusals_raise_at_initialize_before_any_export(self) -> None:
        real = self.config(steps=40)
        real[ro.SECTION] = {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}
        magcache = self.config(cache_backend="mag_cache", cache_config={"num_inference_steps": N})
        magcache[magcache_qwen.SECTION] = {"enabled": True}
        cases = {
            "unknown key": ({**self.config(), so.SECTION: {"name": "unipc", "order": 3}}, "accepts only name"),
            "another solver": (self.config("dpmpp_2m"), "name must be one of"),
            "not an object": ({**self.config(), so.SECTION: "unipc"}, f"{so.SECTION} must be an object"),
            "two GPUs": (self.config(num_gpus=2, parallel_config={"ulysses_degree": 2}),
                         f"{so.SECTION} runs on one GPU only, got num_gpus=2"),
            "cfg parallel": (self.config(num_gpus=2, parallel_config={"cfg_parallel_size": 2}),
                             f"{so.SECTION} runs on one GPU only"),
            "ReAL": (real, f"{so.SECTION} cannot be combined with {ro.SECTION}"),
            "MagCache": (magcache, f"{so.SECTION} cannot be combined with an enabled {magcache_qwen.SECTION}"),
            "another cache backend": (self.config(cache_backend="mag_cache"),
                                      f"{so.SECTION} cannot be combined with backend_kwargs.cache_backend='mag_cache'"),
            "guidance with cache-dit": (self.config(ranges=CUT5, cache_backend="cache_dit"),
                                        f"{go.SECTION} cannot be combined with backend_kwargs.cache_backend="
                                        "'cache_dit'"),
            "guidance with TeaCache and broken parity": (
                self.config(ranges=[[0, 4], [5, N]], cache_backend="tea_cache"), "even number of conditional-only"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                self.assert_refused(config, ValueError, pattern)
        (self.tmp / "scheduler" / "scheduler_config.json").write_text(
            json.dumps({**SCHEDULER_CONFIG, "_class_name": "UniPCMultistepScheduler"}), encoding="utf-8")
        self.assert_refused(self.config(), ValueError, "FlowMatchEulerDiscreteScheduler")
        (self.tmp / "scheduler" / "scheduler_config.json").unlink()
        self.assert_refused(self.config(), ValueError, f"{so.SECTION} needs the model's scheduler config")

    def test_a_compute_reducer_is_refused(self) -> None:
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        config = self.config()
        config[reducer.name] = {"enabled": True}
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused(config, ValueError, f"{so.SECTION} cannot be combined with the {reducer.name}")

    def test_inherited_solver_env_is_refused(self) -> None:
        os.environ[so.SETTINGS_ENV] = json.dumps({"name": "unipc", "restarts": []})
        baseline = self.config()
        del baseline[so.SECTION]
        for config in (self.config(), baseline):
            with self.subTest(solver=so.SECTION in config):
                with self.assertRaisesRegex(RuntimeError, f"must not inherit {so.SETTINGS_ENV}"):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])

    @needs_diffusers
    def test_generate_reads_and_checks_a_solver_trace_for_every_request(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(name: str = "unipc", **pipeline_kwargs):
            def run(sampling):
                patched(name, N, **pipeline_kwargs).forward(SimpleNamespace(sampling_params=sampling))
            return run

        self.worker = worker()
        metrics = backend.generate(request_).metrics
        trace = Path(metrics[f"{so.SECTION}_trace_path"])
        self.assertEqual(trace.parent, request_.input_path.parent)
        self.assertTrue(trace.name.startswith(f"{so.SECTION}-"))
        self.assertEqual(self.samplings[-1].extra_args, so.trace_extra_args(trace))
        self.assertEqual(metrics[so.SECTION], so.summarize(so.read_telemetry(trace), so.SolverOmniSettings("unipc"),
                                                           so.expected_grid(SCHEDULER_CONFIG, N, *SIZE), 1))
        self.assertTrue(metrics[so.SECTION]["grid_matches_default"])
        for run, pattern in ((worker("euler"), "trace refused: settings"),
                             (worker(scheduler_overrides={"use_dynamic_shifting": False}), "sigma grid differs"),
                             (worker(n_target=4 * TOKENS), "latent sequence length"),
                             (None, f"{so.SECTION} worker telemetry missing")):  # no patch in the worker: no trace
            with self.subTest(pattern):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)

    @needs_diffusers
    def test_generate_with_guidance_truncation_reads_both_traces(self) -> None:
        backend = VllmOmniBackend(self.config(ranges=CUT5))
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(attach_guidance: bool = True, restarts=None):
            def run(sampling):
                patched("unipc", N, ranges=CUT5 if attach_guidance else None,
                        restarts=restarts).forward(SimpleNamespace(sampling_params=sampling))
            return run

        self.worker = worker()
        metrics = backend.generate(request_).metrics
        self.assertEqual(metrics[go.SECTION]["uncond_indices"], list(range(5)))
        self.assertEqual(metrics[so.SECTION]["restarts"], [5])
        guided = set(metrics[go.SECTION]["uncond_indices"])  # the restarts are the switches of the guidance mode
        self.assertEqual([j for j in range(1, N) if (j in guided) != (j - 1 in guided)], [5])
        self.assertNotEqual(metrics[f"{so.SECTION}_trace_path"], metrics[f"{go.SECTION}_trace_path"])
        for run, pattern in ((worker(restarts=()), "trace refused: settings"),
                             (worker(attach_guidance=False, restarts=(5,)), f"{go.SECTION} worker telemetry missing")):
            with self.subTest(pattern):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)

    @needs_diffusers
    def test_generate_with_guidance_and_teacache(self) -> None:
        steps, ranges = 16, [[0, 8]]
        backend = VllmOmniBackend(self.config(steps=steps, ranges=ranges, cache_backend="tea_cache",
                                              cache_config={"rel_l1_thresh": 0.1}))
        backend.initialize()
        self.addCleanup(backend.close)

        def run(sampling):
            pipeline = patched("unipc", steps, ranges=ranges, pipeline=_SolverTeaCachePipeline(steps))
            pipeline.forward(SimpleNamespace(sampling_params=sampling))

        self.worker = run
        metrics = backend.generate(self.inference_request()).metrics
        self.assertEqual(metrics[go.SECTION]["teacache"]["uncond"]["forwards"], 8)
        self.assertEqual(metrics[so.SECTION]["restarts"], [8])
        self.assertTrue(metrics[so.SECTION]["grid_matches_default"])


HAS_OMNI = HAS_DIFFUSERS and importlib.util.find_spec("vllm_omni") is not None
# the model the variants run (their model_path); its scheduler and VAE configs are read when present
MODEL_DIR = Path(os.environ.get("EDITPACE_MODELS", "models")) / "Qwen-Image-Edit-2511"
LATENT_TOKENS = 6  # the bare loop's latents (1, 6, 8): a 48 x 32 target, (32 // 16) * (48 // 16) packed tokens
LATENT_SIZE = (48, 32)


@unittest.skipUnless(HAS_OMNI, "needs vllm_omni, torch and diffusers")
class OmniClassTest(unittest.TestCase):
    """The solver patch inside the real vLLM-Omni 0.26 QwenImageEditPlusPipeline (server, CPU only): a real-class
    instance without weights, test_real_omni's toy transformer and the 2511 scheduler built from the model's own
    scheduler config, through the real prepare_timesteps and the real diffuse loop with sequential CFG (one GPU).
    forward is replaced by those two calls (the part of the real forward around the loop needs the text encoder and
    the VAE), and the patches wrap it as in the worker, so the per-request reset, the partial-run check and the trace
    are the patch's own. A recorder outside the solver's step keeps (t, latents, noise_pred) at every index."""

    def setUp(self) -> None:
        from vllm_omni.diffusion.distributed import cfg_parallel
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline

        self.P = QwenImageEditPlusPipeline
        patcher = mock.patch.object(cfg_parallel, "get_classifier_free_guidance_world_size", return_value=1)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model_config = (MODEL_DIR / "scheduler" / "scheduler_config.json").is_file()
        self.scheduler_config = so.load_scheduler_config(MODEL_DIR) if self.model_config else SCHEDULER_CONFIG
        # the copy the fake-loop tests use is the model's file
        self.assertEqual({k: v for k, v in self.scheduler_config.items() if not k.startswith("_")}, QWEN_SCHEDULER)

    def bare_pipeline(self, transformer=None):
        from test_real_omni import _toy_transformer

        pipeline = self.P.__new__(self.P)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _toy_transformer() if transformer is None else transformer
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler_config)
        pipeline._interrupt = False
        pipeline.vae_scale_factor = so.VAE_SCALE_FACTOR
        pipeline.set_progress_bar_config(disable=True)
        return pipeline

    @staticmethod
    def inputs():
        gen = torch.Generator().manual_seed(5)
        latents, image_latents = (torch.randn(1, LATENT_TOKENS, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        prompt, negative = (torch.randn(1, 3, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        return latents, image_latents, prompt, negative

    def loop(self, pipeline, steps: int, do_true_cfg: bool = True):
        """The real prepare_timesteps at the latents' length, then the real diffuse."""
        latents, image_latents, prompt, negative = self.inputs()
        timesteps, _ = pipeline.prepare_timesteps(steps, None, latents.size(1))
        return pipeline.diffuse(prompt, None, negative, None, latents, None, None, None, timesteps, do_true_cfg, None,
                                4.0, image_latents)

    def grid(self, steps: int):
        """The real class's grid at the bare loop's latent length: (sigmas, timesteps)."""
        reference = self.bare_pipeline()
        timesteps, _ = reference.prepare_timesteps(steps, None, LATENT_TOKENS)
        return reference.scheduler.sigmas.clone(), timesteps.clone()

    def patched(self, name: str, steps: int, ranges=None, configured: int | None = None, do_true_cfg: bool = True,
                transformer=None, teacache_branch: bool = False):
        """A bare pipeline whose forward runs self.loop for `steps` steps, with the guidance patch (ranges) and the
        solver attached in the worker's order (guidance first); the settings are those of a `configured`-step run
        (default `steps`), restarting at the switches of the guidance mode, as the backend sets them."""
        configured = steps if configured is None else configured
        pipeline = self.bare_pipeline(transformer)
        pipeline.forward = lambda req: self.loop(pipeline, steps, do_true_cfg)
        guidance = None if ranges is None else schedule(ranges, configured)
        if guidance is not None:
            go.attach(pipeline, guidance, teacache_branch=teacache_branch)
        settings = so.SolverOmniSettings(name, so.restart_indices(guidance, configured))
        so.attach(pipeline, settings)
        step, pipeline.stepped = pipeline.scheduler_step_maybe_with_cfg, []

        def recorder(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None, generator=None):
            pipeline.stepped.append((t, latents, noise_pred))
            return step(noise_pred, t, latents, do_true_cfg, per_request_scheduler, generator)

        pipeline.scheduler_step_maybe_with_cfg = recorder
        return pipeline, settings

    def traced(self, pipeline, guidance: bool = False):
        """One request with trace paths: (output, solver telemetry, guidance telemetry or None)."""
        with tempfile.TemporaryDirectory() as tmp:
            solver_trace, guidance_trace = Path(tmp) / "solver.json", Path(tmp) / "guidance.json"
            got = pipeline.forward(request(solver_trace, guidance_trace=guidance_trace if guidance else None))
            return (got, so.read_telemetry(solver_trace),
                    go.read_telemetry(guidance_trace) if guidance else None)

    def assert_replays(self, pipeline, seen, timesteps) -> None:
        """The direct loop saw the recorded latents at every index, so the toy transformer would have returned the
        recorded predictions there: the replay is the direct loop on the same model."""
        self.assertEqual(len(pipeline.stepped), len(seen))
        for j, ((t, latents, _), (x, _)) in enumerate(zip(pipeline.stepped, seen)):
            self.assertTrue(torch.equal(t, timesteps[j]), j)
            self.assertTrue(torch.equal(latents, x), j)

    def test_the_backend_grid_and_latent_length_are_the_real_classs(self) -> None:
        """plain_grid and image_seq_len (what the backend recomputes per request) against the real
        prepare_latents and prepare_timesteps; the VAE scale factor against the model's VAE config."""
        vae_config = MODEL_DIR / "vae" / "config.json"
        if vae_config.is_file():
            downsample = json.loads(vae_config.read_text(encoding="utf-8"))["temperal_downsample"]
            self.assertEqual(2 ** len(downsample), so.VAE_SCALE_FACTOR)
        pipeline = self.bare_pipeline()
        for width, height in ((1024, 1024), (1000, 744), (832, 1248), (1176, 888), LATENT_SIZE):
            with self.subTest(size=(width, height)):
                latents, _ = pipeline.prepare_latents(None, 1, 16, height, width, torch.float32, torch.device("cpu"),
                                                      torch.Generator().manual_seed(0))
                self.assertEqual(latents.shape[1], so.image_seq_len(width, height))
        for steps in (1, 8, 10, 12, 40):
            for seq_len in (LATENT_TOKENS, 4096, 4056):
                with self.subTest(steps=steps, seq_len=seq_len):
                    reference = self.bare_pipeline()
                    timesteps, _ = reference.prepare_timesteps(steps, None, seq_len)
                    grid = so.plain_grid(self.scheduler_config, steps, seq_len)
                    # bit for bit; at one step shift_terminal's stretch divides by zero, [nan, 0] in both
                    for key, real in (("sigmas", reference.scheduler.sigmas), ("timesteps", timesteps)):
                        torch.testing.assert_close(real, torch.tensor(grid[key], dtype=real.dtype), rtol=0, atol=0,
                                                   equal_nan=steps == 1)

    def test_unipc_in_the_real_loop_is_the_direct_diffusers_loop(self) -> None:
        euler = self.loop(self.bare_pipeline(), 10)
        for steps in (8, 10, 12, 40):
            with self.subTest(steps=steps):
                pipeline, settings = self.patched("unipc", steps)
                got, telemetry, _ = self.traced(pipeline)
                sigmas, timesteps = self.grid(steps)
                expected, seen = direct_unipc(replayed(pipeline), self.inputs()[0], sigmas, timesteps)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assert_replays(pipeline, seen, timesteps)
                self.assertEqual(pipeline.scheduler.step_index, steps)  # the real scheduler stepped every index
                self.assertEqual(pipeline.transformer.calls, 2 * steps)  # one evaluation per step and branch
                self.assertIsInstance(hook(pipeline).solver, UniPCMultistepScheduler)
                # the trace passes the backend's check against the plain grid it recomputes for this image size
                summary = so.summarize(telemetry, settings, so.expected_grid(self.scheduler_config, steps,
                                                                             *LATENT_SIZE), 1)
                self.assertEqual((summary["image_seq_len"], summary["restarts"], summary["steps"]),
                                 (LATENT_TOKENS, [], steps))
                if steps == 10:
                    self.assertFalse(torch.equal(got, euler))

    def test_euler_in_the_real_loop_is_the_unpatched_loop(self) -> None:
        for steps in (40, 10):
            for do_true_cfg in (True, False):
                with self.subTest(steps=steps, do_true_cfg=do_true_cfg):
                    expected = self.loop(self.bare_pipeline(), steps, do_true_cfg)
                    pipeline, settings = self.patched("euler", steps, do_true_cfg=do_true_cfg)
                    got, telemetry, _ = self.traced(pipeline)
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(pipeline.scheduler.step_index, steps)
                    self.assertIs(type(hook(pipeline).solver), FlowMatchEulerDiscreteScheduler)
                    so.summarize(telemetry, settings, so.expected_grid(self.scheduler_config, steps, *LATENT_SIZE), 1)
        # with the guidance cut, euler is the cut alone
        alone = self.bare_pipeline()
        alone.forward = lambda req: self.loop(alone, N)
        go.attach(alone, schedule(CUT5))
        expected = alone.forward(request())
        pipeline, _ = self.patched("euler", N, CUT5)
        self.assertTrue(torch.equal(pipeline.forward(request()), expected))

    def test_the_one_step_start_up_run_passes_without_a_trace(self) -> None:
        """vLLM-Omni's dummy run (one step, no negative prompt, no trace path) under the settings of a 10-step run,
        with and without its guidance cut (restarts (5,) then)."""
        expected = self.loop(self.bare_pipeline(), 1, do_true_cfg=False)
        self.assertTrue(torch.isnan(expected.float()).all())  # the one-step 2511 grid is [nan, 0]
        for name in so.SOLVERS:
            for ranges in (None, CUT5):
                with self.subTest(name=name, ranges=ranges), mock.patch.object(Path, "write_text") as write:
                    pipeline, settings = self.patched(name, 1, ranges, configured=N, do_true_cfg=False)
                    self.assertEqual(settings.restarts, () if ranges is None else (5,))
                    got = pipeline.forward(request(scale=1.0))
                    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
                    write.assert_not_called()
                    report = hook(pipeline).report()
                    self.assertEqual((report["steps"], report["restarts"]), (1, []))
                    self.assertEqual(pipeline.transformer.calls, 1)

    def test_with_the_guidance_cut_the_solver_restarts_at_5(self) -> None:
        """unipc_e10_c1_int8_cut5's patches: the history restarts where the negative branch stops, and nowhere
        without a switch."""
        sigmas, timesteps = self.grid(N)
        for ranges, restarts in ((CUT5, (5,)), ([[0, N]], ())):
            with self.subTest(ranges=ranges):
                pipeline, settings = self.patched("unipc", N, ranges)
                self.assertEqual(settings.restarts, restarts)
                got, telemetry, guidance = self.traced(pipeline, guidance=True)
                expected, seen = direct_unipc(replayed(pipeline), self.inputs()[0], sigmas, timesteps, restarts)
                self.assertTrue(torch.equal(got, expected))
                self.assert_replays(pipeline, seen, timesteps)
                uncond = in_ranges(ranges)
                self.assertEqual(pipeline.transformer.calls, N + len(uncond))
                summary = so.summarize(telemetry, settings, so.expected_grid(self.scheduler_config, N, *LATENT_SIZE), 1)
                self.assertEqual(summary["restarts"], list(restarts))
                self.assertEqual(go.summarize(guidance, schedule(ranges), N, 1)["uncond_indices"], uncond)
                if restarts:  # the restart changes the result: without it the update mixes both sides of the cut
                    mixed, _ = direct_unipc(replayed(pipeline), self.inputs()[0], sigmas, timesteps)
                    self.assertFalse(torch.equal(got, mixed))

    def test_with_the_guidance_cut_and_the_real_teacache_hook(self) -> None:
        """unipc_e10_c1_int8_cut5_tea010's patches with vLLM-Omni's own TeaCache backend (threshold 0.1) on
        test_stack_omni's toy TeaCache transformer: each branch keeps its state, the solver restarts at 5 and runs
        diffusers' UniPC on the predictions it is handed."""
        from vllm_omni.diffusion.cache.teacache import extractors
        from vllm_omni.diffusion.cache.teacache import hook as tea_hook
        from vllm_omni.diffusion.cache.teacache.backend import TeaCacheBackend
        from vllm_omni.diffusion.data import DiffusionCacheConfig

        from test_stack_omni import TOY_TEACACHE, _toy_teacache_context, _toy_teacache_transformer

        self.assertNotIn(TOY_TEACACHE, extractors.EXTRACTOR_REGISTRY)
        extractors.register_extractor(TOY_TEACACHE, _toy_teacache_context)
        self.addCleanup(extractors.EXTRACTOR_REGISTRY.pop, TOY_TEACACHE, None)
        patcher = mock.patch.object(tea_hook, "get_classifier_free_guidance_world_size", return_value=1)
        patcher.start()
        self.addCleanup(patcher.stop)
        pipeline, settings = self.patched("unipc", N, CUT5, transformer=_toy_teacache_transformer(),
                                          teacache_branch=True)
        backend = TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=0.1, coefficients=[0.0, 0.0, 0.0, 1.0, 0.0]))
        backend.enable(pipeline)
        backend.refresh(pipeline, N, verbose=False)
        got, telemetry, guidance = self.traced(pipeline, guidance=True)
        calls = go.summarize(guidance, schedule(CUT5), N, 1, teacache_branch=True)
        self.assertEqual([c["state"] for c in guidance["report"]["teacache_calls"]],
                         [POSITIVE, NEGATIVE] * 5 + [POSITIVE] * 5)
        self.assertEqual(calls["uncond_indices"], list(range(5)))
        self.assertLess(pipeline.transformer.block_runs, N + 5)  # TeaCache reused some calls
        summary = so.summarize(telemetry, settings, so.expected_grid(self.scheduler_config, N, *LATENT_SIZE), 1)
        self.assertEqual(summary["restarts"], [5])
        sigmas, timesteps = self.grid(N)
        expected, seen = direct_unipc(replayed(pipeline), self.inputs()[0], sigmas, timesteps, (5,))
        self.assertTrue(torch.equal(got, expected))
        self.assert_replays(pipeline, seen, timesteps)


if __name__ == "__main__":
    unittest.main()
