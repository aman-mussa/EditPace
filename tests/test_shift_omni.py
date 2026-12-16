"""sigma_shift_omni on vLLM-Omni for Qwen-Image-Edit-2511: the pipeline's own sigma grid with another mu (the
exponential time shift is e^mu), set by an instance wrapper of prepare_timesteps (backends/shift_omni.py).

The fake pipeline is test_real_omni's vLLM-Omni-shaped loop (0.26 signatures); its forward calls prepare_timesteps as
vLLM-Omni's does, and its prepare_timesteps is the pipeline's own with a retrieve_timesteps that records the sigmas
and mu it sets on a fake scheduler. The fake scheduler keeps test_real_omni's fixed shifted grid whatever mu it gets,
so these tests check what the wrapper passes, records and refuses, not diffusers' shift; everything here runs on the
Mac.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import math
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
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - CI and the inference env have both
    np = torch = None

from editpace.backends import compute_reducers, magcache_qwen, omni_patch  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import ref_reuse_omni as rr  # noqa: E402
from editpace.backends import shift_omni as sh  # noqa: E402
from editpace.backends import solver_omni as so  # noqa: E402
from editpace.backends import vllm_omni_backend as vb  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.toolkit.method import build_config, get_variant  # noqa: E402

import test_solver_omni as solver_tests  # noqa: E402  (a module import: unittest collects its tests once)
from test_real_omni import QWEN_SCHEDULER, _FakeOmniPipeline, _FakeScheduler  # noqa: E402
from test_solver_omni import calculate_shift  # noqa: E402  (diffusers' formula, written out)

needs_torch = unittest.skipIf(torch is None, "needs torch and numpy")

SCHEDULER_CONFIG = {"_class_name": "FlowMatchEulerDiscreteScheduler", **QWEN_SCHEDULER}
N = 12  # the s12 variants
SIZE = (48, 32)  # (width, height) of the fake loop's latents (1, 6, 8): (32 // 16) * (48 // 16) = 6 packed tokens
TOKENS = 6
PLUS = "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"
EDIT = "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit"  # where retrieve_timesteps is defined
# sha256 of inspect.getsource on vLLM-Omni 0.26.0
PINS = {
    f"{PLUS}:QwenImageEditPlusPipeline.prepare_timesteps":
        "9668132942672290efc8abd9a427113b119e8529ecf596d55b2b55a084c6ef92",
    f"{EDIT}:retrieve_timesteps": "8e9b5664ad9dfe85288935291dd344b28cc06790add7559e69dbbb49f4163121",
}
# built at import, before a test patches sys.modules (mock.patch.dict drops modules imported meanwhile, and the method
# registry must be loaded only once)
RR_P05C20 = build_config(*get_variant("stack_omni:s16_first8_taylorseer_rr_p05c20"))


def config(shift, steps: int = N) -> dict:
    return {"sampling_params": {"num_inference_steps": steps, "true_cfg_scale": 4.0}, sh.SECTION: {"shift": shift}}


def request(trace: Path | None = None, scale: float = 4.0, sigmas=None,
            guidance_trace: Path | None = None) -> SimpleNamespace:
    extra_args = {**(sh.trace_extra_args(trace) if trace else {}),
                  **(go.trace_extra_args(guidance_trace) if guidance_trace else {})}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, sigmas=sigmas, extra_args=extra_args))


class _GridScheduler(_FakeScheduler):
    """test_real_omni's fake scheduler with the 2511 config and diffusers' set_timesteps arguments: every call is
    recorded as (sigmas, mu) and takes the step count of the sigmas, but the grid stays the fixed shifted one. At one
    step that grid is diffusers' [nan, 0] (shift_terminal's stretch divides by zero; test_real_omni's float64 formula
    rounds to [0.02, 0] instead)."""

    def __init__(self, steps: int) -> None:
        self.config, self.calls = dict(QWEN_SCHEDULER), []
        super().__init__(steps)
        self.calls.clear()  # the construction's own call is no request's

    def set_timesteps(self, sigmas=None, device=None, mu=None) -> None:
        self.calls.append((sigmas, mu))
        if sigmas is not None:
            self.steps = len(sigmas)
        super().set_timesteps()
        if self.steps == 1:
            self.sigmas = torch.tensor([math.nan, 0.0])
            self.timesteps = self.sigmas[:-1] * 1000


def recording_retrieve(scheduler, n, sigmas=None, mu=None):
    """retrieve_timesteps with sigmas (pipeline_qwen_image_edit.py:191-200) on the fake scheduler."""
    scheduler.set_timesteps(sigmas=sigmas, device=None, mu=mu)
    return scheduler.timesteps, len(scheduler.timesteps)


class _ShiftPipeline(_FakeOmniPipeline):
    """The fake loop on a _GridScheduler; forward sets the grid as vLLM-Omni's does (pipeline_qwen_image_edit_plus.py:
    663, 759): prepare_timesteps with the request's sigmas and the latents' sequence length, then diffuse."""

    def __init__(self, steps: int = N, n_target: int = TOKENS) -> None:
        super().__init__(steps=steps, n_target=n_target, scheduler=_GridScheduler(steps))
        self.steps = steps

    def prepare_timesteps(self, num_inference_steps, sigmas, image_seq_len):
        """The pipeline's own (pipeline_qwen_image_edit_plus.py:588-603), with recording_retrieve."""
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = recording_retrieve(self.scheduler, num_inference_steps, sigmas=sigmas, mu=mu)
        return timesteps, num_inference_steps

    def forward(self, req):
        latents = self.initial_latents
        timesteps, _ = self.prepare_timesteps(self.steps, getattr(req.sampling_params, "sigmas", None),
                                              latents.size(1))
        scale = req.sampling_params.true_cfg_scale
        return self.diffuse(latents, timesteps, scale > 1, scale, True)


def shifted(shift, steps: int = N, **kw) -> _ShiftPipeline:
    pipeline = _ShiftPipeline(steps, **kw)
    sh.attach(pipeline, sh.SigmaShiftSettings(shift), retrieve=recording_retrieve)
    return pipeline


def hook(pipeline) -> sh.SigmaShiftHook:
    return pipeline._sigma_shift_omni_hook


def trace_of(pipeline, scale: float = 4.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shift.json"
        pipeline.forward(request(path, scale))
        return sh.read_telemetry(path)


def expected_of(telemetry: dict, size=SIZE) -> dict:
    """What expected_grid returns for this image size, built from the trace's own grid and mus (expected_grid itself
    needs diffusers)."""
    report = telemetry["report"]
    return {"size": list(size), "image_seq_len": so.image_seq_len(*size), "mu": report["mu_used"],
            "mu_pipeline": report["mu_pipeline"], "sigmas": list(report["sigmas"]),
            "timesteps": list(report["timesteps"])}


def omni_modules(pipeline_cls: type) -> dict:
    """A fake vllm_omni package whose pipeline_qwen_image_edit_plus holds pipeline_cls and recording_retrieve, imported
    from pipeline_qwen_image_edit as in vLLM-Omni (pipeline_qwen_image_edit_plus.py:35-39)."""
    names = ("vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
             EDIT, PLUS)
    modules = {name: types.ModuleType(name) for name in names}
    modules[PLUS].QwenImageEditPlusPipeline = pipeline_cls
    modules[PLUS].retrieve_timesteps = modules[EDIT].retrieve_timesteps = recording_retrieve
    return modules


class SettingsTest(unittest.TestCase):
    def test_validate_returns_the_shift(self) -> None:
        self.assertEqual(sh.validate(config(3.0)), sh.SigmaShiftSettings(3.0))
        self.assertEqual(sh.validate(config(3)), sh.SigmaShiftSettings(3.0))
        self.assertIs(type(sh.validate(config(3)).shift), float)  # ints stored as float
        self.assertEqual(sh.validate(config("pipeline")), sh.SigmaShiftSettings("pipeline"))
        self.assertEqual(sh.SigmaShiftSettings.from_payload({"shift": 1.5}).to_dict(), {"shift": 1.5})

    def test_validate_refuses_other_sections(self) -> None:
        for section in ({}, {"shift": 3.0, "shift_terminal": 0.02}, 3.0, {"shift": "3.0"}, {"shift": "Pipeline"},
                        {"shift": True}, {"shift": 0}, {"shift": -1.5}, {"shift": math.nan}, {"shift": math.inf}):
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, sh.SECTION):
                    sh.validate({**config(3.0), sh.SECTION: section})
        with self.assertRaisesRegex(ValueError, f"{sh.SECTION} needs sampling_params.num_inference_steps >= 1"):
            sh.validate(config(3.0, steps=0))

    def test_mu_is_ln_shift_or_the_pipelines_formula(self) -> None:
        self.assertEqual(sh.mu_for(sh.SigmaShiftSettings(3.0), QWEN_SCHEDULER, 4100), math.log(3.0))
        self.assertAlmostEqual(sh.mu_for(sh.SigmaShiftSettings("pipeline"), QWEN_SCHEDULER, 4100), 0.69375,
                               places=12)

    def test_the_steps_tag_counts_pipeline_as_off(self) -> None:
        (tag,) = sh.SPEC.tags
        self.assertEqual((sh.SPEC.fields, sh.SPEC.settings_env, tag.tag),
                         (frozenset({"shift"}), "QWEN_SIGMA_SHIFT_OMNI_CONFIG", "steps"))
        self.assertTrue(tag.off({"shift": "pipeline"}))
        self.assertFalse(tag.off({"shift": 3.0}))

    def test_activate_exports_the_settings_and_the_shared_worker_extension(self) -> None:
        for shift in (3.0, "pipeline"):
            with self.subTest(shift=shift):
                environ: dict[str, str] = {}
                backend_kwargs = {"num_gpus": 1}
                kwargs = sh.activate(sh.SigmaShiftSettings(shift), backend_kwargs, environ)
                self.assertEqual(kwargs, {**backend_kwargs, "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertNotIn("worker_extension_cls", backend_kwargs)
                self.assertEqual(json.loads(environ[sh.SETTINGS_ENV]), {"shift": shift})
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            sh.activate(sh.SigmaShiftSettings(3.0), {"worker_extension_cls": "x.Y"}, {})

    def test_the_expected_grid_is_the_plain_grid_at_the_settings_mu(self) -> None:
        grid = {"mu": 0.25, "sigmas": [1.0, 0.0], "timesteps": [1000.0]}
        mu_pipeline = so.pipeline_mu(SCHEDULER_CONFIG, TOKENS)
        for shift, mu in ((3.0, math.log(3.0)), ("pipeline", mu_pipeline)):
            with self.subTest(shift=shift), mock.patch.object(so, "plain_grid", return_value=grid) as plain_grid:
                expected = sh.expected_grid(SCHEDULER_CONFIG, N, *SIZE, sh.SigmaShiftSettings(shift))
                plain_grid.assert_called_once_with(SCHEDULER_CONFIG, N, TOKENS, mu=mu)
                self.assertEqual(expected, {"size": list(SIZE), "image_seq_len": TOKENS, "mu_pipeline": mu_pipeline,
                                            **grid})

    @needs_torch
    def test_plain_grid_sets_the_given_mu_or_the_pipelines(self) -> None:
        calls = []

        class Scheduler:  # diffusers' FlowMatchEulerDiscreteScheduler as plain_grid uses it
            @classmethod
            def from_config(cls, scheduler_config):
                return cls()

            def set_timesteps(self, sigmas=None, device=None, mu=None):
                calls.append((list(sigmas), device, mu))
                self.sigmas, self.timesteps = [*sigmas, 0.0], [1000 * s for s in sigmas]

        diffusers = types.ModuleType("diffusers")
        diffusers.FlowMatchEulerDiscreteScheduler = Scheduler
        with mock.patch.dict(sys.modules, {"diffusers": diffusers}):
            default = so.plain_grid(SCHEDULER_CONFIG, 4, TOKENS)
            given = so.plain_grid(SCHEDULER_CONFIG, 4, TOKENS, mu=math.log(3.0))
        mu_pipeline = so.pipeline_mu(SCHEDULER_CONFIG, TOKENS)
        self.assertEqual([call[1:] for call in calls], [("cpu", mu_pipeline), ("cpu", math.log(3.0))])
        self.assertEqual(calls[0][0], list(np.linspace(1.0, 1 / 4, 4)))
        self.assertEqual((default["mu"], given["mu"]), (mu_pipeline, math.log(3.0)))
        self.assertEqual(given["sigmas"], [*np.linspace(1.0, 1 / 4, 4), 0.0])

    def test_the_scheduler_config_refusals_name_the_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for section in (so.SECTION, sh.SECTION):
                with self.subTest(section=section):
                    with self.assertRaisesRegex(ValueError, f"^{section} needs the model's scheduler config"):
                        so.load_scheduler_config(tmp, section)
            with self.assertRaisesRegex(ValueError, f"^{so.SECTION} needs"):
                so.load_scheduler_config(tmp)  # the solver's by default
            path = Path(tmp) / "scheduler" / "scheduler_config.json"
            path.parent.mkdir()
            path.write_text(json.dumps({**SCHEDULER_CONFIG, "_class_name": "UniPCMultistepScheduler"}),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, f"^{sh.SECTION} expects the model's {so.EULER}"):
                so.load_scheduler_config(tmp, sh.SECTION)
            path.write_text(json.dumps(SCHEDULER_CONFIG), encoding="utf-8")
            self.assertEqual(so.load_scheduler_config(tmp, sh.SECTION), SCHEDULER_CONFIG)


@needs_torch
class LoopTest(unittest.TestCase):
    def test_the_wrapper_sets_linspace_sigmas_with_the_settings_mu(self) -> None:
        for shift, mu in ((3.0, math.log(3.0)), ("pipeline", so.pipeline_mu(QWEN_SCHEDULER, TOKENS))):
            with self.subTest(shift=shift):
                pipeline = shifted(shift)
                pipeline.forward(request())
                (sigmas, got_mu), = pipeline.scheduler.calls
                self.assertTrue(np.array_equal(sigmas, np.linspace(1.0, 1 / N, N)))
                self.assertEqual(got_mu, mu)

    def test_identity_through_the_wrapper_is_the_unpatched_loop(self) -> None:
        patched, plain = shifted("pipeline"), _ShiftPipeline()
        self.assertTrue(torch.equal(patched.forward(request()), plain.forward(request())))
        # the same set_timesteps call as the pipeline's own prepare_timesteps
        ((sigmas, mu),), ((plain_sigmas, plain_mu),) = patched.scheduler.calls, plain.scheduler.calls
        self.assertTrue(np.array_equal(sigmas, plain_sigmas))
        self.assertEqual(mu, plain_mu)

    def test_custom_sigmas_a_second_call_replaced_sigmas_or_a_partial_loop_raise(self) -> None:
        """Review focus 5: the loop must run on the grid the trace records."""

        class Twice(_ShiftPipeline):
            def forward(self, req):
                self.prepare_timesteps(self.steps, None, self.initial_latents.size(1))
                return super().forward(req)

        def replacing(pipeline):  # a scheduler step that swaps in a copy of the sigmas at index 5
            step = pipeline.scheduler_step_maybe_with_cfg

            def scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, *args, **kwargs):
                if pipeline.scheduler.step_index == 5:
                    pipeline.scheduler.sigmas = pipeline.scheduler.sigmas.clone()
                return step(noise_pred, t, latents, do_true_cfg, *args, **kwargs)

            pipeline.scheduler_step_maybe_with_cfg = scheduler_step_maybe_with_cfg
            return pipeline

        twice = Twice()
        sh.attach(twice, sh.SigmaShiftSettings(3.0), retrieve=recording_retrieve)
        partial = shifted(3.0)
        partial.stop_after = 5
        custom = shifted(3.0)
        cases = {"request sigmas": (custom, [1.0, 0.5], "passes its own sigmas"),
                 "a second call": (twice, None, "prepare_timesteps twice"),
                 "replaced sigmas": (replacing(shifted(3.0)), None, "sigmas were replaced"),
                 "a partial loop": (partial, None, f"stepped 5 of {N}")}
        for label, (pipeline, sigmas, pattern) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "shift.json"
                with mock.patch.object(Path, "write_text") as write:
                    with self.assertRaisesRegex(RuntimeError, f"{sh.SECTION}.*{pattern}"):
                        pipeline.forward(request(trace, sigmas=sigmas))
                    write.assert_not_called()
                self.assertFalse(trace.exists())
        self.assertEqual(custom.scheduler.calls, [])  # refused before the grid was set

    def test_a_request_after_a_failed_one_starts_fresh(self) -> None:
        """Review focus 2: no stale grid from a request that raised mid-loop; the next request records its own."""
        pipeline = shifted(3.0)
        pipeline.fail_at_call = 5
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "shift.json"
            with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())
            self.assertEqual([mu for _, mu in pipeline.scheduler.calls], [math.log(3.0)])  # the failed request's
            pipeline.fail_at_call = None
            got = pipeline.forward(request(trace))
            report = sh.read_telemetry(trace)["report"]
        self.assertTrue(torch.equal(got, shifted(3.0).forward(request())))
        # one set_timesteps call per request, each with linspace sigmas and mu = ln 3
        self.assertEqual([mu for _, mu in pipeline.scheduler.calls], [math.log(3.0)] * 2)
        self.assertTrue(np.array_equal(pipeline.scheduler.calls[-1][0], np.linspace(1.0, 1 / N, N)))
        self.assertEqual((report["steps"], report["num_steps"], report["mu_used"]), (N, N, math.log(3.0)))
        self.assertEqual(report, trace_of(shifted(3.0))["report"])  # a fresh pipeline's record of the same request

    def test_the_one_step_start_up_run_passes_without_a_trace(self) -> None:
        """Review focus 1: vLLM-Omni's start-up dummy run (one step, no negative prompt, no trace path)."""
        expected = _ShiftPipeline(steps=1).forward(request(scale=1.0))
        self.assertTrue(torch.isnan(expected.float()).all())  # the one-step grid is [nan, 0]
        for shift in ("pipeline", 3.0):
            with self.subTest(shift=shift), mock.patch.object(Path, "write_text") as write:
                pipeline = shifted(shift, steps=1)
                got = pipeline.forward(request(scale=1.0))
                torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
                write.assert_not_called()
                self.assertEqual(hook(pipeline).report()["steps"], 1)
                self.assertEqual(pipeline.model_calls, 1)


@needs_torch
class TraceTest(unittest.TestCase):
    def test_the_trace_records_the_grid_both_mus_and_the_step_count(self) -> None:
        pipeline = shifted(3.0)
        telemetry = trace_of(pipeline)
        report = telemetry["report"]
        self.assertEqual(telemetry["status"], "passed")
        self.assertEqual(telemetry["settings"], {"shift": 3.0})
        self.assertEqual({k: report[k] for k in ("image_seq_len", "mu_used", "mu_pipeline", "steps", "num_steps",
                                                 "world_size")},
                         {"image_seq_len": TOKENS, "mu_used": math.log(3.0),
                          "mu_pipeline": so.pipeline_mu(QWEN_SCHEDULER, TOKENS), "steps": N, "num_steps": N,
                          "world_size": 1})
        self.assertEqual(report["sigmas"], [float(s) for s in pipeline.scheduler.sigmas])
        self.assertEqual(report["timesteps"], [float(t) for t in pipeline.scheduler.timesteps])

    def test_summarize_returns_the_record_when_it_matches(self) -> None:
        keys = ("image_seq_len", "mu_used", "mu_pipeline", "sigmas", "timesteps", "steps", "world_size")
        for shift in (3.0, "pipeline"):
            with self.subTest(shift=shift):
                telemetry = trace_of(shifted(shift))
                report = telemetry["report"]
                summary = sh.summarize(telemetry, sh.SigmaShiftSettings(shift), expected_of(telemetry), 1)
                self.assertEqual(summary, {"shift": shift, **{key: report[key] for key in keys},
                                           "grid_matches_expected": True})

    def test_summarize_refuses_a_trace_that_does_not_match(self) -> None:
        telemetry = trace_of(shifted(3.0))
        settings, expected, report = sh.SigmaShiftSettings(3.0), expected_of(telemetry), telemetry["report"]
        with mock.patch.object(omni_patch, "distributed", return_value=(0, 2)):
            two_ranks = trace_of(shifted(3.0))
        nudged = list(expected["sigmas"])
        nudged[3] += 2e-6
        nan_sigma = {**telemetry, "report": {**report, "sigmas": [report["sigmas"][0], math.nan,
                                                                  *report["sigmas"][2:]]}}
        cases = {
            "other settings": (telemetry, sh.SigmaShiftSettings(1.5), expected, 1, "settings"),
            "two GPUs": (telemetry, settings, expected, 2, "world size 1 != num_gpus 2"),
            "two ranks": (two_ranks, settings, expected, 1, "world size 2 != num_gpus 1"),
            "another step count": (telemetry, settings, {**expected, "timesteps": expected["timesteps"][:-1]}, 1,
                                   f"{N} scheduler steps, the grid has {N - 1}"),
            "another image size": (telemetry, settings, {**expected, "image_seq_len": 16}, 1,
                                   "latent sequence length 6 != 16 of 48x32"),
            "a sigma off by 2e-6": (telemetry, settings, {**expected, "sigmas": nudged}, 1, "sigma grid differs"),
            "mu off by 2e-9": (telemetry, settings, {**expected, "mu": expected["mu"] + 2e-9}, 1,
                               rf"the sigma grid differs from the expected {N}-step grid at 48x32 \(mu "),
            "mu_pipeline off by 2e-9": (telemetry, settings,
                                        {**expected, "mu_pipeline": expected["mu_pipeline"] + 2e-9}, 1, "mu_pipeline"),
            "a NaN sigma": (nan_sigma, settings, expected, 1, "sigma grid differs"),
        }
        for label, (trace, want, grid, gpus, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(RuntimeError, f"{sh.SECTION} trace refused: .*{pattern}"):
                    sh.summarize(trace, want, grid, gpus)
        # every problem, in this order
        order = (rf"refused: settings .*; world size .*; {N} scheduler steps, .*; latent sequence length .*; "
                 r"the sigma grid differs .*; mu_pipeline ")
        with self.assertRaisesRegex(RuntimeError, order):
            sh.summarize(telemetry, sh.SigmaShiftSettings(1.5),
                         {**expected, "timesteps": expected["timesteps"][:-1], "image_seq_len": 16,
                          "mu_pipeline": expected["mu_pipeline"] + 1}, 2)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, f"{sh.SECTION} worker telemetry missing"):
                sh.read_telemetry(Path(tmp) / "shift.json")


@needs_torch
class InstallTest(unittest.TestCase):
    def test_install_checks_sources_only_for_the_real_class(self) -> None:
        settings = sh.SigmaShiftSettings(3.0)

        class Pipeline(_ShiftPipeline):
            pass

        with mock.patch.object(sh, "check_sources") as check:
            sh.install(settings, Pipeline)
            check.assert_not_called()
        pipeline = Pipeline()
        self.assertEqual(hook(pipeline).settings, settings)
        for name in ("forward", "prepare_timesteps"):
            self.assertIs(pipeline._sigma_shift_omni_originals[name].__func__, getattr(_ShiftPipeline, name))

        class Real(_ShiftPipeline):
            pass

        with mock.patch.dict(sys.modules, omni_modules(Real)), mock.patch.object(sh, "check_sources") as check:
            sh.install(settings)
            check.assert_called_once_with()
        pipeline = Real()  # attach imports nothing; retrieve_timesteps is imported at the first call
        with mock.patch.dict(sys.modules, omni_modules(Real)):
            pipeline.forward(request())
        self.assertEqual([mu for _, mu in pipeline.scheduler.calls], [math.log(3.0)])

        class Refused(_ShiftPipeline):
            pass

        with mock.patch.dict(sys.modules, omni_modules(Refused)), mock.patch.object(
                sh, "check_sources", side_effect=RuntimeError(f"{sh.SECTION}: sources differ")):
            with self.assertRaisesRegex(RuntimeError, "differ"):
                sh.install(settings)
        self.assertFalse(hasattr(Refused.__init__, "_sigma_shift_omni_original"))
        self.assertNotIn("_sigma_shift_omni_originals", Refused().__dict__)

    def test_check_sources_compares_the_pinned_hashes(self) -> None:
        from editpace.backends import ref_reuse_omni_block as rb

        self.assertEqual(sh.SOURCE_HASHES, PINS)
        with mock.patch.dict(sys.modules, omni_modules(_ShiftPipeline)):
            with mock.patch.object(rb, "source_hash", side_effect=PINS.__getitem__) as source_hash:
                sh.check_sources()
            self.assertEqual(sorted(call.args[0] for call in source_hash.call_args_list), sorted(PINS))
            with mock.patch.object(rb, "source_hash", return_value="0" * 64):
                with self.assertRaisesRegex(RuntimeError, f"{sh.SECTION}.*differ"):
                    sh.check_sources()

    def test_check_sources_refuses_a_retrieve_timesteps_other_than_the_pinned_one(self) -> None:
        """The wrapper calls the edit-plus module's retrieve_timesteps; the pin is the edit module's: they must be one
        function (vLLM-Omni imports it, pipeline_qwen_image_edit_plus.py:35-39)."""
        from editpace.backends import ref_reuse_omni_block as rb

        modules = omni_modules(_ShiftPipeline)

        def local_copy(scheduler, n, sigmas=None, mu=None):  # the same source, defined in the edit-plus module
            return recording_retrieve(scheduler, n, sigmas=sigmas, mu=mu)

        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(rb, "source_hash", side_effect=PINS.__getitem__):
            sh.check_sources()
            modules[PLUS].retrieve_timesteps = local_copy
            with self.assertRaisesRegex(RuntimeError, rf"^{sh.SECTION}: {PLUS}\.retrieve_timesteps is not "
                                                      rf"{EDIT}\.retrieve_timesteps"):
                sh.check_sources()
            with mock.patch.object(omni_patch, "install_init_hook") as init_hook:
                with self.assertRaisesRegex(RuntimeError, "retrieve_timesteps is not"):
                    sh.install(sh.SigmaShiftSettings(3.0))  # on the real class: refused before the init hook
            init_hook.assert_not_called()

    def test_install_from_env(self) -> None:
        class Pipeline(_ShiftPipeline):
            pass

        self.assertIsNone(sh.install_from_env({}, Pipeline))
        self.assertIsNone(sh.install_from_env({sh.SETTINGS_ENV: ""}, Pipeline))
        self.assertNotIn("_sigma_shift_omni_originals", Pipeline().__dict__)
        for shift in (3.0, "pipeline"):
            with self.subTest(shift=shift):
                environ: dict[str, str] = {}
                sh.activate(sh.SigmaShiftSettings(shift), {}, environ)
                self.assertEqual(sh.install_from_env(environ, Pipeline), sh.SigmaShiftSettings(shift))
                self.assertEqual(hook(Pipeline()).settings, sh.SigmaShiftSettings(shift))
        for payload in ({"shift": "3"}, {"shift": 3.0, "x": 1}, {}):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, sh.SECTION):
                    sh.install_from_env({sh.SETTINGS_ENV: json.dumps(payload)}, Pipeline)

    def test_attach_twice_does_not_double_wrap(self) -> None:
        pipeline = shifted(3.0)
        sh.attach(pipeline, sh.SigmaShiftSettings(1.5), retrieve=recording_retrieve)
        for name in ("forward", "prepare_timesteps"):
            self.assertIs(pipeline._sigma_shift_omni_originals[name].__func__, getattr(_ShiftPipeline, name))
        telemetry = trace_of(pipeline)  # wrapped once: the second settings alone
        self.assertEqual(telemetry["settings"], {"shift": 1.5})
        self.assertEqual([mu for _, mu in pipeline.scheduler.calls], [math.log(1.5)])
        self.assertTrue(torch.equal(pipeline.forward(request()), shifted(1.5).forward(request())))


class ShiftBackendTest(unittest.TestCase):
    """VllmOmniBackend with test_solver_omni's fake vllm_omni package and model directory (its BackendTest's setUp,
    with the 2511 scheduler config); requests are 64 x 64 (16 packed latent tokens)."""

    setUp = solver_tests.BackendTest.setUp
    inference_request = solver_tests.BackendTest.inference_request
    assert_refused = solver_tests.BackendTest.assert_refused

    @staticmethod
    def envs() -> tuple[str, ...]:
        return (*solver_tests.BackendTest.envs(), sh.SETTINGS_ENV, rr.SETTINGS_ENV)

    def config(self, shift=3.0, steps: int = N, **backend_kwargs) -> dict:
        """One GPU, no cache, true CFG 4.0 and the shift; backend_kwargs override V0's."""
        config = solver_tests.BackendTest.config(self, steps=steps, **backend_kwargs)
        del config[so.SECTION]
        return {**config, sh.SECTION: {"shift": shift}}

    def test_the_section_loads_the_shared_worker_extension(self) -> None:
        for shift in (3.0, 1.5, "pipeline"):
            with self.subTest(shift=shift):
                self.omnis.clear()
                config = self.config(shift)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual(json.loads(os.environ[sh.SETTINGS_ENV]), {"shift": shift})
                self.assertEqual(info[sh.SECTION], {"shift": shift})
                self.assertEqual(backend._shift_scheduler, SCHEDULER_CONFIG)
                backend.close()
                self.assertNotIn(sh.SETTINGS_ENV, os.environ)
        config = self.config()
        del config[sh.SECTION]
        backend = VllmOmniBackend(config)
        self.assertIsNone(backend.initialize()[sh.SECTION])
        self.assertNotIn("worker_extension_cls", self.omnis[-1].kwargs)
        self.assertIsNone(backend._shift_scheduler)
        backend.close()

    def test_refusals_raise_at_initialize_before_any_export(self) -> None:
        cases = {
            "solver": ({**self.config(), so.SECTION: {"name": "euler"}},
                       f"{sh.SECTION} cannot be combined with {so.SECTION}"),
            "ReAL": ({**self.config(steps=40), ro.SECTION: {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}},
                     f"{sh.SECTION} cannot be combined with {ro.SECTION}"),
            "two GPUs": (self.config(num_gpus=2, parallel_config={"ulysses_degree": 2}),
                         f"{sh.SECTION} runs on one GPU only, got num_gpus=2"),
            "MagCache": ({**self.config(cache_backend="mag_cache", cache_config={"num_inference_steps": N}),
                          magcache_qwen.SECTION: {"enabled": True}},
                         f"{sh.SECTION} cannot be combined with an enabled {magcache_qwen.SECTION}"),
            "bad shift": (self.config("3.0"), f"{sh.SECTION}.shift must be"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                self.assert_refused(config, ValueError, pattern)
        path = self.tmp / "scheduler" / "scheduler_config.json"
        path.write_text(json.dumps({**SCHEDULER_CONFIG, "_class_name": "UniPCMultistepScheduler"}), encoding="utf-8")
        self.assert_refused(self.config(), ValueError, f"^{sh.SECTION} expects the model's {so.EULER}")
        path.unlink()
        self.assert_refused(self.config(), ValueError, f"^{sh.SECTION} needs the model's scheduler config")

    def test_a_compute_reducer_is_refused(self) -> None:
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused({**self.config(), reducer.name: {"enabled": True}}, ValueError,
                                f"{sh.SECTION} cannot be combined with the {reducer.name}")

    def test_inherited_shift_env_is_refused(self) -> None:
        os.environ[sh.SETTINGS_ENV] = json.dumps({"shift": 3.0})
        baseline = self.config()
        del baseline[sh.SECTION]
        for config in (self.config(), baseline):
            with self.subTest(shift=sh.SECTION in config):
                with self.assertRaisesRegex(RuntimeError, f"must not inherit {sh.SETTINGS_ENV}"):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])

    @needs_torch
    def test_generate_reads_and_checks_a_shift_trace_for_every_request(self) -> None:
        settings, size = sh.SigmaShiftSettings(3.0), solver_tests.SIZE
        expected = expected_of(trace_of(shifted(3.0, n_target=solver_tests.TOKENS)), size=size)
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(shift):
            def run(sampling):
                shifted(shift, n_target=solver_tests.TOKENS).forward(SimpleNamespace(sampling_params=sampling))
            return run

        self.worker = worker(3.0)
        with mock.patch.object(sh, "expected_grid", return_value=expected) as expected_grid:
            metrics = backend.generate(request_).metrics
        expected_grid.assert_called_once_with(SCHEDULER_CONFIG, N, *size, settings)
        trace = Path(metrics[f"{sh.SECTION}_trace_path"])
        self.assertEqual(trace.parent, request_.input_path.parent)
        self.assertTrue(trace.name.startswith(f"{sh.SECTION}-"))
        self.assertEqual(self.samplings[-1].extra_args, sh.trace_extra_args(trace))
        self.assertEqual(metrics[sh.SECTION], sh.summarize(sh.read_telemetry(trace), settings, expected, 1))
        for run, pattern in ((worker(1.5), "trace refused: settings"),
                             (None, f"{sh.SECTION} worker telemetry missing")):  # no patch in the worker: no trace
            with self.subTest(pattern), mock.patch.object(sh, "expected_grid", return_value=expected):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)

    def ref_reuse_backend(self) -> VllmOmniBackend:
        """stack_omni:s16_first8_taylorseer_rr_p05c20 with the shift, initialised (closed at cleanup)."""
        config = {**copy.deepcopy(RR_P05C20), "model_path": str(self.tmp), sh.SECTION: {"shift": 3.0}}
        backend = VllmOmniBackend(config)
        backend.initialize()
        self.addCleanup(backend.close)
        return backend

    def test_with_reference_reuse_the_two_grids_must_agree(self) -> None:
        self.assertIsNone(vb.check_shift_with_ref_reuse([1.0, 0.5, 0.0], [1.0, 0.5, 0.0]))
        with self.assertRaisesRegex(RuntimeError, f"^{sh.SECTION} and {rr.SECTION} recorded different sigma grids"):
            vb.check_shift_with_ref_reuse([1.0, 0.51, 0.0], [1.0, 0.5, 0.0])
        self.ref_reuse_backend()
        self.assertLessEqual({rr.SETTINGS_ENV, go.SETTINGS_ENV, sh.SETTINGS_ENV}, set(os.environ))

    @needs_torch
    def test_generate_with_reference_reuse_compares_the_two_grids(self) -> None:
        backend = self.ref_reuse_backend()
        # generate compares the shift trace's sigmas with the ones reference reuse recorded (its summary mocked)
        expected = expected_of(trace_of(shifted(3.0, 16, n_target=solver_tests.TOKENS)), size=solver_tests.SIZE)

        def worker(ref_sigmas):
            def run(sampling):
                shifted(3.0, 16, n_target=solver_tests.TOKENS).forward(SimpleNamespace(sampling_params=sampling))
                for arg, report in ((go.TRACE_ARG, {}), (rr.TRACE_ARG, {"sigmas": ref_sigmas})):
                    Path(sampling.extra_args[arg]).write_text(json.dumps({"status": "passed", "report": report}))
            return run

        nudged = [*expected["sigmas"][:3], expected["sigmas"][3] + 1e-7, *expected["sigmas"][4:]]
        with mock.patch.object(sh, "expected_grid", return_value=expected), \
                mock.patch.object(go, "summarize", return_value={}), \
                mock.patch.object(rr, "summarize_telemetry", return_value={}):
            self.worker = worker(expected["sigmas"])
            self.assertEqual(backend.generate(self.inference_request()).metrics[sh.SECTION]["sigmas"],
                             expected["sigmas"])
            self.worker = worker(nudged)
            with self.assertRaisesRegex(RuntimeError, "different sigma grids"):
                backend.generate(self.inference_request())


@needs_torch
class WorkerImportTest(unittest.TestCase):
    def test_worker_import_installs_the_shift_innermost(self) -> None:
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline(_ShiftPipeline):
            pass

        modules = omni_modules(QwenImageEditPlusPipeline)
        for name in ("vllm", "vllm.distributed", "vllm.distributed.device_communicators",
                     "vllm.distributed.device_communicators.shm_broadcast"):
            modules[name] = types.ModuleType(name)
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        guidance, environ = solver_tests.schedule([[0, 6]], N), {}
        go.activate(guidance, sh.activate(sh.SigmaShiftSettings(3.0), {"num_gpus": 1}, environ), environ)
        importlib.import_module("editpace.backends.omni_worker_lock")
        self.addCleanup(vars(sys.modules["editpace.backends"]).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ), \
                mock.patch.object(sh, "check_sources") as check_sources:
            for env in (ro.SETTINGS_ENV, so.SETTINGS_ENV, rr.SETTINGS_ENV):
                os.environ.pop(env, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            pipeline = QwenImageEditPlusPipeline()
            with tempfile.TemporaryDirectory() as tmp:  # both patches run and trace (retrieve_timesteps: the fake's)
                shift_trace, guidance_trace = Path(tmp) / "shift.json", Path(tmp) / "guidance.json"
                pipeline.forward(request(shift_trace, guidance_trace=guidance_trace))
                self.assertEqual(sh.read_telemetry(shift_trace)["report"]["mu_used"], math.log(3.0))
                go.summarize(go.read_telemetry(guidance_trace), guidance, N, 1)
        self.assertEqual(worker.INSTALLED_SHIFT, sh.SigmaShiftSettings(3.0))
        check_sources.assert_called_once_with()
        # guidance, installed after the shift, wraps the shift's forward; prepare_timesteps is the shift's alone
        self.assertEqual(pipeline._guidance_omni_originals["forward"].__module__, "editpace.backends.shift_omni")
        self.assertIs(pipeline._sigma_shift_omni_originals["forward"].__func__, _ShiftPipeline.forward)
        self.assertNotIn("prepare_timesteps", pipeline._guidance_omni_originals)


# --- diffusers' scheduler and the real vLLM-Omni class (server, CPU only) ------------------------------------------
TABLE = {  # spec 2.6, 800 x 1312 = 4100 tokens; sigma per step, final 0 left out
    (12, 1.5): [1.000, 0.936, 0.869, 0.798, 0.722, 0.641, 0.555, 0.462, 0.364, 0.258, 0.143, 0.020],
    (12, "pipeline"): [1.000, 0.950, 0.895, 0.835, 0.768, 0.695, 0.614, 0.523, 0.421, 0.305, 0.173, 0.020],
    (12, 3.0): [1.000, 0.963, 0.922, 0.875, 0.822, 0.760, 0.688, 0.603, 0.501, 0.376, 0.220, 0.020],
    (14, "pipeline"): [1.000, 0.958, 0.913, 0.864, 0.812, 0.754, 0.692, 0.623, 0.548, 0.464, 0.372, 0.268, 0.152,
                       0.020],
    (16, "pipeline"): [1.000, 0.964, 0.926, 0.885, 0.841, 0.794, 0.744, 0.689, 0.630, 0.566, 0.495, 0.418, 0.334, 0.240,
                       0.136, 0.020]}
# (width, height) with 16, 4056 and 4100 packed latent tokens
SIZES = {16: (64, 64), 4056: (832, 1248), 4100: (800, 1312)}


@solver_tests.needs_diffusers
class ShiftGridTest(unittest.TestCase):
    """expected_grid, the grid the backend recomputes for every request, on diffusers' own
    FlowMatchEulerDiscreteScheduler with the 2511 scheduler config(this machine may have no
    diffusers)."""

    def test_the_expected_grid_is_the_design_table(self) -> None:
        for (steps, shift), table in TABLE.items():
            with self.subTest(steps=steps, shift=shift):
                grid = sh.expected_grid(SCHEDULER_CONFIG, steps, 800, 1312, sh.SigmaShiftSettings(shift))
                self.assertEqual((grid["image_seq_len"], grid["sigmas"][-1]), (4100, 0.0))
                for got, want in zip(grid["sigmas"][:-1], table, strict=True):
                    self.assertLessEqual(abs(got - want), 5e-4 + 1e-9, (got, want))
        pipe = sh.expected_grid(SCHEDULER_CONFIG, 16, 800, 1312, sh.SigmaShiftSettings("pipeline"))
        self.assertAlmostEqual(pipe["mu"], 0.69375, places=12)
        self.assertAlmostEqual(math.exp(pipe["mu"]), 2.0012, places=4)
        # the sigmas the rr_p05c20 trace recorded at this size (spec 2.3)
        self.assertEqual([round(s, 5) for s in pipe["sigmas"][:3]], [1.0, 0.96419, 0.92599])
        three = sh.expected_grid(SCHEDULER_CONFIG, 12, 800, 1312, sh.SigmaShiftSettings(3.0))
        self.assertEqual(three["mu"], math.log(3.0))
        self.assertAlmostEqual(three["mu_pipeline"], 0.69375, places=12)

    def test_the_expected_grid_is_diffusers_scheduler_with_the_settings_mu(self) -> None:
        for steps in (1, 12, 14, 16):
            for tokens, size in SIZES.items():
                for shift in ("pipeline", 1.5, 3.0):
                    with self.subTest(steps=steps, tokens=tokens, shift=shift):
                        grid = sh.expected_grid(SCHEDULER_CONFIG, steps, *size, sh.SigmaShiftSettings(shift))
                        # the 2511 config's base_image_seq_len, max_image_seq_len, base_shift and max_shift
                        mu = calculate_shift(tokens, 256, 8192, 0.5, 0.9) if shift == "pipeline" else math.log(shift)
                        scheduler = solver_tests.FlowMatchEulerDiscreteScheduler(**QWEN_SCHEDULER)
                        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device="cpu", mu=mu)
                        self.assertEqual((grid["image_seq_len"], grid["mu"]), (tokens, mu))
                        self.assertEqual(grid["mu_pipeline"], calculate_shift(tokens, 256, 8192, 0.5, 0.9))
                        # bit for bit; at one step shift_terminal's stretch divides by zero: [nan, 0] in both
                        for key, want in (("sigmas", scheduler.sigmas), ("timesteps", scheduler.timesteps)):
                            torch.testing.assert_close(torch.tensor(grid[key], dtype=want.dtype), want, rtol=0, atol=0,
                                                       equal_nan=steps == 1)


@unittest.skipUnless(solver_tests.HAS_OMNI, "needs vllm_omni, torch and diffusers")
class ShiftOmniClassTest(unittest.TestCase):
    """The shift inside the real vLLM-Omni 0.26 QwenImageEditPlusPipeline (server, CPU only): test_solver_omni's
    real-class instance without weights (toy transformer, the 2511 scheduler from the model's own config), the real
    prepare_timesteps it replaces, the real retrieve_timesteps it calls and the real diffuse loop with sequential CFG.
    forward is replaced by those calls and the patch wraps it, as in the worker."""

    setUp = solver_tests.OmniClassTest.setUp
    bare_pipeline = solver_tests.OmniClassTest.bare_pipeline
    inputs = staticmethod(solver_tests.OmniClassTest.inputs)
    loop = solver_tests.OmniClassTest.loop

    def patched(self, shift, steps: int, do_true_cfg: bool = True, scheduler=None):
        """A bare pipeline whose forward runs self.loop for `steps` steps, with the shift attached afterwards."""
        pipeline = self.bare_pipeline()
        if scheduler is not None:
            pipeline.scheduler = scheduler
        pipeline.forward = lambda req: self.loop(pipeline, steps, do_true_cfg)
        sh.attach(pipeline, sh.SigmaShiftSettings(shift))
        return pipeline

    @staticmethod
    def traced(pipeline) -> tuple:
        """One request with a trace path: (output, telemetry)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shift.json"
            got = pipeline.forward(request(path))
            return got, sh.read_telemetry(path)

    def test_the_pipeline_mu_is_the_modules_calculate_shift(self) -> None:
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import calculate_shift as real

        for seq_len in (6, 3996, 4100, 4200):
            with self.subTest(seq_len=seq_len):
                self.assertEqual(so.pipeline_mu(self.scheduler_config, seq_len), real(seq_len, 256, 8192, 0.5, 0.9))
                self.assertEqual(sh.mu_for(sh.SigmaShiftSettings("pipeline"), self.scheduler_config, seq_len),
                                 real(seq_len, 256, 8192, 0.5, 0.9))

    def test_identity_grid_is_the_original_prepare_timesteps_bit_for_bit(self) -> None:
        for steps in (1, 12, 16):
            for seq_len in (TOKENS, 4100):
                with self.subTest(steps=steps, seq_len=seq_len):
                    reference = self.bare_pipeline()
                    want, want_n = reference.prepare_timesteps(steps, None, seq_len)  # the real class's own
                    pipeline = self.patched("pipeline", steps)
                    got, n = pipeline.prepare_timesteps(steps, None, seq_len)
                    self.assertEqual((n, want_n), (steps, steps))
                    for real, ours in ((reference.scheduler.sigmas, pipeline.scheduler.sigmas), (want, got)):
                        torch.testing.assert_close(ours, real, rtol=0, atol=0, equal_nan=steps == 1)
                    self.assertIs(hook(pipeline).grid["sigmas"], pipeline.scheduler.sigmas)

    def test_shift_3_on_the_real_class_is_the_backends_expected_grid(self) -> None:
        settings = sh.SigmaShiftSettings(3.0)
        pipeline = self.patched(3.0, N)
        _, telemetry = self.traced(pipeline)
        expected = sh.expected_grid(self.scheduler_config, N, *SIZE, settings)
        summary = sh.summarize(telemetry, settings, expected, 1)
        self.assertTrue(summary["grid_matches_expected"])
        self.assertEqual((summary["image_seq_len"], summary["mu_used"], summary["steps"]), (TOKENS, math.log(3.0), N))
        # the same float32 computation on the same CPU: equal, not only within grid_matches' tolerance
        self.assertEqual((summary["sigmas"], summary["timesteps"]), (expected["sigmas"], expected["timesteps"]))
        self.assertEqual(pipeline.scheduler.step_index, N)
        self.assertEqual(pipeline.transformer.calls, 2 * N)

    def test_a_nudged_mu_another_size_or_a_config_without_max_shift_is_refused(self) -> None:
        refused = f"{sh.SECTION} trace refused: "
        config = self.scheduler_config
        nudged = sh.SigmaShiftSettings(3.0000001)
        _, telemetry = self.traced(self.patched(nudged.shift, N))
        with self.assertRaisesRegex(RuntimeError, f"^{refused}the sigma grid differs[^;]*$"):  # mu off by 3.3e-8
            sh.summarize(telemetry, nudged, sh.expected_grid(config, N, *SIZE, sh.SigmaShiftSettings(3.0)), 1)
        _, telemetry = self.traced(self.patched(3.0, N))
        with self.assertRaisesRegex(RuntimeError, f"^{refused}latent sequence length 6 != 16 of 64x64"):
            sh.summarize(telemetry, sh.SigmaShiftSettings(3.0),
                         sh.expected_grid(config, N, 64, 64, sh.SigmaShiftSettings(3.0)), 1)
        # a scheduler built without max_shift: the pipeline reads diffusers' default 1.15 in place of the model's 0.9
        without = {key: value for key, value in config.items() if key != "max_shift"}
        for shift, pattern in (("pipeline", "the sigma grid differs"), (3.0, r"mu_pipeline [^;]*$")):
            with self.subTest(shift=shift):
                scheduler = solver_tests.FlowMatchEulerDiscreteScheduler.from_config(without)
                self.assertEqual(scheduler.config.get("max_shift", 1.15), 1.15)
                settings = sh.SigmaShiftSettings(shift)
                _, telemetry = self.traced(self.patched(shift, N, scheduler=scheduler))
                with self.assertRaisesRegex(RuntimeError, f"^{refused}{pattern}"):
                    sh.summarize(telemetry, settings, sh.expected_grid(config, N, *SIZE, settings), 1)

    def test_identity_in_the_real_loop_is_the_unpatched_loop(self) -> None:
        expected = self.loop(self.bare_pipeline(), N)
        identity = self.patched("pipeline", N)
        got, telemetry = self.traced(identity)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertEqual(identity.transformer.calls, 2 * N)
        sh.summarize(telemetry, sh.SigmaShiftSettings("pipeline"),
                     sh.expected_grid(self.scheduler_config, N, *SIZE, sh.SigmaShiftSettings("pipeline")), 1)
        shifted_ = self.patched(3.0, N).forward(request())
        self.assertEqual(shifted_.dtype, torch.bfloat16)
        self.assertFalse(torch.equal(shifted_, expected))

    def test_the_one_step_start_up_run_passes_on_the_real_class(self) -> None:
        """Review focus 1: vLLM-Omni's start-up dummy run (one step, no negative prompt, no trace path)."""
        expected = self.loop(self.bare_pipeline(), 1, do_true_cfg=False)
        self.assertTrue(torch.isnan(expected.float()).all())  # the one-step 2511 grid is [nan, 0]
        for shift in ("pipeline", 3.0):
            with self.subTest(shift=shift), mock.patch.object(Path, "write_text") as write:
                pipeline = self.patched(shift, 1, do_true_cfg=False)
                got = pipeline.forward(request(scale=1.0))
                torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
                write.assert_not_called()
                report = hook(pipeline).report()
                self.assertEqual((report["steps"], report["num_steps"]), (1, 1))
                self.assertTrue(math.isnan(report["sigmas"][0]))
                self.assertEqual(pipeline.transformer.calls, 1)

    def test_source_hashes_match_the_installed_libraries(self) -> None:
        plus, edit = (importlib.import_module(name) for name in (PLUS, EDIT))
        # the function the wrapper calls is the one whose source is pinned (vLLM-Omni imports it)
        self.assertIs(plus.retrieve_timesteps, edit.retrieve_timesteps)
        self.assertEqual(sh.SOURCE_HASHES, PINS)
        sh.check_sources()
        for name in sh.SOURCE_HASHES:
            with self.subTest(name), mock.patch.dict(sh.SOURCE_HASHES, {name: "0" * 64}):
                with self.assertRaisesRegex(RuntimeError, f"{sh.SECTION}: the installed sources of .* differ"):
                    sh.check_sources()
        original = edit.retrieve_timesteps

        def copy(*args, **kwargs):
            return original(*args, **kwargs)

        with mock.patch.object(plus, "retrieve_timesteps", copy):
            with self.assertRaisesRegex(RuntimeError, rf"{PLUS}\.retrieve_timesteps is not {EDIT}\.retrieve_timesteps"):
                sh.check_sources()


if __name__ == "__main__":
    unittest.main()
