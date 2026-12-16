"""Guidance truncation on vLLM-Omni (guidance_omni): the negative branch only inside uncond_ranges.

The fake pipeline is the vLLM-Omni-shaped one of test_real_omni (0.26 signatures; with do_true_cfg=False its
predict_noise_maybe_with_cfg returns the sliced positive-branch prediction, like cfg_parallel.py:155-160).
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

from editpace.backends import compute_reducers, magcache_qwen, omni_patch  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from editpace.contracts import InferenceRequest  # noqa: E402
from editpace.real_sampler import RealConfig  # noqa: E402

if torch is not None:
    from test_real_omni import K12, _FakeOmniPipeline, _FakeScheduler  # noqa: E402
else:  # pragma: no cover
    K12, _FakeOmniPipeline = {}, object
    _FakeScheduler = object

T = 16
FIRST8 = [[0, 8]]  # category_omni:cfg_s16_first8


class _RecordingPipeline(_FakeOmniPipeline):
    """Records what the (unwrapped) scheduler step receives at each index."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.seen: list = []

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg,
                                      per_request_scheduler=None, generator=None):
        self.seen.append((t, latents, noise_pred, do_true_cfg))
        return super().scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg,
                                                     per_request_scheduler, generator)


class _CombineMixin:
    """CFGParallelMixin's sequential path on one rank (vLLM-Omni 0.26 distributed/cfg_parallel.py:139-160, 162-176,
    178-222): predict_noise_maybe_with_cfg slices both branches, wraps each in a 1-tuple and hands them to
    self.combine_cfg_noise, which combines n + w (p - n), normalises through self.cfg_normalize_function and unwraps
    1-tuples; without true CFG it returns the sliced positive prediction."""

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        if not do_true_cfg:
            return self.predict_noise(**positive_kwargs)[:, :output_slice]
        positive = (self.predict_noise(**positive_kwargs)[:, :output_slice],)
        negative = (self.predict_noise(**negative_kwargs)[:, :output_slice],)
        return self.combine_cfg_noise(positive, negative, true_cfg_scale, cfg_normalize)

    def cfg_normalize_function(self, noise_pred, comb_pred):
        cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
        noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
        return comb_pred * (cond_norm / noise_norm)

    def combine_cfg_noise(self, positive_noise_pred, negative_noise_pred, true_cfg_scale, cfg_normalize=False):
        positive, negative = (p if isinstance(p, tuple) else (p,) for p in (positive_noise_pred, negative_noise_pred))
        results = []
        for p, n in zip(positive, negative):
            comb = n + true_cfg_scale * (p - n)
            if cfg_normalize:
                comb = self.cfg_normalize_function(p, comb)
            results.append(comb)
        return results[0] if len(results) == 1 else tuple(results)


class _CombinePipeline(_CombineMixin, _RecordingPipeline):
    pass


MAIN = [[0, 3]]  # the CFG cache's main mode: first3_cc8


def cc_patched(ranges, end, steps: int = T, **pipeline_kwargs) -> _CombinePipeline:
    pipeline = _CombinePipeline(steps=steps, **pipeline_kwargs)
    go.attach(pipeline, schedule(ranges, steps), cfg_cache_end=end)
    return pipeline


def trace_of(pipeline, scale: float = 4.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guidance.json"
        pipeline.forward(request(path, scale))
        return go.read_telemetry(path)


def branches(reference, latents, t) -> tuple:
    """The sliced (c, u) of the unpatched pipeline at these latents."""
    positive, negative = reference.branch_kwargs(latents, t)
    n = latents.size(1)
    return reference.predict_noise(**positive)[:, :n], reference.predict_noise(**negative)[:, :n]


def schedule(ranges, steps: int = T) -> CfgSchedule:
    return CfgSchedule.from_config({"uncond_ranges": ranges}, steps)


def request(trace: Path | None = None, scale: float = 4.0) -> SimpleNamespace:
    extra_args = go.trace_extra_args(trace) if trace else {}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args))


def patched(ranges, steps: int = T, **pipeline_kwargs) -> _RecordingPipeline:
    pipeline = _RecordingPipeline(steps=steps, **pipeline_kwargs)
    go.attach(pipeline, schedule(ranges, steps))
    return pipeline


def report(pipeline) -> dict:
    return pipeline._guidance_omni_hook.report()


def in_ranges(ranges) -> list[int]:
    return [step for start, end in ranges for step in range(start, end)]


def backend_config(steps: int = T, scale: float = 4.0, ranges=None) -> dict:
    return {"backend_kwargs": {"num_gpus": 1},
            "sampling_params": {"num_inference_steps": steps, "true_cfg_scale": scale},
            go.SECTION: {"uncond_ranges": FIRST8 if ranges is None else ranges}}


@unittest.skipIf(torch is None, "torch is required")
class PatchedLoopTest(unittest.TestCase):
    def test_full_range_is_bit_identical_to_the_unpatched_loop(self) -> None:
        reference = _FakeOmniPipeline(steps=T)
        expected = reference.forward(request())
        pipeline = patched([[0, T]])
        got = pipeline.forward(request())
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(pipeline.model_calls, reference.model_calls)
        self.assertEqual(pipeline.model_calls, 2 * T)
        self.assertEqual(report(pipeline)["uncond_indices"], list(range(T)))

    def test_negative_branch_runs_only_inside_the_ranges(self) -> None:
        for ranges in (FIRST8, [[0, 3], [9, 11], [15, 16]], [[0, 7]], []):
            with self.subTest(ranges=ranges):
                pipeline = patched(ranges)
                pipeline.forward(request())
                k = len(in_ranges(ranges))
                self.assertEqual(pipeline.model_calls, T + k)
                got = report(pipeline)
                self.assertEqual(got["uncond_indices"], in_ranges(ranges))
                self.assertEqual((got["steps_total"], got["uncond_forwards"], got["cond_only_steps"]),
                                 (T, k, T - k))

    def test_steps_outside_the_ranges_use_the_conditional_prediction(self) -> None:
        ranges = [[0, 5], [11, 13]]
        pipeline = patched(ranges)
        pipeline.forward(request())
        self.assertEqual(len(pipeline.seen), T)
        inside = set(in_ranges(ranges))
        for j, (t, latents, noise_pred, do_true_cfg) in enumerate(pipeline.seen):
            positive, negative = pipeline.branch_kwargs(latents, t)
            n = latents.size(1)
            cond = pipeline.predict_noise(**positive)[:, :n]
            guided = type(pipeline).predict_noise_maybe_with_cfg(pipeline, True, 4.0, positive, negative, True, n)
            self.assertTrue(do_true_cfg, j)  # the scheduler step sees the loop's own flag
            self.assertTrue(torch.equal(noise_pred, guided if j in inside else cond), j)
            if j not in inside:
                self.assertFalse(torch.equal(noise_pred, guided), j)
                # Diffusers' cond_only (cfg_schedule.CfgController) answers the uncond call with the cond
                # output, so the pipeline's combine + rescale gives back exactly the cond prediction.
                comb = cond + 4.0 * (cond - cond)
                diffusers = comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
                self.assertTrue(torch.equal(noise_pred, diffusers), j)

    def test_second_request_restarts_the_step_count(self) -> None:
        pipeline = patched(FIRST8)
        first = pipeline.forward(request())
        first_report = report(pipeline)
        second = pipeline.forward(request())
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(report(pipeline), first_report)
        self.assertEqual(first_report["uncond_indices"], list(range(8)))
        self.assertEqual(pipeline.model_calls, 2 * (T + 8))

        failing = patched(FIRST8)
        failing.fail_at_call = 5  # step 2's negative branch
        with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
            failing.forward(request())
        failing.fail_at_call = None
        self.assertTrue(torch.equal(failing.forward(request()), first))
        self.assertEqual(report(failing), first_report)

    def test_partial_loop_raises(self) -> None:
        pipeline = patched(FIRST8)
        pipeline.stop_after = T - 1
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, f"{T - 1} of {T} denoising steps"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())

    def test_scheduler_index_mismatch_raises(self) -> None:
        pipeline = patched(FIRST8, scheduler=_FakeScheduler(T, jump_at=2))
        with self.assertRaisesRegex(RuntimeError, "step_index 4 != guidance_omni step 3"):
            pipeline.forward(request())

    def test_a_loop_without_true_cfg_passes_through(self) -> None:
        # vLLM-Omni's startup dummy run has no negative prompt (do_true_cfg False): nothing to truncate.
        reference = _FakeOmniPipeline(steps=T)
        expected = reference.forward(request(scale=1.0))
        pipeline = patched(FIRST8)
        self.assertTrue(torch.equal(pipeline.forward(request(scale=1.0)), expected))
        self.assertEqual(pipeline.model_calls, T)
        self.assertEqual(report(pipeline)["uncond_indices"], [])

    def test_attach_twice_does_not_double_wrap(self) -> None:
        pipeline = patched(FIRST8)
        go.attach(pipeline, schedule(FIRST8))
        for name in ("forward", "predict_noise_maybe_with_cfg"):
            self.assertIs(pipeline._guidance_omni_originals[name].__func__, getattr(_RecordingPipeline, name))
        self.assertNotIn("scheduler_step_maybe_with_cfg", pipeline.__dict__)
        pipeline.forward(request())
        self.assertEqual(pipeline.model_calls, T + 8)


@unittest.skipIf(torch is None, "torch is required")
class TelemetryTest(unittest.TestCase):
    def test_rank0_trace_round_trip(self) -> None:
        pipeline = patched(FIRST8)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline.forward(request(trace))
            telemetry = go.read_telemetry(trace)
        self.assertEqual(telemetry["settings"], {"uncond_ranges": FIRST8})
        self.assertEqual(go.summarize(telemetry, schedule(FIRST8), T, 1), {
            "steps_total": T, "uncond_forwards": 8, "cond_only_steps": T - 8, "uncond_indices": list(range(8)),
            "world_size": 1})

    def test_summarize_refuses_a_trace_that_does_not_match_the_config(self) -> None:
        pipeline = patched(FIRST8)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline.forward(request(trace))
            telemetry = go.read_telemetry(trace)
            pipeline.forward(request(trace, scale=1.0))  # a loop without guidance: no negative branch at all
            unguided = go.read_telemetry(trace)
        for bad_schedule, steps, data in ((schedule([[0, 7]]), T, telemetry), (schedule(FIRST8, 20), 20, telemetry),
                                          (schedule(FIRST8), T, unguided)):
            with self.subTest(steps=steps, ranges=bad_schedule.uncond_ranges):
                with self.assertRaisesRegex(RuntimeError, "guidance_omni trace does not match"):
                    go.summarize(data, bad_schedule, steps, 1)

    def test_summarize_refuses_a_trace_from_another_world_size(self) -> None:
        pipeline = patched(FIRST8)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline.forward(request(trace))
            one_rank = go.read_telemetry(trace)
            with mock.patch.object(omni_patch, "distributed", return_value=(0, 2)):
                pipeline.forward(request(trace))
            two_ranks = go.read_telemetry(trace)
        self.assertEqual(go.summarize(two_ranks, schedule(FIRST8), T, 2)["world_size"], 2)
        for telemetry, gpus, seen in ((one_rank, 2, 1), (two_ranks, 1, 2)):
            with self.subTest(gpus=gpus):
                with self.assertRaisesRegex(RuntimeError, f"guidance_omni trace world size {seen} != num_gpus {gpus}"):
                    go.summarize(telemetry, schedule(FIRST8), T, gpus)

    def test_read_telemetry_refuses_missing_or_failed_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "missing"):
                go.read_telemetry(path)
            path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                go.read_telemetry(path)


class SettingsTest(unittest.TestCase):
    def test_validate_returns_the_cfg_schedule(self) -> None:
        self.assertEqual(go.validate(backend_config()), CfgSchedule(uncond_ranges=((0, 8),)))
        self.assertEqual(go.validate(backend_config(steps=14, ranges=[[0, 7]])), CfgSchedule(uncond_ranges=((0, 7),)))
        self.assertEqual(go.validate(backend_config(ranges=[])), CfgSchedule(uncond_ranges=()))

    def test_validate_rejects_other_keys_and_bad_ranges(self) -> None:
        bad_sections = {
            "noedit_ranges": {"uncond_ranges": FIRST8, "noedit_ranges": [[10, 12]]},
            "adaptive_gamma": {"uncond_ranges": FIRST8, "adaptive_gamma": 0.99},
            "diagnostics": {"uncond_ranges": FIRST8, "diagnostics": True},
            "unknown": {"uncond_ranges": FIRST8, "first": 8},
            "missing": {},
            "none": {"uncond_ranges": None},
            "not a list": {"uncond_ranges": "0-8"},
            "past the last step": {"uncond_ranges": [[0, T + 1]]},
            "empty range": {"uncond_ranges": [[4, 4]]},
            "negative start": {"uncond_ranges": [[-1, 4]]},
            "overlap": {"uncond_ranges": [[0, 5], [4, 8]]},
            "not integers": {"uncond_ranges": [[0, 8.0]]},
        }
        for label, section in bad_sections.items():
            with self.subTest(label):
                config = backend_config()
                config[go.SECTION] = section
                with self.assertRaises(ValueError):
                    go.validate(config)
        with self.assertRaisesRegex(ValueError, "accepts only uncond_ranges"):
            go.validate({**backend_config(), go.SECTION: bad_sections["noedit_ranges"]})
        with self.assertRaisesRegex(ValueError, "true_cfg_scale"):
            go.validate(backend_config(scale=1.0))

    def test_activate_exports_settings_and_sets_the_shared_worker_extension(self) -> None:
        environ: dict[str, str] = {}
        backend_kwargs = {"num_gpus": 1}
        kwargs = go.activate(schedule(FIRST8), backend_kwargs, environ)
        self.assertEqual(kwargs, {**backend_kwargs, "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertNotIn("worker_extension_cls", backend_kwargs)
        self.assertEqual(json.loads(environ[go.SETTINGS_ENV]), {"uncond_ranges": FIRST8})

    def test_activate_refuses_an_existing_worker_extension(self) -> None:
        environ: dict[str, str] = {}
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            go.activate(schedule(FIRST8), {"worker_extension_cls": "x.Y"}, environ)
        self.assertEqual(environ, {})


@unittest.skipIf(torch is None, "torch is required")
class InstallTest(unittest.TestCase):
    def test_install_attaches_after_init(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        go.install(schedule(FIRST8), Pipeline)
        go.install(schedule(FIRST8), Pipeline)
        self.assertIs(Pipeline.__init__._guidance_omni_original, _FakeOmniPipeline.__init__)
        pipeline = Pipeline(steps=T)
        self.assertIs(pipeline._guidance_omni_originals["predict_noise_maybe_with_cfg"].__func__,
                      _FakeOmniPipeline.predict_noise_maybe_with_cfg)
        self.assertNotIn("_guidance_omni_originals", _FakeOmniPipeline().__dict__)  # the base class is untouched
        pipeline.forward(request())
        self.assertEqual(pipeline.model_calls, T + 8)

    def test_init_hooks_keep_their_own_markers(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        ro.install(RealConfig(**K12), Pipeline)
        real_init = Pipeline.__init__
        go.install(schedule(FIRST8), Pipeline)
        guidance_init = Pipeline.__init__
        self.assertIs(guidance_init._guidance_omni_original, real_init)
        self.assertFalse(hasattr(guidance_init, "_real_omni_original"))  # functools.wraps would copy it
        ro.install(RealConfig(**K12), Pipeline)
        self.assertIs(Pipeline.__init__._real_omni_original, guidance_init)  # wraps guidance, does not unwrap it
        self.assertFalse(hasattr(Pipeline.__init__, "_guidance_omni_original"))

    def test_install_from_env(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        self.assertIsNone(go.install_from_env({}, Pipeline))
        self.assertIsNone(go.install_from_env({go.SETTINGS_ENV: ""}, Pipeline))
        self.assertNotIn("_guidance_omni_originals", Pipeline().__dict__)
        environ: dict[str, str] = {}
        go.activate(schedule(FIRST8), {}, environ)
        self.assertEqual(go.install_from_env(environ, Pipeline), schedule(FIRST8))
        self.assertIn("_guidance_omni_originals", Pipeline().__dict__)
        with self.assertRaises(ValueError):
            go.install_from_env({go.SETTINGS_ENV: json.dumps({"uncond_ranges": FIRST8, "adaptive_gamma": 0.9})},
                                Pipeline)

    def test_worker_import_installs_the_guidance_patch(self) -> None:
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline(_FakeOmniPipeline):
            pass

        modules = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.distributed", "vllm.distributed.device_communicators",
            "vllm.distributed.device_communicators.shm_broadcast",
            "vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
            "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus")}
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        modules["vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"].QwenImageEditPlusPipeline = (
            QwenImageEditPlusPipeline)
        environ: dict[str, str] = {}
        go.activate(schedule(FIRST8), {}, environ)
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ):
            os.environ.pop(ro.SETTINGS_ENV, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")

            self.assertIsNone(worker.INSTALLED_SETTINGS)  # no ReAL settings: ReAL is not installed
            self.assertEqual(worker.INSTALLED_GUIDANCE, schedule(FIRST8))
            self.assertTrue(MessageQueue.enqueue._qwen_locked)
            pipeline = QwenImageEditPlusPipeline(steps=T)
            self.assertIn("_guidance_omni_originals", pipeline.__dict__)
            self.assertNotIn("_real_omni_originals", pipeline.__dict__)
            pipeline.forward(request())
            self.assertEqual(pipeline.model_calls, T + 8)


class BackendTest(unittest.TestCase):
    """VllmOmniBackend with a fake vllm_omni package, as in test_real_omni.BackendTest."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "model_index.json").write_text(
            json.dumps({"_class_name": "QwenImageEditPlusPipeline"}), encoding="utf-8")
        self.omnis: list = []
        self.worker = None
        test = self

        class Omni:
            def __init__(self, model: str, **kwargs) -> None:
                self.model, self.kwargs, self.closed = model, kwargs, False
                test.omnis.append(self)

            def generate(self, prompt, sampling, use_tqdm=True):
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
        for env in (go.SETTINGS_ENV, ro.SETTINGS_ENV, magcache_qwen.SETTINGS_ENV,
                    *(reducer.settings_env for reducer in compute_reducers.registered_reducers())):
            os.environ.pop(env, None)

    def config(self, **backend_kwargs) -> dict:
        """A one-GPU config with the FIRST8 guidance_omni section; backend_kwargs override it."""
        config = backend_config()
        config["model_path"] = str(self.tmp)
        config["backend_kwargs"].update({"cache_backend": "none", **backend_kwargs})
        config["sampling_params"].update(guidance_scale=1.0, negative_prompt=" ", max_sequence_length=512,
                                         num_outputs_per_prompt=1, output_type="pil")
        return config

    def assert_refused(self, config: dict, error: type, pattern: str) -> None:
        with self.assertRaisesRegex(error, pattern):
            VllmOmniBackend(config).initialize()
        self.assertEqual(self.omnis, [])
        self.assertNotIn(go.SETTINGS_ENV, os.environ)
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)

    def test_guidance_section_loads_the_shared_worker_extension(self) -> None:
        config = self.config()
        backend = VllmOmniBackend(config)
        info = backend.initialize()
        (omni,) = self.omnis
        self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), {"uncond_ranges": FIRST8})
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        self.assertEqual(info[go.SECTION], {"uncond_ranges": FIRST8})
        self.assertIsNone(info[ro.SECTION])
        backend.close()
        self.assertNotIn(go.SETTINGS_ENV, os.environ)
        self.assertTrue(omni.closed)
        del config[go.SECTION]
        backend = VllmOmniBackend(config)
        self.assertIsNone(backend.initialize()[go.SECTION])
        self.assertNotIn("worker_extension_cls", self.omnis[-1].kwargs)
        backend.close()

    def test_guidance_with_real_sampler_without_a_barrier_at_the_cut_is_refused(self) -> None:
        # with real_sampler.barriers [8] the pair runs on one GPU (tests/test_stack_omni.py)
        config = self.config()
        config["sampling_params"]["num_inference_steps"] = 40
        config[ro.SECTION] = {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}
        self.assert_refused(config, ValueError, rf"{ro.SECTION}.*{go.SECTION}.*missing \[8\]")

    def test_guidance_with_an_enabled_magcache_section_is_refused(self) -> None:
        config = self.config(cache_backend="mag_cache", cache_config={"num_inference_steps": T})
        config[magcache_qwen.SECTION] = {"enabled": True}
        self.assert_refused(config, ValueError, f"{go.SECTION}.*{magcache_qwen.SECTION}")
        self.assertNotIn(magcache_qwen.SETTINGS_ENV, os.environ)
        config = self.config()
        config[magcache_qwen.SECTION] = {"enabled": False}  # a disabled section changes nothing
        backend = VllmOmniBackend(config)
        self.assertEqual(backend.initialize()[go.SECTION], {"uncond_ranges": FIRST8})
        backend.close()

    def test_guidance_with_a_compute_reducer_is_refused(self) -> None:
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        config = self.config()
        config[reducer.name] = {"enabled": True}
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused(config, ValueError, f"{go.SECTION}.*{reducer.name}")
        self.assertNotIn(reducer.settings_env, os.environ)

    def test_guidance_with_a_cache_backend_other_than_teacache_or_cachedit_on_one_gpu_is_refused(self) -> None:
        self.assert_refused(self.config(cache_backend="mag_cache"), ValueError, f"{go.SECTION}.*mag_cache")
        # TeaCache and cache-dit on more than one GPU stay refused; on one GPU the guidance patch keeps their state on
        # the branch (tests/test_stack_omni.py TeaCache*Test, tests/test_cachedit_guidance.py)
        for cache_backend, flag in (("tea_cache", go.TEACACHE_BRANCH), ("cache_dit", go.CACHEDIT_BRANCH)):
            with self.subTest(cache_backend):
                self.omnis.clear()
                self.assert_refused(
                    self.config(cache_backend=cache_backend, num_gpus=2, parallel_config={"ulysses_degree": 2}),
                    ValueError, f"{go.SECTION} with backend_kwargs.cache_backend='{cache_backend}' runs on one GPU")
                backend = VllmOmniBackend(self.config(cache_backend=cache_backend))
                self.assertEqual(backend.initialize()[go.SECTION], {"uncond_ranges": FIRST8, flag: True})
                backend.close()

    def test_guidance_with_cfg_parallel_is_refused(self) -> None:
        config = self.config(num_gpus=2, parallel_config={"cfg_parallel_size": 2})
        self.assert_refused(config, ValueError, f"{go.SECTION}.*cfg_parallel_size")
        # sequence parallelism alone keeps both branches on every rank, so it is not refused
        backend = VllmOmniBackend(self.config(num_gpus=2, parallel_config={"ulysses_degree": 2}))
        backend.initialize()
        self.assertEqual(self.omnis[-1].kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        backend.close()

    def test_inherited_guidance_env_is_refused(self) -> None:
        os.environ[go.SETTINGS_ENV] = json.dumps({"uncond_ranges": FIRST8})
        baseline = self.config()
        del baseline[go.SECTION]
        for config in (self.config(), baseline):
            with self.subTest(guidance=go.SECTION in config):
                with self.assertRaisesRegex(RuntimeError, f"must not inherit {go.SETTINGS_ENV}"):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_reads_a_guidance_trace_for_every_request(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        pipeline = patched(FIRST8)
        self.worker = lambda sampling: pipeline.forward(SimpleNamespace(sampling_params=sampling))
        request_ = InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                    input_path=self.tmp / "input.png", seed=0, width=64, height=64)
        metrics = backend.generate(request_).metrics
        trace = Path(metrics[f"{go.SECTION}_trace_path"])
        self.assertEqual(trace.parent, request_.input_path.parent)
        self.assertTrue(trace.name.startswith(f"{go.SECTION}-"))
        self.assertEqual(metrics[go.SECTION]["uncond_indices"], list(range(8)))
        self.assertEqual(metrics[go.SECTION], go.summarize(go.read_telemetry(trace), schedule(FIRST8), T, 1))
        wrong = patched([[0, 4]])  # a worker running another schedule than the config's
        self.worker = lambda sampling: wrong.forward(SimpleNamespace(sampling_params=sampling))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            backend.generate(request_)
        self.worker = None  # the patch was not installed in the worker: no trace, so no image labelled truncated
        with self.assertRaisesRegex(RuntimeError, "telemetry missing"):
            backend.generate(request_)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_refuses_a_guidance_trace_from_another_world_size(self) -> None:
        # sequence parallelism on 2 GPUs (allowed with guidance_omni): the trace must come from 2 ranks
        backend = VllmOmniBackend(self.config(num_gpus=2, parallel_config={"ulysses_degree": 2}))
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                    input_path=self.tmp / "input.png", seed=0, width=64, height=64)
        pipeline = patched(FIRST8)

        def run(sampling, world_size):
            with mock.patch.object(omni_patch, "distributed", return_value=(0, world_size)):
                pipeline.forward(SimpleNamespace(sampling_params=sampling))

        self.worker = lambda sampling: run(sampling, 2)
        self.assertEqual(backend.generate(request_).metrics[go.SECTION]["world_size"], 2)
        self.worker = lambda sampling: run(sampling, 1)
        with self.assertRaisesRegex(RuntimeError, "world size 1 != num_gpus 2"):
            backend.generate(request_)


def cfg_cache_config(ranges, end) -> dict:
    return {**backend_config(), go.SECTION: {"uncond_ranges": ranges, "cfg_cache_end": end}}


class CfgCacheSettingsTest(unittest.TestCase):
    """guidance_omni.cfg_cache_end: accepted only with uncond_ranges [[0, k]] and k <= end <= N (Decision 1)."""

    def test_validate_cfg_cache_returns_the_end_or_none(self) -> None:
        self.assertIsNone(go.validate_cfg_cache(backend_config(), go.validate(backend_config())))
        config = cfg_cache_config(MAIN, 8)
        self.assertEqual(go.validate(config), CfgSchedule(uncond_ranges=((0, 3),)))
        self.assertEqual(go.validate_cfg_cache(config, go.validate(config)), 8)
        identity = cfg_cache_config(FIRST8, 8)
        self.assertEqual(go.validate_cfg_cache(identity, go.validate(identity)), 8)
        self.assertEqual(go.validate_cfg_cache(cfg_cache_config(MAIN, T), schedule(MAIN)), T)

    def test_validate_cfg_cache_refuses_other_ranges_and_ends(self) -> None:
        cases = (([[1, 3]], 8, r"needs uncond_ranges \[\[0, k\]\]"), ([[0, 2], [4, 6]], 8, r"needs uncond_ranges"),
                 ([], 8, r"needs uncond_ranges"), (MAIN, 2, "cfg_cache_end 2 is before the end 3"),
                 (MAIN, 17, "cfg_cache_end 17 is past num_inference_steps 16"),
                 *((MAIN, end, "must be an integer") for end in (8.0, True, "8", None)))
        for ranges, end, pattern in cases:
            with self.subTest(ranges=ranges, end=end):
                config = cfg_cache_config(ranges, end)
                with self.assertRaisesRegex(ValueError, pattern):
                    go.validate_cfg_cache(config, go.validate(config))
        for section in ({"cfg_cache_end": 8}, {"uncond_ranges": MAIN, "cfg_cache_end": 8, "first": 3}):
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, r"accepts only uncond_ranges and cfg_cache_end \(uncond_ranges "
                                                        r"required\)"):
                    go.validate({**backend_config(), go.SECTION: section})

    def test_settings_write_the_end_only_when_set(self) -> None:
        self.assertEqual(go.settings(schedule(FIRST8)), {"uncond_ranges": FIRST8})
        self.assertEqual(go.settings(schedule(FIRST8), cfg_cache_end=None), {"uncond_ranges": FIRST8})
        self.assertEqual(go.settings(schedule(MAIN), cache_branch=go.CACHEDIT, cfg_cache_end=8),
                         {"uncond_ranges": MAIN, "cachedit_branch": True, "cfg_cache_end": 8})
        environ: dict[str, str] = {}
        go.activate(schedule(MAIN), {}, environ, cfg_cache_end=8)
        self.assertEqual(json.loads(environ[go.SETTINGS_ENV]), {"uncond_ranges": MAIN, "cfg_cache_end": 8})

    def test_the_cfg_cache_plan(self) -> None:
        self.assertEqual(go.cfg_cache_plan(schedule(MAIN), 8, 16), ["cfg"] * 3 + ["cached"] * 5 + ["cond"] * 8)
        self.assertEqual(go.cfg_cache_plan(schedule(FIRST8), 8, 16), ["cfg"] * 8 + ["cond"] * 8)
        self.assertEqual(go.cfg_cache_plan(schedule(MAIN), 16, 16), ["cfg"] * 3 + ["cached"] * 13)

    @unittest.skipIf(torch is None, "torch is required")
    def test_install_from_env_reads_the_end(self) -> None:
        class Pipeline(_CombinePipeline):
            pass

        environ: dict[str, str] = {}
        go.activate(schedule(MAIN), {}, environ, cfg_cache_end=8)
        self.assertEqual(go.install_from_env(environ, Pipeline), schedule(MAIN))
        pipeline = Pipeline(steps=T)
        self.assertEqual(pipeline._guidance_omni_hook.cfg_cache_end, 8)
        self.assertIn("combine_cfg_noise", pipeline.__dict__)
        self.assertIs(pipeline._guidance_omni_combine_original["combine_cfg_noise"].__func__,
                      _CombineMixin.combine_cfg_noise)
        self.assertEqual(set(pipeline._guidance_omni_originals), {"forward", "predict_noise_maybe_with_cfg",
                                                                  "predict_noise"})
        for bad, pattern in (({"uncond_ranges": MAIN, "cfg_cache_end": 2}, "cfg_cache_end 2 is before the end 3"),
                             ({"uncond_ranges": [[1, 3]], "cfg_cache_end": 8}, "needs uncond_ranges"),
                             ({"uncond_ranges": MAIN, "cfg_cache_end": None}, "must be an integer")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, pattern):
                    go.install_from_env({go.SETTINGS_ENV: json.dumps(bad)}, Pipeline)
        environ = {}
        go.activate(schedule(MAIN), {}, environ)
        self.assertEqual(go.install_from_env(environ, Pipeline), schedule(MAIN))
        plain = Pipeline(steps=T)
        self.assertIsNone(plain._guidance_omni_hook.cfg_cache_end)
        self.assertNotIn("combine_cfg_noise", plain.__dict__)
        self.assertNotIn("_guidance_omni_combine_original", plain.__dict__)
        bare = _CombinePipeline(steps=T)
        with self.assertRaisesRegex(ValueError, "cfg_cache_end 2 is before the end 3"):
            go.attach(bare, schedule(MAIN), cfg_cache_end=2)  # attach checks the end itself, before wrapping
        self.assertNotIn("_guidance_omni_originals", bare.__dict__)

    def test_cfg_cache_sources_are_pinned_and_must_be_the_mixins(self) -> None:
        """On vLLM-Omni's own class: the pinned sources, and the pipeline's combine and normalise are the mixin's."""
        mixin = type("CFGParallelMixin", (), {"combine_cfg_noise": lambda self: None,
                                              "cfg_normalize_function": lambda self: None})
        overriding = type("QwenImageEditPlusPipeline", (mixin,), {"cfg_normalize_function": lambda self: None})
        names = {"vllm_omni": None, "vllm_omni.diffusion": None, "vllm_omni.diffusion.distributed": None,
                 "vllm_omni.diffusion.distributed.cfg_parallel": {"CFGParallelMixin": mixin},
                 "vllm_omni.diffusion.models": None, "vllm_omni.diffusion.models.qwen_image": None,
                 "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus": {}}
        modules = {name: types.ModuleType(name) for name in names}
        for name, attrs in names.items():
            vars(modules[name]).update(attrs or {})
        block = types.ModuleType("editpace.backends.ref_reuse_omni_block")
        pinned = dict(go.CFG_CACHE_SOURCE_HASHES)
        block.source_hash = lambda name: pinned[name]
        self.assertEqual(sorted(pinned), [
            "vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin.cfg_normalize_function",
            "vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin.combine_cfg_noise"])
        edit_plus = vars(modules["vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"])
        package = sys.modules["editpace.backends"]
        with mock.patch.dict(sys.modules, {**modules, block.__name__: block}), \
                mock.patch.object(package, "ref_reuse_omni_block", block, create=True):
            edit_plus["QwenImageEditPlusPipeline"] = type("QwenImageEditPlusPipeline", (mixin,), {})
            go.check_cfg_cache_sources()
            edit_plus["QwenImageEditPlusPipeline"] = overriding
            with self.assertRaisesRegex(RuntimeError, r"cfg_normalize_function.*not CFGParallelMixin's"):
                go.check_cfg_cache_sources()
            edit_plus["QwenImageEditPlusPipeline"] = type("QwenImageEditPlusPipeline", (mixin,), {})
            pinned["vllm_omni.diffusion.distributed.cfg_parallel:CFGParallelMixin.combine_cfg_noise"] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, r"installed sources of .*combine_cfg_noise.* differ"):
                go.check_cfg_cache_sources()
            with self.assertRaisesRegex(RuntimeError, "installed sources"):
                go.install(schedule(MAIN), cfg_cache_end=8)  # on the real class only after the check
            go.install(schedule(MAIN), edit_plus["QwenImageEditPlusPipeline"], cfg_cache_end=8)  # a class: no check


@unittest.skipIf(torch is None, "torch is required")
class CfgCacheLoopTest(unittest.TestCase):
    """Steps 0..k-1 both branches and the pipeline's own combine; k..E-1 the positive branch with c + (w - 1) D of
    step k - 1 and the pipeline's cfg_normalize_function; from E on the conditional prediction."""

    def test_identity_is_bit_identical_to_the_truncation_alone(self) -> None:
        alone = _CombinePipeline(steps=T)
        go.attach(alone, schedule(FIRST8))
        identity = cc_patched(FIRST8, 8)
        self.assertTrue(torch.equal(identity.forward(request()), alone.forward(request())))
        self.assertEqual(identity.model_calls, alone.model_calls)
        full = cc_patched([[0, T]], T)
        self.assertTrue(torch.equal(full.forward(request()), _CombinePipeline(steps=T).forward(request())))
        self.assertEqual(full.model_calls, 2 * T)

    def test_cached_steps_use_the_last_delta_and_the_pipelines_normalize(self) -> None:
        pipeline = cc_patched(MAIN, 8)
        pipeline.forward(request())
        reference = _CombinePipeline(steps=T)
        self.assertEqual(len(pipeline.seen), T)
        for j, (t, latents, noise_pred, _) in enumerate(pipeline.seen):
            c, u = branches(reference, latents, t)
            if j == 2:
                d2 = c - u
            want = (reference.combine_cfg_noise((c,), (u,), 4.0, True) if j < 3 else
                    reference.cfg_normalize_function(c, c + (4.0 - 1) * d2) if j < 8 else c)
            self.assertTrue(torch.equal(noise_pred, want), j)
            self.assertEqual(noise_pred.dtype, torch.bfloat16)
        self.assertEqual(pipeline.model_calls, T + 3)
        truncation = _CombinePipeline(steps=T)
        go.attach(truncation, schedule(MAIN))
        self.assertFalse(torch.equal(pipeline.forward(request()), truncation.forward(request())))

    def test_normalization_is_the_pipelines_own_function(self) -> None:
        with mock.patch.object(_CombinePipeline, "cfg_normalize_function", autospec=True,
                               side_effect=_CombineMixin.cfg_normalize_function) as normalize:
            pipeline = cc_patched(MAIN, 8)
            pipeline.forward(request())
            self.assertEqual(normalize.call_count, 3 + 5)
            normalize.reset_mock()
            pipeline = cc_patched(MAIN, 8)
            pipeline.diffuse(pipeline.initial_latents, pipeline.scheduler.timesteps, True, 4.0, cfg_normalize=False)
            self.assertEqual(normalize.call_count, 0)
        reference = _CombinePipeline(steps=T)
        for j, (t, latents, noise_pred, _) in enumerate(pipeline.seen[:8]):
            c, u = branches(reference, latents, t)
            if j == 2:
                d2 = c - u
            want = reference.combine_cfg_noise((c,), (u,), 4.0, False) if j < 3 else c + 3 * d2
            self.assertTrue(torch.equal(noise_pred, want), j)

    def test_the_cached_formula_equals_the_combine_with_the_current_delta(self) -> None:
        gen = torch.Generator().manual_seed(0)
        p, n = (torch.randn(1, 4100, 64, generator=gen).to(torch.bfloat16) for _ in range(2))
        pipe = _CombinePipeline(steps=T)
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                got = go.cached_combine(pipe, p, p - n, 4.0, normalize)
                want = pipe.combine_cfg_noise((p,), (n,), 4.0, normalize)
                self.assertEqual((got.dtype, got.shape), (torch.bfloat16, want.shape))
                self.assertLessEqual(((got.float() - want.float()).norm() / want.float().norm()).item(), 1e-2)

    def test_a_cached_step_keeps_dtype_and_shape_or_raises(self) -> None:
        class FloatNormalize(_CombinePipeline):
            def cfg_normalize_function(self, noise_pred, comb_pred):
                return super().cfg_normalize_function(noise_pred, comb_pred).float()

        gen = torch.Generator().manual_seed(1)
        c, u = (torch.randn(1, 6, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        pipe = _CombinePipeline(steps=T)
        with self.assertRaisesRegex(RuntimeError, "dtype torch.float32"):
            go.cached_combine(FloatNormalize(steps=T), c, c - u, 4.0, True)
        with self.assertRaisesRegex(RuntimeError, "dtype torch.float32"):
            go.cached_combine(pipe, c, (c - u).float(), 4.0, False)  # a float32 D promotes the sum
        with self.assertRaisesRegex(RuntimeError, r"D of shape \(1, 5, 8\) does not fit .* shape \(1, 6, 8\)"):
            go.cached_combine(pipe, c, (c - u)[:, :-1], 4.0, True)

    def test_a_cached_step_without_a_delta_raises(self) -> None:
        class InlineCombine(_CombinePipeline):  # combines in predict_noise_maybe_with_cfg, not combine_cfg_noise
            predict_noise_maybe_with_cfg = _FakeOmniPipeline.predict_noise_maybe_with_cfg

        pipeline = InlineCombine(steps=T)
        go.attach(pipeline, schedule(MAIN), cfg_cache_end=8)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(Path, "write_text") as write_text:
            with self.assertRaisesRegex(RuntimeError, "cached step 3 has no D"):
                pipeline.forward(request(Path(tmp) / "guidance.json"))
        write_text.assert_not_called()
        self.assertEqual(pipeline.model_calls, 2 * 3)  # step 3 neither ran c alone nor returned it

    def test_a_tuple_prediction_is_refused(self) -> None:
        pipeline = cc_patched(MAIN, 8)
        gen = torch.Generator().manual_seed(2)
        p, n = (torch.randn(1, 6, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        for positive, negative, counts in (((p, p), (n, n), "2 positive and 2 negative"),
                                           ((p,), (n, n), "1 positive and 2 negative")):
            with self.subTest(counts), self.assertRaisesRegex(RuntimeError,
                                                              f"one prediction tensor per branch, got {counts}$"):
                pipeline.combine_cfg_noise(positive, negative, 4.0, True)
        self.assertIsNone(pipeline._guidance_omni_hook.delta)
        with self.assertRaisesRegex(RuntimeError, "one prediction tensor per branch, got a tuple of 1"):
            go.cached_combine(pipeline, (p,), p - n, 4.0, True)

    def test_a_request_after_a_failed_one_starts_fresh(self) -> None:
        expected_pipeline = cc_patched(MAIN, 8)
        expected = expected_pipeline.forward(request())
        pipeline = cc_patched(MAIN, 8)
        pipeline.fail_at_call = 8  # step 4's conditional call (a cached step)
        with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
            pipeline.forward(request())
        hook = pipeline._guidance_omni_hook
        self.assertEqual((hook.delta_step, len(hook.cfg_cache)), (2, 5))  # the failed request's D and records
        self.assertIsNotNone(hook.delta)
        pipeline.fail_at_call = None
        # the next request with the combine bypassed sets no D of its own: its first cached step must refuse, not use
        # the failed request's D (steps 0..k-1 would overwrite a stale D, so only this shows the reset)
        wrapper = pipeline.combine_cfg_noise
        pipeline.combine_cfg_noise = pipeline._guidance_omni_combine_original["combine_cfg_noise"]
        with self.assertRaisesRegex(RuntimeError, "cached step 3 has no D"):
            pipeline.forward(request())
        pipeline.combine_cfg_noise = wrapper
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guidance.json"
            got = pipeline.forward(request(path))
            telemetry = go.read_telemetry(path)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(len(telemetry["report"]["cfg_cache"]), T)
        self.assertEqual(telemetry["report"], expected_pipeline._guidance_omni_hook.report())

    def test_the_warm_up_without_true_cfg_passes_through(self) -> None:
        # vLLM-Omni's start-up dummy run: one step, no negative prompt (do_true_cfg False), no trace path
        expected = _CombinePipeline(steps=1).forward(request(scale=1.0))
        pipeline = _CombinePipeline(steps=1)
        go.attach(pipeline, schedule(MAIN, 40), cfg_cache_end=8)
        combine = pipeline.combine_cfg_noise = mock.Mock(wraps=pipeline.combine_cfg_noise)
        with mock.patch.object(Path, "write_text") as write_text:
            got = pipeline.forward(request(scale=1.0))
        self.assertTrue(torch.equal(got, expected))
        combine.assert_not_called()
        write_text.assert_not_called()
        hook = pipeline._guidance_omni_hook
        self.assertEqual(hook.cfg_cache, [{"step": 0, "mode": "cond", "delta_from": None}])
        self.assertIsNone(hook.delta)
        self.assertEqual(pipeline.model_calls, 1)

    def test_math_check_records_the_relative_error_at_cfg_steps(self) -> None:
        with mock.patch.dict(os.environ, {go.CHECK_MATH_ENV: "1"}):
            checked = cc_patched(MAIN, 8)
        with mock.patch.dict(os.environ):
            os.environ.pop(go.CHECK_MATH_ENV, None)
            plain = cc_patched(MAIN, 8)
        telemetry = trace_of(checked)
        records = telemetry["report"]["cfg_cache"]
        errors = [record["math_check_rel_err"] for record in records[:3]]
        self.assertTrue(all(0 <= error <= 1e-2 for error in errors), errors)
        self.assertFalse(any("math_check_rel_err" in record for record in records[3:]))
        self.assertFalse(any("math_check_rel_err" in record for record in trace_of(plain)["report"]["cfg_cache"]))
        self.assertTrue(torch.equal(checked.forward(request()), plain.forward(request())))  # the check changes nothing
        summary = go.summarize(telemetry, schedule(MAIN), T, 1, cfg_cache_end=8)
        self.assertEqual(summary["cfg_cache"], {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2,
                                                "math_check_max_rel_err": max(errors)})


@unittest.skipIf(torch is None, "torch is required")
class CfgCacheTraceTest(unittest.TestCase):
    def test_the_trace_records_each_steps_mode_and_delta_source(self) -> None:
        telemetry = trace_of(cc_patched(MAIN, 8))
        report = telemetry["report"]
        self.assertEqual(telemetry["settings"], {"uncond_ranges": MAIN, "cfg_cache_end": 8})
        self.assertEqual([r["step"] for r in report["cfg_cache"]], list(range(T)))
        self.assertEqual([(r["mode"], r["delta_from"]) for r in report["cfg_cache"]],
                         [("cfg", None)] * 3 + [("cached", 2)] * 5 + [("cond", None)] * 8)
        self.assertEqual(report["uncond_indices"], [0, 1, 2])
        summary = go.summarize(telemetry, schedule(MAIN), T, 1, cfg_cache_end=8)
        self.assertEqual((summary["uncond_forwards"], summary["cfg_cache"]),
                         (3, {"cached_steps": [3, 4, 5, 6, 7], "delta_from": 2}))
        identity = go.summarize(trace_of(cc_patched(FIRST8, 8)), schedule(FIRST8), T, 1, cfg_cache_end=8)
        self.assertEqual(identity["cfg_cache"], {"cached_steps": [], "delta_from": None})

    def test_summarize_refuses_a_cfg_cache_trace_that_does_not_match(self) -> None:
        telemetry = trace_of(cc_patched(MAIN, 8))
        report = telemetry["report"]
        records = report["cfg_cache"]
        for end in (None, 7):
            with self.subTest(end=end):
                with self.assertRaisesRegex(RuntimeError, "does not match the config"):
                    go.summarize(telemetry, schedule(MAIN), T, 1, cfg_cache_end=end)
        with self.assertRaisesRegex(RuntimeError, "does not match the config"):  # a worker without the end
            go.summarize(trace_of(patched(MAIN)), schedule(MAIN), T, 1, cfg_cache_end=8)
        cases = {
            "a cached step run as cond": ([{**r, "mode": "cond"} if r["step"] == 7 else r for r in records],
                                          "CFG-cache modes"),
            "a record missing": (records[:-1], "CFG-cache modes"),
            "D from another step": ([{**r, "delta_from": 1} if r["step"] == 5 else r for r in records],
                                    "D of step 5 came from step 1, expected 2"),
            "D at a guided step": ([{**r, "delta_from": 0} if r["step"] == 1 else r for r in records],
                                   "D of step 1 came from step 0, expected None"),
            "no record": ("drop", "no CFG-cache record"),
        }
        for label, (change, pattern) in cases.items():
            with self.subTest(label):
                data = {**telemetry, "report": ({k: v for k, v in report.items() if k != "cfg_cache"}
                                                if change == "drop" else {**report, "cfg_cache": change})}
                with self.assertRaisesRegex(RuntimeError, pattern):
                    go.summarize(data, schedule(MAIN), T, 1, cfg_cache_end=8)

    def test_without_the_end_the_trace_and_summary_are_unchanged(self) -> None:
        pipeline = _CombinePipeline(steps=T)
        go.attach(pipeline, schedule(MAIN))
        self.assertNotIn("combine_cfg_noise", pipeline.__dict__)
        self.assertNotIn("_guidance_omni_combine_original", pipeline.__dict__)
        telemetry = trace_of(pipeline)
        self.assertEqual(telemetry["settings"], {"uncond_ranges": MAIN})
        self.assertEqual(set(telemetry["report"]),
                         {"steps_total", "uncond_forwards", "cond_only_steps", "uncond_indices", "world_size"})
        summary = go.summarize(telemetry, schedule(MAIN), T, 1)
        self.assertNotIn("cfg_cache", summary)
        self.assertEqual(summary, {"steps_total": T, "uncond_forwards": 3, "cond_only_steps": T - 3,
                                   "uncond_indices": [0, 1, 2], "world_size": 1})


if __name__ == "__main__":
    unittest.main()
