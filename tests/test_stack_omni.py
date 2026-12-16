"""Spec 5.9 stages 1 and 2 on vLLM-Omni, one GPU.

Stage 1: ReAL + guidance truncation on one pipeline, with a ReAL barrier at the cut. Both worker patches wrap the
same pipeline instance. The worker installs ReAL first and guidance second, so the guidance wrappers attach last and
sit outside ReAL's: guidance sees every grid index of diffuse, decides the guidance mode by that index (its step
count equals the scheduler index) and passes the flag to ReAL's wrapper, which skips the model at skipped indices or
calls it with that flag. ReAL's barrier at the cut keeps its spans and lookahead pairs on one side of the switch from
guided to conditional predictions, and evaluates the cut afresh.

Stage 2: uniform steps + guidance truncation + TeaCache. On one GPU vLLM-Omni's TeaCache picks the branch state from
transformer.do_true_cfg and, while it is set, from the parity of its call counter (cache/teacache/hook.py:125-138);
the pipeline sets the flag once per request. With TeaCache configured the guidance patch sets the flag to each
step's own mode, so every call after the cut uses the positive state, and records the state of every call so the
backend can check that each branch used its own (P7_real_omni.md 1.7). The Mac tests use a fake of that rule; the
server test (TeaCacheHookTest) runs the real hook.

The fake pipeline is the vLLM-Omni-shaped one of test_real_omni (0.26 signatures).
"""
from __future__ import annotations

import importlib
import importlib.util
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
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None

from editpace import real_sampler  # noqa: E402
from editpace.backends import compute_reducers, magcache_qwen, omni_patch  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends import vllm_omni_backend as vb  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from editpace.contracts import InferenceRequest  # noqa: E402
from editpace.real_sampler import RealConfig  # noqa: E402

if torch is not None:
    from test_real_omni import K12, STEPS, _FakeOmniPipeline  # noqa: E402
else:  # pragma: no cover
    K12, STEPS, _FakeOmniPipeline = {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}, 40, object

L0125 = {"max_span": 12, "q_loc": 0.125, "q_seg": 0.25}  # configs/r8/d0_real_k12_l0125_s025.json


class _BranchRecordingPipeline(_FakeOmniPipeline):
    """Records, per call of the unwrapped predict_noise_maybe_with_cfg, the scheduler index and the CFG flag."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.predicted: list[tuple[int, bool]] = []

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        index = self.scheduler.step_index or 0
        self.predicted.append((index, bool(do_true_cfg)))
        return super().predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                                    cfg_normalize, output_slice, kwargs)


def schedule(cut: int) -> CfgSchedule:
    return CfgSchedule.from_config({"uncond_ranges": [[0, cut]]}, STEPS)


def stacked(thresholds: dict, cut: int, barriers: tuple[int, ...] | None = None, steps: int = STEPS):
    """A pipeline with both patches attached in the worker's order: ReAL first, guidance last (outermost)."""
    pipeline = _BranchRecordingPipeline(steps=steps)
    real = RealConfig(**thresholds, barriers=(cut,) if barriers is None else barriers)
    hook = ro.RealOmniHook(real, ro.make_agree(), 0)
    hook.attach(pipeline)
    go.attach(pipeline, schedule(cut))
    return pipeline, hook


def request(real_trace: Path | None = None, guidance_trace: Path | None = None, scale: float = 4.0):
    extra_args = {**(ro.trace_extra_args(real_trace) if real_trace else {}),
                  **(go.trace_extra_args(guidance_trace) if guidance_trace else {})}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args))


def truncated_field(pipeline, cut: int):
    """f(x, sigma_j) of the unpatched pipeline: guided before the cut, the conditional prediction from it on."""
    def velocity(latents, j):
        positive, negative = pipeline.branch_kwargs(latents, pipeline.scheduler.timesteps[j])
        return type(pipeline).predict_noise_maybe_with_cfg(pipeline, j < cut, 4.0, positive, negative, True,
                                                           latents.size(1))
    return velocity


@unittest.skipIf(torch is None, "torch is required")
class StackedLoopTest(unittest.TestCase):
    def test_guidance_outside_real_uses_the_grid_index(self) -> None:
        for thresholds, cut in ((L0125, 10), (L0125, 20), (K12, 10), (K12, 20)):
            with self.subTest(thresholds=thresholds, cut=cut):
                pipeline, hook = stacked(thresholds, cut)
                got = pipeline.forward(request())
                report = hook.report()
                evals = report["eval_indices"]
                guided = [j for j in evals if j < cut]
                # ReAL skipped indices before the cut, so model calls and grid indices differ there ...
                self.assertLess(len(guided), cut)
                self.assertIn(cut, evals)
                # ... and the negative branch ran exactly at the evaluated indices before the cut
                self.assertEqual(pipeline.predicted, [(j, j < cut) for j in evals])
                self.assertEqual(pipeline.model_calls, 2 * len(guided) + len([j for j in evals if j >= cut]))
                self.assertEqual((report["predict_calls"], report["skipped_calls"]), (len(evals), STEPS - len(evals)))
                self.assertNotIn("accounting_error", report)
                # guidance counted every grid index: its trace is the truncation's own
                guidance = pipeline._guidance_omni_hook.report()
                self.assertEqual((guidance["steps_total"], guidance["uncond_indices"]), (STEPS, list(range(cut))))
                self.assertEqual(pipeline.scheduler.step_index, STEPS)
                # bit for bit ReAL with the barrier on the field that is guided before the cut, conditional after
                reference = _FakeOmniPipeline()
                expected, controller = real_sampler.sample(truncated_field(reference, cut), reference.initial_latents,
                                                           reference.scheduler.sigmas,
                                                           RealConfig(**thresholds, barriers=(cut,)))
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(evals, controller.eval_indices)
                self.assertEqual(report["spans"], controller.report()["spans"])

    def test_one_step_loop_without_true_cfg_runs_through_both_patches(self) -> None:
        """vLLM-Omni's start-up dummy run: one denoising step, no negative prompt (do_true_cfg False), through the
        patched pipeline. The barrier lies past that run's end and has no effect; the loop is the unpatched one."""
        for thresholds in (L0125, K12):
            for barriers in ((10,), (20,), ()):
                with self.subTest(thresholds=thresholds, barriers=barriers):
                    reference = _FakeOmniPipeline(steps=1)
                    expected = reference.forward(request(scale=1.0))
                    pipeline, hook = stacked(thresholds, barriers[0] if barriers else 10, barriers, steps=1)
                    got = pipeline.forward(request(scale=1.0))
                    self.assertTrue(torch.equal(got, expected))
                    self.assertEqual(pipeline.predicted, [(0, False)])
                    self.assertEqual(pipeline.model_calls, reference.model_calls)
                    self.assertEqual(pipeline.model_calls, 1)
                    self.assertEqual(hook.report()["eval_indices"], [0])
                    guidance = pipeline._guidance_omni_hook.report()
                    self.assertEqual((guidance["steps_total"], guidance["uncond_indices"]), (1, []))

    def test_guidance_wrappers_sit_outside_reals(self) -> None:
        pipeline, _ = stacked(L0125, 10)
        name = "predict_noise_maybe_with_cfg"
        # ReAL wraps the class's own method; guidance wraps ReAL's instance wrapper; the pipeline calls guidance's
        self.assertIs(pipeline._real_omni_originals[name].__func__,
                      _BranchRecordingPipeline.predict_noise_maybe_with_cfg)
        inner = pipeline._guidance_omni_originals[name]
        self.assertFalse(hasattr(inner, "__func__"))  # an instance wrapper, not a bound method of the class
        self.assertIn("RealOmniHook.attach", inner.__qualname__)
        self.assertIn("guidance_omni", pipeline.__dict__[name].__module__)
        self.assertIn("RealOmniHook.attach", pipeline._guidance_omni_originals["forward"].__qualname__)
        self.assertNotIn("scheduler_step_maybe_with_cfg", pipeline._guidance_omni_originals)

    def test_real_outside_guidance_is_refused_by_the_step_index_check(self) -> None:
        """The other order would count model calls instead of grid indices; the guidance patch's scheduler-index
        check stops it at the first evaluated index after a skip."""
        pipeline = _BranchRecordingPipeline()
        go.attach(pipeline, schedule(10))
        ro.RealOmniHook(RealConfig(**L0125, barriers=(10,)), ro.make_agree(), 0).attach(pipeline)
        with self.assertRaisesRegex(RuntimeError, r"scheduler step_index 10 != guidance_omni step 2"):
            pipeline.forward(request())

    def test_both_traces_are_written_and_cross_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real_trace, guidance_trace = Path(tmp) / "real.json", Path(tmp) / "guidance.json"
            pipeline, _ = stacked(L0125, 10)
            pipeline.forward(request(real_trace, guidance_trace))
            real, guidance = ro.read_telemetry(real_trace), go.read_telemetry(guidance_trace)
        settings = RealConfig(**L0125, barriers=(10,))
        self.assertEqual(real["settings"], settings.to_dict())
        self.assertEqual(real["settings"]["barriers"], [10])
        real_summary = ro.summarize(real, settings, 1)
        guidance_summary = go.summarize(guidance, schedule(10), STEPS, 1)
        combined = vb.cross_check_real_guidance(real_summary, guidance_summary, STEPS)
        negative = [j for j in real_summary["eval_indices"] if j < 10]
        self.assertEqual(combined, {"negative_indices": negative, "negative_forwards": len(negative),
                                    "transformer_forwards": real_summary["nfe"] + len(negative)})
        self.assertEqual(combined["transformer_forwards"], pipeline.model_calls)

    def test_real_summary_refuses_a_trace_that_breaks_its_barriers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "real.json"
            pipeline, _ = stacked(L0125, 10)
            pipeline.forward(request(trace))
            telemetry = ro.read_telemetry(trace)
        settings = RealConfig(**L0125, barriers=(10,))
        ro.summarize(telemetry, settings, 1)
        report = telemetry["report"]
        without_cut = [j for j in report["eval_indices"] if j != 10]
        skipped_cut = {**telemetry, "report": {**report, "eval_indices": without_cut}}
        with self.assertRaisesRegex(RuntimeError, r"real_sampler trace refused: .*barrier 10 was not evaluated"):
            ro.summarize(skipped_cut, settings, 1)
        crossing = [{**record, "k": 12} if record["i"] == 0 else record for record in report["iterations"]]
        crossed = {**telemetry, "report": {**report, "iterations": crossing}}
        with self.assertRaisesRegex(RuntimeError, r"real_sampler trace refused: .*\(0, 12\) crosses barrier 10"):
            ro.summarize(crossed, settings, 1)

    def test_cross_check_refuses_a_guidance_switch_real_did_not_evaluate(self) -> None:
        real_summary = {"eval_indices": [0, 1, 13, 14], "nfe": 4}
        guidance_summary = {"uncond_indices": list(range(10)), "steps_total": STEPS}
        with self.assertRaisesRegex(RuntimeError, r"guidance_omni switched the negative branch at \[10\].*"
                                                  r"real_sampler did not evaluate"):
            vb.cross_check_real_guidance(real_summary, guidance_summary, STEPS)


class _FakeOmniTest(unittest.TestCase):
    """VllmOmniBackend with a fake vllm_omni package, as in test_real_omni.BackendTest; its Omni.generate passes the
    sampling params to self.worker, which stands in for the diffusion worker."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "model_index.json").write_text(
            json.dumps({"_class_name": "QwenImageEditPlusPipeline"}), encoding="utf-8")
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
        for env in (ro.SETTINGS_ENV, go.SETTINGS_ENV, magcache_qwen.SETTINGS_ENV,
                    *(reducer.settings_env for reducer in compute_reducers.registered_reducers())):
            os.environ.pop(env, None)

    def config(self, thresholds: dict = L0125, cut: int = 10, barriers: list[int] | None = None, ranges=None,
               **backend_kwargs) -> dict:
        """One GPU, 40 steps, ReAL with a barrier at the cut and the negative branch in [0, cut)."""
        return {
            "model_path": str(self.tmp),
            "backend_kwargs": {"num_gpus": 1, "cache_backend": "none", **backend_kwargs},
            "sampling_params": {"num_inference_steps": STEPS, "true_cfg_scale": 4.0, "guidance_scale": 1.0,
                                "negative_prompt": " ", "max_sequence_length": 512, "num_outputs_per_prompt": 1,
                                "output_type": "pil"},
            ro.SECTION: {**thresholds, "barriers": [cut] if barriers is None else barriers},
            go.SECTION: {"uncond_ranges": [[0, cut]] if ranges is None else ranges},
        }

    def inference_request(self) -> InferenceRequest:
        return InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                input_path=self.tmp / "input.png", seed=0, width=64, height=64)


class BackendTest(_FakeOmniTest):
    def test_real_and_guidance_with_a_barrier_at_the_cut_load_both_patches(self) -> None:
        for barriers, ranges in (([10], [[0, 10]]), ([5, 10], [[0, 10]]), ([10, 20, 30], [[0, 10], [20, 30]]),
                                 ([], [[0, STEPS]]), ([], [])):  # no boundary inside the grid: no barrier needed
            with self.subTest(barriers=barriers, ranges=ranges):
                self.omnis.clear()
                config = self.config(barriers=barriers, ranges=ranges)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                # one Omni, one worker extension: its import installs both patches
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                real = RealConfig.from_config(config[ro.SECTION])
                self.assertEqual(RealConfig.from_config(json.loads(os.environ[ro.SETTINGS_ENV])), real)
                self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), {"uncond_ranges": ranges})
                self.assertEqual((info[ro.SECTION], info[go.SECTION]), (real.to_dict(), {"uncond_ranges": ranges}))
                backend.close()
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)
                self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_real_and_guidance_without_barrier_is_refused(self) -> None:
        cases = {
            "no barrier": (self.config(barriers=[]), r"barrier at every boundary.*missing \[10\]"),
            "barrier elsewhere": (self.config(barriers=[20]), r"missing \[10\]"),
            "one of two ranges": (self.config(barriers=[10, 20], ranges=[[0, 10], [20, 30]]), r"missing \[30\]"),
            "later start": (self.config(barriers=[30], ranges=[[5, 30]]), r"missing \[5\]"),
            "two GPUs": (self.config(num_gpus=2, parallel_config={"ulysses_degree": 2}), "one GPU"),
            "cfg parallel": (self.config(num_gpus=2, parallel_config={"cfg_parallel_size": 2}), "one GPU"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, f"{ro.SECTION}.*{go.SECTION}.*{pattern}"):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)
                self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_real_and_guidance_keep_the_cache_and_reducer_refusals(self) -> None:
        for cache_backend in ("tea_cache", "cache_dit"):
            with self.subTest(cache_backend):
                with self.assertRaisesRegex(ValueError, f"cannot be combined with backend_kwargs.cache_backend="
                                                        f"'{cache_backend}'"):
                    VllmOmniBackend(self.config(cache_backend=cache_backend)).initialize()
                self.assertEqual(self.omnis, [])

    def test_a_barrier_outside_the_grid_is_refused(self) -> None:
        for barriers in ([STEPS], [10, STEPS + 1]):
            with self.subTest(barriers=barriers):
                with self.assertRaisesRegex(ValueError, "real_sampler.barriers"):
                    ro.validate(self.config(barriers=barriers))

    @unittest.skipIf(torch is None, "torch is required")
    def test_both_traces_are_required(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def run(attach_real: bool, attach_guidance: bool):
            def worker(sampling):
                pipeline = _BranchRecordingPipeline()
                if attach_real:
                    ro.RealOmniHook(RealConfig(**L0125, barriers=(10,)), ro.make_agree(), 0).attach(pipeline)
                if attach_guidance:
                    go.attach(pipeline, schedule(10))
                pipeline.forward(SimpleNamespace(sampling_params=sampling))
            return worker

        self.worker = run(True, True)
        metrics = backend.generate(request_).metrics
        real_trace, guidance_trace = (Path(metrics[f"{section}_trace_path"]) for section in (ro.SECTION, go.SECTION))
        self.assertNotEqual(real_trace, guidance_trace)
        self.assertEqual({real_trace.parent, guidance_trace.parent}, {request_.input_path.parent})
        self.assertEqual(self.samplings[-1].extra_args,
                         {**ro.trace_extra_args(real_trace), **go.trace_extra_args(guidance_trace)})
        real_summary = ro.summarize(ro.read_telemetry(real_trace), RealConfig(**L0125, barriers=(10,)), 1)
        guidance_summary = go.summarize(go.read_telemetry(guidance_trace), schedule(10), STEPS, 1)
        self.assertEqual(metrics[ro.SECTION], real_summary)
        self.assertEqual(metrics[go.SECTION], guidance_summary)
        self.assertEqual(metrics[vb.REAL_GUIDANCE], vb.cross_check_real_guidance(real_summary, guidance_summary, STEPS))
        self.assertIn(10, metrics[ro.SECTION]["eval_indices"])
        # a worker without one of the two patches leaves no trace for it: refused, never labelled as the stack
        for attach_real, attach_guidance, missing in ((True, False, "guidance_omni"), (False, True, "real_omni"),
                                                      (False, False, "real_omni")):
            with self.subTest(missing=missing, real=attach_real, guidance=attach_guidance):
                self.worker = run(attach_real, attach_guidance)
                with self.assertRaisesRegex(RuntimeError, f"{missing} worker telemetry missing"):
                    backend.generate(request_)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_refuses_traces_that_do_not_match_the_run(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(barriers=(10,), cut=10):
            def run(sampling):
                pipeline = _BranchRecordingPipeline()
                ro.RealOmniHook(RealConfig(**L0125, barriers=barriers), ro.make_agree(), 0).attach(pipeline)
                go.attach(pipeline, schedule(cut))
                pipeline.forward(SimpleNamespace(sampling_params=sampling))
            return run

        for run, pattern in ((worker(barriers=()), "real_sampler trace refused: settings"),
                             (worker(cut=20, barriers=(20,)), "real_sampler trace refused: settings"),
                             (worker(cut=20), "guidance_omni trace does not match")):
            with self.subTest(pattern):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)


@unittest.skipIf(torch is None, "torch is required")
class WorkerTest(unittest.TestCase):
    def test_worker_installs_guidance_outside_real(self) -> None:
        """Importing the worker extension with both settings exported (what each diffusion worker does) installs
        ReAL, then guidance: the pipeline it builds runs the stacked loop by grid index."""
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline(_BranchRecordingPipeline):
            pass

        modules = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.distributed", "vllm.distributed.device_communicators",
            "vllm.distributed.device_communicators.shm_broadcast",
            "vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.models", "vllm_omni.diffusion.models.qwen_image",
            "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus")}
        modules["vllm.distributed.device_communicators.shm_broadcast"].MessageQueue = MessageQueue
        modules["vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"].QwenImageEditPlusPipeline = (
            QwenImageEditPlusPipeline)
        real, environ = RealConfig(**L0125, barriers=(10,)), {}
        kwargs = ro.activate(real, {"num_gpus": 1}, environ)
        self.assertEqual(go.activate(schedule(10), kwargs, environ), kwargs)  # the shared extension, set once
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ):
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual((worker.INSTALLED_SETTINGS, worker.INSTALLED_GUIDANCE), (real, schedule(10)))
            pipeline = QwenImageEditPlusPipeline()
        inner = pipeline._guidance_omni_originals["predict_noise_maybe_with_cfg"]
        self.assertIn("RealOmniHook.attach", inner.__qualname__)  # guidance wraps ReAL's wrapper
        self.assertIs(pipeline._real_omni_originals["predict_noise_maybe_with_cfg"].__func__,
                      _BranchRecordingPipeline.predict_noise_maybe_with_cfg)
        with tempfile.TemporaryDirectory() as tmp:
            real_trace, guidance_trace = Path(tmp) / "real.json", Path(tmp) / "guidance.json"
            pipeline.forward(request(real_trace, guidance_trace))
            evals = ro.summarize(ro.read_telemetry(real_trace), real, 1)["eval_indices"]
            go.summarize(go.read_telemetry(guidance_trace), schedule(10), STEPS, 1)
        self.assertEqual(pipeline.predicted, [(j, j < 10) for j in evals])
        self.assertLess(len([j for j in evals if j < 10]), 10)

    def test_activate_refuses_another_worker_extension(self) -> None:
        environ: dict[str, str] = {}
        for activate, settings in ((ro.activate, RealConfig(**L0125, barriers=(10,))), (go.activate, schedule(10))):
            with self.subTest(activate.__module__):
                with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
                    activate(settings, {"worker_extension_cls": "x.Y"}, environ)
                self.assertEqual(environ, {})
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            omni_patch.export_extension("x", "X_ENV", {}, {"worker_extension_cls": magcache_qwen.WORKER_EXTENSION},
                                        environ)


# --- stage 2: uniform steps + guidance truncation + TeaCache (one GPU) ---------------------------------------------
T2 = 16  # stack_omni:s16_first8_tea010
FIRST8 = [[0, 8]]
POSITIVE, NEGATIVE = "teacache_positive", "teacache_negative"  # cache/teacache/hook.py:136


class _FakeStateManager:
    """hooks/base.py:23-51: one state per context name, created on first use."""

    def __init__(self) -> None:
        self._states: dict = {}
        self._context = "default"

    @property
    def _current_context(self):
        return self._context if self._context != "default" else None

    def set_context(self, name: str) -> None:
        self._context = name or "default"

    def get_state(self):
        return self._states.setdefault(self._context, SimpleNamespace(cnt=0, previous_residual=None))

    def reset(self) -> None:
        self._states.clear()


class _FakeTeaCacheHook:
    """TeaCacheHook's state choice on one GPU (cache/teacache/hook.py:125-138, 184, 240-252): "teacache_positive"
    unless transformer.do_true_cfg is set, then by the parity of the call counter. A state reuses its residual on
    its odd calls, a stand-in for the threshold rule; parity_only ignores the flag (a TeaCache that never reads it)."""

    def __init__(self, parity_only: bool = False) -> None:
        self.state_manager = _FakeStateManager()
        self._forward_cnt = 0
        self.parity_only = parity_only

    def reset_state(self) -> None:
        self.state_manager.reset()
        self._forward_cnt = 0

    def __call__(self, module, compute):
        if self.parity_only or getattr(module, "do_true_cfg", False):
            branch = "negative" if self._forward_cnt % 2 == 1 else "positive"
        else:
            branch = "positive"
        self.state_manager.set_context(f"teacache_{branch}")
        state = self.state_manager.get_state()
        reuse = state.cnt % 2 == 1 and state.previous_residual is not None
        if reuse:
            output = state.previous_residual
        else:
            output = compute()
            state.previous_residual = output.clone()
        state.cnt += 1
        self._forward_cnt += 1
        return output, not reuse


class _TeaCachePipeline(_BranchRecordingPipeline):
    """The fake loop with TeaCache on its transformer: diffuse sets transformer.do_true_cfg once per request
    (models/qwen_image/cfg_parallel.py:70), forward refreshes the hook as the runner does per request, and every
    predict_noise goes through the hook. calls records each call's (state, computed)."""

    def __init__(self, teacache: bool = True, parity_only: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tea = _FakeTeaCacheHook(parity_only)
        hooks = {"teacache": self.tea} if teacache else {}
        self.transformer = SimpleNamespace(do_true_cfg=False, _hook_registry=SimpleNamespace(get_hook=hooks.get))
        self.calls: list[tuple[str, bool]] = []

    def predict_noise(self, hidden_states, timestep, encoder_hidden_states):
        base = super().predict_noise
        output, computed = self.tea(self.transformer, lambda: base(hidden_states, timestep, encoder_hidden_states))
        self.calls.append((self.tea.state_manager._current_context, computed))
        return output

    def diffuse(self, latents, timesteps, do_true_cfg, true_cfg_scale, cfg_normalize=True):
        self.transformer.do_true_cfg = do_true_cfg
        return super().diffuse(latents, timesteps, do_true_cfg, true_cfg_scale, cfg_normalize)

    def forward(self, req):
        self.tea.reset_state()
        self.calls = []
        return super().forward(req)


def tea_schedule(ranges, steps: int = T2) -> CfgSchedule:
    return CfgSchedule.from_config({"uncond_ranges": ranges}, steps)


def teacache_run(ranges, handling: bool = True, trace: Path | None = None, scale: float = 4.0, steps: int = T2,
                 **pipeline_kwargs):
    """One request through the fake TeaCache loop; ranges None: no guidance patch (the native loop)."""
    pipeline = _TeaCachePipeline(steps=steps, **pipeline_kwargs)
    if ranges is not None:
        go.attach(pipeline, tea_schedule(ranges, steps), teacache_branch=handling)
    return pipeline, pipeline.forward(request(guidance_trace=trace, scale=scale))


def expected_calls(ranges, steps: int = T2) -> list[tuple[int, str]]:
    """(step, branch) of every transformer call: cond then uncond at guided steps, cond alone elsewhere."""
    guided = {j for start, end in ranges for j in range(start, end)}
    return [(j, branch) for j in range(steps) for branch in (("cond", "uncond") if j in guided else ("cond",))]


@unittest.skipIf(torch is None, "torch is required")
class TeaCacheBranchTest(unittest.TestCase):
    def test_after_the_cut_every_call_uses_the_positive_state(self) -> None:
        pipeline, _ = teacache_run(FIRST8)
        states = [state for state, _ in pipeline.calls]
        self.assertEqual(states, [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)
        manager = pipeline.tea.state_manager
        # the positive state counts every step; the negative state is not touched after the cut
        self.assertEqual((manager._states[POSITIVE].cnt, manager._states[NEGATIVE].cnt), (T2, 8))
        self.assertEqual(pipeline.predicted, [(j, j < 8) for j in range(T2)])
        self.assertFalse(pipeline.transformer.do_true_cfg)  # the flag follows each step's own mode
        # the patch records every call: step, branch by call order, the hook's state, computed or reused
        record = pipeline._guidance_omni_hook.report()["teacache_calls"]
        self.assertEqual([(c["step"], c["branch"]) for c in record], expected_calls(FIRST8))
        self.assertEqual([(c["state"], c["computed"]) for c in record], pipeline.calls)
        self.assertEqual(pipeline.model_calls, sum(computed for _, computed in pipeline.calls))

    def test_without_the_handling_the_counter_parity_splits_the_positive_branch_after_the_cut(self) -> None:
        """The native behaviour the handling replaces: the flag stays True for the request, so from the cut the
        single conditional call per step alternates between the two states."""
        pipeline, _ = teacache_run(FIRST8, handling=False)
        states = [state for state, _ in pipeline.calls]
        self.assertEqual(states, [POSITIVE, NEGATIVE] * 8 + [POSITIVE, NEGATIVE] * 4)
        self.assertEqual(pipeline.tea.state_manager._states[NEGATIVE].cnt, 12)  # 4 conditional calls in it
        self.assertTrue(pipeline.transformer.do_true_cfg)
        self.assertNotIn("teacache_calls", pipeline._guidance_omni_hook.report())
        self.assertNotIn("predict_noise", pipeline.__dict__)  # no recording wrapper without the handling

    def test_with_full_guidance_or_none_the_handling_is_the_native_loop(self) -> None:
        for scale, ranges in ((4.0, [[0, T2]]), (1.0, FIRST8)):  # full CFG; vLLM-Omni's start-up run (no CFG)
            with self.subTest(scale=scale):
                native, expected = teacache_run(None, scale=scale)
                pipeline, got = teacache_run(ranges, scale=scale)
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(pipeline.calls, native.calls)
                self.assertEqual(pipeline.model_calls, native.model_calls)
                record = pipeline._guidance_omni_hook.report()["teacache_calls"]
                self.assertEqual([(c["state"], c["computed"]) for c in record], native.calls)
        self.assertEqual([state for state, _ in native.calls], [POSITIVE] * T2)

    def test_a_guided_step_after_an_odd_number_of_conditional_steps_breaks_the_parity(self) -> None:
        """Before the cut the hook still alternates by parity: aligned only if an even number of conditional-only
        steps precede every guided step. The backend refuses the other shapes; the trace check catches them too."""
        for ranges, aligned in (([[0, 4], [6, 10]], True), ([[0, 4], [5, 10]], False)):
            with self.subTest(ranges=ranges):
                with tempfile.TemporaryDirectory() as tmp:
                    trace = Path(tmp) / "guidance.json"
                    pipeline, _ = teacache_run(ranges, trace=trace)
                    telemetry = go.read_telemetry(trace)
                if aligned:
                    summary = go.summarize(telemetry, tea_schedule(ranges), T2, 1, teacache_branch=True)
                    self.assertEqual(summary["teacache"]["uncond"]["forwards"], 8)
                else:
                    self.assertEqual(pipeline.calls[9][0], NEGATIVE)  # step 5's conditional call
                    with self.assertRaisesRegex(RuntimeError, "TeaCache state did not follow the branch"):
                        go.summarize(telemetry, tea_schedule(ranges), T2, 1, teacache_branch=True)

    def test_summarize_checks_every_call_and_counts_the_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "guidance.json"
            pipeline, _ = teacache_run(FIRST8, trace=trace)
            telemetry = go.read_telemetry(trace)
            teacache_run(FIRST8, handling=False, trace=trace)
            without = go.read_telemetry(trace)
        self.assertEqual(telemetry["settings"], {"uncond_ranges": FIRST8, go.TEACACHE_BRANCH: True})
        summary = go.summarize(telemetry, tea_schedule(FIRST8), T2, 1, teacache_branch=True)
        # the fake reuses on the odd calls of each state: the cond branch at odd steps, the uncond one at 1, 3, 5, 7
        self.assertEqual(summary["teacache"], {
            "forwards": 24, "computed": 12,
            "cond": {"forwards": 16, "computed": 8, "skipped_steps": list(range(1, T2, 2))},
            "uncond": {"forwards": 8, "computed": 4, "skipped_steps": [1, 3, 5, 7]}})
        self.assertEqual(pipeline.model_calls, 12)
        self.assertEqual({key: summary[key] for key in summary if key != "teacache"},
                         go.summarize(without, tea_schedule(FIRST8), T2, 1))
        report = telemetry["report"]
        calls = report["teacache_calls"]
        bad = {
            "worker without the handling": (without, "does not match"),
            "handling not configured": (None, "does not match"),
            "a conditional call in the negative state": (
                [{**c, "state": NEGATIVE} if i == 16 else c for i, c in enumerate(calls)], "did not follow the branch"),
            "a call missing": (calls[:-1], "did not follow the branch"),
            "no record": ("drop", "did not follow the branch"),
        }
        for label, (change, pattern) in bad.items():
            with self.subTest(label):
                if label == "handling not configured":
                    with self.assertRaisesRegex(RuntimeError, f"{go.SECTION} trace {pattern}"):
                        go.summarize(telemetry, tea_schedule(FIRST8), T2, 1)
                    continue
                if isinstance(change, dict):
                    data = change
                elif change == "drop":
                    data = {**telemetry, "report": {k: v for k, v in report.items() if k != "teacache_calls"}}
                else:
                    data = {**telemetry, "report": {**report, "teacache_calls": change}}
                with self.assertRaisesRegex(RuntimeError, pattern):
                    go.summarize(data, tea_schedule(FIRST8), T2, 1, teacache_branch=True)

    def test_the_handling_refuses_a_transformer_without_a_teacache_hook(self) -> None:
        with self.assertRaisesRegex(RuntimeError, f"{go.SECTION}: no TeaCache hook on the transformer"):
            teacache_run(FIRST8, teacache=False)

    def test_attach_again_rewraps_the_class_methods(self) -> None:
        pipeline, first = teacache_run(FIRST8)
        go.attach(pipeline, tea_schedule(FIRST8), teacache_branch=True)
        self.assertIs(pipeline._guidance_omni_originals["predict_noise"].__func__, _TeaCachePipeline.predict_noise)
        again = pipeline.forward(request())
        self.assertTrue(torch.equal(again, first))
        self.assertEqual([state for state, _ in pipeline.calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)

    def test_settings_round_trip_through_the_worker_environment(self) -> None:
        class Pipeline(_TeaCachePipeline):
            pass

        environ: dict[str, str] = {}
        kwargs = go.activate(tea_schedule(FIRST8), {"num_gpus": 1}, environ, teacache_branch=True)
        self.assertEqual(kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        self.assertEqual(json.loads(environ[go.SETTINGS_ENV]), {"uncond_ranges": FIRST8, go.TEACACHE_BRANCH: True})
        self.assertEqual(go.install_from_env(environ, Pipeline), tea_schedule(FIRST8))
        pipeline = Pipeline(steps=T2)
        self.assertTrue(pipeline._guidance_omni_hook.teacache_branch)
        pipeline.forward(request())
        self.assertEqual([state for state, _ in pipeline.calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)
        go.activate(tea_schedule(FIRST8), {}, environ)  # without TeaCache the payload is unchanged
        self.assertEqual(json.loads(environ[go.SETTINGS_ENV]), {"uncond_ranges": FIRST8})


class TeaCacheBackendTest(_FakeOmniTest):
    def tea_config(self, steps: int = T2, ranges=None, cache_backend: str = "tea_cache", **backend_kwargs) -> dict:
        """One GPU, uniform steps, guidance truncation and TeaCache (stack_omni:s16_first8_tea010's sections)."""
        config = self.config(**backend_kwargs)
        del config[ro.SECTION]
        config["sampling_params"]["num_inference_steps"] = steps
        config[go.SECTION] = {"uncond_ranges": FIRST8 if ranges is None else ranges}
        config["backend_kwargs"].update(cache_backend=cache_backend, cache_config={"rel_l1_thresh": 0.1})
        return config

    def test_guidance_with_teacache_on_one_gpu_loads_the_branch_handling(self) -> None:
        for ranges in (FIRST8, [[0, 10]], [[0, 4], [6, 10]], [[0, T2]], []):
            with self.subTest(ranges=ranges):
                self.omnis.clear()
                config = self.tea_config(ranges=ranges)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual(omni.kwargs["cache_backend"], "tea_cache")
                payload = {"uncond_ranges": ranges, go.TEACACHE_BRANCH: True}
                self.assertEqual(json.loads(os.environ[go.SETTINGS_ENV]), payload)
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)
                self.assertEqual((info[go.SECTION], info[ro.SECTION]), (payload, None))
                backend.close()
                self.assertNotIn(go.SETTINGS_ENV, os.environ)

    def test_teacache_with_guidance_is_refused_off_one_gpu_with_real_or_with_broken_parity(self) -> None:
        tea = f"{go.SECTION} with backend_kwargs.cache_backend='tea_cache'"
        real = self.tea_config(steps=STEPS, ranges=[[0, 10]])
        real[ro.SECTION] = {**L0125, "barriers": [10]}
        cases = {
            "two GPUs (ulysses)": (self.tea_config(num_gpus=2, parallel_config={"ulysses_degree": 2}),
                                   f"{tea} runs on one GPU only, got num_gpus=2"),
            "cfg parallel": (self.tea_config(num_gpus=2, parallel_config={"cfg_parallel_size": 2}),
                             f"{tea} runs on one GPU only"),
            "odd conditional steps before a guided step": (
                self.tea_config(ranges=[[0, 4], [5, 10]]),
                rf"{tea} needs an even number of conditional-only steps before every guided step: step 5 follows 1"),
            "ReAL + guidance + TeaCache": (real, f"{ro.SECTION} cannot be combined with backend_kwargs.cache_backend="
                                                 "'tea_cache'"),
            # (cache-dit with guidance on one GPU runs with its own branch handling: tests/test_cachedit_guidance.py)
            "MagCache": (self.tea_config(cache_backend="mag_cache"),
                         f"{go.SECTION} cannot be combined with backend_kwargs.cache_backend='mag_cache'"),
        }
        for label, (config, pattern) in cases.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, pattern):
                    VllmOmniBackend(config).initialize()
                self.assertEqual(self.omnis, [])
                self.assertNotIn(go.SETTINGS_ENV, os.environ)
                self.assertNotIn(ro.SETTINGS_ENV, os.environ)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_checks_the_teacache_state_of_every_call(self) -> None:
        backend = VllmOmniBackend(self.tea_config())
        backend.initialize()
        self.addCleanup(backend.close)
        request_ = self.inference_request()

        def worker(handling: bool = True, parity_only: bool = False):
            def run(sampling):
                pipeline = _TeaCachePipeline(steps=T2, parity_only=parity_only)
                go.attach(pipeline, tea_schedule(FIRST8), teacache_branch=handling)
                pipeline.forward(SimpleNamespace(sampling_params=sampling))
            return run

        self.worker = worker()
        metrics = backend.generate(request_).metrics
        trace = Path(metrics[f"{go.SECTION}_trace_path"])
        summary = go.summarize(go.read_telemetry(trace), tea_schedule(FIRST8), T2, 1, teacache_branch=True)
        self.assertEqual(metrics[go.SECTION], summary)
        self.assertEqual(summary["teacache"]["uncond"]["forwards"], 8)
        self.assertEqual(summary["uncond_indices"], list(range(8)))
        for run, pattern in ((worker(handling=False), "guidance_omni trace does not match"),
                             (worker(parity_only=True), "TeaCache state did not follow the branch")):
            with self.subTest(pattern):
                self.worker = run
                with self.assertRaisesRegex(RuntimeError, pattern):
                    backend.generate(request_)


@unittest.skipIf(torch is None, "torch is required")
class TeaCacheWorkerTest(unittest.TestCase):
    def test_worker_installs_guidance_with_the_teacache_handling(self) -> None:
        """Importing the worker extension with the TeaCache payload (what each diffusion worker does) installs the
        guidance patch with the handling and no ReAL."""
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj

        class QwenImageEditPlusPipeline(_TeaCachePipeline):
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
        go.activate(tea_schedule(FIRST8), {"num_gpus": 1}, environ, teacache_branch=True)
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, environ):
            os.environ.pop(ro.SETTINGS_ENV, None)
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")
            self.assertEqual((worker.INSTALLED_SETTINGS, worker.INSTALLED_GUIDANCE), (None, tea_schedule(FIRST8)))
            pipeline = QwenImageEditPlusPipeline(steps=T2)
        self.assertTrue(pipeline._guidance_omni_hook.teacache_branch)
        self.assertNotIn("_real_omni_originals", pipeline.__dict__)
        pipeline.forward(request())
        self.assertEqual([state for state, _ in pipeline.calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)


HAS_OMNI = torch is not None and importlib.util.find_spec("vllm_omni") is not None
TOY_TEACACHE = "ToyTeaCacheTransformer"  # the class name TeaCacheBackend.enable looks the extractor up by


def _toy_teacache_context(module, hidden_states, timestep, guidance=None, encoder_hidden_states_mask=None,
                          encoder_hidden_states=None, img_shapes=None, txt_seq_lens=None, **kwargs):
    """A TeaCache extractor (cache/teacache/extractors.py CacheContext) for the toy transformer. The modulated input
    is the text stream scaled by the timestep: it differs between the branches and changes with the step, but not
    with the latents, so a branch state sees the same input sequence whatever the other branch did."""
    from vllm_omni.diffusion.cache.teacache.extractors import CacheContext

    text = encoder_hidden_states.float().mean(dim=1, keepdim=True)
    temb = timestep.float().view(-1, 1, 1)
    return CacheContext(modulated_input=text * (1 + temb), hidden_states=hidden_states, encoder_hidden_states=None,
                        temb=temb, run_transformer_blocks=lambda: (module.blocks(hidden_states, text, temb),),
                        postprocess=lambda h: (h,))


def _toy_teacache_transformer(dim: int = 8) -> "torch.nn.Module":
    class ToyTeaCacheTransformer(torch.nn.Module):
        """The transformer as diffuse calls it (the 2511 keyword arguments, a tuple back), split as TeaCache's
        extractor needs; blocks is a fixed nonlinear field of the latents, the text and the timestep."""

        def __init__(self) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(3)
            self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
            self.block_runs = 0

        def blocks(self, hidden_states, text, temb):
            self.block_runs += 1
            return (torch.tanh(hidden_states.float() @ self.a + text) * (1 + temb)).to(hidden_states.dtype)

        def forward(self, hidden_states, timestep, guidance, encoder_hidden_states_mask, encoder_hidden_states,
                    img_shapes, txt_seq_lens):
            context = _toy_teacache_context(self, hidden_states, timestep, encoder_hidden_states=encoder_hidden_states)
            return context.postprocess(context.run_transformer_blocks()[0])

    assert ToyTeaCacheTransformer.__name__ == TOY_TEACACHE
    return ToyTeaCacheTransformer()


@unittest.skipUnless(HAS_OMNI, "needs vllm_omni and torch")
class TeaCacheHookTest(unittest.TestCase):
    """The real vLLM-Omni 0.26 TeaCache backend and hook (cache/teacache/) on a toy transformer inside the real
    QwenImageEditPlusPipeline.diffuse, sequential CFG as on one GPU (server, CPU only). The guidance patch's handling
    must leave full CFG bit for bit native and, with truncation, keep every call after the cut in the positive
    state; without it the counter parity splits the conditional branch."""

    STEPS = 16
    THRESH = 0.1
    IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0]  # rescale polynomial x -> x: the hook compares raw relative L1 distances

    def setUp(self) -> None:
        from vllm_omni.diffusion.cache.teacache import extractors
        from vllm_omni.diffusion.cache.teacache import hook as tea_hook
        from vllm_omni.diffusion.distributed import cfg_parallel
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline

        self.P = QwenImageEditPlusPipeline
        self.assertNotIn(TOY_TEACACHE, extractors.EXTRACTOR_REGISTRY)
        extractors.register_extractor(TOY_TEACACHE, _toy_teacache_context)
        self.addCleanup(extractors.EXTRACTOR_REGISTRY.pop, TOY_TEACACHE, None)
        for module in (cfg_parallel, tea_hook):  # CFG world size 1: one GPU, sequential CFG
            patcher = mock.patch.object(module, "get_classifier_free_guidance_world_size", return_value=1)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_request(self, ranges=None, handling: bool = False, do_true_cfg: bool = True, steps: int = STEPS):
        """One request: a real-class pipeline without weights, the toy transformer with the real TeaCache backend
        enabled and refreshed as the runner does, the guidance patch attached unless ranges is None. Returns the
        output, each transformer call's (TeaCache state, computed) as observed on the hook, the hook and the
        pipeline."""
        from diffusers import FlowMatchEulerDiscreteScheduler
        from vllm_omni.diffusion.cache.teacache.backend import TeaCacheBackend
        from vllm_omni.diffusion.data import DiffusionCacheConfig
        from test_real_omni import QWEN_SCHEDULER

        pipeline = self.P.__new__(self.P)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _toy_teacache_transformer()
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler(**QWEN_SCHEDULER)
        pipeline._interrupt = False
        pipeline.set_progress_bar_config(disable=True)
        backend = TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=self.THRESH, coefficients=self.IDENTITY))
        backend.enable(pipeline)
        tea = pipeline.transformer._hook_registry.get_hook("teacache")
        self.assertEqual(type(tea).__name__, "TeaCacheHook")
        if ranges is not None:
            go.attach(pipeline, tea_schedule(ranges, steps), teacache_branch=handling)
        calls: list[tuple[str, bool]] = []
        runs = [0]

        def observe(module, args, output):
            calls.append((tea.state_manager._current_context, module.block_runs != runs[0]))
            runs[0] = module.block_runs

        pipeline.transformer.register_forward_hook(observe)
        backend.refresh(pipeline, steps, verbose=False)
        gen = torch.Generator().manual_seed(5)
        latents, image_latents = (torch.randn(1, 6, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        prompt, negative = (torch.randn(1, 3, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        timesteps, _ = pipeline.prepare_timesteps(steps, None, latents.size(1))
        out = pipeline.diffuse(prompt, None, negative, None, latents, None, None, None, timesteps, do_true_cfg, None,
                               4.0, image_latents)
        return out, calls, tea, pipeline

    def recorded(self, pipeline) -> list[tuple[str, bool]]:
        return [(c["state"], c["computed"]) for c in pipeline._guidance_omni_hook.report()["teacache_calls"]]

    def test_full_cfg_through_the_handling_is_the_native_hook(self) -> None:
        native, native_calls, _, _ = self.run_request()  # TeaCache alone, full CFG
        got, calls, _, pipeline = self.run_request([[0, self.STEPS]], handling=True)
        self.assertTrue(torch.equal(got, native))
        self.assertEqual(calls, native_calls)  # the same state and the same compute/reuse decision for every call
        self.assertEqual([state for state, _ in calls], [POSITIVE, NEGATIVE] * self.STEPS)
        computed = [c for _, c in calls]
        self.assertTrue(all(computed[:2]) and not all(computed))  # first step computed; TeaCache reused some calls
        self.assertEqual(self.recorded(pipeline), calls)  # the patch's own record is what the hook did
        report = pipeline._guidance_omni_hook.report()
        self.assertEqual([(c["step"], c["branch"]) for c in report["teacache_calls"]],
                         expected_calls([[0, self.STEPS]], self.STEPS))
        # vLLM-Omni's start-up run (one step, no negative prompt): the native loop too. The 2511 scheduler's
        # shift_terminal stretch divides by zero at one step, so the latents it returns are NaN in both runs: compare
        # bit for bit with NaN equal to NaN.
        native, native_calls, _, _ = self.run_request(steps=1, do_true_cfg=False)
        got, calls, _, pipeline = self.run_request([[0, 1]], handling=True, steps=1, do_true_cfg=False)
        torch.testing.assert_close(got, native, rtol=0, atol=0, equal_nan=True)
        self.assertEqual(calls, native_calls)
        self.assertEqual(calls, [(POSITIVE, True)])

    def test_after_the_cut_every_call_uses_the_positive_state(self) -> None:
        _, full_calls, _, _ = self.run_request([[0, self.STEPS]], handling=True)
        out, calls, tea, pipeline = self.run_request(FIRST8, handling=True)
        self.assertEqual([state for state, _ in calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE] * 8)
        states = tea.state_manager._states
        self.assertEqual((states[POSITIVE].cnt, states[NEGATIVE].cnt), (self.STEPS, 8))  # negative untouched after 8
        # The positive state sees the same inputs as under full CFG (the toy's modulated input ignores the latents),
        # so its decisions are the full-CFG conditional ones; the negative state's are the first 8 of full CFG's.
        self.assertEqual([c for s, c in calls if s == POSITIVE], [c for s, c in full_calls if s == POSITIVE])
        self.assertEqual([c for s, c in calls if s == NEGATIVE], [c for s, c in full_calls if s == NEGATIVE][:8])
        self.assertEqual(self.recorded(pipeline), calls)
        self.assertEqual(pipeline.transformer.block_runs, sum(c for _, c in calls))
        self.assertTrue(torch.isfinite(out.float()).all())
        telemetry = {"status": "passed", "settings": go.settings(tea_schedule(FIRST8), True),
                     "report": pipeline._guidance_omni_hook.report()}
        summary = go.summarize(telemetry, tea_schedule(FIRST8), self.STEPS, 1, teacache_branch=True)["teacache"]
        self.assertEqual((summary["cond"]["forwards"], summary["uncond"]["forwards"]), (self.STEPS, 8))
        self.assertEqual(summary["computed"], pipeline.transformer.block_runs)

    def test_without_the_handling_the_counter_parity_splits_the_conditional_branch(self) -> None:
        handled, handled_calls, _, _ = self.run_request(FIRST8, handling=True)
        out, calls, tea, _ = self.run_request(FIRST8, handling=False)
        self.assertEqual([state for state, _ in calls], [POSITIVE, NEGATIVE] * 8 + [POSITIVE, NEGATIVE] * 4)
        self.assertEqual(tea.state_manager._states[NEGATIVE].cnt, 12)  # 4 conditional calls in the negative state
        # step 9's conditional call is compared with step 7's unconditional input there, so it is recomputed
        self.assertEqual(calls[17], (NEGATIVE, True))
        self.assertNotEqual([c for _, c in calls[16:]], [c for _, c in handled_calls[16:]])
        self.assertFalse(torch.equal(out, handled))


if __name__ == "__main__":
    unittest.main()
