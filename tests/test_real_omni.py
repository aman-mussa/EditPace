from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None

from editpace import real_sampler  # noqa: E402
from editpace.backends import compute_reducers, magcache_qwen, omni_patch  # noqa: E402
from editpace.backends import guidance_omni as go  # noqa: E402
from editpace.backends import real_omni as ro  # noqa: E402
from editpace.backends.vllm_omni_backend import VllmOmniBackend  # noqa: E402
from editpace.cfg_schedule import CfgSchedule  # noqa: E402
from editpace.contracts import InferenceRequest  # noqa: E402
from editpace.real_sampler import RealConfig  # noqa: E402

STEPS = 40
K12 = {"max_span": 12, "q_loc": 0.25, "q_seg": 0.5}  # configs/r8/d0_real_k12_l025_s050.json
HAS_OMNI = torch is not None and importlib.util.find_spec("vllm_omni") is not None


def shifted_sigmas(steps: int, mu: float = 0.9, terminal: float = 0.02) -> "torch.Tensor":
    """A Qwen-like schedule: exponential time shift, stretched to `terminal`, then 0."""
    s = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    s = math.exp(mu) / (math.exp(mu) + (1 / s - 1))
    one_minus = 1 - s
    s = 1 - one_minus / (one_minus[-1] / (1 - terminal))
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)]).to(torch.float32)


class _FakeScheduler:
    """FlowMatchEulerDiscreteScheduler as the pipeline sees it: set_timesteps resets
    step_index; step is real_sampler._advance from index i to i + 1. jump_at makes
    step_index skip one index once (a scheduler that fell out of sync)."""

    def __init__(self, steps: int = STEPS, jump_at: int | None = None) -> None:
        self.steps, self.jump_at = steps, jump_at
        self.set_timesteps()

    def set_timesteps(self) -> None:
        self.sigmas = shifted_sigmas(self.steps)
        self.timesteps = self.sigmas[:-1] * 1000
        self.step_index = None

    def step(self, model_output, timestep, sample, return_dict=True):
        if model_output.shape != sample.shape:
            raise ValueError(f"model_output {tuple(model_output.shape)} != sample {tuple(sample.shape)}")
        i = 0 if self.step_index is None else self.step_index
        prev = real_sampler._advance(sample, self.sigmas, i, i + 1, model_output)
        self.step_index = i + 1
        if i == self.jump_at:
            self.step_index, self.jump_at = i + 2, None
        return (prev,)


class _FakeOmniPipeline:
    """vLLM-Omni's QwenImageEditPlusPipeline on one rank: forward -> diffuse loop over
    scheduler.timesteps calling predict_noise_maybe_with_cfg (sequential true CFG on
    [latents; image_latents], output sliced to the noise latents) and
    scheduler_step_maybe_with_cfg, with the 0.26 signatures (cfg_parallel.py)."""

    def __init__(self, steps: int = STEPS, n_target: int = 6, dim: int = 8,
                 scheduler: _FakeScheduler | None = None) -> None:
        gen = torch.Generator().manual_seed(11)
        self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
        self.cond_text = torch.randn(dim, generator=gen)
        self.uncond_text = torch.randn(dim, generator=gen)
        self.initial_latents = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.image_latents = torch.randn(1, n_target, dim, generator=gen).to(torch.bfloat16)
        self.scheduler = scheduler or _FakeScheduler(steps)
        self.model_calls = 0
        self.fail_at_call: int | None = None
        self.stop_after: int | None = None

    def predict_noise(self, hidden_states, timestep, encoder_hidden_states):
        self.model_calls += 1
        if self.model_calls == self.fail_at_call:
            raise RuntimeError("velocity field failed")
        out = torch.tanh(hidden_states.float() @ self.a + encoder_hidden_states) * (1 + timestep)
        return out.to(hidden_states.dtype)

    def predict_noise_maybe_with_cfg(self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                     cfg_normalize=True, output_slice=None, kwargs=None):
        cond = self.predict_noise(**positive_kwargs)[:, :output_slice]
        if not do_true_cfg:
            return cond
        uncond = self.predict_noise(**negative_kwargs)[:, :output_slice]
        comb = uncond + true_cfg_scale * (cond - uncond)
        if cfg_normalize:
            comb = comb * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        return comb

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg,
                                      per_request_scheduler=None, generator=None):
        return self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    def branch_kwargs(self, latents, t):
        hidden = torch.cat([latents, self.image_latents], dim=1)
        return ({"hidden_states": hidden, "timestep": t / 1000, "encoder_hidden_states": self.cond_text},
                {"hidden_states": hidden, "timestep": t / 1000, "encoder_hidden_states": self.uncond_text})

    def diffuse(self, latents, timesteps, do_true_cfg, true_cfg_scale, cfg_normalize=True):
        for index, t in enumerate(timesteps):
            if index == self.stop_after:
                break
            positive, negative = self.branch_kwargs(latents, t)
            noise_pred = self.predict_noise_maybe_with_cfg(
                do_true_cfg, true_cfg_scale, positive, negative, cfg_normalize, latents.size(1))
            latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)
        return latents

    def forward(self, req):
        self.scheduler.set_timesteps()
        scale = req.sampling_params.true_cfg_scale
        return self.diffuse(self.initial_latents, self.scheduler.timesteps, scale > 1, scale, True)

    def guided(self, latents, j):
        """f(x, sigma_j): the unpatched guided velocity, for the reference sampler."""
        positive, negative = self.branch_kwargs(latents, self.scheduler.timesteps[j])
        return type(self).predict_noise_maybe_with_cfg(self, True, 4.0, positive, negative, True, latents.size(1))


def request(trace: Path | None = None, scale: float = 4.0) -> SimpleNamespace:
    extra_args = {ro.TRACE_ARG: str(trace)} if trace else {}
    return SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=scale, extra_args=extra_args))


def hooked(real: dict | None = None, rank: int | None = 0, agree=None, **pipeline_kwargs):
    pipeline = _FakeOmniPipeline(**pipeline_kwargs)
    hook = ro.RealOmniHook(RealConfig(**(K12 if real is None else real)), agree or ro.make_agree(), rank)
    hook.attach(pipeline)
    return pipeline, hook


def backend_config(steps: int = STEPS, scale: float = 4.0, **real) -> dict:
    return {"backend_kwargs": {"num_gpus": 1},
            "sampling_params": {"num_inference_steps": steps, "true_cfg_scale": scale},
            ro.SECTION: {**K12, **real}}


@unittest.skipIf(torch is None, "torch is required")
class PatchedLoopTest(unittest.TestCase):
    def test_fallback_reproduces_the_unpatched_loop_bit_for_bit(self) -> None:
        reference = _FakeOmniPipeline()
        expected = reference.forward(request())
        pipeline, hook = hooked({"max_span": 12, "force_fallback": True})
        got = pipeline.forward(request())
        self.assertTrue(torch.equal(got, expected))
        report = hook.report()
        self.assertEqual(report["eval_indices"], list(range(STEPS)))
        self.assertEqual((report["nfe"], report["predict_calls"], report["skipped_calls"]), (STEPS, STEPS, 0))
        self.assertEqual(pipeline.model_calls, reference.model_calls)
        self.assertEqual(pipeline.model_calls, 2 * STEPS)

    def test_patched_loop_matches_the_reference_sampler(self) -> None:
        mixed = {"max_span": 12, "q_loc": 0.1, "q_seg": 0.3}  # accepted segments and fallbacks on this field
        for real in (K12, mixed, {**K12, "carry": "fallback_only"}):
            pipeline, hook = hooked(real)
            got = pipeline.forward(request())
            reference = _FakeOmniPipeline()
            expected, controller = real_sampler.sample(reference.guided, reference.initial_latents,
                                                       reference.scheduler.sigmas, RealConfig(**real))
            self.assertTrue(torch.equal(got, expected), real)
            report, expected_report = hook.report(), controller.report()
            self.assertEqual(report["eval_indices"], expected_report["eval_indices"], real)
            self.assertEqual(report["spans"], expected_report["spans"], real)
            self.assertGreater(report["accepted_segments"], 0, real)
            if real is mixed:
                self.assertGreater(report["fallbacks"], 0)

    def test_skipped_indices_do_not_call_the_model(self) -> None:
        pipeline, hook = hooked(K12)
        pipeline.forward(request())
        report = hook.report()
        nfe = report["nfe"]
        self.assertLess(nfe, STEPS)
        self.assertEqual(pipeline.model_calls, 2 * nfe)
        self.assertEqual(report["predict_calls"], nfe)
        self.assertEqual(report["skipped_calls"], STEPS - nfe)
        self.assertEqual(pipeline.scheduler.step_index, STEPS)  # the scheduler stepped on every index

        # The skip placeholder is the noise-latent slice of hidden_states (which also
        # holds the image latents), or all of it without an output slice.
        hook.controller.mode = "skip"
        hidden = torch.arange(24.0).reshape(1, 6, 4)
        positive = {"hidden_states": hidden}
        self.assertTrue(torch.equal(pipeline.predict_noise_maybe_with_cfg(True, 4.0, positive, {}, True, 2),
                                    hidden[:, :2]))
        self.assertIs(pipeline.predict_noise_maybe_with_cfg(True, 4.0, positive, {}), hidden)
        self.assertEqual(pipeline.model_calls, 2 * nfe)

    def test_scheduler_index_mismatch_raises(self) -> None:
        pipeline, _ = hooked(K12, scheduler=_FakeScheduler(jump_at=2))
        with self.assertRaisesRegex(RuntimeError, "step_index 4 != ReAL index 3"):
            pipeline.forward(request())

    def test_partial_loop_raises(self) -> None:
        pipeline, _ = hooked(K12)
        pipeline.stop_after = STEPS - 1
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, f"{STEPS - 1} of {STEPS} scheduler steps"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())

    def test_second_request_resets_and_repeats_bitwise(self) -> None:
        pipeline, hook = hooked(K12)
        with tempfile.TemporaryDirectory() as tmp:
            first_trace, second_trace = Path(tmp) / "first.json", Path(tmp) / "second.json"
            first = pipeline.forward(request(first_trace))
            first_report = hook.report()
            second = pipeline.forward(request(second_trace))
            self.assertTrue(torch.equal(first, second))
            self.assertEqual(hook.report(), first_report)
            self.assertEqual(pipeline.model_calls, 4 * first_report["nfe"])
            self.assertEqual(first_trace.read_text(encoding="utf-8"), second_trace.read_text(encoding="utf-8"))

    def test_request_after_exception_starts_fresh(self) -> None:
        clean_pipeline, clean_hook = hooked(K12)
        clean = clean_pipeline.forward(request())
        pipeline, hook = hooked(K12)
        pipeline.fail_at_call = 7
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "velocity field failed"):
                pipeline.forward(request(trace))
            self.assertFalse(trace.exists())
        self.assertTrue(0 < pipeline.scheduler.step_index < STEPS)  # it stopped mid-loop
        pipeline.fail_at_call = None
        got = pipeline.forward(request())
        self.assertTrue(torch.equal(got, clean))
        self.assertEqual(hook.report(), clean_hook.report())

    def test_attach_twice_does_not_double_wrap(self) -> None:
        pipeline, hook = hooked(K12)
        hook.attach(pipeline)
        for name in ("forward", "predict_noise_maybe_with_cfg", "scheduler_step_maybe_with_cfg"):
            self.assertIs(pipeline._real_omni_originals[name].__func__, getattr(_FakeOmniPipeline, name))
        got = pipeline.forward(request())
        reference, reference_hook = hooked(K12)
        self.assertTrue(torch.equal(got, reference.forward(request())))
        report = hook.report()
        self.assertEqual(report, reference_hook.report())
        self.assertEqual(report["predict_calls"], report["nfe"])
        self.assertEqual(pipeline.model_calls, 2 * report["nfe"])


@unittest.skipIf(torch is None, "torch is required")
class TelemetryTest(unittest.TestCase):
    def test_only_rank0_writes_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for rank, written in ((0, True), (1, False), (None, True)):  # None: no torch.distributed -> rank 0
                trace = Path(tmp) / f"trace-{rank}.json"
                pipeline, _ = hooked(K12, rank=rank)
                pipeline.forward(request(trace))
                self.assertEqual(trace.exists(), written, rank)

    def test_telemetry_has_no_accounting_error(self) -> None:
        pipeline, hook = hooked(K12)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline.forward(request(trace))
            telemetry = ro.read_telemetry(trace)
        self.assertEqual(telemetry["settings"], RealConfig(**K12).to_dict())
        report = telemetry["report"]
        self.assertNotIn("accounting_error", report)
        nfe = report["nfe"]
        self.assertEqual(ro.summarize(telemetry, RealConfig(**K12), 1), {
            "nfe": nfe,
            "eval_indices": report["eval_indices"],
            "spans": report["spans"],
            "accepted_segments": report["accepted_segments"],
            "fallbacks": report["fallbacks"],
            "predict_calls": nfe,
            "skipped_calls": STEPS - nfe,
            "agreement_checks": report["regular_iterations"],
            "agreement_collectives": 0,  # one rank: make_agree runs no collective
            "world_size": 1,
        })
        hook.predict_calls += 1
        self.assertIn("accounting_error", hook.report())

    def test_summarize_refuses_a_trace_that_does_not_match_the_run(self) -> None:
        """The backend's cross-check of a request's trace: the worker ran these settings on num_gpus ranks,
        its predict calls match its NFE, and on more than one GPU every span decision ran the all-reduce."""
        real = RealConfig(**K12)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline, _ = hooked(K12)
            pipeline.forward(request(trace))
            one_rank = ro.read_telemetry(trace)
            with mock.patch.object(omni_patch, "distributed", return_value=(0, 2)):
                pipeline, _ = hooked(K12, agree=ro.make_agree(lambda values, op: list(values), world_size=2))
                pipeline.forward(request(trace))
                two_ranks = ro.read_telemetry(trace)
                pipeline, _ = hooked(K12, agree=ro.make_agree(world_size=1))  # decides alone on a two-rank run
                pipeline.forward(request(trace))
                unchecked = ro.read_telemetry(trace)
        self.assertEqual(ro.summarize(one_rank, real, 1)["world_size"], 1)
        summary = ro.summarize(two_ranks, real, 2)
        self.assertEqual((summary["world_size"], summary["agreement_collectives"]), (2, summary["agreement_checks"]))
        self.assertGreater(summary["agreement_checks"], 0)
        self.assertEqual(unchecked["report"]["agreement_collectives"], 0)
        miscounted = {**one_rank, "report": {**one_rank["report"], "accounting_error": "39 predict calls != 40 NFE"}}
        for name, telemetry, settings, gpus, pattern in (
                ("settings", one_rank, RealConfig(max_span=12), 1, "settings"),
                ("world size", one_rank, real, 2, "world size 1 != num_gpus 2"),
                ("world size", two_ranks, real, 1, "world size 2 != num_gpus 1"),
                ("accounting", miscounted, real, 1, "39 predict calls != 40 NFE"),
                ("unchecked", unchecked, real, 2, r"all-reduce ran on 0 of \d+ span decisions")):
            with self.subTest(name, gpus=gpus):
                with self.assertRaisesRegex(RuntimeError, f"{ro.SECTION} trace refused: .*{pattern}"):
                    ro.summarize(telemetry, settings, gpus)

    def test_read_telemetry_refuses_missing_or_failed_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "missing"):
                ro.read_telemetry(path)
            path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                ro.read_telemetry(path)


@unittest.skipIf(torch is None, "torch is required")
class AgreementTest(unittest.TestCase):
    def setUp(self) -> None:
        self.latents = torch.linspace(0.25, 1, 12).reshape(2, 6).to(torch.bfloat16)
        self.checksum = float(self.latents.double().sum())

    def test_agree_identity_without_distributed(self) -> None:
        calls: list[str] = []

        def spy(values, op):
            calls.append(op)
            return values

        for agree in (ro.make_agree(spy), ro.make_agree(spy, world_size=1), ro.make_agree()):
            result = agree(6, self.latents)
            self.assertEqual(result, 6)
            self.assertIs(type(result), int)
        self.assertEqual(calls, [])

    def test_agree_raises_when_ranks_disagree(self) -> None:
        def spans_differ(values, op):
            return [3.0, values[1]] if op == "min" else [6.0, values[1]]

        with self.assertRaisesRegex(RuntimeError, r"ReAL ranks disagree at decision 0: span 3\.\.6"):
            ro.make_agree(spans_differ, world_size=2)(6, self.latents)

        def checksums_differ(values, op):
            return [values[0], values[1] - 0.5] if op == "min" else list(values)

        with self.assertRaisesRegex(RuntimeError, "latents checksum"):
            ro.make_agree(checksums_differ, world_size=2)(6, self.latents)

        seen: list[tuple[str, list[float]]] = []

        def agreeing(values, op):
            seen.append((op, list(values)))
            return list(values)

        result = ro.make_agree(agreeing, world_size=2)(6, self.latents)
        self.assertEqual(result, 6)
        self.assertIs(type(result), int)
        self.assertEqual(seen, [("min", [6.0, self.checksum]), ("max", [6.0, self.checksum])])

    def test_agree_called_once_per_decision(self) -> None:
        ops: list[str] = []

        def agreeing(values, op):
            ops.append(op)
            return list(values)

        pipeline, hook = hooked(K12, agree=ro.make_agree(agreeing, world_size=2))
        got = pipeline.forward(request())
        report = hook.report()
        decisions = report["regular_iterations"]
        self.assertGreater(decisions, 0)
        self.assertEqual(report["agreement_checks"], decisions)
        self.assertEqual(report["agreement_collectives"], decisions)
        self.assertEqual(len(report["spans"]), decisions)
        self.assertEqual(ops, ["min", "max"] * decisions)
        reference, reference_hook = hooked(K12)
        self.assertTrue(torch.equal(got, reference.forward(request())))
        self.assertEqual(reference_hook.report()["agreement_collectives"], 0)  # one rank: no collective
        pipeline.forward(request())  # counted per request, like agreement_checks
        self.assertEqual(hook.report()["agreement_collectives"], decisions)

    def test_agree_counts_only_the_collectives_it_runs(self) -> None:
        ops: list[str] = []

        def agreeing(values, op):
            ops.append(op)
            return list(values)

        for agree in (ro.make_agree(agreeing), ro.make_agree(agreeing, world_size=1), ro.make_agree()):
            agree(6, self.latents)
            agree(3, self.latents)
            self.assertEqual(agree.collectives, 0)
        self.assertEqual(ops, [])
        agree = ro.make_agree(agreeing, world_size=2)
        agree(6, self.latents)
        agree(3, self.latents)
        self.assertEqual(agree.collectives, 2)
        self.assertEqual(ops, ["min", "max"] * 2)

    def test_agree_refuses_non_finite_latents_on_every_world_size(self) -> None:
        """NaN latents on every rank are a numerical blow-up, not a rank disagreement (NaN != NaN), and one
        GPU must not pass them silently. On several ranks the collective still runs first, so a rank with
        finite latents raises at the same decision instead of waiting in the all-reduce."""
        ops: list[str] = []

        def agreeing(values, op):
            ops.append(op)
            return list(values)

        for bad in (float("nan"), float("inf")):
            latents = self.latents.clone()
            latents[0, 0] = bad
            for size in (1, 2):
                with self.subTest(bad=bad, world_size=size):
                    ops.clear()
                    agree = ro.make_agree(agreeing, world_size=size)
                    with self.assertRaisesRegex(RuntimeError, "ReAL latents are not finite at decision 0"):
                        agree(6, latents)
                    self.assertEqual(ops, [] if size == 1 else ["min", "max"])

        def other_rank_not_finite(values, op):  # this rank is finite; another sent its non-finite checksum as inf
            return [values[0], math.inf] if op == "max" else list(values)

        with self.assertRaisesRegex(RuntimeError, "ReAL latents are not finite at decision 0 on at least one of 2"):
            ro.make_agree(other_rank_not_finite, world_size=2)(6, self.latents)

    @unittest.skipUnless(torch is not None and torch.distributed.is_available()
                         and torch.distributed.is_gloo_available(), "needs torch.distributed with gloo")
    def test_default_all_reduce_on_two_gloo_ranks(self) -> None:
        """make_agree() with the default reducer on a real two-process group: equal
        inputs agree; a different span or different latents make both ranks raise
        at the same decision (so neither is left waiting in a later collective)."""
        script = (
            "import json, sys\n"
            "import torch, torch.distributed as dist\n"
            "from editpace.backends import real_omni as ro\n"
            "rank, store = int(sys.argv[1]), sys.argv[2]\n"
            "dist.init_process_group('gloo', init_method='file://' + store, rank=rank, world_size=2)\n"
            "agree = ro.make_agree()\n"
            "base = torch.linspace(0.25, 1, 12).reshape(2, 6).to(torch.bfloat16)\n"
            "cases = [(6, base), (3 if rank else 6, base), (6, base * (2 if rank else 1)),\n"
            "         (6, base * (float('nan') if rank else 1))]\n"
            "out = []\n"
            "for span, latents in cases:\n"
            "    try:\n"
            "        result = agree(span, latents)\n"
            "        out.append([type(result).__name__, result])\n"
            "    except RuntimeError as exc:\n"
            "        out.append(['error', str(exc)])\n"
            "dist.destroy_process_group()\n"
            "print(json.dumps(out))\n"
        )
        env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
        with tempfile.TemporaryDirectory() as tmp:
            store = str(Path(tmp) / "store")
            procs = [subprocess.Popen([sys.executable, "-c", script, str(rank), store], cwd=PROJECT_ROOT, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for rank in (0, 1)]
            outputs = [proc.communicate(timeout=120) for proc in procs]
        for proc, (stdout, stderr) in zip(procs, outputs):
            self.assertEqual(proc.returncode, 0, stderr)
        results = [json.loads(stdout.strip().splitlines()[-1]) for stdout, _ in outputs]
        for agreed, spans, latents, not_finite in results:
            self.assertEqual(agreed, ["int", 6])
            self.assertEqual(spans[0], "error")
            self.assertIn("disagree at decision 1: span 3..6", spans[1])
            self.assertEqual(latents[0], "error")
            self.assertIn("decision 2: span 6..6, latents checksum", latents[1])
            # NaN on rank 1 only: both ranks raise at the same decision, neither waits in an all-reduce
            self.assertEqual(not_finite[0], "error")
            self.assertIn("latents are not finite at decision 3 on at least one of 2 ranks", not_finite[1])


class SettingsTest(unittest.TestCase):
    def test_validate_requires_40_steps_and_true_cfg(self) -> None:
        self.assertEqual(ro.validate(backend_config()), RealConfig(**K12))
        with self.assertRaisesRegex(ValueError, "num_inference_steps"):
            ro.validate(backend_config(steps=28))
        with self.assertRaisesRegex(ValueError, "true_cfg_scale"):
            ro.validate(backend_config(scale=1.0))
        with self.assertRaisesRegex(ValueError, "Unsupported real_sampler keys"):
            ro.validate(backend_config(tolerance=1))

    def test_activate_exports_settings_and_sets_the_worker_extension(self) -> None:
        real = RealConfig(max_span=12, rule=(3, 12))
        environ: dict[str, str] = {}
        backend_kwargs = {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}
        kwargs = ro.activate(real, backend_kwargs, environ)
        self.assertEqual(kwargs, {**backend_kwargs, "worker_extension_cls": ro.WORKER_EXTENSION})
        self.assertNotIn("worker_extension_cls", backend_kwargs)
        self.assertEqual(RealConfig.from_config(json.loads(environ[ro.SETTINGS_ENV])), real)

    def test_activate_refuses_an_existing_worker_extension(self) -> None:
        environ: dict[str, str] = {}
        with self.assertRaisesRegex(ValueError, "worker_extension_cls"):
            ro.activate(RealConfig(**K12), {"worker_extension_cls": "x.Y"}, environ)
        self.assertEqual(environ, {})


@unittest.skipIf(torch is None, "torch is required")
class InstallTest(unittest.TestCase):
    def test_install_attaches_after_init(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        real = RealConfig(**K12)
        ro.install(real, Pipeline)
        ro.install(real, Pipeline)
        self.assertIs(Pipeline.__init__._real_omni_original, _FakeOmniPipeline.__init__)
        pipeline = Pipeline()
        self.assertIn("predict_noise_maybe_with_cfg", pipeline.__dict__)
        self.assertIs(pipeline._real_omni_originals["predict_noise_maybe_with_cfg"].__func__,
                      _FakeOmniPipeline.predict_noise_maybe_with_cfg)
        self.assertNotIn("_real_omni_originals", _FakeOmniPipeline().__dict__)  # the base class is untouched
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            pipeline.forward(request(trace))
            summary = ro.summarize(ro.read_telemetry(trace), real, 1)
        self.assertLess(summary["nfe"], STEPS)
        self.assertEqual(summary["predict_calls"], summary["nfe"])
        self.assertEqual(pipeline.model_calls, 2 * summary["nfe"])
        self.assertEqual(summary["world_size"], 1)

    def test_install_from_env_without_env_returns_none(self) -> None:
        class Pipeline(_FakeOmniPipeline):
            pass

        self.assertIsNone(ro.install_from_env({}, Pipeline))
        self.assertIsNone(ro.install_from_env({ro.SETTINGS_ENV: ""}, Pipeline))
        self.assertNotIn("_real_omni_originals", Pipeline().__dict__)
        real = RealConfig(max_span=12, rule=(3, 12))
        environ: dict[str, str] = {}
        ro.activate(real, {}, environ)
        self.assertEqual(ro.install_from_env(environ, Pipeline), real)
        self.assertIn("_real_omni_originals", Pipeline().__dict__)

    def test_worker_import_installs_the_queue_lock_and_the_patch(self) -> None:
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
        real = RealConfig(**K12)
        # Imported outside the patch so its process lock survives the sys.modules restore.
        importlib.import_module("editpace.backends.omni_worker_lock")
        package = sys.modules["editpace.backends"]
        self.addCleanup(vars(package).pop, "real_omni_worker", None)
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(os.environ, {ro.SETTINGS_ENV: json.dumps(real.to_dict())}):
            sys.modules.pop("editpace.backends.real_omni_worker", None)
            worker = importlib.import_module("editpace.backends.real_omni_worker")

            self.assertEqual(worker.INSTALLED_SETTINGS, real)
            self.assertTrue(MessageQueue.enqueue._qwen_locked)
            self.assertEqual(ro.WORKER_EXTENSION, f"{worker.__name__}.{worker.RealOmniWorkerExtension.__name__}")
            self.assertIn("_real_omni_originals", QwenImageEditPlusPipeline().__dict__)


class BackendTest(unittest.TestCase):
    """VllmOmniBackend with a fake vllm_omni package. Omni records its kwargs; its
    generate passes the sampling params to self.worker, which stands in for the
    diffusion worker (None: a worker without the ReAL hook, so no trace)."""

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
        for env in (ro.SETTINGS_ENV, magcache_qwen.SETTINGS_ENV,
                    *(reducer.settings_env for reducer in compute_reducers.registered_reducers())):
            os.environ.pop(env, None)

    def config(self, **backend_kwargs) -> dict:
        """A V0 config with the K12 real_sampler section; backend_kwargs override V0's."""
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

    def test_real_sampler_loads_the_real_worker_extension_and_exports_settings(self) -> None:
        cfg_parallel = {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}
        for backend_kwargs in ({}, cfg_parallel):  # CFG parallel is allowed: the hook checks rank agreement
            with self.subTest(**backend_kwargs):
                self.omnis.clear()
                config = self.config(**backend_kwargs)
                backend = VllmOmniBackend(config)
                info = backend.initialize()
                (omni,) = self.omnis
                self.assertEqual(omni.kwargs, {**config["backend_kwargs"], "worker_extension_cls": ro.WORKER_EXTENSION})
                self.assertEqual(RealConfig.from_config(json.loads(os.environ[ro.SETTINGS_ENV])), RealConfig(**K12))
                self.assertEqual(info[ro.SECTION], RealConfig(**K12).to_dict())
                self.assertIsNone(info[magcache_qwen.SECTION])
                backend.close()
        config = self.config()
        del config[ro.SECTION]
        backend = VllmOmniBackend(config)
        self.assertIsNone(backend.initialize()[ro.SECTION])
        self.assertNotIn("worker_extension_cls", self.omnis[-1].kwargs)
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        backend.close()

    def test_real_sampler_with_enabled_magcache_section_is_refused(self) -> None:
        config = self.config(cache_backend="mag_cache", cache_config={"num_inference_steps": STEPS})
        config[magcache_qwen.SECTION] = {"enabled": True}
        self.assert_refused(config, ValueError, f"{ro.SECTION}.*{magcache_qwen.SECTION}")
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        self.assertNotIn(magcache_qwen.SETTINGS_ENV, os.environ)
        config = self.config()
        config[magcache_qwen.SECTION] = {"enabled": False}  # a disabled section changes nothing
        backend = VllmOmniBackend(config)
        info = backend.initialize()
        self.assertEqual(info[ro.SECTION], RealConfig(**K12).to_dict())
        self.assertEqual(self.omnis[-1].kwargs["worker_extension_cls"], ro.WORKER_EXTENSION)
        backend.close()

    def test_real_sampler_with_a_compute_reducer_is_refused(self) -> None:
        reducer, *others = compute_reducers.registered_reducers()
        enabled = SimpleNamespace(enabled=True, to_dict=lambda: {"enabled": True})
        # The registered validator imports the reducer's package; only the name matters here.
        stub = dataclasses.replace(reducer, validate=lambda config: enabled)
        config = self.config()
        config[reducer.name] = {"enabled": True}
        with mock.patch.object(compute_reducers, "_REDUCERS", [stub, *others]):
            self.assert_refused(config, ValueError, f"{ro.SECTION}.*{reducer.name}")
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        self.assertNotIn(reducer.settings_env, os.environ)

    def test_real_sampler_with_a_cache_backend_is_refused(self) -> None:
        self.assert_refused(self.config(cache_backend="tea_cache"), ValueError, f"{ro.SECTION}.*tea_cache")
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)

    def test_a_cache_without_per_rank_branch_state_is_refused_with_cfg_parallel(self) -> None:
        """P7 1.6: cache-dit tells the guidance branches apart by the parity of the transformer calls in one
        process (cache_dit cache_context.py:300-307, enable_separate_cfg=True on Qwen), but with CFG parallel
        each rank calls the transformer once per step. TeaCache picks its state by CFG rank
        (teacache/hook.py:125-134), so it may run with CFG parallel; MagCache and StepCache were not checked."""
        c2 = {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}
        for cache_backend in ("cache_dit", "mag_cache", "step_cache"):
            with self.subTest(refused=cache_backend):
                config = self.config(cache_backend=cache_backend, **c2)
                del config[ro.SECTION]
                self.assert_refused(config, ValueError,
                                    f"cache_backend='{cache_backend}' cannot be combined with "
                                    r"parallel_config\.cfg_parallel_size=2.*both guidance branches in one process")
        for cache_backend, kwargs in (("tea_cache", c2), ("cache_dit", {}), ("none", c2)):
            with self.subTest(allowed=cache_backend, gpus=kwargs.get("num_gpus", 1)):
                config = self.config(cache_backend=cache_backend, **kwargs)
                del config[ro.SECTION]
                backend = VllmOmniBackend(config)
                backend.initialize()
                self.assertEqual(self.omnis[-1].kwargs["cache_backend"], cache_backend)
                backend.close()

    def test_inherited_real_env_is_refused(self) -> None:
        os.environ[ro.SETTINGS_ENV] = json.dumps(RealConfig(**K12).to_dict())
        baseline = self.config()
        del baseline[ro.SECTION]
        for config in (self.config(), baseline):
            with self.subTest(real=ro.SECTION in config):
                self.assert_refused(config, RuntimeError, f"must not inherit {ro.SETTINGS_ENV}")

    def test_close_removes_the_real_env(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.assertIn(ro.SETTINGS_ENV, os.environ)
        backend.close()
        self.assertNotIn(ro.SETTINGS_ENV, os.environ)
        self.assertTrue(self.omnis[0].closed)

    @unittest.skipIf(torch is None, "torch is required")
    def test_trace_args_and_summary_round_trip(self) -> None:
        trace = self.tmp / "inputs" / ".." / "trace.json"
        args = ro.trace_extra_args(trace)
        self.assertEqual(args, {ro.TRACE_ARG: str(trace.resolve())})
        self.assertTrue(Path(args[ro.TRACE_ARG]).is_absolute())
        pipeline, _ = hooked(K12)
        pipeline.forward(SimpleNamespace(sampling_params=SimpleNamespace(true_cfg_scale=4.0, extra_args=args)))
        summary = ro.summarize(ro.read_telemetry(Path(args[ro.TRACE_ARG])), RealConfig(**K12), 1)
        self.assertLess(summary["nfe"], STEPS)
        self.assertEqual(summary["predict_calls"], summary["nfe"])
        self.assertEqual(summary["skipped_calls"], STEPS - summary["nfe"])
        self.assertEqual(summary["world_size"], 1)
        self.assertNotIn("accounting_error", summary)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_reads_a_real_trace_for_every_request(self) -> None:
        backend = VllmOmniBackend(self.config())
        backend.initialize()
        self.addCleanup(backend.close)
        pipeline, _ = hooked(K12)
        self.worker = lambda sampling: pipeline.forward(SimpleNamespace(sampling_params=sampling))
        request = InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                   input_path=self.tmp / "input.png", seed=0, width=64, height=64)
        metrics = backend.generate(request).metrics
        trace = Path(metrics[f"{ro.SECTION}_trace_path"])
        self.assertEqual(trace.parent, request.input_path.parent)
        self.assertTrue(trace.name.startswith(f"{ro.SECTION}-"))
        self.assertEqual(self.samplings[-1].extra_args, ro.trace_extra_args(trace))
        self.assertEqual(metrics[ro.SECTION], ro.summarize(ro.read_telemetry(trace), RealConfig(**K12), 1))
        self.worker = None  # the hook was not installed in the worker: no trace, so no image labelled ReAL
        with self.assertRaisesRegex(RuntimeError, "telemetry missing"):
            backend.generate(request)

    @unittest.skipIf(torch is None, "torch is required")
    def test_generate_refuses_a_trace_that_does_not_match_the_run(self) -> None:
        """generate cross-checks each ReAL trace: settings, world size against backend_kwargs.num_gpus, no
        accounting_error, and on more than one GPU an all-reduce on every span decision."""
        request_ = InferenceRequest(sample_id="s0", instruction="edit", input_image=None,
                                    input_path=self.tmp / "input.png", seed=0, width=64, height=64)

        def worker(real=K12, world_size=1, collectives=True, edit=None):
            def run(sampling):
                agree = ro.make_agree(lambda values, op: list(values), world_size=world_size if collectives else 1)
                with mock.patch.object(omni_patch, "distributed", return_value=(0, world_size)):
                    pipeline, _ = hooked(real, agree=agree)
                    pipeline.forward(SimpleNamespace(sampling_params=sampling))
                if edit is not None:
                    path = Path(sampling.extra_args[ro.TRACE_ARG])
                    telemetry = json.loads(path.read_text(encoding="utf-8"))
                    edit(telemetry["report"])
                    path.write_text(json.dumps(telemetry), encoding="utf-8")
            return run

        c2 = {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}
        cases = (({}, worker(), None),
                 ({}, worker(real={**K12, "q_loc": 0.1}), "settings"),
                 ({}, worker(world_size=2), "world size 2 != num_gpus 1"),
                 ({}, worker(edit=lambda report: report.update(accounting_error="41 predict calls != 40 NFE")),
                  "41 predict calls != 40 NFE"),
                 (c2, worker(world_size=2), None),
                 (c2, worker(), "world size 1 != num_gpus 2"),
                 (c2, worker(world_size=2, collectives=False), "all-reduce ran on 0 of"))
        for backend_kwargs, run, refused in cases:
            with self.subTest(refused=refused, gpus=backend_kwargs.get("num_gpus", 1)):
                backend = VllmOmniBackend(self.config(**backend_kwargs))
                backend.initialize()
                self.worker = run
                try:
                    if refused is None:
                        summary = backend.generate(request_).metrics[ro.SECTION]
                        gpus = backend_kwargs.get("num_gpus", 1)
                        self.assertEqual(summary["world_size"], gpus)
                        self.assertEqual(summary["agreement_collectives"],
                                         summary["agreement_checks"] if gpus > 1 else 0)
                    else:
                        with self.assertRaisesRegex(RuntimeError, f"{ro.SECTION} trace refused: .*{refused}"):
                            backend.generate(request_)
                finally:
                    backend.close()


# The vLLM-Omni 0.26 loop methods the patches wrap (P7 1.1; inspect.signature). The wrappers
# copy these parameters, and diffuse passes the first six of predict_noise_maybe_with_cfg and the first four
# of scheduler_step_maybe_with_cfg positionally (models/qwen_image/cfg_parallel.py:115-125).
OMNI_SIGNATURES = {
    "forward": ["self", "req"],
    "predict_noise_maybe_with_cfg": ["self", "do_true_cfg", "true_cfg_scale", "positive_kwargs", "negative_kwargs",
                                     "cfg_normalize=True", "output_slice=None", "kwargs=None"],
    "scheduler_step_maybe_with_cfg": ["self", "noise_pred", "t", "latents", "do_true_cfg",
                                      "per_request_scheduler=None", "generator=None"],
}
# ~/models/Qwen-Image-Edit-2511/scheduler/scheduler_config.json
QWEN_SCHEDULER = {
    "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 8192,
    "max_shift": 0.9, "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": 0.02,
    "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
}
FIRST8 = [[0, 8]]  # category_omni:cfg_s16_first8 (16 steps)

# Run in a fresh interpreter: what a diffusion worker does with worker_extension_cls (diffusion_worker.py
# _prepare_worker_class: resolve_obj_by_qualname), and what that import changed.
_WORKER_PROBE = """\
import json, sys
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline
from editpace.backends import guidance_omni, omni_worker_lock

real_init = QwenImageEditPlusPipeline.__dict__["__init__"]
locked_before = getattr(MessageQueue.enqueue, "_qwen_locked", False)
extension = resolve_obj_by_qualname(sys.argv[1])
worker = sys.modules[extension.__module__]
real, guidance = getattr(worker, "INSTALLED_SETTINGS", None), getattr(worker, "INSTALLED_GUIDANCE", None)
init = QwenImageEditPlusPipeline.__init__
print(json.dumps({
    "module": worker.__name__, "extension": extension.__name__,
    "locked_before": locked_before, "locked": getattr(MessageQueue.enqueue, "_qwen_locked", False),
    "shared_lock": worker.install_result_queue_lock is omni_worker_lock.install_result_queue_lock,
    "settings": None if real is None else real.to_dict(),
    "guidance": None if guidance is None else guidance_omni.settings(guidance),
    "real_wrapped": getattr(init, "_real_omni_original", None) is real_init,
    "guidance_wrapped": getattr(init, "_guidance_omni_original", None) is real_init,
    "init_untouched": init is real_init,
}))
"""


def _params(fn) -> list[str]:
    return [p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}"
            for p in inspect.signature(fn).parameters.values()]


def _toy_transformer(dim: int = 8) -> "torch.nn.Module":
    class ToyTransformer(torch.nn.Module):
        """The transformer as diffuse calls it (the 2511 keyword arguments, a tuple back): a fixed nonlinear
        field of the latents, the text stream and the timestep."""

        def __init__(self) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(3)
            self.a = torch.randn(dim, dim, generator=gen) / math.sqrt(dim)
            self.calls = 0

        def forward(self, hidden_states, timestep, guidance, encoder_hidden_states_mask, encoder_hidden_states,
                    img_shapes, txt_seq_lens):
            self.calls += 1
            text = encoder_hidden_states.float().mean(dim=1, keepdim=True)
            out = torch.tanh(hidden_states.float() @ self.a + text) * (1 + timestep.float().view(-1, 1, 1))
            return (out.to(hidden_states.dtype),)

    return ToyTransformer()


@unittest.skipUnless(HAS_OMNI, "needs vllm_omni and torch")
class OmniClassTest(unittest.TestCase):
    """The patches against the real vLLM-Omni 0.26 QwenImageEditPlusPipeline (CPU only): its loop
    methods have the signatures the wrappers copy, install wraps its __init__ once, the worker modules install
    the shared result-queue lock and the patch, and the wrapped methods run inside its real diffuse loop."""

    def setUp(self) -> None:
        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline

        self.P = QwenImageEditPlusPipeline
        self.real_init = self.P.__dict__["__init__"]
        self.assertFalse(hasattr(self.real_init, ro._MARKER) or hasattr(self.real_init, go._MARKER))
        self.addCleanup(setattr, self.P, "__init__", self.real_init)

    def bare_pipeline(self):
        """A real-class instance without weights: what diffuse reads, with a toy transformer and the 2511
        scheduler."""
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipeline = self.P.__new__(self.P)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _toy_transformer()
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler(**QWEN_SCHEDULER)
        pipeline._interrupt = False
        pipeline.set_progress_bar_config(disable=True)
        return pipeline

    def diffuse(self, pipeline, steps: int = STEPS, do_true_cfg: bool = True) -> "torch.Tensor":
        """One request through the real diffuse loop, with sequential CFG (CFG world size 1, as on one GPU)."""
        from vllm_omni.diffusion.distributed import cfg_parallel

        gen = torch.Generator().manual_seed(5)
        latents, image_latents = (torch.randn(1, 6, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        prompt, negative = (torch.randn(1, 3, 8, generator=gen).to(torch.bfloat16) for _ in range(2))
        timesteps, _ = pipeline.prepare_timesteps(steps, None, latents.size(1))
        with mock.patch.object(cfg_parallel, "get_classifier_free_guidance_world_size", return_value=1):
            return pipeline.diffuse(prompt, None, negative, None, latents, None, None, None, timesteps, do_true_cfg,
                                    None, 4.0, image_latents)

    def assert_install_wraps_init_once(self, install, marker: str) -> None:
        install()
        install()  # pipeline_cls None: the class vLLM-Omni builds its pipeline from
        wrapped = self.P.__init__
        self.assertIsNot(wrapped, self.real_init)
        self.assertIs(getattr(wrapped, marker), self.real_init)  # one wrapper over the original, not two
        self.assertEqual(inspect.signature(wrapped), inspect.signature(self.real_init))

    def assert_wrappers_fit(self, pipeline, originals: str, names: tuple[str, ...]) -> None:
        for name in names:
            self.assertIn(name, pipeline.__dict__)
            self.assertIs(getattr(pipeline, originals)[name].__func__, getattr(self.P, name))
            if name == "forward":
                self.assertEqual(_params(pipeline.__dict__[name])[0], "req")
            else:
                self.assertEqual(_params(pipeline.__dict__[name]), OMNI_SIGNATURES[name][1:], name)

    def probe_worker(self, qualname: str, environ: dict[str, str]) -> dict:
        env = {key: value for key, value in os.environ.items()
               if key not in (ro.SETTINGS_ENV, go.SETTINGS_ENV, magcache_qwen.SETTINGS_ENV)}
        env.update(environ, PYTHONPATH=str(PROJECT_ROOT / "src"))
        proc = subprocess.run([sys.executable, "-c", _WORKER_PROBE, qualname], cwd=PROJECT_ROOT, env=env,
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        probe = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertFalse(probe["locked_before"])
        self.assertTrue(probe["locked"])
        self.assertTrue(probe["shared_lock"])
        return probe

    def test_install_wraps_the_installed_pipeline_class(self) -> None:
        for name, params in OMNI_SIGNATURES.items():
            self.assertEqual(_params(getattr(self.P, name)), params, name)
        real = RealConfig(**K12)
        self.assert_install_wraps_init_once(lambda: ro.install(real), ro._MARKER)
        pipeline = self.bare_pipeline()
        ro.RealOmniHook(real, ro.make_agree()).attach(pipeline)
        self.assert_wrappers_fit(pipeline, "_real_omni_originals", ro._WRAPPED)

    def test_guidance_install_wraps_the_installed_pipeline_class(self) -> None:
        schedule = CfgSchedule.from_config({"uncond_ranges": FIRST8}, 16)
        self.assert_install_wraps_init_once(lambda: go.install(schedule), go._MARKER)
        pipeline = self.bare_pipeline()
        go.attach(pipeline, schedule)
        self.assert_wrappers_fit(pipeline, "_guidance_omni_originals", go._WRAPPED)

    def test_worker_module_installs_lock_and_real(self) -> None:
        real, environ = RealConfig(**K12), {}
        qualname = ro.activate(real, {}, environ)["worker_extension_cls"]
        probe = self.probe_worker(qualname, environ)
        self.assertEqual((probe["module"], probe["extension"]),
                         ("editpace.backends.real_omni_worker", "RealOmniWorkerExtension"))
        self.assertEqual(probe["settings"], real.to_dict())
        self.assertIsNone(probe["guidance"])
        self.assertTrue(probe["real_wrapped"])
        self.assertFalse(probe["guidance_wrapped"])

    def test_worker_module_installs_lock_and_guidance(self) -> None:
        schedule, environ = CfgSchedule.from_config({"uncond_ranges": FIRST8}, 16), {}
        qualname = go.activate(schedule, {}, environ)["worker_extension_cls"]
        probe = self.probe_worker(qualname, environ)
        self.assertEqual(probe["module"], "editpace.backends.real_omni_worker")
        self.assertIsNone(probe["settings"])
        self.assertEqual(probe["guidance"], {"uncond_ranges": FIRST8})
        self.assertTrue(probe["guidance_wrapped"])
        self.assertFalse(probe["real_wrapped"])

    def test_magcache_worker_installs_the_shared_lock(self) -> None:
        probe = self.probe_worker(magcache_qwen.WORKER_EXTENSION, {})
        self.assertEqual((probe["module"], probe["extension"]),
                         ("editpace.backends.magcache_qwen_worker", "MagCacheQwenWorkerExtension"))
        self.assertIsNone(probe["settings"])
        self.assertTrue(probe["init_untouched"])

    def test_real_patch_runs_inside_the_real_diffuse_loop(self) -> None:
        plain = self.bare_pipeline()
        expected = self.diffuse(plain)
        self.assertEqual(plain.transformer.calls, 2 * STEPS)
        for config in ({"max_span": 12, "force_fallback": True}, K12):
            pipeline = self.bare_pipeline()
            hook = ro.RealOmniHook(RealConfig(**config), ro.make_agree())
            hook.attach(pipeline)
            got = self.diffuse(pipeline)
            report = hook.report()
            nfe = report["nfe"]
            self.assertEqual(pipeline.scheduler.step_index, STEPS, config)  # the real scheduler stepped every index
            self.assertEqual((report["predict_calls"], report["skipped_calls"]), (nfe, STEPS - nfe), config)
            self.assertEqual(pipeline.transformer.calls, 2 * nfe, config)
            self.assertNotIn("accounting_error", report)
            if config is K12:
                self.assertLess(nfe, STEPS)  # skipped indices returned the placeholder, not a model call
                self.assertTrue(torch.isfinite(got.float()).all())
            else:
                self.assertEqual(report["eval_indices"], list(range(STEPS)))
                self.assertTrue(torch.equal(got, expected))  # dense ReAL is the unpatched loop, bit for bit

    def test_guidance_patch_runs_inside_the_real_diffuse_loop(self) -> None:
        guided, unguided = self.bare_pipeline(), self.bare_pipeline()
        expected = {"guided": self.diffuse(guided, 16), "unguided": self.diffuse(unguided, 16, do_true_cfg=False)}
        for ranges, uncond, same_as in (([[0, 16]], list(range(16)), "guided"), (FIRST8, list(range(8)), None),
                                        ([], [], "unguided")):
            pipeline = self.bare_pipeline()
            go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": ranges}, 16))
            got = self.diffuse(pipeline, 16)
            report = pipeline._guidance_omni_hook.report()
            self.assertEqual((report["steps_total"], report["uncond_indices"]), (16, uncond), ranges)
            self.assertEqual(pipeline.transformer.calls, 16 + len(uncond), ranges)
            if same_as:
                self.assertTrue(torch.equal(got, expected[same_as]), ranges)
            else:
                self.assertFalse(any(torch.equal(got, value) for value in expected.values()))

    def test_real_and_guidance_patches_run_inside_the_real_diffuse_loop(self) -> None:
        """Spec 5.9 stage 1: ReAL with a barrier at the cut, the guidance patch attached after it (outside, as the
        worker installs them). Dense ReAL with the truncation is the truncation alone, bit for bit; with K12 the
        negative branch runs only at the indices ReAL evaluates before the cut."""
        cut = 10
        truncation = CfgSchedule.from_config({"uncond_ranges": [[0, cut]]}, STEPS)
        alone = self.bare_pipeline()
        go.attach(alone, truncation)
        expected = self.diffuse(alone)
        for config in ({"max_span": 12, "force_fallback": True}, K12):
            with self.subTest(config=config):
                pipeline = self.bare_pipeline()
                hook = ro.RealOmniHook(RealConfig(**config, barriers=(cut,)), ro.make_agree())
                hook.attach(pipeline)
                go.attach(pipeline, truncation)
                got = self.diffuse(pipeline)
                report, guidance = hook.report(), pipeline._guidance_omni_hook.report()
                evals = report["eval_indices"]
                guided = [j for j in evals if j < cut]
                self.assertEqual(pipeline.scheduler.step_index, STEPS)
                self.assertIn(cut, evals)
                self.assertEqual((guidance["steps_total"], guidance["uncond_indices"]), (STEPS, list(range(cut))))
                self.assertEqual(pipeline.transformer.calls, len(evals) + len(guided))
                self.assertEqual((report["predict_calls"], report["skipped_calls"]), (len(evals), STEPS - len(evals)))
                self.assertNotIn("accounting_error", report)
                if config is K12:
                    self.assertLess(len(evals), STEPS)  # skipped indices called no model (as without guidance)
                    self.assertTrue(torch.isfinite(got.float()).all())
                else:
                    self.assertEqual(evals, list(range(STEPS)))
                    self.assertTrue(torch.equal(got, expected))

    def test_stacked_patches_pass_the_one_step_start_up_loop(self) -> None:
        """vLLM-Omni's start-up dummy run (one step, no negative prompt) through both patches: the barrier at 10 lies
        past that loop's end and has no effect, so the loop is the unpatched one."""
        plain = self.bare_pipeline()
        expected = self.diffuse(plain, 1, do_true_cfg=False)
        pipeline = self.bare_pipeline()
        hook = ro.RealOmniHook(RealConfig(**K12, barriers=(10,)), ro.make_agree())
        hook.attach(pipeline)
        go.attach(pipeline, CfgSchedule.from_config({"uncond_ranges": [[0, 10]]}, STEPS))
        got = self.diffuse(pipeline, 1, do_true_cfg=False)
        # the 2511 scheduler's shift_terminal stretch divides by zero at one step, so both loops return NaN latents:
        # bit for bit with NaN equal to NaN
        torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
        self.assertEqual((plain.transformer.calls, pipeline.transformer.calls), (1, 1))
        self.assertEqual(hook.report()["eval_indices"], [0])
        self.assertEqual(pipeline._guidance_omni_hook.report()["uncond_indices"], [])


if __name__ == "__main__":
    unittest.main()
