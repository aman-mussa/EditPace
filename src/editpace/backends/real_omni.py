"""ReAL adaptive sampling for Qwen-Image-Edit-2511 on vLLM-Omni 0.26.

The Diffusers backend runs ReAL by wrapping transformer.forward and scheduler.step
(real_sampler.RealSamplerHook). vLLM-Omni's QwenImageEditPlusPipeline runs its own
denoising loop (CFGParallelMixin.diffuse), which per schedule index j calls

    noise_pred = self.predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale,
                                                   positive_kwargs, negative_kwargs,
                                                   cfg_normalize, output_slice)
    latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)

so this module wraps those two methods and ``forward`` on each pipeline instance and
drives the same RealController with the same logic as the Diffusers hook: the
scheduler always steps (its step_index stays in sync with the loop), skipped indices
return a placeholder and call no model, and needs_eval is read before
controller.step.

Multi-rank runs (cfg_parallel_size 2, ulysses_degree 2) need no broadcast: every
rank receives the full combined prediction and steps its own scheduler, so each rank
runs its own controller on bitwise-equal inputs. make_agree() checks that on every
span decision with a min/max all-reduce of (span, latents checksum) and raises when
the ranks differ (or when the latents are not finite). The check runs inside
controller.step, before the next predict_noise_maybe_with_cfg and its NCCL
collectives, so ranks that would skip different model calls stop with an error
instead of hanging. The trace records how many decisions ran that all-reduce
(agreement_collectives); summarize() refuses a trace from another world size,
other settings, with an accounting error, or, on more than one GPU, with a
decision the all-reduce did not check.

Wiring follows magcache_qwen: the backend validates the "real_sampler" section,
activate() exports it in QWEN_REAL_CONFIG and loads real_omni_worker as the
worker_extension_cls; importing that module in each diffusion worker wraps
QwenImageEditPlusPipeline.__init__ so every pipeline built afterwards is hooked.
Rank 0 writes per-request telemetry to the path in sampling extra_args. The
scaffolding shared with guidance_omni lives in omni_patch.

With guidance_omni on the same pipeline (one GPU; the backend requires a ReAL barrier
at every switch of the guidance mode), the worker attaches the guidance wrappers after
these, so they sit outside: guidance decides the mode by grid index and passes the flag
to predict_noise_maybe_with_cfg here, which skips the model or calls it with that flag.
With ref_reuse_omni as well (guidance truncation, no cache, no region), the worker
attaches reference reuse before these, so its wrappers sit inside them and see only
the indices evaluated here (ref_reuse_omni, ``real_steps``).

Debug switch for the offline replay E1: with the
environment variable REAL_OMNI_DUMP_DIR set in the worker (not a config key, so configs
and their hashes are unchanged), the hook also wraps predict_noise and records the model
inputs and each branch's output of every evaluation; rank 0 writes one torch.save file
per request that carries a ReAL trace path (see _Dump). It only copies tensors to the CPU.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import real_sampler
from ..real_sampler import RealConfig, RealController
from . import omni_patch
from .omni_patch import WORKER_EXTENSION  # noqa: F401 - public: the backend and the tests read it here
from .sections import SectionSpec, settings_fields

SECTION = "real_sampler"
SETTINGS_ENV = "QWEN_REAL_CONFIG"
TRACE_ARG = "real_omni_trace_path"
_MARKER = "_real_omni_original"
STEPS = 40  # the thresholds were screened at 40 steps (configs/r8)
_WRAPPED = ("forward", "predict_noise_maybe_with_cfg", "scheduler_step_maybe_with_cfg")
DUMP_ENV = "REAL_OMNI_DUMP_DIR"  # E1 debug switch: read by the worker only, never part of a config
# the section the Diffusers hook reads too (real_sampler.RealSamplerBackendHook), with its fields and taxonomy row
SPEC = SectionSpec(SECTION, fields=settings_fields(RealConfig), tags=real_sampler.TAGS, settings_env=SETTINGS_ENV)


def validate(config: dict[str, Any]) -> RealConfig:
    real = RealConfig.from_config(config[SECTION])
    sampling = config["sampling_params"]
    if sampling.get("num_inference_steps") != STEPS:
        raise ValueError(f"{SECTION} on vLLM-Omni requires sampling_params.num_inference_steps == {STEPS}")
    if not float(sampling.get("true_cfg_scale", 1.0)) > 1:
        raise ValueError(f"{SECTION} on vLLM-Omni requires true CFG (sampling_params.true_cfg_scale > 1)")
    if any(b >= STEPS for b in real.barriers):
        raise ValueError(f"{SECTION}.barriers {list(real.barriers)} must be schedule indices in (0, {STEPS})")
    return real


def activate(real: RealConfig, backend_kwargs: dict[str, Any],
             environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Export settings for the worker and return Omni kwargs that load the patch."""
    return omni_patch.export_extension(SECTION, SETTINGS_ENV, real.to_dict(), backend_kwargs, environ)


def _torch_all_reduce(device: Any) -> Callable[[list[float], str], list[float]]:
    import torch
    import torch.distributed as dist

    ops = {"min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX}

    def all_reduce(values: list[float], op: str) -> list[float]:
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        dist.all_reduce(tensor, op=ops[op])
        return tensor.tolist()

    return all_reduce


class Agreement:
    """RealController agree callback: check every rank chose the same span from the same z_i.

    Reduces [span, sum of latents in float64] with "min" and "max" over the default
    group and raises RuntimeError when they differ. With one rank (world_size 1, or
    world_size None and no initialised torch.distributed) no collective runs. The
    return value is always the local span as a Python int. Decisions are numbered
    from 0 over the callback's lifetime; every rank numbers them alike.

    Non-finite latents raise on every world size, as a numerical blow-up rather than
    a rank disagreement (NaN != NaN). With several ranks the collective still runs
    first, with a non-finite checksum sent as +inf, so every rank sees it in the max
    and raises at the same decision; raising before the collective would leave the
    other ranks waiting in it. ``collectives`` counts the decisions checked across
    ranks (one "min" and one "max" all-reduce each), for the request's trace.
    """

    def __init__(self, all_reduce: Callable[[list[float], str], list[float]] | None = None,
                 world_size: int | None = None) -> None:
        self.all_reduce = all_reduce
        self.world_size = world_size
        self.decisions = 0
        self.collectives = 0

    def __call__(self, span: int, latents: Any) -> int:
        decision, self.decisions = self.decisions, self.decisions + 1
        size = omni_patch.distributed()[1] if self.world_size is None else int(self.world_size)
        checksum = float(latents.double().sum())
        finite = math.isfinite(checksum)
        if size <= 1:
            if not finite:
                raise RuntimeError(f"ReAL latents are not finite at decision {decision} (checksum {checksum!r}): "
                                   "a numerical blow-up")
            return int(span)
        reduce = self.all_reduce if self.all_reduce is not None else _torch_all_reduce(latents.device)
        values = [float(span), checksum if finite else math.inf]
        low, high = list(reduce(values, "min")), list(reduce(values, "max"))
        self.collectives += 1
        if high[1] == math.inf:
            raise RuntimeError(
                f"ReAL latents are not finite at decision {decision} on at least one of {size} ranks "
                f"(local checksum {checksum!r}): a numerical blow-up, not a rank disagreement")
        if low != high:
            raise RuntimeError(
                f"ReAL ranks disagree at decision {decision}: span {int(low[0])}..{int(high[0])}, "
                f"latents checksum {low[1]!r}..{high[1]!r}")
        return int(span)


def make_agree(all_reduce: Callable[[list[float], str], list[float]] | None = None,
               world_size: int | None = None) -> Agreement:
    """The agree callback of one pipeline: see Agreement."""
    return Agreement(all_reduce, world_size)


def _cpu(tensor: Any) -> Any:
    return None if tensor is None else tensor.detach().to("cpu").clone()


class _Dump:
    """One request's E1 record: per evaluation the grid index j, sigma_j, whether ReAL evaluates a lookahead, the
    guidance flag, the timestep and target latents fed to the transformer, and each branch's output sliced to the
    target rows (cond / uncond told apart by the text tensor they get, not by call order); per request the text of
    both branches, the reference latents, img_shapes and the CFG settings; the guidance flag at every grid index.
    forward adds ReAL's settings and report (spans, r_loc per decision). Tensors stay in their dtype."""

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.reset()

    def reset(self) -> None:
        self.request: dict[str, Any] | None = None
        self.modes: list[bool] = []
        self.evals: list[dict[str, Any]] = []
        self.current: tuple[dict[str, Any], Any, int] | None = None

    def evaluate(self, j: int, sigma: float, lookahead: bool, args: tuple, call: Callable[..., Any]) -> Any:
        do_true_cfg, scale, positive, negative, normalize, output_slice, _ = args
        hidden = positive["hidden_states"]
        n = hidden.shape[1] if output_slice is None else int(output_slice)
        if self.request is None:
            text = {name: {key: _cpu(kw.get(key)) for key in ("encoder_hidden_states", "encoder_hidden_states_mask",
                                                                "guidance")} | {"txt_seq_lens": kw.get("txt_seq_lens")}
                    for name, kw in (("cond", positive), ("uncond", negative)) if kw is not None}
            self.request = {"img_shapes": positive.get("img_shapes"), "n_target": n, "true_cfg_scale": float(scale),
                            "cfg_normalize": bool(normalize), "reference_latents": _cpu(hidden[:, n:]), "text": text}
        record = {"j": j, "sigma": float(sigma), "lookahead": lookahead, "do_true_cfg": bool(do_true_cfg),
                  "timestep": _cpu(positive["timestep"]), "latents": _cpu(hidden[:, :n]), "outputs": {}}
        self.evals.append(record)
        self.current = (record, positive["encoder_hidden_states"], n)
        try:
            return call(*args)
        finally:
            self.current = None

    def predicted(self, kwargs: dict[str, Any], result: Any) -> None:
        if self.current is None:
            return
        record, positive_text, n = self.current
        branch = "cond" if kwargs.get("encoder_hidden_states") is positive_text else "uncond"
        if branch in record["outputs"]:
            raise RuntimeError(f"{DUMP_ENV}: two {branch} calls at grid index {record['j']}")
        record["outputs"][branch] = _cpu(result[:, :n])

    def write(self, req: Any, rank: int, settings: dict[str, Any], report: dict[str, Any]) -> None:
        trace = (getattr(req.sampling_params, "extra_args", None) or {}).get(TRACE_ARG)
        if not trace or rank != 0:
            return
        import torch

        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{Path(trace).parent.name}.pt"
        torch.save({"settings": settings, "report": report, "guidance_modes": self.modes, "request": self.request,
                    "evals": self.evals}, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)


class RealOmniHook:
    """Runs ReAL inside one vLLM-Omni Qwen pipeline instance (one rank).

    rank None resolves the rank at each forward from torch.distributed (0 without
    it), because the pipeline may be built before the process group exists.
    dump_dir (the E1 debug switch, from DUMP_ENV) records every evaluation, see _Dump.
    """

    def __init__(self, real: RealConfig, agree: Callable[[int, Any], int], rank: int | None = None,
                 dump_dir: str | None = None) -> None:
        self.real = real
        self.agree = agree
        self.rank = rank
        self.controller = RealController(real, self._checked_agree)
        self.dump = _Dump(dump_dir) if dump_dir else None
        self.reset()

    def _checked_agree(self, span: int, latents: Any) -> int:
        self.agreement_checks += 1
        before = getattr(self.agree, "collectives", 0)
        span = self.agree(span, latents)
        # collectives the callback ran for this decision (make_agree counts them; 0 on one rank)
        self.agreement_collectives += getattr(self.agree, "collectives", 0) - before
        return span

    def reset(self) -> None:
        self.controller.reset()
        self.controller.sigmas = None
        self._index = 0
        self.predict_calls = 0  # predict_noise_maybe_with_cfg calls on this rank (one per evaluated index)
        self.skipped_calls = 0
        self.agreement_checks = 0
        self.agreement_collectives = 0
        self.world_size = omni_patch.distributed()[1]
        if self.dump is not None:
            self.dump.reset()

    def _current_rank(self) -> int:
        return omni_patch.distributed()[0] if self.rank is None else self.rank

    def attach(self, pipeline: Any) -> None:
        """Replace the three loop methods with instance attributes; the originals
        are kept in pipeline._real_omni_originals, so attaching again rewraps them
        instead of the wrappers."""
        originals = omni_patch.keep_originals(pipeline, "_real_omni_originals", _WRAPPED)
        hook, controller, real, dump = self, self.controller, self.real, self.dump

        def predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs,
                                         cfg_normalize=True, output_slice=None, kwargs=None):
            if dump is not None:
                dump.modes.append(bool(do_true_cfg))
            if controller.needs_eval:
                hook.predict_calls += 1
                args = (do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize, output_slice,
                        kwargs)
                if dump is not None:
                    j = hook._index
                    return dump.evaluate(j, pipeline.scheduler.sigmas[j], controller.mode == "lookahead", args,
                                         originals["predict_noise_maybe_with_cfg"])
                return originals["predict_noise_maybe_with_cfg"](*args)
            hook.skipped_calls += 1
            # Placeholder the wrapped scheduler step ignores. hidden_states is
            # [latents; image_latents], so slice it to the noise latents like the prediction.
            hidden = positive_kwargs["hidden_states"]
            return hidden if output_slice is None else hidden[:, :output_slice]

        def scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None,
                                          generator=None):
            scheduler = pipeline.scheduler if per_request_scheduler is None else per_request_scheduler
            j = hook._index
            if j == 0:
                controller.begin(scheduler.sigmas, len(scheduler.timesteps))
            if scheduler.step_index not in (None, j):
                raise RuntimeError(f"scheduler step_index {scheduler.step_index} != ReAL index {j}")
            needs_eval = controller.needs_eval
            # Always advance the scheduler so its internal index stays in sync with the loop.
            euler_out = originals["scheduler_step_maybe_with_cfg"](
                noise_pred, t, latents, do_true_cfg, per_request_scheduler=per_request_scheduler,
                generator=generator)
            out = controller.step(j, noise_pred if needs_eval else None, latents, lambda _x, _v: euler_out)
            hook._index += 1
            return out

        def forward(req, *args, **kwargs):
            hook.reset()
            result = originals["forward"](req, *args, **kwargs)
            if controller.sigmas is None or hook._index < controller.T:
                total = None if controller.sigmas is None else controller.T
                raise RuntimeError(f"ReAL saw {hook._index} of {total} scheduler steps; refusing a partial run")
            omni_patch.write_trace(req, TRACE_ARG, real.to_dict(), hook.report(), hook._current_rank())
            if dump is not None:
                dump.write(req, hook._current_rank(), real.to_dict(), hook.report())
            return result

        if dump is not None:
            predict_noise_original = omni_patch.keep_originals(pipeline, "_real_omni_dump_originals",
                                                               ("predict_noise",))["predict_noise"]

            def predict_noise(*args, **kwargs):
                result = predict_noise_original(*args, **kwargs)
                dump.predicted(kwargs, result)
                return result

            pipeline.predict_noise = predict_noise
        pipeline.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
        pipeline.scheduler_step_maybe_with_cfg = scheduler_step_maybe_with_cfg
        pipeline.forward = forward
        pipeline._real_omni_hook = self

    def report(self) -> dict[str, Any]:
        report = self.controller.report()
        report.update(predict_calls=self.predict_calls, skipped_calls=self.skipped_calls,
                      agreement_checks=self.agreement_checks, agreement_collectives=self.agreement_collectives,
                      world_size=self.world_size)
        if self.predict_calls != report["nfe"]:
            report["accounting_error"] = f"{self.predict_calls} predict calls != {report['nfe']} NFE"
        return report


def install(real: RealConfig, pipeline_cls: type | None = None, dump_dir: str | None = None) -> None:
    """Hook every pipeline built in this (worker) process after this call."""
    def on_init(pipeline: Any) -> None:
        RealOmniHook(real, make_agree(), dump_dir=dump_dir).attach(pipeline)

    omni_patch.install_init_hook(pipeline_cls, _MARKER, on_init)


def install_from_env(environ: dict[str, str] | None = None, pipeline_cls: type | None = None) -> RealConfig | None:
    environ = os.environ if environ is None else environ
    raw = environ.get(SETTINGS_ENV)
    if not raw:
        return None
    real = RealConfig.from_config(json.loads(raw))
    install(real, pipeline_cls, environ.get(DUMP_ENV) or None)
    return real


def trace_extra_args(trace_path: Path) -> dict[str, str]:
    """Sampling extra_args that make rank 0 write this request's telemetry to trace_path."""
    return omni_patch.trace_extra_args(TRACE_ARG, trace_path)


def read_telemetry(trace_path: Path) -> dict[str, Any]:
    return omni_patch.read_trace("real_omni", trace_path)


def summarize(telemetry: dict[str, Any], real: RealConfig, num_gpus: int) -> dict[str, Any]:
    """The request's report, refused unless the worker ran these settings on num_gpus ranks with one predict
    call per NFE, on more than one GPU checked every span decision with the rank all-reduce, and evaluated
    every barrier with no accepted segment across one."""
    report = telemetry["report"]
    problems = []
    if telemetry.get("settings") != real.to_dict():
        problems.append(f"settings {telemetry.get('settings')} != config {real.to_dict()}")
    if report.get("world_size") != num_gpus:
        problems.append(f"world size {report.get('world_size')} != num_gpus {num_gpus}")
    if "accounting_error" in report:
        problems.append(report["accounting_error"])
    if num_gpus > 1 and report.get("agreement_collectives") != report["agreement_checks"]:
        problems.append(f"the rank all-reduce ran on {report.get('agreement_collectives')} of "
                        f"{report['agreement_checks']} span decisions")
    for barrier in real.barriers:
        if barrier not in report["eval_indices"]:
            problems.append(f"barrier {barrier} was not evaluated")
        problems.extend(f"accepted segment ({record['i']}, {record['i'] + record['k']}) crosses barrier {barrier}"
                        for record in report["iterations"] if record["i"] < barrier < record["i"] + record["k"])
    if problems:
        raise RuntimeError(f"{SECTION} trace refused: " + "; ".join(problems))
    keys = ("nfe", "eval_indices", "spans", "accepted_segments", "fallbacks", "predict_calls", "skipped_calls",
            "agreement_checks", "agreement_collectives", "world_size")
    return {key: report[key] for key in keys}
