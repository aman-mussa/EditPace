"""Run planned records through the benchmark runner.

Each record runs ``jobs/run_benchmark.py`` in its model's environment (toolkit/paths.py) as a subprocess. The scheduler starts a record only when enough GPUs have
been free on two consecutive checks (multi-GPU vLLM-Omni workers release memory slowly), runs at most one job per GPU,
and resumes interrupted runs.
"""
from __future__ import annotations

import os
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Protocol

from ..backends.factory import check_inputs
from ..common import configured_gpu_count, load_json
from ..runner import load_manifest_records
from .gpus import GpuState, is_free, nvidia_smi_state
from .models import get_model
from .paths import artifacts_root, source_environ, venv_pythons
from .provenance import record_launch
from .runs import RunRecord, save_record, split_manifest, summary_passed

VENV_PYTHON = venv_pythons()  # name -> ~/venvs/<name>/bin/python, or under EDITPACE_VENV_ROOT (read once, here)
FREE_CHECKS = 2
WARMUP_RUNS = 1  # untimed generations before the first timed one
LOCK_PATH = artifacts_root() / "editpace.lock"


class Handle(Protocol):
    def poll(self) -> int | None: ...


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def toolkit_lock(path: Path = LOCK_PATH) -> Iterator[None]:
    """One GPU-using toolkit command at a time, so two schedulers never resume the same run."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            raise RuntimeError(f"another toolkit command is running ({handle.read().strip() or 'unknown pid'})") from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()}\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def job_env(gpus: tuple[int, ...]) -> dict[str, str]:
    """A job's environment: ours and its GPUs."""
    return {**source_environ(), "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}


def run_command(argv: list[str], gpu: int | None) -> None:
    """Run one command to completion, on ``gpu`` if given."""
    check_python(argv[0])
    subprocess.run(argv, env=job_env((gpu,)) if gpu is not None else source_environ(), check=True)


def check_python(python: str) -> None:
    """The environment a job runs in exists; FileNotFoundError says how to point to it."""
    if not Path(python).is_file():
        raise FileNotFoundError(f"no environment at {python}: create it, or set EDITPACE_VENV_ROOT to the folder that "
                                "holds the environments (docs/models)")


def launch_command(record: RunRecord, gpus: tuple[int, ...]) -> tuple[list[str], dict[str, str]]:
    """The run_benchmark.py command line and environment of one record on ``gpus``."""
    manifest, split = split_manifest(record.split)
    profile = get_model(record.model)
    argv = [str(VENV_PYTHON[profile.venv]), "-m", "editpace.jobs.run_benchmark", "--config", record.config_path,
            "--manifest", str(manifest), "--output-dir", record.run_dir, "--split", split,
            "--warmup-runs", str(WARMUP_RUNS)]
    if record.limit:
        argv += ["--limit", str(record.limit)]
    if record.resumed:
        argv.append("--resume")
    return argv, job_env(gpus)


def check_inputs_ready(records: list[RunRecord]) -> None:
    """Before scheduling: every environment exists and every sample of every record has the inputs its backend reads besides the dataset."""
    for record in records:
        check_python(str(VENV_PYTHON[get_model(record.model).venv]))
        manifest, split = split_manifest(record.split)
        check_inputs(load_json(record.config_path), load_manifest_records(manifest, split, record.limit))


def launch_benchmark(record: RunRecord, gpus: tuple[int, ...]) -> subprocess.Popen:
    """Start one record's run in the background, its output appended to run.log in the record directory."""
    argv, env = launch_command(record, gpus)
    # The child gets its own copy of the file descriptor and writes to run.log until it ends; the scheduler's copy
    # is closed once the child is started, so a long queue does not keep one open file per finished run.
    with (Path(record.record_dir) / "run.log").open("a", encoding="utf-8") as log:
        try:  # what this launch runs on (toolkit/provenance.py); for reading later, so it never stops the run
            record_launch(record.record_dir, argv[0], env, gpus)
        except Exception as exc:  # noqa: BLE001
            log.write(f"toolkit: provenance not recorded: {type(exc).__name__}: {exc}\n")
            log.flush()
        return subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)


def benchmark_status(record: RunRecord, exit_code: int) -> str:
    return "passed" if exit_code == 0 and summary_passed(record) else "failed"


def method_gpus(record: RunRecord) -> int:
    """GPUs the run's config asks for (variants of one method may differ, e.g. Ulysses 2 vs 4)."""
    return configured_gpu_count(load_json(record.config_path))


class Scheduler:
    """Queues records and starts each one when enough of its GPUs have been free on FREE_CHECKS consecutive checks
    (module docstring). launch, query, save, status and gpus_needed are replaceable for the tests."""

    def __init__(self, gpus: tuple[int, ...], *,
                 launch: Callable[[RunRecord, tuple[int, ...]], Handle] = launch_benchmark,
                 query: Callable[[], dict[int, GpuState]] = nvidia_smi_state,
                 save: Callable[[RunRecord], None] = save_record,
                 status: Callable[[RunRecord, int], str] = benchmark_status,
                 gpus_needed: Callable[[RunRecord], int] = method_gpus) -> None:
        self.gpus = tuple(gpus)
        self.launch, self.query, self.save, self.status, self.gpus_needed = launch, query, save, status, gpus_needed
        self.queue: list[RunRecord] = []
        self.running: dict[tuple[int, ...], tuple[RunRecord, Handle]] = {}
        self.done: list[RunRecord] = []
        self.free_streak = {gpu: 0 for gpu in self.gpus}

    def submit(self, records: list[RunRecord]) -> None:
        for record in records:
            if self.gpus_needed(record) > len(self.gpus):
                raise ValueError(f"{record.run_id} needs {self.gpus_needed(record)} GPUs; only {self.gpus} allowed")
            self.queue.append(record)

    def _reap(self) -> None:
        for assigned, (record, handle) in list(self.running.items()):
            code = handle.poll()
            if code is None:
                continue
            finished = record.with_status(self.status(record, code), finished=now())
            self.save(finished)
            self.done.append(finished)
            del self.running[assigned]

    def step(self) -> list[RunRecord]:
        """Reap finished jobs and start what fits; returns the records started."""
        self._reap()
        busy = {gpu for assigned in self.running for gpu in assigned}
        if not self.queue or busy >= set(self.gpus):
            for gpu in self.gpus:  # nothing to place, or every GPU is ours: no need to poll nvidia-smi
                self.free_streak[gpu] = 0
            return []
        state = self.query()
        for gpu in self.gpus:
            self.free_streak[gpu] = self.free_streak[gpu] + 1 if gpu not in busy and is_free(state, gpu) else 0
        ready = [gpu for gpu in self.gpus if self.free_streak[gpu] >= FREE_CHECKS]
        started = []
        for record in list(self.queue):
            need = self.gpus_needed(record)
            if need > len(ready):
                continue
            assigned, ready = tuple(ready[:need]), ready[need:]
            running = record.with_status("running", gpus=assigned, started=now())
            self.save(running)
            self.running[assigned] = (running, self.launch(running, assigned))
            for gpu in assigned:
                self.free_streak[gpu] = 0
            self.queue.remove(record)
            started.append(running)
        return started

    def run_until_done(self, interval_s: float = 20, sleep: Callable[[float], None] = time.sleep) -> list[RunRecord]:
        while self.queue or self.running:
            self.step()
            if self.queue or self.running:
                sleep(interval_s)
        return self.done
