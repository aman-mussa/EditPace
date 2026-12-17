"""Which GPUs a command may use, and when one is free for the next job.

By default a job waits only for memory that our own earlier job on that GPU has not released yet (the workers of a
multi-GPU run exit slowly). On a machine shared with other people set ``EDITPACE_SHARED_GPUS=1``: a GPU then counts as
free only when it holds less than 1 GiB and no other user has a process on it (a process whose owner cannot be
resolved counts as another user's).
"""
from __future__ import annotations

import getpass
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable

SHARED_ENV = "EDITPACE_SHARED_GPUS"
FREE_LIMIT_MIB = 1024


@dataclass(frozen=True)
class GpuState:
    used_mib: int
    foreign_users: set[str] = field(default_factory=set)


def visible_gpus() -> tuple[int, ...]:
    """The GPUs a command uses without --gpus: CUDA_VISIBLE_DEVICES when it names indices, else every GPU."""
    named = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if named and all(item.strip().isdigit() for item in named.split(",")):
        return tuple(int(item) for item in named.split(","))
    return tuple(sorted(nvidia_smi_state()))


def parse_gpus(text: str) -> tuple[int, ...]:
    """A --gpus value: distinct GPU indices; ValueError otherwise."""
    try:
        gpus = tuple(int(item) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid GPU list {text!r}") from exc
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError(f"a GPU list names distinct GPUs, e.g. 0,1; got {text!r}")
    return gpus


def _run(*args: str) -> str:
    return subprocess.run(list(args), check=True, capture_output=True, text=True).stdout


def nvidia_smi_state() -> dict[int, GpuState]:
    """Every GPU's used memory and the other users with a process on it, from nvidia-smi and ps."""
    me = getpass.getuser()
    uuid_to_index, used = {}, {}
    for line in _run("nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits").splitlines():
        index, uuid, mib = (part.strip() for part in line.split(","))
        uuid_to_index[uuid] = int(index)
        used[int(index)] = int(mib)
    foreign: dict[int, set[str]] = {index: set() for index in used}
    apps = [tuple(part.strip() for part in line.split(","))
            for line in _run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader").splitlines()
            if line.strip()]
    owners: dict[str, str] = {}
    if apps:
        try:
            listing = _run("ps", "-o", "pid=,user=", "-p", ",".join(pid for _, pid in apps))
        except subprocess.CalledProcessError:
            listing = ""  # every process already gone
        owners = dict(line.split(None, 1) for line in listing.splitlines() if line.strip())
    for uuid, pid in apps:
        owner = owners.get(pid, "").strip() or "unknown"  # an owner we cannot resolve is not assumed to be us
        if owner != me and uuid in uuid_to_index:
            foreign[uuid_to_index[uuid]].add(owner)
    return {index: GpuState(used[index], foreign[index]) for index in used}


_BASELINE: dict[int, int] = {}  # each GPU's used memory when this command first looked, before any job of ours


def is_free(state: dict[int, GpuState], gpu: int, shared: bool | None = None) -> bool:
    """Free as the module docstring says; a GPU nvidia-smi did not list is not free."""
    entry = state.get(gpu)
    if entry is None:
        return False
    if shared if shared is not None else os.environ.get(SHARED_ENV, "").strip() not in ("", "0"):
        return not entry.foreign_users and entry.used_mib < FREE_LIMIT_MIB
    return entry.used_mib < _BASELINE.setdefault(gpu, entry.used_mib) + FREE_LIMIT_MIB


def wait_free(gpus: tuple[int, ...], checks: int = 2, interval_s: float = 20,
              query: Callable[[], dict[int, GpuState]] = nvidia_smi_state,
              sleep: Callable[[float], None] = time.sleep) -> None:
    """Block until every GPU in ``gpus`` is free on ``checks`` consecutive checks."""
    streak = 0
    while streak < checks:
        state = query()
        streak = streak + 1 if all(is_free(state, gpu) for gpu in gpus) else 0
        if streak < checks:
            sleep(interval_s)
