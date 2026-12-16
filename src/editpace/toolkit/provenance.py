"""Run provenance: what each launch of a run records, for reading later, never for deciding what runs.

runner.launch_benchmark calls record_launch() just before it starts a job. ``provenance.json`` in the run's record
directory gets one entry per launch (a resumed run adds another), with:

- the full git commit and the tracked files that differ from it;
- the job interpreter's Python and package versions (read with importlib.metadata, nothing imported);
- the job GPUs' model and driver;
- where the job's temp files and caches go. TORCHINDUCTOR_CACHE_DIR matters: the compiled reference-reuse path is
  byte-reproducible only with the same compile cache.

``first_commit`` keeps the commit of the first launch. Nothing here is part of a config or its hash.
toolkit_run.json keeps exactly its fields: scripts and older checkouts read it, and RunRecord(**data) refuses an
unknown key. A part that cannot be collected is written into the entry as an error, and the caller logs a failure to
write the file; neither stops the run.
"""
from __future__ import annotations

import getpass
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from ..common import load_json, write_json
from .paths import PACKAGE

FILE = "provenance.json"
SCHEMA = 1
PACKAGES = ("torch", "torchvision", "triton", "diffusers", "transformers", "accelerate", "safetensors", "peft",
            "vllm", "vllm-omni", "cache-dit", "flashinfer-python", "flash-attn", "sageattention", "spotedit-omni",
            "specedit-omni", "numpy", "pillow")
JOB_PATHS = ("TORCHINDUCTOR_CACHE_DIR", "TMPDIR", "HF_HOME", "TORCH_HOME", "CUDA_VISIBLE_DEVICES")
MAX_DIRTY = 50
# Run with the job's interpreter, isolated (-I) and without bytecode (-B): it imports nothing of the packages it reads.
PROBE = """import importlib.metadata as m, json, platform, sys
def version(name):
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None
print(json.dumps({"python": platform.python_version(), "packages": {name: version(name) for name in sys.argv[1:]}}))
"""

Run = Callable[[list[str]], str]  # argv -> stdout; raises OSError or SubprocessError on failure


def _run(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60).stdout


def _error(exc: BaseException) -> dict[str, str]:
    return {"error": f"{type(exc).__name__}: {exc}"}


def git_state(root: Path = PACKAGE, run: Run = _run) -> dict[str, Any]:
    """The full HEAD commit, and the tracked files that differ from it (untracked files are not counted)."""
    try:
        commit = run(["git", "-C", str(root), "rev-parse", "HEAD"]).strip()
        status = run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    except (OSError, subprocess.SubprocessError) as exc:
        return {"git_commit_full": "unknown", "git_dirty": None, **_error(exc)}
    paths = [line[3:] for line in status.splitlines() if line.strip()]
    return {"git_commit_full": commit, "git_dirty": bool(paths), "dirty_paths": paths[:MAX_DIRTY],
            "dirty_count": len(paths)}


def probe(python: str, run: Run = _run) -> dict[str, Any]:
    """The Python version of ``python`` and the version of each of PACKAGES installed there (None when missing)."""
    try:
        return json.loads(run([python, "-I", "-B", "-c", PROBE, *PACKAGES]))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return _error(exc)


def gpu_info(gpus: tuple[int, ...], run: Run = _run) -> dict[str, Any]:
    """Model, driver and memory of the job's GPUs, from nvidia-smi."""
    try:
        out = run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"])
        rows = [[part.strip() for part in line.split(",")] for line in out.splitlines() if line.strip()]
        return {"devices": [{"index": int(index), "name": name, "driver": driver, "memory_mib": int(memory)}
                            for index, name, driver, memory in rows if int(index) in gpus]}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return _error(exc)


def job_paths(env: Mapping[str, str]) -> dict[str, str | None]:
    """The job's temp, cache and GPU variables, and the compile cache it uses: TORCHINDUCTOR_CACHE_DIR, or torch's
    default <TMPDIR>/torchinductor_<user> (computed here, nothing is created)."""
    found = {key: env.get(key) for key in JOB_PATHS}
    user = re.sub(r'[\\/:*?"<>|]', "_", getpass.getuser())  # as torch sanitizes it
    found["torchinductor_cache_dir_effective"] = (env.get("TORCHINDUCTOR_CACHE_DIR")
                                                  or os.path.join(env.get("TMPDIR") or "/tmp", f"torchinductor_{user}"))
    return found


def collect(python: str, env: Mapping[str, str], gpus: tuple[int, ...], run: Run = _run) -> dict[str, Any]:
    """One launch's entry (``launched`` in UTC, as runner.now writes RunRecord.started)."""
    return {"launched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "gpus": list(gpus), "interpreter": python, "git": git_state(run=run),
            "environment": probe(python), "gpu": gpu_info(gpus, run=run), "paths": job_paths(env)}


def record_launch(record_dir: str | Path, python: str, env: Mapping[str, str], gpus: tuple[int, ...],
                  run: Run = _run) -> dict[str, Any]:
    """Add this launch to ``provenance.json`` in ``record_dir`` and return the file's content."""
    path = Path(record_dir) / FILE
    entry = collect(python, env, gpus, run=run)
    data = load_json(path) if path.exists() else {"schema": SCHEMA, "first_commit": entry["git"]["git_commit_full"],
                                                  "launches": []}
    data["launches"].append(entry)
    write_json(path, data)
    return data
