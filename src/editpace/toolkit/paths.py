"""Where things live on this machine. No path is part of a config, so a config has the same hash on every machine.

  EDITPACE_MODELS     unset               a folder with downloaded models, one folder per model named as on the Hub
                                          without the owner (<folder>/Qwen-Image-Edit-2511). Unset, or without that
                                          model: the Hub name is used, and the library downloads or finds it in its cache
  EDITPACE_ARTIFACTS  ./artifacts         what the toolkit writes: runs, scores, imported sets, exports
  EDITPACE_VENV_ROOT  ~/venvs             the environments: <root>/<name>/bin/python
  EDITPACE_GEDIT_BENCH  unset             GEdit-Bench saved with save_to_disk; unset: loaded from the Hub
  EDITPACE_JUDGE_MODELS  ~/models         the judges' weights: Qwen3-VL-8B-Instruct, the EditScore and PVC-Judge LoRAs,
                                          and merged/ (the judges' merged copies)
  EDITPACE_PVC_REPO   ~/third_party/GEditBench_v2   the GEditBench v2 code PVC-Judge runs from
  EDITPACE_VCREWARD   ~/data/vcreward_export        VCReward-Bench as jobs/export_vcreward.py wrote it

HF_HOME, TORCH_HOME and TMPDIR are the libraries' own variables and are passed on as they are.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MODELS_ENV = "EDITPACE_MODELS"
ARTIFACTS_ENV = "EDITPACE_ARTIFACTS"
VENV_ROOT_ENV = "EDITPACE_VENV_ROOT"
GEDIT_ENV = "EDITPACE_GEDIT_BENCH"
JUDGE_MODELS_ENV = "EDITPACE_JUDGE_MODELS"
PVC_REPO_ENV = "EDITPACE_PVC_REPO"
VCREWARD_ENV = "EDITPACE_VCREWARD"
VENV_NAMES = ("imgedit", "metrics", "judge", "qwen21")
PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
JOBS = PACKAGE / "jobs"


def env_path(name: str, environ: Mapping[str, str] | None = None) -> Path | None:
    """The absolute path in the environment variable ``name``; None when it is unset or empty."""
    value = (os.environ if environ is None else environ).get(name)
    return Path(value).expanduser().absolute() if value else None


def resolve_model(model_path: str, environ: Mapping[str, str] | None = None) -> str:
    """What a backend loads for a config's ``model_path``: the model's folder under EDITPACE_MODELS when it is there,
    else ``model_path`` itself (a Hub name, or a path someone wrote into their own config)."""
    root = env_path(MODELS_ENV, environ)
    if root is not None and (local := root / model_path.rsplit("/", 1)[-1]).is_dir():
        return str(local)
    return model_path


def resolve_file(name: str, environ: Mapping[str, str] | None = None) -> str:
    """A file or folder a config names relative to EDITPACE_MODELS (a LoRA, an upscaler); a name that is not there is
    returned as it is."""
    root = env_path(MODELS_ENV, environ)
    return str(root / name) if root is not None and (root / name).exists() else name


def artifacts_root(environ: Mapping[str, str] | None = None) -> Path:
    return env_path(ARTIFACTS_ENV, environ) or Path.cwd() / "artifacts"


def venv_pythons(environ: Mapping[str, str] | None = None) -> dict[str, Path]:
    """Each environment's Python, ``<root>/<name>/bin/python``."""
    root = env_path(VENV_ROOT_ENV, environ) or Path.home() / "venvs"
    return {name: root / name / "bin" / "python" for name in VENV_NAMES}


def judge_models(environ: Mapping[str, str] | None = None) -> Path:
    return env_path(JUDGE_MODELS_ENV, environ) or Path.home() / "models"


def pvc_repo(environ: Mapping[str, str] | None = None) -> Path:
    return env_path(PVC_REPO_ENV, environ) or Path.home() / "third_party" / "GEditBench_v2"


def vcreward_export(environ: Mapping[str, str] | None = None) -> Path:
    return env_path(VCREWARD_ENV, environ) or Path.home() / "data" / "vcreward_export"


def load_gedit_bench(environ: Mapping[str, str] | None = None) -> Any:
    """GEdit-Bench's rows, in the order the manifest (data/gedit_bench.jsonl) counts them."""
    folder = env_path(GEDIT_ENV, environ)
    if folder is not None:
        from datasets import load_from_disk

        return load_from_disk(str(folder))
    from datasets import load_dataset

    return load_dataset("stepfun-ai/GEdit-Bench", split="train")


def source_environ(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a job in another environment's Python: ours, with this source tree importable. An installed
    package is not added to the path, because its folder holds this environment's other packages too."""
    env = dict(os.environ if environ is None else environ)
    if PACKAGE.parent.name == "src":
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE.parent), env.get("PYTHONPATH")]))
    return env
