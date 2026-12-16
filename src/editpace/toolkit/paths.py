"""Where things live on this machine. No path is part of a config, so a config has the same hash on every machine.

  EDITPACE_MODELS     unset               a folder with downloaded models, one folder per model named as on the Hub
                                          without the owner (<folder>/Qwen-Image-Edit-2511). Unset, or without that
                                          model: the Hub name is used, and the library downloads or finds it in its cache
  EDITPACE_ARTIFACTS  ./artifacts         what the toolkit writes
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

MODELS_ENV = "EDITPACE_MODELS"
ARTIFACTS_ENV = "EDITPACE_ARTIFACTS"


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
