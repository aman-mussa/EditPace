"""Shared by several test modules."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from typing import Any
from unittest import mock


def env_folder(name: str, add_cleanup: Callable[..., Any]) -> str:
    """Point the environment variable ``name`` at a fresh folder until the test or class cleans up."""
    folder = tempfile.TemporaryDirectory()
    add_cleanup(folder.cleanup)
    patch = mock.patch.dict(os.environ, {name: folder.name})
    patch.start()
    add_cleanup(patch.stop)
    return folder.name


def built(ref: str) -> dict[str, Any]:
    """The built config of ``method:variant`` without the keys that only name it."""
    from editpace.toolkit import method as tk

    config = tk.build_config(*tk.get_variant(ref))
    return {key: value for key, value in config.items() if key not in ("config_id", "toolkit")}


def make_method(name: str, *, variants=None, formula: str = "x", base_ref: str | None = None, steps: int | None = None):
    from editpace.toolkit import method as tk

    class _M(tk.Method):
        title = name
        paper = "test"
        axis = "model"
        factors = ("N",)
        diagram = {"steps": 1, "rows": [{"label": "c", "cells": "F", "split": 1}], "illustrative": True, "note": ""}
        backend = "diffusers"

        def apply(self, config, **params):
            config = dict(config)
            config["sampling_params"] = {**config["sampling_params"], **params}
            config.setdefault("applied", []).append(name)
            return config

    _M.name = name
    _M.formula = formula
    _M.variants = variants if variants is not None else (
        tk.Variant("v", {"num_inference_steps": steps or 20}, base=base_ref, representative=True),
    )
    _M.__name__ = f"M_{name}"
    return _M
