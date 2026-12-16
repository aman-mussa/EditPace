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
