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
