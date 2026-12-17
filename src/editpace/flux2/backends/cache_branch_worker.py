"""Diffusion-worker entry point for backend_kwargs.cache_branch (see cache_branch.py).

Imported by vLLM-Omni inside the spawned diffusion worker (worker_extension_cls): serialises the result queue
writes (as magcache_branch_worker does) and installs the TeaCache / cache-dit patch configured in
FLUX_CACHE_BRANCH_CONFIG.
"""
from __future__ import annotations

from .cache_branch import install_from_env
from .magcache_branch_worker import install_result_queue_lock  # noqa: F401  (importing it installs the lock)

INSTALLED_SETTINGS = install_from_env()


class CacheBranchWorkerExtension:
    """Empty mixin; the imports above are the extension's whole effect."""
