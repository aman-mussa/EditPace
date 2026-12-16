"""Diffusion-worker entry point for magcache_qwen.

vLLM-Omni resolves worker_extension_cls by importing this module inside each
spawned diffusion worker, before the model and its cache backend are built.
Importing it

* serialises writes to the worker's result MessageQueue (omni_worker_lock: without
  it a lost OUTPUT_READY makes the engine wait 30 s and raise an empty TimeoutError);
* installs the MagCache patch configured in QWEN_MAGCACHE_CONFIG, if any.
"""
from __future__ import annotations

from .magcache_qwen import install_from_env
from .omni_worker_lock import install_result_queue_lock

install_result_queue_lock()
INSTALLED_SETTINGS = install_from_env()


class MagCacheQwenWorkerExtension:
    """Empty mixin; the imports above are the extension's whole effect."""
