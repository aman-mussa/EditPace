"""Diffusion-worker entry point for backend_kwargs.magcache_branch (see magcache_branch.py).

vLLM-Omni resolves worker_extension_cls by importing this module inside the spawned diffusion worker, before
the model and its cache backend are built. Importing it

* serialises writes to the worker's result MessageQueue, as the Qwen MagCache worker extension does
  (qwen_benchmark/backends/magcache_qwen_worker.py): in vLLM-Omni 0.26 two threads of the worker enqueue to
  the same shm ring without a writer lock, and a lost message makes the engine time out;
* installs the MagCache patch configured in FLUX_MAGCACHE_BRANCH_CONFIG.
"""
from __future__ import annotations

import threading

from .magcache_branch import install_from_env

_ENQUEUE_LOCK = threading.Lock()


def install_result_queue_lock() -> None:
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    original = MessageQueue.enqueue
    if getattr(original, "_flux_locked", False) or getattr(original, "_qwen_locked", False):
        return

    def enqueue(self, obj, timeout=None):
        with _ENQUEUE_LOCK:
            return original(self, obj, timeout)

    enqueue._flux_locked = True
    MessageQueue.enqueue = enqueue


install_result_queue_lock()
INSTALLED_SETTINGS = install_from_env()


class MagCacheBranchWorkerExtension:
    """Empty mixin; the imports above are the extension's whole effect."""
