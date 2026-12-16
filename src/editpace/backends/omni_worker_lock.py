"""Result-queue writer lock shared by the vLLM-Omni diffusion-worker extensions.

vLLM-Omni takes one worker_extension_cls, so every extension module this package
offers must install the lock itself, at import. In vLLM-Omni 0.26 the worker's main
thread enqueues COMPUTE_DONE while its DiffusionAsyncOutput thread enqueues
OUTPUT_READY for the same request; vLLM's shm MessageQueue has no writer lock, so
concurrent writers can claim the same ring slot and one message is lost. A lost
OUTPUT_READY makes the engine wait 30 s and raise an empty TimeoutError ("Dummy run
failed: " at startup).
"""
from __future__ import annotations

import threading

_ENQUEUE_LOCK = threading.Lock()


def install_result_queue_lock() -> None:
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    original = MessageQueue.enqueue
    if getattr(original, "_qwen_locked", False):
        return

    def enqueue(self, obj, timeout=None):
        # One lock per process: a worker writes to a single result queue, and the
        # readers live in other processes, so holding it while the ring is full
        # cannot deadlock.
        with _ENQUEUE_LOCK:
            return original(self, obj, timeout)

    enqueue._qwen_locked = True
    MessageQueue.enqueue = enqueue
