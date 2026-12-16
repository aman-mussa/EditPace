"""Inference backends and the config sections they read."""
from .base import InferenceBackend
from .factory import create_backend

__all__ = ["InferenceBackend", "create_backend"]
