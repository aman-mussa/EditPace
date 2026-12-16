from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..contracts import BackendOutput, InferenceRequest


class InferenceBackend(ABC):
    name: str

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def initialize(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def generate(self, request: InferenceRequest) -> BackendOutput:
        pass

    def check_resumed(self, records: list[dict[str, Any]]) -> None:
        """Called after ``initialize`` with the samples a resumed run keeps; raise for any it would not reproduce."""

    @abstractmethod
    def close(self) -> None:
        pass
