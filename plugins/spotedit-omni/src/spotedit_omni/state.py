from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestState:
    branch: str = "cond"
    enabled: bool = False
    active: Any = None  # original image-stream indices; None means dense
    reuse: Any = None
    output_tokens: int = 0
    image_tokens: int = 0
    full_rope: Any = None
    sigma: float = 1.0
    cache: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    mask_epoch: int = 0

    def clear(self) -> None:
        self.cache.clear()
        self.active = self.reuse = self.full_rope = None
        self.enabled = False
        self.branch = "cond"
        self.mask_epoch = 0
        self.output_tokens = self.image_tokens = 0
        self.sigma = 1.0

    def cache_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for pair in self.cache.values() for t in pair)
