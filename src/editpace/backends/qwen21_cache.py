"""diffusers 0.43's generic step caches on Qwen-Image-2.1 (config key ``q21_cache``).

2.1's prefix KV cache makes step 0 unlike every later step: step 0 ("extract") runs text, reference and target
tokens through the 32 blocks and stores the text and reference K/V; later steps ("cached") run only the target
tokens and read that K/V. The blocks' outputs therefore have a longer sequence at step 0, and a cache that compares
or extrapolates them across steps must not mix the two. The K/V is written only at step 0, so a block skipped at a
later step loses nothing from the prefix.

* ``first_block`` (FirstBlockCache, ``diffusers.hooks.first_block_cache``): block 0 always runs; when its residual
  changed by at most ``threshold`` (mean absolute difference over the mean absolute value, against the last step
  that ran in full), blocks 1-31 are skipped and their cached residual is added. diffusers 0.43 does not register
  2.1's block, which returns one tensor; it is registered here. The cache state is cleared after the step-0
  forward, so the first comparison is between steps 1 and 2 and step 1 always runs in full.
* ``taylorseer_lite`` (TaylorSeer, ``diffusers.hooks.taylorseer_cache`` with ``use_lite_mode``): the steps below
  ``warmup`` and every ``interval``-th step after it run in full; on the other steps all 32 blocks are skipped and
  the output projection is forecast by a Taylor expansion (``order``) in the step index. diffusers 0.43 restarts the
  expansion when the feature shape changes, which it does for 2.1 after step 0.

Each sample records how many steps ran all 32 blocks (calls of the last block's MLP).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .hooks import FORWARD, QWEN21, DiffusersHook, register_hook
from .sections import Tag, is_number

KINDS = ("first_block", "taylorseer_lite")
_FIELDS = {"first_block": {"kind", "threshold"}, "taylorseer_lite": {"kind", "interval", "warmup", "order"}}


def taylorseer_full_steps(steps: int, interval: int, warmup: int) -> list[int]:
    """Steps TaylorSeer computes in full (``TaylorSeerCacheHook._measure_should_compute`` in diffusers 0.43)."""
    return [s for s in range(steps) if s < warmup or (s - warmup - 1) % interval == 0]


def _number(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"q21_cache.{key} must be a number >= 0")
    return float(value)


def _integer(raw: dict[str, Any], key: str, default: int, minimum: int) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"q21_cache.{key} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Qwen21CacheSettings:
    kind: str
    threshold: float | None = None
    interval: int | None = None
    warmup: int = 3
    order: int = 1

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "Qwen21CacheSettings":
        if not isinstance(raw, dict) or raw.get("kind") not in KINDS:
            raise ValueError(f"q21_cache.kind must be one of {KINDS}")
        kind = raw["kind"]
        unknown = sorted(set(raw) - _FIELDS[kind])
        if unknown:
            raise ValueError(f"Unsupported q21_cache keys for {kind}: {unknown}")
        if kind == "first_block":
            return cls(kind=kind, threshold=_number(raw, "threshold"))
        return cls(kind=kind, interval=_integer(raw, "interval", 0, 1), warmup=_integer(raw, "warmup", 3, 2),
                   order=_integer(raw, "order", 1, 1))

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "first_block":
            return {"kind": self.kind, "threshold": self.threshold}
        return {"kind": self.kind, "interval": self.interval, "warmup": self.warmup, "order": self.order}


def _register_block() -> None:
    """FirstBlockCache reads per-block metadata; 2.1's block takes ``hidden_states`` and returns one tensor."""
    from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

    TransformerBlockRegistry.register(model_class=QwenImage21TransformerBlock,
                                      metadata=TransformerBlockMetadata(return_hidden_states_index=0))


def _diffusers_config(settings: Qwen21CacheSettings) -> Any:
    import torch
    from diffusers import FirstBlockCacheConfig, TaylorSeerCacheConfig

    if settings.kind == "first_block":
        return FirstBlockCacheConfig(threshold=settings.threshold)
    return TaylorSeerCacheConfig(cache_interval=settings.interval, disable_cache_before_step=settings.warmup,
                                 max_order=settings.order, taylor_factors_dtype=torch.float32, use_lite_mode=True)


def _computes_every_step(raw: dict[str, Any]) -> bool:
    """FirstBlockCache with threshold 0, or TaylorSeer with interval 1 (taylorseer_full_steps gives every step)."""
    return ((raw.get("kind") == "first_block" and is_number(raw.get("threshold"), 0))
            or (raw.get("kind") == "taylorseer_lite" and is_number(raw.get("interval"), 1)))


@register_hook
class Qwen21CacheHook(DiffusersHook):
    key = "q21_cache"
    models = QWEN21
    tags = (Tag("cache", "q21_cache (FirstBlockCache with threshold > 0, TaylorSeer with interval > 1)",
                off=_computes_every_step),)
    order = 50
    group = FORWARD

    @staticmethod
    def fields(raw: dict[str, Any]) -> frozenset[str]:
        """The kind's fields; any kind's for a missing or unknown kind (the parser refuses it)."""
        kind = raw.get("kind")
        return frozenset(_FIELDS[kind] if isinstance(kind, str) and kind in _FIELDS else set().union(*_FIELDS.values()))

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.settings = Qwen21CacheSettings.from_config(config[self.key])
        self.full_steps = 0
        self._transformer: Any = None

    def setup(self, pipeline: Any) -> None:
        transformer = pipeline.transformer
        if self.settings.kind == "first_block":
            _register_block()
        transformer.enable_cache(_diffusers_config(self.settings))
        if self.settings.kind == "first_block":
            original = transformer.forward

            def forward(*args: Any, **kwargs: Any) -> Any:
                output = original(*args, **kwargs)
                if kwargs.get("kv_cache_mode") == "extract":  # step-0 residuals cover prefix + target tokens
                    transformer._reset_stateful_cache()
                return output

            transformer.forward = forward

        def count(*_: Any) -> None:
            self.full_steps += 1

        transformer.transformer_blocks[-1].img_mlp.register_forward_hook(count)
        self._transformer = transformer

    def reset(self) -> None:
        self.full_steps = 0
        if self._transformer is not None:
            self._transformer._reset_stateful_cache()

    def describe(self) -> Any:
        return self.settings.to_dict()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        return {self.key: {"full_steps": self.full_steps}}
