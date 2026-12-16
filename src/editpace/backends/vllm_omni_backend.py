"""Qwen-Image-Edit-2511 on vLLM-Omni 0.26: the config checks that need no GPU.

``plan_omni`` derives what a run would load from the config alone and refuses a layout vLLM-Omni would run wrongly.
The settings sections our own vLLM-Omni patches read are declared in ``sections()``; there are none yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .sections import SectionSpec

CHECK = "omni_check"  # exception attribute: the name of the plan check that raised (the preflight's "where")

# Caches that keep their per-branch state right when each CFG-parallel rank computes one guidance branch. TeaCache picks
# its state by CFG rank. cache-dit tells the branches apart by the parity of the transformer calls in one process, so on
# a CFG-parallel rank, which calls the transformer once per step, it splits that rank's one branch into two states and
# counts half the steps. The other caches were not checked.
CFG_PARALLEL_CACHES = ("tea_cache",)


def sections() -> tuple[SectionSpec, ...]:
    """The top-level config sections this backend reads besides its base config's keys."""
    return ()


def parallel_world_size(backend_kwargs: dict[str, Any]) -> int:
    """GPUs one request spans: CFG-parallel ranks times sequence-parallel ranks."""
    parallel = backend_kwargs.get("parallel_config") or {}
    size = 1
    for key in ("cfg_parallel_size", "ulysses_degree", "ring_degree"):
        size *= int(parallel.get(key, 1))
    return size


def check_cache_with_cfg_parallel(backend_kwargs: dict[str, Any]) -> None:
    """Refuse a cache whose per-branch state assumes both guidance branches run in one process together with CFG
    parallel, where each rank computes one branch."""
    cache_backend = backend_kwargs.get("cache_backend")
    cfg_parallel_size = int((backend_kwargs.get("parallel_config") or {}).get("cfg_parallel_size", 1))
    if cfg_parallel_size > 1 and cache_backend not in (None, "none", *CFG_PARALLEL_CACHES):
        raise ValueError(
            f"backend_kwargs.cache_backend={cache_backend!r} cannot be combined with "
            f"parallel_config.cfg_parallel_size={cfg_parallel_size}: its per-branch cache state assumes both "
            "guidance branches in one process (cond and uncond calls alternating), but with CFG parallel each "
            f"rank computes one branch; caches allowed with CFG parallel: {list(CFG_PARALLEL_CACHES)}")


class _Check:
    """Names the check that raises inside it in the exception's ``omni_check`` attribute (the innermost name wins)."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, exc: BaseException | None, traceback: Any) -> bool:
        if isinstance(exc, Exception) and not hasattr(exc, CHECK):
            setattr(exc, CHECK, self.name)
        return False


@dataclass(frozen=True)
class OmniPlan:
    world_size: int  # the GPUs one request spans


def plan_omni(config: dict[str, Any]) -> OmniPlan:
    """What a run would load; ValueError at the first thing it refuses."""
    kwargs = config["backend_kwargs"]
    with _Check("parallel world size"):
        world_size = parallel_world_size(kwargs)
    with _Check("gpu layout"):
        if kwargs.get("num_gpus") != world_size:
            raise ValueError("backend_kwargs.num_gpus must equal the parallel world size "
                             f"(cfg_parallel_size x ulysses_degree x ring_degree = {world_size})")
    with _Check("check_cache_with_cfg_parallel"):
        check_cache_with_cfg_parallel(kwargs)
    return OmniPlan(world_size)
