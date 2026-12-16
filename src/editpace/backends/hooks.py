"""Hook registry for the Diffusers backend.

A hook owns one top-level config key. Modules register their hook with
``@register_hook``; the backend installs every hook whose key is in the
config, in (stage, order) order: ``prepare`` hooks run before the pipeline
moves to the GPU (scheduler, LoRA), ``install`` hooks after it (controllers
that wrap the transformer). Hooks that share a ``group`` exclude each other:
every controller that replaces the transformer forward is in ``FORWARD``. A new
method therefore adds its hook next to its controller instead of another
``if key in config`` block in the backend.

Every hook declares, next to its key (``sections.py`` says what each means):
``models``, the models whose pipeline it is written for (both backends read
this one registry, and each refuses a hook of the other model before the
weights load); ``fields``, what its settings parser accepts; ``tags``, its
taxonomy category and when it counts as switched off; optionally ``nested``
and ``check``. ``register_hook`` refuses a hook whose declarations are missing
or malformed (``sections.check_declaration``), naming what to declare. The
toolkit's preflight and taxonomy read these declarations.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from ..toolkit.paths import resolve_file
from .sections import REGISTRY, FieldSpec, Tag, check_declaration

FORWARD = "forward"  # controllers that wrap or replace transformer.forward
QWEN = frozenset({"qwen"})  # Qwen-Image-Edit-2511 (diffusers_backend.py)
QWEN21 = frozenset({"qwen21"})  # Qwen-Image-2.1 (qwen21_backend.py)
BOTH = QWEN | QWEN21
FLUX3 = frozenset({"flux3"})  # FLUX.3's hooks (flux3_hooks.HOOKS, flux3_runtime.HOOKS), never in this registry


class DiffusersHook:
    key: ClassVar[str]
    models: ClassVar[frozenset[str]]  # declared by every registered hook (see the module docstring)
    fields: ClassVar[FieldSpec]
    tags: ClassVar[tuple[Tag, ...]]
    nested: ClassVar[Mapping[str, FieldSpec]] = {}
    check: ClassVar[Callable[[dict[str, Any]], Any] | None] = None  # pure part of setup, for preflight
    stage: ClassVar[str] = "install"
    order: ClassVar[int] = 100
    group: ClassVar[str | None] = None

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def setup(self, pipeline: Any) -> None:
        raise NotImplementedError

    def describe(self) -> Any:
        """Value reported under ``key`` by ``initialize()``."""
        return self.config.get(self.key)

    def reset(self) -> None:
        """Called before every sample."""

    def sample_metrics(self, request: Any) -> dict[str, Any] | None:
        """Top-level entries merged into the sample's backend metrics."""
        return None


_HOOKS: dict[str, type[DiffusersHook]] = {}


def register_hook(cls: type[DiffusersHook]) -> type[DiffusersHook]:
    if cls.stage not in ("prepare", "install"):
        raise ValueError(f"{cls.key}: stage must be 'prepare' or 'install'")
    check_declaration(cls, REGISTRY)  # models, fields, tags: what preflight, taxonomy and hooks_for read
    existing = _HOOKS.get(cls.key)
    if existing is not None and existing.__qualname__ != cls.__qualname__:
        raise ValueError(f"Hook key {cls.key!r} is already registered by {existing.__qualname__}")
    _HOOKS[cls.key] = cls
    return cls


def unregister_hook(key: str) -> None:
    _HOOKS.pop(key, None)


def registered_hooks() -> dict[str, type[DiffusersHook]]:
    return dict(_HOOKS)


def _load_method_files() -> None:
    """Method files import the modules that define their hooks, so loading them registers every hook."""
    from ..toolkit.method import all_methods

    all_methods()


def hooks_for(config: dict[str, Any], model: str | None = None) -> list[DiffusersHook]:
    """The config's hooks, constructed in setup order. A backend passes its ``model``: a hook written for another
    model is refused here, before any weights load. That check comes last, after the exclusivity rules and the
    constructors (which parse settings only), so a config they refuse is refused with the same message as before."""
    _load_method_files()
    active = [cls for key, cls in _HOOKS.items() if key in config]
    for i, first in enumerate(active):
        for second in active[i + 1:]:
            if first.group is not None and first.group == second.group:
                raise ValueError(f"{first.key} and {second.key} cannot be combined")
    hooks = [cls(config) for cls in sorted(active, key=lambda c: (c.stage != "prepare", c.order))]
    if model is not None:
        for cls in active:
            if model not in cls.models:
                raise ValueError(f"{cls.key} is implemented for {sorted(cls.models)}, not {model}")
    return hooks


@register_hook
class SchedulerOverridesHook(DiffusersHook):
    """Step-distilled LoRAs are trained against a fixed scheduler (e.g. shift=3)."""

    key = "scheduler_overrides"
    models = BOTH  # a generic scheduler swap (the 2.1 flow_solver hook refuses to combine with it)
    tags = (Tag("steps", "scheduler_overrides (another sigma schedule; {} overrides nothing)", off=lambda s: not s),)
    stage = "prepare"
    order = 10

    @staticmethod
    def fields(raw: dict[str, Any]) -> frozenset[str]:
        """Merged into FlowMatchEulerDiscreteScheduler's config; diffusers ignores other keys."""
        from diffusers import FlowMatchEulerDiscreteScheduler

        return frozenset(name for name in inspect.signature(FlowMatchEulerDiscreteScheduler.__init__).parameters
                         if name != "self")

    def setup(self, pipeline: Any) -> None:
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            {**pipeline.scheduler.config, **self.config[self.key]}
        )


@register_hook
class LoraHook(DiffusersHook):
    """Fused into the base weights so the timed forward carries no adapter overhead."""

    key = "lora"
    models = BOTH  # a generic LoRA fuse
    fields = frozenset({"path", "scale"})  # setup reads these two and nothing else
    tags = (Tag("weights", "lora (other weights: a distilled LoRA)"),)
    stage = "prepare"
    order = 20

    def setup(self, pipeline: Any) -> None:
        lora = self.config[self.key]
        if not lora:
            return
        pipeline.load_lora_weights(resolve_file(lora["path"]), adapter_name="distill")
        pipeline.fuse_lora(lora_scale=float(lora.get("scale", 1.0)))
        pipeline.unload_lora_weights()

    def describe(self) -> Any:
        return self.config.get(self.key) or None
