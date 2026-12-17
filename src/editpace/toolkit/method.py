"""Method model of the acceleration toolkit.

One acceleration method = one class in ``editpace/methods/``. The class
carries its description (paper, axis, cost factors, formula, diagram)
and the variants it can run; ``apply`` turns a base config
into the method's config. ``@register`` makes it visible to every toolkit
command, so adding a method never requires editing another file.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import pkgutil
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..common import load_json
from .models import DEFAULT_MODEL, MODELS, get_model

# The cost factors, t ≈ N × B × L × (T d² + T² d) × P ÷ G: N steps, B branches (positive and
# negative), L layers, T tokens, P precision, G GPUs. A method lists the ones it reduces.
FACTORS = frozenset("NBLTPG")
AXES = frozenset({"model", "runtime", "eval", "base"})
_CJK = re.compile(r"[\u4e00-\u9fff]")


@dataclass(frozen=True)
class Variant:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    base: str | None = None  # "<method>:<variant>" this variant is stacked on
    representative: bool = False  # the one variant a bare method name runs


class Method:
    name: ClassVar[str]
    title: ClassVar[str]
    paper: ClassVar[str]
    arxiv: ClassVar[str | None] = None
    axis: ClassVar[str]
    factors: ClassVar[tuple[str, ...]] = ()
    formula: ClassVar[str] = ""
    formula_notes: ClassVar[str] = ""
    diagram: ClassVar[dict[str, Any]] = {}
    backend: ClassVar[str]
    model: ClassVar[str] = DEFAULT_MODEL  # which model profile (toolkit.models) the method runs on
    run_args: ClassVar[tuple[str, ...]] = ()  # extra run_benchmark arguments, e.g. compile every image shape first
    variants: ClassVar[tuple[Variant, ...]] = ()

    def apply(self, config: dict[str, Any], **params: Any) -> dict[str, Any]:
        raise NotImplementedError

    def variant(self, name: str) -> Variant:
        for variant in self.variants:
            if variant.name == name:
                return variant
        raise KeyError(f"{self.name} has no variant {name!r}")

    @property
    def representative(self) -> Variant:
        return next(v for v in self.variants if v.representative)


_REGISTRY: dict[str, Method] = {}


def _check(cls: type[Method]) -> None:
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls.__name__} has no name")
    if name in _REGISTRY:
        raise ValueError(f"Method {name!r} is already registered")
    if getattr(cls, "axis", None) not in AXES:
        raise ValueError(f"{name}: axis must be one of {sorted(AXES)}")
    if cls.model not in MODELS:
        raise ValueError(f"{name}: model must be one of {sorted(MODELS)}")
    templates = MODELS[cls.model].templates
    if getattr(cls, "backend", None) not in templates:
        raise ValueError(f"{name}: backend must be one of {sorted(templates)}")
    unknown = set(cls.factors) - FACTORS
    if unknown:
        raise ValueError(f"{name}: unknown cost factors {sorted(unknown)}")
    if _CJK.search(cls.formula):
        raise ValueError(f"{name}: formula must not contain CJK text (MathJax SVG cannot render it)")
    names = [v.name for v in cls.variants]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{name}: variants must be non-empty with unique names")
    if sum(v.representative for v in cls.variants) != 1:
        raise ValueError(f"{name}: exactly one variant must be representative")


def register(cls: type[Method]) -> type[Method]:
    """Class decorator: check the method's declaration and add one instance to the registry."""
    _check(cls)
    _REGISTRY[cls.name] = cls()
    return cls


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def _load_method_modules() -> None:
    from .. import methods

    for module in pkgutil.iter_modules(methods.__path__):
        importlib.import_module(f"{methods.__name__}.{module.name}")


def all_methods(model: str | None = None) -> dict[str, Method]:
    """Registered methods by name; only those of ``model`` when given."""
    _load_method_modules()
    return {name: method for name, method in sorted(_REGISTRY.items()) if model is None or method.model == model}


def run_args_for(method_name: str) -> tuple[str, ...]:
    """The method's extra run_benchmark arguments (none for a method that is not registered)."""
    method = _REGISTRY.get(method_name)
    return tuple(method.run_args) if method is not None else ()


def get_variant(ref: str) -> tuple[Method, Variant]:
    """``method[:variant]``: the method and its variant, or its representative when the ref names none."""
    method_name, _, variant_name = ref.partition(":")
    methods = all_methods()
    if method_name not in methods:
        raise KeyError(f"Unknown method {method_name!r}")
    method = methods[method_name]
    return method, method.variant(variant_name) if variant_name else method.representative


def build_config(method: Method, variant: Variant, _chain: tuple[str, ...] = ()) -> dict[str, Any]:
    """The config a variant runs: its base variant's built config (or the model's base config for its backend) with
    the method's ``apply`` of the variant's params, then the toolkit's names; checked by the config contract."""
    ref = f"{method.name}:{variant.name}"
    if ref in _chain:
        raise ValueError(f"Circular base chain: {' -> '.join(_chain + (ref,))}")
    profile = get_model(method.model)
    if variant.base:
        base_method, base_variant = get_variant(variant.base)
        if base_method.model != method.model:
            raise ValueError(f"{ref} ({method.model}) cannot be stacked on {variant.base} ({base_method.model})")
        config = build_config(base_method, base_variant, _chain + (ref,))
        for key in ("config_id", "toolkit"):
            config.pop(key, None)
    else:
        config = load_json(profile.templates[method.backend])
    config = method.apply(copy.deepcopy(config), **copy.deepcopy(variant.params))
    config["config_id"] = f"{method.name}-{variant.name}"
    config["toolkit"] = {"method": method.name, "variant": variant.name, "base": variant.base,
                         "params": variant.params}
    profile.validate(config)
    return config


def config_hash(config: dict[str, Any]) -> str:
    """sha256 of the config without ``config_id``: the identity of a run."""
    body = {key: value for key, value in config.items() if key != "config_id"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class ConfigMethod(Method):
    """Method whose variants are patches on the model's base config."""

    def apply(self, config: dict[str, Any], **params: Any) -> dict[str, Any]:
        return deep_merge(config, params)
