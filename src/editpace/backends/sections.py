"""What each config section declares next to the code that parses it, read by the toolkit's preflight and taxonomy.

A section is one top-level config key that one of our readers takes (``READERS``): a hook of the shared Diffusers
registry (``hooks.py``, read by the 2511 and 2.1 Diffusers backends), a vLLM-Omni section
(``vllm_omni_backend.sections()``) or a FLUX.3 hook (``flux3_hooks.HOOKS``,
``flux3_runtime.HOOKS``). It declares:

  fields   what its settings parser accepts: a set of names, or ``raw -> set`` when that depends on the section
           (a kind's own fields); None when another package validates it
  nested   sub-sections with a parser of their own: {name: fields}
  tags     its taxonomy rows (``Tag``): the category (steps, cache, guidance, token) or base tag (compile, weights,
           mode_cache) a config with this section gets, and when the section is switched off. A section that is
           present but switched off (a pass-through setting) counts as absent; () for a section without a tag
  models   (hooks) the models whose backend it is written for; a SectionSpec is implemented for its reader's models
  check    (hooks) optional: the pure part of the hook's setup, parsed without the pipeline, for a hook that parses
           its section only after the weights load (the hook's setup calls the same function)
  settings_env  (vLLM-Omni patches) the variable the patch exports for the worker: initialize refuses to inherit
           it, and a section in the config whose plan exports nothing is refused (it would run V0)

A hook declares these as class attributes next to ``key``; a vLLM-Omni section declares a ``SectionSpec``.
``check_declaration`` refuses a declaration preflight or taxonomy could not read, naming what to declare: it runs when
a hook registers (``register_hook``), when a SectionSpec is built and when the FLUX.3 hook tables are built.
``toolkit/validate.py`` and ``toolkit/taxonomy.py`` read the declarations, so a new section needs no edit there. The
helpers below build the taxonomy tests; they read a built config and never raise for odd values.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, Union

# The taxonomy's tags: the four categories, then the execution base tags in label order
# (toolkit/taxonomy.py). A declared tag must be one of these.
CATEGORIES = ("steps", "cache", "guidance", "token")
BASE_TAGS = ("compile", "int8", "fp8", "quant", "attention", "parallel", "mode_cache", "weights")
TAGS = CATEGORIES + BASE_TAGS

REGISTRY = "registry"  # backends/hooks.py, read by diffusers_backend.py (2511) and qwen21_backend.py (2.1)
OMNI = "vllm_omni"  # backends/vllm_omni_backend.py
FLUX3 = "flux3"  # backends/flux3_backend.py with flux3_hooks.py / flux3_runtime.py

MISSING = object()
FieldSpec = Union[frozenset, Callable[[dict[str, Any]], frozenset]]
Test = Callable[[dict[str, Any], Any], bool]  # (built config, taxonomy.Context) -> the row holds


# ------------------------------------------------------------------------------------------------ config readers
def get(config: dict[str, Any], path: str, default: Any = MISSING) -> Any:
    """The value at a dotted path, or ``default``."""
    node: Any = config
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def number(value: Any, default: float) -> float:
    """A config number; anything else (missing, null, a string) reads as ``default``."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def on(value: Any) -> bool:
    """Present and switched on: not missing, null, false or an empty list, and not an object with ``enabled: false``.
    An empty object is on: its parser fills in the defaults."""
    if value is MISSING or value is None or value is False or value == []:
        return False
    return not (isinstance(value, dict) and value.get("enabled", True) is False)


def is_number(value: Any, target: float) -> bool:
    """A config number (not a bool) equal to ``target``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == target


def never(raw: dict[str, Any]) -> bool:
    return False


def section(path: str, off: Callable[[dict[str, Any]], bool] = never) -> Test:
    """The section at ``path`` is on, and ``off`` (its pass-through setting) does not hold."""
    def test(config: dict[str, Any], ctx: Any) -> bool:
        raw = get(config, path)
        return on(raw) and not (isinstance(raw, dict) and off(raw))
    return test


def partial(path: str, field_name: str) -> Test:
    """A section whose [start, end) step ranges in ``field_name`` leave out some of the run's steps."""
    def test(config: dict[str, Any], ctx: Any) -> bool:
        raw = get(config, path)
        ranges = raw.get(field_name) if on(raw) and isinstance(raw, dict) else None
        if not isinstance(ranges, list):
            return False
        covered = {step for item in ranges
                   if isinstance(item, list) and len(item) == 2 and all(isinstance(edge, int) for edge in item)
                   for step in range(*item)}
        return len(covered & set(range(ctx.steps(config)))) < ctx.steps(config)
    return test


def settings_fields(cls: type) -> frozenset[str]:
    """The fields a settings class accepts: its ``FIELDS`` (what its parser checks) or its dataclass fields."""
    names = getattr(cls, "FIELDS", None)
    return frozenset(names) if names is not None else frozenset(item.name for item in dataclasses.fields(cls))


# ------------------------------------------------------------------------------------------------ declarations
@dataclass(frozen=True)
class Tag:
    """One taxonomy row of a section: ``tag`` when the section is on and ``off`` (a function of the section) does not
    hold, or, instead, when ``test`` (a function of the built config and the taxonomy context, for a rule that reads
    more than the section) holds. ``where`` says what the row looks at."""

    tag: str
    where: str
    off: Callable[[dict[str, Any]], bool] = never
    test: Test | None = None

    def __post_init__(self) -> None:
        if self.tag not in TAGS:
            raise ValueError(f"Tag({self.tag!r}, {self.where!r}): declare one of the tags {TAGS}")
        if self.test is not None and self.off is not never:
            raise ValueError(f"Tag({self.tag!r}, {self.where!r}) takes off= or test=, not both: off is a function of "
                             "the section, test one of the whole config that decides on its own")

    def test_for(self, key: str) -> Test:
        return self.test if self.test is not None else section(key, self.off)


@dataclass(frozen=True)
class SectionSpec:
    """A section that is not a hook (the vLLM-Omni ones): the same declarations a hook has
    as class attributes, plus ``settings_env`` for a vLLM-Omni patch."""

    key: str
    fields: FieldSpec | None
    tags: tuple[Tag, ...]
    nested: Mapping[str, FieldSpec] = field(default_factory=dict)
    settings_env: str | None = None

    def __post_init__(self) -> None:
        check_declaration(self)


class Section(Protocol):
    """A hook class or a SectionSpec."""

    key: str
    fields: FieldSpec | None
    tags: tuple[Tag, ...]
    nested: Mapping[str, FieldSpec]


HOW_TO_DECLARE = {
    "models": "models, the models whose backend it is written for (a frozenset of {models})",
    "fields": "fields, the settings fields its parser accepts (a frozenset of names, or a function of the section)",
    "tags": "tags, its taxonomy rows (a tuple of sections.Tag: category or base tag, and when it counts as switched "
            "off), () for none",
}


def _owner_name(owner: Any) -> str:
    if isinstance(owner, SectionSpec):
        return f"SectionSpec({owner.key!r})"
    return f"{getattr(owner, '__qualname__', type(owner).__name__)} ({getattr(owner, 'key', '?')})"


def _bad_fields(spec: Any, allow_none: bool) -> bool:
    if spec is None:
        return not allow_none
    if callable(spec):
        return False
    return not (isinstance(spec, (set, frozenset)) and all(isinstance(name, str) for name in spec))


def check_declaration(owner: Any, reader: str | None = None) -> None:
    """Refuse a declaration preflight or taxonomy could not read, with a message naming what to declare. ``owner`` is
    a hook class (``reader``: the reader whose models it must declare, REGISTRY or FLUX3) or a SectionSpec."""
    name = _owner_name(owner)
    key = getattr(owner, "key", None)
    if not isinstance(key, str) or not key:
        raise ValueError(f"{name} must declare key, the top-level config key it reads")
    required = ("models", "fields", "tags") if reader is not None else ("fields", "tags")
    missing = [item for item in required if not hasattr(owner, item)]
    known = sorted(READERS[reader].backends) if reader is not None else []
    if missing:
        raise ValueError(f"{name} must declare {', '.join(missing)} next to its key: "
                         + "; ".join(HOW_TO_DECLARE[item].format(models=known) for item in required))
    if _bad_fields(owner.fields, allow_none=isinstance(owner, SectionSpec)):
        raise ValueError(f"{name}: {HOW_TO_DECLARE['fields']}, got {owner.fields!r}")
    nested = getattr(owner, "nested", {})
    if not isinstance(nested, Mapping) or any(not isinstance(sub, str) or _bad_fields(spec, allow_none=False)
                                              for sub, spec in nested.items()):
        raise ValueError(f"{name}: nested maps a sub-section name to its fields (a frozenset or a function), "
                         f"got {nested!r}")
    if not isinstance(owner.tags, tuple) or not all(isinstance(tag, Tag) for tag in owner.tags):
        raise ValueError(f"{name}: {HOW_TO_DECLARE['tags']}, got {owner.tags!r}")
    if reader is not None:
        models = owner.models
        if not (isinstance(models, frozenset) and models and set(models) <= set(known)):
            raise ValueError(f"{name}: {HOW_TO_DECLARE['models'].format(models=known)}, got {models!r}")
    env = getattr(owner, "settings_env", None)
    if env is not None and not (isinstance(env, str) and env):
        raise ValueError(f"{name}: settings_env is the name of the variable the patch exports, got {env!r}")


def accepted_fields(spec: FieldSpec, raw: dict[str, Any]) -> frozenset[str]:
    return frozenset(spec(raw) if callable(spec) else spec)


# ------------------------------------------------------------------------------------------------ readers
def _registry_sections() -> dict[str, Section]:
    from .hooks import _load_method_files, registered_hooks

    _load_method_files()  # method files import the modules that register their hooks
    return dict(registered_hooks())


def _omni_sections() -> dict[str, Section]:
    from . import vllm_omni_backend

    return {spec.key: spec for spec in vllm_omni_backend.sections()}


def _flux3_sections() -> dict[str, Section]:
    from . import flux3_hooks, flux3_runtime

    return {**flux3_hooks.HOOKS, **flux3_runtime.HOOKS}


@dataclass(frozen=True)
class Reader:
    """Code that reads a config's top-level sections: the backend of each model that reads them, and the sections
    (key -> declaration). A section is implemented for the models it declares (a hook's ``models``), or for every
    model of its reader."""

    backends: Mapping[str, str]  # model -> its backend that reads these sections
    load: Callable[[], dict[str, Section]]


READERS: dict[str, Reader] = {
    REGISTRY: Reader({"qwen": "diffusers", "qwen21": "diffusers_qwen21"}, _registry_sections),
    OMNI: Reader({"qwen": "vllm_omni"}, _omni_sections),
    FLUX3: Reader({"flux3": "diffusers_flux3"}, _flux3_sections),
}


def sections(reader: str) -> dict[str, Section]:
    """Key -> declaration of every section ``reader`` takes ({} for a reader not in READERS)."""
    return READERS[reader].load() if reader in READERS else {}


def models_of(reader: str, spec: Section) -> frozenset[str]:
    """The models a section of ``reader`` is implemented for."""
    return frozenset(getattr(spec, "models", None) or READERS[reader].backends)


def all_sections() -> list[Section]:
    """Every declaration of every reader (a key two readers take appears once per reader)."""
    return [spec for reader in READERS for spec in sections(reader).values()]
