"""Stacked variants from named parts: a new stack of three or four categories without a copied section.

    from ..toolkit.stack import stack

    variants = (stack("s16_first8_tea010", steps=16, guidance=0.5, cache="teacache:t010", representative=True),
                stack("s16_first8_taylorseer_rr_s10", steps=16, guidance=0.5, cache="taylorseer:default",
                      token="stack_omni:s16_first8_rr_s10"))

``stack`` returns an ordinary ``Variant(name, params, base=...)``: build_config, config_hash, check and the run
directories see no difference from a hand-written one. A stack() call and a hand-written Variant with the same base and
params are the same config with the same hash; tests/test_stack.py
rebuilds registered variants this way.

The parts; a stack needs ``steps`` or ``base`` and at least one change on that base:

  steps     the step count N. Without ``base`` the stack runs on the model/backend's step-curve point (CURVES): on
            qwen/vllm_omni ``steps_omni_stack:s{N}_c1_int8``, one GPU with regional compilation and INT8. With ``base``,
            a count other than the base's goes into the variant's own sampling_params.
  base      a registered "method:variant" to run on instead. Its execution (compilation, quantization, attention kernel,
            GPUs) is the stack's: no part carries an execution key.
  sampler   steps-category sections besides the count (flow_solver_omni, real_sampler), copied from a variant
  guidance  the steps whose negative branch is computed, as a function of N: a fraction f in (0, 1), the first
            floor(f * N) steps (0.5: [[0, 8]] at 16 steps, [[0, 20]] at 40), or a callable N -> [[start, end), ...].
            Never a list of steps: uncond_ranges count steps of the stack's own grid, and ranges copied from a variant
            with another step count run without an error until the backend checks them on the GPU.
  cache     copied from a variant: exactly its cache keys
  token     copied from a variant: its token sections (ref_reuse_omni, ...)

A copied part is "method:variant": every key of the part's category whose value in that variant's built config differs
from its model's base config, and nothing else (cache="category_omni:cachedit_s16" copies the cache-dit keys, not the 16
steps). Or a dict, for a setting no registered variant has yet; every key in it must be of the part's category. Which
keys a category has comes from each section's declared tags (backends/sections.py), so a new section needs no change
here. Only vLLM-Omni's own cache keys in backend_kwargs, which no module of ours parses, are listed (NATIVE).

stack() raises ValueError when the method module is imported, for: two parts that set the same key; a part key the base
already sets (stack on a base without it); a key of another category, an execution key or the step count in a dict part;
a ref of another model or backend, or one without keys of that part; a frozen base or part ref (taxonomy.frozen_reason:
a frozen model, or other weights, such as a distilled LoRA; a cache or token setting of one may come as a dict, which
puts it on the base's weights; a sampler may not, its steps settings are the schedule of those weights); a step count
without a registered curve point (the message names the registered ones); guidance that is not a finite fraction or a
callable, or ranges that leave the grid or truncate nothing; a copied part written for another step count (MagCache's
cache_config.num_inference_steps); a new step count on a base whose own settings count its old grid (its guidance
ranges, its MagCache grid). What the backend refuses (two methods that cannot run together) is the preflight's:
``editpace compose`` and ``check`` show it before any GPU time.

stack() checks only ``num_inference_steps`` for the grid a part was written for. Any other setting that indexes steps
(a refresh step, a fixed schedule) is checked by its section's own parser in the preflight, for lying inside the new
grid only (step 21 of 40 is not step 21 of 30).

A method registers when its class body has run, so a stack() call copies only from methods registered by then (another
module is imported on demand; the method's own variants, or two modules that copy from each other, are not).
``registered_twins`` names the registered variants that run exactly a given config: a second spelling of the same
computation gets its own hash and would run again.
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from typing import Any, Union

from ..backends.sections import CATEGORIES, MISSING, READERS, get, models_of, sections
from ..common import load_json
from .method import ConfigMethod, Method, Variant, all_methods, build_config, deep_merge, get_variant
from .models import DEFAULT_MODEL, MODELS
from .taxonomy import frozen_reason, tags
from .validate import EDITPACE_KEYS

Part = Union[str, dict, None]
Guidance = Union[float, Fraction, Callable[[int], Any], None]

# (model, backend) -> its step curve, "<method>:<variant>" with {steps}: the points a stack runs on without base=
CURVES: dict[tuple[str, str], str] = {
    ("qwen", "vllm_omni"): "steps_omni_stack:s{steps}_c1_int8",  # one GPU, regional compilation + INT8
    ("qwen", "diffusers"): "uniform_steps:s{steps}",
    ("qwen21", "diffusers_qwen21"): "q21_steps:s{steps}",
    ("flux3", "diffusers_flux3"): "f3_steps:s{steps}",
}
DEFAULT_BACKEND = {"qwen": "vllm_omni"}  # a model with one backend needs no entry
# (model, backend) -> (section, field) the guidance part writes: the [start, end) steps whose negative branch runs.
# 2.1 has no guidance branch to truncate.
GUIDANCE: dict[tuple[str, str], tuple[str, str]] = {
    ("qwen", "vllm_omni"): ("guidance_omni", "uncond_ranges"),
    ("qwen", "diffusers"): ("cfg_schedule", "uncond_ranges"),
    ("flux3", "diffusers_flux3"): ("guidance_schedule", "guided_ranges"),
}
# backend -> its own settings that no module of ours parses (so no section declares them) -> their categories
NATIVE: dict[str, dict[str, frozenset[str]]] = {
    "vllm_omni": {"backend_kwargs.cache_backend": frozenset({"cache"}),
                  "backend_kwargs.cache_config": frozenset({"cache"}),
                  "backend_kwargs.enable_cache_dit_summary": frozenset({"cache"})},
}
COPIED = {"sampler": "steps", "cache": "cache", "token": "token"}  # copied part -> the category whose keys it takes
STEPS_KEY = "sampling_params.num_inference_steps"


# ------------------------------------------------------------------------------------------------ keys
def _reader(model: str, backend: str) -> str | None:
    return next((name for name, reader in READERS.items() if reader.backends.get(model) == backend), None)


def part_keys(model: str, backend: str) -> dict[str, frozenset[str]]:
    """Dotted key -> its categories, for every key a part may set on model/backend: each section with a category tag
    that is implemented for the model (backends/sections.py), and the backend's NATIVE keys. A section declared with two
    categories may go in either part."""
    reader = _reader(model, backend)
    if reader is None:
        covered = sorted(f"{m}/{b}" for name, r in READERS.items() for m, b in r.backends.items())
        raise ValueError(f"stack() covers the backends whose sections are declared ({', '.join(covered)}), not "
                         f"{model}/{backend}")
    keys = {key: frozenset(tag.tag for tag in spec.tags if tag.tag in CATEGORIES)
            for key, spec in sections(reader).items() if model in models_of(reader, spec)}
    keys = {key: categories for key, categories in keys.items() if categories}
    keys.update(NATIVE.get(backend, {}))
    return keys


@lru_cache(maxsize=None)
def _template(path: str) -> dict[str, Any]:
    return load_json(path)


def _base_config(model: str, backend: str) -> dict[str, Any]:
    return _template(str(MODELS[model].templates[backend]))


def _put(patch: dict[str, Any], key: str, value: Any) -> None:
    *parents, last = key.split(".")
    node = patch
    for parent in parents:
        node = node.setdefault(parent, {})
    node[last] = value


def _short(value: Any, limit: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


# ------------------------------------------------------------------------------------------------ refs
def _resolve(ref: Any, what: str) -> tuple[Method, Variant, dict[str, Any]]:
    """A registered variant named as method:variant, and its built config."""
    if not isinstance(ref, str) or not all(ref.partition(":")[::2]) or ":" not in ref:
        raise ValueError(f"{what} {ref!r}: name a registered variant as 'method:variant'")
    try:
        method, variant = get_variant(ref)
    except KeyError as exc:
        hint = ""
        if ref.partition(":")[0] not in all_methods():
            hint = ("; a method registers when its class body has run: copy from a method registered before this "
                    "one (another module is imported on demand, this method's own variants are not), or write the "
                    "part as a dict")
        raise ValueError(f"{what} {ref!r}: {exc.args[0]}{hint}") from None
    return method, variant, build_config(method, variant)


def _extract(config: dict[str, Any], model: str, backend: str, category: str,
             keys: dict[str, frozenset[str]]) -> dict[str, Any]:
    """The keys of ``category`` whose value in ``config`` differs from the model's base config, as a patch."""
    template = _base_config(model, backend)
    patch: dict[str, Any] = {}
    for key, categories in sorted(keys.items()):
        if category in categories:
            value = get(config, key)
            if value is not MISSING and value != get(template, key):
                _put(patch, key, copy.deepcopy(value))
    return patch


def copy_part(ref: str, part: str) -> dict[str, Any]:
    """The patch the copied part ``part`` (sampler, cache or token) takes from the registered variant ``ref``: what
    stack() merges for ``<part>=ref``. ValueError when ``ref`` sets no key of that part. A frozen ``ref`` is read too
    (stack() refuses it; its cache or token patch may go into stack() as a dict)."""
    if part not in COPIED:
        raise ValueError(f"part {part!r}: choose from {sorted(COPIED)}")
    method, _, config = _resolve(ref, part)
    return _copied(ref, part, config, method.model, part_keys(method.model, config["backend"]))


def _copied(ref: str, part: str, config: dict[str, Any], model: str, keys: dict[str, frozenset[str]]) -> dict[str, Any]:
    patch = _extract(config, model, config["backend"], COPIED[part], keys)
    if not patch:
        listed = sorted(key for key, categories in keys.items() if COPIED[part] in categories)
        raise ValueError(f"{part} {ref!r} sets no {COPIED[part]} key; the {COPIED[part]} keys on "
                         f"{model}/{config['backend']} are {listed}")
    return patch


def _paths(patch: dict[str, Any], keys: dict[str, frozenset[str]], what: str, category: str) -> list[str]:
    """The part keys a patch sets; ValueError for any other key (the step count, an execution key, a typo)."""
    found: list[str] = []
    allowed = sorted(key for key, categories in keys.items() if category in categories)

    def walk(node: dict[str, Any], prefix: str) -> None:
        for name, value in node.items():
            path = f"{prefix}{name}"
            if path in keys:
                found.append(path)
            elif isinstance(value, dict) and value and any(key.startswith(f"{path}.") for key in keys):
                walk(value, f"{path}.")
            else:
                raise ValueError(f"{what} part sets {path}, which is not a {category} key here: a part sets only "
                                 f"{allowed} (the step count is steps=, execution comes from base=)")
    walk(patch, "")
    return found


def _step_counts(node: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Every num_inference_steps inside a part (MagCache writes its grid into cache_config)."""
    if not isinstance(node, dict):
        return []
    found = []
    for name, value in node.items():
        path = f"{prefix}{name}"
        if name == "num_inference_steps":
            found.append((path, value))
        found.extend(_step_counts(value, f"{path}."))
    return found


def _part(part: str, value: Part, model: str, backend: str, keys: dict[str, frozenset[str]],
          steps: int) -> dict[str, Any]:
    category = COPIED[part]
    if isinstance(value, str):
        ref_method, _, config = _resolve(value, part)
        if (ref_method.model, config["backend"]) != (model, backend):
            raise ValueError(f"{part} {value!r} runs on {ref_method.model}/{config['backend']}, the stack on "
                             f"{model}/{backend}: copy from a variant of the same model and backend")
        _refuse_frozen(part, value, model, config)
        patch = _copied(value, part, config, model, keys)
    elif isinstance(value, dict):
        if not value:
            raise ValueError(f"{part} part is an empty dict")
        patch = copy.deepcopy(value)
        for path in _paths(patch, keys, part, category):
            if category not in keys[path]:
                raise ValueError(f"{part} part sets {path}, a {'/'.join(sorted(keys[path]))} key, not a {category} key")
    else:
        raise ValueError(f"{part} is a registered 'method:variant' to copy from, or a dict; got {type(value).__name__}")
    for path, count in _step_counts(patch):
        if count != steps:
            raise ValueError(f"{part} part sets {path} = {count!r}: it is written for that step count and the stack "
                             f"runs {steps} steps; copy it from a variant of {steps} steps")
    return patch


def _refuse_frozen(what: str, ref: str, model: str, config: dict[str, Any]) -> None:
    """A frozen base or part ref (taxonomy.frozen_reason: a frozen model, or other weights such as a distilled
    checkpoint or a LoRA) takes no part in a new stack. A part never carries the weights, so a sampler from other
    weights would run their schedule without them; a cache or token setting is the
    method's own and may come as a dict."""
    reason = frozen_reason(model, tags(config, model))
    if reason is None:
        return
    advice = {"base": "stack on a variant of the original weights of a model that is not frozen",
              "sampler": "its steps settings are the schedule of those weights; copy the sampler from a variant on "
                         "the base's weights"}
    fallback = (f"to run its setting on the base's weights, give the {what} part as a dict of its settings "
                f"(stack.copy_part({ref!r}, {what!r}) returns it; compose takes it as a JSON object)")
    raise ValueError(f"{what} {ref!r} is frozen: {reason}. Frozen variants take no part in new stacks: "
                     f"{advice.get(what, fallback)}")


# ------------------------------------------------------------------------------------------------ guidance
def guidance_ranges(guidance: Guidance, steps: int) -> list[list[int]]:
    """The [start, end) steps of a ``steps``-step grid whose negative branch runs: floor(f * steps) first steps for a
    fraction f, or what a callable returns for ``steps``."""
    if callable(guidance):
        source = f"the guidance callable for {steps} steps"
        try:
            ranges = guidance(steps)
        except Exception as exc:  # noqa: BLE001 - named with the stack and the step count, then re-raised
            raise ValueError(f"{source} raised {type(exc).__name__}: {exc}") from exc
    elif isinstance(guidance, bool) or isinstance(guidance, int):
        raise ValueError(f"guidance={guidance!r}: give a fraction of the step count (the first half is 0.5) or a "
                         "callable steps -> ranges, not a number of steps; ranges count steps of the stack's own grid")
    elif isinstance(guidance, (float, Fraction)):
        if isinstance(guidance, float) and not math.isfinite(guidance):
            raise ValueError(f"guidance fraction {guidance!r} must lie in (0, 1): the share of steps that keep the "
                             "negative branch")
        fraction = guidance if isinstance(guidance, Fraction) else Fraction(guidance).limit_denominator(10_000)
        if not 0 < fraction < 1:
            raise ValueError(f"guidance fraction {guidance!r} must lie in (0, 1): the share of steps that keep the "
                             "negative branch")
        ranges, source = [[0, math.floor(fraction * steps)]], f"guidance {guidance!r} at {steps} steps"
        if ranges[0][1] == 0:
            raise ValueError(f"{source} gives {ranges!r}: no step keeps the negative branch (drop guidance instead)")
    else:
        raise ValueError(f"guidance is a fraction of the step count or a callable steps -> ranges, got "
                         f"{type(guidance).__name__}: ranges copied from a variant of another step count are wrong")
    if not isinstance(ranges, (list, tuple)) or not ranges:
        raise ValueError(f"{source} gives {ranges!r}: no step keeps the negative branch (drop guidance instead)")
    out: list[list[int]] = []
    for item in ranges:
        if (not isinstance(item, (list, tuple)) or len(item) != 2
                or not all(isinstance(edge, int) and not isinstance(edge, bool) for edge in item)):
            raise ValueError(f"{source} gives {ranges!r}: each range is [start, end) of integer steps")
        start, end = item
        if not 0 <= start < end <= steps or (out and start < out[-1][1]):
            raise ValueError(f"{source} gives {ranges!r}: ranges must be sorted, disjoint, non-empty and inside "
                             f"[0, {steps}]")
        out.append([start, end])
    if sum(end - start for start, end in out) >= steps:
        raise ValueError(f"{source} gives {ranges!r}: every step keeps the negative branch, so nothing is truncated")
    return out


# ------------------------------------------------------------------------------------------------ the curve
def curve_points(model: str, backend: str) -> tuple[int, ...]:
    """The step counts with a registered point on the model/backend's step curve."""
    method_name, _, pattern = CURVES[(model, backend)].partition(":")
    before, _, after = pattern.partition("{steps}")
    regex = re.compile(re.escape(before) + r"(\d+)" + re.escape(after))
    method = all_methods().get(method_name)
    names = [variant.name for variant in method.variants] if method else []
    return tuple(sorted(int(match.group(1)) for name in names if (match := regex.fullmatch(name))))


def _default_backend(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    backends = sorted(MODELS[model].templates)
    backend = DEFAULT_BACKEND.get(model) or (backends[0] if len(backends) == 1 else None)
    if backend is None:
        raise ValueError(f"{model} has the backends {backends}: give backend=")
    return backend


def _curve_point(steps: int, model: str, backend: str) -> str:
    curve = CURVES.get((model, backend))
    if curve is None:
        raise ValueError(f"{model}/{backend} has no step curve here (CURVES covers "
                         f"{', '.join(f'{m}/{b}' for m, b in CURVES)}): pass base=")
    ref = curve.format(steps=steps)
    try:
        get_variant(ref)
    except KeyError:
        points = list(curve_points(model, backend))
        raise ValueError(f"no step-curve point {ref}: the {model}/{backend} curve has {points} steps. Pass base= one "
                         f"of them and steps={steps} (the count goes into this variant), or register the point "
                         "first") from None
    return ref


# ------------------------------------------------------------------------------------------------ stack
def stack(name: str, *, steps: int | None = None, base: str | None = None, sampler: Part = None,
          guidance: Guidance = None, cache: Part = None, token: Part = None, model: str | None = None,
          backend: str | None = None, representative: bool = False) -> Variant:
    """A Variant built from parts (module docstring). ``model`` and ``backend`` pick the step curve when there is no
    ``base`` (default: qwen on vllm_omni); with ``base`` they come from it."""
    try:
        return _stack(name, steps, base, sampler, guidance, cache, token, model, backend, representative)
    except ValueError as exc:
        raise ValueError(f"stack({name!r}): {exc}") from None


def _stack(name: str, steps: int | None, base: str | None, sampler: Part, guidance: Guidance, cache: Part,
           token: Part, model: str | None, backend: str | None, representative: bool) -> Variant:
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
        raise ValueError(f"steps={steps!r}: a positive number of denoising steps")
    if base is None:
        if steps is None:
            raise ValueError("give steps= (a point of the step curve) or base= (a registered variant to run on)")
        model = model or DEFAULT_MODEL
        backend = backend or _default_backend(model)
        base = _curve_point(steps, model, backend)
    base_method, _, base_config = _resolve(base, "base")
    _refuse_frozen("base", base, base_method.model, base_config)
    if (model or base_method.model, backend or base_config["backend"]) != (base_method.model, base_config["backend"]):
        raise ValueError(f"base {base} runs on {base_method.model}/{base_config['backend']}, not "
                         f"{model or base_method.model}/{backend or base_config['backend']}")
    model, backend = base_method.model, base_config["backend"]
    keys = part_keys(model, backend)
    base_steps = get(base_config, STEPS_KEY)
    total = steps if steps is not None else base_steps
    if not isinstance(total, int) or isinstance(total, bool):
        raise ValueError(f"base {base} sets no integer {STEPS_KEY}: give steps=")
    parts: dict[str, dict[str, Any]] = {}  # merged in this order: steps, sampler, guidance, cache, token
    paths: dict[str, list[str]] = {}
    if steps is not None and steps != base_steps:
        parts["steps"], paths["steps"] = {"sampling_params": {"num_inference_steps": steps}}, []
        _refuse_stale_grid(base, base_config, model, backend, keys, base_steps, steps)
    for part, value in (("sampler", sampler), ("guidance", guidance), ("cache", cache), ("token", token)):
        if value is None:
            continue
        if part == "guidance":
            if (model, backend) not in GUIDANCE:
                raise ValueError(f"{model}/{backend} has no guidance section here (GUIDANCE covers "
                                 f"{', '.join(f'{m}/{b}' for m, b in GUIDANCE)})")
            section, field_name = GUIDANCE[(model, backend)]
            parts[part], paths[part] = {section: {field_name: guidance_ranges(value, total)}}, [section]
        else:
            parts[part] = _part(part, value, model, backend, keys, total)
            paths[part] = _paths(parts[part], keys, part, COPIED[part])
    if not parts:
        raise ValueError(f"nothing to stack on {base}: give a part, or a step count other than its {base_steps}")
    _refuse_overlaps(paths, base, base_config, _base_config(model, backend))
    params: dict[str, Any] = {}
    for patch in parts.values():
        params = deep_merge(params, patch)
    return Variant(name, params, base=base, representative=representative)


def _refuse_stale_grid(base: str, base_config: dict[str, Any], model: str, backend: str,
                       keys: dict[str, frozenset[str]], base_steps: Any, steps: int) -> None:
    """A new step count on a base whose own settings count its old grid: its guidance ranges ([[0, 8]] keeps 8 of 14
    steps, or all of 8), or a part key written for its step count (MagCache's cache_config.num_inference_steps)."""
    template = _base_config(model, backend)
    section = GUIDANCE.get((model, backend), (None, None))[0]
    if section is not None:
        value = get(base_config, section)
        if value is not MISSING and value != get(template, section):
            raise ValueError(f"base {base} sets {section} = {_short(value)} for its {base_steps} steps; at {steps} "
                             f"steps those ranges count another grid: stack on a base without {section} and give "
                             "guidance= (a fraction or a function of the step count)")
    found: dict[str, Any] = {}
    for key in keys:
        value = get(base_config, key)
        if value is not MISSING and value != get(template, key):
            _put(found, key, value)
    for path, count in _step_counts(found):
        if count != steps:
            raise ValueError(f"base {base} sets {path} = {count!r} for its {base_steps} steps and the stack runs "
                             f"{steps}: stack on a base written for {steps} steps")


def _refuse_overlaps(paths: dict[str, list[str]], base: str, base_config: dict[str, Any],
                     template: dict[str, Any]) -> None:
    """No key in two parts, and no part key the base already sets (deep_merge would mix or replace its value)."""
    owner: dict[str, str] = {}
    for part, part_paths in paths.items():
        for path in part_paths:
            if path in owner:
                raise ValueError(f"{path} is set by both the {owner[path]} part and the {part} part")
            owner[path] = part
            value = get(base_config, path)
            if value is not MISSING and value != get(template, path):
                raise ValueError(f"base {base} already sets {path} = {_short(value)}; the {part} part would replace "
                                 "it: stack on a base without it")


def build(variant: Variant, method: str = "new_stack") -> dict[str, Any]:
    """The config ``variant`` gets in a method named ``method`` of its base's model, with nothing registered: what
    ``editpace compose`` shows. build_config reads only the method's name, model, backend and apply."""
    base_method, _ = get_variant(variant.base)
    composed = type("ComposedStack", (ConfigMethod,), {"name": method, "model": base_method.model,
                                                       "backend": base_method.backend, "variants": (variant,)})()
    return build_config(composed, variant)


def runtime(config: dict[str, Any]) -> dict[str, Any]:
    """A built config without the keys that only name it (validate.EDITPACE_KEYS): what the backend runs."""
    return {key: value for key, value in config.items() if key not in EDITPACE_KEYS}


def registered_twins(config: dict[str, Any], model: str) -> list[str]:
    """The registered variants of ``model`` whose built config runs exactly ``config``. Names, base and params enter
    the hash, so another spelling of the same computation gets a new run directory: reuse the twin's runs instead."""
    target = runtime(config)
    return [f"{name}:{variant.name}" for name, method in all_methods(model).items() for variant in method.variants
            if runtime(build_config(method, variant)) == target]
