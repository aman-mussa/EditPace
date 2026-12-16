"""The ``editpace`` command. These commands read the registry: they need no GPU and change nothing.

  list     [--model M] [--category C[,C]] [--exclude T[,T]] [--min-categories N] [--family F]
                                         methods and variants, the GPUs each needs, its categories and execution base
  show     METHOD[:VARIANT]              config hash, base chain, categories, preflight, then the built config
  diff     A B                           key-by-key differences of two built configs, then their categories
  compose  [--steps N] [--base REF] [--sampler PART] [--guidance F] [--cache PART] [--token PART] [--model M]
           [--backend B] [--name M:V] [--against REF]
                                         dry run of a new stack built from parts (toolkit/stack.py); a PART is a
                                         method:variant to copy from or a JSON object; registers nothing
  matrix   [--include-frozen]            markdown tables: family x model, and the category combinations per model
  check    [--method M[,M|all]] [--model M]
                                         CPU preflight of the built configs; exit 1 if any problem is found

Exit codes: 0 done; 1 a problem was found; 2 a wrong name or an option that cannot be used.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from typing import Any

from . import __version__
from .common import configured_gpu_count
from .toolkit.matrix import render as render_matrix
from .toolkit.method import Method, Variant, all_methods, build_config, config_hash, get_variant
from .toolkit.models import CONFIGS, MODELS, get_model
from .toolkit.stack import COPIED, build as build_stacked, registered_twins, stack
from .toolkit.taxonomy import CATEGORIES, TAGS, family, frozen, frozen_reason, label, tags
from .toolkit.validate import INFORMATIONAL, KINDS, check_config, failures, preflight


def method_refs(text: str) -> list[str]:
    return ["all"] if text == "all" else [ref.strip() for ref in text.split(",") if ref.strip()]


class UnknownName(Exception):
    """A method, variant or family name that does not exist; the message names the closest ones."""


def _suggest(name: str, choices: list[str]) -> str:
    close = difflib.get_close_matches(name, choices, n=3, cutoff=0.5)
    return f"; did you mean {' or '.join(close)}?" if close else ""


def resolve(ref: str) -> tuple[Method, Variant | None]:
    """``method[:variant]``; the variant is None when the ref names none."""
    methods = all_methods()
    name, _, variant_name = ref.partition(":")
    if name not in methods:
        raise UnknownName(f"unknown method {name!r}{_suggest(name, list(methods))}")
    method = methods[name]
    if not variant_name:
        return method, None
    names = [variant.name for variant in method.variants]
    if variant_name not in names:
        raise UnknownName(f"{name} has no variant {variant_name!r}{_suggest(variant_name, names)} "
                          f"(variants: {', '.join(names)})")
    return method, method.variant(variant_name)


def resolve_variant(ref: str) -> tuple[Method, Variant]:
    """``method[:variant]``; the method's representative variant when the ref names none."""
    method, variant = resolve(ref)
    return method, variant or method.representative


def check_names(args: argparse.Namespace) -> None:
    """Every method, variant, family and tag the command names exists."""
    if args.command == "check" and args.method != "all":
        for ref in method_refs(args.method):
            resolve(ref)
    elif args.command == "show":
        resolve(args.ref)
    elif args.command == "diff":
        resolve(args.a)
        resolve(args.b)
    elif args.command == "compose":
        for ref in (args.base, args.sampler, args.cache, args.token, args.against):
            if ref is not None and not _is_json_part(ref):
                resolve(ref)
    elif args.command == "list":
        if args.family:
            families = sorted({family(name) for name in all_methods()})
            if args.family not in families:
                raise UnknownName(f"unknown family {args.family!r}{_suggest(args.family, families)}")
        for tag in _tags_wanted(args.category) + _tags_wanted(args.exclude):
            if tag not in TAGS:
                base_tags = ", ".join(t for t in TAGS if t not in CATEGORIES)
                raise UnknownName(f"unknown category {tag!r}{_suggest(tag, list(TAGS))} "
                                  f"(categories: {', '.join(CATEGORIES)}; base: {base_tags})")


def _tags_wanted(text: str | None) -> list[str]:
    return [tag.strip() for tag in (text or "").split(",") if tag.strip()]


def cmd_list(args: argparse.Namespace) -> int:
    wanted, excluded = set(_tags_wanted(args.category)), set(_tags_wanted(args.exclude))
    for name, method in all_methods(args.model).items():
        if args.family and family(name) != args.family:
            continue
        lines = []
        for variant in method.variants:
            config = build_config(method, variant)
            found = tags(config, method.model)
            if (not wanted <= set(found) or excluded & set(found)
                    or sum(tag in CATEGORIES for tag in found) < args.min_categories):
                continue
            mark = "*" if variant.representative else " "
            cold = "frozen  " if frozen_reason(method.model, found) else ""
            lines.append(f"   {mark} {variant.name:<24} {configured_gpu_count(config)} GPU  {cold}{label(found)}")
        if lines:
            print(f"{name}  [{method.model}, {method.axis}, {method.backend}]  {method.title}")
            print("\n".join(lines))
    return 0


def check_selection(refs: list[str], model: str | None) -> list[tuple[Method, Variant]]:
    """``all``: every variant of every method (of ``model`` if given) that is not frozen; ``method``: all its
    variants; ``method:variant``: that variant."""
    if refs == ["all"]:
        return [(method, variant) for method in all_methods(model).values() for variant in method.variants
                if not frozen(method, variant)]
    chosen = []
    for ref in refs:
        method, variant = resolve(ref)
        chosen.extend([(method, variant)] if variant is not None else [(method, v) for v in method.variants])
    return chosen


def cmd_check(args: argparse.Namespace) -> int:
    selected = check_selection(method_refs(args.method), args.model)
    counts: Counter[str] = Counter()
    for method, variant in selected:
        for issue in preflight(method, variant):
            counts[issue.kind] += 1
            print(f"{issue.kind:<13} {method.name}:{variant.name}  {issue.where}: {issue.message}")
    summary = ", ".join(f"{counts[kind]} {kind}" for kind in KINDS if counts[kind]) or "no issues"
    problems = sum(count for kind, count in counts.items() if kind not in INFORMATIONAL)
    print(f"checked {len(selected)} variants: {summary}")
    return 1 if problems else 0


def base_chain(method: Method, variant: Variant) -> list[str]:
    """The configs a variant is built from, root first: the model's base config file, then each variant it is stacked
    on, last the variant itself."""
    chain = [f"{method.name}:{variant.name}"]
    while variant.base:
        method, variant = get_variant(variant.base)
        chain.append(f"{method.name}:{variant.name}")
    root = get_model(method.model).templates[method.backend].relative_to(CONFIGS.parent)
    return [str(root), *chain[::-1]]


def cmd_show(args: argparse.Namespace) -> int:
    method, variant = resolve_variant(args.ref)
    config = build_config(method, variant)
    found = tags(config, method.model)
    print(f"{method.name}:{variant.name}  [{method.model}, {method.axis}, {method.backend}]  {method.title}")
    print(f"config hash: {config_hash(config)}")
    print(f"base chain: {' -> '.join(base_chain(method, variant))}")
    print(f"family: {family(method.name)}")
    reason = frozen_reason(method.model, found)
    if reason:
        print(f"frozen: {reason}; --method all leaves it out, stack() refuses it as a part")
    print(label(found))
    issues = preflight(method, variant)
    print(f"preflight: {len(issues)} issue(s)" if issues else "preflight: no issues")
    for issue in issues:
        print(f"  {issue}")
    print(json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted keys of nested objects; lists, scalars and empty objects are values."""
    if isinstance(node, dict) and node:
        out: dict[str, Any] = {}
        for key, value in node.items():
            out.update(flatten(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: node}


def print_diff(name_a: str, a: dict[str, Any], name_b: str, b: dict[str, Any],
               skip: tuple[str, ...] = ()) -> int:
    """The dotted-key differences of two configs, without the keys in ``skip`` and those below them; returns their
    number."""
    def dump(value: Any) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)

    flat_a, flat_b = flatten(a), flatten(b)
    print(f"--- A {name_a}\n+++ B {name_b}")
    changes = 0
    for key in sorted(flat_a.keys() | flat_b.keys()):
        if any(key == name or key.startswith(f"{name}.") for name in skip):
            continue
        if key not in flat_b:
            print(f"- {key}: {dump(flat_a[key])}")
        elif key not in flat_a:
            print(f"+ {key}: {dump(flat_b[key])}")
        elif flat_a[key] != flat_b[key]:
            print(f"~ {key}: {dump(flat_a[key])} -> {dump(flat_b[key])}")
        else:
            continue
        changes += 1
    print(f"{changes} differences (- only in A, + only in B, ~ changed)")
    return changes


def cmd_diff(args: argparse.Namespace) -> int:
    sides = []
    for ref in (args.a, args.b):
        method, variant = resolve_variant(ref)
        sides.append((f"{method.name}:{variant.name}", method, build_config(method, variant)))
    (name_a, method_a, a), (name_b, method_b, b) = sides
    print_diff(name_a, a, name_b, b)
    print(f"A {name_a}: {label(tags(a, method_a.model))}")
    print(f"B {name_b}: {label(tags(b, method_b.model))}")
    return 0


COMPOSE_PARTS = ("steps", "base", "sampler", "guidance", "cache", "token", "model", "backend")
REF_PARTS = ("base", "sampler", "cache", "token")  # a registered variant; sampler, cache and token also take a dict
PART_CATEGORY = {"steps": "steps", "guidance": "guidance", **COPIED}  # the category a part is meant to add


def _is_json_part(text: str) -> bool:
    return text.lstrip().startswith("{")


def compose_kwargs(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """stack() keyword arguments from the flags, and a note per value read differently from how it was typed: a JSON
    object for --sampler, --cache or --token is a dict part (a setting no variant has yet), and a method name without
    a variant means its representative, as in show and diff."""
    kwargs: dict[str, Any] = {}
    notes: list[str] = []
    for part in COMPOSE_PARTS:
        value = getattr(args, part)
        if value is None:
            continue
        if part in COPIED and _is_json_part(value):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--{part}: not a JSON object ({exc})") from None
            if not isinstance(value, dict):
                raise ValueError(f"--{part}: a JSON object of settings, got {type(value).__name__}")
        elif part in REF_PARTS and ":" not in value:
            method, variant = resolve_variant(value)
            value = f"{method.name}:{variant.name}"
            notes.append(f"--{part} {getattr(args, part)} is its representative {value}")
        kwargs[part] = value
    return kwargs, notes


def python_literal(value: Any) -> str:
    """``value`` as Python source: strings in double quotes, as in the method modules."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{python_literal(key)}: {python_literal(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(python_literal(item) for item in value) + "]"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def cmd_compose(args: argparse.Namespace) -> int:
    """stack() from the flags, built as a variant of a method named by --name, with nothing registered: categories,
    preflight (exit 1 when it finds a problem, as check), the registered variants that already run the same config,
    the diff against the base or --against, and the line to paste. A part stack() refuses exits 2 with its message."""
    method_name, _, variant_name = args.name.partition(":")
    method_name, variant_name = method_name or "new_stack", variant_name or "candidate"
    try:
        kwargs, notes = compose_kwargs(args)
        variant = stack(variant_name, **kwargs)
        config = build_stacked(variant, method_name)  # the model's config contract may refuse it
    except ValueError as exc:
        print(f"editpace compose: {exc}", file=sys.stderr)
        return 2
    base_method, base_variant = resolve_variant(variant.base)
    model = base_method.model
    name = f"{method_name}:{variant_name}"
    print(f"{name}  [{model}, {config['backend']}]  dry run: nothing is registered")
    for note in notes:
        print(f"note: {note}")
    chash = config_hash(config)
    print(f"config hash: {chash} (as {name})")
    registered = all_methods().get(method_name)
    if registered is not None and variant_name in {v.name for v in registered.variants}:
        own = config_hash(build_config(registered, registered.variant(variant_name)))
        print(f"note: {name} is registered (hash {own[:12]}...); "
              + ("this dry run builds the same config" if own == chash else
                 "this dry run builds a different config under its name"))
    print(f"base chain: {' -> '.join(base_chain(base_method, base_variant))} -> {name}")
    found = tags(config, model)
    print(label(found))
    for part, category in PART_CATEGORY.items():
        if part in kwargs and category not in found:
            print(f"warning: the {part} part adds no {category} category (an identity control, a setting switched "
                  "off, or a section of two categories that counts as the other one here)")
    issues = check_config(config, model)
    print(f"preflight: {len(issues)} issue(s)" if issues else "preflight: no issues")
    for issue in issues:
        print(f"  {issue}")
    for twin in registered_twins(config, model):
        print(f"same runtime config as {twin} (registered): reuse its runs; another name or base gives a new hash "
              "and would run it again")
    if args.against:
        against_method, against_variant = resolve_variant(args.against)
        against = f"{against_method.name}:{against_variant.name}"
        expected = build_config(against_method, against_variant)
        composed = build_stacked(stack(against_variant.name, **kwargs), against_method.name)
        print(f"diff against {against}, the stack built under its names (config_id left out, as in the hash):")
        print_diff(against, expected, f"{against} composed", composed, skip=("config_id",))
        same = config_hash(composed) == config_hash(expected)
        print(f"same hash as {against}: {'yes' if same else 'no'} (composed {config_hash(composed)[:12]}..., "
              f"registered {config_hash(expected)[:12]}...)")
    else:
        print("diff against the base (config_id and toolkit.* left out: they name the variant and its parts):")
        print_diff(variant.base, build_config(base_method, base_variant), name, config, skip=("config_id", "toolkit"))
    arguments = ", ".join([python_literal(variant_name)]
                          + [f"{part}={python_literal(value)}" for part, value in kwargs.items()])
    print("paste into a method module (from ..toolkit.stack import stack):")
    print(f"    stack({arguments})")
    print("the Variant it returns:")
    print(f"    {variant!r}")
    return 1 if failures(issues) else 0


def cmd_matrix(args: argparse.Namespace) -> int:
    print(render_matrix(args.include_frozen), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="editpace", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"editpace {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    lst = sub.add_parser("list", help="methods and variants, with their categories")
    lst.add_argument("--model", choices=sorted(MODELS), help="only the methods of this model")
    lst.add_argument("--category", help=f"comma list the variant must all have: {', '.join(CATEGORIES)} "
                                        "(or a base tag such as compile, int8)")
    lst.add_argument("--exclude", help="comma list of tags the variant must not have, e.g. parallel")
    lst.add_argument("--min-categories", type=int, default=0, metavar="N",
                     help="only variants with at least N categories")
    lst.add_argument("--family", help="only the methods of this family (the name without its model prefix)")
    lst.set_defaults(func=cmd_list)
    shw = sub.add_parser("show", help="one variant's hash, base chain, categories, preflight and built config")
    shw.add_argument("ref", metavar="METHOD[:VARIANT]")
    shw.set_defaults(func=cmd_show)
    dif = sub.add_parser("diff", help="differences of two built configs")
    dif.add_argument("a", metavar="A")
    dif.add_argument("b", metavar="B")
    dif.set_defaults(func=cmd_diff)
    com = sub.add_parser("compose", help="dry run of a stack built from parts; registers nothing")
    com.add_argument("--steps", type=int, help="step count: a point of the model's step-reduction line, or a count on "
                                               "--base")
    com.add_argument("--base", metavar="REF", help="method:variant to run on instead of the step-reduction line")
    com.add_argument("--sampler", metavar="PART", help="method:variant whose sampler to copy, or a JSON object")
    com.add_argument("--guidance", type=float, metavar="F",
                     help="share of the steps that keep the negative branch, e.g. 0.5 for the first half")
    com.add_argument("--cache", metavar="PART", help="method:variant whose cache keys to copy, or a JSON object")
    com.add_argument("--token", metavar="PART", help="method:variant whose token sections to copy, or a JSON object")
    com.add_argument("--model", choices=sorted(MODELS), help="with --steps and no --base (default qwen)")
    com.add_argument("--backend", help="with --steps and no --base (default: vllm_omni for qwen)")
    com.add_argument("--name", default="new_stack:candidate", metavar="METHOD:VARIANT",
                     help="the names the config is built under (they enter the hash); default new_stack:candidate")
    com.add_argument("--against", metavar="REF",
                     help="diff against this variant instead of the base, with the stack built under its names")
    com.set_defaults(func=cmd_compose)
    mat = sub.add_parser("matrix", help="markdown tables of the registry")
    mat.add_argument("--include-frozen", action="store_true", help="keep frozen variants in the combination tables")
    mat.set_defaults(func=cmd_matrix)
    chk = sub.add_parser("check", help="CPU preflight of the built configs")
    chk.add_argument("--method", default="all",
                     help="method[:variant] list (a method alone: all its variants), or 'all' (default; frozen "
                          "variants are left out: name them to check them)")
    chk.add_argument("--model", choices=sorted(MODELS), help="only this model's methods with 'all'")
    chk.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        check_names(args)
    except UnknownName as exc:
        print(f"editpace {args.command}: {exc}", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
