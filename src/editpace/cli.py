"""The ``editpace`` command.

Look at methods and configs (CPU; nothing is changed)
  list       methods and variants, the GPUs each needs, its run status per split, its categories and execution base
  show       one variant: config hash, base chain, categories, preflight, then the built config
  diff       key-by-key differences of two built configs, then their categories
  compose    dry run of a new stack built from parts (toolkit/stack.py); registers nothing
  matrix     markdown tables: family x model, category combinations, passed runs and their verdicts
  check      CPU preflight of the built configs; exit 1 if any problem is found

Run and score (GPU)
  run        generate the images of the methods on a split; each model's D0 runs first. The preflight comes before
             anything else: if it finds a problem in one variant, nothing runs (exit 2)
  evaluate   score passed runs against D0 on the same split
  all        run, then evaluate, then report

Results
  report     one table of every passed run, in <artifacts>/report.md
  export     runs.csv, samples.csv, judges.csv and export_meta.json
  paper      the paper's table of one split, recomputed from the raw files; --compare matches it to a published one
  pack       the per-image results of chosen runs, without images, to rebuild tables without a GPU

Data and judges
  import-set make your own photos, or a benchmark's, a split
  sets       the imported sets
  evaluators every evaluator, its metrics and their part in the verdict
  judge      list | test | validate judge cards (judges/*.toml)

Exit codes: 0 done; 1 a problem was found, or a run or comparison failed; 2 nothing ran: a refused preflight, a wrong
name or an option that cannot be used. Where things are read and written: toolkit/paths.py.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import __version__
from .common import configured_gpu_count
from .toolkit.evaluation import evaluate, find_records, reference_record
from .toolkit.evaluators import EVALUATORS, validation_status
from .toolkit.export import export
from .toolkit.gpus import parse_gpus, visible_gpus
from .toolkit.matrix import render as render_matrix
from .toolkit.method import Method, Variant, all_methods, build_config, config_hash, get_variant
from .toolkit.models import CONFIGS, DEFAULT_MODEL, MODELS, get_model
from .toolkit.pack import package_info
from .toolkit.paths import artifacts_root
from .toolkit.report import build_report, current_records
from .toolkit.results import ResultsStore
from .toolkit.runner import VENV_PYTHON, Scheduler, check_inputs_ready, job_env, run_command, toolkit_lock
from .toolkit.runs import (
    RECORD_FILE, RUNS_ROOT, SPLITS, all_splits, check_set_models, frozen_left_out, load_record, plan_runs,
    planned_variants, preflight_issues, select_variants,
)
from .toolkit.sets import SetError, custom_sets, import_set, read_entries, read_hf, read_table, set_info
from .toolkit.stack import COPIED, build as build_stacked, registered_twins, stack
from .toolkit.taxonomy import CATEGORIES, TAGS, family, frozen_reason, label, tags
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
    if args.command in ("run", "evaluate", "all", "check") and args.method != "all":
        for ref in method_refs(args.method):
            resolve(ref)
    if args.command in ("run", "evaluate", "all"):  # an imported set runs on some models only
        try:
            check_set_models(select_variants(method_refs(args.method), args.all_variants, args.model), args.split)
        except ValueError as exc:
            raise UnknownName(str(exc)) from None
    elif args.command == "judge" and getattr(args, "name", None):
        _card(args.name)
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
    methods = all_methods()
    records = [r for path in RUNS_ROOT.rglob(RECORD_FILE) if (r := load_record(path.parent)) is not None]
    current = {r.run_id for r in current_records(records, methods)}
    status: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for record in records:  # a run of old parameters shows as "old" until the current parameters have run
        slot = status[(record.method, record.variant)]
        if slot.get(record.split, "old") == "old":
            slot[record.split] = record.status if record.run_id in current else "old"
    model, family_name = args.model, args.family
    wanted, minimum = set(_tags_wanted(args.category)), args.min_categories
    excluded = set(_tags_wanted(args.exclude))
    for name, method in methods.items():
        if (model and method.model != model) or (family_name and family(name) != family_name):
            continue
        lines = []
        for variant in method.variants:
            config = build_config(method, variant)
            found = tags(config, method.model)
            if (not wanted <= set(found) or excluded & set(found)
                    or sum(tag in CATEGORIES for tag in found) < minimum):
                continue
            mark = "*" if variant.representative else " "
            gpus = configured_gpu_count(config)
            runs = ", ".join(f"{split}={state}" for split, state in sorted(status[(name, variant.name)].items()))
            cold = "frozen  " if frozen_reason(method.model, found) else ""
            lines.append(f"   {mark} {variant.name:<20} {gpus} GPU  {runs or '-'}  {cold}{label(found)}")
        if lines:
            print(f"{name}  [{method.model}, {method.axis}, {method.backend}]  {method.title}")
            print("\n".join(lines))
    return 0


def check_selection(refs: list[str], model: str | None) -> list[tuple[Method, Variant]]:
    """``all``: every variant of every method (of ``model`` if given) that is not frozen, as runs.select_variants
    selects them; ``method``: all its variants; ``method:variant``: that variant."""
    if refs == ["all"]:
        methods = all_methods()
        return [(methods[name], methods[name].variant(variant)) for name, variant in select_variants(refs, True, model)]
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
    root = RUNS_ROOT if args.runs_root is None else args.runs_root.expanduser()
    if args.runs_root is not None and not root.is_dir():  # a typo would read as "no runs"
        print(f"editpace matrix: no directory {root}", file=sys.stderr)
        return 2
    print(render_matrix(args.include_frozen, root), end="")
    return 0


FROZEN_SKIPPING = ("run", "evaluate", "all", "check")  # the commands whose --method all leaves frozen variants out


def note_frozen(args: argparse.Namespace) -> None:
    """One NOTE line when --method all leaves out frozen variants: how many per model, and how to include one."""
    if args.command not in FROZEN_SKIPPING or getattr(args, "method", None) != "all":
        return
    every = args.command == "check" or args.all_variants  # check takes every variant; the others the representative
    left = frozen_left_out(["all"], every, args.model)
    if not left:
        return
    methods = all_methods()
    per_model = Counter(methods[name].model for name, _ in left)
    counts = ", ".join(f"{model} {per_model[model]}" for model in MODELS if per_model[model])
    print(f"NOTE --method all leaves out {len(left)} frozen variant(s) ({counts}: a frozen model, or other weights "
          "such as a distilled checkpoint or a LoRA); name a method or method:variant in --method to include one "
          "(editpace list marks them frozen)")


class PreflightRefused(Exception):
    """Variants a GPU command would run whose CPU preflight has problems; nothing was planned or run (exit 2)."""


def gate_preflight(pairs: list[tuple[str, str]], skip: bool) -> None:
    """Before anything is planned: the CPU preflight of every variant the command would run. A variant with a problem
    (any issue but not_checked) is refused: every issue is printed and PreflightRefused raised. With ``skip``
    (--skip-preflight) each such variant gets one WARNING line and the command goes on, as before the gate. A
    not_checked note (a check this machine could not run) never refuses; it is printed as a NOTE line, so a gate that
    could not check something says so. The preflight imports packages that set environment variables (importing
    diffusers makes torch set TORCHINDUCTOR_CACHE_DIR); the environment is restored, so the runs never inherit them."""
    environ = dict(os.environ)
    try:
        found = preflight_issues(pairs)
    finally:
        if dict(os.environ) != environ:
            os.environ.clear()
            os.environ.update(environ)
    refused = []
    for ref, issues in found:
        if isinstance(issues, Exception):
            reason = f"preflight could not run: {type(issues).__name__}: {issues}"
            print(f"WARNING {ref}: {reason}" if skip else f"{'refused':<13} {ref}  preflight: {reason}")
            refused.append(ref)
            continue
        problems = failures(issues)
        if problems and skip:
            print(f"WARNING {ref}: preflight found {len(problems)} issue(s): "
                  + "; ".join(f"{issue.kind} {issue.where}: {issue.message}" for issue in problems))
        elif problems:
            for issue in problems:
                print(f"{issue.kind:<13} {ref}  {issue.where}: {issue.message}")
        for issue in issues:
            if issue not in problems:
                print(f"NOTE {ref}: {issue.kind} {issue.where}: {issue.message} (informational, not refused)")
        if problems:
            refused.append(ref)
    if refused and not skip:
        raise PreflightRefused(f"preflight refused {len(refused)} variant(s): {', '.join(refused)}; nothing was "
                               "planned or run. Fix the config (editpace show / check), or pass --skip-preflight "
                               "to run anyway")


def gate_run(args: argparse.Namespace) -> None:
    """run and all: the preflight of every variant the command selects, passed or not, the references included."""
    gate_preflight(planned_variants(method_refs(args.method), args.split, args.all_variants, model=args.model),
                   args.skip_preflight)


def gpu_list(args: argparse.Namespace) -> tuple[int, ...]:
    """--gpus, or every visible GPU."""
    return parse_gpus(args.gpus) if args.gpus is not None else visible_gpus()


def cmd_run(args: argparse.Namespace) -> int:
    gpus = gpu_list(args)
    records = plan_runs(method_refs(args.method), args.split, all_variants=args.all_variants, model=args.model)
    if not records:
        selected = select_variants(method_refs(args.method), args.all_variants, args.model)
        print("Nothing to run: every selected run has passed." if selected else
              f"Nothing to run: --method all selects no variant of {args.model} (every one is frozen).")
        return 0
    check_inputs_ready(records)  # e.g. FLUX.3 cached captions: fail now rather than sample by sample
    for record in records:
        print(f"queued {record.run_id}{' (resume)' if record.resumed else ''}")
    scheduler = Scheduler(gpus)
    scheduler.submit(records)
    done = scheduler.run_until_done()
    failed = [record.run_id for record in done if record.status != "passed"]
    print(f"{len(done) - len(failed)} passed, {len(failed)} failed" + (f": {failed}" if failed else ""))
    return 1 if failed else 0


DEFAULT_EVALUATORS = ",".join(name for name, e in EVALUATORS.items() if e.default)


def cmd_evaluate(args: argparse.Namespace) -> int:
    gpus = gpu_list(args)
    names = [name.strip() for name in args.evaluator.split(",") if name.strip()]
    unknown = sorted(set(names) - set(EVALUATORS))
    if unknown:
        raise SystemExit(f"Unknown evaluators {unknown}; choose from {sorted(EVALUATORS)}")
    records = find_records(method_refs(args.method), args.split, all_variants=args.all_variants, model=args.model)
    if not records:
        print("No passed runs to evaluate.")
        return 0
    store = ResultsStore()
    for model in sorted({record.model for record in records}):  # each model is scored against its own D0
        evaluate([r for r in records if r.model == model], reference_record(args.split, model=model), names, store, gpus)
    store.add("judge_validation", "judge_reliability", EVALUATORS["judge_reliability"].collect(None, None),
              **EVALUATORS["judge_reliability"].stamp(None))
    print(f"evaluated {len(records)} runs with {names}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    target, text = build_report()
    print(text)
    print(f"-> {target}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    code = cmd_run(args)
    evaluated = cmd_evaluate(args)
    cmd_report(args)
    return code or evaluated


def cmd_export(args: argparse.Namespace) -> int:
    for name, count in export(args.out).items():
        print(f"{name}: {count} rows -> {args.out / name}")
    return 0


def cmd_import_set(args: argparse.Namespace) -> int:
    """import-set: photos and instructions -> <artifacts>/sets/<name>/ (toolkit/sets.py). Exit 2 when the input
    cannot become a set; nothing is written then."""
    fields = {key: value for key, value in (("image", args.image_field), ("instruction", args.instruction_field),
                                            ("id", args.id_field), ("task_type", args.task_field)) if value}
    try:
        given = [flag for flag, value in (("--dir", args.dir), ("--image", args.image), ("--json", args.json),
                                          ("--hf", args.hf)) if value is not None]
        if len(given) != 1 or (args.image is not None) != bool(args.instruction):
            raise SetError("give one source: --dir FOLDER (with instructions.jsonl), --image FILE with --instruction "
                           "TEXT, --json FILE or --hf DIR")
        if args.dir is not None:
            entries, source, kind = read_entries(args.dir.expanduser())[:args.limit], str(args.dir), "folder"
        elif args.image is not None:
            entries = [{"image": str(args.image.expanduser()), "instruction": args.instruction, "id": "001"}]
            source, kind = str(args.image), "image"
        elif args.json is not None:
            entries = read_table(args.json, fields, image_root=args.image_root, limit=args.limit)
            source, kind = str(args.json), "json"
        else:
            entries = read_hf(args.hf, fields, split=args.hf_split, limit=args.limit)
            source, kind = str(args.hf) + (f" [{args.hf_split}]" if args.hf_split else ""), "hf"
        if args.task_type:
            entries = [{**entry, "task_type": entry.get("task_type") or args.task_type} for entry in entries]
        info = import_set(args.name, entries, taken=frozenset(SPLITS), replace=args.replace, source=source,
                          kind=kind, fields=fields, version=args.version)
    except SetError as exc:
        print(f"editpace import-set: {exc}", file=sys.stderr)
        return 2
    print(f"set {info['name']}: {info['edits']} edit(s) -> {custom_sets()[info['name']].parent}")
    print(f"next: editpace all --method <method> --split {info['name']}  (each model's D0 runs on it first)")
    return 0


def _card(name: str):
    from .toolkit.scores.cards import CARDS

    if name not in CARDS:
        raise UnknownName(f"no judge card {name!r}{_suggest(name, list(CARDS))} (cards: {', '.join(CARDS) or 'none'})")
    return CARDS[name]


def cmd_judge_list(args: argparse.Namespace) -> int:
    """judge list: every judge card, where it is, whether its model is here, and its validation."""
    from .toolkit.scores.cards import CARDS, model_path

    if not CARDS:
        print("no judge cards (judges/*.toml, or EDITPACE_JUDGE_CARDS)")
    for name, card in CARDS.items():
        ok, why = validation_status(EVALUATORS[name])
        model = model_path(card)
        print(f"{name:<18} {card.version:<20} {card.path}")
        print(f"    model: {model} ({'found' if model.exists() else 'not found here'})")
        print(f"    rows: {card.prefix}_mean, {card.prefix}_delta ({'warns' if ok else 'info'}), {card.prefix}_parse_failures")
        print(f"    validation: {why}")
    return 0


def cmd_judge_test(args: argparse.Namespace) -> int:
    """judge test: read a reply text with the card (CPU), or run the judge on one edit (GPU) and show what it read."""
    from .toolkit.gpus import wait_free
    from .toolkit.scores.cards import SCRIPT, model_path

    card = _card(args.name)
    if args.reply is not None:
        kind, prompt, names = card.request(args.task, args.instruction or "<instruction>")
        row = card.row(args.reply, names)
        print(f"prompt type: {kind}\nscore names: {list(names)}")
        print(json.dumps({"parse_ok": row["parse_ok"], "scores": row["scores"], "score": row["score"]},
                         ensure_ascii=False))
        return 0 if row["parse_ok"] else 1
    if not (args.image and args.edited and args.instruction):
        raise UnknownName("judge test takes --reply TEXT, or --image, --edited and --instruction")
    gpu = gpu_list(args)[0]
    with toolkit_lock():
        wait_free((gpu,))
        argv = [str(VENV_PYTHON["judge"]), *SCRIPT, "--card", str(card.path), "--model", str(model_path(card)), "--test",
                "--image", str(args.image), "--edited", str(args.edited), "--instruction", args.instruction]
        run_command(argv + (["--task", args.task] if args.task else []), gpu)
    return 0


def cmd_judge_validate(args: argparse.Namespace) -> int:
    """judge validate: the card's judge on VCReward-Bench, one shard per GPU, then its gate result."""
    import subprocess

    from .toolkit import judge_validation
    from .toolkit.gpus import wait_free
    from .toolkit.paths import vcreward_export
    from .toolkit.scores.cards import SCRIPT, model_path

    card = _card(args.name)
    export = (args.export_dir or vcreward_export()).expanduser()
    if not (export / "labels.jsonl").exists():
        print(f"editpace judge validate: no {export}/labels.jsonl (export_vcreward.py writes it)", file=sys.stderr)
        return 2
    raw = judge_validation.raw_dir(card)
    if not args.from_raw:
        gpus = gpu_list(args)
        for old in raw.glob(f"card_{card.name}*.jsonl"):
            old.unlink()  # this card's earlier raw judgements only; a new run replaces them
        jobs = []
        for shard, gpu in enumerate(gpus):
            wait_free((gpu,))
            argv = [str(VENV_PYTHON["judge"]), *SCRIPT, "--card", str(card.path), "--model", str(model_path(card)),
                    "--vcreward", str(export), "--output-dir", str(raw), "--shard", str(shard),
                    "--shards", str(len(gpus))] + (["--limit", str(args.limit)] if args.limit else [])
            jobs.append(subprocess.Popen(argv, env=job_env((gpu,))))
            print(f"shard {shard + 1}/{len(gpus)} on GPU {gpu}", flush=True)
        failed = [job.args for job in jobs if job.wait() != 0]
        if failed:
            print(f"editpace judge validate: {len(failed)} shard(s) failed", file=sys.stderr)
            return 1
    summary = judge_validation.summarize(card, export, raw)
    target = judge_validation.write_result(card, export, summary)
    ok, why = validation_status(EVALUATORS[card.name])
    print(f"{card.validation_rule}: accuracy {summary['accuracy']:.3f} (95% CI {summary['accuracy_ci95'][0]:.3f}-"
          f"{summary['accuracy_ci95'][1]:.3f}), coverage {summary['coverage']:.3f}, precision "
          f"{summary['precision'] if summary['precision'] is None else round(summary['precision'], 3)}, "
          f"{summary['parse_failures']}/{summary['replies']} replies not parsed -> {target}")
    print(f"gate: {'passed, its paired difference warns' if ok else 'not passed'} ({why})")
    return 0


def cmd_evaluators(args: argparse.Namespace) -> int:
    """evaluators: what each one writes and whether it takes part in the verdict."""
    for name, evaluator in EVALUATORS.items():
        ok, why = validation_status(evaluator)
        kind = "built-in" if evaluator.builtin else "added"
        when = ("default" if evaluator.default else "with every evaluate" if not evaluator.per_run
                else f"--evaluator {name}")
        print(f"{name:<18} {evaluator.version:<24} {kind:<8} {when}")
        for metric in evaluator.metrics:
            role = metric.role if metric.role != "warn" or ok else "warn -> info"
            print(f"    {metric.name:<30} {role:<12} {metric.label}")
        if not evaluator.builtin:
            print(f"    validation: {why}")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    """paper: write the split's table (and, with --compare, the comparison) under <artifacts>/paper/."""
    from .toolkit import paper

    out_dir = (args.out or paper.PAPER_ROOT).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [root.expanduser() for root in args.runs_root] or [RUNS_ROOT]
    missing = [str(root) for root in roots if not root.is_dir()]
    if missing:
        print(f"editpace paper: no directory {', '.join(missing)}", file=sys.stderr)
        return 2
    theirs = json.loads(args.compare.expanduser().read_text(encoding="utf-8")) if args.compare else None
    package = package_info(roots[0])  # a results package: its own reference, and every run (configs hash elsewhere)
    reference = (args.reference or (theirs or {}).get("reference")
                 or (package or {}).get("references", {}).get(f"{args.model}/{args.split}"))
    common = {"model": args.model, "plain": args.plain, "current_only": not (args.all_records or package),
              "root": roots[0], "extra_roots": tuple(roots[1:]), "reference_id": reference}
    table = paper.paper_tables(args.split, **common)
    target = out_dir / f"{args.split}_tables.json"
    target.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(table['runs'])} runs of {args.split} ({args.model}), subsets {table['subset_sizes']} -> {target}")
    if theirs is None:
        return 0
    old = paper.paper_tables(args.split, positions=paper.OLD_POSITIONS, **common)
    report = paper.compare(table, theirs, old)
    report_path = out_dir / f"{args.split}_compare.json"
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"compared {report['values_compared']} values with {args.compare}: {report['equal']} equal, "
          f"{len(report['old_position'])} differ only by the old lower-bound position, "
          f"{len(report['reference_self_pvc'])} are the reference's PVC against itself, "
          f"{len(report['different'])} different; runs only in the paper {len(report['runs_only_in_paper'])}, "
          f"only in the toolkit {len(report['runs_only_in_toolkit'])} -> {report_path}")
    return 1 if report["different"] else 0


def cmd_pack(args: argparse.Namespace) -> int:
    """pack: a results package of the runs the tables name (and --run, --split) under --out."""
    from .toolkit.pack import PackError, pack

    roots = [root.expanduser() for root in args.runs_root] or [RUNS_ROOT]
    missing = [str(path) for path in [*roots, *args.table] if not path.exists()]
    if missing:
        print(f"editpace pack: no {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        info = pack(args.out.expanduser(), roots, tables=[t.expanduser() for t in args.table], run_ids=set(args.run),
                    split=args.split, model=args.model)
    except PackError as error:
        print(f"editpace pack: {error}", file=sys.stderr)
        return 1
    samples = sum(run["samples"] for run in info["runs"])
    print(f"{info['runs_count']} runs, {samples} images' results, references {info['references']}, "
          f"{len(info['same_id_other_content'])} run id(s) with other content in a later root -> {args.out}")
    return 0


def cmd_sets(args: argparse.Namespace) -> int:
    """sets: one line per imported set."""
    names = sorted(custom_sets())
    if not names:
        print("no imported sets (editpace import-set makes one)")
    for name in names:
        info = set_info(name)
        version = f"  version {info['version']}" if info.get("version") else ""
        print(f"{name:<20} {info['edits']:>5} edits  {info.get('kind', '?'):<6} {info.get('source', '')}{version}  "
              f"manifest {info['manifest_sha256'][:6]}  imported {info.get('imported', '?')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="editpace", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"editpace {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    gpus = argparse.ArgumentParser(add_help=False)
    gpus.add_argument("--gpus", metavar="0,1", help="the GPUs to use (default: every visible one)")
    gated = argparse.ArgumentParser(add_help=False)
    gated.add_argument("--skip-preflight", action="store_true",
                       help="run variants whose CPU preflight has problems anyway (one WARNING line each)")
    selection = argparse.ArgumentParser(add_help=False, parents=[gpus])
    selection.add_argument("--method", required=True,
                           help="method[:variant] list, or 'all' (every method of --model; frozen variants are left out: "
                                "name them to run them)")
    selection.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS),
                           help="which model 'all' refers to; named methods know their model")
    selection.add_argument("--split", required=True, choices=sorted(all_splits()),
                           help="a split of GEdit-Bench, or a set made with import-set")
    selection.add_argument("--all-variants", action="store_true", help="every variant, not only the representative")
    evaluators = argparse.ArgumentParser(add_help=False)
    evaluators.add_argument("--evaluator", default=DEFAULT_EVALUATORS,
                            help=f"comma list from {', '.join(n for n, e in EVALUATORS.items() if e.per_run)} "
                                 f"(default {DEFAULT_EVALUATORS})")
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
    mat.add_argument("--runs-root", type=Path, help=f"run records to read (default {RUNS_ROOT})")
    mat.set_defaults(func=cmd_matrix)
    chk = sub.add_parser("check", help="CPU preflight of the built configs")
    chk.add_argument("--method", default="all",
                     help="method[:variant] list (a method alone: all its variants), or 'all' (default; frozen "
                          "variants are left out: name them to check them)")
    chk.add_argument("--model", choices=sorted(MODELS), help="only this model's methods with 'all'")
    chk.set_defaults(func=cmd_check)
    sub.add_parser("run", parents=[selection, gated], help="generate the images of the methods on a split"
                   ).set_defaults(func=cmd_run, gate=gate_run, lock=True)
    sub.add_parser("evaluate", parents=[selection, evaluators], help="score passed runs against D0"
                   ).set_defaults(func=cmd_evaluate, lock=True)
    sub.add_parser("all", parents=[selection, evaluators, gated], help="run, evaluate, then report"
                   ).set_defaults(func=cmd_all, gate=gate_run, lock=True)
    sub.add_parser("report", help="one table of every passed run").set_defaults(func=cmd_report)
    exp = sub.add_parser("export", help="the results as CSV files")
    exp.add_argument("--out", type=Path, default=artifacts_root() / "export", help="output folder")
    exp.set_defaults(func=cmd_export)
    imp = sub.add_parser("import-set", help="make your own photos and instructions a split (CPU only)")
    imp.add_argument("--name", required=True, help="the split name: lower-case letters, digits, _ or -")
    imp.add_argument("--dir", type=Path, help="folder with the photos and instructions.jsonl")
    imp.add_argument("--image", type=Path, help="one photo (with --instruction)")
    imp.add_argument("--instruction", help="the edit for --image")
    imp.add_argument("--json", type=Path, help="a benchmark's JSON (list, or object keyed by id) or JSONL of edits")
    imp.add_argument("--image-root", type=Path, help="with --json: folder the image paths start from (default: the "
                                                    "file's folder)")
    imp.add_argument("--hf", type=Path, help="a Hugging Face dataset saved with save_to_disk")
    imp.add_argument("--hf-split", help="with --hf: the split of a DatasetDict")
    for field, default in (("image", "image"), ("instruction", "instruction"), ("id", "id"), ("task", "task_type")):
        imp.add_argument(f"--{field}-field", help=f"with --json / --hf: the field or column of the {field} "
                                                  f"(default {default}; dots reach into nested objects)")
    imp.add_argument("--limit", type=int, help="import only the first N edits")
    imp.add_argument("--version", help="a label for this version of the set, kept in set.json (e.g. v1, 2026-12)")
    imp.add_argument("--task-type", help="task type for edits that name none (default custom)")
    imp.add_argument("--replace", action="store_true", help="import over an existing set of that name")
    imp.set_defaults(func=cmd_import_set)
    sub.add_parser("sets", help="the imported sets").set_defaults(func=cmd_sets)
    pap = sub.add_parser("paper", help="the paper's table of one split, recomputed read-only from the raw files")
    pap.add_argument("--split", required=True, choices=sorted(all_splits()))
    pap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    pap.add_argument("--plain", default="uniform_steps", help="the plain step reduction of the same-speed comparison")
    pap.add_argument("--all-records", action="store_true",
                     help="every passed run, not only the configs the registry builds now (as the paper's script)")
    pap.add_argument("--compare", type=Path, help="a paper table JSON (tables/<split>_tables.json) to match against")
    pap.add_argument("--runs-root", type=Path, action="append", default=[],
                     help="run records to read (repeatable; the first gives the reference; default the project's)")
    pap.add_argument("--reference", metavar="RUN_ID", help="the reference run, e.g. screen/d0/default-9c10129efa "
                                                          "(default: the D0 the registry builds now; with --compare, "
                                                          "the table's own reference)")
    pap.add_argument("--out", type=Path, help="output folder (default <artifacts>/paper)")
    pap.set_defaults(func=cmd_paper)
    pk = sub.add_parser("pack", help="the per-image results of chosen runs, without images, for rebuilding tables")
    pk.add_argument("--out", type=Path, required=True, help="the package folder (new or empty)")
    pk.add_argument("--runs-root", type=Path, action="append", default=[],
                    help="run records to read (repeatable; a run is taken from the first root that has it; "
                         "default the project's)")
    pk.add_argument("--table", type=Path, action="append", default=[],
                    help="a table JSON: every run it names, its reference too; copied into the package")
    pk.add_argument("--run", action="append", default=[], metavar="RUN_ID", help="one more run (repeatable)")
    pk.add_argument("--split", choices=sorted(all_splits()), help="every passed run of this split")
    pk.add_argument("--model", choices=sorted(MODELS), help="with --split: only this model's runs")
    pk.set_defaults(func=cmd_pack)
    jud = sub.add_parser("judge", help="judge cards: list, test, validate").add_subparsers(dest="judge_command",
                                                                                         required=True)
    jud.add_parser("list", help="every judge card and its validation").set_defaults(func=cmd_judge_list)
    jt = jud.add_parser("test", parents=[gpus], help="read a reply with a card (--reply), or run it on one edit")
    jt.add_argument("name")
    jt.add_argument("--reply", help="a reply text to read with the card (CPU only)")
    jt.add_argument("--image", type=Path, help="the input image (runs the judge on a GPU)")
    jt.add_argument("--edited", type=Path, help="the edited image")
    jt.add_argument("--instruction")
    jt.add_argument("--task", help="the edit's task type, which picks the card's template")
    jt.set_defaults(func=cmd_judge_test)
    jv = jud.add_parser("validate", parents=[gpus], help="the card on VCReward-Bench, then its gate result")
    jv.add_argument("name")
    jv.add_argument("--export-dir", type=Path, help="VCReward-Bench as export_vcreward.py wrote it "
                                                   "(default EDITPACE_VCREWARD or ~/data/vcreward_export)")
    jv.add_argument("--limit", type=int, help="only N pairs spread over all tasks (a quick look; the gate wants all 3,506)")
    jv.add_argument("--from-raw", action="store_true", help="only summarize the raw judgements already there")
    jv.set_defaults(func=cmd_judge_validate, lock=True)
    sub.add_parser("evaluators", help="every evaluator, its metrics and their part in the verdict").set_defaults(
        func=cmd_evaluators)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a long run writes its progress to a log file line by line
        sys.stdout.reconfigure(line_buffering=True)
    try:
        check_names(args)
    except UnknownName as exc:
        print(f"editpace {args.command}: {exc}", file=sys.stderr)
        return 2
    note_frozen(args)
    if getattr(args, "gate", None) is not None:  # CPU only and reads no run state: a refusal never takes the lock
        try:
            args.gate(args)
        except PreflightRefused as exc:
            sys.stdout.flush()
            print(f"editpace {args.command}: {exc}", file=sys.stderr)
            return 2
    try:
        if getattr(args, "lock", False):
            with toolkit_lock():
                return args.func(args)
        return args.func(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:  # a missing environment, D0 not run, a bad GPU list
        print(f"editpace {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
