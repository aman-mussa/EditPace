"""Run records: which method/variant ran on which split, where, and how it went.

A run lives at ``<artifacts>/runs/<split>/<method>/<variant>-<hash10>``.
The hash covers the whole generated config, so changed parameters always get
a new directory and old results are never reused for them.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal

from ..common import load_json, read_jsonl, sha256_file, stable_seed, write_json, write_jsonl
from .examples import EXAMPLES_PATH, SPLIT as EXAMPLES_SPLIT, write_examples_manifest
from .method import all_methods, build_config, config_hash, get_variant
from .models import DEFAULT_MODEL, get_model
from .paths import DATA, PACKAGE, artifacts_root
from .sets import SET_MODELS, custom_sets
from .taxonomy import frozen
from .validate import Issue, preflight

RUNS_ROOT = artifacts_root() / "runs"
DATASET_MANIFEST = DATA / "gedit_bench.jsonl"
RECORD_FILE = "toolkit_run.json"

# toolkit split -> (manifest path, split name inside that manifest)
SPLITS: dict[str, tuple[Path, str]] = {
    "examples": (artifacts_root() / "examples.jsonl", EXAMPLES_SPLIT),
    "screen": (DATASET_MANIFEST, "screen"),
    "confirm": (DATASET_MANIFEST, "confirm"),
    "final": (DATASET_MANIFEST, "final"),
}

# Seed repeats: the confirmation samples with the per-sample seeds derived from another sampling seed
# (the dataset manifest uses 2511). Their manifests are written on demand next to the examples manifest.
SEED_SPLITS: dict[str, int] = {"confirm_seed2": 2512, "confirm_seed3": 2513}
SPLITS.update({name: (artifacts_root() / f"{name}.jsonl", "confirm") for name in SEED_SPLITS})

Status = Literal["pending", "running", "passed", "failed"]


@dataclass(frozen=True)
class RunRecord:
    """toolkit_run.json. ``record_dir`` holds the record, its config and logs; ``run_dir`` holds the outputs, the same
    folder except for an ``external`` run (history.py: an imported run whose outputs stay where they were). ``resumed``
    asks the runner for --resume; ``limit`` keeps the first samples only."""

    run_id: str
    method: str
    variant: str
    split: str
    config_hash: str
    config_path: str
    run_dir: str
    record_dir: str
    gpus: tuple[int, ...]
    status: Status = "pending"
    resumed: bool = False
    started: str | None = None
    finished: str | None = None
    git_commit: str = "unknown"
    external: bool = False
    limit: int | None = None
    model: str = DEFAULT_MODEL

    def with_status(self, status: Status, **changes) -> "RunRecord":
        return replace(self, status=status, **changes)


def all_splits() -> dict[str, tuple[Path, str]]:
    """SPLITS plus every imported set (toolkit/sets.py), whose split name inside its manifest is its own name."""
    return {**SPLITS, **{name: (path, name) for name, path in custom_sets().items() if name not in SPLITS}}


def is_set(split: str) -> bool:
    """An imported set rather than a split of the dataset."""
    return split not in SPLITS and split in custom_sets()


def split_manifest(split: str) -> tuple[Path, str]:
    """The manifest of a toolkit split and the split name inside it, writing the manifest first when it is generated."""
    splits = all_splits()
    if split not in splits:
        raise KeyError(f"Unknown split {split!r}; choose from {sorted(splits)}")
    path, name = splits[split]
    if split == "examples":  # always rebuilt, so an edited examples.json is what runs
        write_examples_manifest(EXAMPLES_PATH, DATASET_MANIFEST, path)
    elif split in SEED_SPLITS and not path.exists():
        write_seed_manifest(DATASET_MANIFEST, path, name, SEED_SPLITS[split])
    return path, name


def write_seed_manifest(source: Path, target: Path, split: str, sampling_seed: int) -> None:
    """The rows of `split` in `source` with each sample's seed re-derived from `sampling_seed`."""
    rows = [{**row, "seed": stable_seed(row["key"], sampling_seed)}
            for row in read_jsonl(source) if split in row["splits"]]
    target.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(target, rows)


def run_dir_for(method: str, variant: str, split: str, chash: str, root: Path = RUNS_ROOT) -> Path:
    name = f"{variant}-{chash[:10]}"
    if split == "examples":  # the examples are part of the run's identity: editing one re-runs every method
        name += "-ex" + sha256_file(EXAMPLES_PATH)[:6]
    elif is_set(split):  # so is an imported set: other photos under the same name start new runs
        name += "-set" + sha256_file(custom_sets()[split])[:6]
    return Path(root) / split / method / name


def load_record(record_dir: Path) -> RunRecord | None:
    path = Path(record_dir) / RECORD_FILE
    if not path.exists():
        return None
    data = load_json(path)
    data["gpus"] = tuple(data.get("gpus", ()))
    for key in ("run_dir", "record_dir", "config_path"):  # relative in a results package (pack.py): to the record
        if data.get(key) and not Path(data[key]).is_absolute():
            data[key] = str((Path(record_dir) / data[key]).resolve())
    known = {item.name for item in fields(RunRecord)}  # a record written by an older release may hold more fields
    return RunRecord(**{key: value for key, value in data.items() if key in known})


def save_record(record: RunRecord) -> None:
    write_json(Path(record.record_dir) / RECORD_FILE, asdict(record))


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PACKAGE, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _expand(refs: list[str], all_variants: bool, model: str | None) -> list[tuple[str, str]]:
    """(method, variant) pairs for the refs, frozen ones included: a method gives its representative, or every variant
    with ``all_variants``."""
    chosen = []
    names = list(all_methods(model)) if refs == ["all"] else refs
    for ref in names:
        method, variant = get_variant(ref)
        if ":" in ref:
            chosen.append((method.name, variant.name))
        elif all_variants:
            chosen.extend((method.name, v.name) for v in method.variants)
        else:
            chosen.append((method.name, method.representative.name))
    return chosen


def _frozen(pairs: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """The frozen pairs. One whose config does not build counts as not frozen: it stays selected, so the preflight
    gate and check report it (``refused build_config``) instead of a traceback here."""
    methods = all_methods()
    cold = set()
    for name, variant in pairs:
        try:
            if frozen(methods[name], methods[name].variant(variant)) is not None:
                cold.add((name, variant))
        except Exception:  # noqa: BLE001 - a config that does not build: validate.preflight reports it
            pass
    return cold


def select_variants(refs: list[str], all_variants: bool, model: str | None = DEFAULT_MODEL) -> list[tuple[str, str]]:
    """(method, variant) pairs for the refs; ``all`` means every method of ``model`` (every model for None) without
    its frozen variants (frozen_left_out; taxonomy.frozen_reason). A method or method:variant named explicitly is
    selected even when it is frozen."""
    chosen = _expand(refs, all_variants, model)
    if refs != ["all"]:
        return chosen
    cold = _frozen(chosen)
    return [pair for pair in chosen if pair not in cold]


def frozen_left_out(refs: list[str], all_variants: bool, model: str | None = DEFAULT_MODEL) -> list[tuple[str, str]]:
    """The frozen (method, variant) pairs ``all`` leaves out of select_variants; none for named methods."""
    if refs != ["all"]:
        return []
    chosen = _expand(refs, all_variants, model)
    cold = _frozen(chosen)
    return [pair for pair in chosen if pair in cold]


def summary_passed(record: RunRecord) -> bool:
    summary = Path(record.run_dir) / "results" / "summary.json"
    return summary.exists() and load_json(summary).get("status") == "passed"


def _plan_one(method_name: str, variant_name: str, split: str, root: Path, commit: str,
              suffix: str = "", limit: int | None = None) -> RunRecord | None:
    """The record still to run for one variant on ``split``: a new one (its directory and config written), or an
    unfinished one marked ``resumed``; None when it has passed."""
    method, variant = get_variant(f"{method_name}:{variant_name}")
    config = build_config(method, variant)
    chash = config_hash(config)
    directory = run_dir_for(method_name, variant_name, split, chash, root)
    directory = directory.with_name(directory.name + suffix)
    existing = load_record(directory)
    if existing is not None and existing.status == "passed":
        return None
    if existing is not None and summary_passed(existing):
        save_record(existing.with_status("passed"))  # its scheduler died after the run itself finished
        return None
    if existing is not None:
        return existing.with_status("pending", resumed=True, git_commit=commit)
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    write_json(config_path, config)
    return RunRecord(
        run_id=str(directory.relative_to(root)), method=method_name, variant=variant_name, split=split,
        config_hash=chash, config_path=str(config_path), run_dir=str(directory), record_dir=str(directory),
        gpus=(), git_commit=commit, limit=limit, model=method.model,
    )


def references(selected: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Each selected model's reference variant (its D0) that is not selected itself: every score is a comparison with
    it on the same photos."""
    methods = all_methods()
    models = sorted({methods[name].model for name, _ in selected})
    refs = [tuple(get_model(model).reference.partition(":")[::2]) for model in models]
    return [ref for ref in refs if ref not in selected]


def check_set_models(pairs: list[tuple[str, str]], split: str) -> None:
    """ValueError when an imported set is asked of a model that cannot run one (sets.SET_MODELS)."""
    if not is_set(split):
        return
    methods = all_methods()
    other = sorted({methods[name].model for name, _ in pairs} - SET_MODELS)
    if other:
        raise ValueError(f"split {split!r} is an imported set, which runs on {', '.join(sorted(SET_MODELS))} only, "
                         f"not {', '.join(other)} (FLUX.3 needs captions cached from GEdit-Bench)")


def planned_variants(refs: list[str], split: str, all_variants: bool = False,
                     model: str = DEFAULT_MODEL) -> list[tuple[str, str]]:
    """Every (method, variant) plan_runs would plan for, the models' references included, whether or not it has
    passed."""
    selected = select_variants(refs, all_variants, model)
    return selected + references(selected)


def preflight_issues(pairs: list[tuple[str, str]]) -> list[tuple[str, list[Issue] | Exception]]:
    """(method:variant, its CPU preflight issues, or the exception the preflight raised) for each pair whose preflight
    is not empty; validate.failures picks the problems (every kind but the informational not_checked)."""
    methods, found = all_methods(), []
    for name, variant_name in pairs:
        ref = f"{name}:{variant_name}"
        try:
            issues = preflight(methods[name], methods[name].variant(variant_name))
        except Exception as exc:  # noqa: BLE001 - preflight reports problems as issues; this is a bug in it
            found.append((ref, exc))
            continue
        if issues:
            found.append((ref, issues))
    return found


def plan_runs(refs: list[str], split: str, all_variants: bool = False, root: Path = RUNS_ROOT,
              model: str = DEFAULT_MODEL) -> list[RunRecord]:
    """Records still to run: new ones, plus failed or interrupted ones marked ``resumed``. Each model's D0 comes first
    (references). A model that cannot run an imported set raises ValueError. ``editpace run`` checks
    planned_variants with preflight_issues first."""
    commit = _git_commit()
    selected = select_variants(refs, all_variants, model)
    check_set_models(selected, split)
    return [record for name, variant in references(selected) + selected
            if (record := _plan_one(name, variant, split, root, commit)) is not None]
