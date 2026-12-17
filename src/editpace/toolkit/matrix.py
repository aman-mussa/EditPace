"""``editpace matrix``: what the registry covers, and what has run, as markdown on stdout.

(a) family x model, the state of one method on every model in one table: per cell the number of registered variants
    (how many of them are frozen, or ``frozen`` when all are: taxonomy.frozen_reason), the categories they cover between
    them, and the splits with a passed run of a current config. The family is taxonomy.family (the method name without
    its model prefix), so teacache, flux_teacache and fluxb_teacache share a row.
(b) per model, every combination of categories at least one variant has, with the variant names for three and four
    categories. Frozen variants (a frozen model's, and those on other weights, the ``weights`` base tag: a distilled
    checkpoint or a LoRA) are left out unless ``include_frozen``: they are no acceleration target.
(c) with run records: per family x model cell, each split with passed runs of the current configs, and how many of
    those variants the verdict calls equivalent, uncertain or worse. The verdict is the one report.py computes for the
    report: stats.verdict on the delta_overall interval the evaluators stored, with the secondary intervals for
    its warnings. A run without a stored delta_overall interval has no verdict; a variant with several current runs on
    a split counts its best.

The passed runs of (a) and (c) are the passed runs of the current configs among the run records ``editpace list``
reads: those under the runs root whose hash is the one the registry builds now (report.current_records). A split counts when at least one of them passed; ``list`` shows one current run per split, so a variant with a
failed and a passed current run on one split can show ``failed`` there. Categories and tags come
from the built configs (toolkit/taxonomy.py), as in ``list``. The tables are built on demand and never committed: a
committed copy with a test that it is current would need regenerating in every method PR, one more file every open PR
edits.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .method import all_methods, build_config
from .models import MODELS
from .report import _by_run, _interval, current_records, warning_keys
from .results import ResultsStore
from .runs import RECORD_FILE, RUNS_ROOT, SPLITS, RunRecord, load_record
from .stats import verdict
from .taxonomy import CATEGORIES, family, frozen_reason, ordered, tags

VERDICTS = ("equivalent", "uncertain", "worse")  # best first


@dataclass(frozen=True)
class Entry:
    """One registered variant and what its built config uses."""

    method: str
    variant: str
    model: str
    family: str
    tags: tuple[str, ...]

    @property
    def ref(self) -> str:
        return f"{self.method}:{self.variant}"

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(tag for tag in self.tags if tag in CATEGORIES)

    @property
    def frozen(self) -> bool:
        return frozen_reason(self.model, self.tags) is not None


def registry() -> list[Entry]:
    return [Entry(name, variant.name, method.model, family(name), tags(build_config(method, variant), method.model))
            for name, method in all_methods().items() for variant in method.variants]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def _joined(names: set[str] | tuple[str, ...]) -> str:
    return "+".join(ordered(set(names))) or "-"


def _split_order(name: str) -> tuple[int, str]:
    order = list(SPLITS)
    return (order.index(name) if name in order else len(order), name)


def _count(found: list[Entry]) -> str:
    """``5``, ``5 (2 frozen)``, or ``5 frozen`` when every one is."""
    cold = sum(entry.frozen for entry in found)
    return f"{len(found)}" + ("" if not cold else " frozen" if cold == len(found) else f" ({cold} frozen)")


def family_table(entries: list[Entry], passed: Iterable[RunRecord] = ()) -> list[str]:
    """Family x model: variants (frozen ones counted) · categories they cover · splits with a passed current run."""
    cells: dict[tuple[str, str], list[Entry]] = defaultdict(list)
    for entry in entries:
        cells[(entry.family, entry.model)].append(entry)
    cell_of = {entry.method: (entry.family, entry.model) for entry in entries}
    splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in passed:
        splits[cell_of[record.method]].add(record.split)
    rows = []
    for name in sorted({entry.family for entry in entries}):
        row = [name]
        for model in MODELS:
            found = cells.get((name, model), [])
            ran = ", ".join(sorted(splits.get((name, model), ()), key=_split_order)) or "-"
            row.append(f"{_count(found)} · {_joined({c for e in found for c in e.categories})} · {ran}"
                       if found else "")
        rows.append(row)
    return _table(["family", *MODELS], rows)


def combination_tables(entries: list[Entry], include_frozen: bool = False) -> list[str]:
    """Table (b): per model, each combination of categories, its number of variants, and their names for three or
    more categories."""
    lines: list[str] = []
    for model, profile in MODELS.items():
        chosen = [e for e in entries if e.model == model and (include_frozen or not e.frozen)]
        combos: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for entry in chosen:
            combos[entry.categories].append(entry.ref)
        order = sorted(combos, key=lambda combo: (-len(combo), [CATEGORIES.index(tag) for tag in combo]))
        rows = [[_joined(combo), str(len(combos[combo])), ", ".join(sorted(combos[combo])) if len(combo) >= 3 else ""]
                for combo in order]
        lines += ["", f"### {model} · {profile.title}", ""]
        empty = "(no variants: the model is frozen)" if profile.frozen and not include_frozen else "(no variants)"
        lines += _table(["categories", "variants", "names (3 and 4 categories)"], rows) if rows else [empty]
    return lines


def _records(root: Path) -> list[RunRecord]:
    paths = sorted(Path(root).rglob(RECORD_FILE)) if Path(root).is_dir() else []
    return [record for path in paths if (record := load_record(path.parent)) is not None]


def passed_runs(root: Path) -> tuple[list[RunRecord], list[RunRecord]]:
    """Every run record under ``root``, and the passed runs of the current configs among them. Reads only."""
    read = _records(root)
    return read, [r for r in current_records(read, all_methods()) if r.status == "passed"]


def run_cells(entries: list[Entry], root: Path, passed: list[RunRecord]) -> dict[tuple[str, str], str]:
    """(family, model) -> its splits with ``passed`` runs and their verdicts, from toolkit_metrics.jsonl under
    ``root``. Writes nothing."""
    metrics = _by_run(ResultsStore(root).rows(lambda row: row["sample_id"] is None))
    cell_of = {entry.method: (entry.family, entry.model) for entry in entries}
    warn = warning_keys()
    # (family, model) -> split -> method:variant -> each run's (verdict index, has warnings), None for a run without
    # verdict. Keyed by method too: a cell holds several methods (steps and uniform_steps both have an s20).
    ranks: dict[tuple[str, str], dict[str, dict[str, list[tuple[int, bool] | None]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    for record in passed:
        found = metrics.get(record.run_id, {})
        o = _interval(found.get("delta_overall"))
        secondaries = {k: tuple(v) for k, m in warn.items() if (v := _interval(found.get(m)))}
        result = verdict(tuple(o), secondaries) if o else None
        rank = (VERDICTS.index(result.label), bool(result.warnings)) if result else None
        ranks[cell_of[record.method]][record.split][f"{record.method}:{record.variant}"].append(rank)
    cells = {}
    for cell, splits in ranks.items():
        parts = []
        for split in sorted(splits, key=_split_order):
            best = [min((rank for rank in runs if rank is not None), default=None) for runs in splits[split].values()]
            judged = [rank for rank in best if rank is not None]
            counts = [f"{sum(rank[0] == index for rank in judged)} {label}" for index, label in enumerate(VERDICTS)
                      if any(rank[0] == index for rank in judged)]
            warned = sum(rank[1] for rank in judged)
            detail = ", ".join(counts) + (f"; {warned} with warnings" if warned else "")
            parts.append(f"{split} {len(best)}" + (f" ({detail})" if counts else ""))
        cells[cell] = "; ".join(parts)
    return cells


def render(include_frozen: bool = False, runs_root: Path = RUNS_ROOT) -> str:
    entries = registry()
    read, passed = passed_runs(runs_root)
    lines = ["# EditPace matrix", "",
             f"{len({e.method for e in entries})} methods, {len(entries)} variants, built from the registry now.", "",
             "## (a) Families × models", "",
             "Each cell: registered variants (how many are frozen: a frozen model, or other weights) · the categories "
             "they cover between them · the splits with at least one passed run of a current config (the run records "
             "of (c)). ", "",
             *family_table(entries, passed), "",
             "## (b) Category combinations per model", "",
             ("Every variant." if include_frozen else
              "Frozen variants (a frozen model, or other weights: base tag `weights`) left out; `--include-frozen` "
              "keeps them."),
             *combination_tables(entries, include_frozen), "",
             "## (c) Passed runs of the current configs", ""]
    cells = run_cells(entries, runs_root, passed)
    if not cells:
        lines.append(f"No passed run of a current config under {runs_root} ({len(read)} run records read).")
        return "\n".join(lines) + "\n"
    lines += [f"Run records under {runs_root}: {len(read)} read; {len(passed)} passed runs of the configs the registry "
              "builds now. Each split: the variants with such a run (how many the verdict calls "
              "equivalent, uncertain, worse; how many of those have a warning on a secondary metric).", ""]
    families = sorted({name for name, _ in cells})
    lines += _table(["family", *MODELS], [[name, *(cells.get((name, model), "") for model in MODELS)]
                                          for name in families])
    return "\n".join(lines) + "\n"
