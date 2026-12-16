"""Run evaluators over passed runs and store their rows.

Each evaluator processes the not-yet-evaluated runs of one split in a single
batch (judges load their model once). Runs whose rows an older version of the
evaluator's rule made are only collected again from their raw outputs; no
judge runs for them. GPU evaluators wait for a free GPU before every
command they launch; in-process ones (speed, judge reliability) need none.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..analysis.pairing import caption_mismatches
from ..common import read_jsonl
from .evaluators import EVALUATORS, row_version, undeclared_metrics
from .gpus import wait_free
from .method import build_config, config_hash, get_variant
from .results import ResultsStore
from .runner import run_command as _run
from .models import DEFAULT_MODEL, get_model
from .runs import RUNS_ROOT, RunRecord, select_variants, load_record, run_dir_for


def current_record(method: str, variant: str, split: str, root: Path = RUNS_ROOT) -> RunRecord | None:
    """The passed record for the method's *current* parameters, if any."""
    m, v = get_variant(f"{method}:{variant}")
    record = load_record(run_dir_for(method, variant, split, config_hash(build_config(m, v)), root))
    return record if record is not None and record.status == "passed" else None


def find_records(refs: list[str], split: str, all_variants: bool = False, root: Path = RUNS_ROOT,
                 model: str = DEFAULT_MODEL) -> list[RunRecord]:
    """The passed records of the current parameters of the selected variants (runs.select_variants) on ``split``."""
    return [r for name, variant in select_variants(refs, all_variants, model)
            if (r := current_record(name, variant, split, root)) is not None]


def reference_record(split: str, root: Path = RUNS_ROOT, model: str = DEFAULT_MODEL) -> RunRecord:
    """The model's passed reference run (its D0) on the split."""
    method, _, variant = get_model(model).reference.partition(":")
    record = current_record(method, variant, split, root)
    if record is None:
        raise RuntimeError(f"No passed {method} run on split {split!r}; "
                           f"run `editpace run --method {method} --split {split}` first")
    return record


def check_same_prompts(record: RunRecord, reference: RunRecord) -> None:
    """A run is compared with its reference only if every shared sample was generated from the same prompt."""
    rows = [{row["sample_id"]: row for row in read_jsonl(Path(r.run_dir) / "results" / "inference.jsonl")
             if row.get("status") == "passed"} for r in (record, reference)]
    changed = caption_mismatches(rows[1], rows[0])
    if changed:
        raise ValueError(f"{record.run_id} and its reference {reference.run_id} were generated from different "
                         f"captions for {len(changed)} samples ({changed[:5]}); rerun one of them from the same cache")


def evaluate(records: list[RunRecord], reference: RunRecord, names: list[str], store: ResultsStore,
             gpus: tuple[int, ...], run_command: Callable[[list[str], int | None], None] = _run,
             wait: Callable[[tuple[int, ...]], None] = wait_free) -> None:
    """Run each evaluator in ``names`` over ``records`` and store its rows; commands run on the first of ``gpus``."""
    for record in records:  # before any evaluator: speed, fidelity and the judges all compare with the reference
        check_same_prompts(record, reference)
    for name in names:
        evaluator = EVALUATORS[name]
        versions = {row["run_id"]: row_version(name, row) for row in store.rows(lambda row: row["evaluator"] == name)}
        # A run without rows runs the evaluator's commands (the judge) as before. A run whose rows an older rule made
        # is only collected again from its raw outputs: a new rule never runs a judge again.
        pending = [r for r in records if r.run_id not in versions]
        stale = [r for r in records if r.run_id in versions and versions[r.run_id] != evaluator.version]
        if evaluator.scores_reference and reference.run_id not in versions and pending:
            pending = [reference] + [r for r in pending if r.run_id != reference.run_id]
        if not pending and not stale:
            continue
        gpu = gpus[0] if evaluator.needs_gpu else None
        for argv in evaluator.commands(pending, reference, gpu) if pending else []:
            if gpu is not None:
                wait((gpu,))  # re-checked before every launch: another user may have taken the GPU meanwhile
            run_command(argv, gpu)
        stamp = evaluator.stamp(reference)
        for record in pending + stale:
            rows = evaluator.collect(record, reference)
            undeclared = undeclared_metrics(evaluator, rows)
            if undeclared:  # export and the page know a metric only from its declaration
                raise ValueError(f"evaluator {name} wrote run-level metrics it does not declare: {undeclared}")
            store.add(record.run_id, name, rows, **stamp)
