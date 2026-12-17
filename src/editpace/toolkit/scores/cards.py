"""Every judge card (toolkit/judge_cards.py) as an evaluator: write a card, and ``--evaluator <name>`` runs it.

A card's evaluator writes three run-level numbers, named by its ``metric_prefix`` (default: its name):

- ``<prefix>_mean``: the mean of its per-image scores;
- ``<prefix>_delta``: the paired difference against D0, with the photo-level interval;
- ``<prefix>_parse_failures``: the share of replies whose scores could not be read.

``<prefix>_delta`` is declared ``warn``, so it takes part in the verdict only while the card's validation result clears
the gate (evaluators.validation_status); until then it is info. A card is never in the default evaluator list. A card
that does not load stops the import with its CardError, naming the file and what to fix.
"""
from __future__ import annotations

import hashlib
import statistics
from pathlib import Path
from typing import Any

from ...common import read_jsonl
from ..evaluators import (
    Evaluator, Metric, Row, Validation, _script_sha256, _weights_sha256, paired_interval, register_evaluator,
)
from ..judge_cards import JudgeCard, find_cards
from ..paths import judge_models
from ..runner import VENV_PYTHON
from ..runs import RunRecord, split_manifest
from ..stats import LEVEL

SCRIPT = ("-m", "editpace.jobs.run_judge")


def model_path(card: JudgeCard) -> Path:
    """The card's model: an absolute path (``~`` expanded), or a folder under the judge models folder."""
    path = Path(card.model).expanduser()
    return path if path.is_absolute() else judge_models() / card.model


def judged(card: JudgeCard, record: RunRecord) -> tuple[dict[str, float], int]:
    """The run's per-sample scores from this card (parsed replies only), and how many replies did not parse. Rows
    written before cards existed keep the score in ``mean``."""
    rows = read_jsonl(Path(record.run_dir) / "results" / "local_judge" / f"{card.tag}.jsonl")
    scores = {row["sample_id"]: float(row["score"] if "score" in row else row["mean"])
              for row in rows if row.get("parse_ok")}
    return scores, sum(not row.get("parse_ok") for row in rows)


def card_evaluator(card: JudgeCard) -> type:
    """The evaluator class of one card."""
    prefix = card.prefix

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        model = model_path(card)
        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731
        return {"card": str(card.path), "card_sha256": digest(card.path),
                "prompt_sha256": [digest(path) for path in card.prompt_files],
                "model": str(model), "model_sha256": _weights_sha256(model), "script_sha256": _script_sha256("run_judge.py")}

    def commands(self, records: list[RunRecord], reference: RunRecord, gpu: int | None) -> list[list[str]]:
        manifest, _ = split_manifest(reference.split)
        argv = [str(VENV_PYTHON["judge"]), *SCRIPT, "--card", str(card.path), "--model", str(model_path(card)),
                "--manifest", str(manifest)]
        for record in records:
            argv += ["--run", record.run_dir]
        return [argv]

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        mine, failures = judged(card, record)
        total = len(mine) + failures
        if not total:
            return []
        rows: list[Row] = [{"metric": f"{prefix}_parse_failures", "sample_id": None, "value": failures / total,
                            "n": total}]
        if mine:
            rows.append({"metric": f"{prefix}_mean", "sample_id": None, "value": statistics.fmean(mine.values()),
                         "n": len(mine)})
        if reference is not None:
            ref, _ = judged(card, reference)
            paired = sorted(set(mine) & set(ref))
            if paired:
                rows.append(paired_interval(f"{prefix}_delta", paired, [mine[s] - ref[s] for s in paired], record,
                                            reference))
        return rows

    return type(f"Card_{card.name}", (Evaluator,), {
        "name": card.name, "title": card.title, "measures": card.measures or f"{card.title}: one score per image",
        "how": card.how or f"judge card {card.path.name}; paired against D0, {int(LEVEL * 100)} % photo bootstrap",
        "noise": "agreement with experts: its VCReward-Bench validation; info only until it passes",
        "added": "judge card", "venv": "judge", "needs_gpu": True, "scores_reference": True, "version": card.version,
        "metrics": (Metric(f"{prefix}_mean", f"{card.title} mean", "higher"),
                    Metric(f"{prefix}_delta", f"{card.title} − D0", "higher", interval=True, role="warn",
                           key=prefix),
                    Metric(f"{prefix}_parse_failures", f"{card.title} replies not parsed", "lower")),
        "validation": Validation(card.validation_result, card.validation_rule),
        "card": card, "setup": setup, "commands": commands, "collect": collect,
    })


CARDS = find_cards()
for _card in CARDS.values():
    register_evaluator(card_evaluator(_card))
