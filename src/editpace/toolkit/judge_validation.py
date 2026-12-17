"""`editpace judge validate`: a judge card's agreement with VCReward-Bench's expert labels, and its verdict on the gate.

The card's judge scores both edits of each of VCReward-Bench's 3,506 expert-labelled pairs (run_judge.py --vcreward). The
higher score picks the pair's winner; an equal score or an unreadable reply is no pick. The summary is
jobs/analyze_vcreward.py's own: accuracy over the pairs where the experts pick a side (no pick counts as
wrong), coverage, precision, a pair bootstrap 95 % interval, and the same per task. It is written under the card's
``validation.rule`` into the card's ``validation.result`` file, which evaluators.validation_status reads: the card's
paired difference may warn only while the interval's low end is above 0.561 and the coverage is at least one half.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .judge_cards import JudgeCard
from .paths import artifacts_root

def _analyze_module() -> Any:
    from ..jobs import analyze_vcreward

    return analyze_vcreward


def raw_dir(card: JudgeCard) -> Path:
    """Where the card's raw VCReward judgements go: a raw/ folder beside its result file."""
    return (artifacts_root() / card.validation_result).parent / "raw"


def picks(card: JudgeCard, rows: list[dict[str, Any]]) -> dict[str, str | None]:
    """Pair key -> "A", "B" or None from the card's rows (one per edited image)."""
    scores: dict[str, dict[str, float]] = {}
    for row in rows:
        if row.get("parse_ok"):
            scores.setdefault(row["key"], {})[row["image"]] = row["score"]
    out: dict[str, str | None] = {}
    for key in {row["key"] for row in rows}:
        pair = scores.get(key, {})
        a, b = pair.get("A"), pair.get("B")
        out[key] = None if a is None or b is None else "A" if a > b else "B" if b > a else None
    return out


def summarize(card: JudgeCard, export: Path, raw: Path) -> dict[str, Any]:
    """The rule's summary for the card's rows under ``raw`` against the labels in ``export``."""
    analyze = _analyze_module()
    labels = analyze.read(Path(export) / "labels.jsonl")
    human = {row["key"]: analyze.norm(row["winner"]) for row in labels}
    task = {row["key"]: row["task"] for row in labels}
    rows = [row for path in sorted(Path(raw).glob(f"card_{card.name}*.jsonl")) for row in analyze.read(path)]
    if not rows:
        raise FileNotFoundError(f"no card_{card.name}*.jsonl under {raw}")
    chosen = picks(card, rows)
    result = analyze.summarize({k: chosen.get(k) for k in human if k in chosen}, human, task)
    result["parse_failures"] = sum(not row.get("parse_ok") for row in rows)
    result["replies"] = len(rows)
    return result


def write_result(card: JudgeCard, export: Path, summary: dict[str, Any]) -> Path:
    """Put the summary under the card's rule in its result file, keeping the file's other rules."""
    target = artifacts_root() / card.validation_result
    data = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    labels = [json.loads(line) for line in (Path(export) / "labels.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    data.setdefault("pairs", len(labels))
    data.setdefault("rules", {})[card.validation_rule] = summary
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target
