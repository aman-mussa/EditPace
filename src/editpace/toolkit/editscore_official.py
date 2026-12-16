"""EditScore scores combined as in the official ``editscore`` package (``EditScore.evaluate``).

The judge answers two prompts, each with a ``"score"`` list on a 0-25 scale:

* the editing prompt (input image + edited image): ``[prompt following, consistency]``;
* the perceptual-quality prompt (edited image only): ``[naturalness, artifacts]``.

The official package divides every number by 2.5 and computes ``SC = min(editing scores)``,
``PQ = min(perceptual scores)`` and ``O = sqrt(SC * PQ)``; it reports ``prompt_following`` and
``consistency`` as the two editing scores and ``perceptual_quality`` as ``PQ``.

Earlier, ``jobs/run_editscore.py`` stored the first perceptual number
(naturalness) as ``perceptual_quality`` and used it in ``overall``. The stored raw answers
(``sc_raw``, ``pq_raw``) contain both numbers, so every stored row can be re-scored here without
running the judge again. This module has no dependencies outside the standard library, so the
other scripts can load it from its file path.
"""
from __future__ import annotations

import math
import re

SCORE_RANGE = 25
DIMENSIONS = ("overall", "prompt_following", "consistency", "perceptual_quality")
_SCORE_LIST = re.compile(r'"score"\s*:\s*\[([^\]]*)\]')
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_TOLERANCE = 1e-6


def answer_scores(raw: str | None) -> list[float] | None:
    """Numbers of the last ``"score"`` list of a judge answer, on 0-10; None if missing or out of range."""
    lists = _SCORE_LIST.findall(raw or "")
    if not lists:
        return None
    values = [float(number) / (SCORE_RANGE / 10) for number in _NUMBER.findall(lists[-1])]
    if not values or any(not 0 <= value <= 10 for value in values):
        return None
    return values


def _check(row: dict, key: str, value: float, name: str) -> None:
    stored = row.get(key)
    if stored is not None and abs(stored - value) > _TOLERANCE:
        raise ValueError(f"{key} = {stored} is stored but the raw answer gives {name} = {value} "
                         f"(sample {row.get('sample_id')}, seed {row.get('seed')})")


def official_scores(row: dict) -> dict[str, float] | None:
    """The four EditScore dimensions of one judge row as the official package computes them.

    Returns None for rows without a usable answer. Raises ValueError when a value stored in the row
    is not the one that the raw answer gives, which would mean that the raw answer is parsed
    differently from how it was parsed when the row was written.
    """
    if not row.get("parse_ok"):
        return None
    if "pq_raw" not in row:  # no raw answers to re-score (synthetic rows); every judge output file has them
        return {dim: row[dim] for dim in DIMENSIONS if dim in row}
    editing = answer_scores(row.get("sc_raw"))
    perceptual = answer_scores(row.get("pq_raw"))
    if editing is None or len(editing) < 2 or perceptual is None:
        return None
    _check(row, "prompt_following", editing[0], "prompt following")
    _check(row, "consistency", editing[1], "consistency")
    quality = min(perceptual)
    stored = row.get("perceptual_quality")  # naturalness in older files, the official minimum after
    if stored is not None and min(abs(stored - perceptual[0]), abs(stored - quality)) > _TOLERANCE:
        raise ValueError(f"perceptual_quality = {stored} is stored but the raw answer gives naturalness = "
                         f"{perceptual[0]} and minimum = {quality} (sample {row.get('sample_id')}, "
                         f"seed {row.get('seed')})")
    return {"overall": math.sqrt(min(editing) * quality), "prompt_following": editing[0],
            "consistency": editing[1], "perceptual_quality": quality}
