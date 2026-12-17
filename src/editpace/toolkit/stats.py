"""Paired statistics and the equivalence verdict shared by every report.

Spec 4.3: paired comparison, bootstrap, 90 % interval, margin delta = 0.2 on
the EditScore overall score. The spec resampled samples; now the
evaluators resample photos instead, because every benchmark photo appears twice
(a Chinese and an English instruction) and the two samples are not independent.

* equivalent - the 90 % interval lies inside [-delta, +delta];
* worse      - the interval lies entirely below 0 and the estimate is below -delta/2;
* uncertain  - anything else.

Secondary metrics never change the verdict; one whose interval lies
entirely below 0 adds a warning.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Hashable, Literal, Sequence

LEVEL = 0.90
DELTA = 0.2
RESAMPLES = 2000

Interval = tuple[float, float, float]  # (estimate, low, high)


def paired_bootstrap_ci(diffs: list[float], level: float = LEVEL, resamples: int = RESAMPLES,
                        seed: int = 0, clusters: Sequence[Hashable] | None = None,
                        positions: tuple[int, int] | None = None) -> Interval:
    """Percentile bootstrap interval of the mean paired difference.

    `clusters` gives one label per difference; differences with the same label are drawn together
    (cluster bootstrap). Without it every difference is its own cluster.

    The bounds are the sorted resampled means at positions round(tail * resamples) and round((1 - tail) * resamples)
    (at 90 % and 2000 resamples: 100 and 1900). Earlier the lower position was int(tail * resamples), which
    floating point made 99 (0.05 is stored as 0.0499...), a lower bound one position too low.
    """
    if not diffs:
        raise ValueError("No paired differences")
    if clusters is None:
        groups = [[diff] for diff in diffs]
    elif len(clusters) != len(diffs):
        raise ValueError(f"{len(clusters)} cluster labels for {len(diffs)} paired differences")
    else:
        by_label: dict[Hashable, list[float]] = {}
        for label, diff in zip(clusters, diffs):
            by_label.setdefault(label, []).append(diff)
        groups = list(by_label.values())
    mean = statistics.fmean(diffs)
    rng = random.Random(seed)
    n = len(groups)
    boot = sorted(statistics.fmean(diff for _ in range(n) for diff in groups[rng.randrange(n)])
                  for _ in range(resamples))
    first, last = positions or ci_positions(level, resamples)  # positions: only to reproduce older numbers
    low, high = boot[first], boot[last]
    return mean, low, high


def ci_positions(level: float, resamples: int) -> tuple[int, int]:
    """The positions of the interval's bounds among the sorted resampled means (paired_bootstrap_ci)."""
    tail = (1 - level) / 2
    return round(tail * resamples), min(resamples - 1, round((1 - tail) * resamples))


@dataclass(frozen=True)
class Verdict:
    label: Literal["equivalent", "uncertain", "worse"]
    warnings: list[str] = field(default_factory=list)


def verdict(primary: Interval, secondaries: dict[str, Interval], delta: float = DELTA) -> Verdict:
    """The label of the primary interval and the names of the secondary metrics that warn (module docstring)."""
    estimate, low, high = primary
    if low >= -delta and high <= delta:
        label = "equivalent"
    elif high < 0 and estimate < -delta / 2:
        label = "worse"
    else:
        label = "uncertain"
    warnings = [name for name, (_, _, sec_high) in secondaries.items() if sec_high < 0]
    return Verdict(label, warnings)
