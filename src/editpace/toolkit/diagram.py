"""Compute-grid helpers for method diagrams (one column per step, one row per branch).

Cell codes: F full · S skipped · R reused cache · T forecast · P partial tokens ·
L low-res draft · N analytic no-edit flow · Q 8-bit · U split across GPUs.
"""
from __future__ import annotations

from typing import Any


def rep(code: str, n: int) -> str:
    """``n`` cells of one code."""
    return code * n


def cyc(n: int, warm: str, unit: str) -> str:
    """``n`` cells: ``warm`` once, then ``unit`` repeated (``cyc(40, "FFFF", "FPP")``: four full steps, then one full
    step in every three)."""
    return (warm + unit * (n // max(1, len(unit)) + 1))[:n]


def span(n: int, ranges: list[tuple[int, int]], on: str, off: str) -> str:
    """``n`` cells: ``on`` for the steps inside one of the [start, end) ranges, ``off`` for the others."""
    return "".join(on if any(a <= i < b for a, b in ranges) else off for i in range(n))


def grid(steps: int, cond: str, uncond: str | None = None, *, note: str = "", illustrative: bool = False,
         labels: tuple[str, str] = ("positive branch", "negative branch"), split: int = 1) -> dict[str, Any]:
    """A method's ``diagram``: the positive branch's row, and the negative branch's when ``uncond`` is given.
    ``illustrative`` marks a typical schedule rather than the exact one (the page says so); ``split`` is the number of
    GPUs the rows are spread across."""
    rows = [{"label": labels[0], "cells": cond, "split": split}]
    if uncond is not None:
        rows.append({"label": labels[1], "cells": uncond, "split": split})
    return {"steps": steps, "rows": rows, "illustrative": illustrative, "note": note}
