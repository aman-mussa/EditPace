"""Paper tables from the toolkit itself: one split's runs against D0, read-only (``editpace paper``).

For every passed run of the split (by default only the configs the registry builds now, report.current_records; drift
runs left out) the table gives speed and similarity to D0, and per subset of the split's samples the paired EditScore
differences with their intervals, PVC's net preference, the verdict and its warnings, as the report computes
them (stats.verdict with the warn metrics, evaluators.warning_metrics). Each run that is not plain step reduction is
also compared with the plain step-reduction variant closest to it in speed ("same-speed comparison", ``vs_plain``).

Everything is recomputed from the runs' raw files, never from stored metric rows, so the numbers do not depend on
which rule version last collected them:

- EditScore per sample: EditScore.scores (official_scores on the raw answers, mean over the judge seeds);
- PVC per sample: PVC.judged, taken in sorted sample order;
- speed and PSNR / LPIPS: Speed.collect and Fidelity.collect on the run (they read inference.jsonl and the metric
  files the fidelity step wrote);
- intervals: stats.paired_bootstrap_ci resampling photos (both samples of a photo together), sample ids sorted.

The JSON has the shape of the paper's table files (tables/*_tables.json from tk_tables2_server_script.py) plus a
``meta`` block: the statistics, the bound positions, each evaluator's rule version, the commit and the run filter.
``compare`` matches it against such a file number by number and sorts the differences: equal, differing only through
the interval's lower-bound position (stats.ci_positions corrected it), or different.
"""
from __future__ import annotations

import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

from ..common import read_jsonl
from .evaluators import EDITSCORE_DIMS, EVALUATORS, PVC, Fidelity, Speed
from .evaluation import reference_record
from .method import all_methods
from .paths import DATA, PACKAGE, artifacts_root
from .report import _all_records, current_records, warning_keys
from .runs import RUNS_ROOT, RunRecord, split_manifest
from .stats import LEVEL, RESAMPLES, ci_positions, paired_bootstrap_ci, verdict

PAPER_ROOT = artifacts_root() / "paper"
PLAIN = "uniform_steps"  # the plain step reduction of the same-speed comparison
TEST_MANIFEST = DATA / "test_manifest.jsonl"  # the pre-registered test images
OLD_POSITIONS = (99, 1900)  # where the lower bound was taken in earlier tables (90 %, 2000 resamples)
TOLERANCE = 1e-9


def subsets(split: str) -> dict[str, set[str]]:
    """The split's samples, and on confirm also the paper's subsets: images in neither the development split (screen)
    nor the pre-registered test split ("fresh"), the test images and the development images."""
    manifest, name = split_manifest(split)
    rows = read_jsonl(manifest)
    members = {r["sample_id"] for r in rows if name in r["splits"]}
    found = {"all": members}
    if split == "confirm":
        dev = {r["sample_id"] for r in rows if "screen" in r["splits"]}
        test = {r["sample_id"] for r in read_jsonl(TEST_MANIFEST)} if TEST_MANIFEST.exists() else set()
        found.update({"fresh": members - dev - test, "test": members & test, "dev": members & dev})
    return found


class _Interval:
    """Paired intervals over photos at the chosen bound positions."""

    def __init__(self, photo: dict[str, str], positions: tuple[int, int] | None) -> None:
        self.photo, self.positions = photo, positions

    def __call__(self, samples: list[str], diffs: list[float]) -> list[float]:
        mean, low, high = paired_bootstrap_ci(diffs, clusters=[self.photo.get(s, s) for s in samples],
                                              positions=self.positions)
        return [mean, low, high]


def _run_level(record: RunRecord, reference: RunRecord) -> dict[str, Any]:
    speed = {r["metric"]: r["value"] for r in Speed().collect(record, reference)}
    fidelity = {r["metric"]: r["value"] for r in Fidelity().collect(record, reference)}
    return {"p50_s": speed.get("p50_s"), "speedup": speed.get("speedup_vs_d0"),
            "psnr_db": fidelity.get("psnr_db"), "lpips": fidelity.get("lpips")}


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE, check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def paper_tables(split: str, model: str = "qwen", plain: str = PLAIN, current_only: bool = True,
                 root: Path = RUNS_ROOT, positions: tuple[int, int] | None = None,
                 extra_roots: tuple[Path, ...] = (), reference_id: str | None = None) -> dict[str, Any]:
    """The table of ``split`` (module docstring). ``current_only`` False takes every passed run, as the paper's script
    did; ``positions`` overrides the interval's bound positions (only to reproduce older numbers). ``extra_roots``
    adds the runs of other run roots (another checkout's <artifacts>/runs); the reference comes from ``root``,
    and a run id found in two roots is taken from the first. ``reference_id`` names the reference run instead: a
    passed run of the split in any of the roots (a table written from records of another checkout, whose configs
    hash differently, names its own)."""
    manifest, _ = split_manifest(split)
    photo = {r["sample_id"]: r["input_sha256"] for r in read_jsonl(manifest) if r.get("input_sha256")}
    interval = _Interval(photo, positions)
    groups = subsets(split)
    editscore, warn = EVALUATORS["editscore"], warning_keys()
    methods = all_methods(model)
    found: dict[str, RunRecord] = {}
    for one in (Path(root), *map(Path, extra_roots)):
        for r in _all_records(one):
            found.setdefault(r.run_id, r)
    if reference_id is None:
        reference = reference_record(split, root=root, model=model)
    else:
        reference = found.get(reference_id)
        if reference is None or reference.split != split or reference.status != "passed":
            raise RuntimeError(f"no passed run {reference_id!r} of split {split!r} under {[str(root), *map(str, extra_roots)]}")
    records = [r for r in found.values() if r.split == split and r.status == "passed"
               and r.model == model and r.method in methods]
    if current_only:
        records = current_records(records, methods)
    ref_scores = editscore.scores(reference)
    out: dict[str, Any] = {
        "split": split, "unit": "photo", "reference": reference.run_id,
        "subset_sizes": {key: len(ids) for key, ids in groups.items()},
        "subset_photos": {key: len({photo.get(s, s) for s in ids}) for key, ids in groups.items()}, "runs": [],
        "meta": {"level": LEVEL, "resamples": RESAMPLES, "unit": "photo",
                 "bound_positions": list(positions or ci_positions(LEVEL, RESAMPLES)),
                 "versions": {name: e.version for name, e in EVALUATORS.items()}, "commit": _commit(),
                 "model": model, "plain": plain, "current_only": current_only, "warnings": warn,
                 "runs_roots": [str(root), *map(str, extra_roots)]},
    }
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for record in sorted(records, key=lambda r: r.run_id):
        mine = editscore.scores(record)
        scores[record.run_id] = mine
        per_sample, _, _ = PVC.judged(record, reference) if record.run_id != reference.run_id else ({}, {}, 0)
        pvc = {sample: statistics.fmean(values) for sample, values in per_sample.items()}
        entry = {"run_id": record.run_id, "method": record.method, "variant": record.variant,
                 **_run_level(record, reference), "subsets": {}}
        for key, ids in groups.items():
            paired = sorted(set(mine) & set(ref_scores) & ids)
            if not paired:
                continue
            deltas = {dim: interval(paired, [mine[s][dim] - ref_scores[s][dim] for s in paired])
                      for dim in EDITSCORE_DIMS}
            judged = sorted(set(pvc) & ids)
            net = interval(judged, [pvc[s] for s in judged]) if judged else None
            found = {f"delta_{dim}": tuple(value) for dim, value in deltas.items()}
            if net:
                found["pvc_net"] = tuple(net)
            result = verdict(found["delta_overall"], {k: found[m] for k, m in warn.items() if m in found})
            entry["subsets"][key] = {"n": len(paired), **{f"delta_{dim}": deltas[dim] for dim in EDITSCORE_DIMS},
                                     "pvc_net": net, "n_pvc": len(judged), "verdict": result.label,
                                     "warnings": result.warnings}
        out["runs"].append(entry)
    _same_speed(out, scores, groups, interval, plain, reference.method)
    return out


def _same_speed(out: dict[str, Any], scores: dict[str, Any], groups: dict[str, set[str]], interval: _Interval,
                plain: str, reference_method: str) -> None:
    """``vs_plain``: each run against the plain step-reduction run closest to it in speed (|log speedup ratio|)."""
    candidates = [e for e in out["runs"] if e["method"] == plain and e["speedup"] and e["subsets"]]
    for entry in out["runs"]:
        if entry["method"] in (plain, reference_method) or not entry["speedup"] or not entry["subsets"] or not candidates:
            continue
        other = min(candidates, key=lambda p: abs(math.log(p["speedup"] / entry["speedup"])))
        mine, theirs = scores[entry["run_id"]], scores[other["run_id"]]
        versus = {"plain": other["variant"], "plain_speedup": other["speedup"], "plain_psnr_db": other["psnr_db"],
                  "subsets": {}}
        for key, ids in groups.items():
            paired = sorted(set(mine) & set(theirs) & ids)
            if paired:
                versus["subsets"][key] = {"n": len(paired), **{
                    f"delta_{dim}": interval(paired, [mine[s][dim] - theirs[s][dim] for s in paired])
                    for dim in EDITSCORE_DIMS}}
        entry["vs_plain"] = versus


# ------------------------------------------------------------------------------------------------ compare
def _numbers(node: Any, path: str = "") -> dict[str, Any]:
    """Every leaf of a table as dotted path -> value; runs are keyed by run_id, intervals by mean / low / high."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "meta":
                continue
            if key == "runs" and isinstance(value, list):
                for run in value:
                    out.update(_numbers(run, f"{path}runs[{run.get('run_id')}]."))
            else:
                out.update(_numbers(value, f"{path}{key}."))
        return out
    if isinstance(node, (list, tuple)) and len(node) == 3 and all(isinstance(v, (int, float)) for v in node):
        return {f"{path}mean": node[0], f"{path}low": node[1], f"{path}high": node[2]}
    return {path[:-1]: list(node) if isinstance(node, tuple) else node}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(a, b, rel_tol=0, abs_tol=TOLERANCE) or (math.isinf(a) and a == b)
    return a == b


def compare(mine: dict[str, Any], theirs: dict[str, Any], old: dict[str, Any] | None = None) -> dict[str, Any]:
    """Match ``mine`` against ``theirs`` (the paper's file) value by value, sorting each difference:

    - ``old_position``: equal to ``old`` (the same table at OLD_POSITIONS), so only the lower bound's position differs;
    - ``reference_self_pvc``: the reference run's PVC numbers, which the paper's script took from the reference judged
      against itself (PVC v2 no longer does that, so the toolkit has none);
    - ``different``: anything else.
    """
    a, b, legacy = _numbers(mine), _numbers(theirs), _numbers(old) if old else {}
    runs_a = {r["run_id"] for r in mine.get("runs", [])}
    runs_b = {r["run_id"] for r in theirs.get("runs", [])}
    shared = sorted(set(a) & set(b))
    self_prefix = f"runs[{mine.get('reference')}]."
    equal, position, self_pvc, different = [], [], [], []
    for key in shared:
        item = {"key": key, "toolkit": a[key], "paper": b[key]}
        if _same(a[key], b[key]):
            equal.append(key)
        elif key in legacy and _same(legacy[key], b[key]):
            position.append(item)
        elif key.startswith(self_prefix) and (".pvc_net" in key or ".n_pvc" in key or ".warnings" in key):
            self_pvc.append(item)
        else:
            different.append(item)
    reference_self = [k for k in set(b) - set(a) if k.startswith(self_prefix) and "pvc_net" in k]
    in_shared_runs = lambda keys: sorted(k for k in keys if any(f"runs[{r}]." in k for r in runs_a & runs_b))  # noqa: E731
    self_pvc.extend({"key": k, "toolkit": None, "paper": b[k]} for k in sorted(reference_self))
    return {
        "values_compared": len(shared), "equal": len(equal), "old_position": position,
        "reference_self_pvc": self_pvc, "different": different,
        "runs_only_in_paper": sorted(runs_b - runs_a), "runs_only_in_toolkit": sorted(runs_a - runs_b),
        "values_only_in_paper": [k for k in in_shared_runs(set(b) - set(a)) if k not in reference_self],
        "values_only_in_toolkit": in_shared_runs(set(a) - set(b)),
    }
