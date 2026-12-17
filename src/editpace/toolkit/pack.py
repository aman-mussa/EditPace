"""`editpace pack`: the per-image results of chosen runs, without images, for rebuilding tables without a GPU.

A results package is a folder:

- ``runs/<run id>/``: per run its record (toolkit_run.json), its config (config.json) and, under ``results/``, the
  per-image rows the tables are computed from: inference.jsonl (time, image hash, prompt), objective_metrics.jsonl and
  structural_metrics.jsonl (PSNR, LPIPS, SSIM, DISTS against D0), summary.json and every judge file of
  ``results/local_judge`` (EditScore, PVC and judge-card replies, with the judges' own words). Images, logs and
  machine metadata are left out.
- ``tables/``: the table files the runs were chosen from, to compare a rebuilt table with (``paper --compare``).
- ``PACKAGE.json``: every run with its sample count and the sha256 of each file, each split's reference run, and the
  run ids found in more than one runs root with different content (the first root's copy is the one packed).

Paths are written relative to the run, so the package works from any folder: a path inside a packed run becomes
``<run id>/<path in the run>``, any other local path ``<local>/<file name>``. A PVC file is named after the folder
of the run it was judged against (evaluators.PVC.judged), so it is renamed to that run's folder in the package.
The package is checked for the home folder and the user name before it is finished.

``editpace paper --runs-root <package>/runs`` reads a package like any runs root; it takes the package's reference
and all of its runs (their configs hash as they did where they were run).
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from .models import get_model
from .report import _all_records
from .runs import RECORD_FILE, RunRecord, all_splits, load_record

PACKAGE_FILE = "PACKAGE.json"
FORMAT = "editpace-results-1"
RESULT_FILES = ("inference.jsonl", "objective_metrics.jsonl", "structural_metrics.jsonl", "summary.json")
JUDGE_DIR = "local_judge"
PVC_FILE = re.compile(r"^pvc_vs_(.+)_seed(\d+)\.jsonl$")
# the first folder of an absolute path that is somebody's machine, not a name inside a reply
LOCAL_ROOTS = {"home", "Users", "root", "mnt", "data", "tmp", "private", "scratch", "workspace", "nfs", "opt", "srv",
               "var", "media", "gpfs", "lustre", "share", "storage"}
ABSOLUTE = re.compile(r"(?<![\w.~-])/[^\s\"'<>|:;,()\[\]{}]+")


class PackError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- choosing runs
def run_ids_in(table: Path) -> set[str]:
    """Every run id a table file names (``"<split>/<method>/<run folder>"``), its reference included."""
    splits = "|".join(re.escape(s) for s in sorted(all_splits(), key=len, reverse=True))
    return set(re.findall(rf'"((?:{splits})/[A-Za-z0-9_]+/[A-Za-z0-9_.+-]+)"', Path(table).read_text(encoding="utf-8")))


def find_runs(run_ids: set[str], roots: list[Path]) -> tuple[dict[str, RunRecord], list[str], list[str]]:
    """(run id -> record from the first root that has it, missing ids, ids also in a later root)."""
    found: dict[str, RunRecord] = {}
    again: list[str] = []
    for run_id in sorted(run_ids):
        for root in roots:
            record = load_record(Path(root) / run_id)
            if record is None:
                continue
            if run_id in found:
                again.append(run_id)
                break
            found[run_id] = record
    return found, sorted(run_ids - set(found)), again


def split_runs(roots: list[Path], split: str, model: str | None) -> set[str]:
    """Every passed run of the split (and model) in the roots."""
    return {r.run_id for root in roots for r in _all_records(root)
            if r.split == split and r.status == "passed" and (model is None or r.model == model)}


# ---------------------------------------------------------------------------------------------- writing
class _Paths:
    """Rewrites the absolute paths of one run's files (module docstring)."""

    def __init__(self, records: dict[str, RunRecord]) -> None:
        self.dirs = sorted(((str(Path(r.run_dir)), run_id) for run_id, r in records.items()),
                           key=lambda item: len(item[0]), reverse=True)

    def text(self, text: str, own: str) -> str:
        def one(match: re.Match[str]) -> str:
            path = match.group(0)
            for folder, run_id in self.dirs:
                if path == folder or path.startswith(folder + "/"):
                    inner = os.path.relpath(path, folder)
                    if run_id == own:
                        return inner
                    return run_id if inner == "." else f"{run_id}/{inner}"
            parts = path.split("/")
            return f"<local>/{parts[-1]}" if len(parts) > 2 and parts[1] in LOCAL_ROOTS else path
        return ABSOLUTE.sub(one, text)

    def value(self, value: Any, own: str) -> Any:
        if isinstance(value, str):
            return self.text(value, own)
        if isinstance(value, list):
            return [self.value(item, own) for item in value]
        if isinstance(value, dict):
            return {key: self.value(item, own) for key, item in value.items()}
        return value


def _write_json_file(source: Path, target: Path, paths: _Paths, own: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".jsonl":
        lines = [json.dumps(paths.value(json.loads(line), own), ensure_ascii=False) for line in text.splitlines()
                 if line.strip()]
        target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    else:
        target.write_text(json.dumps(paths.value(json.loads(text), own), ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")


def _pvc_names(records: dict[str, RunRecord]) -> tuple[dict[tuple[str, str], str], set[tuple[str, str]]]:
    """((split, folder a PVC file names) -> that run's folder in the package, (split, package folder names))."""
    renames = {(r.split, Path(r.run_dir).name): Path(run_id).name for run_id, r in records.items()}
    return renames, {(r.split, Path(run_id).name) for run_id, r in records.items()}


def _judge_name(name: str, split: str, renames: dict[tuple[str, str], str], taken: set[tuple[str, str]]) -> str:
    match = PVC_FILE.match(name)
    if not match:
        return name
    folder, seed = match.groups()
    if (split, folder) in renames:
        return f"pvc_vs_{renames[(split, folder)]}_seed{seed}.jsonl"
    if (split, folder) in taken:  # judged against a run that is not packed but would now be read as a packed one
        return f"pvc_vs_unpacked-{folder}_seed{seed}.jsonl"
    return name


def pack_run(record: RunRecord, out_runs: Path, paths: _Paths, renames: dict[tuple[str, str], str],
             taken: set[tuple[str, str]]) -> Path:
    """Copy one run into ``out_runs/<run id>`` (module docstring); returns that folder."""
    target = out_runs / record.run_id
    results = Path(record.run_dir) / "results"
    for name in RESULT_FILES:
        if (results / name).exists():
            _write_json_file(results / name, target / "results" / name, paths, record.run_id)
    for source in sorted((results / JUDGE_DIR).glob("*.json*")):
        if source.suffix in (".json", ".jsonl"):
            name = _judge_name(source.name, record.split, renames, taken)
            _write_json_file(source, target / "results" / JUDGE_DIR / name, paths, record.run_id)
    has_config = Path(record.config_path).is_file()
    if has_config:
        _write_json_file(Path(record.config_path), target / "config.json", paths, record.run_id)
    packed = replace(record, run_dir=".", record_dir=".", config_path="config.json" if has_config else "",
                     external=False)
    (target / RECORD_FILE).write_text(json.dumps(asdict(packed), ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    return target


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _content(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): _sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def leaks(folder: Path) -> list[str]:
    """Files under ``folder`` that name the home folder or the user."""
    user = getpass.getuser()
    needles = [str(Path.home()), "/home/", "/Users/", f"/{user}/"]
    return [str(p.relative_to(folder)) for p in sorted(folder.rglob("*"))
            if p.is_file() and any(n in p.read_text(encoding="utf-8", errors="ignore") for n in needles)]


def _references(tables: list[Path], records: dict[str, RunRecord]) -> dict[str, str]:
    """``"<model>/<split>"`` -> the reference run: a table's own reference, else the split's only packed D0."""
    out: dict[str, str] = {}
    for table in tables:
        ref = json.loads(Path(table).read_text(encoding="utf-8")).get("reference")
        if ref in records:
            out.setdefault(f"{records[ref].model}/{records[ref].split}", ref)
    d0s: dict[str, list[str]] = defaultdict(list)
    for run_id, r in records.items():
        if f"{r.method}:{r.variant}" == get_model(r.model).reference:
            d0s[f"{r.model}/{r.split}"].append(run_id)
    for key, ids in d0s.items():
        if len(ids) == 1:
            out.setdefault(key, ids[0])
    return dict(sorted(out.items()))


def pack(out: Path, roots: list[Path], tables: list[Path] = (), run_ids: set[str] = frozenset(),
         split: str | None = None, model: str | None = None) -> dict[str, Any]:
    """Write a results package to ``out`` (an empty or new folder); returns its PACKAGE.json content."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise PackError(f"{out} is not empty")
    wanted = set(run_ids)
    for table in tables:
        wanted |= run_ids_in(table)
    if split:
        wanted |= split_runs(roots, split, model)
    if not wanted:
        raise PackError("no runs chosen (give --table, --run or --split)")
    records, missing, again = find_runs(wanted, roots)
    if missing:
        raise PackError(f"{len(missing)} run(s) in no runs root: {', '.join(missing[:10])}")
    failed = sorted(run_id for run_id, r in records.items() if r.status != "passed")
    if failed:
        raise PackError(f"{len(failed)} run(s) did not pass: {', '.join(failed[:10])}")
    paths = _Paths(records)
    renames, taken = _pvc_names(records)
    entries = []
    for run_id, record in sorted(records.items()):
        folder = pack_run(record, out / "runs", paths, renames, taken)
        rows = [json.loads(line) for line in (folder / "results" / "inference.jsonl").read_text().splitlines()
                if line.strip()] if (folder / "results" / "inference.jsonl").exists() else []
        entries.append({"run_id": run_id, "model": record.model, "method": record.method, "variant": record.variant,
                        "split": record.split, "samples": sum(r.get("status") == "passed" for r in rows),
                        "files": _content(folder)})
    differing = []
    for run_id in again:  # the same id in a later root: packed from the first; note it if the content differs
        for root in roots:
            other = load_record(Path(root) / run_id)
            if other is None or Path(other.run_dir) == Path(records[run_id].run_dir):
                continue
            scratch, plain = out / ".compare", _Paths({})  # every local path reduced to its file name in both
            mine = _content(pack_run(records[run_id], scratch / "a", plain, renames, taken))
            theirs = _content(pack_run(other, scratch / "b", plain, renames, taken))
            _remove(scratch)
            changed = sorted(name for name in set(mine) | set(theirs)
                             if name != RECORD_FILE and mine.get(name) != theirs.get(name))
            if changed:
                differing.append({"run_id": run_id, "files_differing": changed})
                break
    tables_out = {}
    for table in tables:
        target = out / "tables" / Path(table).name
        _write_json_file(Path(table), target, paths, "")
        tables_out[target.name] = _sha256(target)
    info = {"format": FORMAT, "editpace": __version__,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "runs_count": len(entries),
            "references": _references([out / "tables" / name for name in tables_out], records),
            "tables": tables_out, "same_id_other_content": differing, "runs": entries}
    (out / PACKAGE_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    found = leaks(out)
    if found:
        raise PackError(f"local paths left in {len(found)} file(s): {', '.join(found[:10])}")
    return info


def _remove(folder: Path) -> None:
    for path in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    folder.rmdir()


# ---------------------------------------------------------------------------------------------- reading
def package_info(runs_root: Path) -> dict[str, Any] | None:
    """PACKAGE.json of the package whose runs folder is ``runs_root`` (or the package folder itself), else None."""
    for folder in (Path(runs_root).parent, Path(runs_root)):
        path = folder / PACKAGE_FILE
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("format") == FORMAT:
                return data
    return None
