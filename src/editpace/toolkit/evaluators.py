"""Evaluators: one interface for every way a run is scored.

``commands(records, reference, gpu)`` returns the subprocesses that compute
an evaluator's raw outputs for a batch of runs (empty when it runs
in-process); ``collect(record, reference)`` turns those outputs into rows for
the results store. Paired differences against the reference (D0 on the same
split) carry 90 % bootstrap intervals from ``stats``; the resampling unit is
the photo, so the two samples of a photo (Chinese and English instruction) are
drawn together.

Every evaluator is registered with ``@register_evaluator`` and declares the run-level
numbers it writes (``metrics``: name, label, which direction is better, whether it
is a paired interval, whether runs.csv has a column for it). The export columns and
the report's table of added scores come from these declarations, so a new
score is one new module in ``toolkit/scores/`` (see its docstring) and no other file.

Each metric also has a role in the verdict (stats.verdict). ``verdict``: the EditScore overall difference alone decides
equivalent / uncertain / worse. ``warn``: a paired interval entirely below 0 adds a warning (EditScore prompt
following and perceptual quality, PVC net preference). ``info``: shown, never part of the verdict. An added score
starts as info. It may warn only with a ``Validation``: its agreement with the 3506 expert-labelled pairs of
VCReward-Bench, whose 95 % interval must lie above what always picking the first image gets (0.561) with enough
coverage; until its result file says so, its warn metrics count as info (validation_status says why).
"""
from __future__ import annotations

import functools
import hashlib
import math
import statistics
import importlib
import pkgutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from ..common import load_json, read_jsonl, sha256_file
from .editscore_official import official_scores
from .models import get_model
from .paths import JOBS, artifacts_root, judge_models, pvc_repo
from .runner import VENV_PYTHON
from .runs import RunRecord, split_manifest
from .stats import paired_bootstrap_ci

EVAL_ROOT = artifacts_root() / "evaluations"
EDITSCORE_SEEDS = (42, 1042, 2042, 3042)
PVC_SEEDS = (42, 1042)
EDITSCORE_DIMS = ("overall", "prompt_following", "consistency", "perceptual_quality")
VCREWARD_RESULT = artifacts_root() / "judge_validation" / "VCREWARD_RESULT.json"

Row = dict[str, Any]


@dataclass(frozen=True)
class Metric:
    """One run-level number (a row with ``sample_id`` None) an evaluator writes."""

    name: str  # the row's ``metric``; unique across every evaluator (rows are looked up by it)
    label: str  # how tables name it
    better: Literal["higher", "lower"] | None = None
    interval: bool = False  # a paired difference against D0 with ci_lo / ci_hi (paired_interval)
    export: bool = True  # a column of runs.csv (an interval metric gets its _ci_lo / _ci_hi columns too)
    role: Literal["verdict", "warn", "info"] = "info"  # its part in the verdict (module docstring)
    key: str = ""  # a warn metric's short name in the verdict's warnings (default: its name)


# What always picking the first image of a pair gets on VCReward-Bench's 3506 expert labels: the line a judge must beat.
VCREWARD_BASELINE = 0.561


@dataclass(frozen=True)
class Validation:
    """Where an added judge's agreement with expert labels is recorded: a result file in VCREWARD_RESULT's shape
    (``{"rules": {rule: {"accuracy", "accuracy_ci95": [lo, hi], "n", "coverage"}}}``), project-relative or absolute,
    and the rule in it that is this judge as the evaluator runs it."""

    result: str
    rule: str
    baseline: float = VCREWARD_BASELINE  # the 95 % interval's lower end must lie above this
    min_coverage: float = 0.5  # the share of pairs the rule decides


def _passed(record: RunRecord) -> list[dict[str, Any]]:
    return [r for r in read_jsonl(Path(record.run_dir) / "results" / "inference.jsonl") if r.get("status") == "passed"]


@functools.lru_cache(maxsize=None)
def photo_ids(split: str) -> dict[str, str]:
    """Sample id -> hash of its input photo, from the split's manifest."""
    manifest, _ = split_manifest(split)
    return {row["sample_id"]: row["input_sha256"] for row in read_jsonl(manifest) if row.get("input_sha256")}


def _interval_row(metric: str, samples: list[str], diffs: list[float], record: RunRecord,
                  reference: RunRecord | None) -> Row:
    """Mean paired difference with an interval that resamples photos (a sample without a photo id is its own)."""
    known = photo_ids(record.split)
    photos = [known.get(sample, sample) for sample in samples]
    mean, low, high = paired_bootstrap_ci(diffs, clusters=photos)
    return {"metric": metric, "sample_id": None, "value": mean, "ci_lo": low, "ci_hi": high, "n": len(diffs),
            "photos": len(set(photos)), "reference": reference.run_id if reference else None}


paired_interval = _interval_row  # for score modules: the mean paired difference and its interval
passed_samples = _passed  # for score modules: the run's passed rows of inference.jsonl


def _sampling_changes(record: RunRecord, reference: RunRecord) -> tuple[str, ...]:
    """Sampling parameters the model lets a method change that differ from the reference run's."""
    mine, ref = (load_json(r.config_path)["sampling_params"] for r in (record, reference))
    return tuple(key for key in get_model(record.model).sampling_changes if mine.get(key) != ref.get(key))


def _p50(record: RunRecord) -> float | None:
    """Median wall time of the run's passed samples."""
    walls = [r["timing"]["inference_wall_seconds"] for r in _passed(record)]
    return statistics.median(walls) if walls else None


# ------------------------------------------------------------------------------------------------ setups
def _script_sha256(name: str) -> str | None:
    """sha256 of a script of this project (a judge's prompts live in its script), or None when it is missing."""
    path = JOBS / name
    return sha256_file(path) if path.is_file() else None


def _weights_sha256(path: Path) -> str | None:
    """sha256 over the weight and config files of a model folder (or of one file); None when it is missing. Hashed
    once per process for the same files, sizes and modification times."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in (".safetensors", ".bin", ".json"))
    else:
        return None
    if not files:
        return None
    return _hash_files(tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files))


@functools.lru_cache(maxsize=None)
def _hash_files(files: tuple[tuple[str, int, int], ...]) -> str:
    digest = hashlib.sha256()
    for name, _, _ in files:
        digest.update(f"{Path(name).name}:{sha256_file(name)}\n".encode())
    return digest.hexdigest()


def _git_head(path: Path) -> str | None:
    """The commit a checkout is at, or None when it is missing or git fails."""
    if not path.is_dir():
        return None
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------------------------------------ registry
EVALUATORS: dict[str, "Evaluator"] = {}  # name -> instance, in registration order (built-ins first)
SCORES_PACKAGE = __name__.rpartition(".")[0] + ".scores"


def _check(cls: type) -> None:
    """A registered evaluator's declaration: what export and evaluate rely on; ValueError otherwise."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name or name in EVALUATORS:
        raise ValueError(f"{cls.__name__}: give a unique non-empty name (taken: {sorted(EVALUATORS)})")
    for field in ("title", "measures", "how", "version"):
        if not isinstance(getattr(cls, field, None), str) or not getattr(cls, field):
            raise ValueError(f"evaluator {name}: {field} must be a non-empty string")
    metrics = getattr(cls, "metrics", ())
    if not isinstance(metrics, tuple) or not all(isinstance(m, Metric) for m in metrics):
        raise ValueError(f"evaluator {name}: metrics must be a tuple of Metric")
    if cls.per_run and not metrics:
        raise ValueError(f"evaluator {name}: declare the run-level metrics collect() writes")
    taken = {m.name: other.name for other in EVALUATORS.values() for m in other.metrics}
    names = [m.name for m in metrics]
    clash = sorted({n for n in names if n in taken or names.count(n) > 1})
    if clash:
        raise ValueError(f"evaluator {name}: metric names {clash} are taken (rows are looked up by metric name)")
    bad = [m.name for m in metrics if m.better not in (None, "higher", "lower")]
    if bad:
        raise ValueError(f"evaluator {name}: better must be 'higher', 'lower' or None for {bad}")
    roles = [m for m in metrics if m.role not in ("verdict", "warn", "info")]
    if roles:
        raise ValueError(f"evaluator {name}: role must be verdict, warn or info for {[m.name for m in roles]}")
    if not cls.builtin and any(m.role == "verdict" for m in metrics):
        raise ValueError(f"evaluator {name}: only EditScore's overall difference decides the verdict; use role warn")
    warns = [m for m in metrics if m.role == "warn"]
    if any(not m.interval or m.better != "higher" for m in warns):
        raise ValueError(f"evaluator {name}: a warn metric is a paired interval where higher is better "
                         "(stats.verdict warns when it lies entirely below 0)")
    if warns and not cls.builtin and not isinstance(getattr(cls, "validation", None), Validation):
        raise ValueError(f"evaluator {name}: a warn metric needs validation = Validation(result, rule): the judge's "
                         "agreement with VCReward-Bench's expert labels")


def register_evaluator(cls: type) -> type:
    """Class decorator: check the declaration and add one instance to EVALUATORS."""
    _check(cls)
    EVALUATORS[cls.name] = cls()
    return cls


def unregister_evaluator(name: str) -> None:
    EVALUATORS.pop(name, None)


def _load_score_modules() -> None:
    """Import every module of toolkit/scores/: each registers its evaluators."""
    package = importlib.import_module(SCORES_PACKAGE)
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{SCORES_PACKAGE}.{module.name}")


def validation_status(evaluator: "Evaluator") -> tuple[bool, str]:
    """Whether an evaluator's warn metrics take part in the verdict, and why. The built-ins' agreement is the
    judge_reliability table; an added one needs its Validation's result file to show it above the baseline."""
    if evaluator.builtin:
        return True, "built-in (agreement with experts: the judge_reliability rows)"
    check = evaluator.validation
    if check is None:
        return False, "no validation declared: info only"
    path = Path(check.result) if Path(check.result).is_absolute() else artifacts_root() / check.result
    if not path.is_file():
        return False, f"validation result {path} not found: info only"
    try:
        rule = load_json(path)["rules"][check.rule]
        low, accuracy, coverage = float(rule["accuracy_ci95"][0]), float(rule["accuracy"]), float(rule["coverage"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return False, f"validation result has no usable rule {check.rule!r} ({type(exc).__name__}): info only"
    if coverage < check.min_coverage:
        return False, f"{check.rule}: coverage {coverage:.3f} < {check.min_coverage}: info only"
    if low <= check.baseline:
        return False, f"{check.rule}: accuracy {accuracy:.3f}, 95 % CI low {low:.3f} <= baseline {check.baseline}: info only"
    return True, f"{check.rule}: accuracy {accuracy:.3f} (95 % CI low {low:.3f} > {check.baseline}), coverage {coverage:.3f}"


def warning_metrics() -> dict[str, str]:
    """The verdict's secondary metrics, warning key -> metric name: every warn metric of a validated evaluator."""
    return {m.key or m.name: m.name for e in EVALUATORS.values() if e.per_run and validation_status(e)[0]
            for m in e.metrics if m.role == "warn"}


def undeclared_metrics(evaluator: "Evaluator", rows: list[Row]) -> list[str]:
    """Run-level metrics in ``rows`` that ``evaluator`` does not declare (evaluate refuses to store them)."""
    declared = {m.name for m in evaluator.metrics}
    return sorted({row["metric"] for row in rows if row.get("sample_id") is None} - declared) if evaluator.per_run else []



class Evaluator:
    """One way of scoring runs. title, measures, how and formula are what the report's
    evaluation section shows (report.report_data); venv is the environment its commands run in."""

    name: ClassVar[str]
    title: ClassVar[str]
    measures: ClassVar[str]
    how: ClassVar[str]
    formula: ClassVar[str] = ""
    venv: ClassVar[str | None] = None
    needs_gpu: ClassVar[bool] = False
    scores_reference: ClassVar[bool] = False  # the reference run needs this evaluator's outputs too
    # The rule that turns raw outputs into rows. Bump it when collect() reports something else: evaluate then collects
    # again from the raw outputs, without running the judge (results.py keeps the replaced rows).
    version: ClassVar[str]
    metrics: ClassVar[tuple[Metric, ...]] = ()  # the run-level numbers collect() writes (module docstring)
    default: ClassVar[bool] = False  # run by `editpace evaluate` when --evaluator is not given
    per_run: ClassVar[bool] = True  # False: rows about something else than a run (judge reliability)
    builtin: ClassVar[bool] = False  # one of the four scores every run gets
    validation: ClassVar[Validation | None] = None  # an added judge's agreement with expert labels (module docstring)

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        """What made the raw outputs besides the rule (judge weights, prompts, seeds, scripts), as plain JSON."""
        return {}

    def stamp(self, reference: RunRecord | None) -> dict[str, Any]:
        """ResultsStore.add's ``version`` and ``setup`` for rows collected now."""
        return {"version": self.version, "setup": self.setup(reference)}

    def commands(self, records: list[RunRecord], reference: RunRecord, gpu: int | None) -> list[list[str]]:
        """The subprocesses that write the raw outputs of ``records`` (none for an in-process evaluator)."""
        return []

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        """The run's rows for the results store, read from its raw outputs (and the reference's)."""
        raise NotImplementedError


@register_evaluator
class Speed(Evaluator):
    name = "speed"
    title = "Speed: P50, P95, speedup against D0, GPU-seconds"
    measures = "end-to-end time of one image after warm-up"
    how = "P50 is the median; speedup = D0's P50 on the same split / P50; GPU-seconds = P50 x GPUs"
    formula = r"\text{speedup} = P50_{\text{D0}} / P50_{\text{cand}}"
    version = "speed-v1"
    default = builtin = True
    metrics = (Metric("p50_s", "P50 (s)", "lower"), Metric("p95_s", "P95 (s)", "lower"),
               Metric("speedup_vs_d0", "speedup vs D0", "higher"), Metric("gpu_seconds", "GPU·s", "lower"))

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        walls = sorted(r["timing"]["inference_wall_seconds"] for r in _passed(record))
        if not walls:
            return []
        p50 = statistics.median(walls)
        p95 = walls[min(len(walls) - 1, math.ceil(0.95 * len(walls)) - 1)]
        d0_p50 = _p50(reference) if reference is not None else None
        rows = [
            {"metric": "p50_s", "value": p50, "n": len(walls)},
            {"metric": "p95_s", "value": p95, "n": len(walls)},
            *([{"metric": "speedup_vs_d0", "value": d0_p50 / p50}] if d0_p50 else []),
            {"metric": "gpu_seconds", "value": p50 * max(1, len(record.gpus))},
        ]
        return [{"sample_id": None, **row} for row in rows]


@register_evaluator
class Fidelity(Evaluator):
    name = "fidelity"
    title = "Similarity to D0: PSNR, LPIPS, SSIM, DISTS"
    measures = "how far an image is from D0's image; not whether the edit is good"
    how = "full-size RGB, same photo and seed; a method that changes a sampling parameter is paired only where the model profile allows it"
    formula = r"\mathrm{PSNR} = 10\log_{10}\frac{255^2}{\frac{1}{n}\sum (x-\hat{x})^2}"
    venv = "metrics"
    needs_gpu = True
    version = "fidelity-v1"
    default = builtin = True
    metrics = (Metric("psnr_db", "PSNR (dB)", "higher"), Metric("lpips", "LPIPS", "lower"),
               Metric("ssim", "SSIM", "higher"), Metric("dists", "DISTS", "lower"),
               Metric("identical_fraction", "identical to D0", "higher"))

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        return {"script_sha256": _script_sha256("run_fidelity.py")}

    def commands(self, records: list[RunRecord], reference: RunRecord, gpu: int | None) -> list[list[str]]:
        groups: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
        for record in records:
            groups[_sampling_changes(record, reference)].append(record)
        argvs = []
        for allowed, batch in sorted(groups.items()):
            for metrics in ("objective", "structural"):
                argv = [str(VENV_PYTHON["metrics"]), "-m", "editpace.jobs.run_fidelity", "--metrics", metrics,
                        "--d0-run", reference.run_dir, "--device", "cuda" if gpu is not None else "cpu", "--resume",
                        "--output-dir", str(EVAL_ROOT / f"fidelity-{metrics}-{reference.split}")]
                for record in batch:
                    argv += ["--candidate-run", record.run_dir]
                for key in allowed:
                    argv += ["--allow-sampling-change", key]
                argvs.append(argv)
        return argvs

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        results = Path(record.run_dir) / "results"
        per_sample: dict[str, dict[str, float]] = defaultdict(dict)
        for name, keys in (("objective_metrics.jsonl", ("psnr_db", "lpips")),
                           ("structural_metrics.jsonl", ("ssim", "dists"))):
            for row in read_jsonl(results / name):
                if row.get("status") == "passed":
                    for key in keys:
                        value = row.get(key)
                        per_sample[row["sample_id"]][key] = math.inf if value == "Infinity" else value
        rows: list[Row] = []
        for metric in ("psnr_db", "lpips", "ssim", "dists"):
            values = [v[metric] for v in per_sample.values() if isinstance(v.get(metric), (int, float))]
            finite = [v for v in values if math.isfinite(v)]
            if values:
                rows.append({"metric": metric, "sample_id": None, "n": len(values),
                             "value": statistics.fmean(finite) if finite else math.inf,
                             "reference": reference.run_id if reference else None})
        if reference is not None:
            ref_hash = {r["sample_id"]: r["candidate_sha256"] for r in _passed(reference)}
            mine = [r for r in _passed(record) if r["sample_id"] in ref_hash]
            if mine:
                same = sum(r["candidate_sha256"] == ref_hash[r["sample_id"]] for r in mine)
                rows.append({"metric": "identical_fraction", "sample_id": None, "value": same / len(mine),
                             "n": len(mine), "reference": reference.run_id})
        return rows


@register_evaluator
class EditScore(Evaluator):
    name = "editscore"
    title = "EditScore (Qwen3-VL-8B with a LoRA)"
    measures = "one image at a time: prompt following PF, consistency C, perceptual quality PQ"
    how = "mean of 4 seeds, paired difference against D0, 90% interval over photos (the two instructions of a photo are drawn together)"
    formula = r"O = \sqrt{\min(PF,\,C)\cdot PQ},\ PQ = \min(\text{naturalness},\,\text{artifacts})"
    venv = "judge"
    needs_gpu = True
    scores_reference = True
    version = "editscore-official-v2"
    default = builtin = True
    metrics = (*(Metric(f"mean_{dim}", f"EditScore {dim}", "higher") for dim in EDITSCORE_DIMS),
               Metric("delta_overall", "EditScore overall − D0", "higher", interval=True, role="verdict"),
               Metric("delta_prompt_following", "EditScore prompt_following − D0", "higher", interval=True,
                      role="warn", key="pf"),
               # consistency warns through PVC: EditScore's consistency agrees with experts only 0.615 (VCReward)
               Metric("delta_consistency", "EditScore consistency − D0", "higher", interval=True),
               Metric("delta_perceptual_quality", "EditScore perceptual_quality − D0", "higher", interval=True,
                      role="warn", key="pq"))

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        models = judge_models()
        lora = models / "EditScore-Qwen3-VL-8B-lora"
        return {"seeds": list(EDITSCORE_SEEDS), "base_model": str(models / "Qwen3-VL-8B-Instruct"), "lora": str(lora),
                "lora_sha256": _weights_sha256(lora),
                "script_sha256": _script_sha256("run_editscore.py")}

    def commands(self, records: list[RunRecord], reference: RunRecord, gpu: int | None) -> list[list[str]]:
        manifest, _ = split_manifest(reference.split)
        models = judge_models()  # ~/models, or EDITPACE_JUDGE_MODELS (toolkit/paths.py)
        argv = [str(VENV_PYTHON["judge"]), "-m", "editpace.jobs.run_editscore", "--manifest", str(manifest),
                "--base-model", str(models / "Qwen3-VL-8B-Instruct"),
                "--lora", str(models / "EditScore-Qwen3-VL-8B-lora"),
                "--merged-cache", str(models / "merged" / "editscore-qwen3vl8b"),
                "--seeds", *map(str, EDITSCORE_SEEDS), "--max-model-len", "32768"]
        for record in records:
            argv += ["--run", record.run_dir]
        return [argv]

    @staticmethod
    def scores(record: RunRecord) -> dict[str, dict[str, float]]:
        """Mean over judge seeds of each dimension, re-scored from the raw answers as the official
        package does (perceptual quality = min(naturalness, artifacts); see editscore_official)."""
        seeds: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for path in sorted((Path(record.run_dir) / "results" / "local_judge").glob("editscore_qwen3vl8b_seed*.jsonl")):
            for row in read_jsonl(path):
                scores = official_scores(row)
                if scores is not None:
                    for dim in EDITSCORE_DIMS:
                        seeds[row["sample_id"]][dim].append(scores[dim])
        return {sample: {dim: statistics.fmean(v) for dim, v in dims.items()} for sample, dims in seeds.items()}

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        mine = self.scores(record)
        rows: list[Row] = [{"metric": f"mean_{dim}", "sample_id": None, "n": len(mine),
                            "value": statistics.fmean(s[dim] for s in mine.values())}
                           for dim in EDITSCORE_DIMS if mine]
        if reference is None:
            return rows
        ref = self.scores(reference)
        paired = sorted(set(mine) & set(ref))
        if not paired:
            return rows
        for dim in EDITSCORE_DIMS:
            diffs = [mine[s][dim] - ref[s][dim] for s in paired]
            rows.append(_interval_row(f"delta_{dim}", paired, diffs, record, reference))
            if dim == "overall":
                rows.extend({"metric": "delta_overall", "sample_id": s, "value": d, "reference": reference.run_id}
                            for s, d in zip(paired, diffs))
        return rows


@register_evaluator
class PVC(Evaluator):
    name = "pvc"
    title = "PVC-Judge (GEditBench v2)"
    measures = "which of two images is the better edit"
    how = "judged in both orders; counts only when the two agree; 2 seeds"
    venv = "judge"
    needs_gpu = True
    version = "pvc-both-orders-v3"
    default = builtin = True
    metrics = (Metric("pvc_prefers_reference", "PVC prefers D0", "lower"),
               Metric("pvc_prefers_candidate", "PVC prefers the run", "higher"),
               Metric("pvc_net", "PVC net preference", "higher", interval=True, role="warn", key="pvc"))

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        models, repo = judge_models(), pvc_repo()
        lora = models / "PVC-Judge-lora"
        return {"seeds": list(PVC_SEEDS), "base_model": str(models / "Qwen3-VL-8B-Instruct"), "lora": str(lora),
                "lora_sha256": _weights_sha256(lora), "script_sha256": _script_sha256("run_pvc.py"),
                "repo": str(repo), "repo_commit": _git_head(repo)}

    def commands(self, records: list[RunRecord], reference: RunRecord, gpu: int | None) -> list[list[str]]:
        manifest, _ = split_manifest(reference.split)
        candidates = [record for record in records if record.run_id != reference.run_id]  # never D0 against itself
        if not candidates:
            return []
        models = judge_models()  # ~/models, or EDITPACE_JUDGE_MODELS; the repo: EDITPACE_PVC_REPO (toolkit/paths.py)
        argv = [str(VENV_PYTHON["judge"]), "-m", "editpace.jobs.run_pvc", "--baseline-run", reference.run_dir,
                "--manifest", str(manifest), "--repo", str(pvc_repo()),
                "--base-model", str(models / "Qwen3-VL-8B-Instruct"), "--lora", str(models / "PVC-Judge-lora"),
                "--merged-cache", str(models / "merged" / "pvc"), "--seeds", *map(str, PVC_SEEDS)]
        for record in candidates:
            argv += ["--candidate-run", record.run_dir]
        return [argv]

    @staticmethod
    def judged(record: RunRecord, reference: RunRecord) -> tuple[dict[str, list[int]], dict[str, int], int]:
        """The run's PVC judgements against ``reference``: per sample its scores (one per seed, in file order), how many
        (seed, sample) pairs chose each side, and how many pairs there are.

        Per (seed, sample): the judge's choice when its stored answers (normally one per order) agree, else none. A
        sample scores +1 for the candidate, -1 for the reference and 0 for no choice; pvc_net is the mean over samples
        of their mean over seeds.
        """
        verdicts: dict[tuple[int, str], dict[str, str | None]] = defaultdict(dict)
        pattern = f"pvc_vs_{Path(reference.run_dir).name}_seed*.jsonl"
        for path in (Path(record.run_dir) / "results" / "local_judge").glob(pattern):
            for row in read_jsonl(path):
                verdicts[(row["seed"], row["sample_id"])][row["order"]] = row.get("preferred")
        per_sample: dict[str, list[int]] = defaultdict(list)
        decided = {"baseline": 0, "candidate": 0}
        for (_, sample), orders in verdicts.items():
            both = set(orders.values())
            choice = both.pop() if len(both) == 1 else None
            if choice in decided:
                decided[choice] += 1
            per_sample[sample].append({"candidate": 1, "baseline": -1}.get(choice, 0))
        return per_sample, decided, len(verdicts)

    def collect(self, record: RunRecord, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        if reference is None or record.run_id == reference.run_id:
            return []
        per_sample, decided, total = self.judged(record, reference)
        if not total:
            return []
        net = [statistics.fmean(v) for v in per_sample.values()]
        return [
            _interval_row("pvc_net", list(per_sample), net, record, reference),
            {"metric": "pvc_prefers_reference", "sample_id": None, "value": decided["baseline"] / total, "n": total},
            {"metric": "pvc_prefers_candidate", "sample_id": None, "value": decided["candidate"] / total, "n": total},
        ]


@register_evaluator
class JudgeReliability(Evaluator):
    name = "judge_reliability"
    title = "Judge reliability (expert labels of VCReward-Bench)"
    measures = "each judge's agreement with 3,506 expert-labelled pairs"
    how = "the judge exactly as it is used on runs, compared with the experts on every pair"
    version = "vcreward-v1"
    builtin = True
    per_run = False  # one row per judging rule, named by the rule, on the pseudo-run judge_validation

    def setup(self, reference: RunRecord | None) -> dict[str, Any]:
        return {"result_sha256": sha256_file(VCREWARD_RESULT) if VCREWARD_RESULT.exists() else None}

    def collect(self, record: RunRecord | None, reference: RunRecord | None, **kwargs: Any) -> list[Row]:
        if not VCREWARD_RESULT.exists():
            return []
        rules = load_json(VCREWARD_RESULT)["rules"]
        return [{"metric": name, "sample_id": None, "value": rule["accuracy"], "ci_lo": rule["accuracy_ci95"][0],
                 "ci_hi": rule["accuracy_ci95"][1], "n": rule["n"], "coverage": rule["coverage"]}
                for name, rule in rules.items() if isinstance(rule, dict) and "accuracy" in rule]


def row_version(name: str, row: dict[str, Any]) -> str | None:
    """The rule that made a stored row of evaluator ``name``."""
    return row.get("version")


_load_score_modules()  # last: the score modules import this module's names
