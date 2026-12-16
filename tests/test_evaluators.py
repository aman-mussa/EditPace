from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.toolkit import evaluators as ev  # noqa: E402
from editpace.toolkit.runs import DATASET_MANIFEST, RunRecord  # noqa: E402
from editpace.toolkit.stats import paired_bootstrap_ci  # noqa: E402


def make_run(root: Path, name: str, cfg_scale: float = 4.0, walls=(40.0,), samples=("s1",), gpus=(0,)) -> RunRecord:
    run_dir = root / name
    (run_dir / "results").mkdir(parents=True)
    config = {"sampling_params": {"true_cfg_scale": cfg_scale}}
    (run_dir / "config.json").write_text(json.dumps(config))
    rows = [{"status": "passed", "sample_id": s, "candidate_sha256": f"{name}-{s}",
             "timing": {"inference_wall_seconds": w}} for s, w in zip(samples, walls)]
    (run_dir / "results" / "inference.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return RunRecord(run_id=f"screen/{name}/v-x", method=name, variant="v", split="screen", config_hash="x",
                     config_path=str(run_dir / "config.json"), run_dir=str(run_dir), record_dir=str(run_dir),
                     gpus=gpus, status="passed")


def write_editscore(run: RunRecord, seed: int, overall: dict[str, float]) -> None:
    directory = Path(run.run_dir) / "results" / "local_judge"
    directory.mkdir(parents=True, exist_ok=True)
    rows = [{"sample_id": s, "parse_ok": True, "overall": o, "prompt_following": o, "consistency": o,
             "perceptual_quality": o} for s, o in overall.items()]
    (directory / f"editscore_qwen3vl8b_seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class EvaluatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_editscore_command_uses_judge_venv_and_seeds(self) -> None:
        ref, run = make_run(self.root, "d0"), make_run(self.root, "m")
        [argv] = ev.EditScore().commands([run], ref, gpu=1)
        self.assertEqual(argv[0], str(ev.VENV_PYTHON["judge"]))
        seeds = argv[argv.index("--seeds") + 1: argv.index("--seeds") + 5]
        self.assertEqual(seeds, ["42", "1042", "2042", "3042"])
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "32768")
        self.assertIn(run.run_dir, argv)

    def test_fidelity_allows_cfg_change_only_when_needed(self) -> None:
        ref = make_run(self.root, "d0")
        same = make_run(self.root, "same")
        no_cfg = make_run(self.root, "lightning", cfg_scale=1.0)
        for argv in ev.Fidelity().commands([same], ref, gpu=0):
            self.assertNotIn("--allow-sampling-change", argv)
        for argv in ev.Fidelity().commands([no_cfg], ref, gpu=0):
            self.assertEqual(argv[argv.index("--allow-sampling-change") + 1], "true_cfg_scale")


    def test_editscore_collect_pairs_by_sample_and_averages_seeds(self) -> None:
        ref, run = make_run(self.root, "d0"), make_run(self.root, "m")
        write_editscore(ref, 42, {"a": 8.0, "b": 9.0})
        write_editscore(ref, 1042, {"a": 8.0, "b": 9.0})
        write_editscore(run, 42, {"a": 7.0, "b": 9.0, "c": 5.0})
        write_editscore(run, 1042, {"a": 7.5, "b": 9.0, "c": 5.0})
        rows = {(r["metric"], r["sample_id"]): r for r in ev.EditScore().collect(run, ref)}
        self.assertAlmostEqual(rows[("delta_overall", "a")]["value"], -0.75)
        self.assertNotIn(("delta_overall", "c"), rows)  # no reference score -> not paired
        summary = rows[("delta_overall", None)]
        self.assertEqual(summary["n"], 2)
        self.assertAlmostEqual(summary["value"], -0.375)
        self.assertLessEqual(summary["ci_lo"], summary["value"])


def screen_photos(count: int) -> list[list[str]]:
    """The sample ids of the first `count` development-set photos (each photo has two instructions)."""
    photos: dict[str, list[str]] = {}
    for line in DATASET_MANIFEST.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "screen" in row["splits"]:
            photos.setdefault(row["input_sha256"], []).append(row["sample_id"])
    return list(photos.values())[:count]


def write_pvc(run: RunRecord, reference: RunRecord, preferred: dict[str, str]) -> None:
    directory = Path(run.run_dir) / "results" / "local_judge"
    directory.mkdir(parents=True, exist_ok=True)
    rows = [{"seed": 42, "sample_id": s, "order": order, "preferred": choice}
            for s, choice in preferred.items() for order in ("ab", "ba")]
    (directory / f"pvc_vs_{Path(reference.run_dir).name}_seed42.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))


class PhotoLevelIntervalTest(unittest.TestCase):
    """Intervals resample photos: the two samples of a photo (Chinese and English instruction) go together."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.photos = screen_photos(6)
        self.assertTrue(all(len(samples) == 2 for samples in self.photos))

    def test_editscore_interval_treats_the_two_samples_of_a_photo_as_one_draw(self) -> None:
        ref, run = make_run(self.root, "d0"), make_run(self.root, "m")
        per_photo = [0.5, -0.5, 0.25, 0.0, -0.25, 1.0]
        drop = {s: d for samples, d in zip(self.photos, per_photo) for s in samples}
        for seed in (42, 1042):
            write_editscore(ref, seed, {s: 8.0 for s in drop})
            write_editscore(run, seed, {s: 8.0 + d for s, d in drop.items()})
        summary = {(r["metric"], r["sample_id"]): r for r in ev.EditScore().collect(run, ref)}[("delta_overall", None)]
        self.assertEqual((summary["n"], summary["photos"]), (12, 6))
        want = paired_bootstrap_ci(per_photo)
        for got, expected in zip((summary["value"], summary["ci_lo"], summary["ci_hi"]), want):
            self.assertAlmostEqual(got, expected)
        as_independent = paired_bootstrap_ci([drop[s] for s in sorted(drop)])
        self.assertGreater(summary["ci_hi"] - summary["ci_lo"], as_independent[2] - as_independent[1])

    def test_pvc_interval_treats_the_two_samples_of_a_photo_as_one_draw(self) -> None:
        ref, run = make_run(self.root, "d0"), make_run(self.root, "m")
        choices = ["candidate", "candidate", "baseline", "candidate", "baseline", "baseline"]
        write_pvc(run, ref, {s: choice for samples, choice in zip(self.photos, choices) for s in samples})
        net = {r["metric"]: r for r in ev.PVC().collect(run, ref)}["pvc_net"]
        self.assertEqual((net["n"], net["photos"]), (12, 6))
        want = paired_bootstrap_ci([1.0 if choice == "candidate" else -1.0 for choice in choices])
        for got, expected in zip((net["value"], net["ci_lo"], net["ci_hi"]), want):
            self.assertAlmostEqual(got, expected)

    def test_samples_outside_the_manifest_are_their_own_photo(self) -> None:
        ref, run = make_run(self.root, "d0"), make_run(self.root, "m")
        write_editscore(ref, 42, {"a": 8.0, "b": 9.0, "c": 7.0})
        write_editscore(run, 42, {"a": 7.0, "b": 9.5, "c": 7.0})
        summary = {(r["metric"], r["sample_id"]): r for r in ev.EditScore().collect(run, ref)}[("delta_overall", None)]
        self.assertEqual((summary["n"], summary["photos"]), (3, 3))
        self.assertEqual((summary["value"], summary["ci_lo"], summary["ci_hi"]), paired_bootstrap_ci([-1.0, 0.5, 0.0]))


class EvaluateOrchestrationTest(unittest.TestCase):
    def test_evaluate_skips_done_runs_and_runs_gpu_commands_once_per_batch(self) -> None:
        from editpace.toolkit.evaluation import evaluate
        from editpace.toolkit.results import ResultsStore

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        ref = make_run(root, "d0")
        done, todo = make_run(root, "done"), make_run(root, "todo")
        store = ResultsStore(root / "store")
        store.add(done.run_id, "speed", [{"metric": "p50_s", "sample_id": None, "value": 1.0}], version="speed-v1")
        store.add(done.run_id, "fidelity", [{"metric": "psnr_db", "sample_id": None, "value": 30.0}], version="fidelity-v1")
        calls, events = [], []
        evaluate([done, todo], ref, ["speed", "fidelity"], store, gpus=(0,),
                 run_command=lambda argv, gpu: (calls.append((argv, gpu)), events.append("run")),
                 wait=lambda gpus: events.append(("wait", gpus)))
        speed_runs = {r["run_id"] for r in store.rows(lambda r: r["evaluator"] == "speed")}
        self.assertEqual(speed_runs, {done.run_id, todo.run_id})
        self.assertEqual(store.rows(lambda r: r["run_id"] == done.run_id)[0]["value"], 1.0)  # not recomputed
        self.assertEqual(len(calls), 2)  # fidelity: objective + structural, one batch
        self.assertTrue(all(todo.run_dir in argv and done.run_dir not in argv for argv, _ in calls))
        self.assertTrue(all(gpu == 0 for _, gpu in calls))
        self.assertEqual(events, [("wait", (0,)), "run", ("wait", (0,)), "run"])  # GPU re-checked before each launch

    def test_editscore_also_scores_an_unscored_reference(self) -> None:
        from editpace.toolkit.evaluation import evaluate
        from editpace.toolkit.results import ResultsStore

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        ref, run = make_run(root, "d0"), make_run(root, "m")
        calls = []
        evaluate([run], ref, ["editscore"], ResultsStore(root / "store"), gpus=(2,),
                 run_command=lambda argv, gpu: calls.append(argv), wait=lambda gpus: None)
        [argv] = calls
        self.assertIn(ref.run_dir, argv)
        self.assertIn(run.run_dir, argv)


if __name__ == "__main__":
    unittest.main()
