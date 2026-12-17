"""toolkit/paper.py: the paper's table of a split recomputed from raw files, and its comparison with a paper JSON."""
from __future__ import annotations

import io
import json
import shutil
import statistics
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.common import write_jsonl  # noqa: E402
from editpace.toolkit import paper  # noqa: E402
from editpace.toolkit.runs import RunRecord, save_record  # noqa: E402
from editpace.toolkit.stats import paired_bootstrap_ci  # noqa: E402

SAMPLES = [f"s{i:02d}" for i in range(40)]  # sorted as strings
PHOTO = {s: f"photo{i // 2}" for i, s in enumerate(SAMPLES)}  # two samples (two languages) per photo


def make_run(root: Path, method: str, variant: str, seconds: float, quality: dict[str, float],
             pvc: dict[str, str] | None = None, reference_dir: str = "") -> RunRecord:
    """A passed screen run with timing, PSNR, EditScore answers (one seed) and, against the reference, PVC answers."""
    run_dir = root / "screen" / method / f"{variant}-hash"
    results = run_dir / "results"
    write_jsonl(results / "inference.jsonl", [{"status": "passed", "sample_id": s, "candidate_sha256": f"{method}{s}",
                                                "timing": {"inference_wall_seconds": seconds}} for s in SAMPLES])
    write_jsonl(results / "objective_metrics.jsonl", [{"status": "passed", "sample_id": s, "psnr_db": 30.0 + i,
                                                       "lpips": 0.1} for i, s in enumerate(SAMPLES[:8])])
    write_jsonl(results / "local_judge" / "editscore_qwen3vl8b_seed42.jsonl", [
        {"sample_id": s, "parse_ok": True, "overall": q, "prompt_following": q, "consistency": q,
         "perceptual_quality": q} for s, q in quality.items()])
    if pvc:
        write_jsonl(results / "local_judge" / f"pvc_vs_{Path(reference_dir).name}_seed42.jsonl", [
            {"seed": 42, "sample_id": s, "order": order, "preferred": choice}
            for s, choice in pvc.items() for order in ("ab", "ba")])
    record = RunRecord(run_id=f"screen/{method}/{variant}-hash", method=method, variant=variant, split="screen",
                       config_hash="hash", config_path="", run_dir=str(run_dir), record_dir=str(run_dir), gpus=(0,),
                       status="passed")
    save_record(record)
    return record


class PaperTablesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.runs = self.root / "runs"
        manifest = self.root / "manifest.jsonl"
        write_jsonl(manifest, [{"sample_id": s, "input_sha256": PHOTO[s], "splits": ["screen"]} for s in SAMPLES])
        base = {s: 8.0 + (i ** 1.5 % 1.7) for i, s in enumerate(SAMPLES)}  # irregular: resampled means rarely tie
        self.base, self.fast_q = base, {s: q - (i ** 1.3 % 0.4) for i, (s, q) in enumerate(base.items())}
        self.ref = make_run(self.runs, "d0", "default", 80.23, base)
        self.fast = make_run(self.runs, "teacache", "t010", 40.0, self.fast_q,
                             pvc={s: ("baseline" if i % 4 == 0 else "candidate") for i, s in enumerate(SAMPLES)},
                             reference_dir=self.ref.run_dir)
        self.plain2 = make_run(self.runs, "uniform_steps", "s20", 40.1, {s: q - 0.2 for s, q in base.items()})
        self.plain4 = make_run(self.runs, "uniform_steps", "s10", 20.0, {s: q - 0.5 for s, q in base.items()})
        for target, value in (("split_manifest", lambda split: (manifest, "screen")),
                              ("reference_record", lambda split, root, model: self.ref)):
            patcher = mock.patch.object(paper, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def table(self, **kwargs):
        return paper.paper_tables("screen", current_only=False, root=self.runs, **kwargs)

    def test_a_run_gets_paired_photo_intervals_pvc_a_verdict_and_its_same_speed_plain(self) -> None:
        table = self.table()
        runs = {r["run_id"]: r for r in table["runs"]}
        self.assertEqual(table["subset_sizes"], {"all": 40})
        self.assertEqual(table["subset_photos"], {"all": 20})
        entry = runs[self.fast.run_id]
        self.assertAlmostEqual(entry["speedup"], 80.23 / 40.0)
        self.assertAlmostEqual(entry["psnr_db"], 33.5)
        diffs = [self.fast_q[s] - self.base[s] for s in SAMPLES]
        expected = list(paired_bootstrap_ci(diffs, clusters=[PHOTO[s] for s in SAMPLES]))
        self.assertEqual(entry["subsets"]["all"]["delta_overall"], expected)
        net = [-1.0 if i % 4 == 0 else 1.0 for i in range(40)]  # both orders agree, sorted samples
        self.assertEqual(entry["subsets"]["all"]["pvc_net"],
                         list(paired_bootstrap_ci(net, clusters=[PHOTO[s] for s in SAMPLES])))
        self.assertEqual(entry["subsets"]["all"]["n_pvc"], 40)
        self.assertIn(entry["subsets"]["all"]["verdict"], ("equivalent", "uncertain", "worse"))
        self.assertEqual(entry["vs_plain"]["plain"], "s20")  # 40.1 s is closer in speed than 20 s
        self.assertAlmostEqual(entry["vs_plain"]["subsets"]["all"]["delta_overall"][0],
                               statistics.fmean(self.fast_q[s] - (self.base[s] - 0.2) for s in SAMPLES))
        self.assertNotIn("vs_plain", runs[self.ref.run_id])
        self.assertIsNone(runs[self.ref.run_id]["subsets"]["all"]["pvc_net"])  # never D0 against itself
        self.assertEqual(table["meta"]["bound_positions"], [100, 1900])

    def test_compare_sorts_equal_old_position_reference_self_pvc_and_different(self) -> None:
        mine, old = self.table(), self.table(positions=paper.OLD_POSITIONS)
        theirs = json.loads(json.dumps(old))  # the paper's file: made at the old positions
        del theirs["meta"]
        ref_entry = next(r for r in theirs["runs"] if r["run_id"] == self.ref.run_id)
        ref_entry["subsets"]["all"].update({"pvc_net": [-0.01, -0.03, 0.0], "n_pvc": 40})  # D0 judged against itself
        theirs["runs"].append({"run_id": "screen/flux_d0/default-x", "method": "flux_d0", "variant": "default"})
        fast = next(r for r in theirs["runs"] if r["run_id"] == self.fast.run_id)
        fast["psnr_db"] += 1
        report = paper.compare(mine, theirs, old)
        self.assertTrue(report["old_position"])
        self.assertTrue(all(item["key"].endswith(".low") for item in report["old_position"]))
        self.assertEqual({item["key"].rsplit(".", 1)[-1] for item in report["reference_self_pvc"]},
                         {"n_pvc", "mean", "low", "high"})
        self.assertEqual([item["key"] for item in report["different"]], [f"runs[{self.fast.run_id}].psnr_db"])
        self.assertEqual(report["runs_only_in_paper"], ["screen/flux_d0/default-x"])
        self.assertEqual(report["values_only_in_paper"], [])

    def test_runs_of_another_root_are_added_and_the_first_root_wins(self) -> None:
        other = self.root / "other_runs"
        extra = make_run(other, "uniform_steps", "s11", 35.0, {s: 7.0 for s in SAMPLES})
        make_run(other, "teacache", "t010", 99.0, {s: 1.0 for s in SAMPLES})  # same run id as in the first root
        runs = {r["run_id"]: r for r in self.table(extra_roots=(other,))["runs"]}
        self.assertIn(extra.run_id, runs)
        self.assertAlmostEqual(runs[self.fast.run_id]["speedup"], 80.23 / 40.0)

    def test_a_named_reference_replaces_the_registry_d0(self) -> None:
        other = self.root / "other_runs"
        older = make_run(other, "d0", "older", 79.0, self.base)  # a D0 whose config hashes differently
        table = self.table(extra_roots=(other,), reference_id=older.run_id)
        runs = {r["run_id"]: r for r in table["runs"]}
        self.assertEqual(table["reference"], older.run_id)
        self.assertAlmostEqual(runs[self.fast.run_id]["speedup"], 79.0 / 40.0)
        with self.assertRaisesRegex(RuntimeError, "no passed run"):
            self.table(reference_id="screen/d0/missing")

    def test_compare_takes_the_reference_of_the_paper_table(self) -> None:
        from editpace import cli as toolkit

        other = self.root / "other_runs"
        older = make_run(other, "d0", "older", 79.0, self.base)
        theirs = self.table(extra_roots=(other,), reference_id=older.run_id, positions=paper.OLD_POSITIONS)
        del theirs["meta"]
        path = self.root / "theirs.json"
        path.write_text(json.dumps(theirs))
        out = self.root / "out"
        with redirect_stdout(io.StringIO()):
            code = toolkit.main(["paper", "--split", "screen", "--all-records", "--runs-root", str(self.runs),
                                 "--runs-root", str(other), "--compare", str(path), "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((out / "screen_tables.json").read_text())["reference"], older.run_id)

    def test_the_command_refuses_a_missing_runs_root(self) -> None:
        from editpace import cli as toolkit

        with redirect_stderr(io.StringIO()) as err:
            code = toolkit.main(["paper", "--split", "screen", "--runs-root", str(self.root / "nope"),
                                 "--out", str(self.root / "out")])
        self.assertEqual(code, 2)
        self.assertIn("no directory", err.getvalue())


if __name__ == "__main__":
    unittest.main()
