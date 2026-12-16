from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.toolkit import method as tk  # noqa: E402
from editpace.toolkit.export import run_rows, sample_rows, write_csv  # noqa: E402
from editpace.toolkit.runs import RunRecord  # noqa: E402
from helpers import make_method  # noqa: E402


def record(root: Path, split: str = "screen") -> RunRecord:
    run_id = f"{split}/tk_exp/v-abc"
    return RunRecord(run_id=run_id, method="tk_exp", variant="v", split=split, config_hash="abc",
                     config_path="c.json", run_dir=str(root / "run"), record_dir=str(root / "rec"), gpus=(0, 1),
                     status="passed")


def row(metric, value, lo=None, hi=None, sample_id=None, evaluator="editscore"):
    return {"run_id": "screen/tk_exp/v-abc", "evaluator": evaluator, "metric": metric, "sample_id": sample_id,
            "value": value, "ci_lo": lo, "ci_hi": hi, "n": 44, "reference": None}


class ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        tk.register(make_method("tk_exp"))
        self.addCleanup(tk.unregister, "tk_exp")
        self.methods = {"tk_exp": tk.all_methods()["tk_exp"]}
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_run_rows_put_each_metric_in_a_column_with_its_interval_and_verdict(self) -> None:
        rows = [row("speedup_vs_d0", 2.5, evaluator="speed"), row("delta_overall", 0.03, -0.05, 0.11),
                row("delta_perceptual_quality", -0.1, -0.2, -0.01), row("delta_overall", -1.0, sample_id="gedit-0001")]
        [out] = run_rows(self.methods, [record(self.root)], rows)
        self.assertEqual(out["speedup_vs_d0"], 2.5)
        self.assertEqual((out["delta_overall"], out["delta_overall_ci_lo"], out["delta_overall_ci_hi"]),
                         (0.03, -0.05, 0.11))
        self.assertEqual(out["verdict"], "equivalent")
        self.assertEqual(out["warnings"], "pq")  # perceptual quality interval is below 0
        self.assertEqual(out["representative"], True)
        self.assertEqual(out["gpus"], 2)
        self.assertEqual(out["run_dir"], str(self.root / "run"))
        self.assertIsNone(out["psnr_db"])  # not evaluated -> empty cell

    def test_sample_rows_join_timing_fidelity_and_judge_per_image(self) -> None:
        results = self.root / "run" / "results"
        results.mkdir(parents=True)
        (results / "inference.jsonl").write_text(json.dumps(
            {"sample_id": "gedit-0001", "task_type": "color_alter", "instruction_language": "en", "status": "passed",
             "timing": {"inference_wall_seconds": 30.5}, "candidate_path": "/x/candidate.png"}) + "\n")
        (results / "objective_metrics.jsonl").write_text(json.dumps(
            {"sample_id": "gedit-0001", "psnr_db": 33.0, "lpips": 0.03}) + "\n")
        rows = [row("delta_overall", -0.25, sample_id="gedit-0001")]
        [out] = sample_rows([record(self.root)], rows)
        self.assertEqual((out["sample_id"], out["task_type"], out["inference_wall_seconds"]),
                         ("gedit-0001", "color_alter", 30.5))
        self.assertEqual((out["psnr_db"], out["lpips"], out["ssim"]), (33.0, 0.03, None))
        self.assertEqual(out["delta_overall"], -0.25)

    def test_csv_leaves_missing_values_empty(self) -> None:
        path = self.root / "t.csv"
        write_csv(path, [{"a": 1, "b": None}, {"a": 2.5, "b": "x"}])
        with path.open(newline="", encoding="utf-8") as f:
            self.assertEqual(list(csv.DictReader(f)), [{"a": "1", "b": ""}, {"a": "2.5", "b": "x"}])


if __name__ == "__main__":
    unittest.main()
