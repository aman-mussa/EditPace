from __future__ import annotations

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
from editpace.toolkit import runs  # noqa: E402
from editpace.toolkit.results import ResultsStore  # noqa: E402
from helpers import make_method  # noqa: E402


class RunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.cls = make_method("tk_runs_m", steps=20)
        tk.register(self.cls)
        self.addCleanup(tk.unregister, "tk_runs_m")

    def plan(self) -> list[runs.RunRecord]:
        planned = runs.plan_runs(["tk_runs_m"], "screen", all_variants=False, root=self.root)
        return [record for record in planned if record.method == "tk_runs_m"]  # its D0 is planned too

    def test_new_run_is_pending_with_config_written(self) -> None:
        [record] = self.plan()
        self.assertEqual(record.status, "pending")
        self.assertFalse(record.resumed)
        self.assertEqual(json.loads(Path(record.config_path).read_text())["config_id"], "tk_runs_m-v")
        self.assertTrue(record.run_id.startswith("screen/tk_runs_m/v-"))

    def test_changed_params_get_new_run_dir(self) -> None:
        [first] = self.plan()
        runs.save_record(first.with_status("passed"))
        tk.unregister("tk_runs_m")
        tk.register(make_method("tk_runs_m", steps=24))
        [second] = self.plan()
        self.assertNotEqual(first.run_dir, second.run_dir)
        self.assertEqual(runs.load_record(Path(first.record_dir)).status, "passed")

    def test_passed_run_is_skipped(self) -> None:
        [record] = self.plan()
        runs.save_record(record.with_status("passed"))
        self.assertEqual(self.plan(), [])

    def test_failed_run_is_planned_as_resumed(self) -> None:
        [record] = self.plan()
        runs.save_record(record.with_status("failed"))
        [again] = self.plan()
        self.assertTrue(again.resumed)
        self.assertEqual(again.run_dir, record.run_dir)

    def test_interrupted_record_of_a_finished_run_is_marked_passed(self) -> None:
        # The scheduler died while its job finished: relaunching with --resume would refuse the completed run.
        [record] = self.plan()
        runs.save_record(record.with_status("running"))
        summary = Path(record.run_dir) / "results" / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"status": "passed"}))
        self.assertEqual(self.plan(), [])
        self.assertEqual(runs.load_record(Path(record.record_dir)).status, "passed")

    def test_a_record_with_fields_of_another_release_still_loads(self) -> None:
        [record] = self.plan()
        runs.save_record(record.with_status("passed"))
        path = Path(record.record_dir) / runs.RECORD_FILE
        data = json.loads(path.read_text())
        data["speed_source"] = "fixed reference"  # written by an older release
        path.write_text(json.dumps(data))
        loaded = runs.load_record(Path(record.record_dir))
        self.assertEqual((loaded.run_id, loaded.status), (record.run_id, "passed"))


class ExamplesIdentityTest(unittest.TestCase):
    def test_editing_an_example_gets_new_runs_and_a_fresh_manifest(self) -> None:
        from unittest import mock

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        examples, manifest = tmp / "examples.json", tmp / "manifest.jsonl"
        examples.write_text(json.dumps([{"id": "A1", "sample_id": "gedit-0064", "instruction": None}]))
        with mock.patch.object(runs, "EXAMPLES_PATH", examples), \
                mock.patch.dict(runs.SPLITS, {"examples": (manifest, "examples")}):
            first_dir = runs.run_dir_for("m", "v", "examples", "a" * 64)
            runs.split_manifest("examples")
            first = manifest.read_text()
            examples.write_text(json.dumps([{"id": "A1", "sample_id": "gedit-0122", "instruction": None}]))
            self.assertNotEqual(runs.run_dir_for("m", "v", "examples", "a" * 64), first_dir)
            runs.split_manifest("examples")
            self.assertNotEqual(manifest.read_text(), first)
            self.assertIn("\"dataset_index\": 122", manifest.read_text())
        self.assertEqual(runs.run_dir_for("m", "v", "screen", "a" * 64).name, "v-aaaaaaaaaa")


class ResultsStoreTest(unittest.TestCase):
    def test_summary_excludes_per_sample_rows(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        store = ResultsStore(root)
        store.add("screen/m/v-abc", "speed", [
            {"metric": "p50_s", "sample_id": None, "value": 40.0},
            {"metric": "wall_s", "sample_id": "gedit-0001", "value": 41.0},
        ])
        out = root / "summary.json"
        store.export_summary(out)
        rows = json.loads(out.read_text())
        self.assertEqual([r["metric"] for r in rows], ["p50_s"])
        self.assertEqual(rows[0]["run_id"], "screen/m/v-abc")
        self.assertEqual(rows[0]["evaluator"], "speed")

    def test_adding_an_evaluator_again_replaces_its_rows(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        store = ResultsStore(root)
        store.add("screen/m/v-abc", "speed", [{"metric": "p50_s", "sample_id": None, "value": 40.0}])
        store.add("screen/m/v-abc", "speed", [{"metric": "p50_s", "sample_id": None, "value": 39.0}])
        store.add("screen/m/v-abc", "fidelity", [{"metric": "psnr_db", "sample_id": None, "value": 30.0}])
        values = {(r["evaluator"], r["metric"]): r["value"] for r in store.rows()}
        self.assertEqual(values, {("speed", "p50_s"): 39.0, ("fidelity", "psnr_db"): 30.0})


if __name__ == "__main__":
    unittest.main()
