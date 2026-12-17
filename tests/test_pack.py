"""toolkit/pack.py: a results package rebuilds the same table without the images or the original folders."""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.common import read_jsonl, write_jsonl  # noqa: E402
from editpace.toolkit import pack as pk  # noqa: E402
from editpace.toolkit import paper  # noqa: E402
from editpace.toolkit.runs import RECORD_FILE, load_record, save_record  # noqa: E402
from test_paper import PHOTO, SAMPLES, make_run  # noqa: E402


def add_paths(record, model_dir: str) -> None:
    """Absolute paths as a real run has them: its own images, an input photo elsewhere, a model folder."""
    path = Path(record.run_dir) / "results" / "inference.jsonl"
    rows = read_jsonl(path)
    for row in rows:
        row["candidate_path"] = f"{record.run_dir}/samples/{row['sample_id']}/candidate.png"
        row["input_path"] = f"/home/someone/data/GEdit-Bench/{row['sample_id']}.png"
    write_jsonl(path, rows)
    Path(record.config_path).write_text(json.dumps({"model": f"{model_dir}/Qwen-Image-Edit-2511", "steps": 40}))


class PackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.runs = self.root / "runs"
        manifest = self.root / "manifest.jsonl"
        write_jsonl(manifest, [{"sample_id": s, "input_sha256": PHOTO[s], "splits": ["screen"]} for s in SAMPLES])
        base = {s: 8.0 + (i ** 1.5 % 1.7) for i, s in enumerate(SAMPLES)}
        ref = make_run(self.runs, "d0", "default", 80.23, base)
        outside = self.root / "imported" / "d0-screen"  # an imported D0: its outputs stay where they were
        shutil.move(str(Path(ref.run_dir) / "results"), str(outside / "results"))
        self.ref = replace(ref, run_dir=str(outside), external=True, config_path=str(Path(ref.record_dir) / "c.json"))
        save_record(self.ref)
        self.fast = make_run(self.runs, "teacache", "t010", 40.0, {s: q - 0.1 for s, q in base.items()},
                             pvc={s: ("baseline" if i % 4 == 0 else "candidate") for i, s in enumerate(SAMPLES)},
                             reference_dir=str(outside))
        self.fast = replace(self.fast, config_path=str(Path(self.fast.record_dir) / "config.json"))
        save_record(self.fast)
        self.plain = make_run(self.runs, "uniform_steps", "s20", 40.1, {s: q - 0.2 for s, q in base.items()})
        self.plain = replace(self.plain, config_path=str(Path(self.plain.record_dir) / "config.json"))
        save_record(self.plain)
        for record in (self.ref, self.fast, self.plain):
            add_paths(record, "/home/someone/models")
        patcher = mock.patch.object(paper, "split_manifest", lambda split: (manifest, "screen"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.table_file = self.root / "screen_tables.json"
        self.source = paper.paper_tables("screen", current_only=False, root=self.runs, reference_id=self.ref.run_id)
        self.table_file.write_text(json.dumps({k: v for k, v in self.source.items() if k != "meta"}))
        self.out = self.root / "package"

    def test_the_package_rebuilds_the_same_table(self) -> None:
        info = pk.pack(self.out, [self.runs], tables=[self.table_file])
        self.assertEqual(info["references"], {"qwen/screen": self.ref.run_id})
        self.assertEqual(info["runs_count"], 3)
        self.assertEqual({run["samples"] for run in info["runs"]}, {len(SAMPLES)})
        shutil.rmtree(self.runs)  # nothing of the original folders is read any more
        shutil.rmtree(self.root / "imported")
        package = pk.package_info(self.out / "runs")
        rebuilt = paper.paper_tables("screen", current_only=False, root=self.out / "runs",
                                     reference_id=package["references"]["qwen/screen"])
        self.assertEqual({k: v for k, v in rebuilt.items() if k != "meta"},
                         {k: v for k, v in self.source.items() if k != "meta"})
        fast = {r["run_id"]: r for r in rebuilt["runs"]}[self.fast.run_id]
        self.assertIsNotNone(fast["subsets"]["all"]["pvc_net"])  # its PVC file follows the reference's new folder

    def test_paths_become_relative_and_nothing_local_is_left(self) -> None:
        pk.pack(self.out, [self.runs], tables=[self.table_file])
        folder = self.out / "runs" / self.fast.run_id
        judges = sorted(p.name for p in (folder / "results" / "local_judge").iterdir())
        self.assertIn(f"pvc_vs_{Path(self.ref.run_id).name}_seed42.jsonl", judges)
        row = read_jsonl(folder / "results" / "inference.jsonl")[0]
        self.assertEqual(row["candidate_path"], f"samples/{row['sample_id']}/candidate.png")
        self.assertEqual(row["input_path"], f"<local>/{row['sample_id']}.png")
        self.assertEqual(json.loads((folder / "config.json").read_text())["model"], "<local>/Qwen-Image-Edit-2511")
        record = json.loads((folder / RECORD_FILE).read_text())
        self.assertEqual((record["run_dir"], record["record_dir"], record["config_path"]), (".", ".", "config.json"))
        loaded = load_record(folder)
        self.assertEqual(Path(loaded.run_dir), folder.resolve())
        self.assertEqual(pk.leaks(self.out), [])
        self.assertTrue((self.out / "tables" / "screen_tables.json").is_file())

    def test_the_paper_command_takes_the_package_reference_and_all_its_runs(self) -> None:
        from editpace import cli

        pk.pack(self.out, [self.runs], tables=[self.table_file])
        with redirect_stdout(io.StringIO()):
            code = cli.main(["paper", "--split", "screen", "--runs-root", str(self.out / "runs"), "--compare",
                             str(self.out / "tables" / "screen_tables.json"), "--out", str(self.root / "rebuilt")])
        report = json.loads((self.root / "rebuilt" / "screen_compare.json").read_text())
        self.assertEqual((code, report["different"], report["runs_only_in_toolkit"]), (0, [], []))

    def test_a_copy_with_other_content_in_a_later_root_is_noted(self) -> None:
        other = self.root / "other_runs"
        make_run(other, "uniform_steps", "s20", 41.0, {s: 1.0 for s in SAMPLES})  # same run id, other results
        info = pk.pack(self.out, [self.runs, other], tables=[self.table_file])
        [noted] = info["same_id_other_content"]
        self.assertEqual(noted["run_id"], self.plain.run_id)
        self.assertIn("results/inference.jsonl", noted["files_differing"])
        self.assertFalse((self.out / ".compare").exists())

    def test_refusals(self) -> None:
        with self.assertRaisesRegex(pk.PackError, "no runs chosen"):
            pk.pack(self.out, [self.runs])
        with self.assertRaisesRegex(pk.PackError, "in no runs root"):
            pk.pack(self.out, [self.runs], run_ids={"screen/d0/missing-x"})
        (self.out / "x").mkdir(parents=True)
        with self.assertRaisesRegex(pk.PackError, "not empty"):
            pk.pack(self.out, [self.runs], tables=[self.table_file])

    def test_a_table_names_its_runs_and_its_reference(self) -> None:
        self.assertEqual(pk.run_ids_in(self.table_file), {self.ref.run_id, self.fast.run_id, self.plain.run_id})


if __name__ == "__main__":
    unittest.main()
