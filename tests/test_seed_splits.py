"""Seed-repeat splits: the confirmation samples generated again with other sampling seeds."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.common import read_jsonl, stable_seed  # noqa: E402
from editpace.toolkit import runs  # noqa: E402
from editpace.toolkit.runner import launch_command  # noqa: E402


def confirm_rows() -> dict[str, dict]:
    return {row["sample_id"]: row for row in read_jsonl(runs.DATASET_MANIFEST) if "confirm" in row["splits"]}


class SeedSplitTest(unittest.TestCase):
    def test_a_seed_split_is_the_confirmation_set_with_only_the_seeds_changed(self) -> None:
        original = confirm_rows()
        for split, sampling_seed in runs.SEED_SPLITS.items():
            manifest, name = runs.split_manifest(split)
            rows = {row["sample_id"]: row for row in read_jsonl(manifest)}
            with self.subTest(split=split):
                self.assertEqual(name, "confirm")
                self.assertEqual(set(rows), set(original))
                self.assertEqual(len(rows), 220)
                for sample, row in rows.items():
                    self.assertEqual(row["seed"], stable_seed(row["key"], sampling_seed))
                    self.assertNotEqual(row["seed"], original[sample]["seed"])
                    self.assertEqual({k: v for k, v in row.items() if k != "seed"},
                                     {k: v for k, v in original[sample].items() if k != "seed"})

    def test_the_repeats_use_different_seeds_and_the_manifest_is_reproducible(self) -> None:
        first, second = (runs.split_manifest(split)[0] for split in sorted(runs.SEED_SPLITS)[:2])
        self.assertNotEqual([r["seed"] for r in read_jsonl(first)], [r["seed"] for r in read_jsonl(second)])
        before = first.read_bytes()
        runs.split_manifest(sorted(runs.SEED_SPLITS)[0])
        self.assertEqual(first.read_bytes(), before)
        self.assertNotIn(2511, runs.SEED_SPLITS.values())  # 2511 is the seed of the dataset manifest itself

    def test_runs_of_a_seed_split_live_in_their_own_folder_and_read_its_manifest(self) -> None:
        split = sorted(runs.SEED_SPLITS)[0]
        with tempfile.TemporaryDirectory() as tmp:
            (_, record) = runs.plan_runs(["uniform_steps:s10"], split, root=Path(tmp))
            self.assertEqual(Path(record.run_dir).parts[-3:-1], (split, "uniform_steps"))
            argv, _ = launch_command(record, (0,))
            self.assertEqual(argv[argv.index("--manifest") + 1], str(runs.split_manifest(split)[0]))
            self.assertEqual(argv[argv.index("--split") + 1], "confirm")
            (_, same) = runs.plan_runs(["uniform_steps:s10"], "confirm", root=Path(tmp))
            self.assertNotEqual(same.run_dir, record.run_dir)
            self.assertEqual(json.loads(Path(record.config_path).read_text()),
                             json.loads(Path(same.config_path).read_text()))  # same config, other seeds


if __name__ == "__main__":
    unittest.main()
