from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from editpace.jobs import analyze_vcreward as av  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class VCRewardAnalysisTest(unittest.TestCase):
    def test_both_order_rule_abstains_and_human_ties_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write(root / "labels.jsonl", [
                {"key": "k1", "instruction": "", "winner": "Image A", "task": "t"},
                {"key": "k2", "instruction": "", "winner": "Image B", "task": "t"},
                {"key": "k3", "instruction": "", "winner": "tie", "task": "t"},
            ])
            # Verdicts are already expressed in the dataset's A/B labels.
            # One seed split over two shard files must be analysed as a single seed.
            write(root / "pvc_seed42_shard0of2.jsonl", [
                {"key": "k1", "seed": 42, "order": "as_given", "verdict": "A"},
                {"key": "k1", "seed": 42, "order": "swapped", "verdict": "A"},
            ])
            write(root / "pvc_seed42_shard1of2.jsonl", [
                {"key": "k2", "seed": 42, "order": "as_given", "verdict": "B"},
                {"key": "k2", "seed": 42, "order": "swapped", "verdict": "A"},
                {"key": "k3", "seed": 42, "order": "as_given", "verdict": "A"},
                {"key": "k3", "seed": 42, "order": "swapped", "verdict": "A"},
            ])
            write(root / "editscore_seed42.jsonl", [
                {"key": "k1", "seed": 42, "image": "A", "parse_ok": True, "consistency": 9.0, "overall": 8.0},
                {"key": "k1", "seed": 42, "image": "B", "parse_ok": True, "consistency": 7.0, "overall": 8.0},
                {"key": "k2", "seed": 42, "image": "A", "parse_ok": True, "consistency": 9.0, "overall": 7.0},
                {"key": "k2", "seed": 42, "image": "B", "parse_ok": False},
            ])
            out = root / "summary.json"
            argv = ["x", "--export-dir", str(root), "--judge-dir", str(root), "--output", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                self.assertEqual(av.main(), 0)
            rules = json.loads(out.read_text(encoding="utf-8"))["rules"]

        both = rules["PVC 正反两次一致（种子 42）"]
        self.assertEqual(both["n"], 2)            # the human tie k3 is left out
        self.assertEqual(both["accuracy"], 0.5)   # k1 right, k2 abstains -> miss
        self.assertEqual(both["coverage"], 0.5)
        self.assertEqual(both["precision"], 1.0)
        single = rules["PVC 单次判断（种子 42，原顺序）"]
        self.assertEqual(single["accuracy"], 1.0)
        consistency = rules["EditScore 一致性分（1 个种子平均，高者胜）"]
        self.assertEqual(consistency["accuracy"], 0.5)  # k1 right; k2 has one unparsed image -> abstain
        overall = rules["EditScore 总分 O（1 个种子平均，高者胜）"]
        self.assertEqual(overall["coverage"], 0.0)      # k1 equal overall -> tie, k2 abstains
        self.assertEqual(rules["_editscore_parse_failures"], 1)


if __name__ == "__main__":
    unittest.main()
