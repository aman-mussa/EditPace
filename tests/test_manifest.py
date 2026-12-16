from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.manifest import (
    EXPECTED_LANGUAGES,
    EXPECTED_TASKS,
    assign_split_membership,
    target_dimensions,
)


class ManifestTest(unittest.TestCase):
    def test_nested_balanced_membership(self) -> None:
        records = []
        index = 0
        for task in sorted(EXPECTED_TASKS):
            for language in sorted(EXPECTED_LANGUAGES):
                for sample_number in range(12):
                    records.append(
                        {
                            "dataset_index": index,
                            "key": f"{task}-{language}-{sample_number}",
                            "task_type": task,
                            "instruction_language": language,
                        }
                    )
                    index += 1

        membership = assign_split_membership(records, 2511)
        counts = Counter(split for splits in membership.values() for split in splits)
        self.assertEqual(counts["smoke"], 22)
        self.assertEqual(counts["screen"], 44)
        self.assertEqual(counts["confirm"], 220)
        self.assertEqual(counts["final"], len(records))
        for splits in membership.values():
            if "smoke" in splits:
                self.assertIn("screen", splits)
                self.assertIn("confirm", splits)
            if "screen" in splits:
                self.assertIn("confirm", splits)

    def test_qwen_default_target_dimensions(self) -> None:
        width, height = target_dimensions(480, 576)
        self.assertEqual((width, height), (928, 1120))
        self.assertEqual(width % 32, 0)
        self.assertEqual(height % 32, 0)

    def test_same_source_key_is_allowed_across_languages(self) -> None:
        records = []
        index = 0
        for task in sorted(EXPECTED_TASKS):
            for language in sorted(EXPECTED_LANGUAGES):
                for sample_number in range(10):
                    records.append(
                        {
                            "dataset_index": index,
                            "key": f"{task}-shared-{sample_number}",
                            "task_type": task,
                            "instruction_language": language,
                        }
                    )
                    index += 1
        membership = assign_split_membership(records, 2511)
        self.assertEqual(len(membership), len(records))


if __name__ == "__main__":
    unittest.main()
