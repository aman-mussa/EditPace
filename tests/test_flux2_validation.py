from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.validation import validate_judge_payload


class ValidationTest(unittest.TestCase):
    def test_rejects_incomplete_judge_payload(self) -> None:
        with self.assertRaises(ValueError):
            validate_judge_payload({"sample_id": "missing-fields"})


if __name__ == "__main__":
    unittest.main()
