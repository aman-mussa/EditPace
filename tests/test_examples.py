from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.toolkit.examples import EXAMPLES_PATH, write_examples_manifest  # noqa: E402

MANIFEST = PROJECT_ROOT / "src" / "editpace" / "data" / "gedit_bench.jsonl"


class ExamplesManifestTest(unittest.TestCase):
    def build(self, examples_path: Path = EXAMPLES_PATH) -> dict[str, dict]:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "examples.jsonl"
            records = write_examples_manifest(examples_path, MANIFEST, out)
            written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, written)
        return {record["sample_id"]: record for record in records}

    def test_replaced_instruction_keeps_source(self) -> None:
        a1 = self.build()["example-A1"]
        self.assertEqual(a1["instruction"], "make the man play basketball")
        self.assertEqual(a1["source_instruction"], "Replace the sky in this image with blue skies and white clouds.")
        self.assertEqual(a1["splits"], ["examples"])
        self.assertEqual(a1["dataset_index"], 64)

    def test_kept_instruction_has_no_source(self) -> None:
        b1 = self.build()["example-B1"]
        self.assertEqual(b1["instruction"], "change the color of fire hydrant to lavender")
        self.assertNotIn("source_instruction", b1)
        self.assertEqual(self.build()["example-C1"]["instruction"], "Replace the text 'SHEFFIELD' with 'EDINBURGH'")

    def test_unknown_sample_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "examples.json"
            bad.write_text(json.dumps([{"id": "X", "sample_id": "gedit-9999", "instruction": None, "label": "x"}]))
            with self.assertRaises(KeyError):
                write_examples_manifest(bad, MANIFEST, Path(directory) / "out.jsonl")


if __name__ == "__main__":
    unittest.main()
