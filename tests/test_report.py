"""``editpace report``: one row per run, without the reference run itself."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editpace.toolkit.method import build_config, config_hash, get_variant  # noqa: E402
from editpace.toolkit.report import render  # noqa: E402
from editpace.toolkit.runs import RunRecord  # noqa: E402


def record(ref: str) -> RunRecord:
    method, variant = get_variant(ref)
    return RunRecord(run_id=ref, method=method.name, variant=variant.name, split="screen",
                     config_hash=config_hash(build_config(method, variant)), config_path="", run_dir="", record_dir="",
                     gpus=(0,), status="passed")


class ReportTest(unittest.TestCase):
    def test_a_row_per_run_fastest_first(self) -> None:
        def row(run, metric, value, **extra):
            return {"run_id": run, "metric": metric, "sample_id": None, "value": value, **extra}

        rows = [row("teacache:t010", "speedup_vs_d0", 1.8), row("teacache:t020", "speedup_vs_d0", 2.7),
                row("teacache:t010", "delta_overall", 0.01, ci_lo=-0.05, ci_hi=0.06, photos=44)]
        text = render([record("d0:default"), record("teacache:t010"), record("teacache:t020")], rows)
        self.assertLess(text.index("teacache:t020"), text.index("teacache:t010"))
        self.assertNotIn("d0:default", text)
        self.assertIn("| teacache:t010 | 1.80x | - | - | - | +0.01 [-0.05, +0.06] | 44 | equivalent |", text)


if __name__ == "__main__":
    unittest.main()
