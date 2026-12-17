"""Judge and rule versions: rows carry the rule version and the judge setup, replaced rows are kept, and a new rule
re-collects from the raw outputs without running a judge again."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.toolkit import evaluators as ev  # noqa: E402
from editpace.toolkit.evaluation import evaluate  # noqa: E402
from editpace.toolkit.results import HISTORY_FILE, JUDGES_FILE, METRICS_FILE, ResultsStore, setup_id  # noqa: E402
from test_evaluators import make_run  # noqa: E402


def temp_root(test: unittest.TestCase) -> Path:
    root = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, root, ignore_errors=True)
    return root


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temp_root(self)
        self.store = ResultsStore(self.root)
        self.dir = self.root / "screen" / "m" / "v"

    def test_rows_carry_the_version_and_the_setup_id_and_the_setup_is_kept_once(self) -> None:
        setup = {"seeds": [42], "lora_sha256": "ab"}
        self.store.add("screen/m/v", "editscore", [{"metric": "mean_overall", "value": 8.0}],
                       version="editscore-official-v1", setup=setup)
        [row] = lines(self.dir / METRICS_FILE)
        self.assertEqual((row["version"], row["setup_id"]), ("editscore-official-v1", setup_id(setup)))
        judges = json.loads((self.dir / JUDGES_FILE).read_text(encoding="utf-8"))
        self.assertEqual({k: judges["editscore"][k] for k in ("version", "setup_id", "setup")},
                         {"version": "editscore-official-v1", "setup_id": setup_id(setup), "setup": setup})

    def test_a_new_collect_keeps_the_current_file_current_and_moves_the_old_rows_to_history(self) -> None:
        self.store.add("screen/m/v", "speed", [{"metric": "p50_s", "value": 10.0}], version="speed-v1", setup={})
        self.store.add("screen/m/v", "fidelity", [{"metric": "psnr_db", "value": 30.0}], version="fidelity-v1",
                       setup={})
        self.store.add("screen/m/v", "speed", [{"metric": "p50_s", "value": 9.0}], version="speed-v2", setup={})
        current = lines(self.dir / METRICS_FILE)
        self.assertEqual(sorted((r["evaluator"], r["value"], r["version"]) for r in current),
                         [("fidelity", 30.0, "fidelity-v1"), ("speed", 9.0, "speed-v2")])  # one row per metric
        [old] = lines(self.dir / HISTORY_FILE)
        self.assertEqual((old["value"], old["version"]), (10.0, "speed-v1"))
        self.assertIn("replaced_at", old)

    def test_without_a_version_the_store_writes_as_before(self) -> None:
        self.store.add("screen/m/v", "speed", [{"metric": "p50_s", "value": 10.0}])
        [row] = lines(self.dir / METRICS_FILE)
        self.assertNotIn("version", row)
        self.assertFalse((self.dir / JUDGES_FILE).exists())

    def test_the_setup_id_names_the_setup(self) -> None:
        self.assertEqual(setup_id({"a": 1, "b": [2]}), setup_id({"b": [2], "a": 1}))
        self.assertNotEqual(setup_id({"a": 1}), setup_id({"a": 2}))
        self.assertRegex(setup_id({}), r"^[0-9a-f]{12}$")


class EvaluatorVersionTest(unittest.TestCase):

    def test_setups_are_plain_json_even_where_the_judge_weights_are_missing(self) -> None:
        root = temp_root(self)
        reference = make_run(root, "d0")
        with mock.patch.object(ev, "judge_models", return_value=root / "no-models"):  # a folder without the weights
            for name, evaluator in ev.EVALUATORS.items():
                stamp = evaluator.stamp(reference)
                self.assertEqual(stamp["version"], evaluator.version)
                json.dumps(stamp["setup"])  # serialisable
            es = ev.EditScore().setup(reference)  # inside the patch: this machine may have the real weights
        self.assertEqual((es["seeds"], es["lora_sha256"]), (list(ev.EDITSCORE_SEEDS), None))
        self.assertRegex(es["script_sha256"], r"^[0-9a-f]{64}$")  # the judge's prompts live in its script

    def test_the_lora_weights_are_hashed_when_present(self) -> None:
        root = temp_root(self)
        lora = root / "models" / "EditScore-Qwen3-VL-8B-lora"
        lora.mkdir(parents=True)
        (lora / "adapter_model.safetensors").write_bytes(b"weights")
        (lora / "adapter_config.json").write_text("{}")
        with mock.patch.object(ev, "judge_models", return_value=root / "models"):
            first = ev.EditScore().setup(None)["lora_sha256"]
            (lora / "adapter_model.safetensors").write_bytes(b"other weights")
            second = ev.EditScore().setup(None)["lora_sha256"]
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertNotEqual(first, second)


class EvaluateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temp_root(self)
        self.ref, self.run = make_run(self.root, "d0"), make_run(self.root, "m", walls=(20.0,))
        self.store = ResultsStore(self.root / "store")
        self.calls: list[list[str]] = []

    def evaluate(self, names: list[str]) -> None:
        evaluate([self.run], self.ref, names, self.store, gpus=(0,),
                 run_command=lambda argv, gpu: self.calls.append(argv), wait=lambda gpus: None)


    def test_a_new_rule_collects_again_from_the_raw_outputs_without_running_the_judge(self) -> None:
        self.store.add(self.run.run_id, "fidelity", [{"metric": "psnr_db", "sample_id": None, "value": 30.0}])
        with mock.patch.object(ev.Fidelity, "version", "fidelity-v2"):
            self.evaluate(["fidelity"])
        self.assertEqual(self.calls, [])  # no metric command: only the rule changed
        current = self.store.rows(lambda r: r["run_id"] == self.run.run_id and r["evaluator"] == "fidelity")
        self.assertTrue(all(r["version"] == "fidelity-v2" for r in current))
        history = lines(Path(self.store.root) / self.run.run_id / HISTORY_FILE)
        self.assertEqual([r["value"] for r in history], [30.0])

    def test_a_run_never_scored_runs_its_judge_and_gets_the_current_version(self) -> None:
        self.evaluate(["speed", "fidelity"])
        self.assertEqual(len(self.calls), 2)  # fidelity: objective + structural
        speed = self.store.rows(lambda r: r["run_id"] == self.run.run_id and r["evaluator"] == "speed")
        self.assertTrue(speed and all(r["version"] == ev.Speed.version for r in speed))




if __name__ == "__main__":
    unittest.main()
