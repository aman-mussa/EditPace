"""Imported sets (toolkit/sets.py): your own photos and instructions as a split."""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from PIL import Image  # noqa: E402

from editpace.backends.base import InferenceBackend  # noqa: E402
from editpace.common import load_json, read_jsonl, stable_image_sha256, stable_seed  # noqa: E402
from editpace.contracts import BackendOutput  # noqa: E402
from editpace.runner import BenchmarkRunner  # noqa: E402
from editpace.toolkit import runs, sets  # noqa: E402


def photos(folder: Path) -> list[dict]:
    """Two photos and their edits in ``folder``, as read_entries returns them."""
    # Gradients, not flat colours: the runner refuses a blank (flat) generated image.
    Image.radial_gradient("L").resize((640, 480)).convert("RGB").save(folder / "cat.jpg")
    Image.linear_gradient("L").resize((500, 700)).convert("RGB").save(folder / "dog.png")
    lines = [{"image": "cat.jpg", "instruction": "make the sky purple"},
             {"image": "dog.png", "instruction": "把背景换成海边", "id": "dog1", "task_type": "background_change"}]
    (folder / "instructions.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
                                              encoding="utf-8")
    return sets.read_entries(folder)


class SetsTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.source, self.root = self.tmp / "source", self.tmp / "sets"
        self.source.mkdir()
        patcher = mock.patch.object(sets, "SETS_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)


class ImportSetTest(SetsTestCase):
    def test_import_writes_the_photos_and_a_manifest_in_the_dataset_shape(self) -> None:
        info = sets.import_set("trial", photos(self.source), taken=frozenset(runs.SPLITS))
        self.assertEqual(info["edits"], 2)
        rows = read_jsonl(self.root / "trial" / "manifest.jsonl")
        self.assertEqual([row["sample_id"] for row in rows], ["trial-001", "trial-dog1"])
        cat, dog = rows
        self.assertEqual(cat["image_path"], "images/001.jpg")
        self.assertIsNone(cat["dataset_index"])
        self.assertEqual((cat["instruction_language"], dog["instruction_language"]), ("en", "cn"))
        self.assertEqual((cat["task_type"], dog["task_type"]), ("custom", "background_change"))
        self.assertEqual(cat["splits"], ["trial"])
        self.assertEqual(cat["seed"], stable_seed(cat["key"], 2511))
        self.assertEqual((cat["target_width"] % 32, cat["target_height"] % 32), (0, 0))
        with Image.open(self.root / "trial" / dog["image_path"]) as image:
            self.assertEqual(stable_image_sha256(image), dog["input_sha256"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["trial"])  # no staging folder left

    def test_bad_input_is_refused_and_nothing_is_written(self) -> None:
        entries = photos(self.source)
        cases = {
            "built-in split": ("screen", entries),
            "bad name": ("My Set", entries),
            "missing photo": ("trial", entries + [{"image": str(self.source / "nope.jpg"), "instruction": "x"}]),
            "repeated id": ("trial", entries + [{**entries[1]}]),
        }
        for label, (name, given) in cases.items():
            with self.subTest(label), self.assertRaises(sets.SetError):
                sets.import_set(name, given, taken=frozenset(runs.SPLITS))
            self.assertFalse(self.root.exists() and any(self.root.iterdir()), label)
        (self.source / "instructions.jsonl").write_text('{"image": "cat.jpg"}\n', encoding="utf-8")
        with self.assertRaisesRegex(sets.SetError, "instruction"):
            sets.read_entries(self.source)

    def test_an_existing_set_is_replaced_only_when_asked(self) -> None:
        entries = photos(self.source)
        sets.import_set("trial", entries)
        with self.assertRaisesRegex(sets.SetError, "already exists"):
            sets.import_set("trial", entries[:1])
        sets.import_set("trial", entries[:1], replace=True)
        self.assertEqual(len(read_jsonl(self.root / "trial" / "manifest.jsonl")), 1)

    def test_the_command_imports_one_photo(self) -> None:
        from editpace import cli as toolkit

        Image.new("RGB", (300, 300), (9, 9, 9)).save(self.source / "one.png")
        out = io.StringIO()
        with redirect_stdout(out):
            code = toolkit.main(["import-set", "--name", "one", "--image", str(self.source / "one.png"),
                                 "--instruction", "add a hat"])
        self.assertEqual(code, 0)
        self.assertIn("--split one", out.getvalue())
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(toolkit.main(["import-set", "--name", "two", "--image", str(self.source / "one.png")]), 2)
        self.assertIn("--instruction", err.getvalue())


class FakeDataset(list):
    """What datasets.load_from_disk returns for one split: rows by index, and column_names."""

    def __init__(self, rows: list[dict]) -> None:
        super().__init__(rows)
        self.column_names = list(rows[0]) if rows else []


class BenchmarkImportTest(SetsTestCase):
    def test_a_benchmark_json_with_its_own_field_names(self) -> None:
        photos(self.source)
        listing = [{"file": {"name": "cat.jpg"}, "prompt": "make the sky purple", "uid": "A/1", "edit_type": "style"},
                   {"file": {"name": "dog.png"}, "prompt": "add snow", "uid": "A/2", "edit_type": "weather"}]
        (self.tmp / "bench.json").write_text(json.dumps(listing), encoding="utf-8")
        fields = {"image": "file.name", "instruction": "prompt", "id": "uid", "task_type": "edit_type"}
        entries = sets.read_table(self.tmp / "bench.json", fields, image_root=self.source)
        info = sets.import_set("bench", entries, kind="json", fields=fields, version="v1", source="bench.json")
        rows = read_jsonl(self.root / "bench" / "manifest.jsonl")
        self.assertEqual([r["sample_id"] for r in rows], ["bench-A_1", "bench-A_2"])  # ids made file-safe
        self.assertEqual([r["task_type"] for r in rows], ["style", "weather"])
        self.assertEqual((info["kind"], info["version"], info["fields"]["instruction"]), ("json", "v1", "prompt"))
        self.assertEqual(sets.set_info("bench")["manifest_sha256"], info["manifest_sha256"])

    def test_json_keyed_by_id_jsonl_and_limit(self) -> None:
        photos(self.source)
        (self.source / "keyed.json").write_text(json.dumps({"k1": {"image": "cat.jpg", "instruction": "a"},
                                                            "k2": {"image": "dog.png", "instruction": "b"}}))
        self.assertEqual([e["id"] for e in sets.read_table(self.source / "keyed.json")], ["k1", "k2"])
        # ImgEdit's records: "id" is the image path, shared by several edits of one photo; the key stays the id
        (self.source / "imgedit.json").write_text(json.dumps({"1001": {"id": "cat.jpg", "prompt": "a"},
                                                              "1002": {"id": "cat.jpg", "prompt": "b"}}))
        found = sets.read_table(self.source / "imgedit.json", {"image": "id", "instruction": "prompt"})
        self.assertEqual([(e["id"], Path(e["image"]).name) for e in found], [("1001", "cat.jpg"), ("1002", "cat.jpg")])
        named = sets.read_table(self.source / "imgedit.json", {"image": "id", "instruction": "prompt", "id": "id"})
        self.assertEqual([e["id"] for e in named], ["cat.jpg", "cat.jpg"])  # an id field named on purpose wins
        self.assertEqual(len(sets.read_table(self.source / "instructions.jsonl", limit=1)), 1)
        (self.source / "bad.json").write_text(json.dumps([{"image": "cat.jpg", "text": "a"}]))
        with self.assertRaisesRegex(sets.SetError, "no instruction in field 'instruction'"):
            sets.read_table(self.source / "bad.json")

    def test_a_hugging_face_dataset_saved_on_disk(self) -> None:
        reads = []
        images = [Image.radial_gradient("L").resize((320, 240)).convert("RGB"),
                  Image.linear_gradient("L").resize((240, 320)).convert("RGB")]

        class Rows(FakeDataset):
            def __getitem__(self, index):
                reads.append(index)
                return super().__getitem__(index)

        train = Rows([{"source_image": images[i], "edit": f"edit {i}", "key": f"gedit/{i}", "task": "t"} for i in range(2)])
        fake = types.SimpleNamespace(load_from_disk=lambda path: {"train": train, "test": Rows([])})
        fields = {"image": "source_image", "instruction": "edit", "id": "key", "task_type": "task"}
        with mock.patch.dict(sys.modules, {"datasets": fake}):
            with self.assertRaisesRegex(sets.SetError, "choose one with --hf-split"):
                sets.read_hf(self.tmp / "ds", fields)
            with self.assertRaisesRegex(sets.SetError, "no column"):
                sets.read_hf(self.tmp / "ds", {"image": "img"}, split="train")
            entries = sets.read_hf(self.tmp / "ds", fields, split="train", limit=2)
            sets.import_set("hfset", entries, kind="hf", fields=fields)
        rows = read_jsonl(self.root / "hfset" / "manifest.jsonl")
        self.assertEqual([r["sample_id"] for r in rows], ["hfset-gedit_0", "hfset-gedit_1"])
        self.assertEqual([r["image_path"] for r in rows], ["images/gedit_0.png", "images/gedit_1.png"])
        for row, image in zip(rows, images):
            with Image.open(self.root / "hfset" / row["image_path"]) as saved:
                self.assertEqual(stable_image_sha256(saved), row["input_sha256"])
            self.assertEqual(row["input_sha256"], stable_image_sha256(image))
        self.assertGreaterEqual(reads.count(0), 2)  # read once to hash and once to save: never all held at once

    def test_the_commands_import_a_json_and_list_the_sets(self) -> None:
        from editpace import cli as toolkit

        photos(self.source)
        (self.source / "b.jsonl").write_text(json.dumps({"img": "cat.jpg", "q": "add a hat"}) + "\n")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(toolkit.main(["import-set", "--name", "jb", "--json", str(self.source / "b.jsonl"),
                                           "--image-field", "img", "--instruction-field", "q", "--version", "v2"]), 0)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(toolkit.main(["sets"]), 0)
        self.assertRegex(out.getvalue(), r"jb\s+1 edits\s+json .*version v2  manifest [0-9a-f]{6}")
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(toolkit.main(["import-set", "--name", "x", "--json", "a.json", "--hf", "d"]), 2)
        self.assertIn("give one source", err.getvalue())


class SetAsSplitTest(SetsTestCase):
    def setUp(self) -> None:
        super().setUp()
        sets.import_set("trial", photos(self.source))

    def test_a_set_is_a_split_with_its_own_run_directories(self) -> None:
        manifest, name = runs.split_manifest("trial")
        self.assertEqual((manifest, name), (self.root / "trial" / "manifest.jsonl", "trial"))
        self.assertTrue(runs.is_set("trial"))
        self.assertFalse(runs.is_set("screen"))
        first = runs.run_dir_for("teacache", "t010", "trial", "ab" * 32).name
        self.assertRegex(first, r"^t010-ababababab-set[0-9a-f]{6}$")
        sets.import_set("trial", photos(self.source)[:1], replace=True)
        self.assertNotEqual(runs.run_dir_for("teacache", "t010", "trial", "ab" * 32).name, first)
        self.assertEqual(runs.run_dir_for("teacache", "t010", "screen", "ab" * 32).name, "t010-ababababab")





class RunnerReadsSetPhotosTest(SetsTestCase):
    def test_a_set_runs_from_its_files_without_loading_the_dataset(self) -> None:
        sets.import_set("trial", photos(self.source))
        manifest = self.root / "trial" / "manifest.jsonl"
        config = load_json(PROJECT_ROOT / "src/editpace/configs/qwen/d0.json")

        class Backend(InferenceBackend):
            name = "diffusers"

            def __init__(self, config):
                super().__init__(config)
                self.inputs = {}

            def initialize(self):
                return {}

            def generate(self, request):
                self.inputs[request.sample_id] = stable_image_sha256(request.input_image)
                return BackendOutput(image=request.input_image.resize((request.width, request.height)))

            def close(self):
                pass

        class Monitor:
            def __init__(self, *args):
                pass

            def start(self):
                return 0

            def set_phase(self, phase):
                pass

            def sample_now(self):
                pass

            def wait_until_at_most(self, limit, timeout):
                return True, 0

            def stop(self):
                return {}

        def no_dataset(path):
            raise AssertionError("an imported set must not load the dataset")

        backend = Backend(config)
        with mock.patch("editpace.runner.require_visible_gpus", return_value={"physical_device_token": "0"}), \
                mock.patch("editpace.runner.GpuMemoryMonitor", Monitor), \
                mock.patch.dict(sys.modules, {"datasets": types.SimpleNamespace(load_from_disk=no_dataset)}):
            summary = BenchmarkRunner(config, backend=backend).run(manifest, self.tmp / "run", split="trial")
        self.assertEqual(summary["status"], "passed")
        expected = {row["sample_id"]: row["input_sha256"] for row in read_jsonl(manifest)}
        self.assertEqual(backend.inputs, expected)
        done = read_jsonl(self.tmp / "run" / "results" / "inference.jsonl")
        self.assertEqual([row["status"] for row in done], ["passed", "passed"])

    def test_a_changed_photo_is_refused(self) -> None:
        sets.import_set("trial", photos(self.source))
        row = read_jsonl(self.root / "trial" / "manifest.jsonl")[0]
        Image.new("RGB", (640, 480), (0, 0, 0)).save(self.root / "trial" / row["image_path"])
        runner = BenchmarkRunner.__new__(BenchmarkRunner)
        runner.config, runner._manifest_dir = {}, self.root / "trial"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            runner._materialize_request(None, row, self.tmp / "sample")


if __name__ == "__main__":
    unittest.main()
