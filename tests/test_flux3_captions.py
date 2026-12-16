"""Cached FLUX.3 prompt-upsampler captions: record format, lookup and the checks on every lookup (no GPU)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

from editpace.common import stable_image_sha256  # noqa: E402
from editpace.flux3_captions import (  # noqa: E402
    CAPTION_FIELDS,
    build_cache,
    cached_caption,
    caption_record,
    drop_incomplete_line,
    instruction_sha256,
    manifest_input_image,
    pending_entries,
    read_caption_cache,
    upsampler_model_path,
)

PUP = "black-forest-labs/flux-3-image-klein-pup"
LOADER = PACKAGE / "configs" / "flux3" / "loader"


def manifest(sample_id: str = "gedit-0031", instruction: str = "背景换成夜景的都市") -> dict:
    return {"sample_id": sample_id, "instruction": instruction, "dataset_index": 0, "key": "k0",
            "input_sha256": "unused", "seed": 1081814857, "target_width": 800, "target_height": 1312}


def write(directory: Path, name: str, records: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")


def record(sample_id: str = "gedit-0031", instruction: str = "背景换成夜景的都市", caption: str = "A night city.",
           upsampler: str = PUP) -> dict:
    return caption_record(manifest(sample_id, instruction), caption=caption, tokens=235, seconds=10.864,
                          upsampler=upsampler)


class RecordTest(unittest.TestCase):
    def test_instruction_hash_is_the_sha256_of_its_utf8_text(self) -> None:
        self.assertEqual(instruction_sha256("背景换成夜景的都市"),
                         hashlib.sha256("背景换成夜景的都市".encode("utf-8")).hexdigest())

    def test_a_record_names_sample_instruction_caption_cost_and_weights(self) -> None:
        cached = record()
        self.assertEqual(set(CAPTION_FIELDS) - set(cached), set())
        self.assertEqual(cached["sample_id"], "gedit-0031")
        self.assertEqual(cached["instruction_sha256"], instruction_sha256("背景换成夜景的都市"))
        self.assertEqual((cached["caption"], cached["caption_tokens"], cached["upsampler_seconds"]),
                         ("A night city.", 235, 10.864))
        self.assertEqual(cached["upsampler_model_path"], PUP)

    def test_the_upsampler_weights_are_the_ones_the_loader_names(self) -> None:
        self.assertEqual(upsampler_model_path(LOADER), PUP)


class LookupTest(unittest.TestCase):
    def test_a_cached_caption_is_found_by_sample_and_checked_against_the_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp), "screen.jsonl", [record(), record("gedit-0146", "把狗换成猫", "A cat.")])
            cache = read_caption_cache(Path(tmp), PUP)
        self.assertEqual(set(cache), {"gedit-0031", "gedit-0146"})
        self.assertEqual(cached_caption(cache, "gedit-0146", "把狗换成猫")["caption"], "A cat.")
        with self.assertRaisesRegex(ValueError, "another instruction"):
            cached_caption(cache, "gedit-0146", "把狗换成兔子")
        with self.assertRaisesRegex(KeyError, "editpace.jobs.flux3_captions"):
            cached_caption(cache, "gedit-0206", "x")

    def test_a_sample_cached_in_two_splits_must_have_one_caption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp), "screen.jsonl", [record()])
            write(Path(tmp), "confirm.jsonl", [record(), record("gedit-0146", "把狗换成猫", "A cat.")])
            self.assertEqual(len(read_caption_cache(Path(tmp), PUP)), 2)
            write(Path(tmp), "final.jsonl", [record(caption="A night city at dusk.")])
            with self.assertRaisesRegex(ValueError, "gedit-0031"):
                read_caption_cache(Path(tmp), PUP)

    def test_captions_of_other_upsampler_weights_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp), "screen.jsonl", [record(upsampler="someone/other-pup")])
            with self.assertRaisesRegex(ValueError, "other-pup"):
                read_caption_cache(Path(tmp), PUP)

    def test_incomplete_or_empty_records_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            incomplete = record()
            del incomplete["instruction_sha256"]
            write(Path(tmp), "screen.jsonl", [incomplete])
            with self.assertRaisesRegex(ValueError, "instruction_sha256"):
                read_caption_cache(Path(tmp), PUP)
            write(Path(tmp), "screen.jsonl", [record(caption="  ")])
            with self.assertRaisesRegex(ValueError, "empty"):
                read_caption_cache(Path(tmp), PUP)

    def test_a_missing_cache_stops_before_any_weights_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "editpace.jobs.flux3_captions"):
                read_caption_cache(Path(tmp) / "captions", PUP)


class FakeUpsampler:
    def __init__(self, captions: dict[str, list[str]]) -> None:
        self.captions = {instruction: list(answers) for instruction, answers in captions.items()}
        self.calls: list[tuple[str, str]] = []

    def caption(self, instruction: str, image: str) -> str:
        self.calls.append((instruction, image))
        answers = self.captions[instruction]
        return answers.pop(0) if len(answers) > 1 else answers[0]

    def tokens(self, caption: str) -> int:
        return len(caption.split())


def clock(*times: float):
    return iter(times).__next__


class BuildCacheTest(unittest.TestCase):
    def test_each_sample_is_captioned_once_after_one_untimed_warm_up_call(self) -> None:
        entries = [manifest("gedit-0031", "a"), manifest("gedit-0146", "b")]
        upsampler = FakeUpsampler({"a": ["Caption of a."], "b": ["Caption of b, longer."]})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "screen.jsonl"
            written = build_cache(entries, lambda e: f"image-{e['sample_id']}", upsampler, out, PUP,
                                  clock=clock(100.0, 110.5, 200.0, 211.0))
            cache = read_caption_cache(Path(tmp), PUP)
        self.assertEqual(upsampler.calls, [("a", "image-gedit-0031"), ("a", "image-gedit-0031"),
                                           ("b", "image-gedit-0146")])
        self.assertEqual([r["sample_id"] for r in written], ["gedit-0031", "gedit-0146"])
        self.assertEqual((cache["gedit-0031"]["caption"], cache["gedit-0031"]["caption_tokens"],
                          cache["gedit-0031"]["upsampler_seconds"]), ("Caption of a.", 3, 10.5))
        self.assertEqual(cache["gedit-0146"]["upsampler_seconds"], 11.0)
        self.assertEqual(cache["gedit-0146"]["instruction_sha256"], instruction_sha256("b"))

    def test_a_rerun_captions_only_the_samples_not_yet_cached(self) -> None:
        entries = [manifest("gedit-0031", "a"), manifest("gedit-0146", "b"), manifest("gedit-0206", "c")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "screen.jsonl"
            self.assertEqual(pending_entries(entries, out), entries)  # no file yet
            write(Path(tmp), "screen.jsonl", [record("gedit-0031", "a"), record("gedit-0146", "b", "B.")])
            self.assertEqual(pending_entries(entries, out), entries[2:])
            write(Path(tmp), "screen.jsonl", [record("gedit-0031", "a changed")])
            with self.assertRaisesRegex(ValueError, "gedit-0031"):
                pending_entries(entries, out)

    def test_an_upsampler_that_does_not_repeat_itself_stops_the_build(self) -> None:
        upsampler = FakeUpsampler({"a": ["First caption.", "Second caption."]})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "greedy"):
                build_cache([manifest("gedit-0031", "a")], lambda e: "image", upsampler, Path(tmp) / "s.jsonl", PUP,
                            clock=clock(0.0, 1.0))


class InterruptedWriteTest(unittest.TestCase):
    """A cache build killed mid-write leaves a last line without its newline."""

    def write_interrupted(self, directory: Path) -> Path:
        path = directory / "screen.jsonl"
        complete = json.dumps(record("gedit-0031", "a"), ensure_ascii=False) + "\n"
        path.write_text(complete + json.dumps(record("gedit-0146", "b"))[:40], encoding="utf-8")
        return path

    def test_readers_report_an_interrupted_write_and_name_the_fix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_interrupted(Path(tmp))
            with self.assertRaisesRegex(ValueError, "screen.jsonl.*incomplete.*editpace.jobs.flux3_captions"):
                read_caption_cache(Path(tmp), PUP)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                pending_entries([manifest("gedit-0031", "a")], path)

    def test_the_build_drops_the_incomplete_line_and_captions_that_sample_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_interrupted(Path(tmp))
            dropped = drop_incomplete_line(path)
            self.assertTrue(dropped.startswith('{"'))
            self.assertIsNone(drop_incomplete_line(path))  # nothing left to drop
            entries = [manifest("gedit-0031", "a"), manifest("gedit-0146", "b")]
            self.assertEqual(pending_entries(entries, path), entries[1:])
            self.assertEqual(set(read_caption_cache(Path(tmp), PUP)), {"gedit-0031"})



class InputImageTest(unittest.TestCase):
    def test_the_upsampler_sees_the_image_the_benchmark_passes_to_the_pipeline(self) -> None:
        image = Image.new("RGB", (416, 672), (10, 20, 30))
        entry = {**manifest(), "input_sha256": stable_image_sha256(image)}
        dataset = [{"key": "k0", "instruction": entry["instruction"], "input_image": image.convert("RGBA")}]
        loaded = manifest_input_image(dataset, entry, "input_image")
        self.assertEqual((loaded.mode, loaded.size), ("RGB", (416, 672)))
        for change, message in (({"key": "k1"}, "key"), ({"instruction": "x"}, "instruction"),
                                ({"input_sha256": "0" * 64}, "hash")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                manifest_input_image(dataset, {**entry, **change}, "input_image")


if __name__ == "__main__":
    unittest.main()
