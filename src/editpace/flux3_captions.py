"""Cached prompt-upsampler captions for FLUX.3 Image Klein base.

The first block of the FLUX.3 pipeline, the official prompt upsampler (flux-3-image-klein-pup, a 9B VLM decoding
greedily), rewrites the edit instruction into a caption of the target image (210-248 tokens on our samples). The
caption depends only on the instruction and the reference image, not on the output size or the number of steps, so
``editpace.jobs.flux3_captions`` computes it once per sample and every configuration generates from the same caption
with the upsampler block removed (``backends/flux3_backend.py``).

The cache is one JSONL file per split in one directory. A record names the sample, the SHA-256 of the instruction the
caption was written for, the caption, its token count, the upsampler time (reported separately; generation timing
excludes it) and the upsampler weights.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

from .common import load_json, stable_image_sha256

CAPTION_FIELDS = ("sample_id", "instruction_sha256", "caption", "caption_tokens", "upsampler_seconds",
                  "upsampler_model_path")
CACHE_SCRIPT = "python -m editpace.jobs.flux3_captions"


def instruction_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def upsampler_model_path(loader: Path) -> str:
    """The prompt-upsampler weights named in a loader's ``modular_model_index.json``."""
    return load_json(Path(loader) / "modular_model_index.json")["prompt_upsampler"][2]["pretrained_model_name_or_path"]


def caption_record(entry: dict[str, Any], *, caption: str, tokens: int, seconds: float,
                   upsampler: str) -> dict[str, Any]:
    """The cache record of one manifest entry."""
    return {"sample_id": entry["sample_id"], "instruction": entry["instruction"],
            "instruction_sha256": instruction_sha256(entry["instruction"]), "caption": caption,
            "caption_tokens": tokens, "upsampler_seconds": seconds, "upsampler_model_path": upsampler}


def read_cache_file(path: Path) -> list[dict[str, Any]]:
    """Records of one cache file. A last line without its newline is an interrupted write, reported as such."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise ValueError(f"{path.name}: the last line is incomplete (an interrupted cache build); run {CACHE_SCRIPT} "
                         "for the split again, it drops that line and captions the sample again")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def drop_incomplete_line(path: Path) -> str | None:
    """Cut an interrupted last line from a cache file; returns the dropped text, or None if the file is whole."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if not text or text.endswith("\n"):
        return None
    kept, _, dropped = text.rpartition("\n")
    path.write_text(kept + "\n" if kept else "", encoding="utf-8")
    return dropped


def read_caption_cache(directory: Path, upsampler: str) -> dict[str, dict[str, Any]]:
    """Every cached caption in ``directory/*.jsonl`` by sample id; a sample cached for two splits must agree."""
    files = sorted(Path(directory).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No cached captions in {directory}; run {CACHE_SCRIPT} for the split first")
    cache: dict[str, dict[str, Any]] = {}
    for path in files:
        for cached in read_cache_file(path):
            sample_id = cached.get("sample_id")
            missing = [name for name in CAPTION_FIELDS if name not in cached]
            if missing:
                raise ValueError(f"{path.name}: the record of {sample_id} lacks {missing}")
            if not cached["caption"].strip():
                raise ValueError(f"{path.name}: the caption of {sample_id} is empty")
            if cached["upsampler_model_path"] != upsampler:
                raise ValueError(f"{path.name}: {sample_id} was captioned by {cached['upsampler_model_path']}, "
                                 f"the loader names {upsampler}")
            first = cache.setdefault(sample_id, cached)
            if (first["instruction_sha256"], first["caption"]) != (cached["instruction_sha256"], cached["caption"]):
                raise ValueError(f"{sample_id} has two different cached captions ({path.name} and an earlier file)")
    return cache


def cached_caption(cache: dict[str, dict[str, Any]], sample_id: str, instruction: str) -> dict[str, Any]:
    """The cached record of ``sample_id``; it must have been written for this very instruction."""
    if sample_id not in cache:
        raise KeyError(f"No cached caption for {sample_id}; run {CACHE_SCRIPT} for its split")
    cached = cache[sample_id]
    if cached["instruction_sha256"] != instruction_sha256(instruction):
        raise ValueError(f"The cached caption of {sample_id} was written for another instruction")
    return cached


def pending_entries(entries: list[dict[str, Any]], out: Path) -> list[dict[str, Any]]:
    """Manifest entries not yet in the cache file ``out``; a cached caption of another instruction is an error."""
    done = {cached["sample_id"]: cached for cached in read_cache_file(out)}
    for entry in entries:
        cached = done.get(entry["sample_id"])
        if cached is not None and cached["instruction_sha256"] != instruction_sha256(entry["instruction"]):
            raise ValueError(f"{out.name}: the cached caption of {entry['sample_id']} was written for another "
                             "instruction; remove the record to recompute it (runs generated from the old caption "
                             "then no longer pair with new ones)")
    return [entry for entry in entries if entry["sample_id"] not in done]


def build_cache(entries: list[dict[str, Any]], image_for: Callable[[dict[str, Any]], Any], upsampler: Any,
                out: Path, upsampler_path: str, *, clock: Callable[[], float] = time.perf_counter
                ) -> list[dict[str, Any]]:
    """Caption every entry once and append its record to ``out`` (resumable: one flushed line per sample).

    ``upsampler.caption(instruction, image)`` runs the upsampler block; ``upsampler.tokens(caption)`` counts the
    caption's tokens. One untimed warm-up call on the first entry comes first, so the first sample's time holds no
    start-up cost; greedy decoding must then give the same caption again.
    """
    written: list[dict[str, Any]] = []
    if not entries:
        return written
    warmup = upsampler.caption(entries[0]["instruction"], image_for(entries[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for index, entry in enumerate(entries):
            image = image_for(entry)
            start = clock()
            caption = upsampler.caption(entry["instruction"], image)
            seconds = clock() - start
            if index == 0 and caption != warmup:
                raise RuntimeError(f"The greedy upsampler gave {entry['sample_id']} two different captions")
            cached = caption_record(entry, caption=caption, tokens=upsampler.tokens(caption), seconds=seconds,
                                    upsampler=upsampler_path)
            handle.write(json.dumps(cached, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            written.append(cached)
    return written


def manifest_input_image(dataset: Any, entry: dict[str, Any], column: str) -> Any:
    """The reference image of a manifest entry, checked as the benchmark runner checks it before generating."""
    row = dataset[entry["dataset_index"]]
    if row["key"] != entry["key"]:
        raise ValueError(f"Manifest key mismatch for {entry['sample_id']}")
    if row["instruction"] != entry.get("source_instruction", entry["instruction"]):
        raise ValueError(f"Manifest instruction mismatch for {entry['sample_id']}")
    image = row[column].convert("RGB")
    if stable_image_sha256(image) != entry["input_sha256"]:
        raise ValueError(f"Input image hash mismatch for {entry['sample_id']}")
    return image
