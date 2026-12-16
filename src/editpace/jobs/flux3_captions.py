"""Cache the FLUX.3 prompt-upsampler caption of every sample of a split (once, before any FLUX.3 run on it).

  python -m editpace.jobs.flux3_captions --split confirm --gpu 0

Writes ``<caption_cache>/<split>.jsonl`` (``artifacts/flux3/captions/`` in configs/flux3/d0.json), one line per
sample: sample_id, the instruction and its SHA-256, the caption, its token count, the upsampler seconds and the
upsampler weights. The upsampler is the pipeline's own ``prompt_upsampler`` block (flux-3-image-klein-pup, greedy)
run on the manifest's reference image, i.e. exactly the step the full pipeline runs before generating. Samples already
in the file are skipped, so an interrupted run resumes. The GPU must be one of 0-3; the script first waits until
nobody else uses it.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import Any

from editpace.backends.flux3_backend import caption_path, loader_path, local_loader
from editpace.common import load_json
from editpace.flux3_captions import (
    build_cache, drop_incomplete_line, manifest_input_image, pending_entries, read_caption_cache,
    upsampler_model_path,
)
from editpace.runner import load_manifest_records
from editpace.toolkit.gpus import parse_gpus, wait_free
from editpace.toolkit.models import get_model
from editpace.toolkit.paths import load_gedit_bench
from editpace.toolkit.runner import job_env
from editpace.toolkit.runs import SPLITS, split_manifest


class PromptUpsampler:
    """The ``prompt_upsampler`` block of the FLUX.3 pipeline on its own: the step the generation pipeline drops."""

    def __init__(self, loader: Path) -> None:
        import torch
        from diffusers import ModularPipeline

        self._torch = torch
        blocks = ModularPipeline.from_pretrained(str(loader)).blocks
        self.pipeline = blocks.sub_blocks["prompt_upsampler"].init_pipeline(str(loader))
        self.pipeline.load_components(dtype=torch.bfloat16)
        self.pipeline.to("cuda")

    def caption(self, instruction: str, image: Any) -> str:
        self._torch.cuda.synchronize()
        caption = self.pipeline(prompt=instruction, image=image, output="prompt")
        self._torch.cuda.synchronize()
        return caption

    def tokens(self, caption: str) -> int:
        return len(self.pipeline.prompt_upsampler_processor.tokenizer(caption)["input_ids"])


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=sorted(SPLITS))
    parser.add_argument("--gpu", required=True, type=int, help="the GPU to use")
    parser.add_argument("--cache-dir", help="override the config's caption_cache directory")
    parser.add_argument("--samples", help="comma-separated sample ids of the split (default: all)")
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    (gpu,) = parse_gpus(str(args.gpu))
    config = load_json(get_model("flux3").templates["diffusers_flux3"])
    loader = loader_path(config["model_path"])
    upsampler_path = upsampler_model_path(loader)
    cache_dir = caption_path(args.cache_dir or config["caption_cache"])
    out = cache_dir / f"{args.split}.jsonl"
    manifest, split = split_manifest(args.split)
    entries = load_manifest_records(manifest, split, args.limit)
    if args.samples:
        wanted = [sample.strip() for sample in args.samples.split(",") if sample.strip()]
        unknown = sorted(set(wanted) - {entry["sample_id"] for entry in entries})
        if unknown:
            raise SystemExit(f"Not in split {args.split}: {unknown}")
        entries = [entry for entry in entries if entry["sample_id"] in wanted]
    dropped = drop_incomplete_line(out)
    if dropped is not None:
        print(f"dropped the incomplete last line of {out.name} (an interrupted build): {dropped[:60]!r}", flush=True)
    pending = pending_entries(entries, out)
    print(f"{len(entries)} samples of {args.split}, {len(pending)} to caption -> {out}", flush=True)
    if pending:
        print(f"waiting until GPU {gpu} is free", flush=True)
        wait_free((gpu,))
        os.environ.update(job_env((gpu,)))  # before torch is imported
        dataset = load_gedit_bench()
        upsampler = PromptUpsampler(local_loader(loader))
        written = build_cache(pending, lambda entry: manifest_input_image(dataset, entry, "input_image"), upsampler, out,
                              upsampler_path)
        seconds = [cached["upsampler_seconds"] for cached in written]
        tokens = [cached["caption_tokens"] for cached in written]
        print(f"captioned {len(written)}: upsampler median {statistics.median(seconds):.2f} s "
              f"({min(seconds):.2f}-{max(seconds):.2f}), tokens {min(tokens)}-{max(tokens)}", flush=True)
    cache = read_caption_cache(cache_dir, upsampler_path)  # every split file in the directory still agrees
    print(f"{len(cache)} cached captions in {cache_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
