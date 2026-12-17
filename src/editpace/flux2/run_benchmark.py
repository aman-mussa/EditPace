"""Generate the images of one FLUX.2 configuration on one split."""
from __future__ import annotations

import argparse
import json

from editpace.common import load_json
from editpace.flux2.runner import run_benchmark
from editpace.toolkit.paths import DATA


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the shared single-GPU benchmark runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", default=DATA / "gedit_bench.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="smoke")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--warmup-per-shape", action="store_true")
    parser.add_argument("--shape-prime-runs", type=int, default=0)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = run_benchmark(
        load_json(args.config),
        args.manifest,
        args.output_dir,
        split=args.split,
        limit=args.limit,
        warmup_runs=args.warmup_runs,
        warmup_per_shape=args.warmup_per_shape,
        shape_prime_runs=args.shape_prime_runs,
        fail_fast=args.fail_fast,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
