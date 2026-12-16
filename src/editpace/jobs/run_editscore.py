"""Score benchmark runs with EditScore (Qwen3-VL + LoRA) served by vLLM.

Prompts, model, sampling and the score formula follow the official
``editscore`` package (VectorSpaceLab/EditScore). Two deliberate deviations,
both recorded in every output row:

* A response whose score cannot be parsed is stored as a failure. The official
  ``batch_evaluate`` silently substitutes the mid-range score instead.
* The perceptual-quality prompt sees only the edited image, as in the official
  single-sample ``evaluate``; ``batch_evaluate`` also passes the input image.

Each seed is one independent sampling pass (temperature 0.7). Re-running a seed
reproduces it, so judge noise must be measured across different seeds.

Perceptual quality is min(naturalness, artifacts), as in the official ``evaluate``. Rows written
in older files stored the naturalness score alone; the toolkit re-scores them from the stored raw
answers (``editpace.toolkit.editscore_official``).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


from editpace.jobs.samples import load_manifest, load_run_samples, write_jsonl
PROTOCOL = {
    "judge": "EditScore",
    "score_range": 25,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "overall": "sqrt(min(prompt_following, consistency) * perceptual_quality), scores on 0-10",
    "perceptual_quality": "min(naturalness, artifacts), as in the official package",
    "pq_images": "edited image only (official evaluate())",
    "parse_failures": "recorded, not imputed",
}


def parse_scores(raw: str, expected: int) -> list[float] | None:
    from editscore.json_parser import parse_vlm_output_to_dict

    scores = parse_vlm_output_to_dict(raw).get("score") or []
    if len(scores) < expected:
        return None
    values = [float(value) / (PROTOCOL["score_range"] / 10) for value in scores]
    if any(not 0 <= value <= 10 for value in values):
        return None
    return values


def combine(editing: list[float], perceptual: list[float]) -> dict[str, float]:
    """The four stored scores, combined as the official package does."""
    quality = min(perceptual)
    return {"prompt_following": editing[0], "consistency": editing[1], "perceptual_quality": quality,
            "overall": math.sqrt(min(editing) * quality)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="benchmark run directory")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--merged-cache", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tag", default="editscore_qwen3vl8b")
    args = parser.parse_args()

    from PIL import Image
    from editscore import EditScore

    scorer = EditScore(
        backbone="qwen3vl_vllm",
        model_name_or_path=args.base_model,
        lora_path=args.lora,
        cache_dir=args.merged_cache,
        score_range=PROTOCOL["score_range"],
        temperature=PROTOCOL["temperature"],
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        num_pass=1,
        seed=args.seeds[0],
    )
    manifest = load_manifest(Path(args.manifest))
    protocol = {**PROTOCOL, "seeds": args.seeds, "base_model": args.base_model, "lora": args.lora}

    for run in map(Path, args.run):
        samples = load_run_samples(run, manifest)
        output_dir = run / "results" / "local_judge"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{args.tag}_protocol.json").write_text(
            json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
        )
        sc_inputs, pq_inputs = [], []
        for sample in samples:
            source = Image.open(sample["input_path"]).convert("RGB")
            edited = Image.open(sample["candidate_path"]).convert("RGB")
            sc_prompt = scorer.SC_prompt.replace("<instruction>", sample["instruction"])
            sc_inputs.append(scorer.model.prepare_input([source, edited], sc_prompt))
            pq_inputs.append(scorer.model.prepare_input(edited, scorer.PQ_prompt))
        for seed in args.seeds:
            started = time.perf_counter()
            outputs = scorer.model.batch_inference(sc_inputs + pq_inputs, seed=seed)
            sc_outputs, pq_outputs = outputs[: len(samples)], outputs[len(samples):]
            rows = []
            for sample, sc_raw, pq_raw in zip(samples, sc_outputs, pq_outputs):
                sc = parse_scores(sc_raw, expected=2)
                pq = parse_scores(pq_raw, expected=1)
                row = {
                    **{key: sample[key] for key in ("sample_id", "task_type", "language", "candidate_sha256")},
                    "seed": seed,
                    "parse_ok": sc is not None and pq is not None,
                    "sc_raw": sc_raw,
                    "pq_raw": pq_raw,
                }
                if row["parse_ok"]:
                    row.update(combine(sc, pq))
                rows.append(row)
            destination = output_dir / f"{args.tag}_seed{seed}.jsonl"
            write_jsonl(destination, rows)
            failures = sum(not row["parse_ok"] for row in rows)
            print(
                f"{run.name} seed={seed}: {len(rows)} scored, {failures} parse failures, "
                f"{time.perf_counter() - started:.1f}s -> {destination}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
