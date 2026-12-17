"""Pairwise visual-consistency judging with PVC-Judge (GEditBench v2).

Uses the official PairWiseJudge class, prompt ``vlm/assessment/visual_consistency/
pairwise`` v1 and the generation settings of the official ``scripts/local_eval.sh``.
Every sample is judged in both orders (baseline as Image A, then as Image B) so
position bias can be measured. Passing the baseline run as a candidate gives the
A/A check: both images are byte-identical.

PVC-Judge rates only preservation of regions outside the edit, not whether the
instruction was carried out.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


from editpace.jobs.samples import load_manifest, load_run_samples, write_jsonl
GENERATION = {
    "max_retries": 3,
    "max_new_tokens": 1024,
    "temperature": 0.7,
    "num_beams": 1,
    "do_sample": True,
    "image_min_pixels": 256 * 32 * 32,
    "image_max_pixels": 1280 * 32 * 32,
    "max_num_seqs": 1,
    "num_pass": 1,
}
PROMPT = ("vlm/assessment/visual_consistency/pairwise", "v1")
WINNERS = {
    "image a": "A", "a": "A", "image_a": "A", "imagea": "A",
    "image b": "B", "b": "B", "image_b": "B", "imageb": "B",
    "tie": "tie", "equal": "tie",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--repo", required=True, help="GEditBench_v2 checkout")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--merged-cache", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    repo = Path(args.repo)
    for path in (repo, repo / "src", repo / "src" / "inference"):
        sys.path.insert(0, str(path))
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from pvc_judge import PairWiseJudge
    from prompts.prompt_manager import PromptAssetStore

    judge = PairWiseJudge(
        use_vllm=True,
        lora_model_path=args.lora,
        base_model_path=args.base_model,
        prompt_template=PromptAssetStore("assets").get_prompt(prompt_id=PROMPT[0], version=PROMPT[1]),
        cache_root=args.merged_cache,
    )
    manifest = load_manifest(Path(args.manifest))
    baseline_run = Path(args.baseline_run)
    baseline = {s["sample_id"]: s for s in load_run_samples(baseline_run, manifest)}

    for candidate_run in map(Path, args.candidate_run):
        candidates = [s for s in load_run_samples(candidate_run, manifest) if s["sample_id"] in baseline]
        for seed in args.seeds:
            started = time.perf_counter()
            rows = []
            for candidate in candidates:
                reference = baseline[candidate["sample_id"]]
                for order, images in (
                    ("baseline_first", [reference["candidate_path"], candidate["candidate_path"]]),
                    ("candidate_first", [candidate["candidate_path"], reference["candidate_path"]]),
                ):
                    winner, details = judge(
                        {"input_image": reference["input_path"], "edited_images": images,
                         "instruction": candidate["instruction"]},
                        {**GENERATION, "seed": seed},
                    )
                    slot = WINNERS.get((winner or "").strip().lower())
                    if slot == "tie" or slot is None:
                        preferred = slot
                    else:
                        baseline_slot = "A" if order == "baseline_first" else "B"
                        preferred = "baseline" if slot == baseline_slot else "candidate"
                    rows.append(
                        {
                            **{key: candidate[key] for key in ("sample_id", "task_type", "language")},
                            "seed": seed,
                            "order": order,
                            "raw_winner": winner,
                            "slot": slot,
                            "preferred": preferred,
                            "identical_images": reference["candidate_sha256"] == candidate["candidate_sha256"],
                            "generated_text": details.get("generated_text"),
                        }
                    )
            destination = (candidate_run / "results" / "local_judge"
                           / f"pvc_vs_{baseline_run.name}_seed{seed}.jsonl")
            write_jsonl(destination, rows)
            invalid = sum(row["slot"] is None for row in rows)
            print(f"{candidate_run.name} vs {baseline_run.name} seed={seed}: {len(rows)} judgements, "
                  f"{invalid} invalid, {time.perf_counter() - started:.1f}s -> {destination}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
