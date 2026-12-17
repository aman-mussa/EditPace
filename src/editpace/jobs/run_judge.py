"""Run any judge card (judges/*.toml, src/editpace/toolkit/judge_cards.py) through vLLM, in the judge environment.

Three uses, one per flag:

  --run DIR ... --manifest M   score the passed samples of benchmark runs; writes <run>/results/local_judge/<card>.jsonl
  --vcreward EXPORT            judge both edits of every VCReward-Bench pair (export_vcreward.py's folder); writes
                               <output-dir>/card_<card>[_shardKofN].jsonl for `editpace judge validate`
  --test                       one edit (--image, --edited, --instruction, --task): print the prompt, the reply and the
                               scores read from it, so a card's prompt and regexes can be checked in a minute

The card says what is sent (its prompt with the instruction filled in, then the images in its ``images`` order), how
the model decodes, and how scores are read and combined. A reply whose scores cannot be read is stored as a failure,
never imputed. Requests go to vLLM in chunks of 256, so only one chunk of images is held in memory.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

from editpace.jobs.samples import load_manifest, load_run_samples, write_jsonl

from editpace.toolkit.judge_cards import JudgeCard, load_card

CHUNK = 256


def data_url(path: str | Path) -> str:
    """An image as a PNG data URL."""
    from PIL import Image

    with Image.open(path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def conversation(card: JudgeCard, prompt: str, images: dict[str, str | Path]) -> list[dict[str, Any]]:
    """One chat request: the prompt, then the images in the card's order."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content += [{"type": "image_url", "image_url": {"url": data_url(images[name])}} for name in card.images]
    return [{"role": "user", "content": content}]


def load_judge(card: JudgeCard, model: str | Path):
    from vllm import LLM

    kwargs: dict[str, Any] = {"model": str(model), "max_model_len": card.max_model_len, "seed": 0,
                              "limit_mm_per_prompt": {"image": len(card.images)}}
    if card.max_pixels:
        kwargs["mm_processor_kwargs"] = {"max_pixels": card.max_pixels}
    return LLM(**kwargs)


def judge_all(card: JudgeCard, llm: Any, specs: list[tuple[str, dict[str, str | Path]]]) -> list[str]:
    """Replies to (prompt, images) pairs, CHUNK at a time."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=card.temperature, max_tokens=card.max_tokens)
    replies: list[str] = []
    for start in range(0, len(specs), CHUNK):
        batch = [conversation(card, prompt, images) for prompt, images in specs[start:start + CHUNK]]
        replies.extend(output.outputs[0].text for output in llm.chat(batch, params))
    return replies


def score_runs(card: JudgeCard, llm: Any, runs: list[Path], manifest: Path) -> None:
    rows_in = load_manifest(manifest)
    items = []
    for run in runs:
        for sample in load_run_samples(run, rows_in):
            kind, prompt, names = card.request(sample["task_type"], sample["instruction"])
            items.append((run, sample, kind, names, (prompt, {"source": sample["input_path"],
                                                              "edited": sample["candidate_path"]})))
    replies = judge_all(card, llm, [item[-1] for item in items])
    by_run: dict[Path, list[dict[str, Any]]] = {}
    for (run, sample, kind, names, _), raw in zip(items, replies):
        by_run.setdefault(run, []).append({"sample_id": sample["sample_id"], "task_type": sample["task_type"],
                                           "prompt_type": kind, **card.row(raw, names)})
    for run, rows in by_run.items():
        write_jsonl(run / "results" / "local_judge" / f"{card.tag}.jsonl", rows)
        print(f"{run.name}: {len(rows)} judgements, {sum(not r['parse_ok'] for r in rows)} parse failures", flush=True)


def spread(pairs: list[dict], limit: int) -> list[dict]:
    """``limit`` pairs taken evenly across the whole list. VCReward-Bench is sorted by task, so its first pairs would
    all be one task."""
    if limit >= len(pairs):
        return pairs
    return [pairs[i * len(pairs) // limit] for i in range(limit)]


def score_vcreward(card: JudgeCard, llm: Any, export: Path, out: Path, shard: int, shards: int,
                   limit: int | None) -> None:
    pairs = [json.loads(line) for line in (export / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]
    pairs = (spread(pairs, limit) if limit else pairs)[shard::shards]
    items = []
    for pair in pairs:
        kind, prompt, names = card.request(pair["task"], pair["instruction"])
        for index in (0, 1):
            items.append((pair, index, kind, names, (prompt, {"source": pair["source_image"],
                                                              "edited": pair["edited_images"][index]})))
    replies = judge_all(card, llm, [item[-1] for item in items])
    rows = [{"key": pair["key"], "task": pair["task"], "prompt_type": kind, "image": "AB"[index],
             "human": pair["winner"], **card.row(raw, names)}
            for (pair, index, kind, names, _), raw in zip(items, replies)]
    suffix = f"_shard{shard}of{shards}" if shards > 1 else ""
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"card_{card.name}{suffix}.jsonl", rows)
    print(f"{card.name}: {len(rows)} scores, {sum(not r['parse_ok'] for r in rows)} parse failures", flush=True)


def test_one(card: JudgeCard, llm: Any, image: str, edited: str, instruction: str, task: str | None) -> None:
    kind, prompt, names = card.request(task, instruction)
    reply = judge_all(card, llm, [(prompt, {"source": image, "edited": edited})])[0]
    row = card.row(reply, names)
    print(f"prompt type: {kind}\nscore names: {list(names)}\n--- prompt ---\n{prompt}\n--- reply ---\n{reply}\n--- read ---")
    print(json.dumps({"parse_ok": row["parse_ok"], "scores": row["scores"], "score": row["score"]}, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--card", required=True, help="the judge card (.toml)")
    parser.add_argument("--model", required=True, help="the model folder (editpace resolves the card's model)")
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--manifest")
    parser.add_argument("--vcreward", help="export_vcreward.py's folder")
    parser.add_argument("--output-dir")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--edited")
    parser.add_argument("--instruction")
    parser.add_argument("--task")
    args = parser.parse_args()
    modes = [bool(args.run), bool(args.vcreward), args.test]
    if sum(modes) != 1:
        parser.error("give one of --run (with --manifest), --vcreward (with --output-dir) or --test")
    if args.run and not args.manifest:
        parser.error("--run needs --manifest")
    if args.vcreward and not args.output_dir:
        parser.error("--vcreward needs --output-dir")
    if args.test and not (args.image and args.edited and args.instruction):
        parser.error("--test needs --image, --edited and --instruction")

    card = load_card(Path(args.card))
    started = time.perf_counter()
    llm = load_judge(card, args.model)
    if args.run:
        score_runs(card, llm, [Path(r) for r in args.run], Path(args.manifest))
    elif args.vcreward:
        score_vcreward(card, llm, Path(args.vcreward), Path(args.output_dir), args.shard, args.shards, args.limit)
    else:
        test_one(card, llm, args.image, args.edited, args.instruction, args.task)
    print(f"{card.name}: done in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
