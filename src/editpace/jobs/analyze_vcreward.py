"""Agreement of our local judges with the VCReward-Bench human labels.

Reads the raw judgements of run_vcreward.py. Human ties are reported but left
out of the accuracy denominators (there is no correct side to pick). For each
judge rule we report:

* accuracy   - share of non-tie pairs where the rule picks the human winner,
               counting abstentions (judge tie / both orders disagree) as misses;
* coverage   - share of non-tie pairs where the rule commits to a side;
* precision  - accuracy among the pairs where it commits.

95% intervals come from a pair-level bootstrap (2,000 resamples, fixed seed).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from editpace.toolkit.editscore_official import official_scores

WINNERS = {"image a": "A", "a": "A", "image_a": "A", "imagea": "A", "image b": "B", "b": "B",
           "image_b": "B", "imageb": "B", "tie": "tie", "equal": "tie"}


def norm(label: str | None) -> str | None:
    return WINNERS.get((label or "").strip().lower())


def read(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(picks: dict[str, str | None], human: dict[str, str], task: dict[str, str], rng_seed: int = 0) -> dict:
    keys = sorted(k for k in picks if human[k] in ("A", "B"))
    hit = [picks[k] == human[k] for k in keys]
    committed = [picks[k] in ("A", "B") for k in keys]

    def stats(selected: list[str]) -> dict:
        h = [picks[k] == human[k] for k in selected]
        c = [picks[k] in ("A", "B") for k in selected]
        return {"n": len(selected), "accuracy": statistics.fmean(h) if h else None,
                "coverage": statistics.fmean(c) if c else None,
                "precision": (sum(h) / sum(c)) if sum(c) else None}

    rng = random.Random(rng_seed)
    boot = []
    for _ in range(2000):
        sample = [rng.randrange(len(keys)) for _ in keys]
        boot.append(sum(hit[i] for i in sample) / len(sample))
    boot.sort()
    by_task = defaultdict(list)
    for k in keys:
        by_task[task[k]].append(k)
    return {
        **stats(keys),
        "accuracy_ci95": [boot[49], boot[1949]],
        "committed": sum(committed),
        "by_task": {t: stats(ks) for t, ks in sorted(by_task.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--judge-dir", required=True)
    parser.add_argument("--output", required=True, help="JSON summary path; a .md table is written next to it")
    args = parser.parse_args()

    labels = read(Path(args.export_dir) / "labels.jsonl")
    human = {row["key"]: norm(row["winner"]) for row in labels}
    task = {row["key"]: row["task"] for row in labels}
    unknown = sorted({row["winner"] for row in labels if norm(row["winner"]) is None})
    if unknown:
        raise ValueError(f"Unrecognised human labels: {unknown}")
    judge_dir = Path(args.judge_dir)
    rules: dict[str, dict] = {}

    pvc_rows = defaultdict(list)  # seed -> rows; one seed may be split over shard files
    for path in sorted(judge_dir.glob("pvc_seed*.jsonl")):
        for row in read(path):
            pvc_rows[row["seed"]].append(row)
    seed_verdicts = []
    for seed, rows in sorted(pvc_rows.items()):
        by_key = defaultdict(dict)
        for row in rows:
            if row["key"] in human:
                by_key[row["key"]][row["order"]] = row["verdict"]
        single = {k: v.get("as_given") for k, v in by_key.items()}
        both = {k: (v.get("as_given") if v.get("as_given") == v.get("swapped") else None) for k, v in by_key.items()}
        rules[f"PVC 单次判断（种子 {seed}，原顺序）"] = summarize(single, human, task)
        rules[f"PVC 正反两次一致（种子 {seed}）"] = summarize(both, human, task)
        shown_first = [row["verdict"] == ("A" if row["order"] == "as_given" else "B")
                       for row in rows if row["verdict"] in ("A", "B")]
        rules[f"PVC 正反两次一致（种子 {seed}）"]["picks_first_shown_image"] = statistics.fmean(shown_first) if shown_first else None
        seed_verdicts.append(both)
    if len(seed_verdicts) > 1:
        def vote(k: str) -> str | None:
            votes = [v.get(k) for v in seed_verdicts if v.get(k) in ("A", "B")]
            return votes[0] if votes and all(x == votes[0] for x in votes) else None
        rules["PVC 正反一致且所有种子一致"] = summarize({k: vote(k) for k in seed_verdicts[0]}, human, task)

    es_files = sorted(judge_dir.glob("editscore_seed*.jsonl"))
    es_seeds = {row["seed"] for path in es_files for row in read(path)}
    if es_files:
        per_seed = defaultdict(lambda: defaultdict(dict))  # key -> image -> seed -> row
        for path in es_files:
            for row in read(path):
                scores = official_scores(row)  # perceptual quality = min(naturalness, artifacts)
                if scores is not None and row["key"] in human:
                    per_seed[row["key"]][row["image"]][row["seed"]] = {**row, **scores}
        parse_failures = sum(not row["parse_ok"] for path in es_files for row in read(path))
        for metric, name in (("consistency", "一致性分"), ("overall", "总分 O")):
            picks = {}
            for key, images in per_seed.items():
                if set(images) != {"A", "B"}:
                    picks[key] = None
                    continue
                a = statistics.fmean(r[metric] for r in images["A"].values())
                b = statistics.fmean(r[metric] for r in images["B"].values())
                picks[key] = "A" if a > b else "B" if b > a else None
            rules[f"EditScore {name}（{len(es_seeds)} 个种子平均，高者胜）"] = summarize(picks, human, task)
        rules["_editscore_parse_failures"] = parse_failures

    ij_files = sorted(judge_dir.glob("imgedit_judge*.jsonl"))
    if ij_files:
        images = defaultdict(dict)  # key -> image -> row; one run may be split over shard files
        for path in ij_files:
            for row in read(path):
                if row["key"] in human and row["parse_ok"]:
                    images[row["key"]][row["image"]] = row
        for measure, name in (("mean", "平均分"), ("first", "指令分")):
            picks = {}
            for key in human:
                pair = images.get(key, {})
                if set(pair) != {"A", "B"}:
                    picks[key] = None
                    continue
                a, b = ((pair[i]["mean"] if measure == "mean" else next(iter(pair[i]["scores"].values())))
                        for i in ("A", "B"))
                picks[key] = "A" if a > b else "B" if b > a else None
            rules[f"ImgEdit-Judge {name}（高者胜）"] = summarize(picks, human, task)
        rules["_imgedit_parse_failures"] = sum(not row["parse_ok"] for path in ij_files for row in read(path))

    human_counts = defaultdict(int)
    for value in human.values():
        human_counts[value] += 1
    summary = {"pairs": len(labels), "human_labels": dict(human_counts), "rules": rules}
    out = Path(args.output)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# VCReward-Bench：本地评委与专家标注的一致率", "",
             f"共 {len(labels)} 对；专家标注 {dict(human_counts)}。准确率只在专家没有判平的样本上计算，评委弃权（判平或正反不一致）算错。", "",
             "| 判定规则 | 样本 | 准确率 | 95% CI | 覆盖率 | 承诺时的准确率 |", "|---|---:|---:|---|---:|---:|"]
    for name, r in rules.items():
        if name.startswith("_"):
            continue
        lines.append(f"| {name} | {r['n']} | {r['accuracy']:.3f} | {r['accuracy_ci95'][0]:.3f}–{r['accuracy_ci95'][1]:.3f} | "
                     f"{r['coverage']:.3f} | {r['precision']:.3f} |" if r["precision"] is not None else
                     f"| {name} | {r['n']} | {r['accuracy']:.3f} | — | {r['coverage']:.3f} | — |")
    tasks = sorted({t for r in rules.values() if isinstance(r, dict) and "by_task" in r for t in r["by_task"]})
    shown = [n for n in rules if not n.startswith("_") and ("两次一致（" in n or "EditScore" in n or "ImgEdit" in n)][:6]
    if tasks and shown:
        lines += ["", "## 按任务的准确率", "", "| 任务 | " + " | ".join(shown) + " |", "|---|" + "---:|" * len(shown)]
        for t in tasks:
            cells = [rules[n]["by_task"].get(t, {}).get("accuracy") for n in shown]
            lines.append(f"| {t} | " + " | ".join("—" if c is None else f"{c:.3f}" for c in cells) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
