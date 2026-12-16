# Judges

[中文](README.zh-CN.md) · [All docs](../README.md)

## Built-in judges

| Judge | Model | What it gives |
|---|---|---|
| EditScore | Qwen3-VL-8B-Instruct with the EditScore LoRA | overall, prompt following, consistency, perceptual quality; the verdict is read from overall |
| PVC-Judge | Qwen3-VL-8B-Instruct with the PVC-Judge LoRA | which of two images is the better edit, judged in both orders |

## Add a judge: a judge card

A new vision-language judge is one TOML file, a **judge card**, with no Python, much like a task in lm-evaluation-harness. Put it in `judges/`, in a folder named by `EDITPACE_JUDGE_CARDS`, or in your own package under the entry point group `editpace.judge_cards`.

```toml
name = "my_judge"
version = "my-judge-v1"                # change it when the prompt or the parsing changes
model = "My-Judge-7B"                  # under EDITPACE_JUDGE_MODELS, or an absolute path
images = ["source", "edited"]          # the images after the prompt, in this order

[prompt]
text = "Rate this edit: {instruction}. Answer 'Quality: N' and 'Faithfulness: N' (1-5)."

[scores]
names = ["Quality", "Faithfulness"]    # the names to find in the reply
range = [1, 5]                         # a number outside it counts as unreadable
combine = "mean"                       # one score from several: mean, min, max, sum or first
```

A card may hold one prompt template per edit type; `judges/imgedit_judge.toml` is a complete example.

## Try it

```bash
# does the card read this reply? (CPU, a second)
editpace judge test my_judge --reply "Quality: 4  Faithfulness: 3"
# one real judgement on a GPU: shows the prompt, the reply and the scores read
editpace judge test my_judge --image in.png --edited out.png --instruction "add a dog"
# use it on runs
editpace evaluate --method teacache --split screen --evaluator my_judge
```

The card's evaluator writes the judge's mean score, its paired difference against D0 with the photo-level interval, and the share of replies it could not read.

## Validation

A new judge starts as **information only**: its numbers are shown but change no verdict. To let it raise warnings, validate it:

```bash
editpace judge validate my_judge --limit 300   # a quick look
editpace judge validate my_judge               # all 3,506 pairs
editpace judge list                            # each card and its result
```

`validate` runs the judge on VCReward-Bench's 3,506 expert-labelled pairs, one shard per GPU. The judge scores both edits of a pair, and the higher score is its pick; an equal score or an unreadable reply is no pick and counts as wrong. Accuracy is taken over the pairs where the experts pick a side. The judge **passes** when:

- the lower end of the 95 % interval of its accuracy is above **0.561**, which is what always picking the first image scores; and
- it picks a side on at least **half** of the pairs (coverage ≥ 0.5).

Example: ImgEdit-Judge does not pass (accuracy 0.330, coverage 0.47). Its model answers two of the templates in another format, which `judge test --reply` shows at once.

`--from-raw` only re-summarizes judgements already made; `--export-dir` points to the benchmark files.
