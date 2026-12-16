# Scoring

[中文](README.zh-CN.md) · [All docs](../README.md)

Every run is scored against **D0**, the original model with its default settings, on the same photos and the same seeds. Every number is a *paired* difference: the method's image for a photo is compared with D0's image for that photo, never with another photo.

## The evaluators

| Evaluator | What it measures | Default |
|---|---|---|
| `speed` | P50 and P95 seconds per image after warm-up, and the speedup against D0 | yes |
| `fidelity` | PSNR, LPIPS, SSIM and DISTS between the method's image and D0's image | yes |
| `editscore` | Qwen3-VL-8B with the EditScore LoRA, 4 seeds, official scoring: overall, prompt following, consistency, perceptual quality | yes |
| `pvc` | PVC-Judge: a pairwise preference between the run's image and D0's, judged in both orders, 2 seeds | yes |
| judge cards | any judge added as a [judge card](../judges/README.md), e.g. `imgedit_judge` | no |

`editpace evaluators` lists them with their versions and their part in the verdict. Pick them with `editpace evaluate --evaluator speed,editscore`.

Fidelity says how close the image stays to the original model's output; the judges say whether the edit is still good. A method can change the image a lot and still edit well, so the verdict is read from the judge, and fidelity is shown beside it.

## The interval

For each photo, the difference in EditScore overall is `method − D0`, written **ΔO**. The interval of the mean ΔO is a 90 % bootstrap interval with 2,000 resamples **of photos**. GEdit-Bench gives each photo a Chinese and an English instruction; the two are drawn together, because they share a photo and are not independent.

## The verdict

| Verdict | Rule |
|---|---|
| **equivalent** | the whole interval lies inside ±0.2 |
| **worse** | the interval lies below 0 and the estimate is below −0.1 |
| **uncertain** | anything else |

±0.2 is the equivalence margin: a difference this small on EditScore's scale is treated as no difference.

**Warnings.** An interval below 0 for prompt following, for perceptual quality, or for PVC's net preference adds a warning to the verdict. Consistency is read from PVC. A verdict of *equivalent* with a warning means the overall score holds but one part of the edit got worse.

**Added judges** start as information only. A judge's difference may raise warnings only after it passes [validation](../judges/README.md#validation).

## The same-speed comparison

Being equivalent to D0 is not enough: running fewer steps is also faster and may be just as good. Each method is therefore also compared with plain step reduction at its own speed. See [The step-reduction line](../step-reduction/README.md).

## Rule versions

Each scored row carries the version of the rule that produced it. When a rule changes, rows are recomputed from the saved raw judge outputs; no judge runs again.

## Add a score

A score that is not a vision-language judge is one Python module in `toolkit/scores/`, registered with `@register_evaluator`. It declares the numbers it writes (name, label, which direction is better, whether it has an interval, whether it is exported, and its role in the verdict), and `runs.csv` and the progress page pick them up. A vision-language judge needs no Python: use a [judge card](../judges/README.md).
