# Sample-level tables

[中文](README.zh-CN.md) · [Results package](../README.md) · [All docs](../../README.md)

The paper computes its 90% intervals by resampling photos, because each photo has two instructions. These tables give the same results with intervals that resample samples (one photo with one instruction) instead.

| File | What it holds |
|---|---|
| [`confirmation_qwen_image_edit_2511.csv`](confirmation_qwen_image_edit_2511.csv) | 30 configurations on all 220 images and on the 132 held-out images |
| [`confirmation_flux2_klein_base_9b.csv`](confirmation_flux2_klein_base_9b.csv) | 33 configurations on all 220 images and on the 132 held-out images |
| [`development_qwen_image_edit_2511.csv`](development_qwen_image_edit_2511.csv) | 89 configurations and two runs of the original model on the 44 development images |

## Columns

| Column | Meaning |
|---|---|
| `speedup` | relative to the original model |
| `PSNR_dB`, `LPIPS` | to the output of the original model |
| `dO`, `dPF`, `dPQ` | difference in the overall EditScore, in prompt following and in perceptual quality, configuration minus original model |
| `PVC` | net preference of the pairwise judge for the configuration |
| `*_low`, `*_high` | ends of the 90% interval |
| `outcome`, `warnings` | by the paper's decision rule; PF is prompt following, PQ perceptual quality, PVC preference |
| `control_steps`, `control_speedup` | step reduction at the same speed |
| `dO_vs_control` | difference in the overall EditScore, configuration minus control |
| `comparison` | above, below or indistinguishable from the control |

An empty cell means that the value was not measured, or that there is no control at the same speed.
