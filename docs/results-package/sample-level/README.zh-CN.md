# 按样本计算的表格

[English](README.md) · [结果数据包](../README.zh-CN.md) · [全部文档](../../README.zh-CN.md)

每张照片有两条指令，所以论文按照片重抽样来算 90% 区间。这里的表格是同样的结果，但区间按样本（一张照片加一条指令）重抽样。

| 文件 | 内容 |
|---|---|
| [`confirmation_qwen_image_edit_2511.csv`](confirmation_qwen_image_edit_2511.csv) | 30 个配置，全部 220 张图和 132 张留出图 |
| [`confirmation_flux2_klein_base_9b.csv`](confirmation_flux2_klein_base_9b.csv) | 33 个配置，全部 220 张图和 132 张留出图 |
| [`development_qwen_image_edit_2511.csv`](development_qwen_image_edit_2511.csv) | 89 个配置和原模型的两次运行，44 张开发图 |

## 各列的含义

| 列 | 含义 |
|---|---|
| `speedup` | 相对于原模型的加速比 |
| `PSNR_dB`、`LPIPS` | 和原模型输出相比 |
| `dO`、`dPF`、`dPQ` | EditScore 总分、指令遵循、感知质量的差值，配置减原模型 |
| `PVC` | 两两比较的评委对这个配置的净偏好 |
| `*_low`、`*_high` | 90% 区间的两端 |
| `outcome`、`warnings` | 按论文的判定规则；PF 是指令遵循，PQ 是感知质量，PVC 是偏好 |
| `control_steps`、`control_speedup` | 同速度的减步对照 |
| `dO_vs_control` | EditScore 总分的差值，配置减对照 |
| `comparison` | 高于、低于对照，或分不出差别 |

空格表示这个值没有测，或者没有同速度的对照。
