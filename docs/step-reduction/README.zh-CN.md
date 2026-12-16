# 减步数基准线

[English](README.md) · [全部文档](../README.zh-CN.md)

## 为什么要一条线，而不只是和 D0 比

让图像编辑模型变快，最简单的办法是少跑几步去噪。Qwen-Image-Edit-2511 默认跑 40 步；跑 20 步大约快 2 倍，跑 10 步大约快 4 倍。这就是**纯减步数**。它在各个速度下的质量连成一条曲线：**减步数基准线**。

任何加速方法都要胜过这条线才值得用。一个方法快 4 倍、又和 D0 等价，听起来不错；但如果只跑 10 步也快 4 倍、也等价，这个方法就什么都没多给。

## 同速度比较

每个方法都和速度最接近它的那次纯减步数运行比，这次运行叫它的**对照**：

- 差值是逐张照片配对的 EditScore 差，方法减对照；
- 区间和[评分](../scoring/README.zh-CN.md#区间)里一样，是按照片的 90 % bootstrap；
- 区间整体在 0 右边，说明这个方法在它的速度下比减步数好。

`editpace paper --split confirm` 里的 `vs_plain` 列就是这个比较。

## 登记的点

| 模型和后端 | 步数 | 变体 |
|---|---|---|
| Qwen-Image-Edit-2511，Diffusers（默认 40） | 6–30 和 33 | `uniform_steps:s6` … `uniform_steps:s33` |
| Qwen-Image-Edit-2511，vLLM-Omni 加编译和 INT8 | 8、10、12、14、16、20、40 | `steps_omni_stack:s12_c1_int8` 等 |
| FLUX.2-klein-base-9B（默认 50） | 8、10、12、16、20、25、30、40 | `fluxb_steps:s8` … `fluxb_steps:s40` |
| Qwen-Image-2.1（默认 40） | 6、8、10、13、16、20、26、32 | `q21_steps:s6` … `q21_steps:s32` |
| FLUX.3 Image Klein base（默认 50） | 5、6、8、10、12、16、20、25、32、40 | `f3_steps:s5` … `f3_steps:s40` |

## 叠加从线上出发

在 Qwen-Image-Edit-2511、Qwen-Image-2.1 和 FLUX.3 上，`stack(steps=N, ...)` 会把每个新叠加建在线上 N 步的那个点上。这样叠加和它的同速度对照用的是同一个执行底座（编译、INT8、注意力内核），比较出来的只是叠加多做的那部分。没有登记的步数会被拒绝，提示里会列出已登记的步数。

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010   # 从 16 步的点出发
```
