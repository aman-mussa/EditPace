<h1 align="center">EditPace</h1>

<p align="center"><i>免训练的图像编辑加速，用公平的方法衡量</i></p>

<p align="center">
  <img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-1f1f1e">
  <img alt="status: preview" src="https://img.shields.io/badge/status-preview-eb6834">
  <a href="https://arxiv.org/abs/2612.39266"><img alt="paper: arXiv 2612.39266" src="https://img.shields.io/badge/paper-arXiv%3A2612.39266-6b6a64"></a>
</p>

<p align="center"><a href="README.md">English</a> · <b>中文</b></p>

<p align="center">
  <a href="#动态">动态</a> ·
  <a href="#概述">概述</a> ·
  <a href="#论文中的结果">结果</a> ·
  <a href="#安装">安装</a> ·
  <a href="#基本用法">基本用法</a> ·
  <a href="#支持的模型和方法">支持的模型</a> ·
  <a href="#自己添加">自己添加</a> ·
  <a href="#文档">文档</a> ·
  <a href="#引用">引用</a>
</p>

## 动态

- **2026-12** — 全部代码已经迁入：五个模型的全部方法和配置、SpecEdit 和 SpotEdit 的插件、运行、评分、导入自己的照片、评委卡和结果表。

## 概述

EditPace 通过同一个接口，在开源图像编辑模型上运行免训练的加速方法，并用同一种方式给每次运行评分。一个方法会用到四个[类别](docs/methods/README.zh-CN.md#类别)中的一个或多个，这些类别可以在一块 GPU 上叠加：

| 类别 | 省掉什么 |
|---|---|
| **步数** | 去噪步数：少跑几步，或换一种采样器或步长安排 |
| **缓存** | 重复计算：复用前面某一步的结果 |
| **引导分支** | 负向分支的前向计算 |
| **Token** | 每次前向的 token 数 |

它们都建在一个共用的**执行与精度**底座上：编译、INT8/FP8、注意力内核。每次运行接着会：

- 在花 GPU 时间之前先在 CPU 上检查（[预检](docs/commands/README.zh-CN.md#editpace-check)）；
- [和原始模型（D0）配对](docs/scoring/README.zh-CN.md)，用同样的照片和种子：速度、PSNR、LPIPS，以及两个视觉语言[评委](docs/judges/README.zh-CN.md)；
- 得到一个按照片的 90 % [bootstrap 区间](docs/scoring/README.zh-CN.md#区间)和一个[结论](docs/scoring/README.zh-CN.md#结论)：落在 ±0.2 以内为等价，明显更低为更差，其余为不确定；
- 和[同样速度下的纯减步数](docs/step-reduction/README.zh-CN.md)比较，这是达到同样速度最简单的办法。

<p align="center"><img src="site/figs/reading_a_result_zh.svg" width="760" alt="示意图：横轴是对数刻度的加速倍数，纵轴是和原始模型的差；减步数基准线随速度下降，±0.2 带表示等价，一个叠加方法在它的速度下位于带内、远高于基准线。"></p>

**图 1.** 怎样读一个结果。*示意图，不是实测数据*。只有落在 ±0.2 带内的方法才和原始模型等价；只有在自己的速度下高于减步数基准线，才值得用。

## 论文中的结果

下面三张图取自[论文](https://arxiv.org/abs/2612.39266)，都是用 EditPace 在四个模型上得到的，读法见图 1。

<p align="center"><img src="site/figs/same_speed_four_models.png" width="100%" alt="四个模型各一张区间图：每个方法和同样速度下的减步数相比，总评分配对差及其 90% 区间。"></p>

**图 2.** 四个模型上，每个方法和它的对照（[同样速度下的减步数](docs/step-reduction/README.zh-CN.md#同速度比较)）相比：评委总分的配对差（ΔO）及按照片的 90 % 区间。色条：全部 220 张确认集图片，竖线是均值；带空心圆的细线：132 张留出图片（仅两个主模型）。名称后面两列是方法的加速倍数和它的对照所用的步数。区间整体在 0 右边（▲），说明这个方法在它的速度下比减步数好；整体在 0 左边（▼），说明比减步数差。箭头表示均值超出了画图范围。

<p align="center"><img src="site/figs/psnr_frontier.png" width="100%" alt="四个模型各一张散点图：加速倍数与相对原始输出的 PSNR，深色折线为减步数。"></p>

**图 3.** 220 张确认集图片上的加速倍数，以及和原始模型输出之间的 PSNR，每个模型一栏。深色折线是减步数：在它上方的方法，比同样速度下的减步数更接近原始输出。ReAL、CacheScope 和引导截断用彩色标出，其他配置都是灰色；右边缘的箭头是超出画图范围的蒸馏模型。标记形状表示按评委分数得出的[结论](docs/scoring/README.zh-CN.md#结论)。

<p align="center"><img src="site/figs/stack_ladder.png" width="100%" alt="Qwen-Image-Edit-2511 上叠加配置的表，从快到慢：每个配置从四个类别各用了什么、加速倍数，以及两个种子下三个质量差的区间。"></p>

**图 4.** 在 Qwen-Image-Edit-2511 上[叠加四个类别](docs/methods/README.zh-CN.md#叠加多个类别)（220 张确认集图片，vLLM-Omni 加编译和 INT8；加速倍数分别是第一和第二个种子的）。左：每个配置从各类别用了什么。右：和原始模型相比的 ΔO、ΔPQ（感知质量）和偏好，每个种子各有一个 90 % 区间；空心标记表示没有通过逐种子规则，† 表示只跑了第一个种子。高亮的叠加 S5 在 9.63× / 9.71× 下通过了逐种子规则。

## 安装

需要 Linux 和 NVIDIA GPU；在 80 GB 的 A800 上测试过。推理、指标和评委各自锁定不同的库版本，所以分在[四个环境](docs/models/README.zh-CN.md#运行环境)里；工具箱会为每个任务挑对的环境。

```bash
git clone https://github.com/aman-mussa/EditPace && cd EditPace
pip install -e .                # 命令本身，只需 CPU
pip install -e ".[runtime]"     # 在 imgedit 环境里
pip install --no-deps -e plugins/spotedit-omni -e plugins/specedit-omni   # 可选：SpotEdit 和 SpecEdit
pip install -e ".[qwen21]"      # 在 qwen21 环境里
pip install -e ".[metrics]"     # 在 metrics 环境里
pip install -e ".[judges]"      # 在 judge 环境里
```

不分发模型权重：请到每个模型的页面下载。环境、评委模型和缓存的路径由 `EDITPACE_*` [环境变量](docs/models/README.zh-CN.md#运行环境)指定。

## 基本用法

先看清楚再花 GPU 时间，然后运行、评分、导出。运行中断后会从停下的地方继续，已经通过的运行不会重跑。每条命令在[命令文档](docs/commands/README.zh-CN.md)里都有说明。

```bash
# 注册了什么，以及某个配置实际跑的是什么
editpace list --model qwen --min-categories 3
editpace show stack_omni:s16_first8_tea010
editpace check --method teacache

# 运行，和原始模型对比评分，导出表格
editpace all --method teacache --split examples              # 3 张照片：先看一眼
editpace all --method teacache,stack_omni --split screen     # 44 张的筛选集
editpace export                                              # runs.csv、samples.csv、judges.csv
```

| 命令 | 文档 |
|---|---|
| `list`、`show`、`diff`、`compose`、`matrix`、`check` | [查看方法和配置](docs/commands/README.zh-CN.md#查看方法和配置)（CPU） |
| `run`、`evaluate`、`all` | [运行和评分](docs/commands/README.zh-CN.md#运行和评分)（GPU） |
| `report`、`export`、`paper`、`pack` | [结果](docs/commands/README.zh-CN.md#结果)；用[结果数据包](docs/results-package/README.zh-CN.md)可以在 CPU 上重建论文表格 |
| `import-set`、`sets`、`evaluators`、`judge` | [数据和评委](docs/commands/README.zh-CN.md#数据和评委) |

## 支持的模型和方法

截至 2026-12-03，注册表里有 **104 个方法、510 个配置**（[模型](docs/models/README.zh-CN.md)）：

| 模型 | 默认设置 | 方法数 | 配置数 |
|---|---|---:|---:|
| Qwen-Image-Edit-2511 | 40 步，true CFG 4 | 48 | 294 |
| FLUX.2-klein-base-9B | 50 步，guidance 4 | 29 | 103 |
| Qwen-Image-2.1 | 40 步，没有引导分支 | 10 | 55 |
| FLUX.3 Image Klein base | 50 步，guidance 3.5 | 7 | 35 |
| FLUX.2-klein-9B，4 步蒸馏版（已冻结） | 4 步 | 10 | 23 |
| **合计** | | **104** | **510** |

用到各[类别](docs/methods/README.zh-CN.md#类别)的在用配置数，以及叠加多个类别的配置数：

| 模型 | 步数 | 缓存 | 引导 | Token | 3 类 | 4 类全用 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Image-Edit-2511 | 143 | 108 | 62 | 51 | 28 | 12 |
| FLUX.2-klein-base-9B | 37 | 30 | 13 | 10 | 0 | 0 |
| Qwen-Image-2.1 | 28 | 15 | 0 | 5 | 0 | 0 |
| FLUX.3 Image Klein base | 19 | 6 | 4 | 0 | 0 | 0 |

类别从每个构建出的配置里读，绝不看名字。**冻结**的配置保留下来是为了旧结果能复现，但 `--method all` 不包括它们。评委用的是 Qwen3-VL-8B-Instruct 加 EditScore 和 PVC-Judge 两个 LoRA。

## 自己添加

就像在评测框架里加一个任务：一个方法是一个 Python 类，一个评委是一个 TOML 文件，一个数据集是一条命令。都不用改工具箱本身。

**[一个方法](docs/methods/README.zh-CN.md#加一个方法)**：变体用 `stack()` 由有名字的部件拼成：

```python
@register
class MyCache(ConfigMethod):
    name = "my_cache"
    backend = "vllm_omni"
    # title、paper、axis、diagram 见 docs/methods
    variants = (stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010"),)
```

**[一个评委](docs/judges/README.zh-CN.md#加一个评委评委卡)**：一张评委卡，先在 3,506 对专家标注上检验，通过后才能发出警告（[验证](docs/judges/README.zh-CN.md#验证)）：

```toml
name = "my_judge"
version = "my-judge-v1"
model = "My-Judge-7B"
[prompt]
text = "Rate this edit: {instruction}. Answer 'Quality: N' and 'Faithfulness: N' (1-5)."
[scores]
names = ["Quality", "Faithfulness"]
range = [1, 5]
```

**[一个数据集](docs/datasets/README.zh-CN.md#你自己的照片editpace-import-set)**：一个文件夹、一个基准的 JSON 或一个 Hugging Face 数据集，都能变成一个划分：

```bash
editpace import-set --name mypics --dir ~/data/mypics
editpace all --method teacache --split mypics
```

另外还可以加：[一种新的计算方式](docs/methods/README.zh-CN.md#加一种新的计算方式)、[一个模型](docs/models/README.zh-CN.md#加一个模型)、[一个分数](docs/scoring/README.zh-CN.md#加一个分数)。

## 文档

每个主题在 [`docs/`](docs/README.zh-CN.md) 下有自己的文件夹，中英文各一份。

| 页面 | 讲什么 |
|---|---|
| [命令](docs/commands/README.zh-CN.md) | 每条 `editpace` 命令、它的参数和例子 |
| [评分](docs/scoring/README.zh-CN.md) | 评分器、按照片的区间、结论和警告、加一个分数 |
| [减步数基准线](docs/step-reduction/README.zh-CN.md) | 为什么每个方法都要和同样速度下的少跑几步比 |
| [数据集](docs/datasets/README.zh-CN.md) | 内置划分，以及用 `import-set` 导入你自己的照片或别的基准 |
| [方法](docs/methods/README.zh-CN.md) | 方法、变体、配置哈希、类别、`stack()`，加一个方法或一种新的计算方式 |
| [评委](docs/judges/README.zh-CN.md) | 内置评委、评委卡和它们的验证 |
| [模型](docs/models/README.zh-CN.md) | 各模型和运行环境，以及加一个模型 |

## 复现论文

- **不用 GPU**：逐图结果在两个[结果数据包](docs/results-package/README.zh-CN.md#论文的数据包)里：[v1](https://github.com/aman-mussa/EditPace/releases/tag/results-v1) 是两个主要模型，[v2](https://github.com/aman-mussa/EditPace/releases/tag/results-v2) 是叠加研究、Qwen-Image-2.1 和 FLUX.3。`editpace paper` 会从数据包重建一张表，并逐个数值比对。
- **用 GPU**：每个结果的配置都以它的名字登记在注册表里，配置哈希能唯一确定对应的运行。

## 引用

如果你使用了 EditPace，请引用我们的[论文](https://arxiv.org/abs/2612.39266)：

```bibtex
@misc{mussa2026rethinkinginferenceaccelerationinstructionbased,
      title={Rethinking Inference Acceleration for Instruction-Based Image Editing: Disentangling Quality, Fidelity, and Computational Cost},
      author={Aman Mussa and Yuan Gao and Jiawen Wu and Pengfei Zhang and Bo Xin and Madina Mansurova and Yanwei Fu},
      year={2026},
      eprint={2612.39266},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.39266},
}
```
