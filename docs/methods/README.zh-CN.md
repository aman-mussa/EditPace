# 方法

[English](README.md) · [全部文档](../README.zh-CN.md)

## 方法、变体和哈希

一个**方法**是一种加速技术，例如 TeaCache、RegionE 或一个叠加。它有一个或多个**变体**；一个变体就是一份参数全部定死的配置。每个方法有一个*代表变体*：只写方法名时跑的就是它。

每个变体都按**构建出的配置的哈希**存放。哈希就是运行的身份：改任何一个参数，就是一次新的运行，所以旧结果绝不会被拿来充当改过的配置的结果。

```bash
editpace list --family teacache          # TeaCache 在各个模型上的版本
editpace show teacache                   # 它的代表变体
editpace diff teacache:t010 teacache:t020
```

## 类别

每个变体都标着它省掉的是哪几类计算。标签从构建出的配置里读，绝不看名字。

| 类别 | 省掉什么 | 例子 |
|---|---|---|
| `steps`（步数） | 去噪步数 | 少跑几步、UniPC、DPM-Solver++、ReAL |
| `cache`（缓存） | 重复计算：复用前面某一步的结果 | TeaCache、MagCache、cache-dit、TaylorSeer、FirstBlockCache |
| `guidance`（引导分支） | 负向分支的前向计算 | 引导截断、自适应引导 |
| `token` | 每次前向的 token 数 | RegionE、SpotEdit、参考图复用、FreezePlan |

编译、INT8/FP8、注意力内核和多卡执行是所有方法共用的**执行底座**，不算一个类别。

**冻结**的变体保留下来，是为了旧结果能复现，但 `--method all` 不包括它们：蒸馏版 FLUX.2-klein-9B 的全部变体，以及所有换了权重的变体（蒸馏模型或 Lightning 这类 LoRA）。

## 叠加多个类别

`stack()` 用有名字的部件拼出一个新变体，从[减步数基准线](../step-reduction/README.zh-CN.md#叠加从线上出发)上出发：

```python
stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010")
```

意思是：跑 16 步，负向分支只在前一半的步里算，缓存用 TeaCache 的 `t010` 设置。登记之前可以先试：

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010
```

`compose` 会印出这个叠加的类别、预检结果、已经构建出同一份配置的登记变体，以及可以直接粘贴的那一行 `stack(...)`。

## 加一个方法

在 `methods/` 里写一个模块，用 `@register` 登记。变体可以是对模型基础配置的一处修改，也可以是一个叠加：

```python
from editpace.toolkit.diagram import grid, rep
from editpace.toolkit.method import ConfigMethod, Variant, register
from editpace.toolkit.stack import stack


@register
class MyCache(ConfigMethod):
    name = "my_cache"                # 命令行里用的方法名
    title = "My cache"
    paper = "Author et al., 2026"
    axis = "model"
    factors = ("L",)
    backend = "vllm_omni"            # 由哪个后端运行
    diagram = grid(40, rep("F", 40), rep("F", 40))   # 进度页上逐步计算的示意图
    variants = (
        Variant("t010", {"backend_kwargs": {"cache_backend": "tea_cache",
                                            "cache_config": {"rel_l1_thresh": 0.10}}}, representative=True),
        stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010"),
    )
```

然后，仍然不用 GPU：

```bash
editpace show my_cache:t010      # 构建出的配置和它的类别
editpace check --method my_cache # 预检
```

预检有问题的配置，`run` 会拒绝运行。

## 加一种新的计算方式

如果一个方法改的是一次前向*怎么*计算，就要加一个**设置段**：配置里一个新的顶层键，由它自己的代码读取。代码在解析器旁边声明这个设置段；预检和类别标签都读这份声明，所以不用改任何中央表格。

| 后端 | 代码放在哪里 | 要声明什么 |
|---|---|---|
| Diffusers（Qwen-Image-Edit-2511、Qwen-Image-2.1） | `backends/` 里一个带 `@register_hook` 的钩子类 | `key`；`models`；`fields`（它接受的设置）；`tags`（例如 `Tag("cache", "where", off=...)`）；如果权重加载之后才解析设置，还要 `check` |
| FLUX.3 | `backends/flux3_hooks.py` 或 `flux3_runtime.py` 里的钩子 | 同上 |
| vLLM-Omni，改它的去噪循环 | 一个带 `SPEC = SectionSpec(...)` 的 worker 补丁模块，列进 `PATCH_SECTIONS` | `fields`、`tags`、`settings_env` |
| vLLM-Omni，一条全新的流水线 | 在 `backends/compute_reducers.py` 里登记的计算削减器 | 它的类别（默认 `token`） |

标签的 `off` 条件（例如阈值为 0）表示这个设置段是关着的，于是不算任何类别。声明缺失或写错，模块加载时就会被拒。没有任何代码声明过的配置键，`check` 会报 `unknown_key`。
