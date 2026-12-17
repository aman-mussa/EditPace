# 命令

[English](README.md) · [全部文档](../README.zh-CN.md)

所有命令都写作 `editpace <命令>`，分四组：

| 分组 | 命令 | 要不要 GPU |
|---|---|---|
| [查看方法和配置](#查看方法和配置) | `list`、`show`、`diff`、`compose`、`matrix`、`check` | 不要 |
| [运行和评分](#运行和评分) | `run`、`evaluate`、`all` | 要 |
| [结果](#结果) | `report`、`export`、`paper` | 不要 |
| [数据和评委](#数据和评委) | `import-set`、`sets`、`evaluators`、`judge list / test / validate` | 只有用图片跑 `judge test` 和 `judge validate` 要 |

## 几条命令共用的参数

| 参数 | 含义 |
|---|---|
| `--method M` | `方法`、`方法:变体`、用逗号隔开的多个，或 `all`。只写方法名就是它的代表变体（加 `--all-variants` 跑全部变体）。`all` 指 `--model` 的全部在用变体；冻结的变体不算在内，除非你点名。 |
| `--model M` | `qwen`（Qwen-Image-Edit-2511，默认）、`flux_base`（FLUX.2-klein-base-9B）、`qwen21`（Qwen-Image-2.1）、`flux3`（FLUX.3 Image Klein base）、`flux`（已冻结的 4 步蒸馏版 FLUX.2-klein-9B）。只在 `--method all` 时起作用：点名的方法自己知道属于哪个模型。 |
| `--split S` | GEdit-Bench 的一个划分，或用 [`import-set`](../datasets/README.zh-CN.md) 导入的数据集。见[数据集](../datasets/README.zh-CN.md#内置划分)。 |
| `--gpus 0,1` | 用哪几块 GPU；默认用所有可见的 GPU。 |

**GPU。** 每块 GPU 一次跑一个任务；一条命令的任务分到它能用的各块 GPU 上。如果机器是和别人共用的，设置 `EDITPACE_SHARED_GPUS=1`，任务就会等到 GPU 空出来再跑。

**输出。** 图片、分数和报告都写到 `./artifacts`，或 `EDITPACE_ARTIFACTS` 指定的文件夹。

**续跑。** 一次运行由它构建出的配置的哈希来识别。已经通过的运行会跳过；中断的运行从停下的地方继续。改动任何参数，哈希就变了，就是一次新的运行：旧结果绝不会被拿来充当改过的配置的结果。

**退出码。** `0` 完成。`1` `check` 发现问题，或某次运行、某次比对失败。`2` 什么都没跑：预检被拒，或名字写错。

## 查看方法和配置

这些命令只读注册表，不用 GPU，也不改任何东西。

### `editpace list`

列出每个方法和它的变体：每个变体要几块 GPU、在各划分上的运行状态、它的[类别](../methods/README.zh-CN.md#类别)和执行底座。

```bash
editpace list --model qwen --min-categories 4
```
```text
stack_omni  [qwen, runtime, vllm_omni]  ...
     s16_first8_taylorseer_rr_s10 1 GPU  -  cat=steps+cache+guidance+token base=compile+int8
     s16_first8_taylorseer_re_p   1 GPU  -  cat=steps+cache+guidance+token base=compile+int8
     ...
```

| 参数 | 含义 |
|---|---|
| `--model M` | 只看这个模型的方法 |
| `--category steps,cache` | 只看同时用到这些类别的变体 |
| `--exclude weights` | 去掉带这些标签的变体；`weights` 表示换了权重（蒸馏模型或 LoRA） |
| `--min-categories N` | 只看至少用到四类中 N 类的变体 |
| `--family NAME` | 只看同一篇论文的方法在各模型上的版本，例如 `teacache` |

冻结的变体前面会印 `frozen`。

### `editpace show 方法[:变体]`

不运行，只把一个变体的全部信息印出来：配置哈希、它建立在哪些变体之上（基础链）、类别、预检结果，以及构建出的完整配置。

```bash
editpace show stack_omni:s16_first8_tea010
```
```text
config hash: e9d3e998...
base chain: ... -> steps_omni_stack:s16_c1_int8 -> stack_omni:s16_first8_tea010
cat=steps+cache+guidance base=compile+int8
preflight: no issues
{ "backend": "vllm_omni", "backend_kwargs": { "cache_backend": "tea_cache", ... } }
```

### `editpace diff A B`

逐键列出两个构建好的配置的差别（用点号写的键，例如 `backend_kwargs.cache_config.rel_l1_thresh`），再列出两者各自的类别。用它看一个变体到底比另一个多改了什么。

### `editpace compose`

用现成的部件试搭一个新的叠加，只演示，不登记。它会印出：

- 这个叠加的类别和预检结果；
- 已经登记过、构建出同一份配置的变体（"孪生"）；
- 它和基础配置的差别，或和 `--against REF` 的差别，并标明"哈希是否相同"；
- 可以直接贴进方法模块的那一行 `stack(...)`。

| 参数 | 含义 |
|---|---|
| `--steps N` | 从[减步数基准线](../step-reduction/README.zh-CN.md)上 N 步的那个点出发 |
| `--base REF` | 改从这个变体出发 |
| `--sampler PART` | 复制某个变体（`方法:变体`）或一个 JSON 对象里属于步数类的设置 |
| `--guidance F` | 负向分支只在这个比例的步里计算，例如 `0.5` 表示前一半 |
| `--cache PART` | 复制某个变体或 JSON 对象里的缓存设置 |
| `--token PART` | 复制某个变体或 JSON 对象里的 token 设置 |
| `--model M`、`--backend B` | 配合 `--steps` 且没有 `--base` 时使用（默认 `qwen`、`vllm_omni`） |
| `--name M:V` | 构建配置时用的名字；名字会进哈希 |
| `--against REF` | 和这个变体比，并用它的名字来构建这个叠加 |

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010 --against stack_omni:s16_first8_tea010
```

### `editpace matrix`

把注册表画成 Markdown 表：(a) 方法家族 × 模型，含变体数、冻结数、类别、有通过运行的划分；(b) 每个模型有哪些类别组合；(c) 当前配置的已通过运行及其结论。只读，不写。

| 参数 | 含义 |
|---|---|
| `--include-frozen` | 组合表里也算上冻结的变体 |
| `--runs-root PATH` | 表 (a) 和 (c) 读哪里的运行记录 |

### `editpace check`

对构建出的配置做 CPU 预检。在花 GPU 时间之前查出：

- 拼错或不认识的键（`unknown_key`）；
- 写给别的模型的设置；
- 后端会拒绝的组合。

只要发现问题，退出码就是 1。

| 参数 | 含义 |
|---|---|
| `--method M` | 查哪些变体；只写方法名就查它的全部变体；默认 `all` |
| `--model M` | 配合 `all`，只查这个模型 |

## 运行和评分

### `editpace run`

在一个划分上运行选中的变体。它先对每个选中的变体做预检。只要有一个被拒，**全部**不跑，没问题的也不跑，退出码 2。如果这个划分上原始模型（D0）还没跑过，也会一并安排。

| 参数 | 含义 |
|---|---|
| `--method`、`--model`、`--split`、`--gpus` | 见上 |
| `--all-variants` | 点名方法的全部变体，而不只是代表变体 |
| `--skip-preflight` | 预检有问题也照跑，每个这样的变体印一行 WARNING |

### `editpace evaluate`

把已通过的运行和同一划分上的 D0 配对评分。见[评分](../scoring/README.zh-CN.md)。

| 参数 | 含义 |
|---|---|
| `--evaluator LIST` | 用逗号隔开；默认 `speed,fidelity,editscore,pvc`。新加的分数和[评委卡](../judges/README.zh-CN.md)也在这里点名，例如 `imgedit_judge`。`editpace evaluators` 会列出全部可选项。 |

### `editpace all`

依次做 `run`、`evaluate`、`report`，参数是两者的合集。只要预检拒了一个变体，`all` 就不评分也不出报告。

```bash
editpace all --method teacache --split examples            # 3 张照片：先看一眼
editpace all --method teacache,stack_omni --split screen   # 44 张的筛选集
```

## 结果

### `editpace report`

在输出文件夹里写一份 `report.md` 并打印出来：每个划分、每个模型一张表，列出当前配置的全部已通过运行，从快到慢，包括加速倍数、P50、PSNR、LPIPS、EditScore 差及其区间，以及结论。

### `editpace export`

把结果导出来分享：

| 文件 | 每一行是 |
|---|---|
| `runs.csv` | 一次运行（方法 × 变体 × 划分）：全部运行级指标、它们的区间和结论 |
| `samples.csv` | 一次运行的一张图：耗时、和 D0 的相似度、EditScore 差 |
| `judges.csv` | 一条评判规则：它和专家标注的一致程度（评委可靠性表） |
| `export_meta.json` | 区间和结论背后的统计方法、每个评分器的规则版本、每个版本产出了多少行 |

`--out DIR` 指定输出文件夹。

### `editpace paper --split S`

只读地从原始文件重算论文里某个划分的表，包括[同速度比较](../step-reduction/README.zh-CN.md#同速度比较)（`vs_plain` 列）。

| 参数 | 含义 |
|---|---|
| `--model M` | 哪个模型（默认 `qwen`） |
| `--plain NAME` | 同速度比较用的纯减步数方法（默认 `uniform_steps`） |
| `--compare FILE` | 和已发表的表格 JSON 逐个数值比对 |
| `--all-records` | 用全部已通过的运行，而不只是注册表现在能构建出的配置 |
| `--runs-root PATH` | 读哪里的运行记录；可以写多次，参照从第一个里找 |
| `--reference RUN_ID` | 参照运行，例如 `screen/d0/default-9c10129efa`；用 `--compare` 时默认取被比对表格自己的参照 |
| `--out DIR` | 输出文件夹 |

加速比用参照运行自己的中位时间去除。如果一张表是用一个固定时间去除的，它和这里的结果只差一个常数比例，所有运行都一样。

读[结果数据包](../results-package/README.zh-CN.md)时，`paper` 自动用包里的参照和包里全部运行。

### `editpace pack --out DIR`

写一个[结果数据包](../results-package/README.zh-CN.md)：选定运行的逐张图结果，不含图片，用来在 CPU 上重建表格。

| 参数 | 含义 |
|---|---|
| `--table FILE` | 表格文件里提到的每个运行，包括它的参照（可以写多次） |
| `--run RUN_ID` | 再加一个运行（可以写多次） |
| `--split S`、`--model M` | 这个划分（和模型）里所有通过的运行 |
| `--runs-root PATH` | 到哪里找运行；可以写多次，同一个运行从第一个有它的文件夹里取 |

## 数据和评委

### `editpace import-set --name N`

把你自己的照片或别的基准变成一个划分。见[数据集](../datasets/README.zh-CN.md)。

### `editpace sets`

列出导入过的数据集：编辑条数、来源、版本和清单哈希。

### `editpace evaluators`

列出每个评分器：版本、是否默认运行、它的指标、每个指标在结论里的作用；新加的评委还会显示它的验证结果是否允许它发出警告。

### `editpace judge list | test | validate`

评委卡相关命令。见[评委](../judges/README.zh-CN.md)。

| 命令 | 做什么 |
|---|---|
| `judge list` | 列出每张评委卡、它的模型在不在本机、它的验证结果 |
| `judge test NAME --reply "..."` | 用评委卡读一段回复（CPU）：这张卡能不能从这个回答里读出分数？ |
| `judge test NAME --image in.png --edited out.png --instruction "..."` | 在一条编辑上真正跑一次评委（GPU），印出提示词、回复和读出的分数；`--task` 选模板 |
| `judge validate NAME` | 在 VCReward-Bench 的 3,506 对专家标注上跑评委，写下门槛结果；`--limit N` 先快速看一眼，`--from-raw` 只重新汇总，`--export-dir` 指定基准文件的位置 |
