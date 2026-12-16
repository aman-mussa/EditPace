# 数据集

[English](README.md) · [全部文档](../README.zh-CN.md)

## 内置划分

内置划分都取自 [GEdit-Bench](https://github.com/stepfun-ai/Step1X-Edit)。每张照片有一条中文指令和一条英文指令。

| 划分 | 照片数 | 用途 |
|---|---|---|
| `examples` | 3 | 先看一眼新方法；进度页上展示的就是这几张 |
| `screen` | 44 | 低成本地筛选大量方法 |
| `confirm` | 220 | 确认筛选通过的方法；其中的 `fresh` 子集既不在 `screen` 里，也不在测试划分里 |
| `final` | 1,212 | 整个 GEdit-Bench |
| `confirm_seed2`、`confirm_seed3` | 220 | 换种子再确认一次 |

常见顺序：`examples` → `screen` → `confirm` → `confirm_seed2`。

## 你自己的照片：`editpace import-set`

`import-set` 把照片和指令变成一个划分。它只用 CPU：把照片复制进这个数据集自己的文件夹，写一份清单，记下每张照片的 sha256，之后每次运行都会核对。种子由每条编辑的键算出，所以同一个数据集结果可复现；图片尺寸按 GEdit-Bench 的规则（约一百万像素，边长是 32 的倍数）。

**一个文件夹。** 把照片和一个 `instructions.jsonl` 放在同一个文件夹里，每行一条编辑：

```json
{"image": "cat.jpg", "instruction": "make the sky purple"}
```
```bash
editpace import-set --name mypics --dir ~/data/mypics
```

**一张照片。**

```bash
editpace import-set --name onepic --image cat.jpg --instruction "make the sky purple"
```

**别的基准的 JSON 或 JSONL。** 可以是编辑的列表，也可以是按 id 做键的对象。用参数说明字段名：

```bash
editpace import-set --name imgedit --json singleturn.json --image-root Benchmark/singleturn \
    --image-field id --instruction-field prompt --task-field edit_type --version v1
```

**用 `save_to_disk` 保存的 Hugging Face 数据集：**

```bash
editpace import-set --name hfset --hf ~/data/some-dataset --image-field input_image --limit 50
```

| 参数 | 含义 |
|---|---|
| `--name` | 划分名：小写字母、数字、`_` 或 `-` |
| `--dir`、`--image` + `--instruction`、`--json`、`--hf` | 编辑从哪里来（四选一） |
| `--image-root` | 配合 `--json`：图片路径从哪个文件夹算起 |
| `--hf-split` | 配合 `--hf`：DatasetDict 里的哪个 split |
| `--image-field`、`--instruction-field`、`--id-field`、`--task-field` | JSON 或数据集里的字段名 |
| `--task-type` | 没写任务类型的编辑用什么类型（默认 `custom`） |
| `--limit N` | 只导入前 N 条 |
| `--version` | 给这个数据集记一个版本标签，例如 `v1` |
| `--replace` | 覆盖同名的已有数据集 |

如果 JSON 是按 id 做键的对象，样本就用这个键命名，除非 `--id-field` 指定了别的字段。

## 在数据集上运行

```bash
editpace all --method teacache --split mypics
editpace sets          # 每个数据集的编辑条数、来源、版本、清单哈希
```

- 每个模型的 D0 会先在这个数据集上跑；速度和所有差值都以它为准。
- 数据集的运行名里带有清单哈希的一部分，所以用同一个名字导入别的照片，会开始新的运行，而不是接着旧的跑。
- 数据集目前能在 Qwen-Image-Edit-2511 和 Qwen-Image-2.1 上跑。FLUX.2 用的是另一个运行器，FLUX.3 需要为每张图预先缓存描述，所以这两个暂时还不能用导入的数据集。
