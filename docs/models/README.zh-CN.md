# 模型

[English](README.md) · [全部文档](../README.zh-CN.md)

EditPace 不分发任何权重。请到每个模型的页面下载。

| 模型 | `--model` | 默认设置 | 方法数 | 配置数 |
|---|---|---|---:|---:|
| Qwen-Image-Edit-2511 | `qwen` | 40 步，true CFG 4 | 48 | 294 |
| FLUX.2-klein-base-9B | `flux_base` | 50 步，guidance 4 | 29 | 103 |
| Qwen-Image-2.1 | `qwen21` | 40 步，没有引导分支 | 10 | 55 |
| FLUX.3 Image Klein base | `flux3` | 50 步，guidance 3.5 | 7 | 35 |
| FLUX.2-klein-9B，4 步蒸馏版（已冻结） | `flux` | 4 步 | 10 | 23 |

评委用的是 Qwen3-VL-8B-Instruct，加 EditScore 和 PVC-Judge 两个 LoRA。

## 运行环境

推理、指标和评委各自锁定不同的库版本，所以分在四个 Python 3.12 环境里。工具箱会为每个任务挑对的环境；命令本身在 `imgedit` 里运行。

| 环境 | 用途 | 主要的包 |
|---|---|---|
| `imgedit` | Qwen-Image-Edit-2511 和 FLUX.2 的推理；各条命令 | torch 2.11、diffusers 0.38、vLLM 0.26、vLLM-Omni 0.26 |
| `qwen21` | Qwen-Image-2.1 和 FLUX.3 的推理 | diffusers 0.43 |
| `metrics` | PSNR、LPIPS、SSIM、DISTS | torch 2.5、lpips、piq |
| `judge` | EditScore、PVC-Judge、评委卡 | vLLM 0.11、transformers 4.57、peft |

| 变量 | 默认值 | 是什么 |
|---|---|---|
| `EDITPACE_MODELS` | 不设：用 Hugging Face 上的名字 | 放已下载模型的文件夹，每个模型一个子文件夹（`Qwen-Image-Edit-2511` 等） |
| `EDITPACE_GEDIT_BENCH` | 不设：从 Hugging Face 加载 | 用 `save_to_disk` 保存的 GEdit-Bench |
| `EDITPACE_ARTIFACTS` | `./artifacts` | 工具箱写出的所有内容 |
| `EDITPACE_VENV_ROOT` | `~/venvs` | 每个环境的 `<root>/<env>/bin/python` |
| `EDITPACE_JUDGE_MODELS` | `~/models` | 评委模型 |
| `EDITPACE_PVC_REPO` | `~/third_party/GEditBench_v2` | PVC-Judge 运行所用的代码 |

## FLUX.3 要先生成描述

FLUX.3 官方的提示词扩写模型会把每条指令改写成一段长描述。EditPace 为每张照片只算一次，这样所有配置都从同一段描述出发，计时也不包括它。每个划分在 `editpace run` 之前，先在 `qwen21` 环境里运行一次：

```bash
python -m editpace.jobs.flux3_captions --split screen --gpu 0
```

## 加一个模型

1. **档案。** 在 `toolkit/models.py` 的 `MODELS` 里加一个 `ModelProfile`：每个后端的基础配置；它的参照变体，也就是它的 D0；方法可以改、而仍能和 D0 配对的采样参数；它的运行环境。
2. **基础配置。** 把 D0 的配置放进 `configs/<model>/d0.json`。
3. **后端。** 在 `backends/<model>_backend.py` 里写一个后端类，实现 `initialize`、`generate` 和 `close`。在 `backends/factory.py` 里加一个分支，并把后端名字加进 `SUPPORTED_BACKENDS`（`contracts.py`）。
4. **环境。** 如果这个模型需要另一个环境，把环境名加进 `VENV_NAMES`（`toolkit/paths.py`）。
5. **预检和命名。** 在 `READERS`（`backends/sections.py`）里给后端配一个读取器；把这个模型的方法名前缀加进 `MODEL_PREFIXES`（`toolkit/taxonomy.py`）；登记它的 D0 方法和减步数变体，并把步数曲线加进 `CURVES`（`toolkit/stack.py`），这样 `stack()` 才能在它上面搭建。

然后跑 `editpace check --model <model>`，再在 `examples` 上跑一次。
