# 结果数据包

[English](README.md) · [全部文档](../README.zh-CN.md)

结果数据包保存选定运行的逐张图结果，不含图片。有了它，任何人都能在 CPU 上重建表格，不需要 GPU 运行，也不需要原来的运行文件夹。

## 包里有什么

| 路径 | 内容 |
|---|---|
| `runs/<运行 id>/toolkit_run.json` | 运行记录：方法、变体、划分、模型、GPU |
| `runs/<运行 id>/config.json` | 运行用的配置 |
| `runs/<运行 id>/results/inference.jsonl` | 每张图一行：时间、编辑结果的哈希、提示词、采样参数 |
| `runs/<运行 id>/results/objective_metrics.jsonl`、`structural_metrics.jsonl` | 每张图和 D0 相比的 PSNR、LPIPS，以及 SSIM、DISTS |
| `runs/<运行 id>/results/local_judge/editscore_*_seed*.jsonl` | EditScore 对每张图、每个评委种子的回复，保留评委的原话 |
| `runs/<运行 id>/results/local_judge/pvc_vs_<D0>_seed*.jsonl` | 和 D0 两两比较的偏好，两种顺序都有 |
| `tables/` | 用来挑选运行的表格文件 |
| `PACKAGE.json` | 每个运行的图片数和每个文件的 sha256、每个划分的参照运行，以及在别的运行文件夹里有内容不同副本的运行 id |

不含图片、日志和机器信息。路径都相对于运行本身，所以数据包放在哪个文件夹都能用。指向包内某个运行里文件的路径写成 `<运行 id>/<路径>`，其他本地路径写成 `<local>/<文件名>`。

## 重建表格

```bash
editpace paper --split confirm --runs-root PACKAGE/runs --compare PACKAGE/tables/confirm_tables.json
editpace paper --split confirm --model flux_base --runs-root PACKAGE/runs \
  --compare PACKAGE/tables/fluxb_confirm_tables.json
```

`paper` 会认出读的是数据包，自动用包里这个划分和模型的参照运行，并读入包里全部运行。不需要加 `--all-records`，因为包里配置的哈希是在原来运行的地方算的。

## 制作数据包

```bash
editpace pack --out PACKAGE --runs-root RUNS [--runs-root MORE_RUNS] --table TABLE.json [--table ...]
```

| 参数 | 含义 |
|---|---|
| `--table FILE` | 表格文件里提到的每个运行，包括它的参照；文件本身会复制到 `tables/` |
| `--run RUN_ID` | 再加一个运行 |
| `--split S`（`--model M`） | 这个划分（和模型）里所有通过的运行 |
| `--runs-root PATH` | 到哪里找运行；可以写多次，同一个运行从第一个有它的文件夹里取 |

以下情况 `pack` 会拒绝：输出文件夹不是空的、找不到某个运行、某个运行没有通过。只有确认没有任何文件提到主目录或用户名，它才会完成。

## 论文的数据包

### v1：两个主要模型

- **内容：** 307 个运行，就是论文表格文件里提到的那些，共 33,044 张图的结果。来自 screen、确认集和两次换种子重复。
- **大小：** 373 MB，压缩后 57 MB。
- **检查：** 只用数据包重建的表格，和论文文件相比，所有质量数值、区间和结论都相同。有两类数字不同：
  - **加速比：** 每张表都只差一个固定比例。论文的千问表格除以固定的 D0 时间 80.23 s，而 `paper` 除以 D0 运行自己的中位时间。
  - **24 个数值：** 在两个同速度比较里，论文是用保留四位小数的逐张差值算的。
- **下载：** [results-v1](https://github.com/aman-mussa/EditPace/releases/tag/results-v1)。

### v2：叠加研究和两个较新的模型

- **内容：** 272 个运行，共 30,800 张图的结果：Qwen-Image-Edit-2511 的叠加研究 139 个，Qwen-Image-2.1 81 个，FLUX.3 52 个。叠加研究包括完整方案和它的对照，也就是同样速度下减到 6 步。另有四个重复运行，在 `repeats/` 里。
- **大小：** 259 MB，压缩后 41 MB。
- **检查：** 只用数据包重建的表格，和论文文件相比，所有质量数值、区间、结论和警告都相同，加速比也相同。
- **下载：** [results-v2](https://github.com/aman-mussa/EditPace/releases/tag/results-v2)。数据包里的 `README.md` 写明了完整方案和对照各是哪个运行。

```bash
editpace paper --split confirm --plain steps_omni_stack --runs-root editpace-results-v2/runs \
  --compare editpace-results-v2/tables/stack_confirm_tables.json
```

## 按样本计算的表格

论文的区间按照片重抽样。[sample-level/](sample-level/README.zh-CN.md) 里是同样的结果，但区间按样本重抽样，一共三个 CSV 文件。
