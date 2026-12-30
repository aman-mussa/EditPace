# Results package

[中文](README.zh-CN.md) · [All docs](../README.md)

A results package holds the per-image results of chosen runs, without the images. With it, anyone can rebuild a table on a CPU, without the GPU runs or the folders they were written to.

## What is in it

| Path | What it holds |
|---|---|
| `runs/<run id>/toolkit_run.json` | the run record: method, variant, split, model, GPUs |
| `runs/<run id>/config.json` | the configuration the run used |
| `runs/<run id>/results/inference.jsonl` | one row per image: time, hash of the edited image, prompt, sampling parameters |
| `runs/<run id>/results/objective_metrics.jsonl`, `structural_metrics.jsonl` | PSNR and LPIPS, SSIM and DISTS against D0, per image |
| `runs/<run id>/results/local_judge/editscore_*_seed*.jsonl` | EditScore's reply for each image and judge seed, in the judge's own words |
| `runs/<run id>/results/local_judge/pvc_vs_<D0>_seed*.jsonl` | the pairwise preference against D0, in both orders |
| `tables/` | the table files the runs were chosen from |
| `PACKAGE.json` | every run with its image count and the sha256 of each file, each split's reference run, and the run ids whose copy in another runs folder had other content |

Images, logs and machine metadata are left out. Paths are relative to the run, so the package works from any folder. A path to a file inside a packed run becomes `<run id>/<path>`; any other local path becomes `<local>/<file name>`.

## Rebuild a table

```bash
editpace paper --split confirm --runs-root PACKAGE/runs --compare PACKAGE/tables/confirm_tables.json
editpace paper --split confirm --model flux_base --runs-root PACKAGE/runs \
  --compare PACKAGE/tables/fluxb_confirm_tables.json
```

`paper` sees that it is reading a package. It takes the package's reference run for the split and model, and every run in the package. You don't need `--all-records`, because a package's configurations were hashed where they ran.

## Make a package

```bash
editpace pack --out PACKAGE --runs-root RUNS [--runs-root MORE_RUNS] --table TABLE.json [--table ...]
```

| Option | Meaning |
|---|---|
| `--table FILE` | every run the table file names, its reference included; the file is copied into `tables/` |
| `--run RUN_ID` | one more run |
| `--split S` (`--model M`) | every passed run of the split (and model) |
| `--runs-root PATH` | where to find the runs; repeatable, a run is taken from the first folder that has it |

`pack` refuses a folder that is not empty, a run it cannot find, and a run that did not pass. It finishes only when no file names the home folder or the user.

## The paper's packages

### v1: the two main models

- **Contents:** 307 runs, the ones the paper's table files name, with results for 33,044 images. They come from the screen and confirmation splits and the two seed repeats.
- **Size:** 373 MB, or 57 MB compressed.
- **Check:** tables rebuilt from the package alone match the paper's files in every quality value, interval and verdict. Two kinds of number differ:
  - **Speedups:** each table differs by one constant ratio. The paper's Qwen tables divide by a fixed D0 time of 80.23 s, while `paper` divides by the D0 run's own median.
  - **24 values** in two same-speed comparisons: the paper computed them from per-image differences rounded to four decimals.
- **Download:** [results-v1](https://github.com/aman-mussa/EditPace/releases/tag/results-v1).

### v2: the stacking study and the two newer models

- **Contents:** 272 runs with results for 30,800 images: 139 of the stacking study on Qwen-Image-Edit-2511, 81 of Qwen-Image-2.1 and 52 of FLUX.3. The stacking study includes the full stack and its control, step reduction to 6 steps at the same speed. Four repeated runs are in `repeats/`.
- **Size:** 259 MB, or 41 MB compressed.
- **Check:** tables rebuilt from the package alone match the paper's files in every quality value, interval, verdict and warning. The speedups match too.
- **Download:** [results-v2](https://github.com/aman-mussa/EditPace/releases/tag/results-v2). The `README.md` in the package names the runs of the full stack and its control.

```bash
editpace paper --split confirm --plain steps_omni_stack --runs-root editpace-results-v2/runs \
  --compare editpace-results-v2/tables/stack_confirm_tables.json
```

## Sample-level tables

The paper's intervals resample photos. [sample-level/](sample-level/README.md) holds the same results with intervals that resample samples, as three CSV files.
