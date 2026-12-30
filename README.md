<h1 align="center">EditPace</h1>

<p align="center"><i>Training-free acceleration for image editing, measured fairly</i></p>

<p align="center">
  <img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-1f1f1e">
  <img alt="status: preview" src="https://img.shields.io/badge/status-preview-eb6834">
  <a href="https://arxiv.org/abs/2612.39266"><img alt="paper: arXiv 2612.39266" src="https://img.shields.io/badge/paper-arXiv%3A2612.39266-6b6a64"></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">中文</a></p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#results-from-the-paper">Results</a> ·
  <a href="#install">Install</a> ·
  <a href="#basic-usage">Basic usage</a> ·
  <a href="#supported-models-and-methods">Supported</a> ·
  <a href="#add-your-own">Add your own</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **2026-12** — All the code has moved in: every method and configuration of the five models, the SpecEdit and SpotEdit plugins, running, scoring, your own photos, judge cards and the tables.

## Overview

EditPace runs training-free acceleration methods on open image-editing models through one interface, and scores every run the same way. A method uses one or more of four [categories](docs/methods/README.md#categories) of saving, which stack on one GPU:

| Category | What it removes |
|---|---|
| **Steps** | denoising steps: fewer steps, or another sampler or schedule |
| **Caching** | recomputation: a result from an earlier step is reused |
| **Guidance branches** | negative-branch forwards |
| **Tokens** | tokens per forward |

They sit on a shared **execution and precision** base: compilation, INT8/FP8, the attention kernel. Every run is then:

- checked on the CPU before any GPU time is spent ([preflight](docs/commands/README.md#editpace-check));
- [paired with the original model (D0)](docs/scoring/README.md) on the same photos and seeds: speed, PSNR, LPIPS, and two vision-language [judges](docs/judges/README.md);
- given a 90 % photo-level [bootstrap interval](docs/scoring/README.md#the-interval) and a [verdict](docs/scoring/README.md#the-verdict): equivalent inside ±0.2, worse when clearly below, uncertain otherwise;
- compared with plain [step reduction at the same speed](docs/step-reduction/README.md), the simplest way to be just as fast.

<p align="center"><img src="site/figs/reading_a_result.svg" width="760" alt="Schematic: speedup on a log axis against the difference to the original model; the step-reduction line falls with speed, a ±0.2 band marks equivalence, and a stacked method sits inside the band well above the line at its speed."></p>

**Fig. 1.** How EditPace reads a result. *Schematic, not measured data.* A method is equivalent to the original only inside the ±0.2 band, and worth using only above the step-reduction line at its own speed.

## Results from the paper

Three figures from the [paper](https://arxiv.org/abs/2612.39266), made with EditPace on four models. They read as Fig. 1 explains.

<p align="center"><img src="site/figs/same_speed_four_models.png" width="100%" alt="Four forest plots, one per model: each method's paired difference in overall judge score against step reduction at the same speed, with 90 percent intervals."></p>

**Fig. 2.** Each method against its control, [step reduction at the same speed](docs/step-reduction/README.md#the-same-speed-comparison), on four models: the paired difference in overall judge score (ΔO) with 90 % photo-level intervals. Bars: all 220 confirmation images, with a tick at the mean; lines with an open circle: the 132 held-out images (main models only). The columns after each name give the method's speedup and the step count of its control. A method is better than step reduction at its speed when its interval lies right of zero (▲) and worse when it lies left of zero (▼); an arrow marks a mean outside the plotted range.

<p align="center"><img src="site/figs/psnr_frontier.png" width="100%" alt="Four scatter plots, one per model: speedup against PSNR to the original output, with step reduction as a dark line."></p>

**Fig. 3.** Speedup and PSNR to the original model's output on the 220 confirmation images, one panel per model. The dark line is step reduction: a method above it stays closer to the original output than step reduction at the same speed. ReAL, CacheScope and guidance truncation are in color, all other configurations in grey; arrows at the right edge mark distilled models beyond the plotted range. The marker gives the [verdict](docs/scoring/README.md#the-verdict) on the judge score.

<p align="center"><img src="site/figs/stack_ladder.png" width="100%" alt="Stacked configurations on Qwen-Image-Edit-2511, fastest first: what each takes from the four categories, its speedup, and intervals of three quality differences for two seeds."></p>

**Fig. 4.** [Stacking the four categories](docs/methods/README.md#stacking-categories) on Qwen-Image-Edit-2511 (220 confirmation images, vLLM-Omni with compilation and INT8; speedups on the first and the second seed). Left: what each configuration takes from each category. Right: ΔO, ΔPQ (perceptual quality) and the preference against the original, with 90 % intervals per seed; an open mark breaks the per-seed rule, and † marks a configuration run on the first seed only. The highlighted stack S5 passes the per-seed rule at 9.63× / 9.71×.

## Install

Linux and an NVIDIA GPU; tested on 80 GB A800 cards. Inference, metrics and judges pin different library versions, so they live in [four environments](docs/models/README.md#environments); the toolkit picks the right one for each job.

```bash
git clone https://github.com/aman-mussa/EditPace && cd EditPace
pip install -e .                # the commands; CPU only
pip install -e ".[runtime]"     # in the imgedit environment
pip install --no-deps -e plugins/spotedit-omni -e plugins/specedit-omni   # optional: SpotEdit and SpecEdit
pip install -e ".[qwen21]"      # in the qwen21 environment
pip install -e ".[metrics]"     # in the metrics environment
pip install -e ".[judges]"      # in the judge environment
```

Model weights are not distributed: download each model from its model page. Paths to environments, judge models and caches come from `EDITPACE_*` [environment variables](docs/models/README.md#environments).

## Basic usage

Look before you spend GPU time, then run, score and export. Runs resume where they stopped, and a run that already passed is never repeated. Every command is explained in [Commands](docs/commands/README.md).

```bash
# what is registered, and what one configuration really runs
editpace list --model qwen --min-categories 3
editpace show stack_omni:s16_first8_tea010
editpace check --method teacache

# run, score against the original model, export the tables
editpace all --method teacache --split examples              # 3 photos: a first look
editpace all --method teacache,stack_omni --split screen     # the 44-image screening split
editpace export                                              # runs.csv, samples.csv, judges.csv
```

| Command | Doc |
|---|---|
| `list`, `show`, `diff`, `compose`, `matrix`, `check` | [look at methods and configs](docs/commands/README.md#look-at-methods-and-configs) (CPU) |
| `run`, `evaluate`, `all` | [run and score](docs/commands/README.md#run-and-score) (GPU) |
| `report`, `export`, `paper`, `pack` | [results](docs/commands/README.md#results); a [results package](docs/results-package/README.md) rebuilds the paper's tables on a CPU |
| `import-set`, `sets`, `evaluators`, `judge` | [data and judges](docs/commands/README.md#data-and-judges) |

## Supported models and methods

The registry on 2026-12-03 holds **104 methods and 510 configurations** ([models](docs/models/README.md)):

| Model | Default | Methods | Configurations |
|---|---|---:|---:|
| Qwen-Image-Edit-2511 | 40 steps, true CFG 4 | 48 | 294 |
| FLUX.2-klein-base-9B | 50 steps, guidance 4 | 29 | 103 |
| Qwen-Image-2.1 | 40 steps, no guidance branch | 10 | 55 |
| FLUX.3 Image Klein base | 50 steps, guidance 3.5 | 7 | 35 |
| FLUX.2-klein-9B, 4-step distilled (frozen) | 4 steps | 10 | 23 |
| **Total** | | **104** | **510** |

Active configurations that use each [category](docs/methods/README.md#categories), and how many stack several:

| Model | Steps | Caching | Guidance | Tokens | 3 categories | All 4 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Image-Edit-2511 | 143 | 108 | 62 | 51 | 28 | 12 |
| FLUX.2-klein-base-9B | 37 | 30 | 13 | 10 | 0 | 0 |
| Qwen-Image-2.1 | 28 | 15 | 0 | 5 | 0 | 0 |
| FLUX.3 Image Klein base | 19 | 6 | 4 | 0 | 0 | 0 |

Categories are read from each built configuration, never from its name. **Frozen** configurations are kept so that old results can be reproduced, but `--method all` leaves them out. The judges run Qwen3-VL-8B-Instruct with the EditScore and PVC-Judge LoRAs.

## Add your own

Like adding a task to an evaluation harness: a method is one Python class, a judge is one TOML file, and a dataset is one command. None of them needs a change to the toolkit.

**[A method](docs/methods/README.md#add-a-method)** — variants are named parts, built by `stack()`:

```python
@register
class MyCache(ConfigMethod):
    name = "my_cache"
    backend = "vllm_omni"
    # title, paper, axis, diagram: see docs/methods
    variants = (stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010"),)
```

**[A judge](docs/judges/README.md#add-a-judge-a-judge-card)** — a judge card, checked on 3,506 expert-labelled pairs before it may raise a warning ([validation](docs/judges/README.md#validation)):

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

**[A dataset](docs/datasets/README.md#your-own-photos-editpace-import-set)** — a folder, a benchmark's JSON or a Hugging Face dataset becomes a split:

```bash
editpace import-set --name mypics --dir ~/data/mypics
editpace all --method teacache --split mypics
```

Also: [a new kind of computation](docs/methods/README.md#add-a-new-kind-of-computation), [a model](docs/models/README.md#add-a-model), [a score](docs/scoring/README.md#add-a-score).

## Documentation

Each topic has its own folder under [`docs/`](docs/README.md), in English and Chinese.

| Page | What it explains |
|---|---|
| [Commands](docs/commands/README.md) | every `editpace` command, its options and an example |
| [Scoring](docs/scoring/README.md) | the evaluators, the photo-level interval, the verdict and its warnings, adding a score |
| [The step-reduction line](docs/step-reduction/README.md) | why every method is compared with fewer steps at the same speed |
| [Datasets](docs/datasets/README.md) | the built-in splits, and `import-set` for your own photos or another benchmark |
| [Methods](docs/methods/README.md) | methods, variants, config hashes, categories, `stack()`, adding a method or a new kind of computation |
| [Judges](docs/judges/README.md) | the built-in judges, judge cards and their validation |
| [Models](docs/models/README.md) | the models and their environments, adding a model |

## Reproduce the paper

- **Without a GPU:** the per-image results are in two [results packages](docs/results-package/README.md#the-papers-packages): [v1](https://github.com/aman-mussa/EditPace/releases/tag/results-v1) for the two main models and [v2](https://github.com/aman-mussa/EditPace/releases/tag/results-v2) for the stacking study, Qwen-Image-2.1 and FLUX.3. `editpace paper` rebuilds a table from a package and compares every value.
- **With a GPU:** the configurations of every result are in the registry under their names, and their config hashes identify the runs.

## Citation

If you use EditPace, please cite the [paper](https://arxiv.org/abs/2612.39266):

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
