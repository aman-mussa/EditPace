# Models

[中文](README.zh-CN.md) · [All docs](../README.md)

EditPace distributes no weights. Download each model from its model page.

| Model | `--model` | Default | Methods | Configurations |
|---|---|---|---:|---:|
| Qwen-Image-Edit-2511 | `qwen` | 40 steps, true CFG 4 | 48 | 294 |
| FLUX.2-klein-base-9B | `flux_base` | 50 steps, guidance 4 | 29 | 103 |
| Qwen-Image-2.1 | `qwen21` | 40 steps, no guidance branch | 10 | 55 |
| FLUX.3 Image Klein base | `flux3` | 50 steps, guidance 3.5 | 7 | 35 |
| FLUX.2-klein-9B, 4-step distilled (frozen) | `flux` | 4 steps | 10 | 23 |

The judges run Qwen3-VL-8B-Instruct with the EditScore and PVC-Judge LoRAs.

## Environments

Inference, metrics and judges pin different library versions, so they live in four Python 3.12 environments. The toolkit picks the right one for each job; the commands themselves run in `imgedit`.

| Environment | Used for | Main packages |
|---|---|---|
| `imgedit` | inference on Qwen-Image-Edit-2511 and FLUX.2; the commands | torch 2.11, diffusers 0.38, vLLM 0.26, vLLM-Omni 0.26 |
| `qwen21` | inference on Qwen-Image-2.1 and FLUX.3 | diffusers 0.43 |
| `metrics` | PSNR, LPIPS, SSIM, DISTS | torch 2.5, lpips, piq |
| `judge` | EditScore, PVC-Judge, judge cards | vLLM 0.11, transformers 4.57, peft |

| Variable | Default | What |
|---|---|---|
| `EDITPACE_MODELS` | unset: the Hugging Face name is used | a folder with downloaded models, one folder per model (`Qwen-Image-Edit-2511`, ...) |
| `EDITPACE_GEDIT_BENCH` | unset: loaded from Hugging Face | GEdit-Bench saved with `save_to_disk` |
| `EDITPACE_ARTIFACTS` | `./artifacts` | everything the toolkit writes |
| `EDITPACE_VENV_ROOT` | `~/venvs` | `<root>/<env>/bin/python` for each environment |
| `EDITPACE_JUDGE_MODELS` | `~/models` | the judge models |
| `EDITPACE_PVC_REPO` | `~/third_party/GEditBench_v2` | the code PVC-Judge runs from |

## FLUX.3 needs its captions first

FLUX.3's official prompt upsampler rewrites each instruction into a long caption. EditPace computes it once per photo, so that every configuration starts from the same caption and the timing leaves it out. Run this once per split, in the `qwen21` environment, before `editpace run`:

```bash
python -m editpace.jobs.flux3_captions --split screen --gpu 0
```

## Add a model

1. **Profile.** Add a `ModelProfile` to `MODELS` in `toolkit/models.py`: its base config per backend; its reference variant, which is its D0; the sampling parameters a method may change and still be paired with D0; its environment.
2. **Base config.** Put the D0 configuration in `configs/<model>/d0.json`.
3. **Backend.** Write a backend class with `initialize`, `generate` and `close` in `backends/<model>_backend.py`. Add a branch in `backends/factory.py`, and the backend's name in `SUPPORTED_BACKENDS` (`contracts.py`).
4. **Environment.** If the model needs another environment, add its name to `VENV_NAMES` (`toolkit/paths.py`).
5. **Preflight and names.** Give the backend a reader in `READERS` (`backends/sections.py`); add the model's method-name prefix to `MODEL_PREFIXES` (`toolkit/taxonomy.py`); register its D0 method and its step-reduction variants, and add the step curve to `CURVES` (`toolkit/stack.py`) so that `stack()` can build on it.

Then `editpace check --model <model>` and a run on `examples`.
