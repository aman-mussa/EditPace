# Commands

[中文](README.zh-CN.md) · [All docs](../README.md)

Every command is `editpace <command>`. Four groups:

| Group | Commands | Needs a GPU |
|---|---|---|
| [Look at methods and configs](#look-at-methods-and-configs) | `list`, `show`, `diff`, `compose`, `matrix`, `check` | no |
| [Run and score](#run-and-score) | `run`, `evaluate`, `all` | yes |
| [Results](#results) | `report`, `export`, `paper` | no |
| [Data and judges](#data-and-judges) | `import-set`, `sets`, `evaluators`, `judge list / test / validate` | only `judge test` on images and `judge validate` |

## Options shared by several commands

| Option | Meaning |
|---|---|
| `--method M` | `method`, `method:variant`, a comma list of them, or `all`. A method name alone means its representative variant (add `--all-variants` for every variant). `all` means every active variant of `--model`; frozen variants are left out unless you name them. |
| `--model M` | `qwen` (Qwen-Image-Edit-2511, the default), `flux_base` (FLUX.2-klein-base-9B), `qwen21` (Qwen-Image-2.1), `flux3` (FLUX.3 Image Klein base), `flux` (the frozen 4-step distilled FLUX.2-klein-9B). Only matters with `--method all`: named methods know their model. |
| `--split S` | a split of GEdit-Bench, or a set made with [`import-set`](../datasets/README.md). See [Datasets](../datasets/README.md#the-built-in-splits). |
| `--gpus 0,1` | the GPUs to use; default all visible GPUs. |

**GPUs.** One job runs per GPU; the jobs of one command are spread over the GPUs it may use. On a machine you share with other people, set `EDITPACE_SHARED_GPUS=1`: a job then waits until its GPU is empty.

**Output.** Images, scores and reports go to `./artifacts`, or to the folder in `EDITPACE_ARTIFACTS`.

**Resuming.** A run is identified by the hash of its built config. A run that has passed is skipped; an interrupted run continues where it stopped. Changing any parameter gives a new hash and so a new run: old results are never reused for a changed config.

**Exit codes.** `0` done. `1` `check` found a problem, or a run or a comparison failed. `2` nothing ran: a refused preflight or a wrong name.

## Look at methods and configs

These read the registry only. They need no GPU and change nothing.

### `editpace list`

Every method and its variants: the GPUs each needs, its run status per split, its [categories](../methods/README.md#categories) and its execution base.

```bash
editpace list --model qwen --min-categories 4
```
```text
stack_omni  [qwen, runtime, vllm_omni]  ...
     s16_first8_taylorseer_rr_s10 1 GPU  -  cat=steps+cache+guidance+token base=compile+int8
     s16_first8_taylorseer_re_p   1 GPU  -  cat=steps+cache+guidance+token base=compile+int8
     ...
```

| Option | Meaning |
|---|---|
| `--model M` | only this model's methods |
| `--category steps,cache` | only variants that have all of these categories |
| `--exclude weights` | leave out variants with these tags; `weights` means other weights (a distilled checkpoint or a LoRA) |
| `--min-categories N` | only variants that use at least N of the four categories |
| `--family NAME` | only one paper's methods across models, e.g. `teacache` |

A frozen variant is printed with `frozen` in front.

### `editpace show METHOD[:VARIANT]`

Everything about one variant, without running it: its config hash, the chain of variants it is built on, its categories, the preflight result, and the full built config.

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

The key-by-key differences of two built configs (dotted keys such as `backend_kwargs.cache_config.rel_l1_thresh`), then the categories of each. Use it to see exactly what one variant changes over another.

### `editpace compose`

A dry run of a new stack built from parts. It registers nothing; it shows what the stack would be:

- its categories and preflight result;
- registered variants that already build the same config ("twins");
- its diff against its base, or against `--against REF`, with "same hash: yes/no";
- the `stack(...)` line to paste into a method module.

| Option | Meaning |
|---|---|
| `--steps N` | start from the [step-reduction line](../step-reduction/README.md)'s point at N steps |
| `--base REF` | start from this variant instead |
| `--sampler PART` | copy the steps-category sections of a variant (`method:variant`) or a JSON object |
| `--guidance F` | keep the negative branch for this share of the steps, e.g. `0.5` for the first half |
| `--cache PART` | copy the cache keys of a variant or a JSON object |
| `--token PART` | copy the token sections of a variant or a JSON object |
| `--model M`, `--backend B` | with `--steps` and no `--base` (default `qwen`, `vllm_omni`) |
| `--name M:V` | the names the config is built under; they enter the hash |
| `--against REF` | diff against this variant, building the stack under its names |

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010 --against stack_omni:s16_first8_tea010
```

### `editpace matrix`

Markdown tables of the registry: (a) family × model, with variants, frozen ones, categories and splits with passed runs; (b) the category combinations each model has; (c) passed runs of the current configs with their verdicts. It reads, never writes.

| Option | Meaning |
|---|---|
| `--include-frozen` | keep frozen variants in the combination tables |
| `--runs-root PATH` | the run records to read for tables (a) and (c) |

### `editpace check`

The CPU preflight of built configs. It catches, before any GPU time:

- misspelt or unknown keys (`unknown_key`);
- settings written for another model;
- combinations the backend would refuse.

Exit 1 if any problem is found.

| Option | Meaning |
|---|---|
| `--method M` | which variants; a method alone checks all its variants; default `all` |
| `--model M` | with `all`, only this model |

## Run and score

### `editpace run`

Runs the selected variants on a split. It first runs the preflight on every selected variant. If one is refused, **nothing** runs, the clean ones included, and the command exits 2. The original model (D0) of the split is planned too if it has not run yet.

| Option | Meaning |
|---|---|
| `--method`, `--model`, `--split`, `--gpus` | see above |
| `--all-variants` | every variant of the named methods, not only the representative |
| `--skip-preflight` | run variants with preflight problems anyway, with one WARNING line each |

### `editpace evaluate`

Scores passed runs against D0 on the same split. See [Scoring](../scoring/README.md).

| Option | Meaning |
|---|---|
| `--evaluator LIST` | comma list; default `speed,fidelity,editscore,pvc`. Added scores and [judge cards](../judges/README.md) are named here too, e.g. `imgedit_judge`. `editpace evaluators` lists them. |

### `editpace all`

`run`, then `evaluate`, then `report`, with the options of both. If the preflight refuses a variant, `all` evaluates and reports nothing.

```bash
editpace all --method teacache --split examples            # 3 photos: a first look
editpace all --method teacache,stack_omni --split screen   # the 44-image screening split
```

## Results

### `editpace report`

Writes `report.md` in the artifacts folder and prints it: one table per split and model with every passed run of the current configurations, fastest first: speedup, P50, PSNR, LPIPS, the EditScore difference with its interval, and the verdict.

### `editpace export`

Writes the results for sharing:

| File | One row per |
|---|---|
| `runs.csv` | run (method × variant × split): every run-level metric, its interval and the verdict |
| `samples.csv` | image of a run: time, similarity to D0, EditScore difference |
| `judges.csv` | judging rule: its agreement with expert labels (the judge-reliability table) |
| `export_meta.json` | the statistics behind the intervals and verdicts, each evaluator's rule version, and how many rows each version made |

`--out DIR` picks the folder.

### `editpace paper --split S`

Recomputes a paper table of one split from the raw files, read-only, including the [same-speed comparison](../step-reduction/README.md#the-same-speed-comparison) (`vs_plain`).

| Option | Meaning |
|---|---|
| `--model M` | the model (default `qwen`) |
| `--plain NAME` | the plain step reduction to compare with (default `uniform_steps`) |
| `--compare FILE` | match the result value by value against a published table JSON |
| `--all-records` | every passed run, not only configs the registry builds now |
| `--runs-root PATH` | run records to read; repeatable, the first gives the reference |
| `--reference RUN_ID` | the reference run, e.g. `screen/d0/default-9c10129efa`; with `--compare` the default is the table's own reference |
| `--out DIR` | output folder |

Speedups divide by the reference run's own median time. A table that divided by a fixed time instead differs from this one by a single constant ratio, the same for every run.

Reading a [results package](../results-package/README.md), `paper` takes the package's reference and all of its runs.

### `editpace pack --out DIR`

Writes a [results package](../results-package/README.md): the per-image results of chosen runs without the images, to rebuild tables on a CPU.

| Option | Meaning |
|---|---|
| `--table FILE` | every run the table file names, its reference included (repeatable) |
| `--run RUN_ID` | one more run (repeatable) |
| `--split S`, `--model M` | every passed run of the split (and model) |
| `--runs-root PATH` | where to find the runs; repeatable, a run is taken from the first folder that has it |

## Data and judges

### `editpace import-set --name N`

Makes your own photos, or another benchmark, a split. See [Datasets](../datasets/README.md).

### `editpace sets`

The imported sets: number of edits, source, version and manifest hash.

### `editpace evaluators`

Every evaluator: its version, whether it runs by default, its metrics, each metric's part in the verdict, and for an added judge whether its validation lets it raise warnings.

### `editpace judge list | test | validate`

Judge cards. See [Judges](../judges/README.md).

| Command | What it does |
|---|---|
| `judge list` | every judge card, whether its model is present, and its validation result |
| `judge test NAME --reply "..."` | reads a reply text with the card (CPU): does the card parse this answer? |
| `judge test NAME --image in.png --edited out.png --instruction "..."` | runs the judge on one edit (GPU) and shows the prompt, the reply and the scores read; `--task` picks the template |
| `judge validate NAME` | runs the judge on VCReward-Bench's 3,506 expert-labelled pairs and writes its gate result; `--limit N` for a quick look, `--from-raw` to only re-summarize, `--export-dir` for the benchmark's location |
