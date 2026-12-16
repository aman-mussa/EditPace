# Datasets

[中文](README.zh-CN.md) · [All docs](../README.md)

## The built-in splits

The built-in splits are parts of [GEdit-Bench](https://github.com/stepfun-ai/Step1X-Edit). Each photo has a Chinese and an English instruction.

| Split | Photos | Use it for |
|---|---|---|
| `examples` | 3 | a first look at a new method; these are the photos on the progress page |
| `screen` | 44 | screening many methods cheaply |
| `confirm` | 220 | confirming the ones that pass; its `fresh` subset is in neither `screen` nor the test split |
| `final` | 1,212 | all of GEdit-Bench |
| `confirm_seed2`, `confirm_seed3` | 220 | `confirm` again with other seeds |

A usual path: `examples` → `screen` → `confirm` → `confirm_seed2`.

## Your own photos: `editpace import-set`

`import-set` turns photos and instructions into a split. It runs on the CPU: it copies the photos into the set's own folder and writes a manifest with the sha256 of every photo, which each run checks. Seeds come from each edit's key, so a set is reproducible, and images are sized as in GEdit-Bench (about one megapixel, sides a multiple of 32).

**A folder.** Put the photos and an `instructions.jsonl` in one folder, one line per edit:

```json
{"image": "cat.jpg", "instruction": "make the sky purple"}
```
```bash
editpace import-set --name mypics --dir ~/data/mypics
```

**One photo.**

```bash
editpace import-set --name onepic --image cat.jpg --instruction "make the sky purple"
```

**Another benchmark's JSON or JSONL.** A list of edits, or an object keyed by id. Name the fields:

```bash
editpace import-set --name imgedit --json singleturn.json --image-root Benchmark/singleturn \
    --image-field id --instruction-field prompt --task-field edit_type --version v1
```

**A Hugging Face dataset** saved with `save_to_disk`:

```bash
editpace import-set --name hfset --hf ~/data/some-dataset --image-field input_image --limit 50
```

| Option | Meaning |
|---|---|
| `--name` | the split name: lower-case letters, digits, `_` or `-` |
| `--dir`, `--image` + `--instruction`, `--json`, `--hf` | where the edits come from (one of them) |
| `--image-root` | with `--json`: the folder image paths start from |
| `--hf-split` | with `--hf`: the split of a DatasetDict |
| `--image-field`, `--instruction-field`, `--id-field`, `--task-field` | the field names in the JSON or dataset |
| `--task-type` | the task type of edits that name none (default `custom`) |
| `--limit N` | only the first N edits |
| `--version` | a label kept with the set, e.g. `v1` |
| `--replace` | import over an existing set of that name |

In a JSON keyed by id, the key names each sample unless `--id-field` names a field.

## Running on a set

```bash
editpace all --method teacache --split mypics
editpace sets          # edits, source, version, manifest hash of every set
```

- Each model's D0 runs on the set first; speed and every difference are measured against it.
- A set's runs are named with part of its manifest hash, so importing other photos under the same name starts new runs instead of resuming old ones.
- Sets run on Qwen-Image-Edit-2511 and Qwen-Image-2.1. FLUX.2 runs in a separate runner, and FLUX.3 needs captions cached per image, so neither takes imported sets yet.
