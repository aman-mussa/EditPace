# Methods

[中文](README.zh-CN.md) · [All docs](../README.md)

## Methods, variants and hashes

A **method** is one acceleration technique, such as TeaCache, RegionE or a stack. It has one or more **variants**; a variant is one fully specified configuration. One variant per method is its *representative*: the one a bare method name runs.

Every variant is stored by the **hash of its built config**. The hash is the run's identity: change any parameter and you get a new run, so old results are never reused for a changed configuration.

```bash
editpace list --family teacache          # TeaCache on every model
editpace show teacache                   # the representative variant
editpace diff teacache:t010 teacache:t020
```

## Categories

Each variant is tagged with the categories of work it removes. The tags are read from the built config, never from the name.

| Category | What it removes | Examples |
|---|---|---|
| `steps` | denoising steps | fewer steps, UniPC, DPM-Solver++, ReAL |
| `cache` | recomputation: a result from an earlier step is reused | TeaCache, MagCache, cache-dit, TaylorSeer, FirstBlockCache |
| `guidance` | negative-branch forwards | guidance truncation, adaptive guidance |
| `token` | tokens per forward | RegionE, SpotEdit, reference reuse, FreezePlan |

Compilation, INT8/FP8, the attention kernel and multi-GPU execution are the shared **execution base**, not a category.

**Frozen** variants are kept so that old results can be reproduced, but `--method all` leaves them out: every variant of the distilled FLUX.2-klein-9B, and every variant on other weights (a distilled checkpoint or a LoRA such as Lightning).

## Stacking categories

`stack()` builds a new variant from named parts, starting on the [step-reduction line](../step-reduction/README.md#stacks-start-on-the-line):

```python
stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010")
```

reads as: 16 steps, the negative branch only in the first half of the steps, and TeaCache's `t010` cache settings. Try a stack before registering it:

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010
```

`compose` prints the stack's categories, its preflight, any registered variant that already builds the same config, and the `stack(...)` line to paste.

## Add a method

One module in `methods/`, registered with `@register`. A variant is either a patch on the model's base config, or a stack:

```python
from editpace.toolkit.diagram import grid, rep
from editpace.toolkit.method import ConfigMethod, Variant, register
from editpace.toolkit.stack import stack


@register
class MyCache(ConfigMethod):
    name = "my_cache"                # the method name on the command line
    title = "My cache"
    paper = "Author et al., 2026"
    axis = "model"
    factors = ("L",)
    backend = "vllm_omni"            # which backend runs it
    diagram = grid(40, rep("F", 40), rep("F", 40))   # the per-step picture on the progress page
    variants = (
        Variant("t010", {"backend_kwargs": {"cache_backend": "tea_cache",
                                            "cache_config": {"rel_l1_thresh": 0.10}}}, representative=True),
        stack("s16_first8_t010", steps=16, guidance=0.5, cache="teacache:t010"),
    )
```

Then, still without a GPU:

```bash
editpace show my_cache:t010      # the built config and its categories
editpace check --method my_cache # the preflight
```

`run` refuses a configuration whose preflight finds a problem.

## Add a new kind of computation

A method that changes *how* a forward is computed adds a **settings section**: a new top-level config key, read by its own code. The code declares the section next to its parser; the preflight and the category tags read that declaration, so no central table changes.

| Backend | Where the code goes | What it declares |
|---|---|---|
| Diffusers (Qwen-Image-Edit-2511, Qwen-Image-2.1) | a hook class with `@register_hook` in `backends/` | `key`; `models`; `fields` (the settings it accepts); `tags` (e.g. `Tag("cache", "where", off=...)`); `check` if it parses its settings only after the weights load |
| FLUX.3 | a hook in `backends/flux3_hooks.py` or `flux3_runtime.py` | the same |
| vLLM-Omni, a patch of its denoising loop | a worker patch module with `SPEC = SectionSpec(...)`, listed in `PATCH_SECTIONS` | `fields`, `tags`, `settings_env` |
| vLLM-Omni, a new pipeline | a compute reducer in `backends/compute_reducers.py` | its category (default `token`) |

A tag's `off` condition, such as a threshold of 0, marks the section as switched off, so it adds no category. A missing or malformed declaration is refused when the module loads. A config key that nothing declares is reported by `check` as `unknown_key`.
