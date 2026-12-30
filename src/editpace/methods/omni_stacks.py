"""Stacks on vLLM-Omni (Qwen-Image-Edit-2511), each a patch on a registered variant (``Variant.base``):

- ``combo_compile_steps``, ``combo_c3``, ``combo_stack``: fewer steps with compilation, FP8 or CFG parallel;
- ``steps_omni_stack``: the step-reduction line with compilation and INT8 on one GPU (s6 to s40), and 12 steps on 1, 2
  and 4 GPUs. ``stack(steps=N)`` starts here;
- ``cache_omni_stack``: the two-GPU stack with TeaCache. There is no cache-dit variant: under CFG parallel it would
  split each rank's one branch into two states, and the backend refuses it;
- ``category_omni``: one point of the step-reduction line with one cache or guidance truncation;
- ``method_alone``: 40 steps, compilation and INT8, with one cache or ReAL pushed by its own threshold;
- ``attn_omni``: the 12-step point and ReAL with the cuDNN attention kernel.
"""
from __future__ import annotations

from ..toolkit.diagram import cyc, grid, rep
from ..toolkit.method import ConfigMethod, Variant, register
from .parts import (
    C2, C2U2, CACHE_DIT, COMPILE, CUDNN, FP8, INT8, REAL_L035, REAL_L050, TAYLORSEER, TEACACHE, cache_knobs, patch, steps,
)

COMPILED_40 = "compile:regional_dynamic"
COMPILED_20 = "combo_compile_steps:s20"
STACK = "combo_stack:s{steps}"  # compilation and CFG parallel on two GPUs
CURVE = "steps_omni_stack:s{steps}_c1_int8"  # one GPU, compilation and INT8
_GPUS = ("GPU 0: positive branch", "GPU 1: negative branch")


@register
class ComboCompileSteps(ConfigMethod):
    name = "combo_compile_steps"
    title = "20 steps x compilation"
    paper = "fewer steps, each compiled"
    axis = "model"
    factors = ("G", "N")
    backend = "vllm_omni"
    formula = r"t \propto N' \div G_{\text{compile}},\quad N' = 20"
    formula_notes = "the two factors multiply"
    diagram = grid(20, rep("F", 20), rep("F", 20))
    variants = (Variant("s20", patch(COMPILE, steps(20)), representative=True),)


@register
class ComboC3(ConfigMethod):
    name = "combo_c3"
    title = "20 steps x compilation x FP8"
    paper = "the 20-step stack with FP8 weights; needs a GPU with FP8 units"
    axis = "model"
    factors = ("G", "P", "N")
    backend = "vllm_omni"
    formula = r"t \propto N' \cdot P \div G_{\text{compile}},\quad N' = 20"
    formula_notes = "the three factors multiply"
    diagram = grid(20, rep("Q", 20), rep("Q", 20))
    variants = (Variant("default", patch(COMPILE, FP8, steps(20)), representative=True),)


@register
class ComboStack(ConfigMethod):
    name = "combo_stack"
    title = "Fewer steps x compilation x CFG parallel"
    paper = "10 to 20 steps, compiled, one guidance branch per GPU"
    axis = "runtime"
    factors = ("G", "N", "B")
    backend = "vllm_omni"
    formula = r"t \propto N' \div (G_{\text{compile}} \cdot G_{\text{2 GPU}})"
    formula_notes = "the three factors multiply"
    diagram = grid(20, rep("F", 20), rep("U", 20), labels=_GPUS, split=2)
    variants = tuple(Variant(f"s{n}", patch(COMPILE, C2, steps(n)), representative=n == 20) for n in (20, 16, 12, 10))


@register
class StepsOmniStack(ConfigMethod):
    name = "steps_omni_stack"
    title = "The step-reduction line with compilation and INT8 (vLLM-Omni)"
    paper = "6 to 40 uniform steps, regional compilation and INT8 on one GPU; 12 steps also on 2 and 4 GPUs"
    axis = "runtime"
    factors = ("G", "N", "B", "P")
    backend = "vllm_omni"
    formula = r"t \propto N' \cdot P \div (G_{\text{compile}} \cdot G_{\text{GPU}})"
    formula_notes = "only the step count changes along the line"
    diagram = grid(12, rep("Q", 12), rep("Q", 12), note="s12_c1_int8: one GPU, INT8.")
    variants = (Variant("s12_c1", steps(12), base=COMPILED_20),
                Variant("s12_c1_int8", patch(steps(12), INT8), base=COMPILED_20, representative=True),
                Variant("s12_c2_int8", patch(INT8), base=STACK.format(steps=12)),
                Variant("s12_c2u2", patch(C2U2), base=STACK.format(steps=12)),
                Variant("s12_c2u2_int8", patch(C2U2, INT8), base=STACK.format(steps=12)),
                *(Variant(f"s{n}_c1_int8", patch(steps(n), INT8), base=COMPILED_20) for n in (6, 8, 10, 14, 16, 20, 40)))


@register
class CacheOmniStack(ConfigMethod):
    name = "cache_omni_stack"
    title = "TeaCache x fewer steps x compilation x CFG parallel"
    paper = "the two-GPU stack at 12 or 16 steps with TeaCache"
    axis = "runtime"
    factors = ("G", "N", "B")  # TeaCache skips whole steps
    backend = "vllm_omni"
    formula = r"t \propto N'_{\text{TeaCache}} \div (G_{\text{compile}} \cdot G_{\text{2 GPU}})"
    formula_notes = "TeaCache skips whole steps of those that remain; each GPU keeps the state of its own branch"
    diagram = grid(12, cyc(12, "FFFF", "FRFRR"), cyc(12, "FFFF", "FRFRR"), labels=_GPUS, split=2, illustrative=True)
    variants = tuple(Variant(f"s{n}_c2_teacache", patch(TEACACHE), base=STACK.format(steps=n), representative=n == 12)
                     for n in (12, 16))


@register
class CategoryOmni(ConfigMethod):
    name = "category_omni"
    title = "Fewer steps x one other category x compilation x INT8 (one GPU)"
    paper = "14 to 20 steps with cache-dit, TeaCache, TaylorSeer or guidance truncation"
    axis = "runtime"
    factors = ("N", "B", "L", "P")
    backend = "vllm_omni"
    formula = r"t \propto N' \cdot c_{\text{cache}} \cdot P \div G_{\text{compile}}"
    formula_notes = "its same-speed control is a point of steps_omni_stack"
    diagram = grid(16, cyc(16, "QQQQ", "QRQRR"), cyc(16, "QQQQ", "QRQRR"), illustrative=True,
                   note="teacache_s16: 16 steps with TeaCache.")
    variants = (*(Variant(f"{name}_s{n}", patch(cache), base=CURVE.format(steps=n),
                          representative=(name, n) == ("teacache", 16))
                  for name, cache in (("cachedit", CACHE_DIT), ("teacache", TEACACHE), ("taylorseer", TAYLORSEER))
                  for n in (16, 20)),
                *(Variant(f"cfg_s{n}_first{n // 2}", {"guidance_omni": {"uncond_ranges": [[0, n // 2]]}},
                          base=CURVE.format(steps=n)) for n in (14, 16)))


_ALONE = {"teacache_t020": cache_knobs(TEACACHE, rel_l1_thresh=0.2),
          "teacache_t030": cache_knobs(TEACACHE, rel_l1_thresh=0.3),
          "teacache_t040": cache_knobs(TEACACHE, rel_l1_thresh=0.4),
          "cachedit_r024_c3": cache_knobs(CACHE_DIT, residual_diff_threshold=0.24, max_continuous_cached_steps=3),
          "cachedit_r036_c4": cache_knobs(CACHE_DIT, residual_diff_threshold=0.36, max_continuous_cached_steps=4),
          "taylorseer_r024_c3": cache_knobs(TAYLORSEER, residual_diff_threshold=0.24, max_continuous_cached_steps=3),
          "taylorseer_r036_c4": cache_knobs(TAYLORSEER, residual_diff_threshold=0.36, max_continuous_cached_steps=4),
          "real_l035": REAL_L035, "real_l050": REAL_L050}


@register
class MethodAlone(ConfigMethod):
    name = "method_alone"
    title = "One method pushed harder x compilation x INT8 (40 steps, one GPU)"
    paper = "TeaCache, cache-dit, TaylorSeer or ReAL with larger thresholds and no step reduction"
    axis = "runtime"
    factors = ("G", "N", "L", "P")
    backend = "vllm_omni"
    formula = r"t \propto c_{\text{method}}(\theta) \cdot N \cdot P \div G_{\text{compile}},\quad N = 40"
    formula_notes = "all the saving comes from the method's own threshold; a stack should beat the best of these"
    diagram = grid(40, cyc(40, "QQQQ", "QRQRR"), cyc(40, "QQQQ", "QRQRR"), illustrative=True)
    variants = tuple(Variant(name, patch(section, INT8), base=COMPILED_40, representative=name == "teacache_t020")
                     for name, section in _ALONE.items())


@register
class AttnOmni(ConfigMethod):
    name = "attn_omni"
    title = "cuDNN attention x 12 steps or ReAL x compilation x INT8 (one GPU)"
    paper = "steps_omni_stack:s12_c1_int8 and real_omni_stack:c1_int8 with only the attention kernel changed"
    axis = "runtime"
    factors = ("G", "N", "P")
    backend = "vllm_omni"
    formula = r"t \propto N' \cdot P \div (G_{\text{compile}} \cdot G_{\text{cuDNN}})"
    formula_notes = "the attention computes the same; only its implementation changes"
    diagram = grid(12, rep("Q", 12), rep("Q", 12))
    variants = (Variant("s12_c1_int8_cudnn", patch(CUDNN), base="steps_omni_stack:s12_c1_int8", representative=True),
                Variant("real_c1_int8_cudnn", patch(CUDNN), base="real_omni_stack:c1_int8"))
