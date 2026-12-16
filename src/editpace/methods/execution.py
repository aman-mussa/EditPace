"""How the same computation is executed on Qwen-Image-Edit-2511 (vLLM-Omni): compilation, 8-bit weights, the attention
kernel and several GPUs. These are the execution base, not a category."""
from __future__ import annotations

from ..toolkit.diagram import grid, rep
from ..toolkit.method import ConfigMethod, Variant, register
from .parts import C2, C2U2, COMPILE, CUDNN, FP8, INT8, patch

_GPUS = ("GPU 0: positive branch", "GPU 1: negative branch")


@register
class Compile(ConfigMethod):
    name = "compile"
    title = "torch.compile"
    paper = "regional or full compilation of the transformer, dynamic or static shapes"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"t_{\text{step}} \approx \textstyle\sum_{\text{kernel}} t_{\text{kernel}} + n_{\text{launch}}\,t_{\text{launch}}"
    formula_notes = "fuses small kernels and launches fewer of them; the computation is unchanged"
    diagram = grid(40, rep("F", 40), rep("F", 40))
    variants = (Variant("regional_dynamic", patch(COMPILE), representative=True),
                Variant("regional_static", patch(COMPILE, {"backend_kwargs": {"diffusion_compile_dynamic": False}})),
                Variant("full_static", patch(COMPILE, {"backend_kwargs": {"diffusion_compile_dynamic": False,
                                                                          "diffusion_compile_granularity": "full"}})))


@register
class Int8(ConfigMethod):
    name = "int8"
    title = "INT8 weights"
    paper = "dynamic INT8 quantization of the transformer's linear layers"
    axis = "runtime"
    factors = ("P",)
    backend = "vllm_omni"
    formula = r"W \approx s\,\mathrm{round}(W / s)"
    formula_notes = "8-bit weights, activations quantized at run time"
    diagram = grid(40, rep("Q", 40), rep("Q", 40))
    variants = (Variant("default", patch(INT8), representative=True),)


@register
class Fp8(ConfigMethod):
    name = "fp8"
    title = "FP8 weights"
    paper = "dynamic FP8 quantization; needs a GPU with FP8 units"
    axis = "runtime"
    factors = ("P",)
    backend = "vllm_omni"
    formula = r"W \approx \mathrm{fp8}(W)"
    formula_notes = "8-bit floating-point weights, activations quantized at run time"
    diagram = grid(40, rep("Q", 40), rep("Q", 40))
    variants = (Variant("dynamic", patch(FP8), representative=True),)


@register
class Attention(ConfigMethod):
    name = "attention"
    title = "Attention kernel"
    paper = "cuDNN, FlashAttention, FlashInfer or SageAttention instead of PyTorch's"
    axis = "runtime"
    factors = ("G",)
    backend = "vllm_omni"
    formula = r"\mathrm{softmax}(QK^{\top}/\sqrt{d})\,V"
    formula_notes = "the same attention, another implementation"
    diagram = grid(40, rep("F", 40), rep("F", 40))
    variants = (Variant("cudnn", patch(CUDNN), representative=True),
                *(Variant(name, {"backend_kwargs": {"diffusion_attention_backend": kernel}})
                  for name, kernel in (("flash_attn", "FLASH_ATTN"), ("flash_attn_2_hub", "FLASH_ATTN_HUB"),
                                       ("flash_attn_3_hub", "FLASH_ATTN_3_HUB"), ("flashinfer", "FLASHINFER_ATTN"),
                                       ("sage", "SAGE_ATTN"), ("sage3", "SAGE_ATTN_3"))))


@register
class CfgParallel(ConfigMethod):
    name = "cfg_parallel"
    title = "CFG parallel: one guidance branch per GPU"
    paper = "the two guidance branches of a step on two GPUs"
    axis = "runtime"
    factors = ("B",)
    backend = "vllm_omni"
    formula = r"t_{\text{step}} = \max(t_c, t_u) + t_{\text{sync}}"
    formula_notes = "the branches meet once per step"
    diagram = grid(40, rep("F", 40), rep("U", 40), labels=_GPUS, split=2)
    variants = (Variant("default", patch(C2), representative=True),)


@register
class Ulysses(ConfigMethod):
    name = "ulysses"
    title = "Ulysses: one forward split over the tokens"
    paper = "DeepSpeed Ulysses sequence parallelism"
    arxiv = "2309.14509"
    axis = "runtime"
    factors = ("T",)
    backend = "vllm_omni"
    formula = r"T \to T / G"
    formula_notes = "each GPU holds a share of the tokens; attention exchanges them between heads"
    diagram = grid(40, rep("U", 40), rep("U", 40), split=4)
    variants = (Variant("u4", {"backend_kwargs": {"num_gpus": 4, "parallel_config": {"ulysses_degree": 4}}},
                        representative=True),
                Variant("u2", {"backend_kwargs": {"num_gpus": 2, "parallel_config": {"ulysses_degree": 2}}}))


@register
class CfgParallelUlysses(ConfigMethod):
    name = "cfg_parallel_ulysses"
    title = "CFG parallel with Ulysses"
    paper = "each guidance branch on its own group of GPUs, its tokens split within the group"
    axis = "runtime"
    factors = ("B", "T")
    backend = "vllm_omni"
    formula = r"t_{\text{step}} \approx t(T / G_u),\quad G = 2\,G_u"
    formula_notes = "the two kinds of parallelism multiply"
    diagram = grid(40, rep("U", 40), rep("U", 40), labels=_GPUS, split=4)
    variants = (Variant("c2u2", patch(C2U2), representative=True),
                Variant("c2u4", {"backend_kwargs": {"num_gpus": 8, "parallel_config": {"cfg_parallel_size": 2,
                                                                                       "ulysses_degree": 4}}}))
