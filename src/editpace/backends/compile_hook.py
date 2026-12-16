"""Regional ``torch.compile`` for the Diffusers backends: every repeated transformer block is compiled once.

``ModelMixin.compile_repeated_blocks`` compiles the classes listed in the model's ``_repeated_blocks``. The
computation is unchanged; only its execution is. With ``dynamic: true`` each block class compiles one graph with
symbolic sequence lengths (per mode of the block: Qwen-Image-2.1's step-0 prefill and its cached steps are two), so the
first (warm-up) sample compiles everything and later samples of any image size or prompt length reuse it. Compile
time must stay out of the timed samples: every sample therefore records how many graphs it compiled
(``graphs_compiled``, 0 for a sample that ran compiled code only), and a frame that hits dynamo's recompile limit
fails instead of silently falling back to eager. Duck shaping is off: with it, a sequence length equal to the hidden
size on the warm-up sample would be pinned to that value and every later sample would recompile. Inductor keeps its
compiled kernels in ``TORCHINDUCTOR_CACHE_DIR``, or in torch's own default folder when that is unset.

The hook does not depend on the model: it compiles what the transformer lists in ``_repeated_blocks``
(QwenImageTransformerBlock for 2511 in diffusers 0.38, QwenImage21TransformerBlock for 2.1 in 0.43), after the hooks
that wrap blocks, and both Diffusers backends call its ``reset`` and ``sample_metrics`` for every sample. FLUX.3
compiles every transformer copy with its own subclass (flux3_runtime.Flux3CompileHook).
"""
from __future__ import annotations

import os
from typing import Any

from .hooks import BOTH, DiffusersHook, register_hook
from .sections import Tag

SETTINGS = frozenset({"mode", "fullgraph", "dynamic"})
CACHE_ENV = "TORCHINDUCTOR_CACHE_DIR"


def compile_kwargs(setting: Any) -> dict[str, bool]:
    """``compile_repeated_blocks`` arguments of a ``torch_compile`` setting; unknown settings are refused."""
    if not isinstance(setting, dict):
        raise ValueError("torch_compile must be an object")
    unknown = sorted(set(setting) - SETTINGS)
    if unknown:
        raise ValueError(f"Unsupported torch_compile settings: {unknown}")
    if setting.get("mode") != "regional":
        raise ValueError(f"torch_compile mode must be 'regional', received {setting.get('mode')!r}")
    return {"fullgraph": bool(setting["fullgraph"]), "dynamic": bool(setting["dynamic"])}


def prepare_compiler() -> str | None:
    """Recompile-limit hits become errors; no duck shaping, so a sequence length that happens to equal the hidden size
    (3072 tokens) keeps its own symbol instead of being pinned by the weights to 3072, which would recompile every
    later sample. Returns inductor's cache directory (None: torch's default)."""
    import torch._dynamo

    if hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):  # torch >= 2.6
        torch._dynamo.config.fail_on_recompile_limit_hit = True
    try:
        import torch.fx.experimental._config as fx_config
    except ImportError:  # older torch
        pass
    else:
        fx_config.use_duck_shape = False
    return os.environ.get(CACHE_ENV)


def graphs_compiled_so_far() -> int:
    """Graphs dynamo has compiled in this process (``counters['stats']['unique_graphs']``)."""
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


@register_hook
class CompileHook(DiffusersHook):
    key = "torch_compile"
    models = BOTH  # see the module docstring; FLUX.3: flux3_runtime.Flux3CompileHook
    fields = SETTINGS
    tags = (Tag("compile", "torch_compile (regional torch.compile)"),)
    stage = "install"
    order = 900  # after the controllers that wrap blocks, so they are compiled with them

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._kwargs = compile_kwargs(config[self.key])
        self._graphs_before: int | None = None
        self.cache_dir: str | None = None

    def modules(self, pipeline: Any) -> list[Any]:
        """The transformers to compile."""
        return [pipeline.transformer]

    def setup(self, pipeline: Any) -> None:
        self.cache_dir = prepare_compiler()
        for module in self.modules(pipeline):
            module.compile_repeated_blocks(**self._kwargs)

    def reset(self) -> None:
        self._graphs_before = graphs_compiled_so_far()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        compiled = graphs_compiled_so_far() - (self._graphs_before or 0)
        return {self.key: {"graphs_compiled": compiled}}
