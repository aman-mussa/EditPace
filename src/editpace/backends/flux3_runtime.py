"""Execution-level hooks of the FLUX.3 backend: they change how the transformer runs, never what it computes.

The keys follow the model-level hooks of ``flux3_hooks`` (``EXECUTION_KEYS``, in setup order); they combine with each
other and with step reduction, not with a model-level hook. One ``RuntimeContext`` per config holds the transformer
copies, so the cache wraps and the compiler compiles the second copy as well.

* ``f3_branch_parallel`` (``{"devices": 2}``, with ``backend_kwargs.num_gpus = 2``): the conditional branch runs on the
  pipeline's transformer (GPU 0), the negative branch on an identical copy on GPU 1, at the same time. The FLUX.3 loop
  calls the transformer once per guidance batch, conditional first; every ``Flux3LoopDenoiser`` of the pipeline's
  block tree is replaced by a subclass whose step is diffusers' own with two changes. First, before the first forward
  of a step it queues the copies of the negative batch's inputs to GPU 1 (the latents and the timestep every step, the
  static inputs once per sample): a copy runs on the source GPU's stream, so queued after the conditional forward it
  would wait for it. Second, the negative forward is issued from a worker thread while the main thread issues the
  conditional one: an eager forward has more kernels than the CUDA launch queue holds, so one host thread blocks in
  the conditional forward until GPU 0 is well into it and GPU 1 starts late (measured: 317 ms of the 330 ms forward;
  1.62x instead of ~2x at 50 steps). Its prediction is copied back for the guider after both are queued. Same
  kernels, same weights, same inputs: the result equals the one-GPU loop bit for bit. With this hook each transformer
  copy serves one branch, so the cache below takes its branch from the copy rather than from the guider (whose state
  the worker thread must not read).
* ``f3_mode_cache`` (``{"modes": ["text", "reference"]}``): the per-mode blocks of the text and of the reference image
  attend only within their mode and are modulated with timestep 0 (not a flow-map model), so their outputs are the
  same at every step. Each block of those chains is wrapped: the first call of a branch computes and stores the output
  (per branch: the negative prompt is another text); later calls return it. Every later call also compares its inputs
  with the stored ones on the GPU (no host sync) and the sample fails if any differed, so the cache can only be
  bit-identical or an error. The target image's per-mode blocks and the joint blocks run as before.
* ``torch_compile`` (``compile_hook`` settings): regional compilation of every transformer copy, after the cache
  wrapped its blocks (the wrapped blocks themselves are compiled, the wrapper stays eager).
"""
from __future__ import annotations

import copy
import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from . import compile_hook, sections
from .hooks import FLUX3, DiffusersHook
from .sections import Tag, settings_fields

EXECUTION_KEYS = ("f3_branch_parallel", "f3_mode_cache", "torch_compile")
MODES = ("text", "reference")  # cacheable per-mode chains; the target image is modulated by the timestep
DYNAMIC_INPUTS = frozenset({"hidden_states", "timestep"})  # new tensors every step; everything else is per sample
UNCOND = "pred_uncond"  # ClassifierFreeGuidance's identifier of the negative batch


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class RuntimeContext:
    """What the execution hooks of one config share: the transformer copies besides the pipeline's own, and the
    branch each copy serves when the branches are split across them."""

    def __init__(self) -> None:
        self.replicas: list[Any] = []
        self.branch_of: dict[int, str] = {}  # id(transformer) -> "cond" / "uncond"

    def transformers(self, pipeline: Any) -> list[Any]:
        return [pipeline.transformer, *self.replicas]


# ------------------------------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class BranchParallelSettings:
    devices: int

    @classmethod
    def from_config(cls, raw: Any) -> "BranchParallelSettings":
        if not isinstance(raw, dict):
            raise ValueError("f3_branch_parallel must be an object")
        unknown = sorted(set(raw) - {"devices"})
        if unknown:
            raise ValueError(f"Unsupported f3_branch_parallel keys: {unknown}")
        if not _is_int(raw.get("devices")) or raw["devices"] != 2:
            raise ValueError("f3_branch_parallel.devices must be 2 (one GPU per guidance branch)")
        return cls(devices=2)


@dataclass(frozen=True)
class ModeCacheSettings:
    modes: tuple[str, ...]

    @classmethod
    def from_config(cls, raw: Any) -> "ModeCacheSettings":
        if not isinstance(raw, dict):
            raise ValueError("f3_mode_cache must be an object")
        unknown = sorted(set(raw) - {"modes"})
        if unknown:
            raise ValueError(f"Unsupported f3_mode_cache keys: {unknown}")
        modes = raw.get("modes")
        if not isinstance(modes, list) or not modes:
            raise ValueError(f"f3_mode_cache.modes must be a non-empty list of {MODES}")
        wrong = [mode for mode in modes if mode not in MODES]
        if wrong:
            raise ValueError(f"f3_mode_cache cannot cache {wrong}: only {MODES} are the same at every step "
                             "(the target image is modulated by the timestep)")
        if len(set(modes)) != len(modes):
            raise ValueError("f3_mode_cache.modes names a mode twice")
        return cls(modes=tuple(mode for mode in MODES if mode in modes))

    def to_dict(self) -> dict[str, Any]:
        return {"modes": list(self.modes)}


def check_gpu_count(config: dict[str, Any]) -> None:
    """Two GPUs exactly when the negative branch has its own: the toolkit schedules ``backend_kwargs.num_gpus``."""
    gpus = config.get("backend_kwargs", {}).get("num_gpus", 1)
    if ("f3_branch_parallel" in config) != (gpus == 2):
        raise ValueError("f3_branch_parallel needs backend_kwargs.num_gpus = 2, and num_gpus = 2 needs "
                         f"f3_branch_parallel (received num_gpus = {gpus!r})")


# ------------------------------------------------------------------------------------------------ f3_branch_parallel
def replace_blocks(root: Any, cls: type, make: Any) -> int:
    """Replace every block of exactly ``cls`` in a modular block tree by ``make(block)``; returns how many."""
    replaced, stack, seen = 0, [root], set()
    while stack:
        block = stack.pop()
        if id(block) in seen:
            continue
        seen.add(id(block))
        children = getattr(block, "sub_blocks", None) or {}
        for name, child in list(children.items()):
            if type(child) is cls:
                children[name] = make(child)
                replaced += 1
            else:
                stack.append(child)
    return replaced


@lru_cache(maxsize=None)
def _parallel_denoiser_class() -> type:
    import torch
    from diffusers.modular_pipelines.flux3.denoise import Flux3LoopDenoiser

    class BranchParallelLoopDenoiser(Flux3LoopDenoiser):
        """``Flux3LoopDenoiser`` with the negative batch on the replica: its inputs are queued to the second device
        before the step's first forward, its prediction copied back after both forwards are queued."""

        parallel: "BranchParallelHook"

        @torch.no_grad()
        def __call__(self, components, block_state, i, t):
            parallel = self.parallel
            # --- diffusers 0.43 Flux3LoopDenoiser.__call__, unchanged up to the guider's batches
            denoiser_input_fields = dict(block_state.denoiser_input_fields)
            guider_inputs = {
                "encoder_hidden_states": (
                    denoiser_input_fields.pop("prompt_embeds", None),
                    denoiser_input_fields.pop("negative_prompt_embeds", None),
                ),
                "txt_ids": (
                    denoiser_input_fields.pop("txt_ids", None),
                    denoiser_input_fields.pop("negative_txt_ids", None),
                ),
            }
            transformer_args = set(inspect.signature(components.transformer.forward).parameters.keys())
            transformer_kwargs = {}
            for field_name in list(denoiser_input_fields):
                if field_name in transformer_args:
                    transformer_kwargs[field_name] = denoiser_input_fields.pop(field_name)
            latents = block_state.latents.to(components.transformer.dtype)
            timestep = (t / 1000).expand(latents.shape[0]).to(latents.dtype)
            components.guider.set_state(step=i, num_inference_steps=block_state.num_inference_steps, timestep=t)
            guider_state = components.guider.prepare_inputs(guider_inputs)
            # --- the changes: every copy to the replica first; the negative forward issued from the worker thread
            calls = []
            for batch in guider_state:
                kwargs = {"hidden_states": latents, "timestep": timestep, "return_dict": False, **transformer_kwargs,
                          **{name: getattr(batch, name) for name in guider_inputs}}
                remote = getattr(batch, components.guider._identifier_key) == UNCOND
                calls.append((batch, parallel.to_remote(kwargs) if remote else kwargs, remote))
            pending = [(batch, parallel.submit(kwargs)) for batch, kwargs, remote in calls if remote]
            for batch, kwargs, remote in calls:  # the guider's bookkeeping in its own order, as diffusers does it
                components.guider.prepare_models(components.transformer)
                if components.guider.is_conditional == remote:
                    raise RuntimeError("f3_branch_parallel: the guider's batch order is not conditional, negative")
                if not remote:
                    batch.noise_pred = components.transformer(**kwargs)[0]
                components.guider.cleanup_models(components.transformer)
            for batch, future in pending:
                batch.noise_pred = future.result().to(parallel.local_device)  # queued after the negative forward
                parallel.remote_forwards += 1
            block_state.noise_pred = components.guider(guider_state)[0]
            return components, block_state

    return BranchParallelLoopDenoiser


class BranchParallelHook(DiffusersHook):
    key = "f3_branch_parallel"
    models = FLUX3
    fields = settings_fields(BranchParallelSettings)
    tags = ()  # the base tag parallel comes from backend_kwargs.num_gpus (taxonomy)
    REMOTE_DEVICE = "cuda:1"  # the second visible GPU (tests put the copy on the CPU)

    def __init__(self, config: dict[str, Any], context: RuntimeContext) -> None:
        super().__init__(config)
        self.settings = BranchParallelSettings.from_config(config[self.key])
        if not config["sampling_params"].get("guidance_scale", 1.0) > 1:
            raise ValueError("f3_branch_parallel needs a guidance branch (guidance_scale > 1)")
        check_gpu_count(config)
        self.context = context
        self.replica: Any = None
        self.local_device: Any = None
        self.replaced = 0
        self.remote_forwards = 0
        self._static: dict[int, tuple[Any, Any]] = {}
        self._worker: Any = None

    def setup(self, pipeline: Any) -> None:
        from diffusers.modular_pipelines.flux3.denoise import Flux3LoopDenoiser

        transformer = pipeline.transformer
        if transformer._forward_pre_hooks or transformer._forward_hooks:
            raise RuntimeError("f3_branch_parallel must copy the transformer before any hook is registered on it")
        self.local_device = transformer.device
        self.replica = copy.deepcopy(transformer).to(self.REMOTE_DEVICE)  # the copy is made on GPU 0, then moved
        if self._remote_is_cuda():
            import torch

            torch.cuda.empty_cache()  # return GPU 0's share of the copy, so GPU 0 reserves no more than before
        self.context.replicas.append(self.replica)
        self.context.branch_of.update({id(transformer): "cond", id(self.replica): "uncond"})
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="f3-negative-branch")
        cls = _parallel_denoiser_class()

        def make(original: Any) -> Any:
            block = cls(guidance_scale=original.guidance_scale)
            block.parallel = self
            return block

        self.replaced = replace_blocks(pipeline._blocks, Flux3LoopDenoiser, make)
        if not self.replaced:
            raise RuntimeError("f3_branch_parallel: the pipeline has no Flux3LoopDenoiser to replace")

    def __deepcopy__(self, memo: dict) -> "BranchParallelHook":
        # ``ModularPipeline.blocks`` deep-copies the block tree on every read, and the replaced denoiser refers to this
        # hook: share it, never copy the replica (a second transformer on the GPU) or the worker thread
        return self

    def _move(self, name: str, value: Any) -> Any:
        return value.to(self.REMOTE_DEVICE)

    def _forward(self, kwargs: dict[str, Any]) -> Any:
        import torch

        with torch.no_grad():  # grad mode is per thread
            return self.replica(**kwargs)[0]

    def submit(self, kwargs: dict[str, Any]) -> Any:
        """The negative forward, issued from the worker thread; ``result()`` is its (still queued) prediction."""
        return self._worker.submit(self._forward, kwargs)

    def to_remote(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The negative batch's inputs on the replica's device; per-sample inputs are copied once."""
        import torch

        moved = {}
        for name, value in kwargs.items():
            if not isinstance(value, torch.Tensor):
                moved[name] = value
            elif name in DYNAMIC_INPUTS:
                moved[name] = self._move(name, value)
            else:
                cached = self._static.get(id(value))
                if cached is None or cached[0] is not value:
                    cached = (value, self._move(name, value))  # keeps the source alive, so its id stays unique
                    self._static[id(value)] = cached
                moved[name] = cached[1]
        return moved

    def extra_transformers(self) -> list[Any]:
        return [self.replica]

    def _remote_is_cuda(self) -> bool:
        return str(self.REMOTE_DEVICE).startswith("cuda")

    def reset(self) -> None:
        self._static = {}
        self.remote_forwards = 0
        if self._remote_is_cuda():
            import torch

            torch.cuda.reset_peak_memory_stats(self.REMOTE_DEVICE)

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        metrics = {"remote_forwards": self.remote_forwards, "remote_device": str(self.REMOTE_DEVICE)}
        if self._remote_is_cuda():
            import torch

            metrics["remote_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.REMOTE_DEVICE)
            metrics["remote_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.REMOTE_DEVICE)
        return {self.key: metrics}

    def describe(self) -> Any:
        return {"devices": self.settings.devices, "remote_device": str(self.REMOTE_DEVICE),
                "replaced_denoisers": self.replaced}


# ------------------------------------------------------------------------------------------------ f3_mode_cache
def _tensors(value: Any) -> list[Any]:
    return [item for part in value for item in _tensors(part)] if isinstance(value, (tuple, list)) else [value]


class ModeBlockCache:
    """Outputs of the cached per-mode blocks of one transformer copy, per (branch, mode, block index). The branch of
    a call comes from the guider, or is fixed when the copy serves one branch only (branches split across GPUs)."""

    def __init__(self, guider_owner: Any, fixed_branch: str | None = None) -> None:
        self.guider_owner = guider_owner
        self.fixed_branch = fixed_branch
        self.branch = fixed_branch or "cond"
        self.reset()

    def reset(self) -> None:
        self.entries: dict[tuple[str, str, int], tuple[tuple[Any, ...], Any]] = {}
        self.changed: Any = None  # a 0-d bool tensor on the device, or None before any comparison
        self.computed: dict[str, dict[str, int]] = {}
        self.reused: dict[str, dict[str, int]] = {}

    def enter(self, module: Any, args: Any) -> None:
        """Forward pre-hook of the transformer: the guider prepared the branch of this call just before."""
        if self.fixed_branch is None:
            self.branch = "cond" if self.guider_owner.guider.is_conditional else "uncond"

    def output(self, branch: str, mode: str, index: int) -> Any:
        return self.entries[(branch, mode, index)][1]

    def call(self, block: Any, mode: str, index: int, args: tuple[Any, ...]) -> Any:
        import torch

        key = (self.branch, mode, index)
        entry = self.entries.get(key)
        if entry is None:
            output = block(*args)
            self.entries[key] = (args, output)
            counts = self.computed.setdefault(self.branch, {})
            counts[mode] = counts.get(mode, 0) + 1
            return output
        stored, output = entry
        for new, old in zip(_tensors(args), _tensors(stored)):
            if new is old:
                continue
            if new.shape != old.shape or new.dtype != old.dtype or new.device != old.device:
                raise RuntimeError(f"f3_mode_cache: the {mode} block {index} got inputs of another shape after step 0")
            differs = torch.ne(new, old).any()
            self.changed = differs if self.changed is None else self.changed | differs
        counts = self.reused.setdefault(self.branch, {})
        counts[mode] = counts.get(mode, 0) + 1
        return output


@lru_cache(maxsize=None)
def _cached_block_class() -> type:
    import torch

    class CachedModeBlock(torch.nn.Module):
        """A per-mode block whose output is computed once per branch and sample (the block stays compilable)."""

        def __init__(self, block: Any, cache: ModeBlockCache, mode: str, index: int) -> None:
            super().__init__()
            self.block = block
            self._cache, self._mode, self._index = cache, mode, index

        def forward(self, hidden_states, temb_mod, image_rotary_emb):
            return self._cache.call(self.block, self._mode, self._index, (hidden_states, temb_mod, image_rotary_emb))

    return CachedModeBlock


def _chains(transformer: Any) -> dict[str, Any]:
    return {"text": transformer.txt_mode_blocks, "reference": transformer.mode_blocks["image_cond"]}


class ModeCacheHook(DiffusersHook):
    key = "f3_mode_cache"
    models = FLUX3
    fields = settings_fields(ModeCacheSettings)
    tags = (Tag("mode_cache", "f3_mode_cache (FLUX.3 execution-level, bit-identical per-mode block cache)"),)

    def __init__(self, config: dict[str, Any], context: RuntimeContext) -> None:
        super().__init__(config)
        self.settings = ModeCacheSettings.from_config(config[self.key])
        self.context = context
        self.caches: list[ModeBlockCache] = []
        self._blocks: dict[str, int] = {}

    def setup(self, pipeline: Any) -> None:
        cls = _cached_block_class()
        for transformer in self.context.transformers(pipeline):
            if transformer.config.flow_map:
                raise ValueError("f3_mode_cache: in a flow-map transformer the text and reference modulation also "
                                 "embeds the target timestep, so their blocks change from step to step")
            cache = ModeBlockCache(pipeline, self.context.branch_of.get(id(transformer)))
            chains = _chains(transformer)
            for mode in self.settings.modes:
                blocks = chains[mode]
                for index in range(len(blocks)):
                    if type(blocks[index]).__name__ != "Flux3ModeTransformerBlock":
                        raise RuntimeError(f"f3_mode_cache: {mode} block {index} is {type(blocks[index]).__name__}")
                    blocks[index] = cls(blocks[index], cache, mode, index)
                self._blocks[mode] = len(blocks)
            transformer.register_forward_pre_hook(cache.enter)
            self.caches.append(cache)

    def reset(self) -> None:
        for cache in self.caches:
            cache.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        computed: dict[str, dict[str, int]] = {}
        reused: dict[str, dict[str, int]] = {}
        for cache in self.caches:
            if cache.changed is not None and bool(cache.changed):
                raise RuntimeError("f3_mode_cache: an input of a cached per-mode block changed after step 0")
            for total, part in ((computed, cache.computed), (reused, cache.reused)):
                for branch, counts in part.items():
                    for mode, count in counts.items():
                        total.setdefault(branch, {})
                        total[branch][mode] = total[branch].get(mode, 0) + count
        for branch, counts in computed.items():  # each cached block computed exactly once per branch
            if counts != {mode: self._blocks[mode] for mode in self.settings.modes}:
                raise RuntimeError(f"f3_mode_cache: the {branch} branch computed {counts}, expected each block once")
        return {self.key: {"computed": computed, "reused": reused, "inputs_unchanged": True}}

    def describe(self) -> Any:
        return {**self.settings.to_dict(), "blocks": dict(self._blocks), "copies": len(self.caches)}


# ------------------------------------------------------------------------------------------------ torch_compile
class Flux3CompileHook(compile_hook.CompileHook):
    """The shared compile hook's settings and per-sample accounting, applied to every transformer copy."""

    models = FLUX3  # fields and tags: the shared hook's

    def __init__(self, config: dict[str, Any], context: RuntimeContext) -> None:
        super().__init__(config)
        self.context = context
        self._compiled = 0

    def modules(self, pipeline: Any) -> list[Any]:
        modules = self.context.transformers(pipeline)
        self._compiled = len(modules)
        return modules

    def describe(self) -> Any:
        return {**self.config[self.key], "compiled_transformers": self._compiled, "cache_dir": self.cache_dir}


HOOKS: dict[str, type[DiffusersHook]] = {cls.key: cls for cls in (BranchParallelHook, ModeCacheHook, Flux3CompileHook)}
assert tuple(HOOKS) == EXECUTION_KEYS
for _hook in HOOKS.values():  # models, fields, tags: what preflight and taxonomy read (register_hook checks the same)
    sections.check_declaration(_hook, sections.FLUX3)
