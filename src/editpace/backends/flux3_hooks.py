"""Acceleration hooks of the FLUX.3 backend (``diffusers_flux3``): an ODE solver, FirstBlockCache and a guidance schedule.

Each hook owns one top-level config key (``HOOK_KEYS``). The FLUX.3 backend accepts a fixed list of config keys, so
these hooks live in their own registry rather than in ``backends/hooks.py``, which the 2511 and 2.1 backends read
(and whose keys they record in every run's metadata). No two of these model-level hooks (``MODEL_KEYS``) combine: each
was tested alone. The execution-level hooks (``flux3_runtime``: one GPU per guidance branch, the per-mode block cache,
regional compilation) follow them in ``HOOK_KEYS``; they combine with each other and with step reduction only.

What the hooks rely on is the FLUX.3 modular pipeline's denoising loop (diffusers 0.43,
``modular_pipelines/flux3/denoise.py``). At step ``i`` it calls ``guider.set_state(step=i, ...)``; the guider returns
one input batch per branch, the conditional one first and the negative (empty prompt) one only while guidance is on;
before each transformer call it runs ``guider.prepare_models``, so ``guider.is_conditional`` names the branch of the
call; ``guider(...)`` combines the predictions and ``scheduler.step`` updates the latents. The timesteps come from
``scheduler.set_timesteps(sigmas=linspace(1, 1/N, N))`` with the scheduler's fixed shift (6.93).

* ``flow_solver`` (``{"name": "unipc" | "euler"}``): replaces the scheduler. The solvers are the ones of the 2.1
  port (``qwen21_solvers``): they take their grid from FLUX.3's own Euler scheduler, so the transformer sees exactly
  the timesteps of plain N-step sampling, and only the update rule changes. ``unipc`` is UniPC-bh2 of order 2
  (diffusers ``UniPCMultistepScheduler``, flow prediction, first-order last step), one evaluation per interval, its
  own arithmetic in float32 with sigma_0 = 1 - 1e-6; ``euler`` runs Euler's own update on the grid built the same way
  (identity check of the hook path: equals plain N-step sampling bit for bit). Every sample records the grid and the
  evaluated timesteps and compares them with plain N-step sampling from the pipeline's original scheduler config.
* ``f3_cache`` (``{"kind": "first_block", "threshold": t}``): diffusers' FirstBlockCache. FLUX.3 runs 5 per-mode
  blocks for each of the text, the image and the reference image (each mode attends only to itself), then 28 joint
  blocks over all tokens; diffusers' block discovery hooks the joint blocks (``single_transformer_blocks``), so the
  first joint block decides and the other 27 are skipped while its residual changed by at most ``t`` (mean absolute
  difference over the mean absolute value, against the last step that ran in full). The per-mode blocks always run.
  Flux3Transformer2DModel has no ``cache_context``, so the hook sets the context itself before every call, from the
  guider: the conditional and the negative branch each keep their own state (one state shared by both would compare
  and reuse residuals across branches).
* ``guidance_schedule`` (``{"guided_ranges": [[start, end), ...]}``): the negative branch runs only on the steps of the
  ranges (guidance interval / truncation). The pipeline's ``ClassifierFreeGuidance`` is replaced by a subclass with
  the same config whose ``_is_cfg_enabled`` is also limited to the ranges; outside them the guider prepares only the
  conditional batch and returns the conditional prediction, exactly as diffusers' own ``start`` / ``stop`` do.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from . import flux3_runtime, qwen21_solvers, sections
from .hooks import FLUX3, DiffusersHook
from .sections import Tag, is_number, partial, settings_fields

MODEL_KEYS = ("flow_solver", "f3_cache", "guidance_schedule")
HOOK_KEYS = MODEL_KEYS + flux3_runtime.EXECUTION_KEYS  # execution hooks last, in their setup order
SOLVERS = ("euler", "unipc")
GRID_TOLERANCE = 1e-6  # the reference and the recomputed grid both come from float32 numpy on the CPU
BRANCHES = ("cond", "uncond")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ------------------------------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class SolverSettings:
    name: str

    @classmethod
    def from_config(cls, raw: Any) -> "SolverSettings":
        if not isinstance(raw, dict):
            raise ValueError("flow_solver must be an object")
        unknown = sorted(set(raw) - {"name"})
        if unknown:
            raise ValueError(f"Unsupported flow_solver keys: {unknown}")
        if "name" not in raw:
            raise ValueError(f"flow_solver needs a name, one of {SOLVERS}")
        if raw["name"] not in SOLVERS:
            raise ValueError(f"FLUX.3 flow_solver {raw['name']!r} is not supported; choose from {SOLVERS}")
        return cls(name=raw["name"])


@dataclass(frozen=True)
class CacheSettings:
    kind: str
    threshold: float

    @classmethod
    def from_config(cls, raw: Any) -> "CacheSettings":
        if not isinstance(raw, dict) or raw.get("kind") != "first_block":
            raise ValueError("f3_cache.kind must be 'first_block'")
        unknown = sorted(set(raw) - {"kind", "threshold"})
        if unknown:
            raise ValueError(f"Unsupported f3_cache keys: {unknown}")
        threshold = raw.get("threshold")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or threshold < 0:
            raise ValueError("f3_cache.threshold must be a number >= 0")
        return cls(kind="first_block", threshold=float(threshold))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "threshold": self.threshold}


@dataclass(frozen=True)
class GuidanceSchedule:
    guided_ranges: tuple[tuple[int, int], ...]

    @classmethod
    def from_config(cls, raw: Any, steps: int) -> "GuidanceSchedule":
        if not isinstance(raw, dict):
            raise ValueError("guidance_schedule must be an object")
        unknown = sorted(set(raw) - {"guided_ranges"})
        if unknown:
            raise ValueError(f"Unsupported guidance_schedule keys: {unknown}")
        value = raw.get("guided_ranges")
        if not isinstance(value, list) or not value:
            raise ValueError("guidance_schedule.guided_ranges must be a non-empty list of [start, end) step ranges")
        ranges = []
        for item in value:
            if not (isinstance(item, list) and len(item) == 2 and all(_is_int(x) for x in item)):
                raise ValueError(f"guided_ranges entries must be [start, end] integer pairs, received {item!r}")
            start, end = item
            if not 0 <= start < end <= steps:
                raise ValueError(f"guided_ranges range {item} must satisfy 0 <= start < end <= {steps}")
            ranges.append((start, end))
        ranges.sort()
        for (_, previous_end), (start, _) in zip(ranges, ranges[1:]):
            if start < previous_end:
                raise ValueError("guided_ranges overlap")
        return cls(tuple(ranges))

    def guided(self, step: int) -> bool:
        return any(start <= step < end for start, end in self.guided_ranges)

    def guided_steps(self) -> list[int]:
        return [step for start, end in self.guided_ranges for step in range(start, end)]

    def to_dict(self) -> dict[str, Any]:
        return {"guided_ranges": [list(r) for r in self.guided_ranges]}


# ------------------------------------------------------------------------------------------------ flow_solver
def plain_grid(config: dict[str, Any], steps: int) -> dict[str, list[float]]:
    """Sigmas and timesteps of plain N-step sampling, as ``Flux3SetTimestepsStep`` sets them on the CPU."""
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler

    euler = FlowMatchEulerDiscreteScheduler.from_config(config)
    euler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device="cpu")
    return {"sigmas": [float(v) for v in euler.sigmas], "timesteps": [float(v) for v in euler.timesteps]}


def grid_matches(recorded: dict[str, Any], expected: dict[str, list[float]]) -> bool:
    """Same sigmas and timesteps (timesteps are 1000 sigma), up to float32 rounding; FLUX.3 passes no mu."""
    if recorded.get("mu") is not None:
        return False
    for key, scale in (("sigmas", 1.0), ("timesteps", 1000.0)):
        if len(recorded[key]) != len(expected[key]) or any(
                abs(a - b) > GRID_TOLERANCE * scale for a, b in zip(recorded[key], expected[key])):
            return False
    return True


class FlowSolverHook(DiffusersHook):
    key = "flow_solver"
    models = FLUX3
    fields = settings_fields(SolverSettings)
    tags = qwen21_solvers.FlowSolverHook.tags  # the same section and rule as on 2.1

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.settings = SolverSettings.from_config(config[self.key])
        self.steps = int(config["sampling_params"]["num_inference_steps"])
        self._scheduler: Any = None
        self._default_config: dict[str, Any] = {}

    def setup(self, pipeline: Any) -> None:
        self._default_config = dict(pipeline.scheduler.config)  # FLUX.3's own scheduler, before it is replaced
        scheduler = qwen21_solvers.build_scheduler(self.settings.name, pipeline.scheduler)
        pipeline.update_components(scheduler=scheduler)
        if pipeline.scheduler is not scheduler:
            raise RuntimeError("flow_solver: the pipeline did not take the solver's scheduler")
        self._scheduler = scheduler

    def reset(self) -> None:
        if self._scheduler is not None:
            self._scheduler.last_grid = None

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        recorded = self._scheduler.last_grid
        if recorded is None:
            raise RuntimeError("flow_solver: the pipeline never set the solver's timesteps")
        if not grid_matches(recorded, plain_grid(self._default_config, self.steps)):
            raise RuntimeError(f"flow_solver {self.settings.name}: the sigma grid differs from plain "
                               f"{self.steps}-step sampling")
        return {self.key: {"name": self.settings.name, **recorded, "grid_matches_default": True}}

    def describe(self) -> Any:
        return {"name": self.settings.name,
                "scheduler_class": None if self._scheduler is None else type(self._scheduler).__name__}


# ------------------------------------------------------------------------------------------------ f3_cache
def _register_joint_block() -> None:
    """FirstBlockCache reads per-block metadata; FLUX.3's joint block returns (encoder_hidden_states, hidden_states)."""
    from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
    from diffusers.models.transformers.transformer_flux3 import Flux3SingleTransformerBlock

    TransformerBlockRegistry.register(model_class=Flux3SingleTransformerBlock,
                                      metadata=TransformerBlockMetadata(return_hidden_states_index=1,
                                                                        return_encoder_hidden_states_index=0))


class FirstBlockCacheHook(DiffusersHook):
    key = "f3_cache"
    models = FLUX3
    fields = settings_fields(CacheSettings)
    tags = (Tag("cache", "f3_cache (FirstBlockCache with threshold > 0)",
                off=lambda s: is_number(s.get("threshold"), 0)),)
    HEAD, BLOCK = "fbc_leader_block_hook", "fbc_block_hook"  # diffusers.hooks.first_block_cache

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.settings = CacheSettings.from_config(config[self.key])
        self.states: Any = None  # the StateManager all block hooks share; one state per context name
        self._guider_owner: Any = None
        self._contexts: dict[str, Any] = {}
        self._current = BRANCHES[0]
        self._blocks = 0
        self.patterns: dict[str, list[str]] = {branch: [] for branch in BRANCHES}

    def setup(self, pipeline: Any) -> None:
        from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache
        from diffusers.hooks.hooks import CacheContext

        _register_joint_block()
        transformer = pipeline.transformer
        apply_first_block_cache(transformer, FirstBlockCacheConfig(threshold=self.settings.threshold))
        blocks = transformer.single_transformer_blocks
        hooked = {name: sorted(module._diffusers_hook.hooks) for name, module in transformer.named_modules()
                  if getattr(module, "_diffusers_hook", None) is not None and module._diffusers_hook.hooks}
        expected = {f"single_transformer_blocks.{i}": [self.HEAD if i == 0 else self.BLOCK] for i in range(len(blocks))}
        if hooked != expected:  # a diffusers that discovers other blocks would cache another chain
            raise RuntimeError(f"f3_cache: FirstBlockCache hooked {sorted(hooked)}, expected the joint blocks only")
        self.states = blocks[0]._diffusers_hook.get_hook(self.HEAD).state_manager
        for i in range(1, len(blocks)):
            if blocks[i]._diffusers_hook.get_hook(self.BLOCK).state_manager is not self.states:
                raise RuntimeError("f3_cache: the joint blocks do not share one cache state")
        self._blocks = len(blocks)
        self._guider_owner = pipeline
        self._contexts = {branch: CacheContext(name=branch) for branch in BRANCHES}
        transformer.register_forward_pre_hook(self._enter)
        blocks[-1].ff.register_forward_hook(self._computed)  # the last joint block runs only on a full step

    def branch(self) -> str:
        """The guidance branch of the coming transformer call (the guider prepared it just before)."""
        return BRANCHES[0] if self._guider_owner.guider.is_conditional else BRANCHES[1]

    def _enter(self, module: Any, args: Any) -> None:
        self._current = self.branch()
        self.states.set_context(self._contexts[self._current])
        self.patterns[self._current].append("R")

    def _computed(self, module: Any, args: Any, output: Any) -> None:
        self.patterns[self._current][-1] = "F"

    def reset(self) -> None:
        if self.states is not None:
            self.states.reset()
        self.patterns = {branch: [] for branch in BRANCHES}

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        return {self.key: {"full_steps": {b: p.count("F") for b, p in self.patterns.items()},
                           "pattern": {b: "".join(p) for b, p in self.patterns.items()}}}

    def describe(self) -> Any:
        return {**self.settings.to_dict(), "head": "single_transformer_blocks.0", "cached_blocks": self._blocks - 1}


# ------------------------------------------------------------------------------------------------ guidance_schedule
@lru_cache(maxsize=None)
def _guidance_class() -> type:
    from diffusers import ClassifierFreeGuidance

    class StepRangeGuidance(ClassifierFreeGuidance):
        """ClassifierFreeGuidance whose guidance is also limited to ``schedule``'s step ranges."""

        schedule: GuidanceSchedule | None = None
        prepared: list[tuple[int, int]]  # (step, batches) per step, written by prepare_inputs

        def _is_cfg_enabled(self) -> bool:
            enabled = super()._is_cfg_enabled()
            if self._step is None or self.schedule is None:
                return enabled
            return enabled and self.schedule.guided(self._step)

        def prepare_inputs(self, data):
            batches = super().prepare_inputs(data)
            self.prepared.append((self._step, len(batches)))
            return batches

    return StepRangeGuidance


class GuidanceScheduleHook(DiffusersHook):
    key = "guidance_schedule"
    models = FLUX3
    fields = settings_fields(GuidanceSchedule)
    tags = (Tag("guidance", "guidance_schedule.guided_ranges (FLUX.3)",
                test=partial("guidance_schedule", "guided_ranges")),)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        params = config["sampling_params"]
        if not params.get("guidance_scale", 1.0) > 1:
            raise ValueError("guidance_schedule needs a guidance branch (guidance_scale > 1)")
        self.steps = int(params["num_inference_steps"])
        self.schedule = GuidanceSchedule.from_config(config[self.key], self.steps)
        self._guider: Any = None

    def setup(self, pipeline: Any) -> None:
        from diffusers import ClassifierFreeGuidance

        original = pipeline.guider
        config = dict(original.config)
        if type(original) is not ClassifierFreeGuidance or (config.get("start"), config.get("stop"),
                                                            config.get("enabled")) != (0.0, 1.0, True):
            raise ValueError(f"guidance_schedule expects the pipeline's default guider (ClassifierFreeGuidance on "
                             f"every step), found {type(original).__name__} {config}")
        guider = _guidance_class().from_config(original.config)
        guider.schedule = self.schedule
        guider.prepared = []
        pipeline.update_components(guider=guider)
        if pipeline.guider is not guider:
            raise RuntimeError("guidance_schedule: the pipeline did not take the scheduled guider")
        self._guider = guider

    def expected_forwards(self, steps: int) -> int:
        return steps + len(self.schedule.guided_steps())

    def reset(self) -> None:
        if self._guider is not None:
            # The text-encoder step asks ``requires_unconditional_embeds`` (``guider.num_conditions > 1``) before the
            # loop. After a sample the guider still holds its last step, which lies outside a truncation range, so
            # the next sample would encode no negative prompt and fail at its first guided step. Clearing the step
            # makes the guider answer as a fresh one (guidance on). diffusers' own start / stop share this pitfall.
            self._guider.set_state(step=None, num_inference_steps=None, timestep=None)
            self._guider.prepared = []

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        prepared = self._guider.prepared
        guided = [step for step, batches in prepared if batches == 2]
        if [step for step, _ in prepared] != list(range(self.steps)) or guided != self.schedule.guided_steps():
            raise RuntimeError(f"guidance_schedule: the pipeline guided steps {guided} of {len(prepared)}, the config "
                               f"implies {self.schedule.guided_steps()} of {self.steps}")
        return {self.key: {**self.schedule.to_dict(), "guided_steps": guided, "uncond_forwards": len(guided)}}

    def describe(self) -> Any:
        return self.schedule.to_dict()


# ------------------------------------------------------------------------------------------------ registry
HOOKS: dict[str, type[DiffusersHook]] = {cls.key: cls for cls in (FlowSolverHook, FirstBlockCacheHook,
                                                                   GuidanceScheduleHook)}
assert tuple(HOOKS) == MODEL_KEYS
for _hook in HOOKS.values():  # models, fields, tags: what preflight and taxonomy read (register_hook checks the same)
    sections.check_declaration(_hook, sections.FLUX3)


def hooks_for(config: dict[str, Any]) -> list[DiffusersHook]:
    """The config's hooks, settings validated, in setup order: at most one model-level hook, since no combination
    was tested; or execution-level hooks, which share one context (the transformer copies)."""
    model = [key for key in MODEL_KEYS if key in config]
    execution = [key for key in flux3_runtime.EXECUTION_KEYS if key in config]
    if len(model) > 1:
        raise ValueError(f"{model[0]} and {model[1]} cannot be combined")
    if model and execution:
        raise ValueError(f"{model[0]} and {execution[0]} cannot be combined")
    flux3_runtime.check_gpu_count(config)
    context = flux3_runtime.RuntimeContext()
    return ([HOOKS[key](config) for key in model]
            + [flux3_runtime.HOOKS[key](config, context) for key in execution])


def extra_transformers(hooks: list[DiffusersHook]) -> list[Any]:
    """Transformer copies besides the pipeline's own (the negative branch's GPU): their calls are forwards too."""
    return [module for hook in hooks for module in getattr(hook, "extra_transformers", lambda: [])()]
