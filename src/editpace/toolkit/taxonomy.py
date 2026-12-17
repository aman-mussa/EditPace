"""Which method categories a built config uses, and on which execution base it runs.

Four categories, each a different kind of work a config leaves out:

  steps     fewer denoising steps than the model's D0, or another sampler / solver / schedule
  cache     reuse of a computed result in later steps (TeaCache, MagCache, cache-dit, FirstBlockCache, TaylorSeer, ...)
  guidance  fewer negative-branch forwards (guidance truncation or interval, a CFG schedule, guidance removed)
  token     fewer tokens computed per forward (region editing, reference reuse, region freezing, ...)

Execution (compilation, INT8 / FP8, the attention kernel, more GPUs) is the shared base, not a category; ``base``
names it. Both read the BUILT config (``toolkit.method.build_config``), compared with the model's D0 config, never
the method's name, so a new method that uses an existing section is classified without any change here. A rule
looks at one place in the config. Each section of ours declares its rules next to its parser (``tags``, see
backends/sections.py); the table here holds only the rules for keys no module of ours parses (sampling_params,
vLLM-Omni's own backend_kwargs, model_path). A section that is present but switched
off (``enabled: false``, a pass-through setting such as a cache threshold of 0) counts as absent. An empty section
``{}`` counts as present: the backends install a section's hook whenever its key is there, and the parsers then run
with their defaults. A distilled checkpoint or LoRA has fewer
steps and no guidance against D0 too, so it gets steps and guidance plus the base tag ``weights``;
``editpace list --exclude weights`` leaves those out. Such a variant is frozen, as is every variant of a frozen model
(``frozen_reason``; ModelProfile.frozen says what being frozen does).
``family`` gives the family of a method name, for grouping the same method on different models.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ..backends.magcache_qwen import calibrating as _mag_calibrating
from ..backends.sections import (  # noqa: F401 - the rule helpers, public here as before
    MISSING, Test, get, is_number, number, on, partial, section,
)
from ..backends.sections import BASE_TAGS, CATEGORIES, TAGS, all_sections  # noqa: F401 - the tags, in label order
from ..common import load_json
from .models import get_model

if TYPE_CHECKING:
    from .method import Method, Variant


# ------------------------------------------------------------------------------------------------ helpers
class Context:
    """What a rule compares with: the model's D0 config and the base config of the variant's backend."""

    def __init__(self, model: str, backend: Any) -> None:
        self.d0 = _d0(model)
        profile = get_model(model)
        template = profile.templates.get(backend) if isinstance(backend, str) else None
        self.template = _load(str(template)) if template else {}

    def steps(self, config: dict[str, Any]) -> int:
        d0_steps = number(get(self.d0, "sampling_params.num_inference_steps", None), 0)
        return int(number(get(config, "sampling_params.num_inference_steps", None), d0_steps))


@lru_cache(maxsize=None)
def _load(path: str) -> dict[str, Any]:
    return load_json(path)


@lru_cache(maxsize=None)
def _d0(model: str) -> dict[str, Any]:
    from .method import build_config, get_variant

    return build_config(*get_variant(get_model(model).reference))


def fewer(path: str) -> Test:
    """A number lower than D0's at the same path."""
    def test(config: dict[str, Any], ctx: Context) -> bool:
        value, reference = get(config, path, None), get(ctx.d0, path, None)
        return isinstance(value, (int, float)) and isinstance(reference, (int, float)) and value < reference
    return test


def differs(path: str) -> Test:
    """A value other than the backend's base config has at the same path (both may be missing)."""
    def test(config: dict[str, Any], ctx: Context) -> bool:
        value = get(config, path, None)
        return value is not None and value != get(ctx.template, path, None)
    return test


def any_of(*tests: Test) -> Test:
    return lambda config, ctx: any(test(config, ctx) for test in tests)


def _guidance_dropped(config: dict[str, Any], ctx: Context) -> bool:
    """D0 runs a guidance branch (true CFG or guidance > 1) and this config runs none."""
    return any(number(get(ctx.d0, f"sampling_params.{key}", None), 1.0) > 1
               >= number(get(config, f"sampling_params.{key}", None), 1.0)
               for key in ("true_cfg_scale", "guidance_scale"))


def _flux_guidance_schedule(config: dict[str, Any], ctx: Context) -> bool:
    """FLUX.2 base sampling_params.guidance_schedule: guided_ranges leaving steps out, or an adaptive stop <= 1."""
    raw = get(config, "sampling_params.guidance_schedule")
    if not (on(raw) and isinstance(raw, dict)):
        return False
    gamma = raw.get("adaptive_gamma")
    return (partial("sampling_params.guidance_schedule", "guided_ranges")(config, ctx)
            or (isinstance(gamma, (int, float)) and gamma <= 1))


def _magcache_section(path: str) -> Test:
    """A section that changes MagCache, unless MagCache only calibrates."""
    test = section(path)
    return lambda config, ctx: test(config, ctx) and not _mag_calibrating(config)


def _cache_backend(config: dict[str, Any], ctx: Context) -> bool:
    """A vLLM-Omni cache backend that skips work (not MagCache calibration)."""
    return get(config, "backend_kwargs.cache_backend", None) not in (None, "none") and not _mag_calibrating(config)


def _quantized(method: str | None) -> Test:
    """Weights quantized by vLLM-Omni with ``method`` (None: a method other than int8 and fp8)."""
    def test(config: dict[str, Any], ctx: Context) -> bool:
        values = (get(config, "backend_kwargs.diffusion_quantization_config.method", None),
                  get(config, "backend_kwargs.quantization_config.transformer.method", None))
        found = {str(value).lower() for value in values if value}
        return method in found if method else bool(found - {"int8", "fp8"})
    return test


def _more_gpus(config: dict[str, Any], ctx: Context) -> bool:
    gpus = get(config, "backend_kwargs.num_gpus", 1)
    return isinstance(gpus, int) and gpus > 1


def _other_weights(config: dict[str, Any], ctx: Context) -> bool:
    return get(config, "model_path", None) != get(ctx.d0, "model_path", None)


# ------------------------------------------------------------------------------------------------ the table
# (tag, where it looks, test) for the keys no module of ours parses. A config has a tag when any row holds, here or
# among the rows the sections declare (rules()). Rows of a tag in CATEGORIES give categories(); every other tag is
# part of base(). Labels list tags in TAGS order.
CENTRAL: tuple[tuple[str, str, Test], ...] = (
    # steps: fewer denoising steps, or another sampler / solver / sigma schedule on the steps that remain
    ("steps", "sampling_params.num_inference_steps < D0", fewer("sampling_params.num_inference_steps")),
    ("steps", "sampling_params.real_sampler (ReAL, FLUX.2 base)",
     section("sampling_params.real_sampler", lambda s: s.get("force_fallback") is True)),
    # cache: a result computed once is reused in later steps
    # (MagCache with cache_config.mag_calibrate computes every step: off)
    ("cache", "backend_kwargs.cache_backend (TeaCache, MagCache, cache-dit / TaylorSeer), not MagCache calibration",
     _cache_backend),
    ("cache", "backend_kwargs.cache_scope / magcache_branch / cache_branch (FLUX.2 base)",
     any_of(section("backend_kwargs.cache_scope", lambda s: s.get("mode") in ("off", "trace")),
            _magcache_section("backend_kwargs.magcache_branch"), section("backend_kwargs.cache_branch"))),
    # guidance: fewer negative-branch forwards
    ("guidance", "guidance removed (D0 guided, this config not)", _guidance_dropped),
    ("guidance", "sampling_params.guidance_steps < steps (FLUX.2 base)",
     lambda config, ctx: isinstance(get(config, "sampling_params.guidance_steps", None), int)
     and get(config, "sampling_params.guidance_steps") < ctx.steps(config)),
    ("guidance", "sampling_params.guidance_schedule (FLUX.2 base)", _flux_guidance_schedule),
    ("token", "backend_kwargs.region_e (RegionE, FLUX.2 base)", section("backend_kwargs.region_e")),
    # token: fewer tokens per forward
    ("token", "sampling_params.max_sequence_length < D0 (text tokens)", fewer("sampling_params.max_sequence_length")),
    # base: how the same computation is executed
    ("compile", "vLLM-Omni compilation (enforce_eager false, diffusion_compile_granularity)",
     any_of(lambda config, ctx: get(config, "backend_kwargs.enforce_eager", None) is False,
            section("backend_kwargs.diffusion_compile_granularity"))),
    ("int8", "vLLM-Omni INT8 weights", _quantized("int8")),
    ("fp8", "vLLM-Omni FP8 weights", _quantized("fp8")),
    ("quant", "vLLM-Omni quantization of another method", _quantized(None)),
    ("attention", "backend_kwargs.diffusion_attention_backend other than the backend's base config's",
     differs("backend_kwargs.diffusion_attention_backend")),
    ("parallel", "backend_kwargs.num_gpus > 1 (CFG parallel, Ulysses, FLUX.3 branch parallel)", _more_gpus),
    ("weights", "other weights: a model_path other than D0's (distilled checkpoints)", _other_weights),
)


def rules() -> tuple[tuple[str, str, Test], ...]:
    """CENTRAL, then the rows every section declares (a key two readers take, such as real_sampler, once). A declared
    tag is one of TAGS: sections.Tag refuses any other when it is built."""
    rows, seen = list(CENTRAL), set()
    for spec in all_sections():
        for tag in spec.tags:
            if (spec.key, tag.tag, tag.where) not in seen:
                seen.add((spec.key, tag.tag, tag.where))
                rows.append((tag.tag, tag.where, tag.test_for(spec.key)))
    return tuple(rows)


def tags(config: dict[str, Any], model: str) -> tuple[str, ...]:
    """Every tag of the config (categories and base), in table order."""
    ctx = Context(model, config.get("backend"))
    found = {tag for tag, _, test in rules() if test(config, ctx)}
    return tuple(tag for tag in TAGS if tag in found)


def categories(config: dict[str, Any], model: str) -> frozenset[str]:
    return frozenset(tag for tag in tags(config, model) if tag in CATEGORIES)


def base(config: dict[str, Any], model: str) -> frozenset[str]:
    return frozenset(tag for tag in tags(config, model) if tag not in CATEGORIES)


def ordered(names: frozenset[str] | set[str]) -> tuple[str, ...]:
    return tuple(tag for tag in TAGS if tag in names)


def label(found: tuple[str, ...] | frozenset[str]) -> str:
    """``cat=steps+cache base=compile+int8`` for a set of tags (``-`` for none)."""
    cats = "+".join(tag for tag in TAGS if tag in found and tag in CATEGORIES) or "-"
    rest = "+".join(tag for tag in TAGS if tag in found and tag not in CATEGORIES) or "-"
    return f"cat={cats} base={rest}"


def describe(config: dict[str, Any], model: str) -> str:
    """``cat=steps+cache base=compile+int8`` for a built config."""
    return label(tags(config, model))


# ------------------------------------------------------------------------------------------------ frozen
FROZEN_BASE = "weights"  # a variant on other weights (a distilled checkpoint or a LoRA) is frozen


def frozen_reason(model: str, found: tuple[str, ...] | frozenset[str]) -> str | None:
    """Why a variant of ``model`` whose built config has the tags ``found`` is frozen, or None when it is not: its model
    is frozen, or it runs on other weights. Read from the model profile and the tags, never from a name."""
    if get_model(model).frozen:
        return f"its model {model} is frozen"
    if FROZEN_BASE in found:
        return f"it runs on other weights (base tag {FROZEN_BASE}: a distilled checkpoint or a LoRA)"
    return None


def frozen(method: Method, variant: Variant) -> str | None:
    """frozen_reason of a registered variant (its config is built only when its model is not frozen)."""
    from .method import build_config

    if get_model(method.model).frozen:
        return frozen_reason(method.model, ())
    return frozen_reason(method.model, tags(build_config(method, variant), method.model))


# ------------------------------------------------------------------------------------------------ families
MODEL_PREFIXES = ("fluxb_", "flux_", "f3_", "q21_")  # longest first: fluxb_ before flux_
# Same method under another name once the prefix is gone: ports, per-branch fixes, the other backend's version.
FAMILY_OVERRIDES = {
    "uniform_steps": "steps", "real_omni": "real", "solver_omni": "solver", "lightning_omni": "lightning",
    "magcache_branch": "magcache", "teacache_branch": "teacache", "cache_dit_branch": "cache_dit",
    "taylorseer_branch": "taylorseer", "steps_control": "steps", "steps_runtime": "steps",
    "guidance": "cfg_truncation", "interval": "cfg_interval", "adaptive": "cfg_adaptive", "tokens": "seq",
}


def family(method_name: str) -> str:
    """The family of a method: its name without the model prefix, then FAMILY_OVERRIDES."""
    name = method_name
    for prefix in MODEL_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return FAMILY_OVERRIDES.get(name, name)
