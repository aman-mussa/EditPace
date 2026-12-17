"""CPU preflight of a built config: what a run would otherwise find out only on the GPU, or never.

``preflight(method, variant)`` builds a variant's config and checks it; ``check_config(config, model)`` checks any
built config (an edited copy, a probe). Neither mutates the config, loads weights or raises for a bad config: every
problem comes back as an ``Issue``. ``editpace check`` prints them and exits 1 for any issue but not_checked.

kind           meaning
unknown_key    a top-level key no reader of this model and backend takes. Backends ignore keys they do not read, so a
               misspelt section runs the base config without that method.
wrong_model    a section key that another model or backend implements. The vLLM-Omni and FLUX.3 backends ignore it; the
               2511 and 2.1 Diffusers backends share one hook registry, and each refuses a hook declared for the other
               model (its ``models``) before the weights load.
unknown_field  a field inside a section that the section's settings parser does not accept. Most parsers reject such a
               field themselves, but many run only after the weights are loaded (in the hook's ``setup``). The 2511
               backends read a fixed set of sampling_params by name and ignore any other, so those are checked too,
               and so are the field names of vLLM-Omni's backend_kwargs.cache_config (OMNI_CACHE_FIELDS), whose
               unknown keys vLLM-Omni keeps aside while it runs the defaults.
refused        a CPU-side check of the backend refuses the config: the config contract, the hook constructors and their
               exclusivity rules, the settings parsers the hooks run in ``setup`` (their declared ``check``), the
               vLLM-Omni plan (vllm_omni_backend.plan_omni: it stops at the first refusal, as initialize does), the
               backend_kwargs checks the Diffusers backends run when they start. Each is the backend's own function,
               apart from vLLM-Omni's cache_backend name (OMNI_CACHE_BACKENDS), which only its engine checks.
               A declaration that raises (a fields function) and a module of ours that does not import are refused
               too: they are bugs in this code, not in the machine.
not_checked    a check could not run on this machine (a package other than ours is not installed or does not import,
               such as diffusers). Informational.

The keys and fields each reader takes come from the code that reads them: the model's base config, and the
declarations each section makes next to its parser (backends/sections.py: READERS, the hooks of the shared Diffusers
registry with the models they are written for, vllm_omni_backend.sections(), the FLUX.3 hooks), never from the
registered variants, so a typo in a variant cannot whitelist itself. The backend checks are the backends' own
functions (vllm_omni_backend.plan_omni, check_backend_kwargs, the hooks' constructors and declared checks). Only keys
that no module of ours parses are listed here: the 2511 backends' sampling_params and vLLM-Omni's cache names.

Not checked: the rest of vLLM-Omni's own backend_kwargs. The 2511 vLLM-Omni backend hands them to Omni(...) unchanged
and vLLM-Omni reads them by name: a misspelt key (diffusion_quantization_config: INT8 off; the compile and parallel
keys) is ignored, and a bad value (diffusion_compile_granularity, a cache_config value such as rel_l1_thresh) runs or
fails only when the engine starts on the GPU. Read them with editpace show / diff (compose's diff before a stack
is registered).
"""
from __future__ import annotations

import copy
import difflib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from ..backends.sections import (
    FLUX3, OMNI, READERS, REGISTRY, FieldSpec, Section, accepted_fields, models_of, sections,
)
from ..common import load_json
from .method import Method, Variant, build_config
from .models import MODELS

KINDS = ("unknown_key", "wrong_model", "unknown_field", "refused", "not_checked")
INFORMATIONAL = frozenset({"not_checked"})
NAME_KEYS = frozenset({"toolkit", "config_id"})  # what build_config writes into every config

# Readers: which code reads a config's top-level sections, by backend (sections.READERS: REGISTRY, OMNI, FLUX3).
FLUX = "editpace.flux2"  # FLUX.2: its sections live inside backend_kwargs / sampling_params
REGISTRY_BACKENDS = dict(READERS[REGISTRY].backends)  # the models whose backend reads the shared hook registry
OWN_PACKAGES = ("editpace",)  # an import of these that fails is a bug here, not the machine's

# FLUX.2 top-level keys besides its base configs': the P2 role fields and experiment_track its contract reads
# (flux2/contracts.py), the memory guard its runner reads (runner.py), and the provenance keys its config
# generator writes .
FLUX_KEYS = frozenset({"experiment_track", "candidate_family", "admission_role", "candidate_method", "compile_shapes",
                       "max_initial_gpu_memory_mib", "parent_config_id", "parent_config_sha256", "allowed_changes"})
# Backends that read sampling_params by name, exactly the keys of their base config, and ignore any other key:
# DiffusersBackend.generate (backends/diffusers_backend.py) and build_omni_sampling_kwargs (vllm_omni_backend.py),
# and the 2511 hooks, which read num_inference_steps and true_cfg_scale. 2.1 and FLUX.3 refuse unknown keys
# themselves (pipeline_call_kwargs, check_sampling_params).
TEMPLATE_SAMPLING = frozenset({("qwen", "diffusers"), ("qwen", "vllm_omni")})
# vLLM-Omni's own cache keys in the backend_kwargs that the 2511 vLLM-Omni backend hands to Omni(...) unchanged, as in
# vLLM-Omni 0.26. Its DiffusionCacheConfig.from_dict keeps a key that is not one of its fields aside
# and runs that field's default (a misspelt rel_l1_thresh runs TeaCache at 0.2); its get_cache_backend
# (diffusion/cache/selector.py) refuses any other cache_backend, but only when the engine starts on the GPU. Written
# out, so a machine without vllm_omni checks them too; tests/test_validate.py compares them with the installed vllm_omni
# where it imports.
OMNI_CACHE_BACKENDS = frozenset({"none", "cache_dit", "tea_cache", "mag_cache", "step_cache", "stepcache",
                                 "step_cache_dit"})
OMNI_CACHE_FIELDS = frozenset({
    "rel_l1_thresh", "coefficients",  # TeaCache
    "mag_threshold", "mag_max_skip_steps", "mag_retention_ratio", "mag_ratios", "mag_calibrate",  # MagCache
    "Fn_compute_blocks", "Bn_compute_blocks", "max_warmup_steps", "max_cached_steps", "residual_diff_threshold",
    "max_continuous_cached_steps", "enable_taylorseer", "taylorseer_order", "scm_steps_mask_policy",
    "scm_steps_policy", "num_inference_steps", "force_refresh_step_hint", "force_refresh_step_policy",  # cache-dit
    "step_cache_dit_enabled", "velocity_sim_thresholds", "velocity_skip_countdowns", "step_cache_dit_min_history",
    "step_cache_dit_max_history",  # step_cache
})


@dataclass(frozen=True)
class Issue:
    kind: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}  {self.where}: {self.message}"


def failures(issues: list[Issue]) -> list[Issue]:
    """The issues that are problems (everything but not_checked)."""
    return [issue for issue in issues if issue.kind not in INFORMATIONAL]


def preflight(method: Method, variant: Variant) -> list[Issue]:
    """Build the variant's config and check it."""
    try:
        config = build_config(method, variant)
    except Exception as exc:  # noqa: BLE001 - a config that does not build is an issue, not a crash
        return [Issue("refused", "build_config", _describe(exc))]
    return check_config(config, method.model)


def check_config(config: dict[str, Any], model: str) -> list[Issue]:
    """Issues of a built config of ``model``; the config is never changed and nothing is raised."""
    try:
        return _check_config(config, model)
    except ImportError as exc:
        if _machine_problem(exc):  # a package imports badly here: a machine problem, not the config's
            return [Issue("not_checked", "preflight", f"preflight could not run here: {_describe(exc)}")]
        return [Issue("refused", "preflight", f"a module of ours does not import: {_describe(exc)}")]
    except Exception as exc:  # noqa: BLE001 - a config shape no check expected: reported, never raised
        return [Issue("refused", "preflight", f"preflight could not check this config: {_describe(exc)}")]


def reader_of(backend: str) -> str:
    """The reader (sections.READERS) whose backends include ``backend``; KeyError for a backend no reader names."""
    for name, reader in READERS.items():
        if backend in reader.backends.values():
            return name
    raise KeyError(backend)


def _machine_problem(exc: BaseException) -> bool:
    """An ImportError of a package other than ours (missing, or broken on this machine)."""
    name = getattr(exc, "name", None) or ""
    return isinstance(exc, ImportError) and not any(name == own or name.startswith(f"{own}.") for own in OWN_PACKAGES)


def _check_config(config: dict[str, Any], model: str) -> list[Issue]:
    if not isinstance(model, str) or model not in MODELS:
        return [Issue("refused", "model", f"unknown model {model!r}; choose from {sorted(MODELS)}")]
    if not isinstance(config, dict):
        return [Issue("refused", "config", f"a config is an object, got {type(config).__name__}")]
    backend = config.get("backend")
    profile = MODELS[model]
    if not isinstance(backend, str) or backend not in profile.templates:
        return [Issue("refused", "backend",
                      f"{model} has no backend {backend!r}; choose from {sorted(profile.templates)}")]
    reader = FLUX if profile.package == FLUX else reader_of(backend)
    issues: list[Issue] = []
    targets = section_targets()
    allowed = allowed_keys(model, backend)
    dropped_keys: set[str] = set()
    for key in sorted(config):
        if key in allowed:
            continue
        dropped_keys.add(key)
        if key in targets:
            issues.append(Issue("wrong_model", key, f"{key} is implemented for {', '.join(sorted(targets[key]))}, "
                                                    f"not {model}/{backend}"))
        else:
            issues.append(Issue("unknown_key", key,
                                f"no reader of {model}/{backend} takes {key!r}{_hint(key, allowed)}"))
    dropped_fields: list[tuple[str, ...]] = []
    specs = field_specs(reader)
    for key in sorted(set(config) - dropped_keys):
        if key in specs and isinstance(config[key], dict):
            _check_fields(config[key], (key,), specs[key], issues, dropped_fields, reader)
    if (model, backend) in TEMPLATE_SAMPLING and isinstance(config.get("sampling_params"), dict):
        read = frozenset(_template(str(profile.templates[backend])).get("sampling_params", {}))
        _check_fields(config["sampling_params"], ("sampling_params",), read, issues, dropped_fields)
    if reader == OMNI:
        _check_omni_cache(config, issues, dropped_fields)
    clean = _without(config, dropped_keys, dropped_fields)
    issues.extend(_refused(clean, model, reader))
    return issues


# ------------------------------------------------------------------------------------------------ allowed keys
@lru_cache(maxsize=None)
def _template(path: str) -> dict[str, Any]:
    return load_json(Path(path))


def _template_keys(path: str) -> frozenset[str]:
    return frozenset(_template(path))


def section_targets() -> dict[str, frozenset[str]]:
    """Every section key any reader takes -> the "model/backend" pairs that implement it."""
    targets: dict[str, set[str]] = defaultdict(set)
    for name, reader in READERS.items():
        for key, spec in sections(name).items():
            targets[key].update(f"{model}/{reader.backends[model]}" for model in models_of(name, spec))
    flux = [f"{name}/{backend}" for name, profile in MODELS.items() if profile.package == FLUX
            for backend in profile.templates]
    for key in FLUX_KEYS:
        targets[key].update(flux)
    return {key: frozenset(value) for key, value in targets.items()}


def allowed_keys(model: str, backend: str) -> frozenset[str]:
    """Top-level keys a config of ``model`` on ``backend`` may have."""
    profile = MODELS[model]
    keys = set(_template_keys(str(profile.templates[backend]))) | NAME_KEYS
    if profile.package == FLUX:
        return frozenset(keys | FLUX_KEYS)
    reader = reader_of(backend)
    keys |= {key for key, spec in sections(reader).items() if model in models_of(reader, spec)}
    return frozenset(keys)


# ------------------------------------------------------------------------------------------------ section fields
def field_specs(reader: str) -> dict[str, FieldSpec]:
    """Section key -> the fields its settings parser accepts, for the sections ``reader`` takes."""
    return {key: spec.fields for key, spec in sections(reader).items() if spec.fields is not None}


def _nested_specs(reader: str, key: str) -> dict[str, FieldSpec]:
    """Sub-sections with their own parser as the section declares them."""
    spec: Section | None = sections(reader).get(key)
    return dict(getattr(spec, "nested", {}) or {})


def _check_fields(raw: dict[str, Any], path: tuple[str, ...], spec: FieldSpec, issues: list[Issue],
                  dropped: list[tuple[str, ...]], reader: str = "") -> None:
    where = ".".join(path)
    try:
        accepted = accepted_fields(spec, raw)
    except (ImportError, RuntimeError) as exc:  # e.g. diffusers missing or broken here; the backend checks still run
        if isinstance(exc, ImportError) and not _machine_problem(exc):
            issues.append(Issue("refused", where, f"its declared fields do not import: {_describe(exc)}"))
        else:
            issues.append(Issue("not_checked", where, f"fields not checked: {_describe(exc)}"))
        return
    except Exception as exc:  # noqa: BLE001 - a bug in the declaration, not the config: refused, never raised
        issues.append(Issue("refused", where, f"its declared fields raise (fix the section's fields declaration): "
                                              f"{_describe(exc)}"))
        return
    for name in sorted(set(raw) - accepted, key=str):
        issues.append(Issue("unknown_field", f"{where}.{name}", f"{where} does not accept {name!r}"
                            f"{_hint(str(name), accepted)}; it accepts {sorted(accepted)}"))
        dropped.append((*path, name))
    nested = _nested_specs(reader, path[0]) if len(path) == 1 and reader else {}
    for name, sub in nested.items():
        if isinstance(raw.get(name), dict) and name in accepted:
            _check_fields(raw[name], (*path, name), sub, issues, dropped, reader)


def _check_omni_cache(config: dict[str, Any], issues: list[Issue], dropped: list[tuple[str, ...]]) -> None:
    """vLLM-Omni's cache_backend name and cache_config field names (OMNI_CACHE_BACKENDS, OMNI_CACHE_FIELDS). Their
    values, and vLLM-Omni's other backend_kwargs (quantization, compile, parallel), are not checked here."""
    kwargs = config.get("backend_kwargs")
    if not isinstance(kwargs, dict):
        return  # _omni_checks refuses it
    name = kwargs.get("cache_backend")
    if name is not None and (not isinstance(name, str) or name not in OMNI_CACHE_BACKENDS):
        issues.append(Issue("refused", "backend_kwargs.cache_backend",
                            f"vLLM-Omni has no cache backend {name!r}{_hint(str(name), OMNI_CACHE_BACKENDS)}; it takes "
                            f"{sorted(OMNI_CACHE_BACKENDS)} (its engine would refuse it only when it starts)"))
    if isinstance(kwargs.get("cache_config"), dict):
        _check_fields(kwargs["cache_config"], ("backend_kwargs", "cache_config"), OMNI_CACHE_FIELDS, issues, dropped)


def _without(config: dict[str, Any], keys: set[str], fields: list[tuple[str, ...]]) -> dict[str, Any]:
    """A copy without the keys and fields already reported, so the backend checks report only the other problems."""
    clean = copy.deepcopy({key: value for key, value in config.items() if key not in keys})
    for *parents, name in fields:
        node = clean
        for parent in parents:
            node = node[parent]
        node.pop(name, None)
    return clean


# ------------------------------------------------------------------------------------------------ backend checks
def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _attempt(issues: list[Issue], where: str, check: Callable[[], Any]) -> Any:
    """Run one check; a refusal becomes an Issue, a package that is missing or does not import a not_checked note.
    Returns the check's value."""
    try:
        return check()
    except ImportError as exc:
        if _machine_problem(exc):
            issues.append(Issue("not_checked", where, f"not checked here: {_describe(exc)}"))
        else:
            issues.append(Issue("refused", where, f"a module of ours does not import: {_describe(exc)}"))
    except Exception as exc:  # noqa: BLE001 - every refusal is reported, none raised
        issues.append(Issue("refused", where, _describe(exc)))
    return None


def _refused(config: dict[str, Any], model: str, reader: str) -> list[Issue]:
    issues: list[Issue] = []
    _attempt(issues, "contract", lambda: MODELS[model].validate(config))
    if reader == REGISTRY:
        _registry_checks(config, model, issues)
    elif reader == OMNI:
        _omni_checks(config, issues)
    elif reader == FLUX3:
        _flux3_checks(config, issues)
    elif reader == FLUX and config.get("backend") == "diffusers":
        from ..flux2.backends import diffusers_backend as flux2_diffusers

        _attempt(issues, "backend_kwargs", lambda: flux2_diffusers.check_backend_kwargs(config["backend_kwargs"]))
    return issues


def _registry_checks(config: dict[str, Any], model: str, issues: list[Issue]) -> None:
    """What the 2511 / 2.1 Diffusers backend checks before the weights load (backend_kwargs, the hooks: models,
    combinations, constructors), then the declared check of each hook that parses its section in ``setup``."""
    from ..backends.hooks import hooks_for

    if model == "qwen21":
        from ..backends import qwen21_backend
        from ..contracts import InferenceRequest

        probe = InferenceRequest(sample_id="preflight", instruction="", input_image=None, input_path=Path("."),
                                 seed=0, width=1024, height=1024)
        _attempt(issues, "backend_kwargs", lambda: qwen21_backend.check_backend_kwargs(dict(config["backend_kwargs"])))
        _attempt(issues, "sampling_params",  # the arguments of one pipeline call, built for a probe request
                 lambda: qwen21_backend.pipeline_call_kwargs(config["sampling_params"], probe, None))
    else:
        from ..backends import diffusers_backend

        _attempt(issues, "backend_kwargs", lambda: diffusers_backend.check_backend_kwargs(config["backend_kwargs"]))
    _attempt(issues, "hooks_for", lambda: hooks_for(config, model))
    for key, hook in sorted(sections(REGISTRY).items()):
        if key in config and hook.check is not None:
            _attempt(issues, f"{key} settings", lambda check=hook.check: check(config))


def _flux3_checks(config: dict[str, Any], issues: list[Issue]) -> None:
    from ..backends import flux3_backend, flux3_hooks

    _attempt(issues, "config keys", lambda: flux3_backend.check_config_keys(config))
    _attempt(issues, "backend_kwargs", lambda: flux3_backend.check_backend_kwargs(dict(config["backend_kwargs"])))
    _attempt(issues, "sampling_params", lambda: flux3_backend.check_sampling_params(config["sampling_params"]))
    _attempt(issues, "hooks_for", lambda: flux3_hooks.hooks_for(config))


def _omni_checks(config: dict[str, Any], issues: list[Issue]) -> None:
    """The config checks VllmOmniBackend.initialize runs before it starts the engine: its own plan_omni, which stops
    at the first refusal as initialize does (cfg_schedule, which it refuses first, is reported as wrong_model). The
    compute reducers resolve as in initialize; when a reducer's plugin package is missing here, the section's own
    enabled flag stands in (the plugins default it to true) and the other checks still run."""
    from ..backends import vllm_omni_backend as omni
    from ..backends.compute_reducers import registered_reducers, resolve_reducers

    if not isinstance(config.get("backend_kwargs"), dict):
        issues.append(Issue("refused", "backend_kwargs", "backend_kwargs must be an object"))
        return
    try:
        active = resolve_reducers(config)[1]
    except ImportError as exc:
        if not _machine_problem(exc):
            issues.append(Issue("refused", "compute reducers", f"a module of ours does not import: {_describe(exc)}"))
            return
        issues.append(Issue("not_checked", "compute reducers", f"not checked here: {_describe(exc)}"))
        active = next((reducer for reducer in registered_reducers() if isinstance(config.get(reducer.name), dict)
                       and config[reducer.name].get("enabled", True)), None)
    except Exception as exc:  # noqa: BLE001 - initialize stops here too
        issues.append(Issue("refused", "compute reducers", _describe(exc)))
        return
    try:
        omni.plan_omni(config, active)
    except Exception as exc:  # noqa: BLE001 - every refusal is reported, none raised
        issues.append(Issue("refused", getattr(exc, omni.CHECK, "vllm_omni plan"), _describe(exc)))


def _hint(name: str, choices: frozenset[str] | set[str]) -> str:
    close = difflib.get_close_matches(name, sorted(choices, key=str), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""
