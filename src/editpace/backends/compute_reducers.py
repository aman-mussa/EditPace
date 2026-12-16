"""Model-side compute reducers loaded into vLLM-Omni as general plugins.

Each reducer is enabled by a top-level config section named after it. The
backend exports the validated settings through an environment variable that
the worker-side plugin reads, and the plugin writes per-request telemetry to the
path passed in sampling extra_args. Adding a reducer means adding it to the
built-in tuple of this module (``for _builtin in (...)``, which calls
``register_reducer``); the backend applies the same guards to every entry. A run process
imports the backends, not the method modules, so a reducer registered from a
method file would be seen by the preflight but not by the backend of the run.

Each plugin replaces the native QwenImageEditPlusPipeline, so at most one
reducer can be active in a process.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sections import SectionSpec, Tag

PLUGIN_GROUP = "vllm_omni.general_plugins"


@dataclass(frozen=True)
class ComputeReducer:
    name: str
    display_name: str
    settings_env: str
    entry_point: str
    trace_arg: str
    # Returns settings exposing ``enabled`` and ``to_dict()``.
    validate: Callable[[dict[str, Any]], Any]
    register: Callable[[], None]
    category: str = "token"  # taxonomy: a reducer computes fewer tokens per forward (SpotEdit, SpecEdit)

    @property
    def section(self) -> SectionSpec:
        """The config section named after the reducer; its plugin package validates the fields."""
        return SectionSpec(self.name, fields=None,
                           tags=(Tag(self.category, f"{self.name} (compute reducer {self.display_name})"),))


def _validate_specedit(config: dict[str, Any]) -> Any:
    from specedit_omni.config import validate_backend

    return validate_backend(config)


def _register_specedit() -> None:
    from specedit_omni.integrations.vllm_omni.plugin import register

    register()


def _validate_spotedit(config: dict[str, Any]) -> Any:
    from spotedit_omni.config import validate_backend

    return validate_backend(config)


def _register_spotedit() -> None:
    from spotedit_omni.integrations.vllm_omni.plugin import register

    register()


_REDUCERS: list[ComputeReducer] = []


def register_reducer(reducer: ComputeReducer) -> ComputeReducer:
    """Add a vLLM-Omni compute reducer (the built-in tuple below calls this; see the module docstring)."""
    if any(existing.name == reducer.name for existing in _REDUCERS):
        raise ValueError(f"Compute reducer {reducer.name!r} is already registered")
    _REDUCERS.append(reducer)
    return reducer


def registered_reducers() -> tuple[ComputeReducer, ...]:
    return tuple(_REDUCERS)


for _builtin in (
    ComputeReducer(
        name="specedit",
        display_name="SpecEdit",
        settings_env="SPECEDIT_OMNI_CONFIG",
        entry_point="specedit_omni",
        trace_arg="specedit_trace_path",
        validate=_validate_specedit,
        register=_register_specedit,
    ),
    ComputeReducer(
        name="spotedit",
        display_name="SpotEdit",
        settings_env="SPOTEDIT_OMNI_CONFIG",
        entry_point="spotedit_omni",
        trace_arg="spotedit_trace_path",
        validate=_validate_spotedit,
        register=_register_spotedit,
    ),
):
    register_reducer(_builtin)


def resolve_reducers(
    config: dict[str, Any], reducers: Iterable[ComputeReducer] | None = None
) -> tuple[dict[str, Any], ComputeReducer | None]:
    """Validate every reducer section in the config and return the enabled one."""
    reducers = registered_reducers() if reducers is None else reducers
    resolved: dict[str, Any] = {}
    enabled: list[ComputeReducer] = []
    for reducer in reducers:
        if reducer.name not in config:
            continue
        settings = reducer.validate(config)
        resolved[reducer.name] = settings
        if settings.enabled:
            enabled.append(reducer)
    if len(enabled) > 1:
        names = ", ".join(reducer.name for reducer in enabled)
        raise ValueError(f"Only one compute reducer can be enabled per process, got: {names}")
    return resolved, enabled[0] if enabled else None


def check_inherited_settings(
    active: ComputeReducer | None,
    reducers: Iterable[ComputeReducer] | None = None,
    environ: Mapping[str, str] = os.environ,
) -> None:
    """Refuse to run if a plugin other than the active one would see its settings."""
    label = active.display_name if active else "Baseline"
    for reducer in registered_reducers() if reducers is None else reducers:
        if reducer is not active and environ.get(reducer.settings_env):
            raise RuntimeError(f"{label} process must not inherit {reducer.settings_env}")


def installed_plugins() -> set[str]:
    from importlib.metadata import entry_points

    return {plugin.name for plugin in entry_points(group=PLUGIN_GROUP)}


def activate_reducer(
    reducer: ComputeReducer,
    settings: Any,
    environ: MutableMapping[str, str] = os.environ,
    plugins: set[str] | None = None,
) -> None:
    if reducer.entry_point not in (installed_plugins() if plugins is None else plugins):
        package = reducer.entry_point.replace("_", "-")
        raise RuntimeError(f"Install {package} in the worker Python environment first")
    allowed = environ.get("VLLM_PLUGINS")
    if allowed is not None and reducer.entry_point not in allowed.split(","):
        raise RuntimeError(f"VLLM_PLUGINS excludes {reducer.entry_point}")
    environ[reducer.settings_env] = json.dumps(settings.to_dict())
    reducer.register()


def read_reducer_telemetry(reducer: ComputeReducer, trace_path: Path) -> dict[str, Any]:
    if not trace_path.is_file():
        raise RuntimeError(
            f"{reducer.name} worker telemetry missing; refusing silent plugin fallback"
        )
    telemetry = json.loads(trace_path.read_text(encoding="utf-8"))
    if telemetry.get("status") != "passed":
        raise RuntimeError(f"{reducer.name} worker did not complete successfully")
    return telemetry
