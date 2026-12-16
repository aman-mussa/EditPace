from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.backends.compute_reducers import (
    ComputeReducer,
    activate_reducer,
    check_inherited_settings,
    read_reducer_telemetry,
    registered_reducers,
    resolve_reducers,
)


def settings(enabled: bool, **values) -> SimpleNamespace:
    return SimpleNamespace(enabled=enabled, to_dict=lambda: {"enabled": enabled, **values})


def fake_reducer(name: str, registered: list[str] | None = None) -> ComputeReducer:
    return ComputeReducer(
        name=name,
        display_name=name.title(),
        settings_env=f"{name.upper()}_OMNI_CONFIG",
        entry_point=f"{name}_omni",
        trace_arg=f"{name}_trace_path",
        validate=lambda config: settings(**config[name]),
        register=lambda: registered.append(name) if registered is not None else None,
    )


ALPHA, BETA = fake_reducer("alpha"), fake_reducer("beta")


class ComputeReducerTest(unittest.TestCase):
    def test_registry_keeps_existing_plugin_contracts(self) -> None:
        contracts = {r.name: (r.settings_env, r.entry_point, r.trace_arg) for r in registered_reducers()}
        # the existing plugins keep their contracts; a new reducer adds its own entry, so it needs no edit here
        self.assertLessEqual(
            {
                "specedit": ("SPECEDIT_OMNI_CONFIG", "specedit_omni", "specedit_trace_path"),
                "spotedit": ("SPOTEDIT_OMNI_CONFIG", "spotedit_omni", "spotedit_trace_path"),
            }.items(),
            contracts.items(),
        )

    def test_baseline_has_no_active_reducer(self) -> None:
        resolved, active = resolve_reducers({"backend_kwargs": {}}, (ALPHA, BETA))
        self.assertEqual(resolved, {})
        self.assertIsNone(active)

    def test_disabled_reducer_is_recorded_but_not_active(self) -> None:
        resolved, active = resolve_reducers({"alpha": {"enabled": False}}, (ALPHA, BETA))
        self.assertFalse(resolved["alpha"].enabled)
        self.assertIsNone(active)

    def test_only_one_reducer_may_be_enabled(self) -> None:
        config = {"alpha": {"enabled": True}, "beta": {"enabled": True}}
        with self.assertRaisesRegex(ValueError, "Only one compute reducer"):
            resolve_reducers(config, (ALPHA, BETA))

    def test_baseline_must_not_inherit_plugin_settings(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Baseline process must not inherit ALPHA_OMNI_CONFIG"):
            check_inherited_settings(None, (ALPHA, BETA), {"ALPHA_OMNI_CONFIG": "{}"})

    def test_active_reducer_must_not_inherit_another_reducers_settings(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Alpha process must not inherit BETA_OMNI_CONFIG"):
            check_inherited_settings(ALPHA, (ALPHA, BETA), {"BETA_OMNI_CONFIG": "{}"})

    def test_inherited_settings_check_covers_newly_registered_reducers(self) -> None:
        from editpace.backends import compute_reducers

        gamma = compute_reducers.register_reducer(fake_reducer("gamma"))
        self.addCleanup(compute_reducers._REDUCERS.remove, gamma)
        with self.assertRaisesRegex(RuntimeError, "Baseline process must not inherit GAMMA_OMNI_CONFIG"):
            check_inherited_settings(None, environ={"GAMMA_OMNI_CONFIG": "{}"})

    def test_active_reducer_may_replace_its_own_settings(self) -> None:
        check_inherited_settings(ALPHA, (ALPHA, BETA), {"ALPHA_OMNI_CONFIG": "{}"})

    def test_activation_exports_settings_and_registers_plugin(self) -> None:
        registered: list[str] = []
        reducer = fake_reducer("alpha", registered)
        environ: dict[str, str] = {}
        activate_reducer(reducer, settings(True, threshold=0.5), environ, {"alpha_omni"})
        self.assertEqual(json.loads(environ["ALPHA_OMNI_CONFIG"]), {"enabled": True, "threshold": 0.5})
        self.assertEqual(registered, ["alpha"])

    def test_activation_requires_installed_and_allowed_plugin(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Install alpha-omni"):
            activate_reducer(ALPHA, settings(True), {}, set())
        with self.assertRaisesRegex(RuntimeError, "VLLM_PLUGINS excludes alpha_omni"):
            activate_reducer(ALPHA, settings(True), {"VLLM_PLUGINS": "other"}, {"alpha_omni"})

    def test_telemetry_must_exist_and_report_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "alpha.json"
            with self.assertRaisesRegex(RuntimeError, "telemetry missing"):
                read_reducer_telemetry(ALPHA, trace)
            trace.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                read_reducer_telemetry(ALPHA, trace)
            trace.write_text(json.dumps({"status": "passed", "steps": []}), encoding="utf-8")
            self.assertEqual(read_reducer_telemetry(ALPHA, trace), {"status": "passed", "steps": []})


if __name__ == "__main__":
    unittest.main()
