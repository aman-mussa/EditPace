from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

from editpace.backends import hooks  # noqa: E402
from editpace.backends.diffusers_backend import DiffusersBackend  # noqa: E402
from editpace.common import load_json  # noqa: E402

D0 = load_json(PACKAGE / "configs" / "qwen" / "d0.json")


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[str] = []


def fake_hook(key: str, stage: str, order: int, group: str | None = None):
    class _Hook(hooks.DiffusersHook):
        def setup(self, pipeline):
            pipeline.calls.append(f"setup:{self.key}")

        def reset(self):
            self.config.setdefault("_resets", []).append(self.key)

        def sample_metrics(self, request):
            return {self.key: {"seen": request}}

    _Hook.key, _Hook.stage, _Hook.order, _Hook.group = key, stage, order, group
    _Hook.models, _Hook.fields, _Hook.tags = hooks.QWEN, frozenset(), ()  # what register_hook requires
    return _Hook


class HookRegistryTest(unittest.TestCase):
    def register(self, cls):
        hooks.register_hook(cls)
        self.addCleanup(hooks.unregister_hook, cls.key)

    def test_hooks_run_in_stage_then_order(self) -> None:
        self.register(fake_hook("tk_late", "install", 5))
        self.register(fake_hook("tk_early", "prepare", 50))
        self.register(fake_hook("tk_mid", "install", 1))
        active = hooks.hooks_for({**D0, "tk_late": {}, "tk_early": {}, "tk_mid": {}})
        self.assertEqual([h.key for h in active], ["tk_early", "tk_mid", "tk_late"])

    def test_hooks_in_one_group_are_exclusive(self) -> None:
        self.register(fake_hook("tk_a", "install", 1, group="tk_group"))
        self.register(fake_hook("tk_b", "install", 2, group="tk_group"))
        self.register(fake_hook("tk_c", "install", 3, group="tk_other"))
        with self.assertRaisesRegex(ValueError, "tk_a and tk_b cannot be combined"):
            hooks.hooks_for({**D0, "tk_a": {}, "tk_b": {}})
        self.assertEqual(len(hooks.hooks_for({**D0, "tk_a": {}, "tk_c": {}})), 2)

    def test_unknown_hook_keys_are_ignored(self) -> None:
        self.assertEqual(hooks.hooks_for({**D0, "something_else": 1}), [])

    def test_builtin_hooks_keep_todays_order(self) -> None:
        order = [cls.key for cls in sorted(hooks.registered_hooks().values(),
                                           key=lambda c: (c.stage != "prepare", c.order))]
        self.assertEqual(order[:2], ["scheduler_overrides", "lora"])
        self.assertEqual(order[-1], "torch_compile")  # after every hook that wraps blocks

    def test_backend_installs_resets_and_reports_hooks(self) -> None:
        self.register(fake_hook("tk_probe", "install", 1))
        backend = DiffusersBackend({**D0, "tk_probe": {"x": 1}})
        backend._pipeline = FakePipeline()
        backend._hooks = hooks.hooks_for(backend.config)
        backend._setup_hooks("install")
        self.assertEqual(backend._pipeline.calls, ["setup:tk_probe"])
        report = backend._hook_report()
        for key in ("torch_compile", "lora", "tk_probe"):
            self.assertIn(key, report)
        self.assertIsNone(report["torch_compile"])
        self.assertEqual(report["tk_probe"], {"x": 1})
        backend._reset_hooks()
        self.assertEqual(backend.config["_resets"], ["tk_probe"])
        self.assertEqual(backend._hook_metrics("req"), {"tk_probe": {"seen": "req"}})

    def test_close_releases_hooks(self) -> None:
        # Controllers hold the transformer (one even the pipeline), so close() must drop them
        # or the runner's GPU cleanup check fails.
        self.register(fake_hook("tk_probe", "install", 1))
        backend = DiffusersBackend({**D0, "tk_probe": {}})
        backend._pipeline = FakePipeline()
        backend._hooks = hooks.hooks_for(backend.config)
        backend.close()
        self.assertEqual(backend._hooks, [])
        self.assertIsNone(backend._pipeline)


class HookDiscoveryTest(unittest.TestCase):
    def test_hooks_for_loads_method_files(self) -> None:
        # A new method registers its hook from its own method file; the backend must load them first.
        from unittest import mock

        with mock.patch.object(hooks, "_load_method_files") as load:
            hooks.hooks_for(dict(D0))
        load.assert_called_once_with()

    def test_method_files_register_the_builtin_hooks(self) -> None:
        hooks._load_method_files()
        self.assertLessEqual({"flow_solver", "q21_cache", "torch_compile", "lora"},
                             set(hooks.registered_hooks()))


if __name__ == "__main__":
    unittest.main()
