"""Acceleration methods ported to Qwen-Image-2.1: settings, evaluation accounting and variants (no GPU, no diffusers).

The schedules, the solvers and the cache hooks themselves run against diffusers 0.43 in
``tests/test_qwen21_ports_diffusers.py`` (skipped where diffusers lacks Qwen-Image-2.1).
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

from editpace.backends.hooks import FORWARD, hooks_for  # noqa: E402
from editpace.backends.qwen21_backend import check_forwards, computed_forwards, expected_forwards  # noqa: E402
from editpace.backends.qwen21_cache import Qwen21CacheSettings, taylorseer_full_steps  # noqa: E402
from editpace.backends.qwen21_solvers import SOLVERS, FlowSolverSettings, evaluations  # noqa: E402
from editpace.toolkit import method as tk  # noqa: E402

D0 = json.loads((PACKAGE / "configs" / "qwen21" / "d0.json").read_text(encoding="utf-8"))
PORTS = {"q21_solver", "q21_fbcache", "q21_taylorseer"}


def with_steps(config: dict, steps: int) -> dict:
    out = copy.deepcopy(config)
    out["sampling_params"]["num_inference_steps"] = steps
    return out


class SolverAccountingTest(unittest.TestCase):
    def test_evaluations_per_solver(self) -> None:
        self.assertEqual(SOLVERS, ("euler", "heun", "dpmpp_2m", "unipc"))
        self.assertEqual([evaluations("euler", 10), evaluations("dpmpp_2m", 8), evaluations("unipc", 6)], [10, 8, 6])
        # Heun evaluates twice per interval, except on the last one (to sigma = 0), which is an Euler step
        self.assertEqual([evaluations("heun", n) for n in (3, 4, 5, 7)], [5, 7, 9, 13])
        with self.assertRaisesRegex(ValueError, "rk4"):
            evaluations("rk4", 8)

    def test_solver_settings_are_checked_before_loading(self) -> None:
        self.assertEqual(FlowSolverSettings.from_config({"name": "unipc"}).name, "unipc")
        with self.assertRaisesRegex(ValueError, "rk4"):
            FlowSolverSettings.from_config({"name": "rk4"})
        with self.assertRaisesRegex(ValueError, "order"):
            FlowSolverSettings.from_config({"name": "unipc", "order": 3})
        with self.assertRaisesRegex(ValueError, "scheduler_overrides"):
            hooks_for({**D0, "flow_solver": {"name": "unipc"}, "scheduler_overrides": {"shift": 3.0}})
        with self.assertRaisesRegex(ValueError, "real_sampler"):
            hooks_for({**D0, "flow_solver": {"name": "unipc"}, "real_sampler": {"max_span": 12}})
        with self.assertRaisesRegex(ValueError, "q21_cache"):  # untested combination
            hooks_for({**D0, "flow_solver": {"name": "unipc"}, "q21_cache": {"kind": "first_block", "threshold": 0.1}})

    def test_the_backend_expects_the_solvers_evaluation_count(self) -> None:
        config = with_steps({**D0, "flow_solver": {"name": "heun"}}, 5)
        hooks = hooks_for(config)
        params = config["sampling_params"]
        self.assertEqual(expected_forwards(params, hooks), 9)
        check_forwards(params, 9, hooks)
        with self.assertRaisesRegex(RuntimeError, "implies 9"):
            check_forwards(params, 5, hooks)
        unipc = with_steps({**D0, "flow_solver": {"name": "unipc"}}, 8)
        self.assertEqual(expected_forwards(unipc["sampling_params"], hooks_for(unipc)), 8)
        self.assertEqual(expected_forwards(D0["sampling_params"]), 40)  # no hook: one forward per step


class CacheSettingsTest(unittest.TestCase):
    def test_taylorseer_full_steps_follow_the_diffusers_rule(self) -> None:
        # diffusers 0.43: computed while step < warmup, then every interval-th step from warmup + 1 on
        self.assertEqual(taylorseer_full_steps(40, 4, 3), [0, 1, 2] + list(range(4, 40, 4)))
        self.assertEqual(taylorseer_full_steps(40, 5, 3), [0, 1, 2, 4, 9, 14, 19, 24, 29, 34, 39])
        self.assertEqual(taylorseer_full_steps(40, 1, 3), list(range(40)))  # interval 1: nothing is forecast

    def test_cache_settings(self) -> None:
        fbc = Qwen21CacheSettings.from_config({"kind": "first_block", "threshold": 0.1})
        self.assertEqual((fbc.kind, fbc.threshold), ("first_block", 0.1))
        ts = Qwen21CacheSettings.from_config({"kind": "taylorseer_lite", "interval": 5})
        self.assertEqual((ts.interval, ts.warmup, ts.order), (5, 3, 1))
        for bad, message in (({"kind": "magcache"}, "kind"),
                             ({"kind": "first_block"}, "threshold"),
                             ({"kind": "first_block", "threshold": -0.1}, "threshold"),
                             ({"kind": "first_block", "threshold": 0.1, "interval": 4}, "interval"),
                             ({"kind": "taylorseer_lite", "interval": 0}, "interval"),
                             ({"kind": "taylorseer_lite", "interval": 4, "threshold": 0.1}, "threshold")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                Qwen21CacheSettings.from_config(bad)

    def test_cache_hook_wraps_the_forward_and_excludes_other_controllers(self) -> None:
        (hook,) = hooks_for({**D0, "q21_cache": {"kind": "first_block", "threshold": 0.1}})
        self.assertEqual((hook.key, hook.stage, hook.group), ("q21_cache", "install", FORWARD))


class ComputedForwardsTest(unittest.TestCase):
    def test_skipped_calls_are_not_counted_as_forwards(self) -> None:
        class Skipping:
            def skipped_calls(self) -> int:
                return 26

        class Plain:
            pass

        self.assertEqual(computed_forwards(40, [Plain()]), 40)
        self.assertEqual(computed_forwards(40, [Plain(), Skipping()]), 14)



def body(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in ("config_id", "toolkit")}


def variant_config(ref: str) -> dict:
    return body(tk.build_config(*tk.get_variant(ref)))


class PortedMethodsTest(unittest.TestCase):
    def test_ports_run_on_qwen21(self) -> None:
        methods = tk.all_methods("qwen21")
        self.assertLessEqual(PORTS, set(methods))
        for name in PORTS:
            with self.subTest(name):
                self.assertEqual((methods[name].model, methods[name].backend), ("qwen21", "diffusers_qwen21"))
                for variant in methods[name].variants:
                    hooks_for(tk.build_config(methods[name], variant))  # settings validate before any weights load

    def test_solver_variants_are_named_by_their_evaluations(self) -> None:
        solver = tk.all_methods("qwen21")["q21_solver"]
        seen = set()
        for variant in solver.variants:
            config = tk.build_config(solver, variant)
            name, steps = config["flow_solver"]["name"], config["sampling_params"]["num_inference_steps"]
            prefix, _, count = variant.name.rpartition("_")
            with self.subTest(variant.name):
                if count.startswith("e"):
                    self.assertEqual(evaluations(name, steps), int(count[1:]))
                    self.assertEqual(prefix, name.replace("_", ""))
                    seen.add((name, int(count[1:])))
        for name in ("unipc", "dpmpp_2m"):
            self.assertLessEqual({(name, e) for e in (6, 8, 10, 13)}, seen)
        self.assertLessEqual({("heun", e) for e in (7, 9, 13)}, seen)

    def test_solver_variants_change_only_the_solver_and_the_step_count(self) -> None:
        for ref in ("q21_solver:unipc_e8", "q21_solver:dpmpp2m_e10", "q21_solver:heun_e9"):
            with self.subTest(ref):
                config = variant_config(ref)
                steps = config["sampling_params"]["num_inference_steps"]
                expected = body(json.loads(json.dumps(D0)))
                expected["sampling_params"]["num_inference_steps"] = steps
                expected["flow_solver"] = config["flow_solver"]
                self.assertEqual(config, expected)

    def test_identity_variants_differ_from_a_measured_variant_in_one_field(self) -> None:
        euler = variant_config("q21_solver:euler_s10")
        self.assertEqual(euler, {**variant_config("q21_steps:s10"), "flow_solver": {"name": "euler"}})
        self.assertEqual(euler, {**variant_config("q21_solver:unipc_e10"), "flow_solver": {"name": "euler"}})
        for method, field, value in (("q21_fbcache", "threshold", 0.0), ("q21_taylorseer", "interval", 1)):
            with self.subTest(method):
                identity = variant_config(f"{method}:passthrough")
                measured = variant_config(f"{method}:{_measured(method)}")
                self.assertEqual(identity["q21_cache"][field], value)
                self.assertNotEqual(measured["q21_cache"][field], value)
                self.assertEqual({**identity, "q21_cache": {**identity["q21_cache"], field: None}},
                                 {**measured, "q21_cache": {**measured["q21_cache"], field: None}})

    def test_identity_variants_are_not_representative(self) -> None:
        for ref in ("q21_solver:euler_s10", "q21_fbcache:passthrough", "q21_taylorseer:passthrough"):
            with self.subTest(ref):
                self.assertFalse(tk.get_variant(ref)[1].representative)


def _measured(method: str) -> str:
    return tk.all_methods("qwen21")[method].representative.name


if __name__ == "__main__":
    unittest.main()
