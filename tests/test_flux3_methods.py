"""Acceleration methods ported to FLUX.3 Image Klein base: settings, forward accounting, backend wiring and variants.

No GPU and no diffusers. The hooks themselves (solver grid and arithmetic, FirstBlockCache with one state per guidance
branch, the guidance schedule) run against diffusers 0.43 on a tiny FLUX.3 transformer in
``tests/test_flux3_ports_diffusers.py``, which skips where diffusers lacks FLUX.3.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editpace.backends import flux3_hooks  # noqa: E402
from editpace.backends.flux3_backend import (CONFIG_KEYS, Flux3DiffusersBackend, check_config_keys,  # noqa: E402
                                                   check_forwards, expected_forwards)
from editpace.backends.flux3_hooks import (HOOK_KEYS, MODEL_KEYS, SOLVERS, CacheSettings,  # noqa: E402
                                                 GuidanceSchedule, SolverSettings, hooks_for)
from editpace.backends.hooks import registered_hooks  # noqa: E402
from editpace.flux3_captions import caption_record  # noqa: E402
from editpace.toolkit import method as tk  # noqa: E402
from test_flux3_backend import CAPTION, PUP, FakePipeline, cuda_patches, request  # noqa: E402

D0 = json.loads((PACKAGE / "configs" / "flux3" / "d0.json").read_text(encoding="utf-8"))
PORTS = ("f3_solver", "f3_fbcache", "f3_guidance")


def with_steps(config: dict, steps: int) -> dict:
    out = copy.deepcopy(config)
    out["sampling_params"]["num_inference_steps"] = steps
    return out


def body(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in ("config_id", "toolkit")}


class SettingsTest(unittest.TestCase):
    def test_the_backend_accepts_exactly_the_hook_keys(self) -> None:
        # the model-level hooks, first in HOOK_KEYS; the execution-level ones that follow are tested in
        # tests/test_flux3_stack.py. A rule, so a new model-level hook needs no edit here (flux3_hooks asserts
        # MODEL_KEYS == tuple(HOOKS) at import)
        self.assertLessEqual({"flow_solver", "f3_cache", "guidance_schedule"}, set(MODEL_KEYS))
        self.assertEqual(HOOK_KEYS[:len(MODEL_KEYS)], MODEL_KEYS)
        self.assertLessEqual(set(HOOK_KEYS), CONFIG_KEYS)
        for key, value in (("flow_solver", {"name": "unipc"}), ("f3_cache", {"kind": "first_block", "threshold": 0.1}),
                           ("guidance_schedule", {"guided_ranges": [[0, 10]]})):
            check_config_keys({**D0, key: value})
        with self.assertRaisesRegex(ValueError, "q21_cache"):  # the 2.1 hooks are not FLUX.3 hooks
            check_config_keys({**D0, "q21_cache": {"kind": "first_block", "threshold": 0.1}})

    def test_the_flux3_hooks_stay_out_of_the_shared_diffusers_registry(self) -> None:
        tk.all_methods()  # imports every method module and so every hook module
        for key in ("f3_cache", "guidance_schedule"):
            self.assertNotIn(key, registered_hooks())  # the 2511 and 2.1 backends would record them as null
        self.assertIsNot(registered_hooks().get("flow_solver"), flux3_hooks.FlowSolverHook)

    def test_solver_settings(self) -> None:
        self.assertEqual(SOLVERS, ("euler", "unipc"))
        self.assertEqual(SolverSettings.from_config({"name": "unipc"}).name, "unipc")
        for bad, message in (({"name": "dpmpp_2m"}, "dpmpp_2m"), ({"name": "heun"}, "heun"), ({}, "name"),
                             ({"name": "unipc", "order": 3}, "order"), ("unipc", "object")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                SolverSettings.from_config(bad)

    def test_cache_settings(self) -> None:
        self.assertEqual(CacheSettings.from_config({"kind": "first_block", "threshold": 0.12}).threshold, 0.12)
        self.assertEqual(CacheSettings.from_config({"kind": "first_block", "threshold": 0}).threshold, 0.0)
        for bad, message in (({"kind": "taylorseer_lite", "interval": 4}, "kind"),
                             ({"kind": "first_block"}, "threshold"),
                             ({"kind": "first_block", "threshold": -0.1}, "threshold"),
                             ({"kind": "first_block", "threshold": True}, "threshold"),
                             ({"kind": "first_block", "threshold": 0.1, "branches": "shared"}, "branches")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                CacheSettings.from_config(bad)

    def test_guidance_schedule_settings(self) -> None:
        schedule = GuidanceSchedule.from_config({"guided_ranges": [[40, 50], [0, 10]]}, 50)
        self.assertEqual(schedule.guided_ranges, ((0, 10), (40, 50)))
        self.assertEqual(schedule.guided_steps(), list(range(10)) + list(range(40, 50)))
        self.assertEqual(GuidanceSchedule.from_config({"guided_ranges": [[0, 50]]}, 50).guided_steps(),
                         list(range(50)))
        for bad, message in (({}, "guided_ranges"), ({"guided_ranges": []}, "guided_ranges"),
                             ({"guided_ranges": [[0, 51]]}, "0 <= start < end <= 50"),
                             ({"guided_ranges": [[5, 5]]}, "0 <= start < end"),
                             ({"guided_ranges": [[0, 10], [5, 20]]}, "overlap"),
                             ({"guided_ranges": [[0, 2.5]]}, "integer"),
                             ({"guided_ranges": [[0, 10]], "adaptive_gamma": 0.99}, "adaptive_gamma")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                GuidanceSchedule.from_config(bad, 50)

    def test_hooks_validate_before_any_weights_load(self) -> None:
        self.assertEqual(hooks_for(D0), [])
        (hook,) = hooks_for({**D0, "flow_solver": {"name": "unipc"}})
        self.assertEqual((hook.key, type(hook)), ("flow_solver", flux3_hooks.FlowSolverHook))
        (hook,) = hooks_for({**D0, "f3_cache": {"kind": "first_block", "threshold": 0.1}})
        self.assertIsInstance(hook, flux3_hooks.FirstBlockCacheHook)
        (hook,) = hooks_for({**D0, "guidance_schedule": {"guided_ranges": [[0, 10]]}})
        self.assertIsInstance(hook, flux3_hooks.GuidanceScheduleHook)
        with self.assertRaisesRegex(ValueError, "0 <= start < end <= 8"):  # ranges are checked against the steps
            hooks_for(with_steps({**D0, "guidance_schedule": {"guided_ranges": [[0, 10]]}}, 8))
        no_guidance = copy.deepcopy(D0)
        no_guidance["sampling_params"]["guidance_scale"] = 1.0
        with self.assertRaisesRegex(ValueError, "guidance_scale > 1"):
            hooks_for({**no_guidance, "guidance_schedule": {"guided_ranges": [[0, 10]]}})

    def test_no_two_hooks_combine(self) -> None:
        # untested combinations: the solver and the guidance schedule both depend on the step index, the cache on
        # the branch of every forward
        settings = {"flow_solver": {"name": "unipc"}, "f3_cache": {"kind": "first_block", "threshold": 0.1},
                    "guidance_schedule": {"guided_ranges": [[0, 10]]}}
        # one sample setting per model-level hook: a new hook adds its own line here (two such PRs keep both lines)
        self.assertEqual(set(settings), set(MODEL_KEYS), "give the new model-level hook a sample setting here")
        for first in MODEL_KEYS:
            for second in MODEL_KEYS:
                if first < second:
                    with self.subTest((first, second)), self.assertRaisesRegex(ValueError, "cannot be combined"):
                        hooks_for({**D0, first: settings[first], second: settings[second]})


class ForwardAccountingTest(unittest.TestCase):
    def test_two_forwards_per_step_unless_the_schedule_drops_the_negative_branch(self) -> None:
        params = D0["sampling_params"]
        self.assertEqual(expected_forwards(params), 100)
        for config in ({**D0, "flow_solver": {"name": "unipc"}}, {**D0, "f3_cache": {"kind": "first_block",
                                                                                    "threshold": 0.3}}):
            with self.subTest(sorted(set(config) - set(D0))):
                self.assertEqual(expected_forwards(params, hooks_for(config)), 100)  # the cache skips blocks, not calls
        hooks = hooks_for({**D0, "guidance_schedule": {"guided_ranges": [[0, 10], [45, 50]]}})
        self.assertEqual(expected_forwards(params, hooks), 65)
        check_forwards(params, 65, hooks)
        with self.assertRaisesRegex(RuntimeError, "implies 65"):
            check_forwards(params, 100, hooks)
        unipc = with_steps({**D0, "flow_solver": {"name": "unipc"}}, 8)
        self.assertEqual(expected_forwards(unipc["sampling_params"], hooks_for(unipc)), 16)


class FakeHook:
    """Stands in for a FLUX.3 hook: records when the backend calls it."""

    key = "guidance_schedule"

    def __init__(self, events: list) -> None:
        self.events = events

    def setup(self, pipeline) -> None:
        # the backend checks the loaded scheduler and guider before a hook may replace them
        self.events.append(("setup", pipeline.guider.config["guidance_scale"]))
        pipeline.guider = mock.Mock(config={"replaced": True})

    def reset(self) -> None:
        self.events.append("reset")

    def expected_forwards(self, steps: int) -> int:
        return steps  # the fake pipeline below calls the transformer once per step

    def sample_metrics(self, request) -> dict:
        self.events.append("metrics")
        return {self.key: {"guided_steps": []}}

    def describe(self) -> dict:
        return {"described": True}


class BackendWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        cache = Path(self.tmp.name) / "captions"
        cache.mkdir()
        entry = {"sample_id": "gedit-0031", "instruction": "背景换成夜景的都市"}
        line = json.dumps(caption_record(entry, caption=CAPTION, tokens=235, seconds=10.864, upsampler=PUP),
                          ensure_ascii=False)
        (cache / "screen.jsonl").write_text(line + "\n", "utf-8")
        self.config = {**copy.deepcopy(D0), "caption_cache": str(cache),
                       "guidance_schedule": {"guided_ranges": [[0, 10]]}}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hooks_are_set_up_after_the_checks_and_reset_before_every_sample(self) -> None:
        events: list = []
        pipeline = FakePipeline(branches=1)
        backend = Flux3DiffusersBackend(self.config)
        with mock.patch.object(flux3_hooks, "hooks_for", return_value=[FakeHook(events)]) as make, \
                mock.patch.object(Flux3DiffusersBackend, "_load_pipeline", return_value=pipeline), cuda_patches():
            metadata = backend.initialize()
        make.assert_called_once_with(self.config)
        self.assertEqual(events, [("setup", 3.5)])
        self.assertEqual(metadata["guidance_schedule"], {"described": True})
        self.assertEqual((metadata["flow_solver"], metadata["f3_cache"]), (None, None))
        self.assertEqual(metadata["guider_config"]["guidance_scale"], 3.5)  # what was checked, before the hook
        with cuda_patches():
            output = backend.generate(request())
            backend.generate(request())
        self.assertEqual(events, [("setup", 3.5), "reset", "metrics", "reset", "metrics"])
        self.assertEqual(output.metrics["guidance_schedule"], {"guided_steps": []})
        self.assertEqual(output.metrics["transformer_forwards"], 50)

    def test_hook_settings_fail_before_the_weights_load(self) -> None:
        config = {**self.config, "guidance_schedule": {"guided_ranges": [[0, 60]]}}
        with mock.patch.object(Flux3DiffusersBackend, "_load_pipeline") as load, \
                self.assertRaisesRegex(ValueError, "0 <= start < end <= 50"):
            Flux3DiffusersBackend(config).initialize()
        load.assert_not_called()

    def test_without_hooks_the_backend_is_unchanged(self) -> None:
        config = {k: v for k, v in self.config.items() if k != "guidance_schedule"}
        backend = Flux3DiffusersBackend(config)
        with mock.patch.object(Flux3DiffusersBackend, "_load_pipeline", return_value=FakePipeline()), cuda_patches():
            metadata = backend.initialize()
            metrics = backend.generate(request()).metrics
        self.assertEqual({key: metadata[key] for key in HOOK_KEYS}, dict.fromkeys(HOOK_KEYS))
        self.assertEqual(metrics["transformer_forwards"], 100)
        self.assertFalse(set(HOOK_KEYS) & set(metrics))


def variant_config(ref: str) -> dict:
    return body(tk.build_config(*tk.get_variant(ref)))


class PortedMethodsTest(unittest.TestCase):
    def test_the_ports_run_on_flux3_and_validate_before_loading(self) -> None:
        methods = tk.all_methods("flux3")
        self.assertLessEqual(set(PORTS), set(methods))
        for name in PORTS:
            with self.subTest(name):
                self.assertEqual((methods[name].model, methods[name].backend), ("flux3", "diffusers_flux3"))
                for variant in methods[name].variants:
                    config = tk.build_config(methods[name], variant)
                    check_config_keys(config)
                    hooks_for(config)

    def test_every_variant_is_d0_plus_one_hook_and_at_most_a_step_count(self) -> None:
        for name in PORTS:
            for variant in tk.all_methods("flux3")[name].variants:
                with self.subTest(f"{name}:{variant.name}"):
                    config = variant_config(f"{name}:{variant.name}")
                    (key,) = set(config) - set(D0)
                    self.assertIn(key, HOOK_KEYS)
                    expected = body(copy.deepcopy(D0))
                    expected["sampling_params"]["num_inference_steps"] = config["sampling_params"][
                        "num_inference_steps"]
                    self.assertEqual({k: v for k, v in config.items() if k != key}, expected)
                    if name != "f3_solver":
                        self.assertEqual(config["sampling_params"], D0["sampling_params"])

    def test_solver_variants_are_unipc_by_evaluations_plus_the_euler_identity(self) -> None:
        solver = tk.all_methods("flux3")["f3_solver"]
        names = {v.name: variant_config(f"f3_solver:{v.name}") for v in solver.variants}
        self.assertEqual(sorted(names), sorted(["unipc_e12", "unipc_e10", "unipc_e8", "unipc_e6", "euler_s10"]))
        self.assertEqual(solver.representative.name, "unipc_e8")
        for name, config in names.items():
            with self.subTest(name):
                steps = config["sampling_params"]["num_inference_steps"]
                self.assertEqual(config["flow_solver"], {"name": name.split("_")[0]})
                self.assertEqual(steps, int(name.split("_")[1][1:]))
        # the identity check runs Euler's own update on the hook path: it must equal f3_steps:s10 pixel for pixel
        identity = names["euler_s10"]
        self.assertEqual({k: v for k, v in identity.items() if k != "flow_solver"}, variant_config("f3_steps:s10"))

    def test_cache_variants_span_thresholds_and_include_the_passthrough(self) -> None:
        cache = tk.all_methods("flux3")["f3_fbcache"]
        thresholds = {}
        for variant in cache.variants:
            settings = variant_config(f"f3_fbcache:{variant.name}")["f3_cache"]
            self.assertEqual(settings["kind"], "first_block")
            thresholds[variant.name] = settings["threshold"]
        self.assertEqual(thresholds.pop("passthrough"), 0.0)  # every step computed: identity check against f3_d0
        self.assertGreaterEqual(len(thresholds), 4)
        for name, threshold in thresholds.items():
            self.assertEqual(name, f"t{round(threshold * 100):03d}")
            self.assertGreater(threshold, 0)
        self.assertIn(cache.representative.name, thresholds)

    def test_guidance_variants_truncate_the_negative_branch_and_include_the_passthrough(self) -> None:
        guidance = tk.all_methods("flux3")["f3_guidance"]
        ranges = {v.name: variant_config(f"f3_guidance:{v.name}")["guidance_schedule"]["guided_ranges"]
                  for v in guidance.variants}
        self.assertEqual(ranges.pop("passthrough"), [[0, 50]])  # every step guided: identity check against f3_d0
        self.assertEqual(ranges, {f"first{k}": [[0, k]] for k in (25, 15, 10, 5)})
        self.assertEqual(guidance.representative.name, "first10")

    def test_identity_variants_are_not_representative(self) -> None:
        for ref in ("f3_solver:euler_s10", "f3_fbcache:passthrough", "f3_guidance:passthrough"):
            method, variant = tk.get_variant(ref)
            self.assertFalse(variant.representative, ref)


class StepReductionTest(unittest.TestCase):
    def test_six_and_five_steps_are_added_after_the_registered_counts(self) -> None:
        steps = tk.all_methods("flux3")["f3_steps"]
        self.assertEqual([v.name for v in steps.variants],
                         ["s40", "s32", "s25", "s20", "s16", "s12", "s10", "s8", "s6", "s5"])
        self.assertEqual(steps.representative.name, "s20")
        for n in (6, 5):
            self.assertEqual(variant_config(f"f3_steps:s{n}"), body(with_steps({**D0, "config_id": "x"}, n)))



if __name__ == "__main__":
    unittest.main()
