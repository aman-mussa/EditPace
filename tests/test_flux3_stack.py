"""Execution-level factors on FLUX.3 and Qwen-Image-2.1: settings, combination rules, backend wiring and variants.

No GPU and no diffusers. The hooks themselves (the per-mode block cache, one GPU per guidance branch, regional
compilation) run against diffusers 0.43 on a tiny FLUX.3 transformer in ``tests/test_flux3_stack_diffusers.py``,
which skips where diffusers lacks FLUX.3.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editpace.backends import compile_hook, flux3_hooks, flux3_runtime  # noqa: E402
from editpace.backends.flux3_backend import (CONFIG_KEYS, Flux3DiffusersBackend, ForwardCounter,  # noqa: E402
                                                   check_backend_kwargs, check_config_keys, expected_forwards,
                                                   expected_sigmas)
from editpace.backends.flux3_hooks import HOOK_KEYS, MODEL_KEYS, hooks_for  # noqa: E402
from editpace.backends.flux3_runtime import (EXECUTION_KEYS, BranchParallelSettings,  # noqa: E402
                                                   ModeCacheSettings)
from editpace.backends.hooks import hooks_for as shared_hooks_for  # noqa: E402
from editpace.backends.hooks import registered_hooks  # noqa: E402
from editpace.common import configured_gpu_count  # noqa: E402
from editpace.flux3_captions import caption_record  # noqa: E402
from editpace.toolkit import method as tk  # noqa: E402
from test_flux3_backend import CAPTION, PUP, FakePipeline, FakeTransformer, cuda_patches, denoise_step_call  # noqa: E402
from test_flux3_backend import request  # noqa: E402

D0 = json.loads((PACKAGE / "configs" / "flux3" / "d0.json").read_text(encoding="utf-8"))
Q21 = json.loads((PACKAGE / "configs" / "qwen21" / "d0.json").read_text(encoding="utf-8"))
COMPILE = {"mode": "regional", "fullgraph": True, "dynamic": True}
CACHE = {"modes": ["text", "reference"]}
BRANCH = {"devices": 2}
TWO_GPUS = {"torch_dtype": "bfloat16", "vae_dtype": "float32", "num_gpus": 2}


def body(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in ("config_id", "toolkit")}


def with_steps(config: dict, steps: int) -> dict:
    out = copy.deepcopy(config)
    out["sampling_params"]["num_inference_steps"] = steps
    return out


def branch_config(**extra) -> dict:
    return {**copy.deepcopy(D0), "backend_kwargs": dict(TWO_GPUS), "f3_branch_parallel": dict(BRANCH), **extra}


class SettingsTest(unittest.TestCase):
    def test_execution_keys_follow_the_model_keys_in_setup_order(self) -> None:
        self.assertLessEqual({"flow_solver", "f3_cache", "guidance_schedule"}, set(MODEL_KEYS))  # a new one may follow
        # the replica must exist before its blocks are wrapped, and both must be wrapped before they are compiled
        self.assertEqual(EXECUTION_KEYS, ("f3_branch_parallel", "f3_mode_cache", "torch_compile"))
        self.assertEqual(HOOK_KEYS, MODEL_KEYS + EXECUTION_KEYS)
        self.assertLessEqual(set(HOOK_KEYS), CONFIG_KEYS)

    def test_the_flux3_compile_hook_is_not_the_shared_one(self) -> None:
        tk.all_methods()
        (hook,) = hooks_for({**D0, "torch_compile": dict(COMPILE)})
        self.assertIsInstance(hook, compile_hook.CompileHook)  # same settings and accounting
        self.assertIsNot(type(hook), registered_hooks()["torch_compile"])  # but compiles every transformer copy
        for key in ("f3_mode_cache", "f3_branch_parallel"):
            self.assertNotIn(key, registered_hooks())

    def test_mode_cache_settings(self) -> None:
        self.assertEqual(ModeCacheSettings.from_config(CACHE).modes, ("text", "reference"))
        self.assertEqual(ModeCacheSettings.from_config({"modes": ["reference", "text"]}).modes, ("text", "reference"))
        self.assertEqual(ModeCacheSettings.from_config({"modes": ["text"]}).modes, ("text",))
        for bad, message in (({"modes": ["image"]}, "image"),  # the target image is modulated by the timestep
                             ({"modes": []}, "modes"), ({}, "modes"), ({"modes": "text"}, "modes"),
                             ({"modes": ["text", "text"]}, "twice"), ({**CACHE, "verify": True}, "verify"),
                             (["text"], "object")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                ModeCacheSettings.from_config(bad)

    def test_branch_parallel_settings(self) -> None:
        self.assertEqual(BranchParallelSettings.from_config(BRANCH).devices, 2)
        for bad, message in (({"devices": 4}, "devices"), ({}, "devices"), ({"devices": True}, "devices"),
                             ({"devices": 2, "batch": True}, "batch"), ("two", "object")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                BranchParallelSettings.from_config(bad)

    def test_branch_parallel_needs_two_gpus_and_a_guidance_branch(self) -> None:
        kinds = [type(h) for h in hooks_for(branch_config())]
        self.assertEqual(kinds, [flux3_runtime.BranchParallelHook])
        with self.assertRaisesRegex(ValueError, "num_gpus"):
            hooks_for({**D0, "f3_branch_parallel": dict(BRANCH)})
        with self.assertRaisesRegex(ValueError, "num_gpus"):  # two GPUs without anything to put on the second
            hooks_for({**D0, "backend_kwargs": dict(TWO_GPUS)})
        no_guidance = branch_config()
        no_guidance["sampling_params"]["guidance_scale"] = 1.0
        with self.assertRaisesRegex(ValueError, "guidance_scale > 1"):
            hooks_for(no_guidance)

    def test_the_backend_accepts_a_second_gpu_only_as_num_gpus_2(self) -> None:
        check_backend_kwargs(dict(TWO_GPUS))
        for value in (1, 3, 4, "2", True):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "num_gpus"):
                check_backend_kwargs({**TWO_GPUS, "num_gpus": value})
        self.assertEqual(configured_gpu_count(branch_config()), 2)  # the toolkit schedules two GPUs for it

    def test_compile_settings_are_the_shared_ones(self) -> None:
        (hook,) = hooks_for({**D0, "torch_compile": dict(COMPILE)})
        self.assertEqual(hook.describe()["mode"], "regional")
        for bad, message in (({**COMPILE, "mode": "full"}, "regional"), ({**COMPILE, "backend": "eager"}, "backend")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                hooks_for({**D0, "torch_compile": bad})


class CombinationTest(unittest.TestCase):
    def test_execution_hooks_combine_in_setup_order(self) -> None:
        config = branch_config(torch_compile=dict(COMPILE), f3_mode_cache=dict(CACHE))
        hooks = hooks_for(config)
        self.assertEqual([h.key for h in hooks], list(EXECUTION_KEYS))
        contexts = {id(h.context) for h in hooks}
        self.assertEqual(len(contexts), 1)  # one shared list of transformer copies
        self.assertEqual([h.key for h in hooks_for({**D0, "f3_mode_cache": dict(CACHE),
                                                    "torch_compile": dict(COMPILE)})],
                         ["f3_mode_cache", "torch_compile"])

    def test_no_execution_hook_combines_with_a_model_level_hook(self) -> None:
        # the model-level hooks were each tested alone; FirstBlockCache and the guidance schedule both depend on the
        # branch of every call, the solver on the step index
        model = {"flow_solver": {"name": "unipc"}, "f3_cache": {"kind": "first_block", "threshold": 0.1},
                 "guidance_schedule": {"guided_ranges": [[0, 10]]}}
        execution = {"f3_mode_cache": dict(CACHE), "torch_compile": dict(COMPILE)}
        for first, setting in model.items():
            for second, other in execution.items():
                with self.subTest((first, second)), self.assertRaisesRegex(ValueError, "cannot be combined"):
                    hooks_for({**D0, first: setting, second: other})
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            hooks_for(branch_config(guidance_schedule={"guided_ranges": [[0, 10]]}))

    def test_execution_hooks_do_not_change_the_forward_count(self) -> None:
        config = branch_config(torch_compile=dict(COMPILE), f3_mode_cache=dict(CACHE))
        self.assertEqual(expected_forwards(config["sampling_params"], hooks_for(config)), 100)
        eight = with_steps(config, 8)
        self.assertEqual(expected_forwards(eight["sampling_params"], hooks_for(eight)), 16)


class ForwardCounterTest(unittest.TestCase):
    def test_the_counter_counts_every_transformer_copy(self) -> None:
        primary, replica = FakeTransformer(), FakeTransformer()
        counter = ForwardCounter(primary, replica)
        denoise_step_call(primary)
        denoise_step_call(replica)
        denoise_step_call(replica)
        self.assertEqual(counter.count, 3)
        counter.remove()
        denoise_step_call(replica)
        self.assertEqual(counter.count, 3)


class FakeReplicaHook:
    """Stands in for the branch-parallel hook: puts every second call on its own transformer copy."""

    key = "f3_branch_parallel"

    def __init__(self) -> None:
        self.replica = FakeTransformer()

    def setup(self, pipeline) -> None:
        pipeline.replica = self.replica

    def extra_transformers(self) -> list:
        return [self.replica]

    def reset(self) -> None:
        pass

    def sample_metrics(self, request) -> dict:
        return {self.key: {"remote_forwards": 50}}

    def describe(self) -> dict:
        return {"devices": 2}


class SplitPipeline(FakePipeline):
    """Conditional calls on the pipeline's transformer, negative ones on the replica the hook installed."""

    def __call__(self, output=None, **kwargs):
        steps = kwargs["num_inference_steps"]
        self.scheduler.sigmas = torch.tensor(expected_sigmas(steps, self.scheduler.config["shift"]))
        for _ in range(steps):
            denoise_step_call(self.transformer)
            denoise_step_call(self.replica)
        return [Image.new("RGB", (kwargs["width"], kwargs["height"]))]


class BackendWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        cache = Path(self.tmp.name) / "captions"
        cache.mkdir()
        entry = {"sample_id": "gedit-0031", "instruction": "背景换成夜景的都市"}
        line = json.dumps(caption_record(entry, caption=CAPTION, tokens=235, seconds=10.864, upsampler=PUP),
                          ensure_ascii=False)
        (cache / "screen.jsonl").write_text(line + "\n", "utf-8")
        self.config = {**branch_config(), "caption_cache": str(cache)}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_calls_on_the_replica_count_as_transformer_forwards(self) -> None:
        hook = FakeReplicaHook()
        backend = Flux3DiffusersBackend(self.config)
        with mock.patch.object(flux3_hooks, "hooks_for", return_value=[hook]), \
                mock.patch.object(Flux3DiffusersBackend, "_load_pipeline", return_value=SplitPipeline()), \
                cuda_patches():
            metadata = backend.initialize()
            metrics = backend.generate(request()).metrics
        self.assertEqual(metrics["transformer_forwards"], 100)  # 50 on each copy: the check of 2 per step passes
        self.assertEqual(metrics["f3_branch_parallel"], {"remote_forwards": 50})
        self.assertEqual(metadata["f3_branch_parallel"], {"devices": 2})
        self.assertEqual((metadata["f3_mode_cache"], metadata["torch_compile"]), (None, None))

    def test_without_the_replica_the_negative_calls_are_missing(self) -> None:
        hook = FakeReplicaHook()
        hook.extra_transformers = lambda: []
        backend = Flux3DiffusersBackend(self.config)
        with mock.patch.object(flux3_hooks, "hooks_for", return_value=[hook]), \
                mock.patch.object(Flux3DiffusersBackend, "_load_pipeline", return_value=SplitPipeline()), \
                cuda_patches():
            backend.initialize()
            with self.assertRaisesRegex(RuntimeError, "50 transformer forwards"):
                backend.generate(request())

    def test_hook_settings_fail_before_the_weights_load(self) -> None:
        config = {**self.config, "f3_mode_cache": {"modes": ["image"]}}
        with mock.patch.object(Flux3DiffusersBackend, "_load_pipeline") as load, \
                self.assertRaisesRegex(ValueError, "image"):
            Flux3DiffusersBackend(config).initialize()
        load.assert_not_called()


class CompileAccountingTest(unittest.TestCase):
    """Compile time must stay out of the timed samples: every sample records how many graphs it compiled."""

    @classmethod
    def setUpClass(cls) -> None:
        # torch >= 2.14 creates the inductor cache directory when torch._dynamo is first imported: here, a folder of
        # this class's own
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        patch = mock.patch.dict(os.environ, {compile_hook.CACHE_ENV: folder.name})
        patch.start()
        cls.addClassCleanup(patch.stop)
        import torch._dynamo  # noqa: F401

    def test_the_inductor_cache_folder_is_reported_and_left_alone(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop(compile_hook.CACHE_ENV, None)
            self.assertIsNone(compile_hook.prepare_compiler())
            self.assertNotIn(compile_hook.CACHE_ENV, os.environ)
        with mock.patch.dict(os.environ, {compile_hook.CACHE_ENV: "/elsewhere"}):
            self.assertEqual(compile_hook.prepare_compiler(), "/elsewhere")

    def test_hitting_the_recompile_limit_fails_instead_of_falling_back_to_eager(self) -> None:
        import torch._dynamo

        if not hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
            self.skipTest("torch < 2.6 has no fail_on_recompile_limit_hit")
        with mock.patch.object(torch._dynamo.config, "fail_on_recompile_limit_hit", False), \
                mock.patch.dict(os.environ, {compile_hook.CACHE_ENV: "/elsewhere/x"}):
            compile_hook.prepare_compiler()
            self.assertTrue(torch._dynamo.config.fail_on_recompile_limit_hit)

    def test_sizes_that_happen_to_be_equal_get_their_own_symbols(self) -> None:
        # duck shaping gives every input size of the same value one symbol: a sequence length equal to the hidden size
        # (3072 tokens, e.g. a 768 x 1024 reference image) would share its symbol, the weights pin it to 3072 and every
        # later sample would recompile (seen on the tiny model, where 32 tokens met hidden size 32)
        try:
            import torch.fx.experimental._config as fx_config
        except ImportError:
            self.skipTest("torch < 2.6")
        with mock.patch.object(fx_config, "use_duck_shape", True), \
                mock.patch.dict(os.environ, {compile_hook.CACHE_ENV: "/elsewhere/x"}):
            compile_hook.prepare_compiler()
            self.assertFalse(fx_config.use_duck_shape)

    def test_each_sample_records_the_graphs_it_compiled(self) -> None:
        from torch._dynamo.utils import counters

        (hook,) = shared_hooks_for({**Q21, "torch_compile": {"mode": "regional", "fullgraph": False,
                                                             "dynamic": True}})
        with mock.patch.dict(counters, clear=False):
            counters["stats"]["unique_graphs"] = 5
            hook.reset()
            counters["stats"]["unique_graphs"] = 8  # the warm-up sample compiled three graphs
            self.assertEqual(hook.sample_metrics(None), {"torch_compile": {"graphs_compiled": 3}})
            hook.reset()
            self.assertEqual(hook.sample_metrics(None), {"torch_compile": {"graphs_compiled": 0}})

    def test_the_qwen21_hook_compiles_the_transformer_once_with_the_settings(self) -> None:
        calls = []
        pipeline = mock.Mock()
        pipeline.transformer.compile_repeated_blocks.side_effect = lambda **kw: calls.append(kw)
        setting = {"mode": "regional", "fullgraph": False, "dynamic": True}
        (hook,) = shared_hooks_for({**Q21, "torch_compile": setting})
        with mock.patch.dict(os.environ, {compile_hook.CACHE_ENV: "/elsewhere/x"}):
            hook.setup(pipeline)
        self.assertEqual(calls, [{"fullgraph": False, "dynamic": True}])
        self.assertEqual(hook.describe(), setting)


def variant_config(ref: str) -> dict:
    return body(tk.build_config(*tk.get_variant(ref)))


class Flux3VariantsTest(unittest.TestCase):
    def test_single_factors_at_50_steps(self) -> None:
        method = tk.all_methods("flux3")["f3_exec"]
        self.assertEqual((method.axis, method.backend), ("runtime", "diffusers_flux3"))
        expected = {"compile": {"torch_compile": COMPILE}, "mode_cache": {"f3_mode_cache": CACHE},
                    "branch2": {"f3_branch_parallel": BRANCH, "backend_kwargs": TWO_GPUS}}
        self.assertEqual([v.name for v in method.variants], list(expected))
        for name, patch in expected.items():
            with self.subTest(name):
                self.assertEqual(variant_config(f"f3_exec:{name}"), {**body(D0), **patch})

    def test_stacks_at_the_step_reduction_limit(self) -> None:
        method = tk.all_methods("flux3")["f3_stack"]
        self.assertEqual(method.representative.name, "s8_compile_cache_branch2")
        expected = {"s8_compile": {"torch_compile": COMPILE},
                    "s8_compile_cache": {"torch_compile": COMPILE, "f3_mode_cache": CACHE},
                    "s8_compile_branch2": {"torch_compile": COMPILE, "f3_branch_parallel": BRANCH,
                                           "backend_kwargs": TWO_GPUS},
                    "s8_compile_cache_branch2": {"torch_compile": COMPILE, "f3_mode_cache": CACHE,
                                                 "f3_branch_parallel": BRANCH, "backend_kwargs": TWO_GPUS}}
        self.assertEqual([v.name for v in method.variants], list(expected))
        for name, patch in expected.items():
            with self.subTest(name):
                self.assertEqual(variant_config(f"f3_stack:{name}"), {**body(with_steps(D0, 8)), **patch})
                # without its execution keys a stack is exactly the eager 8-step run it is compared with
                plain = {k: v for k, v in variant_config(f"f3_stack:{name}").items() if k not in EXECUTION_KEYS}
                plain["backend_kwargs"] = {k: v for k, v in plain["backend_kwargs"].items() if k != "num_gpus"}
                self.assertEqual(plain, variant_config("f3_steps:s8"))

    def test_every_new_variant_validates_before_loading(self) -> None:
        for name in ("f3_exec", "f3_stack"):
            for variant in tk.all_methods("flux3")[name].variants:
                with self.subTest(f"{name}:{variant.name}"):
                    config = tk.build_config(tk.all_methods("flux3")[name], variant)
                    check_config_keys(config)
                    check_backend_kwargs(config["backend_kwargs"])
                    hooks = hooks_for(config)
                    self.assertEqual(expected_forwards(config["sampling_params"], hooks),
                                     2 * config["sampling_params"]["num_inference_steps"])
                    self.assertEqual(configured_gpu_count(config), 2 if "f3_branch_parallel" in config else 1)


class Qwen21VariantsTest(unittest.TestCase):
    def test_compile_on_the_baseline_and_the_equivalent_fast_configurations(self) -> None:
        method = tk.all_methods("qwen21")["q21_stack"]
        self.assertEqual((method.axis, method.backend), ("runtime", "diffusers_qwen21"))
        self.assertEqual(method.representative.name, "s10_compile")
        setting = {"mode": "regional", "fullgraph": False, "dynamic": True}
        bases = {"compile": "q21_d0:default", "s10_compile": "q21_steps:s10", "turbo_compile": "q21_turbo:default",
                  "unipc_e8_compile": "q21_solver:unipc_e8"}
        self.assertEqual([v.name for v in method.variants], list(bases))
        for name, base in bases.items():
            with self.subTest(name):
                config = variant_config(f"q21_stack:{name}")
                self.assertEqual(config, {**variant_config(base), "torch_compile": setting})
                (hook,) = [h for h in shared_hooks_for(tk.build_config(*tk.get_variant(f"q21_stack:{name}")))
                           if h.key == "torch_compile"]
                self.assertEqual(hook.describe(), setting)


if __name__ == "__main__":
    unittest.main()
