"""The diffusers_qwen21 backend: call arguments, config checks and per-sample metrics (no GPU, no diffusers)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editpace.backends import compile_hook, create_backend  # noqa: E402
from editpace.backends.qwen21_backend import (  # noqa: E402
    ForwardCounter,
    Qwen21DiffusersBackend,
    check_backend_kwargs,
    check_forwards,
    check_schedule,
    default_size,
    pipeline_call_kwargs,
)
from editpace.backends.hooks import hooks_for  # noqa: E402
from editpace.common import load_json  # noqa: E402
from editpace.contracts import InferenceRequest, validate_benchmark_config  # noqa: E402
from helpers import env_folder  # noqa: E402

D0 = load_json(PACKAGE / "configs" / "qwen21" / "d0.json")


class FakeImage:
    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)


def request(width: int = 928, height: int = 1120) -> InferenceRequest:
    return InferenceRequest(sample_id="gedit-0036", instruction="把背景换成足球场", input_image=FakeImage(480, 576),
                            input_path=Path("input.png"), seed=7, width=width, height=height)


class CallArgumentsTest(unittest.TestCase):
    def test_default_call_has_no_guidance_branch(self) -> None:
        generator = object()
        kwargs = pipeline_call_kwargs(D0["sampling_params"], request(), generator)
        self.assertEqual(set(kwargs), {"prompt", "image", "generator", "height", "width", "num_inference_steps",
                                       "use_kv_cache", "output_resolution", "output_type"})
        self.assertEqual((kwargs["num_inference_steps"], kwargs["use_kv_cache"], kwargs["output_resolution"]),
                         (40, True, 1024))
        self.assertEqual((kwargs["width"], kwargs["height"]), (928, 1120))
        self.assertIs(kwargs["generator"], generator)

    def test_guidance_needs_a_negative_prompt(self) -> None:
        params = {**D0["sampling_params"], "true_cfg_scale": 4.0}
        with self.assertRaisesRegex(ValueError, "negative_prompt"):
            pipeline_call_kwargs(params, request(), None)
        kwargs = pipeline_call_kwargs({**params, "negative_prompt": " "}, request(), None)
        self.assertEqual((kwargs["true_cfg_scale"], kwargs["negative_prompt"]), (4.0, " "))

    def test_a_negative_prompt_without_guidance_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "true_cfg_scale"):
            pipeline_call_kwargs({**D0["sampling_params"], "negative_prompt": " "}, request(), None)

    def test_unknown_sampling_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "guidance_scale"):
            pipeline_call_kwargs({**D0["sampling_params"], "guidance_scale": 1.0}, request(), None)

    def test_only_bfloat16_and_known_backend_kwargs(self) -> None:
        check_backend_kwargs({"torch_dtype": "bfloat16"})
        with self.assertRaisesRegex(ValueError, "enable_pipeline_profiler"):  # the stage profiler is 2511-specific
            check_backend_kwargs({"torch_dtype": "bfloat16", "enable_pipeline_profiler": True})
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            check_backend_kwargs({"torch_dtype": "float16"})
        with self.assertRaisesRegex(ValueError, "offload"):
            check_backend_kwargs({"torch_dtype": "bfloat16", "offload": True})


class MetricsTest(unittest.TestCase):
    def test_default_size_of_the_model(self) -> None:
        self.assertEqual(default_size((480, 576), 1024), (928, 1120))
        self.assertEqual(default_size((416, 672), 1024), (800, 1312))
        self.assertEqual(default_size((512, 512), 1024), (1024, 1024))

    def test_forward_counter_counts_transformer_calls(self) -> None:
        class FakeTransformer:
            def forward(self, value):
                return value + 1

        transformer = FakeTransformer()
        counter = ForwardCounter(transformer)
        self.assertEqual([transformer.forward(1) for _ in range(3)], [2, 2, 2])
        self.assertEqual(counter.count, 3)
        counter.reset()
        transformer.forward(1)
        self.assertEqual(counter.count, 1)


class StepCountTest(unittest.TestCase):
    def test_each_run_computes_the_configured_number_of_forwards(self) -> None:
        params = D0["sampling_params"]
        check_forwards(params, 40)
        check_forwards({**params, "num_inference_steps": 20}, 20)
        check_forwards({**params, "true_cfg_scale": 4.0, "negative_prompt": " "}, 80)  # two branches per step
        with self.assertRaisesRegex(RuntimeError, "40 transformer forwards"):
            check_forwards({**params, "num_inference_steps": 20}, 40)

    def test_a_schedule_saved_in_the_checkpoint_must_match_the_step_count(self) -> None:
        check_schedule(None, 20)  # the base checkpoint has no saved schedule: num_inference_steps applies
        check_schedule([1.0, 0.97, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1], 8)  # Turbo saves 8 sigmas
        with self.assertRaisesRegex(ValueError, "8 steps"):
            check_schedule([1.0, 0.97, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1], 20)


class RegistrationTest(unittest.TestCase):
    def test_factory_and_contract_accept_the_backend(self) -> None:
        validate_benchmark_config(D0)
        self.assertEqual(D0["backend"], "diffusers_qwen21")
        self.assertEqual(D0["model_path"], "Qwen/Qwen-Image-2.1")
        backend = create_backend(D0)
        self.assertIsInstance(backend, Qwen21DiffusersBackend)
        self.assertEqual(backend.name, "diffusers_qwen21")


class CompileHookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # torch >= 2.14 creates inductor's cache folder on the first import of torch._dynamo
        env_folder(compile_hook.CACHE_ENV, cls.addClassCleanup)

    def test_regional_compile_calls_compile_repeated_blocks(self) -> None:
        class FakeTransformer:
            def __init__(self) -> None:
                self.calls = []

            def compile_repeated_blocks(self, **kwargs):
                self.calls.append(kwargs)

        class FakePipeline:
            transformer = FakeTransformer()

        setting = {"mode": "regional", "fullgraph": True, "dynamic": False}
        (hook,) = hooks_for({**D0, "torch_compile": setting})
        pipeline = FakePipeline()
        hook.setup(pipeline)
        self.assertEqual(pipeline.transformer.calls, [{"fullgraph": True, "dynamic": False}])
        self.assertEqual((hook.stage, hook.describe()), ("install", setting))

    def test_unknown_compile_settings_are_rejected_before_loading(self) -> None:
        with self.assertRaisesRegex(ValueError, "mode"):
            hooks_for({**D0, "torch_compile": {"mode": "full", "fullgraph": True, "dynamic": False}})
        with self.assertRaisesRegex(ValueError, "backend"):
            hooks_for({**D0, "torch_compile": {"mode": "regional", "fullgraph": True, "dynamic": False,
                                               "backend": "eager"}})


if __name__ == "__main__":
    unittest.main()
