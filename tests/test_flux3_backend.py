"""The diffusers_flux3 backend: call arguments, schedule/guidance/step checks and per-sample metrics.

No GPU and no diffusers: a fake pipeline stands in for the FLUX.3 modular pipeline and torch.cuda is patched.
"""
from __future__ import annotations

import copy
import os
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

from editpace.backends import create_backend  # noqa: E402
from editpace.backends.flux3_backend import (  # noqa: E402
    Flux3DiffusersBackend,
    ForwardCounter,
    check_backend_kwargs,
    check_call_inputs,
    check_forwards,
    check_guider,
    check_scheduler,
    check_sigmas,
    expected_sigmas,
    pipeline_call_kwargs,
    caption_path,
    loader_path,
    local_loader,
)
from editpace.common import load_json  # noqa: E402
from editpace.contracts import InferenceRequest, validate_benchmark_config  # noqa: E402
from editpace.flux3_captions import caption_record, instruction_sha256  # noqa: E402

D0 = load_json(PACKAGE / "configs" / "flux3" / "d0.json")
PUP = "black-forest-labs/flux-3-image-klein-pup"
CAPTION = "Create an anime-style digital illustration using the first image as the preserved canvas ..."
# The guider and scheduler of the loaded pipeline, as recorded from the real one.
GUIDER = {"guidance_scale": 3.5, "guidance_rescale": 0.0, "use_original_formulation": False, "start": 0.0,
          "stop": 1.0, "enabled": True}
SCHEDULER = {"num_train_timesteps": 1000, "shift": 6.93, "use_dynamic_shifting": False, "shift_terminal": None,
             "invert_sigmas": False, "use_karras_sigmas": False, "time_shift_type": "exponential"}
INPUTS = ("attention_kwargs", "generator", "height", "image", "image_cond_latents", "latents", "max_sequence_length",
          "negative_prompt", "num_images_per_prompt", "num_inference_steps", "output_type", "prompt",
          "reference_crop", "sigmas", "text_encoder_out_layers", "timesteps", "width")


def request(sample_id: str = "gedit-0031", instruction: str = "背景换成夜景的都市") -> InferenceRequest:
    return InferenceRequest(sample_id=sample_id, instruction=instruction, input_image=Image.new("RGB", (416, 672)),
                            input_path=Path("input.png"), seed=1081814857, width=800, height=1312)


class CallArgumentsTest(unittest.TestCase):
    def test_the_pipeline_gets_the_cached_caption_at_the_target_size_and_nothing_else(self) -> None:
        generator, req = object(), request()
        kwargs = pipeline_call_kwargs(D0["sampling_params"], req, CAPTION, generator)
        self.assertEqual(kwargs, {"prompt": CAPTION, "image": req.input_image, "height": 1312, "width": 800,
                                  "generator": generator, "num_inference_steps": 50, "output_type": "pil"})

    def test_unknown_or_missing_sampling_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "true_cfg_scale"):
            pipeline_call_kwargs({**D0["sampling_params"], "true_cfg_scale": 4.0}, request(), CAPTION, None)
        params = dict(D0["sampling_params"])
        del params["shift"]
        with self.assertRaisesRegex(ValueError, "shift"):
            pipeline_call_kwargs(params, request(), CAPTION, None)
        with self.assertRaisesRegex(ValueError, "one output"):
            pipeline_call_kwargs({**D0["sampling_params"], "num_outputs_per_prompt": 2}, request(), CAPTION, None)

    def test_an_argument_the_pipeline_would_ignore_is_an_error(self) -> None:
        check_call_inputs({"prompt": CAPTION, "num_inference_steps": 50}, frozenset(INPUTS))
        with self.assertRaisesRegex(ValueError, "guidance_scale"):  # modular pipelines only warn and drop it
            check_call_inputs({"prompt": CAPTION, "guidance_scale": 4.0}, frozenset(INPUTS))

    def test_only_bfloat16_with_a_float32_vae(self) -> None:
        check_backend_kwargs({"torch_dtype": "bfloat16", "vae_dtype": "float32"})
        with self.assertRaisesRegex(ValueError, "vae_dtype"):
            check_backend_kwargs({"torch_dtype": "bfloat16", "vae_dtype": "bfloat16"})
        with self.assertRaisesRegex(ValueError, "torch_dtype"):
            check_backend_kwargs({"torch_dtype": "float16", "vae_dtype": "float32"})
        with self.assertRaisesRegex(ValueError, "offload"):
            check_backend_kwargs({"torch_dtype": "bfloat16", "vae_dtype": "float32", "offload": True})


class ScheduleAndGuidanceTest(unittest.TestCase):
    def test_guidance_is_classifier_free_at_3_5_on_every_step(self) -> None:
        check_guider(GUIDER, 3.5)
        for change in ({"guidance_scale": 4.0}, {"enabled": False}, {"stop": 0.5}, {"start": 0.2},
                       {"guidance_rescale": 0.7}, {"use_original_formulation": True}):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "guid"):
                check_guider({**GUIDER, **change}, 3.5)

    def test_the_scheduler_has_the_fixed_shift(self) -> None:
        check_scheduler(SCHEDULER, 6.93)
        for change in ({"shift": 3.0}, {"use_dynamic_shifting": True}, {"shift_terminal": 0.02},
                       {"invert_sigmas": True}, {"use_karras_sigmas": True}):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "schedule"):
                check_scheduler({**SCHEDULER, **change}, 6.93)

    def test_expected_sigmas_are_the_ones_the_scheduler_produced_on_the_server(self) -> None:
        # FlowMatchEulerDiscreteScheduler(shift=6.93).set_timesteps(sigmas=linspace(1, 1/n, n)) in diffusers 0.43
        for steps, head, tail in ((50, [1.0, 0.9970637559890747, 0.9940234422683716],
                                   [0.22405429184436798, 0.12390486896038055, 0.0]),
                                  (8, [1.0, 0.9798020720481873, 0.954107403755188],
                                   [0.6978851556777954, 0.4974874258041382, 0.0])):
            sigmas = expected_sigmas(steps, 6.93)
            self.assertEqual(len(sigmas), steps + 1)
            for got, want in zip(sigmas[:3] + sigmas[-3:], head + tail):
                self.assertAlmostEqual(got, want, places=6)

    def test_a_run_must_sample_the_schedule_of_its_step_count(self) -> None:
        check_sigmas(expected_sigmas(8, 6.93), 8, 6.93)
        with self.assertRaisesRegex(RuntimeError, "schedule"):
            check_sigmas(expected_sigmas(10, 6.93), 8, 6.93)
        with self.assertRaisesRegex(RuntimeError, "schedule"):
            check_sigmas(expected_sigmas(8, 3.0), 8, 6.93)

    def test_two_forwards_per_step(self) -> None:
        params = D0["sampling_params"]
        check_forwards(params, 100)
        check_forwards({**params, "num_inference_steps": 10}, 20)
        with self.assertRaisesRegex(RuntimeError, "50 transformer forwards"):
            check_forwards(params, 50)


class FakeParam:
    def __init__(self, name: str | None) -> None:
        self.name = name


class FakeTransformer(torch.nn.Module):
    """The call signature of Flux3Transformer2DModel.forward that matters here: img_ids is required."""

    def forward(self, hidden_states, img_ids, timestep=None, return_dict=False):
        return (hidden_states,)


def denoise_step_call(transformer) -> None:
    """One transformer call as diffusers' Flux3 denoise step makes it: inputs are routed by the forward signature."""
    accepted = set(inspect.signature(transformer.forward).parameters)
    routed = {name: value for name, value in {"img_ids": torch.zeros(1)}.items() if name in accepted}
    transformer(hidden_states=torch.zeros(1), timestep=torch.zeros(1), return_dict=False, **routed)


class ForwardCounterTest(unittest.TestCase):
    def test_counting_keeps_the_forward_signature_the_denoise_step_reads(self) -> None:
        transformer = FakeTransformer()
        counter = ForwardCounter(transformer)
        self.assertIn("img_ids", inspect.signature(transformer.forward).parameters)
        for _ in range(3):
            denoise_step_call(transformer)
        self.assertEqual(counter.count, 3)
        counter.reset()
        denoise_step_call(transformer)
        self.assertEqual(counter.count, 1)
        counter.remove()
        denoise_step_call(transformer)
        self.assertEqual(counter.count, 1)


class FakePipeline:
    """The no-upsampler FLUX.3 pipeline: one transformer forward per branch and step, the shifted schedule."""

    def __init__(self, sub_blocks=("text_encoder", "vae_encoder", "denoise", "decode"), branches: int = 2,
                 sampled_shift: float | None = None, extra_steps: int = 0) -> None:
        self.sampled_shift, self.extra_steps = sampled_shift, extra_steps  # a schedule other than the config's
        self.blocks = mock.Mock(sub_blocks={name: object() for name in sub_blocks},
                                inputs=[FakeParam(name) for name in INPUTS] + [FakeParam(None)])
        self.scheduler = mock.Mock(config=dict(SCHEDULER), sigmas=None)
        self.guider = mock.Mock(config=dict(GUIDER))
        self.transformer = FakeTransformer()
        self.branches = branches
        self.calls: list[dict] = []

    def __call__(self, output=None, **kwargs):
        self.calls.append({**kwargs, "output": output})
        steps = kwargs["num_inference_steps"]
        shift = self.sampled_shift or self.scheduler.config["shift"]
        self.scheduler.sigmas = torch.tensor(expected_sigmas(steps + self.extra_steps, shift))
        for _ in range(steps * self.branches):
            denoise_step_call(self.transformer)
        return [Image.new("RGB", (kwargs["width"], kwargs["height"]))]


def cuda_patches():
    event = mock.Mock()
    event.return_value.elapsed_time.return_value = 33010.0
    return mock.patch.multiple("torch.cuda", synchronize=mock.DEFAULT, reset_peak_memory_stats=mock.DEFAULT,
                               Event=event, max_memory_allocated=mock.Mock(return_value=24 * 2 ** 30),
                               max_memory_reserved=mock.Mock(return_value=25 * 2 ** 30))


class BackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / "captions"
        self.cache.mkdir()
        entry = {"sample_id": "gedit-0031", "instruction": "背景换成夜景的都市"}
        cached = caption_record(entry, caption=CAPTION, tokens=235, seconds=10.864, upsampler=PUP)
        (self.cache / "screen.jsonl").write_text(json.dumps(cached, ensure_ascii=False) + "\n", "utf-8")
        self.config = {**copy.deepcopy(D0), "caption_cache": str(self.cache)}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def backend(self, pipeline: FakePipeline, config: dict | None = None) -> tuple[Flux3DiffusersBackend, dict]:
        backend = Flux3DiffusersBackend(config or self.config)
        with mock.patch.object(Flux3DiffusersBackend, "_load_pipeline", return_value=pipeline) as load, \
                cuda_patches():
            metadata = backend.initialize()
        load.assert_called_once_with(PACKAGE / "configs" / "flux3" / "loader")
        return backend, metadata

    def test_initialize_records_what_the_run_depends_on(self) -> None:
        _, metadata = self.backend(FakePipeline())
        self.assertEqual(metadata["blocks"], ["text_encoder", "vae_encoder", "denoise", "decode"])
        self.assertEqual((metadata["scheduler_config"]["shift"], metadata["guider_config"]["guidance_scale"]),
                         (6.93, 3.5))
        self.assertEqual((metadata["cached_captions"], metadata["upsampler_model_path"]), (1, PUP))
        self.assertEqual(metadata["generator_device"], "cpu")
        self.assertEqual(metadata["loader"], str(PACKAGE / "configs" / "flux3" / "loader"))

    def test_generate_uses_the_cached_caption_and_a_cpu_generator_seeded_from_the_manifest(self) -> None:
        pipeline = FakePipeline()
        backend, _ = self.backend(pipeline)
        with cuda_patches():
            output = backend.generate(request())
        (call,) = pipeline.calls
        self.assertEqual(call["prompt"], CAPTION)
        self.assertEqual(call["output"], "images")
        self.assertEqual((call["generator"].device.type, call["generator"].initial_seed()), ("cpu", 1081814857))
        self.assertEqual(output.image.size, (800, 1312))
        metrics = output.metrics
        self.assertEqual(metrics["transformer_forwards"], 100)
        self.assertEqual(metrics["cuda_seconds"], 33.01)
        self.assertEqual(metrics["caption_sha256"], instruction_sha256(CAPTION))
        self.assertEqual((metrics["caption_tokens"], metrics["upsampler_seconds"]), (235, 10.864))
        self.assertEqual(metrics["torch_peak_allocated_bytes"], 24 * 2 ** 30)

    def test_a_step_variant_samples_its_own_schedule(self) -> None:
        config = copy.deepcopy(self.config)
        config["sampling_params"]["num_inference_steps"] = 10
        pipeline = FakePipeline()
        backend, _ = self.backend(pipeline, config)
        with cuda_patches():
            self.assertEqual(backend.generate(request()).metrics["transformer_forwards"], 20)
        self.assertEqual(pipeline.calls[0]["num_inference_steps"], 10)

    def test_a_sample_without_its_caption_stops(self) -> None:
        backend, _ = self.backend(FakePipeline())
        with cuda_patches(), self.assertRaisesRegex(KeyError, "gedit-0146"):
            backend.generate(request("gedit-0146", "把狗换成猫"))
        with cuda_patches(), self.assertRaisesRegex(ValueError, "another instruction"):
            backend.generate(request("gedit-0031", "背景换成白天的都市"))

    def test_a_resumed_run_keeps_only_samples_generated_from_the_cached_caption(self) -> None:
        backend, _ = self.backend(FakePipeline())
        backend.check_resumed([{"sample_id": "gedit-0031",
                                "backend_metrics": {"caption_sha256": instruction_sha256(CAPTION)}}])
        for resumed in ({"sample_id": "gedit-0031", "backend_metrics": {"caption_sha256": "0" * 64}},
                        {"sample_id": "gedit-0031", "backend_metrics": {}},
                        {"sample_id": "gedit-0146", "backend_metrics": {"caption_sha256": instruction_sha256(CAPTION)}}):
            with self.subTest(resumed), self.assertRaisesRegex(ValueError, resumed["sample_id"]):
                backend.check_resumed([resumed])

    def test_a_call_that_sampled_another_schedule_stops_the_run(self) -> None:
        # the forward count is right (2 per configured step), so only the post-call schedule check can catch these
        for pipeline in (FakePipeline(sampled_shift=3.0), FakePipeline(extra_steps=1)):
            backend, _ = self.backend(pipeline)
            with self.subTest(shift=pipeline.sampled_shift, extra=pipeline.extra_steps), cuda_patches(), \
                    self.assertRaisesRegex(RuntimeError, "schedule"):
                backend.generate(request())

    def test_a_wrong_forward_count_stops_the_run(self) -> None:
        backend, _ = self.backend(FakePipeline(branches=1))
        with cuda_patches(), self.assertRaisesRegex(RuntimeError, "transformer forwards"):
            backend.generate(request())

    def test_the_upsampler_must_be_removed_and_the_defaults_kept(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "prompt_upsampler"):
            self.backend(FakePipeline(sub_blocks=("prompt_upsampler", "text_encoder", "denoise", "decode")))
        pipeline = FakePipeline()
        pipeline.guider.config["guidance_scale"] = 4.0
        with self.assertRaisesRegex(ValueError, "guid"):
            self.backend(pipeline)

    def test_no_caption_cache_no_weights(self) -> None:
        config = {**self.config, "caption_cache": str(Path(self.tmp.name) / "missing")}
        with mock.patch.object(Flux3DiffusersBackend, "_load_pipeline") as load, \
                self.assertRaisesRegex(FileNotFoundError, "editpace.jobs.flux3_captions"):
            Flux3DiffusersBackend(config).initialize()
        load.assert_not_called()

    def test_unknown_config_keys_are_refused_rather_than_ignored(self) -> None:
        # q21_cache and lora are hooks of the shared registry (2.1, 2511), not of FLUX.3: refused, not ignored
        for key, value in (("q21_cache", {"kind": "first_block", "threshold": 0.1}),
                           ("lora", {"path": "x"}), ("caption_cache_dir", "elsewhere"), ("sampling_param", {})):
            with self.subTest(key), mock.patch.object(Flux3DiffusersBackend, "_load_pipeline") as load, \
                    self.assertRaisesRegex(ValueError, key):
                Flux3DiffusersBackend({**self.config, key: value}).initialize()
            load.assert_not_called()


class RegistrationTest(unittest.TestCase):
    def test_default_config(self) -> None:
        validate_benchmark_config(D0)
        self.assertEqual((D0["config_id"], D0["backend"]), ("flux3-d0", "diffusers_flux3"))
        self.assertEqual((D0["model_path"], D0["caption_cache"]), ("configs/flux3/loader", "flux3/captions"))
        self.assertEqual(D0["backend_kwargs"], {"torch_dtype": "bfloat16", "vae_dtype": "float32"})
        self.assertEqual(D0["sampling_params"], {"num_inference_steps": 50, "guidance_scale": 3.5, "shift": 6.93,
                                                 "num_outputs_per_prompt": 1, "output_type": "pil"})

    def test_factory_accepts_the_backend(self) -> None:
        backend = create_backend(D0)
        self.assertIsInstance(backend, Flux3DiffusersBackend)
        self.assertEqual(backend.name, "diffusers_flux3")

    def test_the_loader_names_the_public_weights(self) -> None:
        index = load_json(loader_path(D0["model_path"]) / "modular_model_index.json")
        self.assertEqual(index["_class_name"], "Flux3ModularPipeline")
        for name in ("text_encoder", "tokenizer", "transformer", "vae"):
            self.assertEqual(index[name][2]["pretrained_model_name_or_path"], "black-forest-labs/flux-3-image-klein-base")
        for name in ("prompt_upsampler", "prompt_upsampler_processor"):
            self.assertEqual(index[name][2]["pretrained_model_name_or_path"], PUP)

    def test_downloaded_weights_are_used_when_they_are_there(self) -> None:
        self.assertEqual(local_loader(loader_path(D0["model_path"])), loader_path(D0["model_path"]))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "models" / "flux-3-image-klein-pup").mkdir(parents=True)
            with mock.patch.dict(os.environ, {"EDITPACE_MODELS": f"{folder}/models", "EDITPACE_ARTIFACTS": folder}):
                index = load_json(local_loader(loader_path(D0["model_path"])) / "modular_model_index.json")
            self.assertEqual(index["prompt_upsampler"][2]["pretrained_model_name_or_path"],
                             f"{folder}/models/flux-3-image-klein-pup")
            self.assertEqual(index["vae"][2]["pretrained_model_name_or_path"],
                             "black-forest-labs/flux-3-image-klein-base")

    def test_the_loader_is_in_the_package_and_the_captions_in_the_artifacts_folder(self) -> None:
        self.assertEqual(loader_path("configs/flux3/loader"), PACKAGE / "configs" / "flux3" / "loader")
        with mock.patch.dict(os.environ, {"EDITPACE_ARTIFACTS": "/elsewhere"}):
            self.assertEqual(caption_path("flux3/captions"), Path("/elsewhere/flux3/captions"))
        for path in (loader_path, caption_path):
            self.assertEqual(path("/elsewhere/x"), Path("/elsewhere/x"))


if __name__ == "__main__":
    unittest.main()
