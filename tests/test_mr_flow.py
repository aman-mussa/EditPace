from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError:  # pragma: no cover - the inference env always has torch
    torch = None
HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None

from editpace.backends.hooks import FORWARD, hooks_for, registered_hooks  # noqa: E402
from editpace.common import load_json  # noqa: E402
from editpace.mr_flow import (  # noqa: E402
    MrFlowBackendHook,
    MrFlowConfig,
    MrFlowSampler,
    install,
    low_res_size,
    vae_reference_size,
)

REALESRGAN_CODE = Path(os.environ.get("MRFLOW_REALESRGAN_CODE", "Real-ESRGAN-ai-forever-362a031"))
SCHEDULER_CONFIG = Path(os.environ.get("EDITPACE_MODELS", "models")) / "Qwen-Image-Edit-2511" / "scheduler" / "scheduler_config.json"
# Screen-44 target sizes (all multiples of 32).
SCREEN_SIZES = ((928, 1120), (800, 1312), (1248, 832), (1024, 1024), (1376, 768), (832, 1248), (992, 1056))


def d0_config(section: dict) -> dict:
    config = load_json(PROJECT_ROOT / "src" / "editpace" / "configs" / "qwen" / "d0.json")
    config["mr_flow"] = section
    return config


class ConfigTest(unittest.TestCase):
    def test_defaults_are_the_official_12plus1(self) -> None:
        c = MrFlowConfig()
        self.assertEqual((c.low_res_steps, c.refine_steps, c.refine_sigma, c.upscale), (12, 1, 0.12, 2))
        self.assertEqual((c.super_resolution, c.low_res_reference, c.refine_seed_offset), ("realesrgan", "matched", 1))

    def test_rejects_bad_settings(self) -> None:
        for bad in ({"refine_sigma": 0.0}, {"refine_sigma": 1.0}, {"low_res_steps": 0}, {"refine_steps": 1.5},
                    {"upscale": 4}, {"super_resolution": "swinir"}, {"low_res_reference": "none"}, {"unknown": 1}):
            with self.subTest(bad), self.assertRaises((ValueError, TypeError)):
                MrFlowConfig.from_config(bad)
        MrFlowConfig.from_config({"upscale": 4, "super_resolution": "bicubic"})
        MrFlowConfig.from_config({"enabled": False})

    def test_low_res_size_is_exactly_half_on_the_screen_sizes(self) -> None:
        for w, h in SCREEN_SIZES:
            self.assertEqual(low_res_size(w, h, 2), (w // 2, h // 2))
        self.assertEqual(low_res_size(1000, 600, 2), (496, 304))  # official rounding to multiples of 16

    def test_r11_configs_parse(self) -> None:
        for path in sorted((PROJECT_ROOT / "src" / "editpace" / "configs" / "r11").glob("*.json")):
            with self.subTest(path.name):
                config = load_json(path)
                MrFlowConfig.from_config(config["mr_flow"])
                base = load_json(PROJECT_ROOT / "src" / "editpace" / "configs" / "qwen" / "d0.json")
                self.assertEqual(config["sampling_params"], base["sampling_params"])
                self.assertEqual(config["sampling_seed"], base["sampling_seed"])


class HookTest(unittest.TestCase):
    def test_registered_in_the_forward_group(self) -> None:
        hook = registered_hooks()["mr_flow"]
        self.assertIs(hook, MrFlowBackendHook)
        self.assertEqual(hook.group, FORWARD)

    def test_exclusive_with_forward_controllers(self) -> None:
        config = d0_config({"enabled": False})
        config["real_sampler"] = {}
        with self.assertRaises(ValueError):
            hooks_for(config)
        hooks = hooks_for(d0_config({"enabled": False}))
        self.assertEqual([h.key for h in hooks], ["mr_flow"])

    def test_vae_reference_size_patches_only_the_vae_area(self) -> None:
        module = types.SimpleNamespace(VAE_IMAGE_SIZE=1024 * 1024, CONDITION_IMAGE_SIZE=384 * 384,
                                       calculate_dimensions=lambda area, ratio: ("orig", area))
        original = module.calculate_dimensions
        with vae_reference_size(module, 400, 656):
            self.assertEqual(module.calculate_dimensions(1024 * 1024, 0.6), (400, 656))
            self.assertEqual(module.calculate_dimensions(384 * 384, 0.6), ("orig", 384 * 384))
        self.assertIs(module.calculate_dimensions, original)

    def test_install_swaps_the_class_and_keeps_its_name(self) -> None:
        class Pipe:
            def __call__(self, **kwargs):
                return ("base", kwargs)

        calls = []

        def sampler(pipeline, base, kwargs):
            calls.append((pipeline, base, kwargs))
            return base.__call__(pipeline, **kwargs)

        pipe = Pipe()
        self.assertIs(install(pipe, sampler), Pipe)
        self.assertEqual(type(pipe).__name__, "Pipe")
        self.assertIsInstance(pipe, Pipe)
        self.assertEqual(pipe(a=1), ("base", {"a": 1}))
        self.assertEqual(calls[0][1], Pipe)
        with self.assertRaises(RuntimeError):
            pipe(1)
        with self.assertRaises(RuntimeError):
            install(pipe, sampler)


@unittest.skipIf(torch is None or not HAVE_DIFFUSERS, "needs torch and diffusers")
class SchedulerTest(unittest.TestCase):
    def scheduler(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        config = load_json(SCHEDULER_CONFIG) if SCHEDULER_CONFIG.exists() else {
            "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 8192, "max_shift": 0.9,
            "shift_terminal": 0.02, "time_shift_type": "exponential", "use_dynamic_shifting": True}
        return FlowMatchEulerDiscreteScheduler.from_config(config)

    def test_direct_sigma_schedule_matches_official_and_restores(self) -> None:
        from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as edit

        from editpace.mr_flow import direct_sigma_schedule

        sched, ref = self.scheduler(), self.scheduler()
        sigmas = [1.0, 0.5]
        with direct_sigma_schedule(sched, 0.12, 1, "cpu"):
            timesteps, n = edit.retrieve_timesteps(sched, 1, "cpu", sigmas=sigmas, mu=0.7)
            self.assertEqual(n, 1)
            self.assertTrue(torch.equal(sched.sigmas, torch.tensor([0.12, 0.0])))
            self.assertTrue(torch.equal(timesteps, torch.tensor([120.0])))
            self.assertEqual(sched.begin_index, 0)
            x, noise = torch.randn(1, 1, 16, 4, 4), torch.randn(1, 1, 16, 4, 4)
            mixed = sched.scale_noise(x, sched.timesteps[:1], noise)
            self.assertTrue(torch.allclose(mixed, 0.88 * x + 0.12 * noise, atol=1e-6))
        self.assertNotIn("set_timesteps", vars(sched))
        edit.retrieve_timesteps(sched, 40, "cpu", sigmas=list(torch.linspace(1, 1 / 40, 40).numpy()), mu=0.8)
        edit.retrieve_timesteps(ref, 40, "cpu", sigmas=list(torch.linspace(1, 1 / 40, 40).numpy()), mu=0.8)
        self.assertTrue(torch.equal(sched.sigmas, ref.sigmas))

    def test_three_steps_are_linear(self) -> None:
        from editpace.mr_flow import direct_sigma_nodes

        self.assertTrue(torch.allclose(direct_sigma_nodes(0.3, 3), torch.tensor([0.3, 0.2, 0.1, 0.0])))


class _Out:
    def __init__(self, images):
        self.images = images


def _fake_pipeline_module():
    """A stand-in for diffusers' pipeline module and the QwenImageEditPlusPipeline surface MrFlow touches."""
    from PIL import Image

    name = "_mrflow_fake_pipeline_module"
    module = types.ModuleType(name)
    module.VAE_IMAGE_SIZE = 1024 * 1024
    module.CONDITION_IMAGE_SIZE = 384 * 384
    module.calculate_dimensions = lambda area, ratio: (int(round((area * ratio) ** 0.5 / 32) * 32),
                                                       int(round((area / ratio) ** 0.5 / 32) * 32))
    sys.modules[name] = module

    class Processor:
        def resize(self, img, h, w):
            return img.resize((w, h))

        def preprocess(self, img, height, width):
            return torch.zeros(1, 3, height, width)

    class Scheduler:
        config = types.SimpleNamespace(num_train_timesteps=1000)

        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None):
            self.sigmas = torch.tensor([1.0, 0.0])
            self.timesteps = torch.tensor([1000.0])

        def set_begin_index(self, i):
            self.begin_index = i

        def scale_noise(self, sample, timestep, noise):
            sigma = self.sigmas[0]
            return sigma * noise + (1 - sigma) * sample

    class Pipe:
        vae_scale_factor = 8

        def __init__(self):
            self.image_processor = Processor()
            self.scheduler = Scheduler()
            self.text_encoder = types.SimpleNamespace(dtype=torch.float32)
            self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=64))
            self._execution_device = torch.device("cpu")
            self.calls = []
            self.encodes = []

        def encode_prompt(self, prompt, image, device, num_images_per_prompt, max_sequence_length):
            self.encodes.append((prompt, [im.size for im in image]))
            return torch.full((1, 3, 2), float(len(prompt))), None

        def _encode_vae_image(self, image, generator):
            b, _, t, h, w = image.shape
            return torch.ones(b, 16, t, h // 8, w // 8)

        @staticmethod
        def _pack_latents(latents, b, c, h, w):
            latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
            return latents.reshape(b, (h // 2) * (w // 2), c * 4)

        def __call__(self, **kw):
            self.calls.append({**kw, "_vae": module.calculate_dimensions(module.VAE_IMAGE_SIZE, 1.0),
                               "_sigmas": None})
            if kw.get("latents") is not None:
                self.scheduler.set_timesteps(sigmas=[1.0], device="cpu", mu=0.5)  # as retrieve_timesteps
                self.calls[-1]["_sigmas"] = self.scheduler.sigmas.tolist()
            return _Out([Image.new("RGB", (kw["width"], kw["height"]))])

    Pipe.__module__ = name
    return module, Pipe


@unittest.skipIf(torch is None or not HAVE_DIFFUSERS, "needs torch and diffusers")
class SamplerTest(unittest.TestCase):
    def kwargs(self, image):
        return {"image": image, "prompt": "make it red", "negative_prompt": " ", "generator":
                torch.Generator().manual_seed(1234), "height": 1312, "width": 800, "true_cfg_scale": 4.0,
                "num_inference_steps": 40, "guidance_scale": 1.0, "num_images_per_prompt": 1,
                "max_sequence_length": 512, "output_type": "pil"}

    def test_passthrough_is_one_full_call_with_the_same_embeddings(self) -> None:
        from PIL import Image

        _, Pipe = _fake_pipeline_module()
        pipe = Pipe()
        install(pipe, MrFlowSampler(MrFlowConfig(enabled=False)))
        out = pipe(**self.kwargs(Image.new("RGB", (416, 672))))
        self.assertEqual(out.images[0].size, (800, 1312))
        self.assertEqual(len(pipe.calls), 1)
        call = pipe.calls[0]
        self.assertIsNone(call["prompt"])
        self.assertIsNone(call["negative_prompt"])
        self.assertEqual((call["num_inference_steps"], call["height"], call["width"]), (40, 1312, 800))
        self.assertIsNone(call.get("latents"))
        self.assertEqual(call["prompt_embeds_mask"].tolist(), [[1, 1, 1]])
        # condition image as in __call__: 384^2 area at the input ratio, for both prompts
        self.assertEqual(pipe.encodes, [("make it red", [(288, 480)]), (" ", [(288, 480)])])

    def test_staged_call_order_sizes_reference_and_noise(self) -> None:
        from PIL import Image

        module, Pipe = _fake_pipeline_module()
        sampler = MrFlowSampler(MrFlowConfig(), sr_factory=lambda device: types.SimpleNamespace(
            predict=lambda low: low.resize((low.width * 2, low.height * 2))))
        pipe = Pipe()
        install(pipe, sampler)
        original = module.calculate_dimensions
        out = pipe(**self.kwargs(Image.new("RGB", (416, 672))))
        self.assertIs(module.calculate_dimensions, original)
        low, high = pipe.calls
        self.assertEqual((low["width"], low["height"], low["num_inference_steps"]), (400, 656, 12))
        self.assertEqual(low["_vae"], (400, 656))  # matched reference inside stage 1
        self.assertEqual(high["_vae"], original(1024 * 1024, 1.0))  # D0 reference in stage 4
        self.assertEqual((high["width"], high["height"], high["num_inference_steps"]), (800, 1312, 1))
        self.assertEqual([round(s, 6) for s in high["_sigmas"]], [0.12, 0.0])  # direct sigma, no shift
        self.assertEqual(high["generator"].initial_seed(), 1235)
        self.assertEqual(high["latents"].shape, (1, (1312 // 16) * (800 // 16), 64))
        self.assertIs(low["prompt_embeds"], high["prompt_embeds"])  # encoded once
        self.assertEqual(len(pipe.encodes), 2)
        self.assertNotIn("set_timesteps", vars(pipe.scheduler))
        rec = sampler.record
        self.assertEqual((rec["low_res_target_tokens"], rec["low_res_reference_tokens"], rec["high_res_tokens"]),
                         (25 * 41, 25 * 41, 50 * 82))
        self.assertEqual(out.images[0].size, (800, 1312))
        # noise injection: (1 - s) * E(x_SR) + s * eps with eps from the seed + 1 generator
        eps = torch.randn((1, 1, 16, 164, 100), generator=torch.Generator().manual_seed(1235))
        expected = Pipe._pack_latents(0.88 * torch.ones(1, 1, 16, 164, 100) + 0.12 * eps, 1, 16, 164, 100)
        self.assertTrue(torch.allclose(high["latents"], expected, atol=1e-6))

    def test_full_reference_leaves_the_vae_size_alone(self) -> None:
        from PIL import Image

        module, Pipe = _fake_pipeline_module()
        sampler = MrFlowSampler(MrFlowConfig(low_res_reference="full", super_resolution="bicubic"))
        pipe = Pipe()
        install(pipe, sampler)
        pipe(**self.kwargs(Image.new("RGB", (416, 672))))
        self.assertEqual(pipe.calls[0]["_vae"], module.calculate_dimensions(1024 * 1024, 1.0))
        self.assertEqual(sampler.record["low_res_reference_tokens"], (800 // 16) * (1312 // 16))


@unittest.skipIf(torch is None or not REALESRGAN_CODE.exists(), "needs torch and the Real-ESRGAN source")
class RealESRGANTest(unittest.TestCase):
    def test_predict_equals_the_official_class(self) -> None:
        import numpy as np
        import huggingface_hub
        from PIL import Image

        from editpace.mr_flow import RealESRGANx2

        if not hasattr(huggingface_hub, "cached_download"):  # removed in huggingface_hub >= 0.26
            huggingface_hub.cached_download = None
        sys.path.insert(0, str(REALESRGAN_CODE))
        try:
            official_module = importlib.import_module("RealESRGAN")
        finally:
            sys.path.remove(str(REALESRGAN_CODE))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        official = official_module.RealESRGAN(device, scale=2)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "w.pth"
            torch.save({"params_ema": official.model.state_dict()}, weights)
            official.load_weights(str(weights), download=False)
            ours = RealESRGANx2(str(REALESRGAN_CODE), str(weights), device)
        image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 136, 3), dtype=np.uint8))
        a, b = official.predict(image), ours.predict(image)
        self.assertEqual(a.size, (272, 400))
        self.assertTrue(np.array_equal(np.array(a), np.array(b)))


if __name__ == "__main__":
    unittest.main()
