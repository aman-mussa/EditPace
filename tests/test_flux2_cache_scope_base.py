"""CacheScope (arXiv 2610.12530) on FLUX.2-klein-base-9B: probe, per-branch decision, reconstruction, configs."""
from __future__ import annotations

import contextlib
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.contracts import validate_benchmark_config  # noqa: E402
from editpace.flux2.backends.cache_scope import (  # noqa: E402
    CacheScopeController,
    CacheScopeSettings,
    forced_steps,
    signal_value,
    simulate,
)
from editpace.flux2.common import load_json  # noqa: E402

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - the controller tests need torch
    torch = None

BASE = PROJECT_ROOT / "src" / "editpace" / "configs" / "flux2_base"
MATRIX = BASE / "matrix_cachescope.json"
CALIBRATION = BASE / "cachescope_calibration.json"
CAL_MANIFEST = BASE / "cachescope_calibration_manifest.jsonl"
P0_MANIFEST = REPO_ROOT / "qwen" / "qwen-image-edit-2511-single-gpu-benchmark" / "artifacts" / "p0" / "manifest.jsonl"


def d0_with(cache_scope: dict) -> dict:
    config = load_json(BASE / "d0.json")
    config["backend_kwargs"]["cache_scope"] = cache_scope
    return config


# --------------------------------------------------------------------------- a small Flux2-shaped transformer
if torch is not None:
    class FakeDouble(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.img = nn.Linear(dim, dim)
            self.txt = nn.Linear(dim, dim)
            self.calls = 0

        def forward(self, hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt, image_rotary_emb=None,
                    joint_attention_kwargs=None):
            self.calls += 1
            mix = torch.cat([encoder_hidden_states, hidden_states], dim=1).mean(dim=1, keepdim=True)
            hidden = hidden_states + 0.3 * torch.tanh(self.img(hidden_states) + mix) * temb_mod_img
            encoder = encoder_hidden_states + 0.3 * torch.tanh(self.txt(encoder_hidden_states) + mix) * temb_mod_txt
            return encoder, hidden

    class FakeSingle(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.lin = nn.Linear(dim, dim)
            self.calls = 0

        def forward(self, hidden_states, encoder_hidden_states, temb_mod, image_rotary_emb=None,
                    joint_attention_kwargs=None, split_hidden_states=False, text_seq_len=None):
            assert encoder_hidden_states is None
            self.calls += 1
            mix = hidden_states.mean(dim=1, keepdim=True)
            return hidden_states + 0.3 * torch.tanh(self.lin(hidden_states) + mix) * temb_mod

    class FakeNormOut(nn.Module):
        def forward(self, hidden_states, temb):
            return torch.nn.functional.layer_norm(hidden_states, hidden_states.shape[-1:]) * (1 + temb)

    class FakeFlux2(nn.Module):
        """Same call structure as diffusers' Flux2Transformer2DModel (keyword block calls, text tokens first in
        the single-stream part, norm_out on the image tokens only) and a CacheMixin-like cache_context."""

        def __init__(self, dim: int = 16, channels: int = 8, double: int = 3, single: int = 4) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.x_embedder = nn.Linear(channels, dim, bias=False)
            self.context_embedder = nn.Linear(channels, dim, bias=False)
            self.transformer_blocks = nn.ModuleList(FakeDouble(dim) for _ in range(double))
            self.single_transformer_blocks = nn.ModuleList(FakeSingle(dim) for _ in range(single))
            self.norm_out = FakeNormOut()
            self.proj_out = nn.Linear(dim, channels, bias=False)
            self.context = None
            self.forward_calls = 0

        @contextlib.contextmanager
        def cache_context(self, name):
            self.context = name
            try:
                yield
            finally:
                self.context = None

        def forward(self, hidden_states, encoder_hidden_states=None, timestep=None, img_ids=None, txt_ids=None,
                    guidance=None, joint_attention_kwargs=None, return_dict=True, kv_cache=None, kv_cache_mode=None,
                    num_ref_tokens=0, ref_fixed_timestep=0.0):
            self.forward_calls += 1
            num_txt = encoder_hidden_states.shape[1]
            temb = timestep.reshape(-1, 1, 1)
            hidden_states = self.x_embedder(hidden_states)
            encoder_hidden_states = self.context_embedder(encoder_hidden_states)
            for block in self.transformer_blocks:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb_mod_img=temb,
                    temb_mod_txt=temb, image_rotary_emb=None, joint_attention_kwargs=joint_attention_kwargs)
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            for block in self.single_transformer_blocks:
                hidden_states = block(hidden_states=hidden_states, encoder_hidden_states=None, temb_mod=temb,
                                      image_rotary_emb=None, joint_attention_kwargs=joint_attention_kwargs)
            hidden_states = hidden_states[:, num_txt:, ...]
            hidden_states = self.norm_out(hidden_states, temb)
            output = self.proj_out(hidden_states)
            return (output,) if not return_dict else {"sample": output}

    class FakePipeline:
        """The denoising loop of Flux2KleinPipeline: cond in cache_context("cond"), uncond in ("uncond"),
        ``u + s (c - u)``, Euler on the flow sigmas; the reference image tokens follow the latents."""

        def __init__(self, transformer: FakeFlux2) -> None:
            self.transformer = transformer
            self._guidance_scale = 4.0

        def __call__(self, steps: int, seed: int = 0, guidance_steps: int | None = None):
            gen = torch.Generator().manual_seed(seed)
            latents = torch.randn(1, 6, 8, generator=gen)
            reference = torch.randn(1, 6, 8, generator=gen)
            prompt = torch.randn(1, 3, 8, generator=gen)
            negative = torch.randn(1, 3, 8, generator=gen)
            sigmas = torch.linspace(1.0, 1.0 / steps, steps).tolist() + [0.0]
            self._guidance_scale = 4.0
            for i in range(steps):
                timestep = torch.full((1,), sigmas[i])
                model_input = torch.cat([latents, reference], dim=1)
                with self.transformer.cache_context("cond"):
                    pred = self.transformer(hidden_states=model_input, timestep=timestep, guidance=None,
                                            encoder_hidden_states=prompt, txt_ids=None, img_ids=None,
                                            joint_attention_kwargs=None, return_dict=False)[0]
                pred = pred[:, :latents.size(1)]
                if self._guidance_scale > 1:
                    with self.transformer.cache_context("uncond"):
                        neg = self.transformer(hidden_states=model_input, timestep=timestep, guidance=None,
                                               encoder_hidden_states=negative, txt_ids=None, img_ids=None,
                                               joint_attention_kwargs=None, return_dict=False)[0]
                    neg = neg[:, :latents.size(1)]
                    pred = neg + self._guidance_scale * (pred - neg)
                latents = latents + (sigmas[i + 1] - sigmas[i]) * pred
                if guidance_steps is not None and i + 1 >= guidance_steps:
                    self._guidance_scale = 1.0
            return latents


def settings(**raw) -> dict:
    return {"retention_ratio": 0.1, "tail_steps": 1, "probe_depth": 1, "gamma_max": 1.5, "eps": 1e-6, **raw}


# --------------------------------------------------------------------------- pure functions and settings
class PureFunctionTest(unittest.TestCase):
    def test_signals_follow_eq_13(self) -> None:
        self.assertAlmostEqual(signal_value("ratio", 0.2, 0.1, 0.0), 0.5)
        self.assertAlmostEqual(signal_value("delta_y", 0.2, 0.1, 0.0), 0.1)
        self.assertAlmostEqual(signal_value("delta_minus", 0.2, 0.1, 0.0), 0.1)
        with self.assertRaises(ValueError):
            signal_value("other", 0.1, 0.1, 0.0)

    def test_forced_steps_are_dicache_head_and_tail(self) -> None:
        forced = forced_steps(50, 0.1, 1)
        self.assertEqual([k for k, f in enumerate(forced) if f], [0, 1, 2, 3, 4, 5, 49])

    def test_accumulator_replay(self) -> None:
        forced = [True, False, False, False, False, True]
        self.assertEqual(simulate([None, 0.6, 0.6, 0.3, 0.9, None], forced, 1.0), "FRFRFF")
        self.assertEqual(simulate([None, 0.6, 0.6, 0.3, 0.9, None], forced, 0.0), "FFFFFF")


class SettingsTest(unittest.TestCase):
    def test_valid_settings_round_trip(self) -> None:
        parsed = CacheScopeSettings.from_config(settings(mode="adaptive", signal="ratio", tau=2.5), 50)
        self.assertEqual(parsed.tau, 2.5)
        self.assertEqual(parsed.to_dict()["mode"], "adaptive")
        self.assertEqual(CacheScopeSettings.from_config({"mode": "trace"}, 50).mode, "trace")

    def test_invalid_settings_are_rejected(self) -> None:
        for raw in ({"mode": "adaptive"}, {"mode": "bogus"}, {"signal": "x", "tau": 1.0},
                    {"tau": -1.0}, {"tau": 1.0, "unknown": 1}, {"tau": 1.0, "probe_depth": 0},
                    {"tau": 1.0, "gamma_max": 0.5}, {"tau": True}, "adaptive"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                CacheScopeSettings.from_config(raw, 50)





# --------------------------------------------------------------------------- controller on the fake transformer
@unittest.skipIf(torch is None, "torch is not installed")
class ControllerTest(unittest.TestCase):
    STEPS = 12

    def run_pipeline(self, raw: dict | None, guidance_steps: int | None = None, seed: int = 3):
        transformer = FakeFlux2()
        pipeline = FakePipeline(transformer)
        controller = None
        if raw is not None:
            controller = CacheScopeController.install(pipeline, raw, num_steps=self.STEPS)
            controller.reset()
        with torch.inference_mode():
            latents = pipeline(self.STEPS, seed=seed, guidance_steps=guidance_steps)
        return latents, transformer, (controller.report() if controller else None)

    def test_off_trace_and_always_exact_reproduce_the_unhooked_output_bit_for_bit(self) -> None:
        plain, _, _ = self.run_pipeline(None)
        for raw in ({"mode": "off"}, settings(mode="trace"), settings(mode="adaptive", tau=0.0)):
            with self.subTest(mode=raw["mode"]):
                hooked, transformer, report = self.run_pipeline(raw)
                self.assertTrue(torch.equal(plain, hooked))
                self.assertEqual(report["transformer_forwards"], 2 * self.STEPS)
                self.assertEqual(report["computed_forwards"], {"cond": self.STEPS, "uncond": self.STEPS})
                self.assertEqual(report["schedule"], {"cond": "F" * self.STEPS, "uncond": "F" * self.STEPS})
                self.assertEqual(transformer.single_transformer_blocks[-1].calls, 2 * self.STEPS)

    def test_trace_records_dx_and_dy_per_branch(self) -> None:
        _, _, report = self.run_pipeline(settings(mode="trace"))
        for branch in ("cond", "uncond"):
            rows = report["trace"][branch]
            self.assertEqual([r["step"] for r in rows], list(range(self.STEPS)))
            self.assertNotIn("dx", rows[0])
            for row in rows[1:]:
                self.assertGreater(row["dx"], 0)
                self.assertAlmostEqual(row["ratio"], row["dy"] / (row["dx"] + 1e-6))

    def test_a_large_tau_computes_only_the_forced_steps_and_bypasses_the_rest(self) -> None:
        plain, _, _ = self.run_pipeline(None)
        latents, transformer, report = self.run_pipeline(settings(mode="adaptive", tau=1e9))
        forced = forced_steps(self.STEPS, 0.1, 1)  # steps 0, 1, 11
        expected = "".join("F" if f else "R" for f in forced)
        self.assertEqual(report["schedule"], {"cond": expected, "uncond": expected})
        self.assertEqual(report["transformer_forwards"], 2 * sum(forced))
        self.assertEqual(report["reused_forwards"], {"cond": self.STEPS - sum(forced),
                                                      "uncond": self.STEPS - sum(forced)})
        # the probe (first double block) runs on every forward, every later block only on computed ones
        self.assertEqual(transformer.transformer_blocks[0].calls, 2 * self.STEPS)
        self.assertEqual(transformer.transformer_blocks[1].calls, 2 * sum(forced))
        self.assertEqual(transformer.single_transformer_blocks[-1].calls, 2 * sum(forced))
        self.assertFalse(torch.equal(plain, latents))
        self.assertTrue(torch.isfinite(latents).all())

    def test_an_intermediate_tau_skips_some_steps_and_counts_them(self) -> None:
        _, _, trace = self.run_pipeline(settings(mode="trace"))
        ratios = [row["ratio"] for row in trace["trace"]["cond"][2:-1]]
        tau = 2.5 * sorted(ratios)[len(ratios) // 2]
        _, transformer, report = self.run_pipeline(settings(mode="adaptive", tau=tau))
        computed = report["transformer_forwards"]
        self.assertLess(computed, 2 * self.STEPS)
        self.assertGreater(computed, 2 * sum(forced_steps(self.STEPS, 0.1, 1)))
        self.assertEqual(computed, sum(report["schedule"][b].count("F") for b in ("cond", "uncond")))
        self.assertEqual(transformer.single_transformer_blocks[0].calls, computed)
        self.assertEqual(len(report["steps"]["cond"]), self.STEPS - sum(forced_steps(self.STEPS, 0.1, 1)))

    def test_reuse_reconstructs_from_the_two_latest_residuals_of_the_same_branch(self) -> None:
        transformer = FakeFlux2()
        pipeline = FakePipeline(transformer)
        # spies installed first, so the controller's hooks call them: they see the image-stream input x_t
        # (x_embedder output) and what reaches the real norm_out (h_out, reconstructed on a reused step)
        seen: dict[str, dict[str, list]] = {"x": {}, "h": {}}
        x_forward, norm_forward = transformer.x_embedder.forward, transformer.norm_out.forward

        def x_spy(value):
            out = x_forward(value)
            seen["x"].setdefault(transformer.context, []).append(out.clone())
            return out

        def norm_spy(hidden_states, temb):
            seen["h"].setdefault(transformer.context, []).append(hidden_states.clone())
            return norm_forward(hidden_states, temb)

        transformer.x_embedder.forward, transformer.norm_out.forward = x_spy, norm_spy
        raw = {"mode": "replay", "schedule": {"cond": "FFRF", "uncond": "FFFF"}, "retention_ratio": 0.0,
               "tail_steps": 1}
        controller = CacheScopeController.install(pipeline, raw, num_steps=4)
        controller.reset()
        with torch.inference_mode():
            pipeline(4, seed=5)
        report = controller.report()
        self.assertEqual(report["schedule"], {"cond": "FFRF", "uncond": "FFFF"})
        self.assertEqual(report["computed_forwards"], {"cond": 3, "uncond": 4})
        self.assertEqual(len(report["gamma"]["cond"]), 1)
        self.assertEqual(report["gamma"]["uncond"], [])
        gamma = report["gamma"]["cond"][0]
        self.assertGreaterEqual(gamma, 1.0)
        self.assertLessEqual(gamma, 1.5)
        x, h = seen["x"]["cond"], seen["h"]["cond"]
        r0, r1 = h[0] - x[0], h[1] - x[1]
        expected = x[2] + r0 + gamma * (r1 - r0)
        self.assertTrue(torch.allclose(h[2], expected, atol=1e-5))

    def test_branches_keep_separate_state_and_guidance_truncation_drops_only_uncond(self) -> None:
        _, _, report = self.run_pipeline(settings(mode="adaptive", tau=0.0), guidance_steps=5)
        self.assertEqual(report["computed_forwards"], {"cond": self.STEPS, "uncond": 5})
        self.assertEqual(report["schedule"]["uncond"], "F" * 5)

    def test_calls_outside_a_cache_context_and_kv_cache_modes_are_refused(self) -> None:
        transformer = FakeFlux2()
        pipeline = FakePipeline(transformer)
        CacheScopeController.install(pipeline, settings(mode="trace"), num_steps=2).reset()
        x = torch.randn(1, 4, 8)
        with self.assertRaisesRegex(RuntimeError, "cache_context"):
            transformer(hidden_states=x, encoder_hidden_states=x, timestep=torch.ones(1), return_dict=False)
        with self.assertRaisesRegex(RuntimeError, "kv_cache"), transformer.cache_context("cond"):
            transformer(hidden_states=x, encoder_hidden_states=x, timestep=torch.ones(1), return_dict=False,
                        kv_cache_mode="extract")

    def test_reset_starts_a_new_image(self) -> None:
        transformer = FakeFlux2()
        pipeline = FakePipeline(transformer)
        controller = CacheScopeController.install(pipeline, settings(mode="adaptive", tau=1e9), num_steps=self.STEPS)
        outputs = []
        for _ in range(2):
            controller.reset()
            with torch.inference_mode():
                outputs.append(pipeline(self.STEPS, seed=7))
            self.assertEqual(controller.report()["transformer_forwards"], 2 * sum(forced_steps(self.STEPS, 0.1, 1)))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))

    def test_install_rejects_a_probe_that_leaves_no_block(self) -> None:
        pipeline = FakePipeline(FakeFlux2(double=2))
        with self.assertRaises(ValueError):
            CacheScopeController.install(pipeline, settings(mode="trace", probe_depth=3), num_steps=4)


@unittest.skipIf(torch is None, "torch is not installed")
class BackendTest(unittest.TestCase):
    """The Diffusers backend installs the controller from backend_kwargs.cache_scope and reports per image."""

    def make_backend(self, cache_scope: dict | None):
        from types import ModuleType, SimpleNamespace
        from unittest import mock

        from editpace.flux2.backends.diffusers_backend import DiffusersBackend
        from editpace.flux2.contracts import InferenceRequest

        class Loaded(FakePipeline):
            @classmethod
            def from_pretrained(cls, path, torch_dtype):
                return cls(FakeFlux2())

            def to(self, device):
                return self

            def set_progress_bar_config(self, **kwargs):
                pass

            def __call__(self, num_inference_steps, generator, **kwargs):
                latents = super().__call__(num_inference_steps, seed=int(generator.initial_seed()))
                return SimpleNamespace(images=[latents])

        config = load_json(BASE / "d0.json")
        config["sampling_params"]["num_inference_steps"] = 6
        if cache_scope is not None:
            config["backend_kwargs"]["cache_scope"] = cache_scope
        validate_benchmark_config(config)
        fake = ModuleType("diffusers")
        fake.Flux2KleinPipeline = Loaded
        event = mock.MagicMock()
        event.return_value.elapsed_time.return_value = 1000.0
        patches = [mock.patch.dict(sys.modules, {"diffusers": fake}),
                   mock.patch.object(torch.cuda, "synchronize", lambda: None),
                   mock.patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
                   mock.patch.object(torch.cuda, "max_memory_allocated", lambda device=None: 0),
                   mock.patch.object(torch.cuda, "max_memory_reserved", lambda device=None: 0),
                   mock.patch.object(torch.cuda, "Event", event),
                   mock.patch.object(torch, "Generator", lambda device=None, _cls=torch.Generator: _cls()),
                   mock.patch.object(DiffusersBackend, "_prompt_metrics", lambda self, prompt: {})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        backend = DiffusersBackend(config)
        backend.initialize()
        request = InferenceRequest(sample_id="s", instruction="edit", input_image=None, input_path=Path("x"),
                                   seed=11, width=8, height=8)
        return backend, request

    def test_metrics_carry_the_per_image_report(self) -> None:
        backend, request = self.make_backend(settings(mode="adaptive", tau=1e9))
        for _ in range(2):  # the controller starts every image from scratch
            metrics = backend.generate(request).metrics
            report = metrics["cache_scope"]
            self.assertEqual(report["transformer_forwards"], 2 * sum(forced_steps(6, 0.1, 1)))
            self.assertEqual(report["mode"], "adaptive")

    def test_close_releases_the_controller_and_with_it_the_transformer(self) -> None:
        backend, _ = self.make_backend(settings(mode="trace"))
        self.assertIsNotNone(backend._cache_scope)
        backend.close()
        self.assertIsNone(backend._cache_scope)  # else the runner's GPU cleanup check sees the weights retained

    def test_without_the_section_nothing_is_installed(self) -> None:
        backend, request = self.make_backend(None)
        self.assertNotIn("cache_scope", backend.generate(request).metrics)


# --------------------------------------------------------------------------- configs and calibration





def calibration_samples() -> list[str]:
    return sorted(load_json(CALIBRATION)["samples"])


if __name__ == "__main__":
    unittest.main()
