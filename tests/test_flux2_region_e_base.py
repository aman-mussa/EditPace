"""RegionE (arXiv 2510.25590) on FLUX.2-klein-base-9B: settings, official rules, controller, backend, configs."""
from __future__ import annotations

import gc
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.flux2.backends.region_e import (  # noqa: E402
    OFFICIAL_FLUX_KONTEXT_28,
    RegionESettings,
    VelocityDecayCache,
    sigma_mapped_schedule,
    stage_plan,
)
from editpace.flux2.common import load_json  # noqa: E402

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - the numeric tests need torch
    torch = None

try:
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
except Exception:  # diffusers is only installed in the inference environment
    Flux2Transformer2DModel = None

BASE = PROJECT_ROOT / "configs" / "base"
GAMMA_28 = [1.0] * 27


def d0_with(region_e: dict) -> dict:
    config = load_json(BASE / "d0.json")
    config["backend_kwargs"]["region_e"] = region_e
    return config


# --------------------------------------------------------------------------- settings and schedule
class SettingsTest(unittest.TestCase):
    def test_official_flux_kontext_values_are_accepted_on_28_steps(self) -> None:
        s = RegionESettings.from_config({**OFFICIAL_FLUX_KONTEXT_28, "gamma": GAMMA_28}, 28)
        self.assertEqual((s.warmup_step, s.post_step, s.refresh_step, s.threshold, s.cache_threshold),
                         (6, 2, (16,), 0.93, 0.04))
        self.assertEqual(RegionESettings.from_config(s.to_dict(), 28), s)
        self.assertTrue(s.avd)

    def test_invalid_settings_are_rejected(self) -> None:
        good = {**OFFICIAL_FLUX_KONTEXT_28, "gamma": GAMMA_28}
        for patch in ({"unknown": 1}, {"warmup_step": 0}, {"refresh_step": [7]}, {"refresh_step": [26]},
                      {"refresh_step": [12, 13]}, {"refresh_step": 16}, {"threshold": 2.0}, {"gamma": [1.0] * 5},
                      {"gamma": None}, {"cache_threshold": -1}, {"enabled": "yes"}, {"post_step": -1},
                      {"threshold": True}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                RegionESettings.from_config({**good, **patch}, 28)

    def test_disabled_controller_needs_no_schedule(self) -> None:
        s = RegionESettings.from_config({"enabled": False}, 50)
        self.assertFalse(s.enabled)
        self.assertEqual(stage_plan(s, 50), (["sts"] * 50, []))

    def test_stage_plan_matches_the_official_schedule(self) -> None:
        s = RegionESettings.from_config({**OFFICIAL_FLUX_KONTEXT_28, "gamma": GAMMA_28}, 28)
        kinds, boundaries = stage_plan(s, 28)
        self.assertEqual(kinds[:6], ["sts"] * 5 + ["arp"])
        self.assertEqual(kinds[15], "refresh")
        self.assertEqual(kinds[26:], ["sms", "sms"])
        self.assertEqual(kinds.count("rags"), 28 - 6 - 1 - 2)
        self.assertEqual(boundaries, [15, 26])

    def test_sigma_mapping_keeps_the_stage_sigmas_of_this_model(self) -> None:
        # The 28-step schedule maps onto itself; on 50 steps the same sigmas (dynamic shift of
        # Flux2KleinPipeline for a ~1 MP target) fall at partition step 9, refresh 26 and 4 smooth steps.
        self.assertEqual(sigma_mapped_schedule(28, 4096), {"warmup_step": 6, "refresh_step": [16], "post_step": 2})
        self.assertEqual(sigma_mapped_schedule(50, 4096), {"warmup_step": 9, "refresh_step": [26], "post_step": 4})
        self.assertEqual(sigma_mapped_schedule(50, 3600), sigma_mapped_schedule(50, 4096))


@unittest.skipIf(torch is None, "torch not installed")
class OfficialRulesTest(unittest.TestCase):
    @staticmethod
    def official_token_selector(t1, t2, k, height, width, erosion_dilation):
        """Copy of RegionE/FluxKontext/utils.py token_selector (cosine) with its morphology, grid in tokens."""
        batch_size, seq_length, _ = t1.shape
        similarity = torch.sum(F.normalize(t1, dim=-1) * F.normalize(t2, dim=-1), dim=-1)
        selected_mask = similarity <= k
        if erosion_dilation:
            selected_mask = selected_mask.float().squeeze().reshape(height, width)
            image = selected_mask.unsqueeze(0).unsqueeze(0)
            cross = torch.zeros(1, 1, 3, 3)
            cross[0, 0, 1, :] = 1
            cross[0, 0, :, 1] = 1
            eroded = (F.conv2d(image.float(), cross, padding=1) == cross.sum()).float()
            square = torch.ones(1, 1, 5, 5)
            selected_mask = (F.conv2d(eroded, square, padding=2) > 0).float().squeeze().bool().flatten().unsqueeze(0)
        ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1)
        return ids[selected_mask].unsqueeze(0), ids[~selected_mask].view(batch_size, -1)

    def test_partition_matches_the_official_token_selector(self) -> None:
        from editpace.flux2.backends.region_e import partition

        torch.manual_seed(0)
        for erosion_dilation in (False, True):
            x0, ref = torch.randn(1, 12 * 10, 128), torch.randn(1, 12 * 10, 128)
            ref[:, :70] = x0[:, :70] + 0.1 * torch.randn(1, 70, 128)
            edited, unedited, _, info = partition(x0, ref, 0.93, 12, 10, erosion_dilation)
            ref_edited, ref_unedited = self.official_token_selector(x0, ref, 0.93, 12, 10, erosion_dilation)
            self.assertEqual(edited.tolist(), ref_edited[0].tolist())
            self.assertEqual(unedited.tolist(), ref_unedited[0].tolist())
            self.assertAlmostEqual(info["edited_fraction"], len(edited) / 120)

    def test_decay_cache_matches_the_official_loop(self) -> None:
        gamma = torch.tensor([0.98 + 0.002 * i for i in range(27)], dtype=torch.float16)
        timesteps = torch.linspace(1000, 1000 / 28, 28)
        w, n, p, refresh, delta = 6, 28, 2, 15, 0.04
        ours, theirs, decisions, accumulate = VelocityDecayCache(delta), [], [], 1
        for i, t in enumerate(timesteps):  # literal copy of the decision block of RegionE/FluxKontext/inplace.py
            if i <= w or i > n - p - 1 or i == refresh:
                should, accumulate = False, 1
            else:
                ratio = gamma[i - 1] * (1 + (t - timesteps[i - 1]) / 1000)
                if ratio >= 1:
                    should, accumulate = False, 1
                else:
                    accumulate = accumulate * ratio
                    if 1 - accumulate > delta:
                        should, accumulate = False, 1
                    else:
                        should = True
            theirs.append(should)
            forced = i <= w or i > n - p - 1 or i == refresh
            ratio = None if forced else gamma[i - 1] * (1 + (t - timesteps[i - 1]) / 1000)
            decisions.append(ours.decide(forced, ratio))
        self.assertEqual(decisions, theirs)
        self.assertTrue(any(decisions))


# --------------------------------------------------------------------------- config contract


# --------------------------------------------------------------------------- scripts


# --------------------------------------------------------------------------- backend cleanup (no GPU needed)


# --------------------------------------------------------------------------- a tiny Flux2 transformer
@unittest.skipIf(torch is None or Flux2Transformer2DModel is None, "needs torch and diffusers")
class TinyFlux2Test(unittest.TestCase):
    """A 2 + 2 block Flux2Transformer2DModel driven by a copy of the Flux2KleinPipeline denoising loop."""

    ROWS, COLS, TEXT, STEPS, C = 8, 8, 5, 12, 8

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = Flux2Transformer2DModel(
            patch_size=1, in_channels=self.C, num_layers=2, num_single_layers=2, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=12, timestep_guidance_channels=32,
            axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
        ).eval()
        self.n = self.ROWS * self.COLS
        self.noise = torch.randn(1, self.n, self.C)
        self.reference = torch.randn(1, self.n, self.C)
        self.reference[:, : self.n // 2] = self.noise[:, : self.n // 2]  # half the image close to the input
        self.prompt = torch.randn(1, self.TEXT, 12)
        self.negative = torch.randn(1, self.TEXT, 12)
        self.gamma = [1.08] * 6 + [1.0] * (self.STEPS - 1 - 6)

    # ids exactly as Flux2KleinPipeline builds them: target t=0, reference t=10, text (0, 0, 0, l)
    def ids(self, ref_rows: int | None = None, ref_cols: int | None = None):
        ref_rows, ref_cols = ref_rows or self.ROWS, ref_cols or self.COLS
        target = torch.cartesian_prod(torch.arange(1), torch.arange(self.ROWS), torch.arange(self.COLS),
                                      torch.arange(1))
        ref = torch.cartesian_prod(torch.tensor([10]), torch.arange(ref_rows), torch.arange(ref_cols), torch.arange(1))
        text = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(self.TEXT))
        return torch.cat([target, ref])[None], text[None]

    def scheduler(self):
        scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0)
        scheduler.set_timesteps(self.STEPS)
        scheduler.set_begin_index(0)
        return scheduler

    def kwargs(self, x, t, prompt, reference=None, ids=None):
        img_ids, txt_ids = ids or self.ids()
        reference = self.reference if reference is None else reference
        return dict(hidden_states=torch.cat([x, reference], dim=1), timestep=(t / 1000).expand(1), guidance=None,
                    encoder_hidden_states=prompt, txt_ids=txt_ids, img_ids=img_ids, joint_attention_kwargs=None,
                    return_dict=False)

    def pipeline(self, transformer, scheduler, reference=None, ids=None) -> "torch.Tensor":
        x = self.noise.clone()
        with torch.no_grad():
            for t in scheduler.timesteps:
                with transformer.cache_context("cond"):
                    c = transformer(**self.kwargs(x, t, self.prompt, reference, ids))[0][:, : self.n]
                with transformer.cache_context("uncond"):
                    u = transformer(**self.kwargs(x, t, self.negative, reference, ids))[0][:, : self.n]
                x = scheduler.step(u + 4.0 * (c - u), t, x, return_dict=False)[0]
        return x

    def settings(self, **raw) -> RegionESettings:
        base = {"warmup_step": 3, "post_step": 2, "refresh_step": [7], "threshold": 0.0, "cache_threshold": 0.05,
                "erosion_dilation": False, "gamma": self.gamma}
        return {**base, **raw}

    def controlled(self, raw: dict, reference=None, ids=None, encoder=None):
        from editpace.flux2.backends.region_e import RegionEController

        scheduler = self.scheduler()
        pipeline = SimpleNamespace(transformer=self.model, scheduler=scheduler)
        controller = RegionEController.install(pipeline, raw, num_steps=self.STEPS, guidance_scale=4.0)
        if encoder is not None:
            controller._encode_reference = encoder
        controller.reset(image="input image")
        out = self.pipeline(self.model, scheduler, reference, ids)
        return out, controller

    def test_passthrough_is_bit_identical_and_counts_every_token(self) -> None:
        dense = self.pipeline(self.model, self.scheduler())
        out, controller = self.controlled({"enabled": False})
        self.assertTrue(torch.equal(out, dense))
        report = controller.report()
        self.assertEqual(report["full_forwards"], 2 * self.STEPS)
        self.assertEqual(report["compact_forwards"] + report["cached_forwards"], 0)
        self.assertEqual(report["image_token_fraction"], 1.0)
        self.assertEqual(len(report["velocity_norms"]), self.STEPS)
        controller.close()

    def test_compact_forward_with_same_step_kv_matches_dense(self) -> None:
        from editpace.flux2.backends.region_e import AttnState, install_processors, run_transformer

        state = AttnState()
        install_processors(self.model, state)
        kwargs = self.kwargs(self.noise, torch.tensor(500.0), self.prompt)
        store = {}
        with torch.no_grad():
            dense = run_transformer(self.model, state, kwargs,
                                    capture=lambda layer, k, v: store.__setitem__(layer, (k, v)))
            edited = torch.tensor([0, 3, 9, 10, 40, 63])
            rows = torch.tensor([i for i in range(2 * self.n) if i not in edited.tolist()])
            context = [(store[i][0].index_select(1, rows), store[i][1].index_select(1, rows))
                       for i in range(len(store))]
            compact = run_transformer(self.model, state, kwargs, keep=edited, context=context)
        self.assertEqual(len(store), 4)  # every double- and single-stream attention layer
        self.assertTrue(torch.allclose(compact, dense[:, edited], atol=1e-5, rtol=1e-4))

    def official(self, raw: dict) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Literal port of RegionE/FluxKontext (pipeline loop, scheduler, MANAGER.step) with two guidance branches."""
        from editpace.flux2.backends.region_e import AttnState, install_processors, run_transformer

        s = RegionESettings.from_config(raw, self.STEPS)
        scheduler = self.scheduler()
        sigmas, timesteps = scheduler.sigmas, scheduler.timesteps
        n, steps, w, p = self.n, self.STEPS, s.warmup_step, s.post_step
        gamma = torch.tensor(s.gamma, dtype=torch.float16)
        refresh_rt = sorted(s.refresh_step) + [steps - p + 1]
        state = AttnState()
        install_processors(self.model, state)
        latents, edited, unedited, unedited_latent = self.noise.clone(), None, None, None
        prev_refresh = next_refresh = None
        cache, accumulate, kv, current = None, 1, [None, None], 0
        with torch.no_grad():
            for i, t in enumerate(timesteps):
                ratio = None
                if current <= w or current > steps - p - 1 or current == prev_refresh:
                    should, accumulate = False, 1
                else:
                    ratio = gamma[i - 1] * (1 + (t - timesteps[i - 1]) / 1000)
                    if ratio >= 1:
                        should, accumulate = False, 1
                    else:
                        accumulate = accumulate * ratio
                        should = not bool(1 - accumulate > s.cache_threshold)
                        if not should:
                            accumulate = 1
                if should:
                    if cache.shape[1] != latents.shape[1]:
                        cache = cache[:, edited]
                    noise_pred = cache * ratio
                else:
                    full_input = current <= w - 1 or current > steps - p - 1 or current == prev_refresh
                    capture = current == w - 1 or current == prev_refresh
                    outs = []
                    for branch, prompt in enumerate((self.prompt, self.negative)):
                        if full_input:
                            store = {}
                            fn = (lambda layer, k, v, store=store: store.__setitem__(layer, (k, v))) if capture else None
                            out = run_transformer(self.model, state, self.kwargs(latents, t, prompt), capture=fn)
                            if capture:
                                kv[branch] = [store[i] for i in range(len(store))]
                            outs.append(out[:, :n])
                        else:  # condition dropout: only the edited target tokens enter the transformer
                            hidden = torch.zeros(1, n, latents.shape[-1])
                            hidden[:, edited] = latents
                            rows = torch.cat([unedited, torch.arange(n, 2 * n)])
                            context = [(k.index_select(1, rows), v.index_select(1, rows)) for k, v in kv[branch]]
                            outs.append(run_transformer(self.model, state, self.kwargs(hidden, t, prompt), keep=edited,
                                                        context=context))
                    noise_pred = outs[1] + 4.0 * (outs[0] - outs[1])
                    cache = noise_pred
                # RegionEFlowMatchEulerDiscreteScheduler.step
                sample = latents.to(torch.float32)
                sigma, dt = sigmas[i], sigmas[i + 1] - sigmas[i]
                split = None
                if current == w - 1:
                    prev_refresh = refresh_rt.pop(0) - 1
                    x0 = sample + (sigmas[-1] - sigma) * noise_pred
                    e, u = OfficialRulesTest.official_token_selector(x0, self.reference, s.threshold, self.ROWS,
                                                                     self.COLS, s.erosion_dilation)
                    edited, unedited = e[0], u[0]
                    split = sigmas[prev_refresh] - sigma
                elif prev_refresh is not None and current == prev_refresh and refresh_rt:
                    next_refresh = refresh_rt.pop(0) - 1
                    split = sigmas[next_refresh] - sigma
                if split is not None:
                    prev = torch.zeros_like(sample)
                    prev[:, edited] = sample[:, edited] + dt * noise_pred[:, edited]
                    prev[:, unedited] = sample[:, unedited] + split * noise_pred[:, unedited]
                else:
                    prev = sample + dt * noise_pred
                latents = prev.to(noise_pred.dtype)
                # MANAGER.step
                current += 1
                if current == w:
                    unedited_latent, latents = latents[:, unedited], latents[:, edited]
                elif current == steps - p:
                    full = torch.zeros(1, n, latents.shape[-1])
                    full[:, edited], full[:, unedited] = latents, unedited_latent
                    latents, prev_refresh = full, None
                elif prev_refresh is not None and current == prev_refresh:
                    full = torch.zeros(1, n, latents.shape[-1])
                    full[:, edited], full[:, unedited] = latents, unedited_latent
                    latents = full
                elif prev_refresh is not None and current == prev_refresh + 1:
                    unedited_latent, latents = latents[:, unedited], latents[:, edited]
                    prev_refresh = next_refresh
        return latents, edited

    def test_controller_matches_a_literal_port_of_the_official_loop(self) -> None:
        for patch in ({}, {"cache_threshold": 0.0}, {"refresh_step": [6, 9]}, {"threshold": 0.3}):
            with self.subTest(**{k: str(v) for k, v in patch.items()}):
                raw = self.settings(**patch)
                expected, edited = self.official(raw)
                out, controller = self.controlled(raw)
                report = controller.report()
                self.assertTrue(torch.equal(out, expected), float((out - expected).abs().max()))
                self.assertEqual(report["decision"]["edited_tokens"], len(edited))
                self.assertEqual(report["full_forwards"] + report["compact_forwards"] + report["cached_forwards"]
                                 + report["empty_forwards"], 2 * self.STEPS)
                self.assertGreater(report["compact_forwards"], 0)
                if patch.get("cache_threshold") == 0.0:
                    self.assertEqual(report["cached_forwards"], 0)
                # image tokens computed: target + reference on full forwards, edited target rows on compact ones
                expected_tokens = (report["full_forwards"] * 2 * self.n
                                   + report["compact_forwards"] * report["decision"]["edited_tokens"])
                self.assertEqual(report["image_tokens_computed"], expected_tokens)
                self.assertAlmostEqual(report["image_token_fraction"], expected_tokens / (2 * self.STEPS * 2 * self.n))
                controller.close()

    def test_a_reference_on_another_grid_is_re_encoded_at_the_target_size(self) -> None:
        # Flux2KleinPipeline keeps the reference at its own resolution; the partition then compares with the
        # input image encoded on the target grid (here: a stub returning the stored latent).
        small = torch.randn(1, 4 * 4, self.C)
        ids = self.ids(4, 4)
        calls = []

        def encoder(rows, cols, device, dtype):
            calls.append((rows, cols))
            return self.reference.to(device=device, dtype=dtype)

        out, controller = self.controlled(self.settings(cache_threshold=0.0), reference=small, ids=ids,
                                          encoder=encoder)
        report = controller.report()
        self.assertEqual(calls, [(self.ROWS, self.COLS)])
        self.assertEqual(report["reference_source"], "encoded_at_target_grid")
        self.assertEqual(report["num_reference_tokens"], 16)
        self.assertTrue(report["eligible"])
        self.assertTrue(torch.isfinite(out).all())
        controller.close()

    def test_the_target_grid_reference_is_the_whole_input_resized_not_a_cropped_canvas(self) -> None:
        # Regression: preprocess(..., resize_mode="crop") pastes an upscaled image onto a black canvas.
        import numpy as np
        from PIL import Image
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
        from editpace.flux2.backends.region_e import RegionEController

        seen = {}

        def encode_vae(image, generator):
            seen["image"] = image
            return image[:, :, ::16, ::16].repeat(1, 3, 1, 1)[:, :8]

        pipeline = SimpleNamespace(
            transformer=self.model, scheduler=self.scheduler(), vae_scale_factor=8, vae=SimpleNamespace(dtype=torch.float32),
            image_processor=Flux2ImageProcessor(vae_scale_factor=16), _encode_vae_image=encode_vae,
            _pack_latents=lambda x: x.reshape(1, x.shape[1], -1).permute(0, 2, 1))
        controller = RegionEController(pipeline, RegionESettings.from_config(self.settings(), self.STEPS), self.STEPS, 4.0)
        controller.reset(Image.fromarray(np.full((40, 48, 3), 200, dtype=np.uint8)))  # small, uniform grey input
        latent = controller._encode_reference(4, 5, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(seen["image"].shape), (1, 3, 64, 80))
        self.assertTrue(torch.allclose(seen["image"], torch.full_like(seen["image"], 200 / 127.5 - 1), atol=0.02))
        self.assertEqual(tuple(latent.shape), (1, 20, 8))
        controller.close()

    def test_close_restores_the_transformer_and_drops_every_reference(self) -> None:

        processors = [b.attn.processor for b in self.model.transformer_blocks]
        processors += [b.attn.processor for b in self.model.single_transformer_blocks]
        scheduler = self.scheduler()
        original_step = scheduler.step
        out, controller = self.controlled(self.settings())
        pipeline_scheduler = controller.scheduler
        controller.close()
        self.assertNotIn("forward", self.model.__dict__)
        self.assertNotIn("cache_context", self.model.__dict__)
        self.assertNotIn("step", pipeline_scheduler.__dict__)
        self.assertEqual([b.attn.processor for b in self.model.transformer_blocks]
                         + [b.attn.processor for b in self.model.single_transformer_blocks], processors)
        self.assertIsNone(controller.transformer)
        self.assertIsNone(controller.pipeline)
        self.assertIsNone(controller.request)
        ref = weakref.ref(self.model)
        del self.model, out, pipeline_scheduler
        gc.collect()
        self.assertIsNone(ref())
        del original_step


if __name__ == "__main__":
    unittest.main()
