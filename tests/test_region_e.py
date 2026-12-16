from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.region_e import (  # noqa: E402
    OFFICIAL_28,
    OFFICIAL_GAMMA_2509_28,
    RegionEController,
    RegionESettings,
    VelocityDecayCache,
    partition,
    remove_scattered_points,
    run_transformer,
    stage_plan,
)

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

try:
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel
except Exception:  # diffusers is only installed in the inference environment
    QwenImageTransformer2DModel = None


def _generator():
    spec = importlib.util.spec_from_file_location("generate_r9_configs", PROJECT_ROOT / "scripts" / "generate_r9_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SettingsTest(unittest.TestCase):
    def test_official_values_are_accepted_on_28_steps(self) -> None:
        s = RegionESettings.from_config({**OFFICIAL_28, "gamma": list(OFFICIAL_GAMMA_2509_28)}, 28)
        self.assertEqual((s.warmup_step, s.post_step, s.refresh_step, s.threshold, s.cache_threshold),
                         (6, 2, (16,), 0.80, 0.03))
        self.assertEqual(RegionESettings.from_config(s.to_dict(), 28), s)
        self.assertTrue(s.avd)

    def test_invalid_configs_are_rejected(self) -> None:
        good = {**OFFICIAL_28, "gamma": list(OFFICIAL_GAMMA_2509_28)}
        for patch in ({"unknown": 1}, {"warmup_step": 0}, {"refresh_step": [7]}, {"refresh_step": [26]},
                      {"refresh_step": [12, 13]}, {"refresh_step": 16}, {"threshold": 2.0}, {"gamma": [1.0] * 5},
                      {"gamma": None}, {"cache_threshold": -1}, {"enabled": "yes"}, {"post_step": -1}):
            with self.assertRaises(ValueError, msg=str(patch)):
                RegionESettings.from_config({**good, **patch}, 28)

    def test_passthrough_needs_nothing_else(self) -> None:
        s = RegionESettings.from_config({"enabled": False}, 40)
        self.assertFalse(s.enabled)
        self.assertEqual(stage_plan(s, 40), (["sts"] * 40, []))

    def test_stage_plan_matches_the_official_schedule(self) -> None:
        s = RegionESettings.from_config({**OFFICIAL_28, "gamma": list(OFFICIAL_GAMMA_2509_28)}, 28)
        kinds, boundaries = stage_plan(s, 28)
        self.assertEqual(kinds[:6], ["sts"] * 5 + ["arp"])
        self.assertEqual(kinds[15], "refresh")
        self.assertEqual(kinds[26:], ["sms", "sms"])
        self.assertEqual(kinds.count("rags"), 28 - 6 - 1 - 2)
        self.assertEqual(boundaries, [15, 26])  # official: prev_refresh_step 15, then 28 - 2 + 1 - 1



def _official_kernel(size: int, kind: str):
    if kind == "square":
        return torch.ones(1, 1, size, size)
    kernel = torch.zeros(1, 1, size, size)
    kernel[0, 0, size // 2, :] = 1
    kernel[0, 0, :, size // 2] = 1
    return kernel


def _official_token_selector(t1, t2, k, height, width, erosion_dilation):
    """Copy of RegionE/QwenImageEditPlus/utils.py token_selector (cosine path), grid given in tokens."""
    batch_size, seq_length, _ = t1.shape
    similarity = torch.sum(F.normalize(t1, dim=-1) * F.normalize(t2, dim=-1), dim=-1)
    selected_mask = similarity <= k
    if erosion_dilation:
        selected_mask = selected_mask.float().squeeze().reshape(height, width)
        image = selected_mask.unsqueeze(0).unsqueeze(0)
        erosion = _official_kernel(3, "cross")
        conv = F.conv2d(image.float(), erosion, padding=1)
        eroded = (conv == erosion.sum()).float()
        dilation = _official_kernel(5, "square")
        selected_mask = (F.conv2d(eroded, dilation, padding=2) > 0).float().squeeze()
        selected_mask = selected_mask.bool().flatten().unsqueeze(0)
    ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1)
    return ids[selected_mask].unsqueeze(0), ids[~selected_mask].view(batch_size, -1)


@unittest.skipIf(torch is None, "torch not installed")
class OfficialRulesTest(unittest.TestCase):
    def test_partition_matches_official_token_selector(self) -> None:
        torch.manual_seed(0)
        for erosion_dilation in (False, True):
            x0, ref = torch.randn(1, 12 * 10, 64), torch.randn(1, 12 * 10, 64)
            ref[:, :70] = x0[:, :70] + 0.1 * torch.randn(1, 70, 64)
            edited, unedited, _, info = partition(x0, ref, 0.8, 12, 10, erosion_dilation)
            ref_edited, ref_unedited = _official_token_selector(x0, ref, 0.8, 12, 10, erosion_dilation)
            self.assertEqual(edited.tolist(), ref_edited[0].tolist())
            self.assertEqual(unedited.tolist(), ref_unedited[0].tolist())
            self.assertAlmostEqual(info["edited_fraction"], len(edited) / 120)

    def test_morphology_removes_isolated_points_and_grows_regions(self) -> None:
        mask = torch.zeros(9, 9, dtype=torch.bool)
        mask[0, 8] = True              # isolated: eroded away
        mask[3:6, 3:6] = True          # survives erosion only at the centre, then grows to 5x5
        out = remove_scattered_points(mask)
        self.assertFalse(out[0, 8])
        self.assertTrue(out[2:7, 2:7].all())
        self.assertEqual(int(out.sum()), 25)

    def test_decay_cache_matches_the_official_loop(self) -> None:
        gamma = torch.tensor(OFFICIAL_GAMMA_2509_28, dtype=torch.float16)
        timesteps = torch.linspace(1000, 1000 / 28, 28)
        w, n, p, refresh, delta = 6, 28, 2, 15, 0.03
        ours, theirs = VelocityDecayCache(delta), []
        accumulate = 1
        decisions = []
        for i, t in enumerate(timesteps):  # literal copy of the official decision block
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


@unittest.skipIf(torch is None or QwenImageTransformer2DModel is None, "needs torch and diffusers")
class TinyTransformerTest(unittest.TestCase):
    """A 3-block Qwen transformer with zero_cond_t, driven like QwenImageEditPlusPipeline."""

    ROWS, COLS, TEXT, STEPS = 8, 8, 5, 12

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = QwenImageTransformer2DModel(
            patch_size=2, in_channels=8, out_channels=2, num_layers=3, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=12, axes_dims_rope=(4, 6, 6), zero_cond_t=True,
        ).eval()
        n = self.ROWS * self.COLS
        self.n = n
        self.noise = torch.randn(1, n, 8)
        self.reference = torch.randn(1, n, 8)
        self.prompt = torch.randn(1, self.TEXT, 12)
        self.negative = torch.randn(1, self.TEXT - 2, 12)
        self.shapes = [[(1, self.ROWS, self.COLS), (1, self.ROWS, self.COLS)]]
        self.gamma = [1.08] * 6 + [1.0] * (self.STEPS - 1 - 6)  # ratio ~0.99 then ~0.92

    def scheduler(self):
        scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0)
        scheduler.set_timesteps(self.STEPS)
        scheduler.set_begin_index(0)
        return scheduler

    def kwargs(self, x, t, prompt):
        return dict(hidden_states=torch.cat([x, self.reference], dim=1), timestep=(t / 1000).view(1),
                    encoder_hidden_states=prompt, encoder_hidden_states_mask=None, img_shapes=self.shapes,
                    attention_kwargs={}, return_dict=False)

    def pipeline(self, forward, scheduler) -> torch.Tensor:
        from editpace.freeze_plan import guided_velocity

        x = self.noise.clone()
        with torch.no_grad():
            for t in scheduler.timesteps:
                c = forward(**self.kwargs(x, t, self.prompt))[0][:, : self.n]
                u = forward(**self.kwargs(x, t, self.negative))[0][:, : self.n]
                x = scheduler.step(guided_velocity(c, u, 4.0), t, x, return_dict=False)[0]
        return x

    def settings(self, **raw) -> RegionESettings:
        base = {"warmup_step": 3, "post_step": 2, "refresh_step": [7], "threshold": 0.0, "cache_threshold": 0.05,
                "erosion_dilation": False, "gamma": self.gamma}
        return RegionESettings.from_config({**base, **raw}, self.STEPS)

    def controlled(self, settings: RegionESettings):
        scheduler = self.scheduler()
        controller = RegionEController(self.model, scheduler, settings, 4.0, self.STEPS)
        forward = controller.wrap_forward(self.model.forward)
        scheduler.step = controller.wrap_step(scheduler.step)
        return self.pipeline(forward, scheduler), controller

    def test_passthrough_is_bit_identical(self) -> None:
        dense = self.pipeline(self.model.forward, self.scheduler())
        out, controller = self.controlled(RegionESettings.from_config({"enabled": False}, self.STEPS))
        self.assertTrue(torch.equal(out, dense))
        report = controller.report()
        self.assertEqual(report["full_forwards"], 2 * self.STEPS)
        self.assertEqual(len(report["velocity_norms"]), self.STEPS)

    def test_compact_forward_with_same_step_kv_matches_dense(self) -> None:
        controller = RegionEController(self.model, self.scheduler(), self.settings(), 4.0, self.STEPS)
        attn = controller._attn
        kwargs = self.kwargs(self.noise, torch.tensor(500.0), self.prompt)
        store = []
        with torch.no_grad():
            dense = run_transformer(self.model, attn, kwargs, capture=lambda l, tk, tv, k, v: store.append((k, v)))
            edited = torch.tensor([0, 3, 9, 10, 40, 63])
            rows = torch.tensor([i for i in range(2 * self.n) if i not in edited.tolist()])
            context = [(k.index_select(1, rows), v.index_select(1, rows)) for k, v in store]
            compact = run_transformer(self.model, attn, kwargs, keep=edited, context=context)
        self.assertTrue(torch.allclose(compact, dense[:, edited], atol=1e-5, rtol=1e-4))

    def official(self, s: RegionESettings) -> torch.Tensor:
        """Literal port of the official RegionE pipeline loop, scheduler and MANAGER.step (batch 1)."""
        from editpace.freeze_plan import guided_velocity

        scheduler = self.scheduler()
        sigmas, timesteps = scheduler.sigmas, scheduler.timesteps
        n, steps, w, p = self.n, self.STEPS, s.warmup_step, s.post_step
        gamma = torch.tensor(s.gamma, dtype=torch.float16)
        refresh_rt = sorted(s.refresh_step) + [steps - p + 1]
        attn = RegionEController(self.model, scheduler, s, 4.0, steps)._attn  # installs the processors
        latents, edited, unedited, unedited_latent = self.noise.clone(), None, None, None
        prev_refresh = next_refresh = None
        cache, accumulate = None, 1
        kv = [None, None]
        current = 0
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
                            store = [] if capture else None
                            fn = (lambda l, tk, tv, k, v, store=store: store.append((k, v))) if capture else None
                            out = run_transformer(self.model, attn, self.kwargs(latents, t, prompt), capture=fn)
                            if capture:
                                kv[branch] = store
                            outs.append(out[:, :n])
                        else:
                            hidden = torch.zeros(1, n, latents.shape[-1])
                            hidden[:, edited] = latents
                            rows = torch.cat([unedited, torch.arange(n, 2 * n)])
                            context = [(k.index_select(1, rows), v.index_select(1, rows)) for k, v in kv[branch]]
                            outs.append(run_transformer(self.model, attn, self.kwargs(hidden, t, prompt), keep=edited,
                                                        context=context))
                    noise_pred = guided_velocity(outs[0], outs[1], 4.0)
                    cache = noise_pred
                # RegionEFlowMatchEulerDiscreteScheduler.step
                sample = latents.to(torch.float32)
                sigma, dt = sigmas[i], sigmas[i + 1] - sigmas[i]
                split = None
                if current == w - 1:
                    prev_refresh = refresh_rt.pop(0) - 1
                    dt_direct = sigmas[prev_refresh] - sigma
                    x0 = sample + (sigmas[-1] - sigma) * noise_pred
                    e, u = _official_token_selector(x0, self.reference, s.threshold, self.ROWS, self.COLS,
                                                    s.erosion_dilation)
                    edited, unedited = e[0], u[0]
                    split = dt_direct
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
        for raw in ({}, {"cache_threshold": 0.0}, {"refresh_step": [6, 9]}, {"threshold": 0.3}):
            with self.subTest(**{k: str(v) for k, v in raw.items()}):
                s = self.settings(**raw)
                expected, edited = self.official(s)
                out, controller = self.controlled(s)
                report = controller.report()
                self.assertTrue(torch.equal(out, expected), float((out - expected).abs().max()))
                self.assertEqual(report["decision"]["edited_tokens"], len(edited))
                self.assertEqual(report["full_forwards"] + report["compact_forwards"] + report["cached_forwards"]
                                 + report["empty_forwards"], 2 * self.STEPS)
                self.assertGreater(report["compact_forwards"], 0)
                if raw.get("cache_threshold") == 0.0:
                    self.assertEqual(report["cached_forwards"], 0)
        self.assertGreater(self.controlled(self.settings())[1].report()["cached_forwards"], 0)

    def test_unedited_tokens_take_the_one_step_jumps(self) -> None:
        s = self.settings(cache_threshold=0.0)
        scheduler = self.scheduler()
        sigmas = scheduler.sigmas
        out, controller = self.controlled(s)
        req = controller.request
        self.assertGreater(req.unedited.numel(), 0)
        self.assertGreater(req.edited.numel(), 0)
        # After the partition step (2) unedited tokens sit at the refresh step (6); the last jump lands on SMS (10).
        kinds, boundaries = stage_plan(s, self.STEPS)
        self.assertEqual(boundaries, [6, 10])
        self.assertEqual(kinds[2], "arp")
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(sigmas[10]), float(sigmas[6]))


if __name__ == "__main__":
    unittest.main()
