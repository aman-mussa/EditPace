from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.freeze_plan import (
    BranchCache,
    CacheSettings,
    FreezePlanController,
    FreezePlanSettings,
    TaylorSeer,
    _Layout,
    frozen_velocity,
    guided_velocity,
    select_active,
)

try:
    import torch
except ImportError:
    torch = None

try:
    from diffusers import QwenImageTransformer2DModel
except Exception:  # diffusers is only installed in the inference environment
    QwenImageTransformer2DModel = None

try:
    from cache_dit.caching.cache_contexts.calibrators.taylorseer import TaylorSeerState
except Exception:
    TaylorSeerState = None


class SettingsTest(unittest.TestCase):
    def test_defaults_follow_the_paper(self) -> None:
        s = FreezePlanSettings.from_config({"cache": {"threshold": 0.3}}, num_steps=40)
        self.assertEqual((s.decision_step, s.refresh_step, s.mad_scale, s.dilate, s.anchor, s.context),
                         (4, 21, 2.0, 1, "x0", "live"))
        self.assertEqual((s.cache.fn_blocks, s.cache.taylor_order, s.cache.warmup_steps), (1, 1, 4))
        self.assertEqual(FreezePlanSettings.from_config(s.to_dict(), 40), s)

    def test_invalid_configs_are_rejected(self) -> None:
        for raw in (
            {"unknown": 1},
            {"decision_step": 40},
            {"refresh_step": 2},                 # before the decision
            {"refresh_step": 40},
            {"anchor": "noise"},
            {"context": "prefix"},
            {"fallback_median": 0},
            {"cache": {}},                       # threshold required
            {"cache": {"threshold": 0.3, "fn": 1}},
            {"freeze": "yes"},
        ):
            with self.assertRaises(ValueError, msg=str(raw)):
                FreezePlanSettings.from_config(raw, num_steps=40)


@unittest.skipIf(torch is None, "torch not installed")
class MathTest(unittest.TestCase):
    def test_guided_velocity_matches_the_pipeline_formula(self) -> None:
        torch.manual_seed(0)
        c, u = torch.randn(1, 5, 8), torch.randn(1, 5, 8)
        comb = u + 4.0 * (c - u)
        expected = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        self.assertTrue(torch.equal(guided_velocity(c, u, 4.0), expected))

    def test_identical_branches_pass_through_cfg_unchanged(self) -> None:
        v = torch.randn(1, 5, 8)
        self.assertTrue(torch.allclose(guided_velocity(v, v, 4.0), v, atol=1e-6))

    def test_frozen_token_reaches_its_anchor_under_euler(self) -> None:
        """Prop. 1: x_k - c = (sigma_k / sigma_k0)(x_k0 - c), so x_K = c at sigma_K = 0."""
        torch.manual_seed(0)
        sigmas = torch.tensor([0.9, 0.7, 0.4, 0.2, 0.05, 0.0], dtype=torch.float64)
        x0, anchor = torch.randn(1, 3, 4, dtype=torch.float64), torch.randn(1, 3, 4, dtype=torch.float64)
        x = x0.clone()
        for k in range(len(sigmas) - 1):
            v = (x - anchor) / sigmas[k]
            x = x + (sigmas[k + 1] - sigmas[k]) * v
            self.assertTrue(torch.allclose(x - anchor, sigmas[k + 1] / sigmas[0] * (x0 - anchor)))
        self.assertTrue(torch.allclose(x, anchor, atol=1e-12))

    def test_frozen_velocity_avoids_zero_norm(self) -> None:
        x = torch.zeros(1, 2, 4)
        v = frozen_velocity(x, torch.zeros(1, 2, 4), 0.5)
        self.assertTrue((torch.norm(v, dim=-1) > 0).all())
        self.assertLess(float(v.abs().max()), 1e-5)

    def test_select_active_threshold_dilation_and_fallback(self) -> None:
        distance = torch.full((6, 6), 0.1)
        distance[2, 2] = 5.0
        distance += torch.linspace(0, 0.01, 36).view(6, 6)  # tiny spread so MAD > 0
        active, info = select_active(distance.flatten(), 6, 6, 2.0, 0, None)
        self.assertEqual(active.view(6, 6).nonzero().tolist(), [[2, 2]])
        dilated, _ = select_active(distance.flatten(), 6, 6, 2.0, 1, None)
        self.assertEqual(int(dilated.sum()), 9)
        self.assertTrue(dilated.view(6, 6)[1:4, 1:4].all())
        self.assertFalse(info["fallback"])
        everything, info = select_active(distance.flatten(), 6, 6, 2.0, 1, 0.05)
        self.assertTrue(info["fallback"] and bool(everything.all()))


@unittest.skipIf(torch is None, "torch not installed")
class CacheTest(unittest.TestCase):
    def test_taylor_forecast_is_linear_in_elapsed_steps(self) -> None:
        seer = TaylorSeer(1)
        for step, value in [(0, 1.0), (1, 2.0), (2, 3.0), (3, 5.0)]:
            seer.update(torch.tensor([value]), step)
        self.assertEqual(float(seer.approximate(4)), 7.0)  # 5 + 2 * 1
        self.assertEqual(float(seer.approximate(5)), 9.0)
        seer.update(torch.tensor([6.0]), 6)                  # window of 3 steps
        self.assertAlmostEqual(float(seer.terms[1]), 1 / 3, places=6)

    def test_taylor_gather_keeps_rows(self) -> None:
        seer = TaylorSeer(1)
        for step in range(4):
            seer.update(torch.arange(6.0).view(1, 6, 1) * step, step)
        seer.gather(torch.tensor([1, 4]))
        self.assertEqual(seer.approximate(4).flatten().tolist(), [4.0, 16.0])

    @unittest.skipIf(TaylorSeerState is None, "cache-dit not installed")
    def test_taylor_matches_cache_dit(self) -> None:
        torch.manual_seed(0)
        ours, theirs = TaylorSeer(1), TaylorSeerState(n_derivatives=1)
        theirs.reset()
        computed = {0, 1, 2, 3, 5, 6, 9, 13}
        for step in range(16):
            theirs.mark_step_begin()
            if step in computed:
                y = torch.randn(1, 4, 3, dtype=torch.bfloat16)
                ours.update(y, step)
                theirs.update(y)
            else:
                self.assertTrue(torch.equal(ours.approximate(step), theirs.approximate()), step)

    def test_can_cache_follows_cache_dit_rules(self) -> None:
        cache = BranchCache(CacheSettings(threshold=0.3, warmup_steps=2, max_continuous_cached_steps=2))
        residual = torch.ones(1, 4, 3)
        self.assertFalse(cache.can_cache(1, residual))            # warmup
        self.assertFalse(cache.can_cache(2, residual))            # no previous residual
        cache.fn_residual = residual
        self.assertTrue(cache.can_cache(2, residual * 1.1))       # diff 0.1
        cache.add_cached_step(2)
        self.assertFalse(cache.can_cache(3, residual * 2.0))      # diff 1.0
        self.assertFalse(cache.can_cache(3, torch.ones(1, 5, 3)))  # shape changed
        cache.add_cached_step(3)
        self.assertEqual(cache.continuous, 2)
        self.assertFalse(cache.can_cache(4, residual))            # continuous limit, resets the counter
        self.assertEqual(cache.continuous, 0)
        always = BranchCache(CacheSettings(threshold=1.0, warmup_steps=0))
        always.fn_residual = residual
        self.assertTrue(always.can_cache(0, residual * 100))


@unittest.skipIf(torch is None or QwenImageTransformer2DModel is None, "needs torch and diffusers")
class TinyTransformerTest(unittest.TestCase):
    """A 3-block Qwen transformer with zero_cond_t, driven like QwenImageEditPlusPipeline."""

    ROWS, COLS, TEXT, STEPS = 4, 6, 5, 8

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
        self.reference[:, : n // 2] = self.noise[:, : n // 2] * 0.1  # half of the image "unchanged"
        self.prompt = torch.randn(1, self.TEXT, 12)
        self.negative = torch.randn(1, self.TEXT - 2, 12)
        self.sigmas = torch.cat([torch.linspace(1.0, 0.1, self.STEPS), torch.zeros(1)])
        self.shapes = [[(1, self.ROWS, self.COLS), (1, self.ROWS, self.COLS)]]

    def kwargs(self, x: torch.Tensor, step: int, prompt: torch.Tensor) -> dict:
        return dict(hidden_states=torch.cat([x, self.reference], dim=1), timestep=self.sigmas[step].view(1),
                    encoder_hidden_states=prompt, encoder_hidden_states_mask=None, img_shapes=self.shapes,
                    attention_kwargs={}, return_dict=False)

    def pipeline(self, forward) -> torch.Tensor:
        x = self.noise.clone()
        with torch.no_grad():
            for step in range(self.STEPS):
                c = forward(**self.kwargs(x, step, self.prompt))[0][:, : self.n]
                u = forward(**self.kwargs(x, step, self.negative))[0][:, : self.n]
                x = x + (self.sigmas[step + 1] - self.sigmas[step]) * guided_velocity(c, u, 4.0)
        return x

    def controller(self, raw: dict) -> FreezePlanController:
        settings = FreezePlanSettings.from_config({"refresh_step": None, **raw}, self.STEPS)
        return FreezePlanController(self.model, settings, 4.0, lambda: self.sigmas, self.STEPS)

    def test_passthrough_is_bit_identical(self) -> None:
        dense = self.pipeline(self.model.forward)
        controller = self.controller({"freeze": False})
        self.assertTrue(torch.equal(self.pipeline(controller.wrap(self.model.forward)), dense))
        self.assertEqual(controller.report()["full_forwards"], 2 * self.STEPS)

    def _compact_matches_dense(self, context: str) -> None:
        controller = self.controller({"context": context})
        controller.request.num_target = self.n
        kwargs = self.kwargs(self.noise, 1, self.prompt)
        with torch.no_grad():
            fn0, _ = controller._capture_fn(0, "decision")
            dense, _ = controller._run(kwargs, 1, None, False, None, fn0, None, True, None, False)
        capture = controller.request.captures[0]
        active = torch.tensor([0, 3, 7, 8, 20])
        frozen = torch.tensor([i for i in range(self.n) if i not in active.tolist()])
        drop_text = context == "cached"
        keep = active if drop_text else torch.cat([active, torch.arange(self.n, 2 * self.n)])
        modulate = [0] * len(active) + ([] if drop_text else [1] * self.n)
        controller.request.layout = _Layout(keep, active, frozen, drop_text, torch.tensor([modulate], dtype=torch.int))
        controller.request.captures = [capture, list(capture)]
        controller._build_context()
        with torch.no_grad():
            compact, record = controller._run(kwargs, 1, controller.request.layout, drop_text,
                                              controller.request.context[0], None, None, False, None, drop_text)
        self.assertEqual(record["image_rows"], len(keep))
        self.assertTrue(torch.allclose(compact[:, : len(active)], dense[:, active], atol=1e-5, rtol=1e-4))
        if not drop_text:  # reference rows see the same keys as well
            self.assertTrue(torch.allclose(compact[:, len(active):], dense[:, self.n:], atol=1e-5, rtol=1e-4))

    def test_compact_forward_with_same_step_kv_matches_dense_live(self) -> None:
        self._compact_matches_dense("live")

    def test_compact_forward_with_same_step_kv_matches_dense_cached_context(self) -> None:
        self._compact_matches_dense("cached")

    def test_freeze_plan_drives_frozen_tokens_to_their_anchor(self) -> None:
        for context in ("live", "cached"):
            controller = self.controller({"decision_step": 2, "refresh_step": 5, "mad_scale": 0.0, "dilate": 0,
                                          "fallback_median": None, "context": context,
                                          "cache": {"threshold": 0.5, "warmup_steps": 2}, "save_maps": True})
            release = controller._release
            controller._release = lambda: None  # keep the anchors for the check below
            final = self.pipeline(controller.wrap(self.model.forward))
            request = controller.request
            self.assertIsNotNone(request.layout, context)
            frozen = request.layout.frozen
            self.assertGreater(frozen.numel(), 0)
            self.assertTrue(torch.allclose(final[:, frozen], request.anchor_full[:, frozen], atol=1e-5), context)
            report = controller.report()
            kinds = [r["kind"] for r in report["steps"]]
            self.assertEqual(kinds[:4], ["full", "full", "decision", "decision"])
            self.assertEqual(kinds[10:12], ["refresh", "refresh"])
            self.assertEqual(report["full_forwards"] + report["compact_forwards"] + report["cached_full_forwards"]
                             + report["cached_compact_forwards"], 2 * self.STEPS)
            self.assertLess(report["query_fraction_compact"], 1.0)
            release()
            self.assertEqual(request.context, [None, None])
            self.assertIsNone(request.anchor_full)

    def test_taylorseer_alone_caches_after_warmup(self) -> None:
        controller = self.controller({"freeze": False, "refresh_step": None, "cache": {"threshold": 1.0}})
        self.pipeline(controller.wrap(self.model.forward))
        report = controller.report()
        self.assertEqual(report["cached_full_forwards"], 2 * (self.STEPS - 4))
        self.assertEqual(report["branch_cache_disagreements"], 0)

    def test_fallback_keeps_everything_active(self) -> None:
        controller = self.controller({"decision_step": 2, "fallback_median": 1e-6})
        self.pipeline(controller.wrap(self.model.forward))
        self.assertTrue(controller.request.decision["fallback"])
        self.assertIsNone(controller.request.layout)



if __name__ == "__main__":
    unittest.main()
