from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.ref_reuse import (  # noqa: E402
    RefReuseConfig,
    RefReuseController,
    first_crossing,
    is_full_step,
)

try:
    import torch
    from diffusers import QwenImageTransformer2DModel
except ImportError:  # the schedule logic is testable without torch / diffusers
    torch = None


class RefReuseScheduleTest(unittest.TestCase):
    def test_first_crossing_is_the_reactivation_boundary(self) -> None:
        self.assertEqual(first_crossing([0.1, 0.5, 0.2, 0.9], 0.4), 1)
        self.assertIsNone(first_crossing([0.1, 0.2], 0.4))
        self.assertIsNone(first_crossing([5.0], None))  # fixed-interval: never reactivates

    def test_bounded_age_full_refresh(self) -> None:
        last, fulls = None, []
        for step in range(8):
            full = is_full_step(step, last, 3)
            if full:
                last = step
            fulls.append(full)
        self.assertEqual([s for s, f in enumerate(fulls) if f], [0, 3, 6])
        self.assertTrue(all(is_full_step(s, s - 1, 1) for s in range(1, 5)))

    def test_config_validation(self) -> None:
        self.assertEqual(RefReuseConfig.from_config({}).refresh_interval, 1)
        for raw in ({"refresh_interval": 0}, {"threshold": -1}, {"signal": "k"}, {"query_samples": 0},
                    {"diagnostics": 1}, {"unknown": 1}):
            with self.assertRaises((ValueError, TypeError), msg=str(raw)):
                RefReuseConfig.from_config(raw)

    def test_backend_config_selects_branches_and_rejects_cfg_schedule(self) -> None:
        base = {"ref_reuse": {"refresh_interval": 2}, "sampling_params": {"true_cfg_scale": 1.0}}
        self.assertEqual(RefReuseController.from_backend_config(base).branches, 1)
        self.assertEqual(RefReuseController.from_backend_config(
            {**base, "sampling_params": {"true_cfg_scale": 4.0}}).branches, 2)
        with self.assertRaises(ValueError):
            RefReuseController.from_backend_config({**base, "cfg_schedule": {}})


@unittest.skipIf(torch is None, "torch / diffusers not installed")
class RefReuseModelTest(unittest.TestCase):
    """A 3-block Qwen-Image transformer on CPU, driven like QwenImageEditPlusPipeline."""

    N = 6  # target rows (grid 1x2x3); the reference adds another 6
    SHAPES = [[(1, 2, 3), (1, 2, 3)]]

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = QwenImageTransformer2DModel(
            patch_size=2, in_channels=8, out_channels=2, num_layers=3, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=8, axes_dims_rope=(4, 6, 6), zero_cond_t=True,
        ).eval()
        with torch.no_grad():  # random modulation weights so every block depends on the timestep
            for block in self.model.transformer_blocks:
                block.img_mod[1].weight.normal_(0, 0.2)
                block.txt_mod[1].weight.normal_(0, 0.2)
        self.reference = torch.randn(1, self.N, 8)
        self.texts = [torch.randn(1, 5, 8), torch.randn(1, 3, 8)]

    def controlled(self, branches: int = 1, **raw):
        model = copy.deepcopy(self.model)
        controller = RefReuseController(RefReuseConfig.from_config(raw), branches).install(model)
        return model, controller

    def run_steps(self, model, steps=4, branches=1, frozen=False):
        torch.manual_seed(1)
        latents = torch.randn(1, self.N, 8)
        outputs = []
        with torch.inference_mode():
            for step in range(steps):
                sigma = torch.tensor([1.0 if frozen else 1.0 - step / steps])
                for branch in range(branches):
                    out = model(hidden_states=torch.cat([latents, self.reference], dim=1),
                                encoder_hidden_states=self.texts[branch], timestep=sigma,
                                img_shapes=self.SHAPES, return_dict=False)[0][:, : self.N]
                    outputs.append(out)
                if not frozen:
                    latents = latents - 0.25 * outputs[-1]
        return outputs

    def assert_all_equal(self, a, b) -> None:
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_refresh_every_step_is_bit_identical(self) -> None:
        reference = self.run_steps(self.model)
        for raw in ({"refresh_interval": 1}, {"refresh_interval": 1, "diagnostics": True},
                    {"refresh_interval": 1, "threshold": 0.0}):
            model, controller = self.controlled(**raw)
            self.assert_all_equal(self.run_steps(model), reference)
            self.assertEqual(controller.report()["ref_block_fraction"], 1.0)

    def test_cfg_branches_keep_separate_caches_and_stay_bit_identical(self) -> None:
        reference = self.run_steps(self.model, branches=2)
        model, controller = self.controlled(branches=2, refresh_interval=1)
        self.assert_all_equal(self.run_steps(model, branches=2), reference)
        # With reuse, the uncond branch must read its own cache, so frozen inputs still reproduce exactly.
        frozen = self.run_steps(self.model, branches=2, frozen=True)
        model, controller = self.controlled(branches=2, refresh_interval=10)
        out = self.run_steps(model, branches=2, frozen=True)
        for x, y in zip(out, frozen):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
        self.assertEqual([s["full"] for s in controller.report()["steps"]], [True, True] + [False] * 6)

    def test_reuse_with_unchanged_inputs_matches_full_computation(self) -> None:
        # If the target does not move, cached reference K/V equal fresh ones: reuse must be exact.
        full = self.run_steps(self.model, frozen=True)
        for raw in ({"refresh_interval": 10}, {"refresh_interval": 10, "threshold": 1e-9}):
            model, controller = self.controlled(**raw)
            out = self.run_steps(model, frozen=True)
            for x, y in zip(out, full):
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)

    def test_fixed_interval_reuses_every_block_between_refreshes(self) -> None:
        model, controller = self.controlled(refresh_interval=3)
        out = self.run_steps(model, steps=4)
        steps = controller.report()["steps"]
        self.assertEqual([s["full"] for s in steps], [True, False, False, True])
        self.assertEqual([s["ref_blocks_computed"] for s in steps], [3, 0, 0, 3])
        self.assertEqual(controller.report()["ref_block_fraction"], 0.5)
        reference = self.run_steps(self.model, steps=4)
        self.assertTrue(torch.equal(out[0], reference[0]))
        self.assertFalse(torch.allclose(out[1], reference[1]))  # stale reference really changes the output

    def test_threshold_zero_reactivates_at_block_zero_and_reproduces_full(self) -> None:
        model, controller = self.controlled(refresh_interval=10, threshold=0.0)
        self.assert_all_equal(self.run_steps(model), self.run_steps(self.model))
        self.assertEqual([s["boundary"] for s in controller.report()["steps"]], [None, 0, 0, 0])

    def test_infinite_threshold_equals_fixed_interval(self) -> None:
        fixed_model, _ = self.controlled(refresh_interval=10)
        adaptive_model, controller = self.controlled(refresh_interval=10, threshold=1e9)
        self.assert_all_equal(self.run_steps(adaptive_model), self.run_steps(fixed_model))
        self.assertEqual(controller.report()["reactivated_forwards"], 0)

    def test_boundary_is_monotone_and_suffix_computes(self) -> None:
        model, controller = self.controlled(refresh_interval=10, threshold=0.0, diagnostics=True)
        self.run_steps(model)
        with tempfile.TemporaryDirectory() as tmp:
            import numpy as np

            data = np.load(controller.save_diagnostics(Path(tmp)))
            scores = data["score"]  # [forwards, blocks]; only evaluated blocks are finite
        middle = float(np.nanmedian(scores[1:, 0]))
        model, controller = self.controlled(refresh_interval=10, threshold=middle)
        self.run_steps(model)
        for record in controller.report()["steps"][1:]:
            boundary = record["boundary"]
            expected = 0 if boundary is None else record["blocks"] - boundary
            self.assertEqual(record["ref_blocks_computed"], expected)

    def test_signal_ablations_change_only_the_trigger(self) -> None:
        for signal in ("q", "exposure"):
            model, controller = self.controlled(refresh_interval=10, threshold=0.0, signal=signal)
            self.assert_all_equal(self.run_steps(model), self.run_steps(self.model))

    def test_sampled_query_matches_the_block_query(self) -> None:
        model, controller = self.controlled(refresh_interval=1, threshold=0.0, query_samples=4)
        seen = []
        original = controller._after_projection

        def spy(index, img_query, *args):
            seen.append((controller._state.prev_query[index], img_query[:, controller._sample_index]))
            return original(index, img_query, *args)

        controller._after_projection = spy
        self.run_steps(model, steps=2)
        self.assertEqual(len(seen), 6)
        for sampled, block_query in seen:
            torch.testing.assert_close(sampled, block_query, rtol=1e-5, atol=1e-6)

    def test_exposure_mass_matches_explicit_softmax(self) -> None:
        from editpace.ref_reuse import exposure_mass

        torch.manual_seed(3)
        q, k = torch.randn(1, 5, 2, 4), torch.randn(1, 9, 2, 4)
        probs = torch.softmax(torch.einsum("bshd,blhd->bhsl", q, k) / 2.0, dim=-1)
        torch.testing.assert_close(exposure_mass(q, k, 6), probs[0, :, :, 6:].sum(-1).mean(-1))
        mask = torch.ones(1, 1, 1, 9, dtype=torch.bool)
        mask[..., 0] = False
        masked = exposure_mass(q, k, 6, mask)
        self.assertTrue(torch.all(masked > exposure_mass(q, k, 6)))

    def test_fused_exposure_matches_explicit(self) -> None:
        from editpace.ref_reuse import exposure_mass, exposure_mass_fused, reference_indicator

        torch.manual_seed(4)
        q, k = torch.randn(1, 7, 3, 8), torch.randn(1, 20, 3, 8)
        torch.testing.assert_close(exposure_mass_fused(q, k, reference_indicator(k, 11)), exposure_mass(q, k, 11))

    def test_modulation_is_computed_once_per_block(self) -> None:
        model, controller = self.controlled(refresh_interval=10, threshold=0.0)
        calls = []
        for block in model.transformer_blocks:
            linear = block.img_mod[1]
            original = linear.forward
            linear.forward = lambda x, original=original: (calls.append(1), original(x))[1]
        self.run_steps(model, steps=2)
        self.assertEqual(len(calls), 2 * 3)

    def test_diagnostics_record_drift_exposure_and_impact(self) -> None:
        model, controller = self.controlled(refresh_interval=1, diagnostics=True)
        self.run_steps(model, steps=3)
        with tempfile.TemporaryDirectory() as tmp:
            import numpy as np

            data = dict(np.load(controller.save_diagnostics(Path(tmp))))
        self.assertEqual(data["mass"].shape, (3, 3, 2))
        self.assertTrue(np.all((data["mass"] > 0) & (data["mass"] < 1)))
        for name in ("dk_ref", "dv_ref", "dk_tgt", "dv_tgt", "impact", "dq"):
            self.assertTrue(np.all(np.isnan(data[name][0])), name)  # no previous step
            self.assertTrue(np.all(np.isfinite(data[name][1:])), name)

    def test_inputs_without_reference_pass_through(self) -> None:
        model, controller = self.controlled(refresh_interval=10)
        latents = torch.randn(1, self.N, 8)
        kwargs = dict(hidden_states=latents, encoder_hidden_states=self.texts[0], timestep=torch.tensor([0.5]),
                      img_shapes=[[(1, 2, 3)]], return_dict=False)
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(**kwargs)[0], self.model(**kwargs)[0]))
        self.assertTrue(controller.report()["steps"][0]["passthrough"])


if __name__ == "__main__":
    unittest.main()
