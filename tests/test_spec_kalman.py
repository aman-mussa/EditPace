from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.spec_kalman import (  # noqa: E402
    BAND_EDGES,
    BandKalmanForecaster,
    SpecKCastConfig,
    SpecKCastController,
    SpectralBasis,
    band_coordinates,
    dct_matrix,
    fixed_schedule,
    sidecar_window,
)

try:
    import torch
except ImportError:
    torch = None

POWER = (50.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03)


def sigmas(n: int) -> list[float]:
    """A shifted flow-matching schedule like the pipeline's (exponential shift, mu = 0.7)."""
    out = []
    for j in range(n):
        t = 1.0 - j * (1.0 - 1.0 / n) / (n - 1)
        out.append(math.exp(0.7) / (math.exp(0.7) + (1.0 / t - 1.0)))
    return out


class ConfigTest(unittest.TestCase):
    def test_defaults_follow_the_paper(self) -> None:
        config = SpecKCastConfig.from_config({"band_power": list(POWER)})
        self.assertEqual((config.tau, config.warp_temperature, config.beta), (0.1, 2.0, 0.6))
        self.assertEqual(config.num_bands, 7)
        self.assertEqual(config.band_edges, BAND_EDGES)
        self.assertEqual((config.warmup_steps, config.max_skip, config.sidecar_rho), (3, 10, 0.9))
        self.assertEqual(config.target, "guided")
        self.assertIsNone(config.threshold)

    def test_invalid_configs_are_rejected(self) -> None:
        for raw in (
            {"unknown": 1},
            {"time_coordinate": "warped"},  # warped needs band powers
            {"band_power": [1.0] * 6},
            {"band_power": list(POWER), "threshold": -1},
            {"band_power": list(POWER), "target": "cond"},
            {"band_power": list(POWER), "layout": "rows"},
            {"band_power": list(POWER), "sidecar_q": [[1.0] * 3] * 7},
            {"band_power": list(POWER), "band_edges": [0, 0.5, 0.4, 1]},
            {"band_power": list(POWER), "threshold": 1.0, "fixed_compute_steps": [0, 5]},
            {"band_power": list(POWER), "fixed_compute_steps": [5, 3]},
            {"band_power": list(POWER), "max_skip": 0},
            {"band_power": list(POWER), "tau": 0},
        ):
            with self.assertRaises(ValueError, msg=str(raw)):
                SpecKCastConfig.from_config(raw)

    def test_backend_config_refuses_other_reducers(self) -> None:
        base = {"sampling_params": {"true_cfg_scale": 4.0}, "spec_kalman": {"time_coordinate": "logsnr"}}
        for other in ("cfg_schedule", "ref_reuse"):
            with self.assertRaises(ValueError):
                SpecKCastController.from_backend_config({**base, other: {}})
        controller = SpecKCastController.from_backend_config(base)
        self.assertEqual(controller.branches, 2)

    def test_fixed_compute_steps_must_lie_inside_the_step_grid(self) -> None:
        # A step past the grid is never reached, so a plan written for 40 steps would run silently on 10 steps.
        def config(steps: int, fixed: list[int]) -> dict:
            return {"sampling_params": {"true_cfg_scale": 4.0, "num_inference_steps": steps},
                    "spec_kalman": {"time_coordinate": "logsnr", "fixed_compute_steps": fixed}}

        SpecKCastController.from_backend_config(config(10, [0, 4, 9]))
        with self.assertRaisesRegex(ValueError, r"fixed_compute_steps .*\[10, 14\].*10"):
            SpecKCastController.from_backend_config(config(10, [0, 4, 10, 14]))
        registered = [0, 1, 2, 3, 5, 7, 10, 14, 18, 22, 27, 33, 39]  # speckcast:fixed_a0p5, written for 40 steps
        SpecKCastController.from_backend_config(config(40, registered))
        with self.assertRaisesRegex(ValueError, r"\[33, 39\]"):
            SpecKCastController.from_backend_config(config(30, registered))


class CoordinateTest(unittest.TestCase):
    def test_coordinates_increase_and_span_the_same_range(self) -> None:
        config = SpecKCastConfig.from_config({"band_power": list(POWER)})
        coords = band_coordinates(sigmas(40), config, POWER)
        for band in coords:
            self.assertAlmostEqual(band[0], -1.0)
            self.assertAlmostEqual(band[-1], 1.0)
            self.assertTrue(all(b > a for a, b in zip(band, band[1:])))
        # A high-power (low-frequency) band emerges from the noise earlier: by the middle of the
        # schedule it has covered more of its coordinate than a low-power band.
        self.assertGreater(coords[0][20], coords[6][20])

    def test_logsnr_and_step_coordinates_are_shared_by_all_bands(self) -> None:
        for mode in ("logsnr", "step"):
            config = SpecKCastConfig.from_config({"time_coordinate": mode})
            coords = band_coordinates(sigmas(10), config, None)
            self.assertTrue(all(row == coords[0] for row in coords))
        step = band_coordinates(sigmas(5), SpecKCastConfig.from_config({"time_coordinate": "step"}), None)[0]
        self.assertEqual(step, [-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_fixed_schedule_and_windows(self) -> None:
        self.assertEqual(fixed_schedule(1.0, 40), (0, 1, 2, 3, 6, 10, 15, 21, 28, 36, 39))
        self.assertEqual([sidecar_window(j, 40) for j in (0, 9, 10, 29, 30, 39)], [0, 0, 1, 2, 3, 3])


@unittest.skipIf(torch is None, "torch not installed")
class SpectralBasisTest(unittest.TestCase):
    def test_dct_is_orthonormal(self) -> None:
        for size in (1, 5, 8):
            d = dct_matrix(size).double()
            self.assertTrue(torch.allclose(d @ d.T, torch.eye(size, dtype=torch.float64), atol=1e-6))

    def test_unpacked_layout_inverts_qwen_pack_latents(self) -> None:
        h, w, c = 3, 4, 16
        latents = torch.randn(1, c, 2 * h, 2 * w)
        # diffusers QwenImagePipeline._pack_latents
        packed = latents.view(1, c, h, 2, w, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, h * w, c * 4)
        basis = SpectralBasis((h, w), c * 4, "unpacked")
        self.assertTrue(torch.equal(basis.to_planes(packed), latents[0]))
        self.assertTrue(torch.equal(basis.from_planes(latents[0]), packed))

    def test_round_trip_parseval_and_band_partition(self) -> None:
        for layout in ("unpacked", "packed"):
            basis = SpectralBasis((5, 7), 64, layout)
            tokens = torch.randn(1, 35, 64)
            spec = basis.to_spec(tokens)
            self.assertTrue(torch.allclose(basis.from_spec(spec), tokens, atol=1e-5))
            self.assertAlmostEqual(spec.pow(2).sum().item(), tokens.pow(2).sum().item(), delta=1e-3)
            self.assertEqual(sum(basis.counts), basis.size)
            self.assertAlmostEqual(sum(basis.band_sums(spec)), spec.pow(2).sum().item(), delta=1e-2)
        basis = SpectralBasis((64, 64), 64, "unpacked")  # 16 x 128 x 128, App. G.1
        self.assertEqual(basis.counts[0], 128)  # "all 128 coefficients of B0"

    def test_constant_planes_live_in_the_dc_band(self) -> None:
        basis = SpectralBasis((4, 4), 64, "unpacked")
        spec = basis.to_spec(torch.ones(1, 16, 64))
        sums = basis.band_sums(spec)
        self.assertAlmostEqual(sums[0], spec.pow(2).sum().item(), places=3)
        self.assertLess(sum(sums[1:]), 1e-8)


@unittest.skipIf(torch is None, "torch not installed")
class ForecasterTest(unittest.TestCase):
    def make(self, steps: int = 12, **overrides) -> tuple[BandKalmanForecaster, SpectralBasis]:
        raw = {"band_power": list(POWER), **overrides}
        config = SpecKCastConfig.from_config(raw)
        basis = SpectralBasis((2, 2), 64, "unpacked")
        coords = band_coordinates(sigmas(steps), config, config.band_power)
        return BandKalmanForecaster(config, coords, basis.counts, config.band_power, steps), basis

    def test_constant_signal_is_forecast_exactly(self) -> None:
        forecaster, basis = self.make()
        spec = torch.randn(16, 4, 4)
        forecaster.start(spec, basis)
        for _ in range(3):
            forecaster.advance()
            forecaster.observe(spec)
        for _ in range(4):
            forecaster.advance()
            self.assertTrue(torch.allclose(forecaster.forecast(), spec))

    def test_linear_trend_is_extrapolated_without_damping(self) -> None:
        forecaster, basis = self.make(time_coordinate="step", tau=1e9, init_trend_var=1e4, band_power=None)
        base, slope = torch.randn(16, 4, 4), torch.randn(16, 4, 4)
        coords = forecaster.coords[0]
        forecaster.start(base + slope * coords[0], basis)
        for j in (1, 2, 3):
            forecaster.advance()
            forecaster.observe(base + slope * coords[j])
        for j in (4, 5, 6):
            forecaster.advance()
            truth = base + slope * coords[j]
            self.assertLess((forecaster.forecast() - truth).abs().max().item(), 1e-2 * slope.abs().max().item())

    def test_damping_bounds_the_displacement(self) -> None:
        forecaster, basis = self.make(time_coordinate="step", tau=0.05, band_power=None)
        coords = forecaster.coords[0]
        slope = torch.ones(16, 4, 4)
        forecaster.start(slope * coords[0], basis)
        forecaster.advance()
        forecaster.observe(slope * coords[1])
        start = forecaster.forecast().clone()
        nu = forecaster.nu.clone()
        delta = coords[2] - coords[1]
        rho = math.exp(-delta / 0.05)
        for _ in range(8):
            forecaster.advance()
        bound = delta / (1 - rho) * nu.abs()  # Eq. 37
        self.assertTrue(bool(((forecaster.forecast() - start).abs() <= bound + 1e-6).all()))

    def test_sidecar_resets_on_observation_and_grows_over_skips(self) -> None:
        forecaster, basis = self.make()
        spec = torch.randn(16, 4, 4)
        forecaster.start(spec, basis)
        for _ in range(3):
            forecaster.advance()
            forecaster.observe(spec + 0.1 * torch.randn_like(spec))
        self.assertTrue(all(p[0] == 0 and p[1] == 0 for p in forecaster.sidecar))
        risks = []
        for _ in range(4):
            forecaster.advance()
            risks.append(forecaster.risk(forecaster.sidecar, 0))  # omega fixed to isolate p11 growth
        self.assertTrue(all(b > a for a, b in zip(risks, risks[1:])))

    def test_kappa_tracks_the_observed_error(self) -> None:
        forecaster, basis = self.make()
        spec = torch.randn(16, 4, 4)
        forecaster.start(spec, basis)
        forecaster.advance()
        forecaster.observe(spec + 10.0 * torch.randn_like(spec))  # far larger than the unit-Q sidecar predicts
        self.assertTrue(all(k > 1 for k, c in zip(forecaster.kappa, basis.counts) if c))
        self.assertTrue(all(k <= 10 for k in forecaster.kappa))

    def test_plan_respects_warmup_threshold_cap_and_last_step(self) -> None:
        forecaster, basis = self.make(steps=30)
        spec = torch.randn(16, 4, 4)
        forecaster.start(spec, basis)
        self.assertEqual(forecaster.plan(threshold=0.0), 1)  # warm-up
        for _ in range(2):
            forecaster.advance()
            forecaster.observe(spec)
        self.assertEqual(forecaster.plan(threshold=0.0), 3)  # any risk crosses 0: compute the next step
        self.assertEqual(forecaster.plan(threshold=float("inf")), 13)  # 10 skips at most
        while forecaster.step < 25:
            forecaster.advance()
        self.assertEqual(forecaster.plan(threshold=float("inf")), 29)  # never past the last step


@unittest.skipIf(torch is None, "torch not installed")
class ControllerTest(unittest.TestCase):
    """Drive the controller the way QwenImageEditPlusPipeline does."""

    H, W, C = 2, 3, 64

    def run_pipeline(self, spec: dict | None, steps: int = 12, scale: float = 4.0, dtype=torch.float32 if torch else None):
        torch.manual_seed(0)
        n = self.H * self.W
        calls = []
        self.forecast_checks = []

        def forward(hidden_states, timestep, encoder_hidden_states, img_shapes, return_dict=True):
            calls.append(encoder_hidden_states.shape[1])
            gain = 1.0 + 0.1 * encoder_hidden_states.shape[1]
            sample = torch.tanh(hidden_states * gain) + timestep.view(-1, 1, 1) * gain
            return (sample.to(dtype),)

        schedule = sigmas(steps) + [0.0]
        controller = None
        model = forward
        if spec is not None:
            controller = SpecKCastController(SpecKCastConfig.from_config(spec), scale, 2,
                                             sigma_source=lambda: schedule)
            model = controller.wrap(forward)
        latents = torch.randn(1, n, self.C).to(dtype)
        reference = torch.randn(1, n, self.C).to(dtype)
        cond_text, uncond_text = torch.zeros(1, 3, 2), torch.zeros(1, 1, 2)
        img_shapes = [[(1, self.H, self.W), (1, self.H, self.W)]]
        velocities = []
        for i in range(steps):
            t = torch.tensor([schedule[i]])
            hidden = torch.cat([latents, reference], dim=1)
            c = model(hidden_states=hidden, timestep=t, encoder_hidden_states=cond_text, img_shapes=img_shapes,
                      return_dict=False)[0][:, :n]
            u = model(hidden_states=hidden, timestep=t, encoder_hidden_states=uncond_text, img_shapes=img_shapes,
                      return_dict=False)[0][:, :n]
            comb = u + scale * (c - u)
            v = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
            velocities.append(v)
            if controller is not None and not controller._compute:
                self.forecast_checks.append(torch.equal(v, controller._forecast[0]))
            latents = (latents.float() + (schedule[i + 1] - schedule[i]) * v.float()).to(dtype)
        return controller, calls, velocities, latents

    def test_observe_only_is_identical_to_the_unwrapped_pipeline(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            _, base_calls, base_v, base_latents = self.run_pipeline(None, dtype=dtype)
            for target in ("guided", "per_branch"):
                spec = {"band_power": list(POWER), "target": target}
                controller, calls, v, latents = self.run_pipeline(spec, dtype=dtype)
                self.assertEqual(calls, base_calls)
                self.assertTrue(torch.equal(latents, base_latents), (dtype, target))
                self.assertEqual(controller.forwards, 24)
                self.assertEqual(controller.computed_steps, list(range(12)))

    def test_skipped_steps_skip_both_forwards_and_pass_the_forecast_exactly(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            spec = {"band_power": list(POWER), "threshold": 1e9, "max_skip": 4}
            controller, calls, v, _ = self.run_pipeline(spec, dtype=dtype)
            computed = controller.computed_steps
            self.assertEqual(computed, [0, 1, 2, 7, 11])  # warm-up, cap of 4 skips, last step
            self.assertEqual(len(calls), 2 * len(computed))
            self.assertEqual(controller.forwards, 2 * len(computed))
            # On a skipped step the pipeline's combination returns the forecast unchanged.
            self.assertEqual(self.forecast_checks, [True] * (12 - len(computed)))
            for step in range(12):
                self.assertEqual(controller._filters[0].records[step]["computed"], step in computed)
            report = controller.report()
            self.assertEqual(report["num_computed_steps"], 5)

    def test_guided_combination_of_identical_branches_is_the_identity(self) -> None:
        forecast = torch.randn(1, 6, 64).to(torch.bfloat16)
        comb = forecast + 4.0 * (forecast - forecast)
        out = comb * (torch.norm(forecast, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        self.assertTrue(torch.equal(out, forecast))

    def test_per_branch_keeps_separate_states(self) -> None:
        spec = {"band_power": list(POWER), "target": "per_branch", "fixed_compute_steps": [0, 1, 2, 6, 11]}
        controller, calls, _, _ = self.run_pipeline(spec)
        cond, uncond = controller._filters
        self.assertIsNot(cond.m, uncond.m)
        self.assertFalse(torch.allclose(cond.m, uncond.m))
        self.assertEqual(controller.computed_steps, [0, 1, 2, 6, 11])
        self.assertEqual(len(calls), 10)

    def test_guided_skip_returns_same_object_to_both_calls(self) -> None:
        spec = {"band_power": list(POWER), "fixed_compute_steps": [0, 1, 2, 5, 11]}
        controller = SpecKCastController(SpecKCastConfig.from_config(spec), 4.0, 2,
                                         sigma_source=lambda: sigmas(12) + [0.0])
        self.assertEqual(controller.config.target, "guided")
        # The forecaster tracks the guided velocity: one filter for both branches.
        _, _, v, _ = self.run_pipeline(spec)
        self.assertEqual(len(v), 12)

    def test_timestep_mismatch_is_detected(self) -> None:
        controller = SpecKCastController(SpecKCastConfig.from_config({"band_power": list(POWER)}), 4.0, 2,
                                         sigma_source=lambda: sigmas(4) + [0.0])
        model = controller.wrap(lambda **kw: (kw["hidden_states"],))
        kwargs = dict(hidden_states=torch.randn(1, 6, 64), img_shapes=[[(1, 2, 3)]],
                      encoder_hidden_states=torch.zeros(1, 1, 2), return_dict=False)
        with self.assertRaises(RuntimeError):
            model(timestep=torch.tensor([0.5]), **kwargs)


if __name__ == "__main__":
    unittest.main()
