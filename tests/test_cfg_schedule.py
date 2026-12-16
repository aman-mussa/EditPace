from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.cfg_schedule import CfgController, CfgSchedule

try:
    import torch
except ImportError:  # the schedule logic is testable without torch
    torch = None


class CfgScheduleTest(unittest.TestCase):
    def test_default_runs_cfg_every_step(self) -> None:
        schedule = CfgSchedule.from_config({}, num_steps=4)
        self.assertEqual([schedule.mode(i, adaptive_off=False) for i in range(4)], ["cfg"] * 4)

    def test_ranges_are_half_open_and_noedit_takes_its_steps(self) -> None:
        schedule = CfgSchedule.from_config({"uncond_ranges": [[2, 4]], "noedit_ranges": [[0, 2]]}, num_steps=6)
        self.assertEqual([schedule.mode(i, adaptive_off=False) for i in range(6)],
                         ["noedit", "noedit", "cfg", "cfg", "cond_only", "cond_only"])

    def test_adaptive_stop_turns_remaining_steps_cond_only(self) -> None:
        schedule = CfgSchedule.from_config({"adaptive_gamma": 0.99}, num_steps=3)
        self.assertEqual(schedule.mode(1, adaptive_off=True), "cond_only")

    def test_invalid_configs_are_rejected(self) -> None:
        for raw in (
            {"uncond_ranges": [[0, 50]]},            # beyond the step count
            {"uncond_ranges": [[3, 3]]},             # empty range
            {"uncond_ranges": [[0, 5], [4, 8]]},     # overlapping
            {"noedit_ranges": [[0, 5]], "uncond_ranges": [[3, 8]]},  # noedit and cfg overlap
            {"adaptive_gamma": 1.5},
            {"unknown": 1},
        ):
            with self.assertRaises(ValueError, msg=str(raw)):
                CfgSchedule.from_config(raw, num_steps=40)


@unittest.skipIf(torch is None, "torch not installed")
class CfgControllerTest(unittest.TestCase):
    """Drive the controller the way QwenImageEditPlusPipeline does: cond call, uncond call, combine, rescale."""

    N, C = 6, 4  # target tokens, channels; the reference adds another N tokens

    def run_pipeline(self, schedule: CfgSchedule, steps: int = 4, scale: float = 4.0):
        torch.manual_seed(0)
        calls = []

        def forward(hidden_states, timestep, encoder_hidden_states, img_shapes, return_dict=False):
            calls.append(encoder_hidden_states.shape[1])
            # Deterministic stand-in for the DiT: depends on the latents and the prompt.
            sample = hidden_states * (1.0 + 0.1 * encoder_hidden_states.shape[1]) + timestep.view(-1, 1, 1)
            return (sample,)

        controller = CfgController(schedule, true_cfg_scale=scale)
        wrapped = controller.wrap(forward)
        latents = torch.randn(1, self.N, self.C)
        reference = torch.randn(1, self.N, self.C)
        cond_text, uncond_text = torch.zeros(1, 3, 2), torch.zeros(1, 2, 2)
        img_shapes = [[(1, 2, 3), (1, 2, 3)]]
        guided, cond_only = [], []
        for i in range(steps):
            sigma = torch.tensor([1.0 - i / steps])
            hidden = torch.cat([latents, reference], dim=1)
            c = wrapped(hidden_states=hidden, timestep=sigma, encoder_hidden_states=cond_text, img_shapes=img_shapes)[0][:, : self.N]
            u = wrapped(hidden_states=hidden, timestep=sigma, encoder_hidden_states=uncond_text, img_shapes=img_shapes)[0][:, : self.N]
            comb = u + scale * (c - u)
            v = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
            guided.append(v)
            cond_only.append(c)
            latents = latents - 0.25 * v
        return controller, calls, guided, cond_only, reference

    def test_skipped_steps_equal_cond_exactly_and_skip_the_forward(self) -> None:
        schedule = CfgSchedule.from_config({"uncond_ranges": [[0, 2]]}, num_steps=4)
        controller, calls, guided, cond_only, _ = self.run_pipeline(schedule)
        self.assertEqual(len(calls), 4 + 2)  # 4 cond + 2 uncond forwards
        for step in (2, 3):
            self.assertTrue(torch.equal(guided[step], cond_only[step]))
        self.assertFalse(torch.equal(guided[0], cond_only[0]))
        report = controller.report()
        self.assertEqual(report["uncond_forwards"], 2)
        self.assertEqual([s["mode"] for s in report["steps"]], ["cfg", "cfg", "cond_only", "cond_only"])
        self.assertAlmostEqual(report["steps"][3]["guidance_rel"], 0.0)

    def test_noedit_returns_the_analytic_velocity_without_a_forward(self) -> None:
        schedule = CfgSchedule.from_config({"noedit_ranges": [[0, 1]]}, num_steps=2)
        controller = CfgController(schedule, true_cfg_scale=4.0)
        forwards = []
        wrapped = controller.wrap(lambda **kw: forwards.append(1) or (kw["hidden_states"] * 2,))
        x, z = torch.randn(1, self.N, self.C), torch.randn(1, self.N, self.C)
        kwargs = dict(hidden_states=torch.cat([x, z], dim=1), timestep=torch.tensor([0.8]),
                      encoder_hidden_states=torch.zeros(1, 3, 2), img_shapes=[[(1, 2, 3), (1, 2, 3)]])
        wrapped(**kwargs)
        out = wrapped(**{**kwargs, "encoder_hidden_states": torch.zeros(1, 2, 2)})[0]
        self.assertEqual(len(forwards), 1)
        self.assertTrue(torch.allclose(out[:, : self.N], (x - z) / 0.8))

    def test_adaptive_stop_after_cosine_passes_gamma(self) -> None:
        schedule = CfgSchedule.from_config({"adaptive_gamma": 0.0}, num_steps=4)  # any cosine > 0 stops
        controller, calls, *_ = self.run_pipeline(schedule)
        report = controller.report()
        self.assertEqual(report["adaptive_stop_step"], 0)
        self.assertEqual(report["uncond_forwards"], 1)
        self.assertEqual(len(calls), 4 + 1)

    def test_mismatched_branch_order_is_detected(self) -> None:
        controller = CfgController(CfgSchedule.from_config({}, num_steps=2), true_cfg_scale=4.0)
        wrapped = controller.wrap(lambda **kw: (kw["hidden_states"],))
        base = dict(hidden_states=torch.zeros(1, 2 * self.N, self.C), encoder_hidden_states=torch.zeros(1, 3, 2),
                    img_shapes=[[(1, 2, 3), (1, 2, 3)]])
        wrapped(**base, timestep=torch.tensor([1.0]))
        with self.assertRaisesRegex(RuntimeError, "same timestep"):
            wrapped(**base, timestep=torch.tensor([0.5]))


if __name__ == "__main__":
    unittest.main()
