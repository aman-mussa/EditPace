"""Per-step guidance schedules on FLUX.2-klein-base-9B: interval / placement ranges and adaptive guidance.

The fake pipeline below reproduces the parts of ``Flux2KleinPipeline.__call__`` (diffusers 0.38) that the
controller relies on: the conditional forward first, then the negative forward only while
``_guidance_scale > 1``, both sliced to the target latent tokens, the combination with the scale passed to
the call, and the step-end callback with ``latents`` in ``callback_kwargs``.
"""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError:  # pragma: no cover - the schedule tests below still run
    torch = None

from editpace.flux2.common import load_json  # noqa: E402
from editpace.flux2.guidance_schedule import (  # noqa: E402
    GuidanceController,
    GuidanceSchedule,
    install_guidance_schedule,
)

BASE = PROJECT_ROOT / "configs" / "base"
TOKENS, IMAGE_TOKENS, CHANNELS = 6, 4, 8


def base_d0() -> dict:
    return load_json(BASE / "d0.json")


def with_schedule(raw, **sampling) -> dict:
    config = base_d0()
    config["sampling_params"]["guidance_schedule"] = raw
    config["sampling_params"].update(sampling)
    return config


class FakeTransformer:
    """Returns, per step, a conditional and an unconditional prediction with a chosen cosine on the target
    tokens; the reference-image tokens get opposite predictions so that an unsliced cosine would be wrong."""

    def __init__(self, cosines: list[float]) -> None:
        self.cosines = cosines
        self.step = -1
        self.calls: list[tuple[int, str]] = []

    def forward(self, hidden_states=None, encoder_hidden_states=None, return_dict=False, **_):
        branch = encoder_hidden_states
        if branch == "positive":
            self.step += 1
        self.calls.append((self.step, branch))
        angle = math.acos(max(-1.0, min(1.0, self.cosines[self.step])))
        out = torch.zeros(1, TOKENS + IMAGE_TOKENS, CHANNELS)
        if branch == "positive":
            out[:, :TOKENS, 0] = 1.0 + self.step
            out[:, TOKENS:, 1] = 1.0
        else:
            out[:, :TOKENS, 0] = math.cos(angle) * (1.0 + self.step)
            out[:, :TOKENS, 2] = math.sin(angle) * (1.0 + self.step)
            out[:, TOKENS:, 1] = -1.0
        return (out,)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class FakePipeline:
    def __init__(self, cosines: list[float]) -> None:
        self.transformer = FakeTransformer(cosines)
        self._guidance_scale = None

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1

    def __call__(self, num_inference_steps: int, guidance_scale: float, callback_on_step_end=None):
        self._guidance_scale = guidance_scale
        latents = torch.zeros(1, TOKENS, CHANNELS)
        image_latents = torch.ones(1, IMAGE_TOKENS, CHANNELS)
        for i in range(num_inference_steps):
            model_input = torch.cat([latents, image_latents], dim=1)
            noise_pred = self.transformer(hidden_states=model_input, encoder_hidden_states="positive",
                                          return_dict=False)[0]
            noise_pred = noise_pred[:, : latents.size(1):]
            if self.do_classifier_free_guidance:
                neg = self.transformer(hidden_states=model_input, encoder_hidden_states="negative",
                                       return_dict=False)[0]
                neg = neg[:, : latents.size(1):]
                noise_pred = neg + guidance_scale * (noise_pred - neg)
            latents = latents - 0.02 * noise_pred
            if callback_on_step_end is not None:
                outputs = callback_on_step_end(self, i, 1000 - i, {"latents": latents})
                latents = outputs.pop("latents", latents)
        return latents


def negative_steps(pipeline: FakePipeline) -> list[int]:
    return [step for step, branch in pipeline.transformer.calls if branch == "negative"]


def run(raw: dict, cosines: list[float], scale: float = 4.0):
    steps = len(cosines)
    pipeline = FakePipeline(cosines)
    controller = install_guidance_schedule(pipeline, {"num_inference_steps": steps, "guidance_scale": scale,
                                                      "guidance_schedule": raw})
    latents = pipeline(steps, scale, callback_on_step_end=controller.callback)
    return pipeline, controller, latents


class GuidanceScheduleConfigTest(unittest.TestCase):
    def test_ranges_and_gamma_are_parsed_and_checked(self) -> None:
        schedule = GuidanceSchedule.from_config({"guided_ranges": [[25, 50], [2, 5]], "adaptive_gamma": 0.99}, 50)
        self.assertEqual(schedule.guided_ranges, ((2, 5), (25, 50)))
        self.assertEqual(schedule.adaptive_gamma, 0.99)
        self.assertEqual(schedule.to_dict(), {"guided_ranges": [[2, 5], [25, 50]], "adaptive_gamma": 0.99})
        self.assertEqual(GuidanceSchedule.from_config({}, 50).to_dict(),
                         {"guided_ranges": None, "adaptive_gamma": None})
        for raw in ({"guided_ranges": [[0, 51]]}, {"guided_ranges": [[5, 5]]}, {"guided_ranges": [[-1, 3]]},
                    {"guided_ranges": [[0, 10], [5, 20]]}, {"guided_ranges": [[0, 2.5]]},
                    {"guided_ranges": [[0, True]]}, {"guided_ranges": []}, {"guided_ranges": "0-10"},
                    {"adaptive_gamma": 0}, {"adaptive_gamma": -0.5}, {"adaptive_gamma": True},
                    {"adaptive_gamma": "0.99"}, {"adaptive_gamma": 2.5}, {"window": 2}, []):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                GuidanceSchedule.from_config(raw, 50)


    def test_no_schedule_installs_nothing(self) -> None:
        pipeline = object()
        self.assertIsNone(install_guidance_schedule(pipeline, {"num_inference_steps": 50, "guidance_scale": 4.0}))


@unittest.skipIf(torch is None, "torch is not installed")
class GuidanceControllerTest(unittest.TestCase):
    def test_pass_through_reproduces_the_unscheduled_trajectory_exactly(self) -> None:
        cosines = [0.3, 0.6, 0.9, 0.995, 0.999, 0.9999]
        plain = FakePipeline(cosines)
        expected = plain(6, 4.0)
        pipeline, controller, latents = run({"guided_ranges": [[0, 6]], "adaptive_gamma": 1.5}, cosines)
        self.assertTrue(torch.equal(latents, expected))
        self.assertEqual(pipeline.transformer.calls, plain.transformer.calls)
        report = controller.report()
        self.assertEqual(report["forwards"], 12)
        self.assertEqual(report["uncond_forwards"], 6)
        self.assertEqual(report["guided_steps"], [0, 1, 2, 3, 4, 5])
        self.assertIsNone(report["adaptive_stop_step"])
        for got, want in zip(report["cos_cond_uncond"], cosines):
            self.assertAlmostEqual(got, want, places=5)  # measured on the target tokens only

    def test_ranges_select_the_steps_that_run_the_negative_branch(self) -> None:
        for ranges, guided in (([[2, 5]], [2, 3, 4]), ([[4, 8]], [4, 5, 6, 7]), ([[0, 2], [5, 8]], [0, 1, 5, 6, 7]),
                               ([[0, 1], [3, 4], [6, 7]], [0, 3, 6])):
            with self.subTest(ranges=ranges):
                pipeline, controller, _ = run({"guided_ranges": ranges}, [0.5] * 8)
                self.assertEqual(negative_steps(pipeline), guided)
                report = controller.report()
                self.assertEqual(report["guided_steps"], guided)
                self.assertEqual(report["forwards"], 8 + len(guided))
                self.assertEqual(report["forwards"], len(pipeline.transformer.calls))
                self.assertEqual(report["cos_cond_uncond"],
                                 [report["cos_cond_uncond"][s] if s in guided else None for s in range(8)])
                self.assertTrue(all(report["cos_cond_uncond"][s] is not None for s in guided))
                self.assertIsNone(report["adaptive_stop_step"])

    def test_unguided_steps_use_the_conditional_prediction_and_guided_ones_the_full_scale(self) -> None:
        cosines = [0.5] * 4
        pipeline, _, latents = run({"guided_ranges": [[2, 4]]}, cosines)
        manual = torch.zeros(1, TOKENS, CHANNELS)
        reference = FakeTransformer(cosines)
        for step in range(4):
            cond = reference(encoder_hidden_states="positive")[0][:, :TOKENS]
            pred = cond
            if step >= 2:
                neg = reference(encoder_hidden_states="negative")[0][:, :TOKENS]
                pred = neg + 4.0 * (cond - neg)
            manual = manual - 0.02 * pred
        self.assertTrue(torch.allclose(latents, manual))

    def test_adaptive_guidance_stops_for_good_once_the_branches_agree(self) -> None:
        cosines = [0.5, 0.9, 0.995, 0.3, 0.2, 0.1, 0.1, 0.1]
        pipeline, controller, _ = run({"adaptive_gamma": 0.99}, cosines)
        self.assertEqual(negative_steps(pipeline), [0, 1, 2])
        report = controller.report()
        self.assertEqual(report["adaptive_stop_step"], 2)
        self.assertEqual(report["forwards"], 11)
        self.assertEqual(report["guided_steps"], [0, 1, 2])
        self.assertEqual(report["cos_cond_uncond"][3:], [None] * 5)

    def test_adaptive_threshold_is_inclusive_and_respects_ranges(self) -> None:
        cosines = [0.2, 0.5, 0.9, 0.9]
        measured = run({"adaptive_gamma": 1.5}, cosines)[1].report()["cos_cond_uncond"][1]
        _, controller, _ = run({"adaptive_gamma": measured}, cosines)
        self.assertEqual(controller.report()["adaptive_stop_step"], 1)
        pipeline, controller, _ = run({"adaptive_gamma": 0.99, "guided_ranges": [[2, 8]]},
                                      [0.999, 0.999, 0.5, 0.995, 0.1, 0.1, 0.1, 0.1])
        self.assertEqual(negative_steps(pipeline), [2, 3])  # unguided steps are not measured, cannot stop it
        self.assertEqual(controller.report()["adaptive_stop_step"], 3)

    def test_each_image_starts_from_a_fresh_state(self) -> None:
        cosines = [0.995] * 4
        pipeline = FakePipeline(cosines)
        controller = install_guidance_schedule(pipeline, {"num_inference_steps": 4, "guidance_scale": 4.0,
                                                          "guidance_schedule": {"adaptive_gamma": 0.99}})
        pipeline(4, 4.0, callback_on_step_end=controller.callback)
        first = copy.deepcopy(controller.report())
        controller.reset()
        pipeline.transformer.step = -1
        pipeline.transformer.calls.clear()
        pipeline(4, 4.0, callback_on_step_end=controller.callback)
        self.assertEqual(controller.report(), first)
        self.assertEqual(first["forwards"], 5)
        self.assertEqual(controller.metrics(), {"guidance_schedule": first})

    def test_the_controller_does_not_keep_the_pipeline_alive(self) -> None:
        # the runner checks after close() that the GPU memory is released; the controller outlives the pipeline
        import gc
        import weakref

        pipeline, controller, _ = run({"adaptive_gamma": 0.99}, [0.5] * 3)
        alive = weakref.ref(pipeline)
        del pipeline
        gc.collect()
        self.assertIsNone(alive())
        self.assertEqual(controller.report()["forwards"], 6)


    def test_the_controller_needs_a_guidance_branch(self) -> None:
        with self.assertRaises(ValueError):
            GuidanceController(FakePipeline([0.5]), GuidanceSchedule.from_config({"adaptive_gamma": 0.9}, 1), 1.0)


if __name__ == "__main__":
    unittest.main()
