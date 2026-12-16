from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.ra_cfgcache import (  # noqa: E402
    RACfgCacheSettings,
    fit_power_law,
    guided_risk,
    plan_schedule,
    prop_weights,
    schedule_string,
    skip_error_table,
)

try:
    import torch
except ImportError:
    torch = None

T = 12
RATIOS = [1.0, 1.2, 1.1, 1.05, 1.03, 1.02, 1.01, 1.0, 0.99, 0.97, 0.9, 0.8]
RATIOS_U = [1.0, 1.25, 1.12, 1.06, 1.04, 1.02, 1.0, 0.99, 0.98, 0.95, 0.88, 0.75]
RHO = [[0.0 if t <= a else 0.5 + 0.4 * (t / T) for t in range(T)] for a in range(T)]
PROP = {"a": 2.0, "alpha": 1.5, "b": 0.2}


def joint(**extra):
    raw = {"mode": "joint", "tau": 0.3, "warmup_steps": 2, "prop": PROP,
           "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}, "rho": RHO, **extra}
    return RACfgCacheSettings.from_config(raw, T)


def official_joint(ratios_c, ratios_u, rho, prop, tau, warmup, scale, steps):
    """Transcription of the official FLUX loop (cache_denoise.py + racfgcache_utils + mag_proxy.py)."""
    def table(gamma):
        gamma = list(gamma)
        gamma[0] = 1.0
        prefix = [1.0]
        for g in gamma[1:]:
            prefix.append(prefix[-1] * g)
        return [[abs(1 - prefix[t] / prefix[a]) if t > a else 0.0 for t in range(steps)] for a in range(steps)]

    raws = [prop["a"] * ((steps - 1 - k) / (steps - 1)) ** prop["alpha"] + prop["b"] for k in range(steps)]
    weights = [r / (sum(raws) / steps) for r in raws]
    ec, eu = table(ratios_c), table(ratios_u)
    anchor, acc, actions = 0, 0.0, []
    for k in range(steps):
        if k <= warmup:
            action = "full_both"
        else:
            a = anchor
            val = (1 - scale) ** 2 * eu[a][k] ** 2 + scale ** 2 * ec[a][k] ** 2 \
                + 2 * scale * (1 - scale) * eu[a][k] * ec[a][k] * rho[a][k]
            rhat = max(math.sqrt(max(val, 0.0)) * weights[k], 0.0)
            action = "reuse_both" if acc + rhat <= tau else "full_both"
        if action == "reuse_both":
            acc += rhat
        else:
            anchor, acc = k, 0.0
        actions.append(action)
    return actions


class MathTest(unittest.TestCase):
    def test_skip_error_table_is_the_cumulative_ratio_deviation(self) -> None:
        table = skip_error_table([5.0, 1.1, 0.9, 1.2])
        self.assertEqual(table[0][0], 0.0)
        self.assertAlmostEqual(table[0][1], 0.1)
        self.assertAlmostEqual(table[0][2], abs(1 - 1.1 * 0.9))
        self.assertAlmostEqual(table[1][3], abs(1 - 0.9 * 1.2))
        self.assertEqual(table[3][1], 0.0)

    def test_prop_weights_have_mean_one_and_decay(self) -> None:
        w = prop_weights(40, 1.0, 2.0, 0.1)
        self.assertAlmostEqual(sum(w) / 40, 1.0)
        self.assertTrue(all(x >= y for x, y in zip(w, w[1:])))
        self.assertAlmostEqual(w[-1] / w[0], 0.1 / 1.1)

    def test_guided_risk_matches_the_exact_cfg_error_identity(self) -> None:
        rng = random.Random(0)
        for _ in range(50):
            du = [rng.gauss(0, 1) for _ in range(8)]
            dc = [rng.gauss(0, 1) for _ in range(8)]
            s = rng.uniform(1, 6)
            dp = [(1 - s) * u + s * c for u, c in zip(du, dc)]
            nu, nc = math.hypot(*du), math.hypot(*dc)
            rho = sum(u * c for u, c in zip(du, dc)) / (nu * nc)
            self.assertAlmostEqual(guided_risk(nu, nc, rho, s), math.hypot(*dp), places=9)

    def test_no_cross_drops_the_cross_term(self) -> None:
        self.assertAlmostEqual(guided_risk(0.1, 0.2, 0.9, 4.0, cross=False), math.hypot(3 * 0.1, 4 * 0.2))
        # with s > 1 positive alignment cancels part of the error
        self.assertLess(guided_risk(0.1, 0.1, 0.9, 4.0), guided_risk(0.1, 0.1, 0.0, 4.0))

    def test_power_law_fit_recovers_parameters(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        steps = list(range(1, 40, 3))
        gains = [3.0 * ((40 - k) / 40) ** 2.5 + 0.2 for k in steps]
        fit = fit_power_law(steps, gains, 40)
        self.assertAlmostEqual(fit["a"], 3.0, places=3)
        self.assertAlmostEqual(fit["alpha"], 2.5, places=3)
        self.assertAlmostEqual(fit["b"], 0.2, places=3)


class SettingsTest(unittest.TestCase):
    def test_invalid_configs_are_rejected(self) -> None:
        base = {"mode": "joint", "tau": 0.3, "prop": PROP, "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U},
                "rho": RHO}
        for raw in (
            {"mode": "fast"},
            {**base, "unknown": 1},
            {**base, "tau": None},
            {**base, "tau": -1},
            {**base, "rho": None},
            {**base, "prop": None},
            {**base, "prop": {"a": 1}},
            {**base, "mag_ratios": {"cond": RATIOS}},
            {**base, "mag_ratios": {"cond": RATIOS[:-1], "uncond": RATIOS_U}},
            {**base, "rho": [[2.0] * T] * T},
            {**base, "warmup_steps": T},
            {**base, "max_skip": 3},  # joint has no skip cap
            {**base, "composition": "sum"},
            {"mode": "branch", "tau": 0.1},
        ):
            with self.subTest(raw=str(raw)[:60]):
                with self.assertRaises(ValueError):
                    RACfgCacheSettings.from_config(raw, T)

    def test_no_cross_and_no_prop_need_fewer_tables(self) -> None:
        RACfgCacheSettings.from_config({"mode": "joint", "tau": 0.1, "composition": "no_cross", "propagation": False,
                                        "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}}, T)
        RACfgCacheSettings.from_config({"mode": "off"}, T)


class PlanTest(unittest.TestCase):
    def test_joint_plan_reproduces_the_official_controller(self) -> None:
        for tau in (0.0, 0.05, 0.3, 1.0, 5.0):
            for warmup in (0, 2, 5):
                settings = joint(tau=tau, warmup_steps=warmup)
                plans = plan_schedule(settings, T, 4.0)
                ours = ["reuse_both" if p.actions == ("reuse", "reuse") else "full_both" for p in plans]
                self.assertEqual(ours, official_joint(RATIOS, RATIOS_U, RHO, PROP, tau, warmup, 4.0, T),
                                 f"tau={tau} warmup={warmup}")

    def test_joint_plan_reuses_both_branches_together(self) -> None:
        plans = plan_schedule(joint(tau=0.5), T, 4.0)
        self.assertEqual(schedule_string(plans, 0), schedule_string(plans, 1))
        self.assertEqual(schedule_string(plans, 0)[:3], "FFF")
        self.assertIn("R", schedule_string(plans, 0))

    def test_ablations_change_the_risk(self) -> None:
        full = plan_schedule(joint(tau=10), T, 4.0)[5].risk
        nocross = plan_schedule(joint(tau=10, composition="no_cross"), T, 4.0)[5].risk
        noprop = plan_schedule(joint(tau=10, propagation=False), T, 4.0)[5].risk
        self.assertLess(full["dhat"], nocross["dhat"])
        self.assertEqual(noprop["ghat"], 1.0)
        self.assertNotEqual(full["ghat"], 1.0)

    def test_branch_plan_is_magcache_accumulation_per_branch(self) -> None:
        settings = RACfgCacheSettings.from_config(
            {"mode": "branch", "tau": 0.12, "warmup_steps": 2, "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}}, T)
        plans = plan_schedule(settings, T, 4.0)
        table = skip_error_table(RATIOS)
        anchor, err, expected = 0, 0.0, ""
        for k in range(T):
            if k <= 2:
                anchor, err = k, 0.0
                expected += "F"
            elif err + table[anchor][k] <= 0.12:
                err += table[anchor][k]
                expected += "R"
            else:
                anchor, err = k, 0.0
                expected += "F"
        self.assertEqual(schedule_string(plans, 0), expected)
        self.assertNotEqual(schedule_string(plans, 0), schedule_string(plans, 1))  # branches decide alone

    def test_branch_max_skip_caps_consecutive_reuse(self) -> None:
        settings = RACfgCacheSettings.from_config(
            {"mode": "branch", "tau": 100.0, "warmup_steps": 1, "max_skip": 2,
             "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}}, T)
        self.assertEqual(schedule_string(plan_schedule(settings, T, 4.0), 0), "FFRRFRRFRRFR")

    def test_tail_full_computes_the_last_steps(self) -> None:
        for mode in ("joint", "branch"):
            raw = {"mode": mode, "tau": 100.0, "warmup_steps": 1, "tail_full": 3, "prop": PROP, "rho": RHO,
                   "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}}
            if mode == "branch":
                raw.pop("prop"), raw.pop("rho")
            plans = plan_schedule(RACfgCacheSettings.from_config(raw, T), T, 4.0)
            self.assertTrue(schedule_string(plans, 0).endswith("RFFF"), mode)

    def test_off_and_calibrate_compute_everything(self) -> None:
        for mode in ("off", "calibrate"):
            plans = plan_schedule(RACfgCacheSettings.from_config({"mode": mode}, T), T, 4.0)
            self.assertEqual(schedule_string(plans, 0) + schedule_string(plans, 1), "F" * 2 * T)






# ----------------------------------------------------------------------------- torch
if torch is not None:
    from editpace.ra_cfgcache import RACfgCacheController

    class _Block(torch.nn.Module):
        def __init__(self, dim: int, seed: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.w = torch.nn.Parameter(torch.randn(dim, dim, generator=g) * 0.1)

        def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask=None, temb=None,
                    image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None):
            ctx = encoder_hidden_states.mean(1, keepdim=True)
            return encoder_hidden_states, hidden_states + torch.tanh(hidden_states @ self.w + ctx + temb[:, None])

    class _Norm(torch.nn.Module):
        def forward(self, hidden_states, temb):
            return hidden_states * (1 + temb[:, None])

    class _Transformer(torch.nn.Module):
        """Mirrors QwenImageTransformer2DModel.forward's structure: img_in -> blocks -> norm_out -> proj_out."""

        def __init__(self, dim: int = 8, blocks: int = 3) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.img_in = torch.nn.Linear(4, dim)
            self.txt_in = torch.nn.Linear(4, dim)
            self.transformer_blocks = torch.nn.ModuleList(_Block(dim, i) for i in range(blocks))
            self.norm_out = _Norm()
            self.proj_out = torch.nn.Linear(dim, 4)
            self.calls = 0

        def forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None,
                    img_shapes=None, guidance=None, attention_kwargs=None, return_dict=True):
            self.calls += 1
            h = self.img_in(hidden_states)
            e = self.txt_in(encoder_hidden_states)
            temb = timestep.to(h.dtype)
            for block in self.transformer_blocks:
                e, h = block(hidden_states=h, encoder_hidden_states=e, encoder_hidden_states_mask=None, temb=temb,
                             image_rotary_emb=None, joint_attention_kwargs={}, modulate_index=None)
            out = self.proj_out(self.norm_out(h, temb))
            return (out,) if not return_dict else {"sample": out}

    class _Scheduler:
        def __init__(self, sigmas):
            self.sigmas = sigmas

        def step(self, model_output, t, sample, return_dict=False):
            return (sample + 0.1 * model_output,)

    class _Pipeline:
        def __init__(self, sigmas):
            self.transformer = _Transformer()
            self.scheduler = _Scheduler(sigmas)

    def _drive(pipeline, steps, x0, cond, uncond, scale=4.0):
        """The pipeline's loop: cond then uncond forward, true CFG with per-token rescale, scheduler step."""
        x = x0.clone()
        n = x.shape[1]
        ref = x0.clone() * 0.5
        sigmas = pipeline.scheduler.sigmas
        for k in range(steps):
            inp = torch.cat([x, ref], dim=1)
            t = torch.tensor([sigmas[k]])
            kw = dict(hidden_states=inp, timestep=t, img_shapes=[[(1, 1, n), (1, 1, n)]], return_dict=False)
            c = pipeline.transformer(encoder_hidden_states=cond, **kw)[0][:, :n]
            u = pipeline.transformer(encoder_hidden_states=uncond, **kw)[0][:, :n]
            comb = u + scale * (c - u)
            v = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
            x = pipeline.scheduler.step(v, t, x, return_dict=False)[0]
        return x

    class ControllerTest(unittest.TestCase):
        STEPS = T

        def setUp(self) -> None:
            torch.manual_seed(1)
            self.sigmas = [1.0 - k / self.STEPS for k in range(self.STEPS)] + [0.0]
            self.x0 = torch.randn(1, 6, 4)
            self.cond = torch.randn(1, 3, 4)
            self.uncond = torch.randn(1, 3, 4)

        def _install(self, raw):
            pipeline = _Pipeline(self.sigmas)
            settings = RACfgCacheSettings.from_config(raw, self.STEPS)
            controller = RACfgCacheController(pipeline.transformer, settings, 4.0, lambda: pipeline.scheduler.sigmas,
                                              self.STEPS)
            controller._wrap(pipeline)
            return pipeline, controller

        def test_off_mode_equals_the_unwrapped_model(self) -> None:
            reference = _drive(_Pipeline(self.sigmas), self.STEPS, self.x0, self.cond, self.uncond)
            pipeline, controller = self._install({"mode": "off"})
            out = _drive(pipeline, self.STEPS, self.x0, self.cond, self.uncond)
            self.assertTrue(torch.equal(out, reference))
            self.assertEqual(controller.report()["computed_forwards"], {"cond": T, "uncond": T})

        def test_reuse_adds_each_branch_its_own_residual(self) -> None:
            raw = {"mode": "joint", "tau": 1e9, "warmup_steps": 1, "prop": PROP, "rho": RHO,
                   "mag_ratios": {"cond": RATIOS, "uncond": RATIOS_U}}
            pipeline, controller = self._install(raw)
            n = self.x0.shape[1]
            blocks_before = sum(1 for _ in pipeline.transformer.transformer_blocks)
            # step 0 and 1 computed, then everything reused from the step-1 residuals
            x = self.x0.clone()
            ref = self.x0.clone() * 0.5
            residuals = {}
            for k in range(3):
                inp = torch.cat([x, ref], dim=1)
                t = torch.tensor([self.sigmas[k]])
                kw = dict(hidden_states=inp, timestep=t, img_shapes=[[(1, 1, n), (1, 1, n)]], return_dict=False)
                c = pipeline.transformer(encoder_hidden_states=self.cond, **kw)[0]
                residuals[(k, 0)] = controller._residual[0]
                u = pipeline.transformer(encoder_hidden_states=self.uncond, **kw)[0]
                residuals[(k, 1)] = controller._residual[1]
                if k == 2:
                    tr = pipeline.transformer  # unhooked img_in / norm_out
                    h0 = torch.nn.Linear.forward(tr.img_in, inp)
                    expect_c = tr.proj_out(_Norm.forward(tr.norm_out, h0 + residuals[(1, 0)], t.to(h0.dtype)))
                    expect_u = tr.proj_out(_Norm.forward(tr.norm_out, h0 + residuals[(1, 1)], t.to(h0.dtype)))
                    self.assertTrue(torch.allclose(c, expect_c))
                    self.assertTrue(torch.allclose(u, expect_u))
                    self.assertFalse(torch.allclose(c, u))
                x = x + 0.1 * c[:, :n]
            self.assertEqual(blocks_before, 3)
            report = controller.report()
            self.assertEqual(report["computed_forwards"], {"cond": 2, "uncond": 2})
            self.assertEqual(report["reused_forwards"], {"cond": 1, "uncond": 1})

        def test_calibrate_records_and_replays_exactly(self) -> None:
            pipeline, controller = self._install({"mode": "calibrate"})
            base = _drive(pipeline, self.STEPS, self.x0, self.cond, self.uncond)
            trace = controller.trace()
            self.assertEqual(tuple(trace["cond"].shape), (T, 6, 4))
            self.assertTrue(torch.equal(trace["final"], base.float()))
            self.assertEqual(len(trace["mag_ratios"]["cond"]), T)
            self.assertFalse(torch.isnan(trace["gram"]["cu"]).any())
            # perturbation at the last step only reuses the previous outputs there
            controller.reset()
            k = 4
            controller.perturbation = {"step": k, "x": trace["x"][k],
                                       "outputs": {"cond": trace["cond"], "uncond": trace["uncond"]}}
            calls = pipeline.transformer.calls
            pert = _drive(pipeline, self.STEPS, self.x0, self.cond, self.uncond)
            self.assertEqual(pipeline.transformer.calls - calls, 2 * (T - k - 1))
            self.assertEqual(controller.trace()["replay_check"], 0.0)
            self.assertFalse(torch.equal(pert, base))
            ptrace = controller.trace()
            self.assertTrue(torch.equal(ptrace["cond"][k], trace["cond"][k - 1]))
            self.assertTrue(torch.equal(ptrace["cond"][: k], trace["cond"][: k]))


if __name__ == "__main__":
    unittest.main()
