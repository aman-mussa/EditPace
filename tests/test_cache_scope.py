from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from editpace.cache_scope import (  # noqa: E402
    BranchState,
    CacheScopeSettings,
    forced_steps,
    signal_value,
    simulate,
)

try:
    import torch
except ImportError:
    torch = None

T = 12


def dicache_loop(signals, forced, thresh):
    """Transcription of DiCache's FLUX controller (run_flux_dicache.py), one call per step."""
    acc, out = 0.0, []
    for k, f in enumerate(forced):
        if f:
            acc = 0.0
            out.append("F")
            continue
        acc += signals[k]
        if acc < thresh:
            out.append("R")
        else:
            out.append("F")
            acc = 0.0
    return "".join(out)


class MathTest(unittest.TestCase):
    def test_signals_follow_eq_13(self) -> None:
        self.assertAlmostEqual(signal_value("ratio", 0.2, 0.1, 0.0), 0.5)
        self.assertAlmostEqual(signal_value("ratio", 0.0, 0.1, 1e-6), 0.1 / 1e-6)
        self.assertAlmostEqual(signal_value("delta_y", 0.2, 0.1, 1e-6), 0.1)
        self.assertAlmostEqual(signal_value("delta_minus", 0.2, 0.1, 1e-6), 0.1)
        # App. A: the ratio and the difference can rank two steps oppositely
        self.assertGreater(signal_value("delta_minus", 1, 0.2, 0), signal_value("delta_minus", 0.2, 0.1, 0))
        self.assertLess(signal_value("ratio", 1, 0.2, 0), signal_value("ratio", 0.2, 0.1, 0))
        with self.assertRaises(ValueError):
            signal_value("other", 1, 1, 0)

    def test_forced_steps_match_dicache(self) -> None:
        forced = forced_steps(40, 0.1, 1)
        self.assertEqual([k for k, f in enumerate(forced) if f], [0, 1, 2, 3, 4, 39])
        self.assertEqual([k for k, f in enumerate(forced_steps(50, 0.1, 1)) if f], [0, 1, 2, 3, 4, 5, 49])
        self.assertEqual([k for k, f in enumerate(forced_steps(10, 0.0, 0)) if f], [0])

    def test_accumulator_reproduces_the_dicache_loop(self) -> None:
        import random

        rng = random.Random(3)
        forced = forced_steps(40, 0.1, 1)
        for _ in range(50):
            signals = [rng.uniform(0, 2) for _ in range(40)]
            thresh = rng.uniform(0.5, 6)
            self.assertEqual(simulate([None if f else s for s, f in zip(signals, forced)], forced, thresh),
                             dicache_loop(signals, forced, thresh))

    def test_branch_state_records_and_resets(self) -> None:
        state = BranchState()
        self.assertTrue(state.decide(0, True, None, None))
        self.assertFalse(state.decide(1, False, 0.4, 1.0))
        self.assertFalse(state.decide(2, False, 0.5, 1.0))
        self.assertTrue(state.decide(3, False, 0.2, 1.0))  # 1.1 >= 1.0
        self.assertEqual(state.accumulated, 0.0)
        self.assertEqual("".join(state.decisions), "FRRF")
        self.assertEqual((state.exact, state.reused), (2, 2))
        self.assertAlmostEqual(state.records[-1]["accumulated"], 1.1)
        with self.assertRaises(ValueError):
            state.decide(4, False, None, 1.0)


class SettingsTest(unittest.TestCase):
    def test_invalid_configs_are_rejected(self) -> None:
        for raw in ({"mode": "adaptive"}, {"mode": "bad"}, {"signal": "bad", "tau": 1}, {"tau": -1},
                    {"tau": 1, "probe_depth": 0}, {"tau": 1, "retention_ratio": 2}, {"tau": 1, "gamma_max": 0.5},
                    {"tau": 1, "extra": 1}, {"tau": 1, "tail_steps": True}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                CacheScopeSettings.from_config(raw, 40)

    def test_defaults_are_the_paper_settings(self) -> None:
        s = CacheScopeSettings.from_config({"tau": 4.6}, 40)
        self.assertEqual((s.mode, s.signal, s.probe_depth, s.gamma_max, s.eps, s.retention_ratio, s.tail_steps),
                         ("adaptive", "ratio", 1, 1.5, 1e-6, 0.1, 1))
        self.assertIsNone(CacheScopeSettings.from_config({"mode": "off"}, 40).tau)






# ----------------------------------------------------------------------------- torch
if torch is not None:
    from editpace.cache_scope import CacheScopeController

    class _Block(torch.nn.Module):
        def __init__(self, dim: int, seed: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.w = torch.nn.Parameter(torch.randn(dim, dim, generator=g) * 0.3)
            self.calls = 0

        def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask=None, temb=None,
                    image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None):
            self.calls += 1
            ctx = encoder_hidden_states.mean(1, keepdim=True)
            return encoder_hidden_states, hidden_states + torch.tanh(hidden_states @ self.w + ctx + temb[:, None])

    class _Norm(torch.nn.Module):
        def forward(self, hidden_states, temb):
            return hidden_states * (1 + temb[:, None])

    class _Transformer(torch.nn.Module):
        """Mirrors QwenImageTransformer2DModel.forward: img_in -> blocks -> norm_out -> proj_out."""

        def __init__(self, dim: int = 8, blocks: int = 3) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.img_in = torch.nn.Linear(4, dim)
            self.txt_in = torch.nn.Linear(4, dim)
            self.transformer_blocks = torch.nn.ModuleList(_Block(dim, i) for i in range(blocks))
            self.norm_out = _Norm()
            self.proj_out = torch.nn.Linear(dim, 4)

        def forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None,
                    img_shapes=None, guidance=None, attention_kwargs=None, return_dict=True):
            h = self.img_in(hidden_states)
            e = self.txt_in(encoder_hidden_states)
            temb = timestep.to(h.dtype)
            for block in self.transformer_blocks:
                e, h = block(hidden_states=h, encoder_hidden_states=e, encoder_hidden_states_mask=None, temb=temb,
                             image_rotary_emb=None, joint_attention_kwargs={}, modulate_index=None)
            out = self.proj_out(self.norm_out(h, temb))
            return (out,) if not return_dict else {"sample": out}

    class _Pipeline:
        def __init__(self, sigmas):
            self.transformer = _Transformer()
            self.sigmas = sigmas

    def _drive(pipeline, steps, x0, cond, uncond, sigmas, scale=4.0, record=None):
        """The pipeline's loop: cond then uncond forward, true CFG with per-token rescale, Euler step."""
        x = x0.clone()
        n = x.shape[1]
        ref = x0.clone() * 0.5
        for k in range(steps):
            inp = torch.cat([x, ref], dim=1)
            t = torch.tensor([sigmas[k]])
            kw = dict(hidden_states=inp, timestep=t, img_shapes=[[(1, 1, n), (1, 1, n)]], return_dict=False)
            c = pipeline.transformer(encoder_hidden_states=cond, **kw)[0][:, :n]
            u = pipeline.transformer(encoder_hidden_states=uncond, **kw)[0][:, :n]
            if record is not None:
                record.append((inp.clone(), c.clone(), u.clone()))
            comb = u + scale * (c - u)
            v = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
            x = x + (sigmas[k + 1] - sigmas[k]) * v
        return x

    class ControllerTest(unittest.TestCase):
        def setUp(self) -> None:
            torch.manual_seed(1)
            self.sigmas = [1.0 - k / T for k in range(T)] + [0.0]
            self.x0 = torch.randn(1, 6, 4)
            self.cond = torch.randn(1, 3, 4)
            self.uncond = torch.randn(1, 3, 4)

        def _install(self, raw):
            pipeline = _Pipeline(self.sigmas)
            settings = CacheScopeSettings.from_config(raw, T)
            controller = CacheScopeController(pipeline.transformer, settings, T, lambda: self.sigmas)
            controller._wrap()
            return pipeline, controller

        def _reference(self, record=None):
            return _drive(_Pipeline(self.sigmas), T, self.x0, self.cond, self.uncond, self.sigmas, record=record)

        def test_off_and_trace_equal_the_unwrapped_model(self) -> None:
            reference = self._reference()
            for mode in ("off", "trace"):
                with self.subTest(mode):
                    pipeline, controller = self._install({"mode": mode})
                    out = _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas)
                    self.assertTrue(torch.equal(out, reference))
                    report = controller.report()
                    self.assertEqual(report["computed_forwards"], {"cond": T, "uncond": T})
                    self.assertEqual(report["schedule"]["cond"], "F" * T)

        def test_trace_measures_relative_probe_movement_per_branch(self) -> None:
            pipeline, controller = self._install({"mode": "trace"})
            record = []
            _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas, record=record)
            trace = controller.report()["trace"]
            tr = _Pipeline(self.sigmas).transformer

            def probe(inp, ctx, k):
                x = tr.img_in(inp)
                e = tr.txt_in(ctx)
                _, y = tr.transformer_blocks[0](hidden_states=x, encoder_hidden_states=e,
                                                temb=torch.tensor([self.sigmas[k]]))
                return x, y

            def d(u, v):
                return float((u - v).abs().mean() / (v.abs().mean() + 1e-6))

            for k in (1, 5, T - 1):
                for branch, ctx in (("cond", self.cond), ("uncond", self.uncond)):
                    x1, y1 = probe(record[k][0], ctx, k)
                    x0, y0 = probe(record[k - 1][0], ctx, k - 1)
                    row = trace[branch][k]
                    self.assertAlmostEqual(row["dx"], d(x1, x0), places=5)
                    self.assertAlmostEqual(row["dy"], d(y1, y0), places=5)
                    self.assertAlmostEqual(row["ratio"], row["dy"] / (row["dx"] + 1e-6), places=4)
            self.assertNotEqual(trace["cond"][3]["dy"], trace["uncond"][3]["dy"])

        def test_tiny_tau_is_dense_and_never_recomputes_the_probe(self) -> None:
            reference = self._reference()
            pipeline, controller = self._install({"tau": 0.0})
            out = _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas)
            self.assertTrue(torch.equal(out, reference))
            blocks = pipeline.transformer.transformer_blocks
            self.assertEqual([b.calls for b in blocks], [2 * T] * 3)

        def test_reuse_applies_the_dicache_reconstruction_per_branch(self) -> None:
            pipeline, controller = self._install({"tau": 1e12, "retention_ratio": 0.2, "tail_steps": 0})
            n = self.x0.shape[1]
            tr = pipeline.transformer
            x = self.x0.clone()
            ref = self.x0.clone() * 0.5
            residuals = {0: [], 1: []}
            probes = {0: [], 1: []}
            for k in range(4):  # forced: steps 0..2 (int(0.2 * 12) = 2), step 3 reused
                inp = torch.cat([x, ref], dim=1)
                t = torch.tensor([self.sigmas[k]])
                kw = dict(hidden_states=inp, timestep=t, img_shapes=[[(1, 1, n), (1, 1, n)]], return_dict=False)
                outs = []
                for branch, ctx in ((0, self.cond), (1, self.uncond)):
                    out = tr(encoder_hidden_states=ctx, **kw)[0]
                    outs.append(out)
                    h0 = torch.nn.Linear.forward(tr.img_in, inp)
                    e0 = torch.nn.Linear.forward(tr.txt_in, ctx)
                    _, y = _Block.forward(tr.transformer_blocks[0], hidden_states=h0, encoder_hidden_states=e0, temb=t)
                    if k < 3:
                        h = y
                        e = e0
                        for block in list(tr.transformer_blocks)[1:]:
                            e, h = _Block.forward(block, hidden_states=h, encoder_hidden_states=e, temb=t)
                        residuals[branch].append(h - h0)
                        probes[branch].append(y - h0)
                    else:
                        r1, r2 = residuals[branch][-2], residuals[branch][-1]
                        p1, p2 = probes[branch][-2], probes[branch][-1]
                        gamma = ((y - h0 - p1).abs().mean() / (p2 - p1).abs().mean()).clip(1, 1.5)
                        expect = tr.proj_out(_Norm.forward(tr.norm_out, h0 + r1 + gamma * (r2 - r1), t))
                        self.assertTrue(torch.allclose(out, expect, atol=1e-6))
                self.assertFalse(torch.allclose(outs[0], outs[1]))
                x = x + 0.1 * outs[0][:, :n]
            report = controller.report()
            self.assertEqual(report["schedule"], {"cond": "FFFR", "uncond": "FFFR"})
            self.assertEqual(report["transformer_forwards"], 6)
            self.assertEqual(report["probe_forwards"], 2)
            self.assertEqual(len(report["gamma"]["cond"]), 1)

        def test_replay_follows_the_schedule_and_gamma_one_is_direct_reuse(self) -> None:
            sched = {"cond": "FFFRFRRRFRRF", "uncond": "FFFRRFRFRRRF"}
            raw = {"mode": "replay", "schedule": sched, "retention_ratio": 0.2, "tail_steps": 1}
            pipeline, controller = self._install(raw)
            _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas)
            report = controller.report()
            self.assertEqual(report["schedule"], sched)
            self.assertEqual(report["transformer_forwards"], sched["cond"].count("F") + sched["uncond"].count("F"))
            # gamma_max = 1: the reconstruction is the latest exact residual
            pipeline, controller = self._install({**raw, "gamma_max": 1.0})
            cache = controller._cache[0]
            r1, r2 = torch.randn(1, 12, 8), torch.randn(1, 12, 8)
            cache["residuals"].extend([r1, r2])
            cache["probe_residuals"].extend([torch.randn(1, 12, 8), torch.randn(1, 12, 8)])
            controller._x, controller._y, controller._branch = torch.randn(1, 12, 8), torch.randn(1, 12, 8), 0
            self.assertTrue(torch.allclose(controller._reconstruct(cache), r2, atol=1e-6))
            with self.assertRaises(ValueError):
                CacheScopeSettings.from_config({"mode": "replay", "schedule": {"cond": "R" * T, "uncond": "F" * T}}, T)

        def test_branches_decide_independently(self) -> None:
            pipeline, controller = self._install({"mode": "trace"})
            _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas)
            trace = controller.report()["trace"]
            k = 4
            # a tau between the two branches' first adaptive signals splits their decisions
            sc, su = trace["cond"][k]["ratio"], trace["uncond"][k]["ratio"]
            pipeline, controller = self._install({"tau": (sc + su) / 2, "retention_ratio": 0.3, "tail_steps": 0})
            _drive(pipeline, T, self.x0, self.cond, self.uncond, self.sigmas)
            sched = controller.report()["schedule"]
            self.assertEqual(sched["cond"][k] == "F", sc >= (sc + su) / 2)
            self.assertNotEqual(sched["cond"][k], sched["uncond"][k])


if __name__ == "__main__":
    unittest.main()
