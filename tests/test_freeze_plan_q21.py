"""FreezePlan on Qwen-Image-2.1 (``freeze_plan_q21``): settings and hook checks (anywhere), and the controller on a
3-block 2.1 transformer driven by the pipeline's prefix-KV-cache loop (diffusers >= 0.43 only).

The diffusers half needs diffusers >= 0.43 and is skipped without it.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen21_tiny import D0, Case, FakePipeline, QwenImage21Transformer2DModel, denoise, install, pipeline_grid  # noqa: E402
from qwen21_tiny import tiny_transformer  # noqa: E402

if QwenImage21Transformer2DModel is not None:
    import numpy as np
    import torch
    from diffusers.models.transformers import transformer_qwenimage21 as q21
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

from editpace.backends.hooks import FORWARD, hooks_for  # noqa: E402
from editpace.freeze_plan import BranchCache  # noqa: E402
from editpace.freeze_plan_q21 import KEY, settings_from_config  # noqa: E402
from editpace.toolkit import method as tk  # noqa: E402


def with_params(**params) -> dict:
    return {**D0, "sampling_params": {**D0["sampling_params"], **params}}


class SettingsTest(unittest.TestCase):
    def test_defaults_follow_the_paper_on_2_1(self) -> None:
        s = settings_from_config({"cache": {"threshold": 0.3}}, 40)
        self.assertEqual((s.freeze, s.decision_step, s.refresh_step, s.mad_scale, s.dilate, s.anchor),
                         (True, 4, 21, 2.0, 1, "x0"))
        # 2.1 caches the text and reference K/V itself; the fallback starts from the 2511 port's 4.0 (= 0.5 sqrt(64))
        self.assertEqual((s.context, s.fallback_median), ("cached", 4.0))
        self.assertEqual((s.cache.threshold, s.cache.warmup_steps, s.cache.taylor_order, s.cache.fn_blocks),
                         (0.3, 4, 1, 1))
        self.assertEqual(settings_from_config(s.to_dict(), 40), s)

    def test_invalid_configs_are_rejected(self) -> None:
        for raw in ({"context": "live"},          # text and reference K/V always come from 2.1's prefix cache
                    {"decision_step": 1},         # the decision step must be a cached step (step 0 is the prefill)
                    {"decision_step": 40},
                    {"refresh_step": 2},          # before the decision
                    {"unknown": 1},
                    {"cache": {}},                # threshold required
                    "freeze"):
            with self.subTest(raw), self.assertRaises(ValueError):
                settings_from_config(raw, 40)

    def test_the_hook_checks_its_config_before_any_weights_load(self) -> None:
        (hook,) = hooks_for({**D0, KEY: {"cache": {"threshold": 0.3}}})
        self.assertEqual((hook.key, hook.stage, hook.group), (KEY, "install", FORWARD))
        self.assertEqual(hook.skipped_calls(), 0)
        for extra, message in (({"flow_solver": {"name": "euler"}}, "flow_solver"),  # Prop. 1 needs 2.1's Euler
                               ({"scheduler_overrides": {"shift": 3.0}}, "scheduler_overrides"),
                               ({"q21_cache": {"kind": "first_block", "threshold": 0.1}}, "cannot be combined"),
                               ({"real_sampler": {"max_span": 12}}, "cannot be combined"),
                               # every active-row count is a new shape: recompiles, or a silent eager fallback
                               ({"torch_compile": {"mode": "regional", "fullgraph": False, "dynamic": False}},
                                "torch_compile")):
            with self.subTest(extra), self.assertRaisesRegex(ValueError, message):
                hooks_for({**D0, KEY: {}, **extra})
        with self.assertRaisesRegex(ValueError, "guidance"):
            hooks_for({**with_params(true_cfg_scale=4.0, negative_prompt=" "), KEY: {}})
        with self.assertRaisesRegex(ValueError, "use_kv_cache"):
            hooks_for({**with_params(use_kv_cache=False), KEY: {}})
        with self.assertRaisesRegex(ValueError, "refresh_step"):  # 21 does not fit 8 steps
            hooks_for({**with_params(num_inference_steps=8), KEY: {}})


# ----------------------------------------------------------------------------------- the method file (Task 3)
METHOD = "q21_freezeplan"
IDENTITY = ("passthrough", "fallback")


def body(config: dict) -> dict:
    return {k: v for k, v in config.items() if k not in ("config_id", "config_role", "toolkit")}


def variant_config(name: str) -> dict:
    return body(tk.build_config(*tk.get_variant(f"{METHOD}:{name}")))


def changed_fields(a: dict, b: dict) -> set[str]:
    """Fields of two freeze_plan_q21 blocks that differ; the cache counts field by field when both have one."""
    out = set()
    for key in set(a) | set(b):
        if key == "cache" and isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            out |= {f"cache.{k}" for k in set(a[key]) | set(b[key]) if a[key].get(k) != b[key].get(k)}
        elif a.get(key) != b.get(key):
            out.add(key)
    return out


class MethodTest(unittest.TestCase):
    def test_variants_and_representative(self) -> None:
        method = tk.all_methods("qwen21")[METHOD]
        self.assertEqual((method.model, method.backend, method.arxiv), ("qwen21", "diffusers_qwen21", "2610.34177"))
        self.assertEqual({v.name for v in method.variants},
                         {"passthrough", "fallback", "freeze_only", "d012", "d030", "d050"})
        self.assertEqual(method.representative.name, "d030")  # the paper's delta
        for variant in method.variants:
            with self.subTest(variant.name):
                (hook,) = hooks_for(tk.build_config(method, variant))  # settings validate before any weights load
                self.assertEqual(hook.key, KEY)
                self.assertFalse(variant.representative and variant.name in IDENTITY)

    def test_the_representative_runs_the_papers_defaults_on_q21_d0(self) -> None:
        config = variant_config("d030")
        plan = config.pop(KEY)
        self.assertEqual(config, body(tk.build_config(*tk.get_variant("q21_d0:default"))))
        self.assertEqual(settings_from_config(plan, 40).to_dict(), settings_from_config(
            {"refresh_step": 21, "fallback_median": 4.0, "save_maps": True, "cache": {"threshold": 0.3}}, 40).to_dict())

    def test_each_variant_changes_one_field(self) -> None:
        d030 = variant_config("d030")[KEY]
        for name, field in (("d012", "cache.threshold"), ("d050", "cache.threshold"), ("freeze_only", "cache")):
            with self.subTest(name):
                self.assertEqual(changed_fields(variant_config(name)[KEY], d030), {field})
        # the identity checks change one field of freeze_only, the measured variant without the cache
        freeze_only = variant_config("freeze_only")[KEY]
        self.assertEqual(changed_fields(variant_config("passthrough")[KEY], freeze_only), {"freeze"})
        self.assertEqual(changed_fields(variant_config("fallback")[KEY], freeze_only), {"fallback_median"})
        self.assertFalse(variant_config("passthrough")[KEY]["freeze"])
        self.assertLess(variant_config("fallback")[KEY]["fallback_median"], 1e-3)


# ----------------------------------------------------------------------------------- the tiny 2.1 model
STEPS = 8
GRID = dict(rows=4, cols=6)


def needs_diffusers(cls):
    return unittest.skipIf(QwenImage21Transformer2DModel is None, "needs diffusers >= 0.43 (Qwen-Image-2.1)")(cls)


def freeze_plan(raw: dict, steps: int = STEPS, model=None):
    """A FakePipeline with the freeze_plan_q21 hook installed on a fresh tiny transformer."""
    config = {KEY: {"refresh_step": None, **raw}, "sampling_params": {**D0["sampling_params"],
                                                                      "num_inference_steps": steps}}
    pipeline, (hook,) = install(config, model or tiny_transformer())
    hook.reset()
    return pipeline, hook


def reference(case: Case, steps: int = STEPS):
    return denoise(FakePipeline(tiny_transformer()), steps, case=case)


def kinds(report: dict) -> list[str]:
    return [r["kind"] for r in report["steps"]]


def stock_cached_step(case: Case, kwargs: dict):
    """An independent stock 2.1 transformer: prefill a fresh prefix cache, then run the cached step of ``kwargs``.

    Returns the output, each layer's prefix K/V and each layer's own (target) K/V after RoPE at that step.
    """
    model = tiny_transformer()
    cache = QwenImage21KVCache(len(model.transformer_blocks))
    timesteps = pipeline_grid(FakePipeline().scheduler, STEPS, case.n)
    own: dict = {}
    prepare = q21._qwenimage21_prepare_qkv

    def record(attn, hidden_states, rotary_emb, layer_cache, mode, write_slice):
        query, key, value, rows = prepare(attn, hidden_states, rotary_emb, layer_cache, mode, write_slice)
        if mode == "cached":
            own[cache.layer_caches.index(layer_cache)] = (key[:, -rows:].clone(), value[:, -rows:].clone())
        return query, key, value, rows

    with torch.no_grad():
        model(**case.kwargs(case.noise, timesteps[0], cache, "extract"))
        prefix = [(c.k.clone(), c.v.clone()) for c in cache.layer_caches]
        with mock.patch.object(q21, "_qwenimage21_prepare_qkv", record):
            output = model(**{**kwargs, "kv_cache": cache})[0]
    return output, prefix, own


@needs_diffusers
class PassThroughTest(unittest.TestCase):
    def test_passthrough_is_bit_identical_and_never_runs_its_own_forward(self) -> None:
        case = Case(**GRID)
        pipeline, hook = freeze_plan({"freeze": False, "refresh_step": 5})
        with mock.patch.object(hook.controller, "_run", side_effect=AssertionError("own forward used")):
            out = denoise(pipeline, STEPS, case=case)
        self.assertTrue(torch.equal(out, reference(case)))
        self.assertEqual({type(b.attn.processor).__name__ for b in pipeline.transformer.transformer_blocks},
                         {"QwenImage21AttnProcessor"})
        with self.assertNoLogs("editpace.freeze_plan_q21", level="WARNING"):  # off by design, not skipped
            report = hook.sample_metrics(None)[KEY]
        self.assertFalse(report["eligible"])
        self.assertEqual(report["run_counts"], {"generations": 1, "eligible": 0, "skipped": 0, "fallback": 0})
        self.assertEqual((report["forwards"], report["full_forwards"], report["compact_forwards"]), (STEPS, STEPS, 0))
        self.assertEqual(hook.skipped_calls(), 0)

    def test_own_forward_capture_and_fallback_are_bit_identical_to_the_stock_loop(self) -> None:
        """Freeze on but nothing frozen: own forward, replaced processors and the K/V capture equal the stock loop."""
        for text_mask in (False, True):
            with self.subTest(text_mask=text_mask):
                case = Case(**GRID, text_mask=text_mask)
                pipeline, hook = freeze_plan({"decision_step": 3, "refresh_step": 5, "fallback_median": 1e-9})
                out = denoise(pipeline, STEPS, case=case)
                self.assertTrue(torch.equal(out, reference(case)))
                with self.assertNoLogs("editpace.freeze_plan_q21", level="WARNING"):
                    report = hook.sample_metrics(None)[KEY]
                self.assertTrue(report["eligible"] and report["fallback"])
                self.assertEqual(report["run_counts"], {"generations": 1, "eligible": 1, "skipped": 0, "fallback": 1})
                self.assertEqual(report["frozen_tokens"], 0)
                self.assertEqual(kinds(report), ["extract", "full", "decision", "full", "full", "refresh", "full",
                                                 "full"])
                self.assertEqual(report["full_forwards"], STEPS)
                self.assertEqual(report["prefix_tokens"], 3 + case.n + 1)  # text, condition image, text

    def test_a_condition_off_the_target_grid_is_not_frozen(self) -> None:
        case = Case(**GRID, cond=(2, 4))
        pipeline, hook = freeze_plan({"decision_step": 3, "refresh_step": 5, "fallback_median": None})
        self.assertTrue(torch.equal(denoise(pipeline, STEPS, case=case), reference(case)))
        # a skipped sample runs as D0; the run log says so and every sample carries the run's counts
        with self.assertLogs("editpace.freeze_plan_q21", level="WARNING") as logs:
            report = hook.sample_metrics(SimpleNamespace(sample_id="gedit-0001", input_path=None))[KEY]
        self.assertFalse(report["eligible"])
        self.assertIn("target grid", report["skip_reason"])
        self.assertIn("gedit-0001", logs.output[0])
        self.assertEqual(report["run_counts"], {"generations": 1, "eligible": 0, "skipped": 1, "fallback": 0})
        hook.reset()
        denoise(pipeline, STEPS, case=Case(**GRID))  # the next sample is on the grid
        with self.assertNoLogs("editpace.freeze_plan_q21", level="WARNING"):
            report = hook.sample_metrics(SimpleNamespace(sample_id="gedit-0002", input_path=None))[KEY]
        self.assertEqual(report["run_counts"], {"generations": 2, "eligible": 1, "skipped": 1, "fallback": 0})


@needs_diffusers
class CompactForwardTest(unittest.TestCase):
    def test_compact_forward_with_same_step_kv_matches_the_full_cached_forward(self) -> None:
        """Dropping frozen rows (RoPE of the kept rows, K/V of the dropped ones appended to the prefix) is exact."""
        for text_mask in (False, True):
            with self.subTest(text_mask=text_mask):
                case = Case(**GRID, text_mask=text_mask)
                pipeline, hook = freeze_plan({"decision_step": 3})
                controller = hook.controller
                cache = QwenImage21KVCache(len(pipeline.transformer.transformer_blocks))
                timesteps = pipeline_grid(pipeline.scheduler, STEPS, case.n)
                with torch.no_grad():
                    pipeline.transformer(**case.kwargs(case.noise, timesteps[0], cache, "extract"))
                    prefix = cache.get_layer(0).k.shape[1]
                    kwargs = case.kwargs(case.noise * 0.7, timesteps[1], cache, "cached")
                    stock = controller._stock(**kwargs)[0]
                    capture, captured = controller._capture_all()
                    dense, record = controller._run(kwargs, 1, None, capture, True, None)
                    self.assertTrue(torch.equal(dense, stock))  # own forward over all rows = the stock forward
                    self.assertEqual(record["rows"], case.n)
                    active = torch.tensor([0, 3, 7, 8, 20])
                    frozen = torch.tensor([i for i in range(case.n) if i not in active.tolist()])
                    controller._freeze(active, frozen, captured)
                    self.assertEqual([cache.get_layer(i).k.shape[1] for i in range(3)], [prefix + len(frozen)] * 3)
                    compact, record = controller._run(kwargs, 1, active, None, False, None)
                self.assertEqual(record["rows"], len(active))
                torch.testing.assert_close(compact, dense[:, active], atol=1e-5, rtol=1e-4)


@needs_diffusers
class FreezeTest(unittest.TestCase):
    FROZEN = {"mad_scale": 0.0, "dilate": 0, "fallback_median": None, "save_maps": True}

    def test_frozen_tokens_land_on_their_anchor(self) -> None:
        """Prop. 1: Euler with v = (x - c) / sigma ends exactly on the anchor, with and without the refresh step."""
        case = Case(**GRID)
        for refresh, cache in ((None, None), (5, None), (5, {"threshold": 0.5, "warmup_steps": 2})):
            with self.subTest(refresh=refresh, cache=cache), tempfile.TemporaryDirectory() as tmp:
                pipeline, hook = freeze_plan({**self.FROZEN, "decision_step": 2, "refresh_step": refresh,
                                              "cache": cache})
                controller = hook.controller
                release = controller._release
                controller._release = lambda: None  # keep the anchors and the K/V for the checks below
                at_decision: dict = {}
                freeze = controller._freeze

                def snapshot(*args):
                    freeze(*args)
                    at_decision.update(anchor=controller.request.anchor.clone(),
                                       key=controller.request.kv_cache.get_layer(2).k.clone())

                controller._freeze = snapshot
                final = denoise(pipeline, STEPS, case=case)
                request = controller.request
                frozen = request.frozen
                self.assertTrue(0 < frozen.numel() < case.n)
                torch.testing.assert_close(final[:, frozen].float(), request.anchor[:, frozen], atol=1e-5, rtol=0)
                self.assertFalse(torch.equal(final, reference(case)))
                prefix = 3 + case.n + 1  # text, condition image, text
                self.assertEqual({request.kv_cache.get_layer(i).k.shape[1] for i in range(3)},
                                 {prefix + frozen.numel()})
                key = request.kv_cache.get_layer(2).k
                self.assertTrue(torch.equal(key[:, :prefix], at_decision["key"][:, :prefix]))  # the prefix stays
                # the refresh step renews the anchors and the frozen K/V; without it they stay those of the decision
                renewed = refresh is not None
                self.assertEqual(torch.equal(request.anchor[:, frozen], at_decision["anchor"][:, frozen]), not renewed)
                self.assertEqual(torch.equal(key[:, prefix:], at_decision["key"][:, prefix:]), not renewed)
                report = controller.report(Path(tmp))
                expected = ["extract", "decision"] + ["compact"] * 6
                if refresh is not None:
                    expected[refresh] = "refresh"
                self.assertEqual(kinds(report), expected)
                self.assertEqual(report["frozen_tokens"], frozen.numel())
                self.assertEqual(report["full_forwards"] + report["compact_forwards"] + report["cached_full_forwards"]
                                 + report["cached_compact_forwards"], STEPS)
                self.assertAlmostEqual(report["query_fraction_compact"], 1 - frozen.numel() / case.n)
                self.assertEqual(report["frozen_kv_bytes"], 3 * 2 * frozen.numel() * 32 * 4)  # layers, K+V, fp32
                maps = np.load(report["maps_path"])
                self.assertEqual((maps["distance"].shape, int(maps["active"].sum())),
                                 ((case.n,), case.n - frozen.numel()))
                release()
                self.assertIsNone(request.kv_cache)  # the K/V of the request is not pinned between samples
                self.assertIsNone(request.anchor)
                hook.reset()
                self.assertTrue(torch.equal(denoise(pipeline, STEPS, case=case), final))  # nothing leaks

    def test_decision_and_refresh_append_the_kv_of_the_frozen_rows(self) -> None:
        """After each layer's prefix come the K/V of exactly the frozen rows, as the stock forward computes them at
        the decision step and again at the refresh step; both steps return the stock forward's output."""
        case = Case(**GRID)
        pipeline, hook = freeze_plan({"decision_step": 2, "refresh_step": 5, "mad_scale": 1.0, "dilate": 0,
                                      "fallback_median": None})
        controller = hook.controller
        controller._release = lambda: None  # keep the K/V for the checks below
        seen: dict = {}
        forward, freeze = controller._forward, controller._freeze

        def spy_forward(step, kind, kwargs):
            output = forward(step, kind, kwargs)
            if kind in ("decision", "refresh"):
                seen[kind] = (kwargs, output.clone())
            return output

        def spy_freeze(*args):
            freeze(*args)
            seen["after_decision"] = [(c.k.clone(), c.v.clone()) for c in controller.request.kv_cache.layer_caches]

        controller._forward, controller._freeze = spy_forward, spy_freeze
        denoise(pipeline, STEPS, case=case)
        frozen = controller.request.frozen
        # an unequal split, so appending the active rows instead cannot pass by having the same shape
        self.assertTrue(0 < frozen.numel() < case.n and 2 * frozen.numel() != case.n)
        after_refresh = [(c.k, c.v) for c in controller.request.kv_cache.layer_caches]
        for kind, appended in (("decision", seen["after_decision"]), ("refresh", after_refresh)):
            kwargs, output = seen[kind]
            expected, prefix, own = stock_cached_step(case, kwargs)
            length = prefix[0][0].shape[1]
            with self.subTest(kind):
                self.assertTrue(torch.equal(output, expected))
                for layer, (key, value) in enumerate(appended):
                    self.assertTrue(torch.equal(key[:, :length], prefix[layer][0]))
                    self.assertTrue(torch.equal(value[:, :length], prefix[layer][1]))
                    self.assertTrue(torch.equal(key[:, length:], own[layer][0].index_select(1, frozen)))
                    self.assertTrue(torch.equal(value[:, length:], own[layer][1].index_select(1, frozen)))

    def test_the_decision_averages_the_distance_over_the_dense_steps(self) -> None:
        """||x0_hat - ref|| per token, averaged over steps 0 .. tau-1 (not the last step alone)."""
        case, tau = Case(**GRID), 3
        pipeline, hook = freeze_plan({**self.FROZEN, "decision_step": tau})
        controlled = pipeline.transformer.forward
        calls = []

        def record(**kwargs):
            result = controlled(**kwargs)
            calls.append((kwargs["hidden_states"].clone(), result[0][:, -case.n:].clone()))
            return result

        pipeline.transformer.forward = record
        denoise(pipeline, STEPS, case=case)
        sigmas = [float(v) for v in pipeline.scheduler.sigmas]
        n = case.n
        per_step = [torch.norm(hidden[:, -n:].float() - sigma * velocity.float() - hidden[:, :n].float(), dim=-1)[0]
                    for (hidden, velocity), sigma in zip(calls[:tau], sigmas)]
        mean = torch.stack(per_step).mean(0)
        with tempfile.TemporaryDirectory() as tmp:
            report = hook.controller.report(Path(tmp))
            distance = np.load(report["maps_path"])["distance"].astype(np.float32)
        self.assertEqual(report["decision"]["distance_steps"], tau)
        np.testing.assert_allclose(distance, mean.numpy(), rtol=2e-3)  # the map is stored in float16
        self.assertFalse(np.allclose(distance, per_step[-1].numpy(), rtol=2e-3))
        self.assertAlmostEqual(report["decision"]["median"], float(mean.median()), places=5)

    def test_fallback_freezes_nothing_and_keeps_the_refresh_step_full(self) -> None:
        pipeline, hook = freeze_plan({"decision_step": 2, "refresh_step": 5, "fallback_median": 1e-9,
                                      "cache": {"threshold": 1.0, "warmup_steps": 2}})
        denoise(pipeline, STEPS, case=Case(**GRID))
        report = hook.sample_metrics(None)[KEY]
        self.assertTrue(report["fallback"])
        self.assertEqual(report["frozen_tokens"], 0)
        self.assertEqual(kinds(report), ["extract", "decision", "full", "full", "full", "refresh", "full", "full"])
        steps = {r["step"]: r for r in report["steps"]}
        self.assertEqual((steps[5]["blocks"], steps[5]["cached"]), (3, False))  # forced full, never cached
        self.assertEqual([s for s, r in steps.items() if r.get("cached")], [2, 3, 4, 6, 7])
        self.assertEqual((report["full_forwards"], report["cached_full_forwards"]), (3, 5))


# ----------------------------------------------------------------------------------- the cache (Task 2)
def full_step_flags(transformer) -> list[bool]:
    """Per step, whether the last block ran (proj_out runs once per step, the last block only on full steps)."""
    events: list[str] = []
    transformer.transformer_blocks[-1].img_mlp.register_forward_hook(lambda *_: events.append("M"))
    transformer.proj_out.register_forward_hook(lambda *_: events.append("P"))
    return events


def flags(events: list[str]) -> list[bool]:
    out, ran = [], False
    for event in events:
        if event == "M":
            ran = True
        else:
            out.append(ran)
            ran = False
    return out


@needs_diffusers
class CacheTest(unittest.TestCase):
    def test_branch_cache_decides_like_first_block_cache_when_nothing_is_frozen(self) -> None:
        """Order 0 and no warm-up: cache-dit's F1B0 rule is diffusers' FirstBlockCache, step for step and bit for bit."""
        case, steps, threshold = Case(**GRID), 12, 0.1  # residual changes 0.06-0.19 per step on this model

        def model():
            return tiny_transformer(std=0.1, slow_time=True)

        ours, hook = freeze_plan({"freeze": False, "cache": {"threshold": threshold, "warmup_steps": 0,
                                                              "taylor_order": 0}}, steps, model())
        ours_events = full_step_flags(ours.transformer)
        ours_out = denoise(ours, steps, case=case)
        theirs, (fbc,) = install({"q21_cache": {"kind": "first_block", "threshold": threshold},
                                  "sampling_params": {**D0["sampling_params"], "num_inference_steps": steps}},
                                 model())
        fbc.reset()
        theirs_events = full_step_flags(theirs.transformer)
        theirs_out = denoise(theirs, steps, case=case)
        self.assertEqual(flags(ours_events), flags(theirs_events))
        computed = flags(ours_events)
        self.assertTrue(computed[0] and computed[1])  # the prefill and the first comparable residual
        self.assertIn(False, computed)  # the threshold caches some steps ...
        self.assertGreater(sum(computed[2:]), 0)  # ... and computes others
        self.assertEqual(hook.sample_metrics(None)[KEY]["cached_full_forwards"], computed.count(False))
        self.assertTrue(torch.equal(ours_out, theirs_out))

    def test_taylor_state_survives_the_decision_gather(self) -> None:
        """Rows of the active tokens are kept with their history (2511 port, paper appendix C)."""
        seen: dict = {}
        gather = BranchCache.gather

        def spy(cache, index, drop_encoder):
            seen.update(before=[t.clone() for t in cache.hidden.terms], fn=cache.fn_residual.clone(),
                        last=cache.hidden.last_step, index=index.clone(), drop_encoder=drop_encoder)
            gather(cache, index, drop_encoder)
            seen.update(after=list(cache.hidden.terms), fn_after=cache.fn_residual)

        pipeline, hook = freeze_plan({**FreezeTest.FROZEN, "decision_step": 3,
                                      "cache": {"threshold": 1.0, "warmup_steps": 3}})
        with mock.patch.object(BranchCache, "gather", spy):
            out = denoise(pipeline, STEPS, case=Case(**GRID))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual((seen["last"], seen["drop_encoder"]), (2, True))  # gathered right after the decision step
        self.assertEqual(len(seen["before"]), 2)
        self.assertTrue(all(t is not None for t in seen["before"]))  # value and first difference (steps 1, 2)
        for before, after in zip(seen["before"], seen["after"]):
            self.assertTrue(torch.equal(after, before.index_select(1, seen["index"])))
        self.assertTrue(torch.equal(seen["fn_after"], seen["fn"].index_select(1, seen["index"])))
        report = hook.sample_metrics(None)[KEY]
        steps = {r["step"]: r for r in report["steps"]}
        self.assertEqual([s for s, r in steps.items() if r["kind"] == "compact" and r["cached"]], [3, 4, 5, 6, 7])


if __name__ == "__main__":
    unittest.main()
