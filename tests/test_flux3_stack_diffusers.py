"""FLUX.3 execution-level hooks against diffusers 0.43 on the CPU, on a tiny FLUX.3 transformer driven by the sub-blocks
of diffusers' own ``Flux3DenoiseStep`` (``tests/flux3_tiny.py``): the per-mode block cache, one transformer copy per
guidance branch and regional compilation.

Needs diffusers >= 0.43; skipped without it.
"""
from __future__ import annotations

import copy
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flux3_tiny import Case, Components, Flux3Transformer2DModel, denoise, install, tiny_transformer  # noqa: E402

if Flux3Transformer2DModel is not None:
    import torch
    from diffusers.modular_pipelines.flux3.denoise import Flux3LoopDenoiser

from editpace.backends import compile_hook, flux3_runtime  # noqa: E402
from editpace.backends.flux3_backend import ForwardCounter  # noqa: E402
from helpers import env_folder  # noqa: E402

STEPS = 6
CACHE = {"modes": ["text", "reference"]}
TWO = {"backend_kwargs": {"torch_dtype": "bfloat16", "vae_dtype": "float32", "num_gpus": 2},
       "f3_branch_parallel": {"devices": 2}}
COMPILE = {"mode": "regional", "fullgraph": True, "dynamic": True}


def needs_diffusers(cls):
    return unittest.skipIf(Flux3Transformer2DModel is None, "needs diffusers >= 0.43 (FLUX.3)")(cls)


def plain(case=None, steps: int = STEPS):
    return denoise(Components(tiny_transformer()), steps, case)


def on_cpu():
    """The second transformer copy on the CPU as well: the routing, copies and results are what is tested."""
    return mock.patch.object(flux3_runtime.BranchParallelHook, "REMOTE_DEVICE", "cpu")


class BlockCalls:
    """Calls of every per-mode block (inside the cache's wrapper, if there is one), by mode."""

    def __init__(self, transformer) -> None:
        self.calls = {"text": 0, "image": 0, "reference": 0}
        for mode, blocks in (("text", transformer.txt_mode_blocks), ("image", transformer.mode_blocks["image"]),
                             ("reference", transformer.mode_blocks["image_cond"])):
            for block in blocks:
                inner = getattr(block, "block", block)
                inner.register_forward_pre_hook(lambda module, args, mode=mode: self._count(mode))

    def _count(self, mode: str) -> None:
        self.calls[mode] += 1


@needs_diffusers
class ModeCacheTest(unittest.TestCase):
    def test_the_cache_reproduces_the_plain_loop_bit_for_bit(self) -> None:
        components, _ = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        self.assertTrue(torch.equal(denoise(components, STEPS), plain()))

    def test_text_and_reference_blocks_run_once_per_branch_and_the_image_blocks_every_call(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        calls = BlockCalls(components.transformer)
        denoise(components, STEPS)
        blocks = 2  # per mode in the tiny model
        self.assertEqual(calls.calls, {"text": 2 * blocks, "reference": 2 * blocks, "image": 2 * STEPS * blocks})
        metrics = hook.sample_metrics(None)["f3_mode_cache"]
        for branch in ("cond", "uncond"):
            self.assertEqual(metrics["computed"][branch], {"text": blocks, "reference": blocks})
            self.assertEqual(metrics["reused"][branch], {"text": (STEPS - 1) * blocks,
                                                         "reference": (STEPS - 1) * blocks})
        self.assertEqual(metrics["inputs_unchanged"], True)

    def test_each_branch_has_its_own_text_entries(self) -> None:
        # the negative prompt is shorter: one entry for both branches would hand the negative branch the prompt
        components, (hook,) = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        denoise(components, STEPS)
        (cache,) = hook.caches
        lengths = {branch: cache.output(branch, "text", 0).shape[1] for branch in ("cond", "uncond")}
        self.assertEqual(lengths, {"cond": 5, "uncond": 3})

    def test_only_the_configured_modes_are_cached(self) -> None:
        components, _ = install(STEPS, tiny_transformer(), f3_mode_cache={"modes": ["text"]})
        calls = BlockCalls(components.transformer)
        self.assertTrue(torch.equal(denoise(components, STEPS), plain()))
        self.assertEqual(calls.calls, {"text": 4, "reference": 2 * STEPS * 2, "image": 2 * STEPS * 2})

    def test_a_changed_input_after_step_0_fails_the_sample(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        case = Case()
        reference = case.fields["image_cond_hidden_states"]

        def drift(module, args):  # the reference tokens change after the first call: the cache would be stale
            if hook.caches[0].entries:
                reference.add_(1e-3)
        components.transformer.register_forward_pre_hook(drift)
        denoise(components, STEPS, case)
        with self.assertRaisesRegex(RuntimeError, "changed after step 0"):
            hook.sample_metrics(None)

    def test_reset_starts_every_sample_empty(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        denoise(components, STEPS, Case(text=5))
        hook.reset()
        self.assertEqual(hook.caches[0].entries, {})
        second = Case(rows=3, cols=5, text=7, negative=2)
        self.assertTrue(torch.equal(denoise(components, STEPS, second), plain(second)))

    def test_the_wrappers_keep_the_blocks_compilable_and_refuse_flow_map_models(self) -> None:
        components, _ = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE)
        names = {type(m).__name__ for m in components.transformer.modules()}
        self.assertIn("CachedModeBlock", names)
        wrapped = list(components.transformer.txt_mode_blocks) + list(components.transformer.mode_blocks["image_cond"])
        self.assertTrue(all(type(block.block).__name__ == "Flux3ModeTransformerBlock" for block in wrapped))
        self.assertTrue(all(type(block).__name__ == "Flux3ModeTransformerBlock"
                            for block in components.transformer.mode_blocks["image"]))
        flow_map = tiny_transformer()
        flow_map.register_to_config(flow_map=True)  # text and reference modulation also see the target timestep
        with self.assertRaisesRegex(ValueError, "flow-map"):
            install(STEPS, flow_map, f3_mode_cache=CACHE)


class Events:
    """The hook's copies to the second device and the forwards of both copies: step, prompt length (5 = the prompt,
    3 = the negative prompt), calling thread and whether autograd was on. The two forwards of a step may start in
    either order (the negative one is issued from a worker thread), so the routing is told by the data."""

    def __init__(self, components, hook) -> None:
        self.log: list[tuple] = []
        self.lock = threading.Lock()
        guider = components.guider
        for name, module in (("primary", components.transformer), ("replica", hook.replica)):
            module.register_forward_pre_hook(
                lambda module, args, kwargs, name=name: self._add(
                    ("forward", name, guider._step, kwargs["encoder_hidden_states"].shape[1],
                     threading.get_ident(), torch.is_grad_enabled())), with_kwargs=True)
        move = hook._move
        hook._move = lambda name, value: (self._add(("copy", guider._step, name)), move(name, value))[1]

    def _add(self, event: tuple) -> None:
        with self.lock:
            self.log.append(event)


@needs_diffusers
class BranchParallelTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = on_cpu()
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_two_copies_reproduce_the_plain_loop_bit_for_bit(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        self.assertTrue(torch.equal(denoise(components, STEPS), plain()))

    def test_the_replica_is_an_identical_copy_on_the_second_device(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        self.assertIsNot(hook.replica, components.transformer)
        primary = dict(components.transformer.named_parameters())
        for name, parameter in hook.replica.named_parameters():
            self.assertTrue(torch.equal(parameter, primary[name]), name)
            self.assertIsNot(parameter, primary[name])
        self.assertEqual(hook.extra_transformers(), [hook.replica])
        self.assertEqual(hook.context.transformers(components), [components.transformer, hook.replica])

    def test_the_negative_branch_runs_on_the_replica_and_only_there(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        counter = ForwardCounter(components.transformer, *hook.extra_transformers())
        events = Events(components, hook)
        denoise(components, STEPS)
        forwards = [e for e in events.log if e[0] == "forward"]
        for step in range(STEPS):
            self.assertEqual(sorted((e[1], e[3]) for e in forwards if e[2] == step), [("primary", 5), ("replica", 3)])
        self.assertEqual(counter.count, 2 * STEPS)
        self.assertEqual(hook.sample_metrics(None)["f3_branch_parallel"]["remote_forwards"], STEPS)

    def test_the_negative_forward_is_issued_from_its_own_thread_without_autograd(self) -> None:
        # one host thread would issue the conditional forward first; an eager forward has more kernels than the CUDA
        # launch queue holds, so the thread blocks until GPU 0 is well into it and GPU 1 starts late (1.62x, not 2x)
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        events = Events(components, hook)
        denoise(components, STEPS)
        forwards = [e for e in events.log if e[0] == "forward"]
        primary = {e[4] for e in forwards if e[1] == "primary"}
        replica = {e[4] for e in forwards if e[1] == "replica"}
        self.assertEqual(primary, {threading.get_ident()})
        self.assertEqual(len(replica), 1)
        self.assertNotEqual(replica, primary)
        self.assertEqual({e[5] for e in forwards}, {False})  # no_grad is per thread: the worker sets it too

    def test_the_copies_of_a_step_are_queued_before_its_first_forward(self) -> None:
        # a copy from the first device is queued on that device's stream: queued after the conditional forward it
        # would make the second device wait for it, and the two branches would run one after the other
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        events = Events(components, hook)
        denoise(components, STEPS)
        for step in range(STEPS):
            entries = [e for e in events.log if (e[2] if e[0] == "forward" else e[1]) == step]
            first_forward = next(i for i, e in enumerate(entries) if e[0] == "forward")
            copies = [i for i, e in enumerate(entries) if e[0] == "copy"]
            self.assertTrue(copies and max(copies) < first_forward, (step, entries))

    def test_static_inputs_are_copied_once_per_sample_and_the_latents_every_step(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        events = Events(components, hook)
        denoise(components, STEPS)
        copied = [e[2] for e in events.log if e[0] == "copy"]
        static = {"img_ids", "image_cond_hidden_states", "image_cond_ids", "encoder_hidden_states", "txt_ids"}
        for name in static:
            self.assertEqual(copied.count(name), 1, name)
        self.assertEqual(copied.count("hidden_states"), STEPS)
        self.assertEqual(copied.count("timestep"), STEPS)
        hook.reset()
        events.log.clear()
        denoise(components, STEPS, Case(rows=3, cols=5, text=7, negative=2))
        self.assertEqual([e[2] for e in events.log if e[0] == "copy"].count("encoder_hidden_states"), 1)

    def test_every_loop_denoiser_of_the_block_tree_is_replaced(self) -> None:
        original = Components()._blocks.sub_blocks["denoiser"]
        self.assertIs(type(original), Flux3LoopDenoiser)
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        replaced = components._blocks.sub_blocks["denoiser"]
        self.assertIsInstance(replaced, Flux3LoopDenoiser)
        self.assertIsNot(type(replaced), Flux3LoopDenoiser)
        self.assertEqual([p.name for p in replaced.inputs], [p.name for p in original.inputs])
        self.assertEqual([p.name for p in replaced.intermediate_outputs],
                         [p.name for p in original.intermediate_outputs])
        self.assertEqual(hook.describe()["replaced_denoisers"], 1)

    def test_reading_the_pipeline_blocks_shares_the_hook(self) -> None:
        # ``ModularPipeline.blocks`` deep-copies the block tree on every read (the backend reads it after the hooks are
        # set up); the replaced denoiser refers to the hook, which holds the replica and the worker thread
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        copied = copy.deepcopy(components._blocks)
        self.assertIs(copied.sub_blocks["denoiser"].parallel, hook)

    def test_a_second_sample_after_reset_is_the_plain_loop(self) -> None:
        components, (hook,) = install(STEPS, tiny_transformer(), **TWO)
        denoise(components, STEPS)
        hook.reset()
        second = Case(rows=3, cols=5, text=7, negative=2)
        self.assertTrue(torch.equal(denoise(components, STEPS, second), plain(second)))

    def test_with_the_mode_cache_on_both_copies(self) -> None:
        components, hooks = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE, **TWO)
        self.assertEqual([h.key for h in hooks], ["f3_branch_parallel", "f3_mode_cache"])
        cache_hook = hooks[1]
        self.assertTrue(torch.equal(denoise(components, STEPS), plain()))
        primary, replica = cache_hook.caches
        self.assertEqual({branch for branch, _, _ in primary.entries}, {"cond"})
        self.assertEqual({branch for branch, _, _ in replica.entries}, {"uncond"})
        metrics = cache_hook.sample_metrics(None)["f3_mode_cache"]
        self.assertEqual(metrics["reused"]["uncond"], {"text": (STEPS - 1) * 2, "reference": (STEPS - 1) * 2})


@needs_diffusers
class CompileTest(unittest.TestCase):
    """The hook points inductor's cache at the home directory unless TORCHINDUCTOR_CACHE_DIR names a private folder
    (never /tmp). Here it is a folder of this class's own, also where prepare_compiler would re-point a shared one, and
    it is removed afterwards: the compiled kernels stay out of the temp dir and the home directory."""

    @classmethod
    def setUpClass(cls) -> None:
        env_folder(compile_hook.CACHE_ENV, cls.addClassCleanup)

    def test_every_transformer_copy_is_compiled_after_its_blocks_were_wrapped(self) -> None:
        calls = []

        def record(model, **kwargs):
            calls.append((model, sorted({type(m).__name__ for m in model.modules()}), kwargs))
        with on_cpu(), mock.patch.object(Flux3Transformer2DModel, "compile_repeated_blocks", record):
            components, hooks = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE, torch_compile=COMPILE, **TWO)
        self.assertEqual([c[0] for c in calls], [components.transformer, hooks[0].replica])
        for _, names, kwargs in calls:
            self.assertIn("CachedModeBlock", names)
            self.assertEqual(kwargs, {"fullgraph": True, "dynamic": True})

    def test_compiled_blocks_match_eager_and_compile_only_on_the_first_sample(self) -> None:
        torch._dynamo.reset()
        components, hooks = install(STEPS, tiny_transformer(), f3_mode_cache=CACHE, torch_compile=COMPILE)
        compile_step = hooks[-1]
        results = []
        for case in (Case(), Case(rows=3, cols=5, text=7, negative=2), Case()):
            for hook in hooks:
                hook.reset()
            latents = denoise(components, STEPS, case)
            results.append((case, latents, compile_step.sample_metrics(None)["torch_compile"]["graphs_compiled"]))
        first, second, third = results
        self.assertGreater(first[2], 0)
        self.assertEqual((second[2], third[2]), (0, 0))  # a new shape reuses the dynamic-shape graphs
        for case, latents, _ in results:
            self.assertTrue(torch.allclose(latents, plain(case), atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.equal(first[1], third[1]))


if __name__ == "__main__":
    unittest.main()
