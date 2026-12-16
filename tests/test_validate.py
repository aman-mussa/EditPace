"""The preflight finds what a run would otherwise find out on the GPU, or never."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editpace.toolkit.method import build_config, get_variant  # noqa: E402
from editpace.toolkit.validate import OMNI_CACHE_FIELDS, check_config  # noqa: E402


def edited(ref: str, **changes):
    """The built config of ``ref`` with dotted keys (``a__b``) set."""
    method, variant = get_variant(ref)
    config = build_config(method, variant)
    for path, value in changes.items():
        *parents, last = path.split("__")
        node = config
        for parent in parents:
            node = node[parent]
        node[last] = value
    return config, method.model


class PreflightTest(unittest.TestCase):
    def assert_issue(self, kind: str, where: str, ref: str, **changes) -> str:
        config, model = edited(ref, **changes)
        before = copy.deepcopy(config)
        issues = check_config(config, model)
        self.assertEqual(config, before)  # never changed
        found = [i for i in issues if i.kind == kind and where in i.where]
        self.assertTrue(found, f"no {kind} at {where}: {[str(i) for i in issues]}")
        return found[0].message

    def test_a_misspelt_section_is_named(self) -> None:
        message = self.assert_issue("unknown_key", "flow_solvr", "q21_steps:s10", flow_solvr={"name": "unipc"})
        self.assertIn("did you mean 'flow_solver'", message)

    def test_a_section_of_another_model(self) -> None:
        self.assert_issue("wrong_model", "q21_cache", "teacache:t010", q21_cache={"kind": "first_block"})
        self.assert_issue("wrong_model", "f3_cache", "q21_d0:default", f3_cache={"kind": "first_block"})

    def test_a_misspelt_field(self) -> None:
        self.assert_issue("unknown_field", "cache_config.rel_l1_tresh", "teacache:t010",
                          backend_kwargs__cache_config__rel_l1_tresh=0.1)
        self.assert_issue("unknown_field", "sampling_params.cfg_scale", "d0:default", sampling_params__cfg_scale=4.0)
        self.assert_issue("unknown_field", "q21_cache.treshold", "q21_fbcache:t020", q21_cache__treshold=0.1)

    def test_what_a_backend_refuses(self) -> None:
        self.assert_issue("refused", "cache_backend", "teacache:t010", backend_kwargs__cache_backend="teacache")
        self.assert_issue("refused", "gpu layout", "cfg_parallel:default", backend_kwargs__num_gpus=1)
        self.assert_issue("refused", "check_cache_with_cfg_parallel", "cache_dit:conservative",
                          backend_kwargs__num_gpus=2, backend_kwargs__parallel_config={"cfg_parallel_size": 2})
        self.assert_issue("refused", "contract", "d0:default", batch_size=2)
        self.assert_issue("refused", "backend_kwargs", "f3_d0:default", backend_kwargs__torch_dtype="float16")
        self.assert_issue("refused", "hooks_for", "q21_solver:unipc_e8",
                          q21_cache={"kind": "first_block", "threshold": 0.1})

    def test_odd_shapes_are_reported_not_raised(self) -> None:
        for config, model in (([], "qwen"), ({}, "qwen"), ({"backend": "vllm_omni"}, "qwen"), ({}, "sdxl"),
                              ({"backend": "vllm_omni", "backend_kwargs": 3}, "qwen")):
            with self.subTest(config=config, model=model):
                self.assertTrue(any(i.kind == "refused" for i in check_config(config, model)))

    def test_the_cache_field_names_are_those_of_the_installed_vllm_omni(self) -> None:
        try:
            from vllm_omni.diffusion.data import DiffusionCacheConfig
        except ImportError:
            self.skipTest("vllm_omni is not installed here")
        import dataclasses

        self.assertEqual({f.name for f in dataclasses.fields(DiffusionCacheConfig) if not f.name.startswith("_")},
                         set(OMNI_CACHE_FIELDS))


if __name__ == "__main__":
    unittest.main()
