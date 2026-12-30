"""stack() builds what a hand-written variant holds, and refuses what it cannot build cleanly."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editpace.toolkit.method import all_methods, build_config, get_variant  # noqa: E402
from editpace.toolkit.taxonomy import categories  # noqa: E402
from editpace.toolkit.stack import (  # noqa: E402
    build, copy_part, curve_points, guidance_ranges, registered_twins, stack,
)


class RebuildTest(unittest.TestCase):
    def test_a_stack_equals_the_registered_variant_made_of_the_same_parts(self) -> None:
        for ref, kwargs in (
                ("category_omni:teacache_s16", {"steps": 16, "cache": "teacache:t010"}),
                ("category_omni:cachedit_s20", {"steps": 20, "cache": "cache_dit:conservative"}),
                ("category_omni:taylorseer_s16", {"steps": 16, "cache": "taylorseer:default"}),
                ("cache_omni_stack:s12_c2_teacache", {"base": "combo_stack:s12", "cache": "teacache:t010"})):
            with self.subTest(ref):
                method, variant = get_variant(ref)
                self.assertEqual(stack(variant.name, representative=variant.representative, **kwargs), variant)

    def test_four_categories_from_named_parts(self) -> None:
        ref = "stack_omni:s16_first8_taylorseer_rr_p05c20"
        built = build(stack("probe", steps=16, guidance=0.5, cache="taylorseer:default", token=ref))
        self.assertIn(ref, registered_twins(built, "qwen"))
        self.assertEqual(categories(built, "qwen"), {"steps", "cache", "guidance", "token"})

    def test_guidance_on_flux3(self) -> None:
        variant = stack("probe", model="flux3", steps=20, guidance=0.5)
        config = build(variant)
        self.assertEqual(variant.base, "f3_steps:s20")
        self.assertEqual(config["guidance_schedule"], {"guided_ranges": [[0, 10]]})

    def test_the_default_line_is_the_compiled_int8_one(self) -> None:
        self.assertEqual(curve_points("qwen", "vllm_omni"), (6, 8, 10, 12, 14, 16, 20, 40))
        self.assertEqual(curve_points("qwen", "diffusers"), (*range(6, 31), 33))
        self.assertEqual(stack("x", steps=16, cache="teacache:t010").base, "steps_omni_stack:s16_c1_int8")

    def test_copy_part_takes_only_the_parts_keys(self) -> None:
        part = copy_part("category_omni:cachedit_s16", "cache")
        self.assertEqual(set(part), {"backend_kwargs"})
        self.assertEqual(set(part["backend_kwargs"]), {"cache_backend", "cache_config", "enable_cache_dit_summary"})

    def test_a_twin_is_found(self) -> None:
        config = build(stack("other_name", steps=16, cache="teacache:t010"))
        self.assertEqual(registered_twins(config, "qwen"), ["category_omni:teacache_s16"])


class RefusalTest(unittest.TestCase):
    def test_what_stack_refuses(self) -> None:
        for kwargs, message in (
                ({"steps": 17, "cache": "teacache:t010"}, "no step-curve point"),
                ({"steps": 16}, "nothing to stack"),
                ({"cache": "teacache:t010"}, "give steps="),
                ({"steps": 0, "cache": "teacache:t010"}, "positive"),
                ({"steps": 16, "cache": "teacache"}, "method:variant"),
                ({"steps": 16, "cache": "teacache:t999"}, "no variant"),
                ({"steps": 16, "cache": "steps:s20"}, "sets no cache key"),
                ({"steps": 16, "cache": "q21_fbcache:t020"}, "same model and backend"),
                ({"steps": 16, "cache": {"backend_kwargs": {"num_gpus": 2}}}, "not a cache key"),
                ({"base": "category_omni:teacache_s16", "cache": "cache_dit:conservative"}, "already sets"),
                ({"steps": 10, "model": "qwen21", "guidance": 0.5}, "no guidance section"),
                ({"steps": 10, "model": "sdxl", "guidance": 0.5}, "unknown model")):
            with self.subTest(kwargs), self.assertRaisesRegex(ValueError, message):
                stack("probe", **kwargs)

    def test_guidance_counts_steps_of_the_stacks_own_grid(self) -> None:
        self.assertEqual(guidance_ranges(0.5, 16), [[0, 8]])
        self.assertEqual(guidance_ranges(Fraction(1, 4), 40), [[0, 10]])
        self.assertEqual(guidance_ranges(lambda n: [[1, n // 2]], 20), [[1, 10]])
        for bad in (0.0, 1.0, float("nan"), 8, True, 0.01, lambda n: [[0, n]], lambda n: [[0, n + 1]], "half"):
            with self.subTest(bad), self.assertRaises(ValueError):
                guidance_ranges(bad, 16)

    def test_nothing_is_registered(self) -> None:
        before = set(all_methods())
        build(stack("probe", steps=16, cache="teacache:t010"), "tk_not_registered")
        self.assertEqual(set(all_methods()), before)

    def test_a_built_config_is_a_fresh_copy(self) -> None:
        method, variant = get_variant("teacache:t010")
        build_config(method, variant)["backend_kwargs"]["cache_config"]["rel_l1_thresh"] = 9
        self.assertEqual(build_config(method, variant)["backend_kwargs"]["cache_config"]["rel_l1_thresh"], 0.1)


if __name__ == "__main__":
    unittest.main()
