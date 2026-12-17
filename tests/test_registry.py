"""Every registered variant builds, passes the preflight and keeps the rules of the registry."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "editpace"
sys.path.insert(0, str(PACKAGE.parent))

from editpace.toolkit.method import (  # noqa: E402
    ConfigMethod, Variant, all_methods, build_config, config_hash, get_variant, register, unregister,
)
from editpace.toolkit.models import MODELS, get_model  # noqa: E402
from editpace.toolkit.taxonomy import categories, label, tags  # noqa: E402
from editpace.toolkit.validate import preflight  # noqa: E402


def every_variant():
    for name, method in all_methods().items():
        for variant in method.variants:
            yield f"{name}:{variant.name}", method, variant


class RegistryTest(unittest.TestCase):
    def test_every_variant_passes_the_preflight(self) -> None:
        for ref, method, variant in every_variant():
            with self.subTest(ref):
                self.assertEqual([i for i in preflight(method, variant) if i.kind != "not_checked"], [])

    def test_every_config_has_its_own_hash(self) -> None:
        seen: dict[str, str] = {}
        for ref, method, variant in every_variant():
            digest = config_hash(build_config(method, variant))
            self.assertNotIn(digest, seen, f"{ref} and {seen.get(digest)}")
            seen[digest] = ref

    def test_no_config_holds_a_path_of_one_machine(self) -> None:
        for ref, method, variant in every_variant():
            with self.subTest(ref):
                self.assertIsNone(re.search(r'"[/~]', json.dumps(build_config(method, variant))))

    def test_every_model_has_its_reference_and_a_step_reduction_line(self) -> None:
        for name, line in (("qwen", "uniform_steps"), ("qwen21", "q21_steps"), ("flux3", "f3_steps"),
                           ("flux_base", "fluxb_steps")):
            with self.subTest(name):
                method, variant = get_variant(get_model(name).reference)
                self.assertEqual((method.model, categories(build_config(method, variant), name)), (name, frozenset()))
                for point in all_methods()[line].variants:
                    self.assertEqual(categories(build_config(all_methods()[line], point), name), {"steps"})
        self.assertEqual(set(MODELS), {"qwen", "qwen21", "flux3", "flux_base", "flux"})

    def test_the_text_of_every_method_is_english(self) -> None:
        for name, method in all_methods().items():
            with self.subTest(name):
                text = json.dumps([method.title, method.paper, method.formula_notes, method.diagram], ensure_ascii=False)
                self.assertIsNone(re.search("[　-鿿＀-￯]", text))

    def test_categories_are_read_from_the_config(self) -> None:
        for ref, expected in (("d0:default", "cat=- base=-"), ("teacache:t010", "cat=cache base=-"),
                              ("category_omni:teacache_s16", "cat=steps+cache base=compile+int8"),
                              ("control:no_cfg", "cat=guidance base=-"),
                              ("cfg_parallel:default", "cat=- base=parallel"),
                              ("q21_solver:unipc_e8", "cat=steps base=-"),
                              ("q21_fbcache:passthrough", "cat=- base=-"),  # a threshold of 0 switches it off
                              ("f3_guidance:first10", "cat=guidance base=-"),
                              ("f3_stack:s8_compile_cache", "cat=steps base=compile+mode_cache")):
            with self.subTest(ref):
                method, variant = get_variant(ref)
                self.assertEqual(label(tags(build_config(method, variant), method.model)), expected)


class RegisterTest(unittest.TestCase):
    def declare(self, **attributes):
        body = {"name": "tk_probe", "title": "Probe", "paper": "-", "axis": "model", "backend": "vllm_omni",
                "variants": (Variant("one", {"sampling_params": {"num_inference_steps": 7}}, representative=True),)}
        self.addCleanup(unregister, "tk_probe")
        return register(type("Probe", (ConfigMethod,), {**body, **attributes}))

    def test_a_new_method_needs_only_its_class(self) -> None:
        self.declare()
        config = build_config(*get_variant("tk_probe"))
        self.assertEqual(config["sampling_params"]["num_inference_steps"], 7)
        self.assertEqual(config["toolkit"]["method"], "tk_probe")

    def test_a_wrong_declaration_is_refused(self) -> None:
        one = Variant("one", representative=True)
        for attributes, message in (({"axis": "speed"}, "axis"), ({"backend": "tensorrt"}, "backend"),
                                    ({"model": "sdxl"}, "model"), ({"factors": ("X",)}, "factors"),
                                    ({"variants": ()}, "non-empty"), ({"variants": (one, one)}, "unique"),
                                    ({"variants": (Variant("one"),)}, "representative")):
            with self.subTest(attributes), self.assertRaisesRegex(ValueError, message):
                self.declare(**attributes)

    def test_changing_a_parameter_changes_the_hash(self) -> None:
        self.declare()
        before = config_hash(build_config(*get_variant("tk_probe")))
        unregister("tk_probe")
        self.declare(variants=(Variant("one", {"sampling_params": {"num_inference_steps": 8}}, representative=True),))
        self.assertNotEqual(config_hash(build_config(*get_variant("tk_probe"))), before)


if __name__ == "__main__":
    unittest.main()
