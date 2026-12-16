"""The ``editpace`` command: what it prints and its exit codes."""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from editpace.cli import main  # noqa: E402
from editpace.toolkit.paths import artifacts_root, resolve_model  # noqa: E402


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CommandTest(unittest.TestCase):
    def test_list_filters(self) -> None:
        code, out, _ = run("list", "--model", "flux3", "--category", "guidance")
        self.assertEqual(code, 0)
        self.assertIn("f3_guidance  [flux3, model, diffusers_flux3]", out)
        self.assertNotIn("f3_steps", out)
        self.assertNotIn("teacache", out)
        two = run("list", "--model", "qwen", "--min-categories", "2")[1]
        self.assertIn("teacache_s16", two)
        self.assertNotIn("uniform_steps", two)
        self.assertNotIn("_c2_", run("list", "--category", "cache", "--exclude", "parallel")[1])

    def test_show(self) -> None:
        code, out, _ = run("show", "category_omni:teacache_s16")
        self.assertEqual(code, 0)
        self.assertIn("base chain: configs/qwen/v0.json -> combo_compile_steps:s20 -> steps_omni_stack:s16_c1_int8 "
                      "-> category_omni:teacache_s16", out)
        self.assertIn("preflight: no issues", out)

    def test_diff(self) -> None:
        out = run("diff", "teacache:t010", "teacache:t020")[1]
        self.assertIn("~ backend_kwargs.cache_config.rel_l1_thresh: 0.1 -> 0.2", out)

    def test_compose(self) -> None:
        code, out, _ = run("compose", "--steps", "16", "--cache", "teacache:t010", "--against",
                           "category_omni:teacache_s16")
        self.assertEqual(code, 0)
        self.assertIn("same hash as category_omni:teacache_s16: yes", out)
        self.assertIn('stack("candidate", steps=16, cache="teacache:t010")', out)
        code, out, _ = run("compose", "--model", "flux3", "--steps", "8", "--guidance", "0.5", "--cache",
                           "f3_fbcache:t020")
        self.assertEqual(code, 1)  # the preflight refuses the pair
        self.assertIn("cannot be combined", out)
        code, _, err = run("compose", "--steps", "17", "--cache", "teacache:t010")
        self.assertEqual((code, "no step-curve point" in err), (2, True))
        self.assertEqual(run("compose", "--steps", "16", "--cache", "{not json")[0], 2)

    def test_check_and_matrix(self) -> None:
        code, out, _ = run("check", "--method", "teacache,f3_stack:s8_compile")
        self.assertEqual((code, out), (0, "checked 4 variants: no issues\n"))
        self.assertIn("| teacache | 3 · cache · - |  |  |", run("matrix")[1])

    def test_a_wrong_name_exits_2_and_suggests_the_right_one(self) -> None:
        for argv, hint in ((("show", "teacach"), "teacache"), (("show", "teacache:t01"), "t010"),
                           (("list", "--family", "fbcach"), "fbcache"), (("list", "--category", "cach"), "cache"),
                           (("check", "--method", "f3_step"), "f3_steps")):
            with self.subTest(argv):
                code, _, err = run(*argv)
                self.assertEqual((code, f"did you mean {hint}" in err), (2, True), err)

    def test_the_module_runs_without_any_package_besides_python(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([sys.executable, "-S", "-B", "-m", "editpace", "check", "--method", "d0"], cwd=folder,
                                  env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (0, "checked 2 variants: no issues\n"), done.stderr)


class PathsTest(unittest.TestCase):
    def test_a_downloaded_model_is_used_when_it_is_there(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "Qwen-Image-2.1").mkdir()
            found = {"EDITPACE_MODELS": folder}
            self.assertEqual(resolve_model("Qwen/Qwen-Image-2.1", found), str(Path(folder) / "Qwen-Image-2.1"))
            self.assertEqual(resolve_model("Qwen/Qwen-Image-Edit-2511", found), "Qwen/Qwen-Image-Edit-2511")
        self.assertEqual(resolve_model("Qwen/Qwen-Image-2.1", {}), "Qwen/Qwen-Image-2.1")

    def test_the_artifacts_folder(self) -> None:
        self.assertEqual(artifacts_root({"EDITPACE_ARTIFACTS": "/elsewhere"}), Path("/elsewhere"))
        with mock.patch("pathlib.Path.cwd", return_value=Path("/work")):
            self.assertEqual(artifacts_root({}), Path("/work/artifacts"))


if __name__ == "__main__":
    unittest.main()
