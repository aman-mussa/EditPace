"""Run provenance (toolkit/provenance.py): what each launch of a run records in provenance.json."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.toolkit import provenance, runner  # noqa: E402
from editpace.toolkit.runs import RECORD_FILE  # noqa: E402

SMI = "0, NVIDIA A800-SXM4-80GB, 570.86.15, 81920\n1, NVIDIA A800-SXM4-80GB, 570.86.15, 81920\n"


def fake_run(outputs: dict[str, str]):
    """A runner that answers by the command's first word, and fails for any command not in ``outputs``."""
    def run(argv: list[str]) -> str:
        if argv[0] not in outputs:
            raise FileNotFoundError(argv[0])
        return outputs[argv[0]]
    return run


class PartsTest(unittest.TestCase):
    def test_the_probe_reads_package_versions_from_the_given_interpreter(self) -> None:
        found = provenance.probe(sys.executable)
        self.assertEqual(found["python"], ".".join(map(str, sys.version_info[:3])))
        self.assertEqual(sorted(found["packages"]), sorted(provenance.PACKAGES))
        self.assertTrue(all(value is None or isinstance(value, str) for value in found["packages"].values()))

    def test_a_probe_that_fails_is_recorded_not_raised(self) -> None:
        self.assertIn("error", provenance.probe(str(Path(tempfile.gettempdir()) / "no-such-python")))

    def test_git_state_names_the_full_commit_and_the_changed_tracked_files(self) -> None:
        state = provenance.git_state(run=lambda argv: " M src/a.py\nM  src/b.py\n" if "status" in argv else "0123abc\n")
        self.assertEqual(state["git_commit_full"], "0123abc")
        self.assertEqual((state["git_dirty"], state["dirty_paths"], state["dirty_count"]),
                         (True, ["src/a.py", "src/b.py"], 2))
        clean = provenance.git_state(run=lambda argv: "" if "status" in argv else "0123abc\n")
        self.assertEqual((clean["git_dirty"], clean["dirty_paths"], clean["dirty_count"]), (False, [], 0))
        self.assertEqual(provenance.git_state(run=fake_run({}))["git_commit_full"], "unknown")

    def test_only_the_job_gpus_are_listed(self) -> None:
        self.assertEqual(provenance.gpu_info((1,), run=fake_run({"nvidia-smi": SMI})),
                         {"devices": [{"index": 1, "name": "NVIDIA A800-SXM4-80GB", "driver": "570.86.15",
                                       "memory_mib": 81920}]})
        self.assertIn("error", provenance.gpu_info((0,), run=fake_run({})))

    def test_the_compile_cache_is_the_one_the_job_uses(self) -> None:
        env = {"TORCHINDUCTOR_CACHE_DIR": "/home/u/.cache/torchinductor", "TMPDIR": "/home/u/tmp/tmpdir"}
        self.assertEqual(provenance.job_paths(env)["torchinductor_cache_dir_effective"], "/home/u/.cache/torchinductor")
        default = provenance.job_paths({"TMPDIR": "/home/u/tmp/tmpdir"})
        self.assertIsNone(default["TORCHINDUCTOR_CACHE_DIR"])
        self.assertTrue(default["torchinductor_cache_dir_effective"].startswith("/home/u/tmp/tmpdir/torchinductor_"))


class RecordLaunchTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def launch(self, commit: str) -> dict:
        run = fake_run({"git": commit, "nvidia-smi": SMI})
        with mock.patch.object(provenance, "probe", return_value={"python": "3.12.13", "packages": {"torch": "2.11"}}):
            return provenance.record_launch(self.dir, "/venvs/imgedit/bin/python", {"TMPDIR": "/home/u/t"}, (0,),
                                            run=run)

    def test_each_launch_adds_an_entry_and_the_first_commit_stays(self) -> None:
        self.launch("aaa\n")
        data = self.launch("bbb\n")  # a resumed run, launched again from a later commit
        self.assertEqual(data, json.loads((self.dir / provenance.FILE).read_text(encoding="utf-8")))
        self.assertEqual((data["schema"], data["first_commit"]), (provenance.SCHEMA, "aaa"))
        self.assertEqual([entry["git"]["git_commit_full"] for entry in data["launches"]], ["aaa", "bbb"])
        entry = data["launches"][1]
        self.assertEqual((entry["interpreter"], entry["gpus"], entry["environment"]["python"]),
                         ("/venvs/imgedit/bin/python", [0], "3.12.13"))
        self.assertEqual(entry["gpu"]["devices"][0]["driver"], "570.86.15")
        self.assertFalse((self.dir / RECORD_FILE).exists())  # toolkit_run.json is not provenance's to write


class LaunchTest(unittest.TestCase):
    def test_the_launch_records_provenance_before_the_job_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = types.SimpleNamespace(record_dir=tmp, model="qwen")
            order = []
            with mock.patch.object(runner, "launch_command", return_value=(["/venv/python", "x"], {"A": "1"})), \
                    mock.patch.object(runner, "record_launch", side_effect=lambda *a, **k: order.append(a)), \
                    mock.patch.object(runner.subprocess, "Popen", side_effect=lambda *a, **k: order.append("popen")):
                runner.launch_benchmark(record, (2,))
            self.assertEqual(order, [(tmp, "/venv/python", {"A": "1"}, (2,)), "popen"])

    def test_a_provenance_failure_is_logged_and_the_job_still_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = types.SimpleNamespace(record_dir=tmp, model="qwen")
            started = []
            with mock.patch.object(runner, "launch_command", return_value=(["/venv/python"], {})), \
                    mock.patch.object(runner, "record_launch", side_effect=OSError("disk full")), \
                    mock.patch.object(runner.subprocess, "Popen", side_effect=lambda *a, **k: started.append(a)):
                runner.launch_benchmark(record, (0,))
            self.assertEqual(len(started), 1)
            log = (Path(tmp) / "run.log").read_text(encoding="utf-8")
            self.assertIn("provenance not recorded: OSError: disk full", log)


class RealRepoTest(unittest.TestCase):
    def test_this_checkout_gives_a_full_commit(self) -> None:
        try:
            subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("not a git checkout")
        self.assertRegex(provenance.git_state()["git_commit_full"], r"^[0-9a-f]{40}$")
        self.assertEqual(os.listdir(tempfile.gettempdir()).count(provenance.FILE), 0)


if __name__ == "__main__":
    unittest.main()
