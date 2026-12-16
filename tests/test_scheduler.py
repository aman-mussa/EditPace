from __future__ import annotations

import shutil
import sys
import tempfile
import os
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.toolkit import runs  # noqa: E402
from editpace.toolkit.gpus import GpuState  # noqa: E402
from editpace.toolkit.runner import Scheduler, launch_command  # noqa: E402


def setUpModule() -> None:
    patch = mock.patch.dict(os.environ, {"EDITPACE_SHARED_GPUS": "1"})  # the rule for a machine shared with others
    patch.start()
    unittest.addModuleCleanup(patch.stop)


class Handle:
    def __init__(self) -> None:
        self.code = None

    def poll(self):
        return self.code


def free(*busy: int, foreign: dict[int, str] | None = None) -> dict[int, GpuState]:
    foreign = foreign or {}
    return {g: GpuState(used_mib=60000 if g in busy else 1, foreign_users={foreign[g]} if g in foreign else set())
            for g in range(4)}


NEEDS = {"wide": 4}


def record(name: str) -> runs.RunRecord:
    return runs.RunRecord(run_id=f"screen/{name}/v-x", method=name, variant="v", split="screen", config_hash="x",
                          config_path="c.json", run_dir=f"/tmp/{name}", record_dir=f"/tmp/{name}", gpus=())


class SchedulerTest(unittest.TestCase):
    def make(self, states, gpus=(0, 1, 2, 3)):
        launched = []
        sequence = iter(states)
        last = {}

        def query():
            nonlocal last
            last = next(sequence, last)
            return last

        def launch(rec, assigned):
            launched.append((rec.method, assigned))
            return Handle()

        scheduler = Scheduler(gpus, launch=launch, query=query, save=lambda r: None,
                              gpus_needed=lambda r: NEEDS.get(r.method, 1))
        return scheduler, launched

    def test_foreign_process_blocks_gpu(self) -> None:
        scheduler, launched = self.make([free(foreign={2: "sunyanxiao"})] * 6, gpus=(0, 1, 2))
        scheduler.submit([record("a"), record("b"), record("c")])
        for _ in range(4):
            scheduler.step()
        used = {gpu for _, assigned in launched for gpu in assigned}
        self.assertNotIn(2, used)
        self.assertEqual(len(launched), 2)
        self.assertEqual(len(scheduler.queue), 1)

    def test_multi_gpu_waits_for_all_free_twice(self) -> None:
        scheduler, launched = self.make([free(3), free(), free(), free()])
        scheduler.submit([record("wide")])
        scheduler.step()
        scheduler.step()
        self.assertEqual(launched, [])
        scheduler.step()
        self.assertEqual(launched, [("wide", (0, 1, 2, 3))])

    def test_one_job_per_gpu(self) -> None:
        scheduler, launched = self.make([free()] * 6, gpus=(0,))
        scheduler.submit([record("a"), record("b")])
        for _ in range(4):
            scheduler.step()
        self.assertEqual(len(launched), 1)

    def test_gpus_are_not_polled_without_queued_work(self) -> None:
        calls = []
        scheduler = Scheduler((0, 1), launch=lambda r, a: Handle(), query=lambda: calls.append(1) or free(),
                              save=lambda r: None, gpus_needed=lambda r: 2)
        scheduler.step()
        self.assertEqual(calls, [])
        scheduler.submit([record("wide2")])
        scheduler.step()
        scheduler.step()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(scheduler.running), 1)
        scheduler.step()  # queue empty, both GPUs ours
        self.assertEqual(len(calls), 2)


class NvidiaSmiStateTest(unittest.TestCase):
    def test_owners_come_from_one_ps_call(self) -> None:
        from unittest import mock

        from editpace.toolkit import gpus

        outputs = {
            "--query-gpu=index,uuid,memory.used": "0, GPU-a, 60000\n1, GPU-b, 1\n",
            "--query-compute-apps=gpu_uuid,pid": "GPU-a, 11\nGPU-a, 12\n",
        }
        calls = []

        def run(*args):
            calls.append(args)
            if args[0] == "ps":
                return "   11 sunyanxiao\n   12 me\n"
            return outputs[args[1]]

        with mock.patch.object(gpus, "_run", side_effect=run), mock.patch.object(gpus.getpass, "getuser",
                                                                                 return_value="me"):
            state = gpus.nvidia_smi_state()
        self.assertEqual(state[0], GpuState(60000, {"sunyanxiao"}))
        self.assertEqual(state[1], GpuState(1, set()))
        self.assertEqual(sum(c[0] == "ps" for c in calls), 1)

    def test_unresolvable_owner_counts_as_foreign(self) -> None:
        from unittest import mock

        from editpace.toolkit import gpus

        def run(*args):
            if args[0] == "ps":
                return ""  # hidden or already gone: we cannot tell whose it is
            return {"--query-gpu=index,uuid,memory.used": "0, GPU-a, 300\n",
                    "--query-compute-apps=gpu_uuid,pid": "GPU-a, 77\n"}[args[1]]

        with mock.patch.object(gpus, "_run", side_effect=run):
            state = gpus.nvidia_smi_state()
        self.assertFalse(gpus.is_free(state, 0))


class ToolkitLockTest(unittest.TestCase):
    def test_second_command_is_refused_while_one_holds_the_lock(self) -> None:
        from editpace.toolkit.runner import toolkit_lock

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = tmp / "toolkit.lock"
        with toolkit_lock(path):
            with self.assertRaisesRegex(RuntimeError, "another toolkit command"):
                with toolkit_lock(path):
                    pass
        with toolkit_lock(path):  # released afterwards
            pass




class LaunchCommandTest(unittest.TestCase):
    def test_resumed_run_passes_resume_flag(self) -> None:
        rec = runs.RunRecord(run_id="screen/m/v-x", method="m", variant="v", split="screen", config_hash="x",
                             config_path="/tmp/c.json", run_dir="/tmp/r", record_dir="/tmp/r", gpus=(), resumed=True)
        argv, env = launch_command(rec, (0, 1))
        self.assertIn("--resume", argv)
        self.assertEqual(argv[argv.index("--split") + 1], "screen")
        self.assertEqual(argv[argv.index("--warmup-runs") + 1], "1")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertNotIn("--limit", argv)

    def test_drift_record_is_limited_to_8_samples(self) -> None:
        rec = runs.RunRecord(run_id="screen/d0/default-x-drift-20261028", method="d0", variant="default",
                             split="screen", config_hash="x", config_path="/tmp/c.json", run_dir="/tmp/r",
                             record_dir="/tmp/r", gpus=(), limit=8)
        argv, _ = launch_command(rec, (0,))
        self.assertEqual(argv[argv.index("--limit") + 1], "8")




if __name__ == "__main__":
    unittest.main()
