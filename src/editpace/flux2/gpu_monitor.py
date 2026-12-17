from __future__ import annotations

import subprocess
import threading
import time
import os
from collections import defaultdict
from typing import Any


class GpuMemoryMonitor:
    """Poll device-wide memory so child-process allocations are included."""

    def __init__(self, physical_device: str, interval_seconds: float = 0.25) -> None:
        self.physical_device = physical_device
        self.interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._phase = "setup"
        self._phase_peaks: dict[str, int] = defaultdict(int)
        self._overall_peak = 0
        self._last_used_mib: int | None = None
        self._power_sum_watts = 0.0
        self._power_samples = 0
        self._power_peak_watts = 0.0
        self._phase_energy_joules: dict[str, float] = defaultdict(float)
        self._last_power_sample: tuple[float, float, str] | None = None
        self._root_pid = os.getpid()
        self._compute_pids: set[int] = set()
        self._owned_compute_pids: set[int] = set()
        self._foreign_compute_pids: set[int] = set()
        self._errors: list[str] = []

    def _belongs_to_benchmark(self, pid: int) -> bool:
        current = pid
        seen = set()
        while current > 1 and current not in seen:
            if current == self._root_pid:
                return True
            seen.add(current)
            try:
                status = open(f"/proc/{current}/status", encoding="utf-8").read()
                parent_line = next(
                    line for line in status.splitlines() if line.startswith("PPid:")
                )
                current = int(parent_line.split()[1])
            except (FileNotFoundError, PermissionError, StopIteration, ValueError):
                return False
        return False

    def _query_compute_pids(self) -> set[int]:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
                "-i",
                self.physical_device,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return {
            int(line.strip())
            for line in result.stdout.splitlines()
            if line.strip().isdigit()
        }

    def _query_stats(self) -> tuple[int, float | None]:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,power.draw",
                "--format=csv,noheader,nounits",
                "-i",
                self.physical_device,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # A comma-separated device list (a two-GPU run) reports one line per GPU: sum memory and power.
        used, powers = 0, []
        for line in result.stdout.strip().splitlines():
            fields = [part.strip() for part in line.split(",")]
            used += int(fields[0])
            try:
                powers.append(float(fields[1]))
            except (IndexError, ValueError):
                powers.append(None)
        power = None if not powers or None in powers else sum(powers)
        return used, power

    def sample_now(self) -> int:
        used_mib, power_watts = self._query_stats()
        compute_pids = self._query_compute_pids()
        newly_owned = {
            pid for pid in compute_pids if self._belongs_to_benchmark(pid)
        }
        # A spawned worker can be reparented while the engine is shutting down.
        # Once its ancestry has established ownership, keep trusting that PID
        # for this monitor's lifetime instead of reporting a cleanup race.
        with self._lock:
            self._owned_compute_pids.update(newly_owned)
            owned_compute_pids = set(self._owned_compute_pids)
        foreign_pids = {
            pid for pid in compute_pids if pid not in owned_compute_pids
        }
        sampled_at = time.monotonic()
        with self._lock:
            self._last_used_mib = used_mib
            self._overall_peak = max(self._overall_peak, used_mib)
            self._phase_peaks[self._phase] = max(self._phase_peaks[self._phase], used_mib)
            self._compute_pids.update(compute_pids)
            self._foreign_compute_pids.update(foreign_pids)
            if power_watts is not None:
                self._power_sum_watts += power_watts
                self._power_samples += 1
                self._power_peak_watts = max(self._power_peak_watts, power_watts)
                if self._last_power_sample is not None:
                    previous_at, previous_power, previous_phase = self._last_power_sample
                    self._phase_energy_joules[previous_phase] += (
                        (previous_power + power_watts) * 0.5
                        * max(0.0, sampled_at - previous_at)
                    )
                self._last_power_sample = (sampled_at, power_watts, self._phase)
        return used_mib

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase
            self._phase_peaks.setdefault(phase, 0)
        self.sample_now()

    def assert_isolated(self) -> None:
        with self._lock:
            foreign = sorted(self._foreign_compute_pids)
        if foreign:
            raise RuntimeError(
                f"Foreign GPU compute processes overlapped the benchmark: {foreign}"
            )

    def start(self) -> int:
        initial = self.sample_now()
        self._thread = threading.Thread(target=self._poll, name="gpu-memory-monitor", daemon=True)
        self._thread.start()
        return initial

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.sample_now()
            except Exception as error:  # monitoring errors are reported in metadata
                with self._lock:
                    message = f"{type(error).__name__}: {error}"
                    if not self._errors or self._errors[-1] != message:
                        self._errors.append(message)

    def wait_until_at_most(self, limit_mib: int, timeout_seconds: float) -> tuple[bool, int]:
        deadline = time.monotonic() + timeout_seconds
        current = self.sample_now()
        while current > limit_mib and time.monotonic() < deadline:
            time.sleep(min(self.interval_seconds, 0.5))
            current = self.sample_now()
        return current <= limit_mib, current

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        try:
            self.sample_now()
        except Exception as error:
            self._errors.append(f"{type(error).__name__}: {error}")
        with self._lock:
            return {
                "physical_device_token": self.physical_device,
                "poll_interval_seconds": self.interval_seconds,
                "overall_peak_mib": self._overall_peak,
                "phase_peak_mib": dict(self._phase_peaks),
                "last_used_mib": self._last_used_mib,
                "power_watts": {
                    "sample_count": self._power_samples,
                    "mean": self._power_sum_watts / self._power_samples
                    if self._power_samples
                    else None,
                    "peak": self._power_peak_watts if self._power_samples else None,
                },
                "phase_energy_joules": dict(self._phase_energy_joules),
                "observed_compute_pids": sorted(self._compute_pids),
                "owned_compute_pids": sorted(self._owned_compute_pids),
                "foreign_compute_pids": sorted(self._foreign_compute_pids),
                "isolation_ok": not self._foreign_compute_pids,
                "errors": list(self._errors),
            }
