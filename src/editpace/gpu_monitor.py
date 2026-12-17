from __future__ import annotations

import subprocess
import threading
import time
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
        self._errors: list[str] = []

    def _query_used_mib(self) -> int:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                self.physical_device,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # A comma-separated device list reports one line per GPU; track their sum.
        return sum(int(line.strip()) for line in result.stdout.strip().splitlines())

    def sample_now(self) -> int:
        used_mib = self._query_used_mib()
        with self._lock:
            self._last_used_mib = used_mib
            self._overall_peak = max(self._overall_peak, used_mib)
            self._phase_peaks[self._phase] = max(self._phase_peaks[self._phase], used_mib)
        return used_mib

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase
            self._phase_peaks.setdefault(phase, 0)
        self.sample_now()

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
                "errors": list(self._errors),
            }
