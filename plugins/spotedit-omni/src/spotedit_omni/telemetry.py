from __future__ import annotations

import json
from pathlib import Path
import time

import torch


class StepTimer:
    """CUDA event timing is opt-in; synchronize once when collecting the request."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.entries = []

    def start(self):
        if not self.enabled:
            return None
        if torch.cuda.is_available():
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def stop(self, row, name, start):
        if start is None:
            return
        if isinstance(start, float):
            row[name] = time.perf_counter()-start
        else:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.entries.append((row,name,start,end))

    def collect(self):
        if self.entries:
            torch.cuda.synchronize()
        for row,name,start,end in self.entries:
            row[name] = start.elapsed_time(end)/1000


def write_telemetry(path, data):
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    temporary.replace(target)
