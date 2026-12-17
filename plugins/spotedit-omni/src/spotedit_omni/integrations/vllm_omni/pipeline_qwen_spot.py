from __future__ import annotations

import json
import os
import time

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import (
    QwenImageEditPlusPipeline,
    # Not used here: plugin.py registers this module with vLLM-Omni, whose registry looks these two up by name in it.
    get_qwen_image_edit_plus_pre_process_func,  # noqa: F401
    get_qwen_image_edit_plus_post_process_func,  # noqa: F401
)

from ...engine import SpotDenoiseMixin
from ...config import SpotEditConfig
from ...state import RequestState
from ...telemetry import write_telemetry
from .transformer_qwen_spot import TransformerAdapter


class SpotQwenImageEditPlusPipeline(SpotDenoiseMixin, QwenImageEditPlusPipeline):
    def __init__(self, *, od_config, prefix=""):
        super().__init__(od_config=od_config, prefix=prefix)
        self.spot_config = SpotEditConfig.from_dict(json.loads(os.environ["SPOTEDIT_OMNI_CONFIG"]))
        self.spot_state = RequestState()
        self.spot_report = None
        parallel = self.transformer.parallel_config
        for name in ("sequence_parallel_size", "tensor_parallel_size", "cfg_parallel_size"):
            if getattr(parallel, name, 1) != 1:
                raise ValueError("SpotEdit v0.1 requires single-device execution")
        self.spot_adapter = TransformerAdapter(self.transformer, self.spot_state, self.spot_config)

    def forward(self, req):
        if len(req.prompts) != 1:
            raise ValueError("SpotEdit v0.1 supports exactly one request")
        self.spot_state.clear()
        self.spot_state.steps = []
        self.spot_report = {"schema_version": 1, "status": "running", "config": self.spot_config.to_dict()}
        trace = (getattr(req.sampling_params, "extra_args", None) or {}).get("spotedit_trace_path")
        started = time.perf_counter()
        try:
            result = super().forward(req)
            self.spot_report["status"] = "passed"
            return result
        except Exception as error:
            self.spot_report.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self.spot_report["pipeline_wall_seconds"] = time.perf_counter()-started
            self.spot_report["steps"] = self.spot_state.steps
            self.spot_report["cache_bytes"] = max(
                self.spot_report.get("cache_bytes", 0), self.spot_state.cache_bytes()
            )
            self.spot_state.clear()
            self._current_timestep = None
            write_telemetry(trace, self.spot_report)
