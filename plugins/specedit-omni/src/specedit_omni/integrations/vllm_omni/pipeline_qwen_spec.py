import json
import os
import time

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import (
    QwenImageEditPlusPipeline,
    # Not used here: plugin.py registers this module with vLLM-Omni, whose registry looks these two up by name in it.
    get_qwen_image_edit_plus_pre_process_func,  # noqa: F401
    get_qwen_image_edit_plus_post_process_func,  # noqa: F401
)
from ...config import SpecEditConfig
from ...engine import SpecDenoiseMixin
from ...telemetry import write_telemetry
from .transformer_qwen_spec import TransformerAdapter


class SpecQwenImageEditPlusPipeline(SpecDenoiseMixin, QwenImageEditPlusPipeline):
    def __init__(self, *, od_config, prefix=""):
        super().__init__(od_config=od_config, prefix=prefix)
        self.spec_config = SpecEditConfig.from_dict(json.loads(os.environ["SPECEDIT_OMNI_CONFIG"]))
        parallel = self.transformer.parallel_config
        if any(getattr(parallel, key, 1) != 1 for key in
               ("sequence_parallel_size", "tensor_parallel_size", "cfg_parallel_size")):
            raise ValueError("SpecEdit v1 requires single-device execution")
        self.spec_adapter = TransformerAdapter(self.transformer)

    def forward(self, req):
        if len(req.prompts) != 1:
            raise ValueError("SpecEdit v1 requires one request")
        self.spec_trace = (getattr(req.sampling_params, "extra_args", None) or {}).get("specedit_trace_path")
        seed = getattr(req.sampling_params, "seed", None)
        if seed is None:
            generator = req.sampling_params.generator
            if isinstance(generator, list):
                generator = generator[0]
            seed = generator.initial_seed() if generator is not None else 0
        self.spec_seed = int(seed)
        self.spec_report = {"schema_version": 1, "status": "running", "config": self.spec_config.to_dict()}
        start = time.perf_counter()
        try:
            result = super().forward(req)
            self.spec_report["status"] = "passed"
            return result
        except Exception as error:
            self.spec_report.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self.spec_report["pipeline_wall_seconds"] = time.perf_counter()-start
            self.spec_adapter.layout = None
            self._current_timestep = None
            write_telemetry(self.spec_trace, self.spec_report)
