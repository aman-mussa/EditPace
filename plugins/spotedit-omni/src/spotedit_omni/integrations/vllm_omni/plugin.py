from __future__ import annotations

import importlib.metadata
import json
import os

from ...config import SpotEditConfig


def register():
    raw = os.environ.get("SPOTEDIT_OMNI_CONFIG")
    if not raw:
        return
    config = SpotEditConfig.from_dict(json.loads(raw))
    if not config.enabled:
        return
    version = importlib.metadata.version("vllm-omni")
    if version.split("+")[0] != "0.26.0":
        raise RuntimeError(f"SpotEdit v0.1 targets vLLM-Omni 0.26.0, got {version}")
    from vllm_omni.diffusion.registry import register_diffusion_model
    register_diffusion_model(
        "QwenImageEditPlusPipeline",
        "spotedit_omni.integrations.vllm_omni.pipeline_qwen_spot",
        "SpotQwenImageEditPlusPipeline",
        pre_process_func_name="get_qwen_image_edit_plus_pre_process_func",
        post_process_func_name="get_qwen_image_edit_plus_post_process_func",
    )
