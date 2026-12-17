import importlib.metadata
import json
import os

from ...config import SpecEditConfig


def register():
    raw = os.environ.get("SPECEDIT_OMNI_CONFIG")
    if not raw or not SpecEditConfig.from_dict(json.loads(raw)).enabled:
        return
    if os.environ.get("SPOTEDIT_OMNI_CONFIG"):
        raise ValueError("SpecEdit/SpotEdit plugin conflict")
    if importlib.metadata.version("vllm-omni").split("+")[0] != "0.26.0":
        raise RuntimeError("SpecEdit v1 requires vLLM-Omni 0.26.0")
    from vllm_omni.diffusion.registry import register_diffusion_model
    register_diffusion_model(
        "QwenImageEditPlusPipeline",
        "specedit_omni.integrations.vllm_omni.pipeline_qwen_spec",
        "SpecQwenImageEditPlusPipeline",
        pre_process_func_name="get_qwen_image_edit_plus_pre_process_func",
        post_process_func_name="get_qwen_image_edit_plus_post_process_func",
    )
