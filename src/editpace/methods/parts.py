"""Settings several vLLM-Omni methods share, so a stack and the single method it takes a setting from agree."""
from __future__ import annotations

from typing import Any

from ..toolkit.method import deep_merge

COMPILE = {"backend_kwargs": {"enforce_eager": False, "diffusion_compile_granularity": "regional",
                              "diffusion_compile_dynamic": True}}
INT8 = {"backend_kwargs": {"diffusion_quantization_config": {"method": "int8", "activation_scheme": "dynamic",
                                                             "is_checkpoint_int8_serialized": False}}}
FP8 = {"backend_kwargs": {"diffusion_quantization_config": {"method": "fp8", "activation_scheme": "dynamic",
                                                            "is_checkpoint_fp8_serialized": False}}}
C2 = {"backend_kwargs": {"num_gpus": 2, "parallel_config": {"cfg_parallel_size": 2}}}
C2U2 = {"backend_kwargs": {"num_gpus": 4, "parallel_config": {"cfg_parallel_size": 2, "ulysses_degree": 2}}}
CUDNN = {"backend_kwargs": {"diffusion_attention_backend": "CUDNN_ATTN"}}
TEACACHE = {"backend_kwargs": {"cache_backend": "tea_cache", "cache_config": {"rel_l1_thresh": 0.1}}}
_DBCACHE = {"Fn_compute_blocks": 1, "Bn_compute_blocks": 0, "max_warmup_steps": 4, "max_cached_steps": -1,
            "max_continuous_cached_steps": 2, "residual_diff_threshold": 0.12, "enable_taylorseer": False,
            "taylorseer_order": 1, "scm_steps_mask_policy": None, "scm_steps_policy": "dynamic"}
# enable_cache_dit_summary: the log shows which blocks were cached
CACHE_DIT = {"backend_kwargs": {"cache_backend": "cache_dit", "cache_config": _DBCACHE,
                                "enable_cache_dit_summary": True}}
TAYLORSEER = {"backend_kwargs": {"cache_backend": "cache_dit", "cache_config": {**_DBCACHE, "enable_taylorseer": True},
                                 "enable_cache_dit_summary": True}}


REAL_L035 = {"real_sampler": {"max_span": 12, "q_loc": 0.35, "q_seg": 0.7}}
REAL_L050 = {"real_sampler": {"max_span": 12, "q_loc": 0.5, "q_seg": 1.0}}


def patch(*sections: dict[str, Any]) -> dict[str, Any]:
    """The sections merged, as a fresh dict per variant."""
    params: dict[str, Any] = {}
    for section in sections:
        params = deep_merge(params, section)
    return params


def steps(n: int) -> dict[str, Any]:
    return {"sampling_params": {"num_inference_steps": n}}


def cache_knobs(cache: dict[str, Any], **values: Any) -> dict[str, Any]:
    """A cache section with some of its ``cache_config`` values replaced."""
    return patch(cache, {"backend_kwargs": {"cache_config": values}})
