from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from ...toolkit.paths import resolve_model
from ..contracts import BackendOutput, InferenceRequest
from ..hub_kernel_trust import TRUST_ENV, install_from_environment
from . import cache_branch, magcache_branch
from .base import InferenceBackend


EXPECTED_PIPELINE_CLASS = "Flux2KleinPipeline"

PARALLEL_SIZE_KEYS = (
    "pipeline_parallel_size",
    "data_parallel_size",
    "tensor_parallel_size",
    "ulysses_degree",
    "ring_degree",
    "allgather_degree",
    "cfg_parallel_size",
    "text_encoder_tp_size",
    "vae_patch_parallel_size",
)


def validate_parallel_layout(kwargs: dict[str, Any]) -> int:
    """Return the GPUs one request spans.

    Every parallel degree stays 1 except ``cfg_parallel_size``, which may be 2 (the base model's two guidance
    branches on two GPUs); ``num_gpus`` must equal it.
    """
    invalid_parallel = {
        key: kwargs.get(key)
        for key in PARALLEL_SIZE_KEYS
        if key != "cfg_parallel_size" and kwargs.get(key) != 1
    }
    if invalid_parallel:
        raise ValueError(
            f"V0 requires every parallel degree to be 1: {invalid_parallel}"
        )
    cfg_parallel = kwargs.get("cfg_parallel_size")
    if cfg_parallel not in (1, 2) or isinstance(cfg_parallel, bool):
        raise ValueError(f"cfg_parallel_size must be 1 or 2, received {cfg_parallel!r}")
    if kwargs.get("num_gpus") != cfg_parallel:
        raise ValueError(
            f"backend_kwargs.num_gpus must equal cfg_parallel_size ({cfg_parallel}), "
            f"received {kwargs.get('num_gpus')!r}"
        )
    return cfg_parallel


def build_omni_prompt(request: InferenceRequest) -> dict[str, Any]:
    return {
        "prompt": request.instruction,
        "multi_modal_data": {"image": str(request.input_path)},
    }


def build_omni_sampling_kwargs(
    request: InferenceRequest, sampling_params: dict[str, Any]
) -> dict[str, Any]:
    return {
        "num_inference_steps": sampling_params["num_inference_steps"],
        "guidance_scale": sampling_params["guidance_scale"],
        "max_sequence_length": sampling_params["max_sequence_length"],
        "num_outputs_per_prompt": sampling_params["num_outputs_per_prompt"],
        "seed": request.seed,
        "generator_device": "cuda",
        "height": request.height,
        "width": request.width,
        "output_type": sampling_params["output_type"],
    }


class VllmOmniBackend(InferenceBackend):
    name = "vllm_omni"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._omni: Any | None = None
        self._tokenizer: Any | None = None
        self._magcache_branch: magcache_branch.MagCacheBranchSettings | None = None
        self._cache_branch: cache_branch.CacheBranchSettings | None = None

    def _request_metrics(self, request: InferenceRequest) -> dict[str, Any]:
        if self._tokenizer is None:
            return {}
        text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": request.instruction}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_count = len(self._tokenizer(text, truncation=False).input_ids)
        limit = int(self.config["sampling_params"]["max_sequence_length"])
        width, height = request.input_image.size
        if width * height > 1024 * 1024:
            scale = (1024 * 1024 / (width * height)) ** 0.5
            width, height = int(width * scale), int(height * scale)
        width, height = (width // 32) * 32, (height // 32) * 32
        return {
            "prompt_token_count": token_count,
            "prompt_padded_token_count": max(0, limit - min(token_count, limit)),
            "prompt_truncated": token_count > limit,
            "max_sequence_length": limit,
            "effective_condition_width": width,
            "effective_condition_height": height,
        }

    def initialize(self) -> dict[str, Any]:
        model_index_path = Path(resolve_model(self.config["model_path"])) / "model_index.json"
        with model_index_path.open("r", encoding="utf-8") as handle:
            pipeline_class = json.load(handle).get("_class_name")
        if pipeline_class != EXPECTED_PIPELINE_CLASS:
            raise ValueError(
                f"V0 requires {EXPECTED_PIPELINE_CLASS}, model declares {pipeline_class!r}"
            )

        from vllm_omni import Omni
        from transformers import Qwen2TokenizerFast

        kwargs = dict(self.config["backend_kwargs"])
        # per-branch MagCache with an image-token residual (magcache_branch.py), patched inside the worker
        magcache_section = kwargs.pop(magcache_branch.SECTION, None)
        if os.environ.get(magcache_branch.SETTINGS_ENV):
            raise RuntimeError(f"Process must not inherit {magcache_branch.SETTINGS_ENV}")
        if magcache_section is not None:
            self._magcache_branch = magcache_branch.validate(self.config)
            kwargs = magcache_branch.activate(self._magcache_branch, kwargs)
        # TeaCache / cache-dit with one state per guidance branch (cache_branch.py), patched inside the worker
        cache_section = kwargs.pop(cache_branch.SECTION, None)
        if os.environ.get(cache_branch.SETTINGS_ENV):
            raise RuntimeError(f"Process must not inherit {cache_branch.SETTINGS_ENV}")
        if cache_section is not None:
            self._cache_branch = cache_branch.validate(self.config)
            kwargs = cache_branch.activate(self._cache_branch, kwargs)
        hub_trust_remote_code = kwargs.pop("hub_trust_remote_code", False)
        attention_backend = kwargs.get("diffusion_attention_backend")
        if hub_trust_remote_code:
            if attention_backend not in {"FLASH_ATTN_HUB", "FLASH_ATTN_3_HUB"}:
                raise ValueError(
                    "hub_trust_remote_code is restricted to FLASH_ATTN_HUB and "
                    "FLASH_ATTN_3_HUB candidates"
                )
            os.environ[TRUST_ENV] = "1"
            install_from_environment()
        validate_parallel_layout(kwargs)
        if kwargs.get("enable_expert_parallel") is not False:
            raise ValueError("V0 requires enable_expert_parallel=false")
        if kwargs.get("use_hsdp") is not False:
            raise ValueError("V0 requires use_hsdp=false")
        self._omni = Omni(model=resolve_model(self.config["model_path"]), **kwargs)
        self._tokenizer = Qwen2TokenizerFast.from_pretrained(
            resolve_model(self.config["model_path"]), subfolder="tokenizer"
        )
        stage_metadata = []
        engine = getattr(self._omni, "engine", None)
        for index in range(getattr(engine, "num_stages", 0)):
            metadata = engine.get_stage_metadata(index)
            stage_metadata.append(
                {
                    "stage_id": getattr(metadata, "stage_id", index),
                    "final_output_type": getattr(metadata, "final_output_type", None),
                    "model_class_name": getattr(metadata, "model_class_name", None),
                }
            )
        return {
            "pipeline_class": pipeline_class,
            "configured_num_gpus": kwargs["num_gpus"],
            "configured_parallelism": {
                **{key: kwargs[key] for key in PARALLEL_SIZE_KEYS},
                "sequence_parallel_size": kwargs["allgather_degree"]
                if kwargs["allgather_degree"] > 1
                else kwargs["ulysses_degree"] * kwargs["ring_degree"],
                "enable_expert_parallel": kwargs["enable_expert_parallel"],
                "use_hsdp": kwargs["use_hsdp"],
            },
            "configured_attention_backend": kwargs.get(
                "diffusion_attention_backend", "auto"
            ),
            "hub_trust_remote_code": hub_trust_remote_code,
            "engine_num_stages": getattr(engine, "num_stages", None),
            "stage_metadata": stage_metadata,
            **({magcache_branch.SECTION: self._magcache_branch.to_dict()} if self._magcache_branch else {}),
            **({cache_branch.SECTION: self._cache_branch.to_dict()} if self._cache_branch else {}),
        }

    def generate(self, request: InferenceRequest) -> BackendOutput:
        if self._omni is None:
            raise RuntimeError("vLLM-Omni backend is not initialized")

        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from vllm_omni.outputs import OmniRequestOutput

        params = self.config["sampling_params"]
        prompt = build_omni_prompt(request)
        sampling_kwargs = build_omni_sampling_kwargs(request, params)
        trace_path = None
        if self._magcache_branch is not None:
            trace_path = request.input_path.parent / f"{magcache_branch.SECTION}-{uuid.uuid4().hex}.json"
            sampling_kwargs["extra_args"] = {magcache_branch.TRACE_ARG: str(trace_path.resolve())}
        cache_trace = None
        if self._cache_branch is not None:
            cache_trace = request.input_path.parent / f"{cache_branch.SECTION}-{uuid.uuid4().hex}.json"
            sampling_kwargs["extra_args"] = {cache_branch.TRACE_ARG: str(cache_trace.resolve())}
        sampling = OmniDiffusionSamplingParams(**sampling_kwargs)
        result = self._omni.generate(prompt, sampling, use_tqdm=False)
        output = OmniRequestOutput.unwrap_result(result)
        if output.error:
            raise RuntimeError(f"vLLM-Omni request failed ({output.error_type}): {output.error}")
        if len(output.images) != 1:
            raise RuntimeError(f"Expected one vLLM-Omni image, received {len(output.images)}")
        extra_metrics: dict[str, Any] = {}
        if trace_path is not None:
            telemetry = magcache_branch.read_telemetry(trace_path)
            extra_metrics[magcache_branch.SECTION] = {
                key: telemetry.get(key) for key in ("summary", "residual_shapes", "strategy", "cache_config",
                                                    "forwards")}
            extra_metrics[f"{magcache_branch.SECTION}_trace_path"] = str(trace_path)
        if cache_trace is not None:
            telemetry = cache_branch.read_telemetry(cache_trace)
            extra_metrics[cache_branch.SECTION] = {key: telemetry.get(key) for key in (
                "summary", "settings", "forwards", "groups", "has_separate_cfg")}
            extra_metrics[f"{cache_branch.SECTION}_trace_path"] = str(cache_trace)
        return BackendOutput(
            image=output.images[0],
            metrics={**dict(output.metrics), **self._request_metrics(request), **extra_metrics},
            stage_durations=dict(output.stage_durations),
            peak_memory_mb=output.peak_memory_mb,
        )

    def close(self) -> None:
        try:
            if self._omni is not None:
                self._omni.close()
                self._omni = None
            self._tokenizer = None
        finally:
            if self._magcache_branch is not None:
                os.environ.pop(magcache_branch.SETTINGS_ENV, None)
                self._magcache_branch = None
            if self._cache_branch is not None:
                os.environ.pop(cache_branch.SETTINGS_ENV, None)
                self._cache_branch = None
