"""Distilled weights, kept as references: every variant here is frozen."""
from __future__ import annotations

from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class Lightning(ConfigMethod):
    name = "lightning"
    title = "Lightning: step-distilled LoRA"
    paper = "Qwen-Image-Lightning, 4 or 8 steps"
    axis = "model"
    factors = ("N", "B")
    backend = "diffusers"
    formula = r"x_{i+1} = x_i + (\sigma_{i+1}-\sigma_i)\, v_{\theta'}(x_i, \sigma_i, c),\quad N \in \{4, 8\},\ w = 1,\quad \sigma' = \frac{3\sigma}{1 + 2\sigma}"
    diagram = grid(8, "FFFFFFFF")
    variants = (
        Variant("4step", {"sampling_params": {"num_inference_steps": 4, "true_cfg_scale": 1.0},
                 "scheduler_overrides": {"base_image_seq_len": 256,
                                         "base_shift": 1.0986122886681098,
                                         "invert_sigmas": False,
                                         "max_image_seq_len": 8192,
                                         "max_shift": 1.0986122886681098,
                                         "num_train_timesteps": 1000,
                                         "shift": 1.0,
                                         "shift_terminal": None,
                                         "stochastic_sampling": False,
                                         "time_shift_type": "exponential",
                                         "use_beta_sigmas": False,
                                         "use_dynamic_shifting": True,
                                         "use_exponential_sigmas": False,
                                         "use_karras_sigmas": False},
                 "lora": {"path": "Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                          "scale": 1.0}}, representative=True),
        Variant("8step", {"sampling_params": {"num_inference_steps": 8, "true_cfg_scale": 1.0},
                 "scheduler_overrides": {"base_image_seq_len": 256,
                                         "base_shift": 1.0986122886681098,
                                         "invert_sigmas": False,
                                         "max_image_seq_len": 8192,
                                         "max_shift": 1.0986122886681098,
                                         "num_train_timesteps": 1000,
                                         "shift": 1.0,
                                         "shift_terminal": None,
                                         "stochastic_sampling": False,
                                         "time_shift_type": "exponential",
                                         "use_beta_sigmas": False,
                                         "use_dynamic_shifting": True,
                                         "use_exponential_sigmas": False,
                                         "use_karras_sigmas": False},
                 "lora": {"path": "Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
                          "scale": 1.0}}),
    )


@register
class LightningOmni(ConfigMethod):
    name = "lightning_omni"
    title = "Lightning x compilation x INT8 (one GPU)"
    paper = "the 4- and 8-step LoRAs merged into the weights"
    axis = "model"
    factors = ("G", "N", "B", "P")
    backend = "vllm_omni"
    formula = r"t \propto N \cdot P \div G_{\text{compile}},\quad N \in \{4, 8\},\ w = 1,\quad \sigma' = \frac{3\sigma}{1 + 2\sigma}"
    diagram = grid(4, "QQQQ")
    variants = (
        Variant("l4", {"model_path": "Qwen-Image-Edit-2511-Lightning-4steps-merged",
                 "sampling_params": {"num_inference_steps": 4, "true_cfg_scale": 1.0, "guidance_scale": 1.0}},
                base="v0:default"),
        Variant("l4_c1", {"model_path": "Qwen-Image-Edit-2511-Lightning-4steps-merged",
                 "sampling_params": {"num_inference_steps": 4, "true_cfg_scale": 1.0, "guidance_scale": 1.0}},
                base="compile:regional_dynamic"),
        Variant("l4_c1_int8", {"model_path": "Qwen-Image-Edit-2511-Lightning-4steps-merged",
                 "sampling_params": {"num_inference_steps": 4, "true_cfg_scale": 1.0, "guidance_scale": 1.0},
                 "backend_kwargs": {"diffusion_quantization_config": {"method": "int8",
                                                                      "activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False}}},
                base="compile:regional_dynamic", representative=True),
        Variant("l8_c1_int8", {"model_path": "Qwen-Image-Edit-2511-Lightning-8steps-merged",
                 "sampling_params": {"num_inference_steps": 8, "true_cfg_scale": 1.0, "guidance_scale": 1.0},
                 "backend_kwargs": {"diffusion_quantization_config": {"method": "int8",
                                                                      "activation_scheme": "dynamic",
                                                                      "is_checkpoint_int8_serialized": False}}},
                base="compile:regional_dynamic"),
    )


@register
class Q21Turbo(ConfigMethod):
    name = "q21_turbo"
    title = "Qwen-Image-2.1-Turbo: the official 8-step weights"
    paper = "Qwen-Image-2.1-Turbo, 8 steps, no guidance"
    model = "qwen21"
    axis = "model"
    factors = ("N",)
    backend = "diffusers_qwen21"
    formula = r"N = 8,\ \text{distilled weights}"
    diagram = grid(8, "FPPPPPPP",
                   labels=("one branch (no guidance)", "negative branch"))
    variants = (
        Variant("default", {"model_path": "Qwen/Qwen-Image-2.1-Turbo", "sampling_params": {"num_inference_steps": 8}}, representative=True),
    )
