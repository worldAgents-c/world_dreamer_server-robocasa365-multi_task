# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from the original NVIDIA Isaac GR00T N1.7.
# Original source: https://github.com/NVIDIA/Isaac-GR00T

from dataclasses import MISSING, asdict, dataclass, field, is_dataclass
from enum import Enum
import json
from pathlib import Path

import torch
from transformers import PretrainedConfig

from . import register_model_config


@dataclass
class WorldMultiDreamerConfig(PretrainedConfig):

    # Model identification
    model_type: str = "world-multidreamer-v1"
    model_dtype: str = "bfloat16"

    # Backbone configuration
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    # Only "vtc_qwen3_vl" is supported. Any other value raises at
    # model-construction time.
    backbone_model_type: str = "vtc_qwen3_vl"
    model_revision: str | None = None
    tune_top_llm_layers: int = 0
    backbone_embedding_dim: int = 4096
    tune_llm: bool = False
    tune_visual: bool = False
    select_layer: int = 18
    reproject_vision: bool = False
    use_flash_attention: bool = True
    load_bf16: bool = True
    backbone_trainable_params_fp32: bool = True
    freeze_context_tokens: bool = False

    # Image pipeline parameters
    image_max_area: int = 65536
    image_resize_m: int = 32
    random_crop_fraction: float | None = None
    random_rotation_angle: int | None = None
    color_jitter_params: dict[str, float] | None = None
    formalize_language: bool = True
    apply_sincos_state_encoding: bool = False
    use_relative_action: bool = True
    use_percentiles: bool = True
    conversation_image_first: bool = False

    # Action head configuration parameters
    max_state_dim: int = 64
    max_action_dim: int = 64
    action_horizon: int = 16
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    general_embodiment_train_ratio: float = 0

    # Learnable prompt routing
    enable_prompt_routing: bool = False
    num_prompt_groups: int = 5
    num_prompt_tokens: int = 5
    prompt_init_std: float = 0.02
    prompt_hidden_dim: int | None = None
    selector_hidden_dim: int | None = None
    selector_type: str = "mlp"
    prompt_routing: str = "softmax"  # "softmax", "categorical", or "gumbel"
    use_gumbel: bool = False
    gumbel_tau: float = 1.0
    prompt_injection_site: str = "action_head_vl"
    prompt_routing_debug: bool = False
    prompt_routing_debug_first_n: int = 1
    freeze_base_policy: bool = False
    train_prompt_only: bool = False

    # Global parameters from YAML
    add_pos_embed: bool = True
    attn_dropout: float = 0.2
    use_vlln: bool = False
    max_seq_len: int = 1024

    # TrajectoryHead configuration
    num_context_tokens: int = 64
    diffusion_model_cfg: dict = field(
        default_factory=lambda: {
            "attention_head_dim": 64,
            "depth_condition_fusion": 4,
            "depth_trajectory_refinement": 8,
            "dropout": 0.2,
            "final_dropout": True,
            "num_attention_heads": 24,
            "output_dim": 1024,
            "positional_embeddings": "rope_sa_only",
            "rope_theta": 10000.0,
            "temb_type": "input_token",
            "use_swiglu": True,
            "action_model_max_seq_len": 512,
            "pre_norm": "layer_norm",
            "qk_norm": "rms_norm",
        }
    )

    # Flow matching parameters
    num_inference_timesteps: int = 4
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000

    # Training parameters
    tune_projector: bool = True
    tune_diffusion_model: bool = True
    tune_vlln: bool = True

    # PEFT LoRA settings for TrajectoryHead projections.
    action_model_use_lora: bool = False
    action_model_lora_rank: int = 16
    action_model_lora_alpha: int = 32
    action_model_lora_dropout: float = 0.0
    action_model_lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "vl_qkv",
            "vl_proj",
            "sa_qkv",
            "sa_proj",
            "linear1",
            "linear2",
        ]
    )

    # PEFT LoRA settings for Qwen3 LLM layers.
    # ``backbone_lora_num_layers``: -1 = all layers, 0 = none, N > 0 = last N.
    backbone_use_lora: bool = False
    backbone_lora_rank: int = 16
    backbone_lora_alpha: int = 32
    backbone_lora_dropout: float = 0.0
    backbone_lora_num_layers: int = -1
    backbone_lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # State Augmentation parameters
    state_dropout_prob: float = 0.0
    state_additive_noise_scale: float = 0.0

    # Robo-RayRoPE geometry adapter. Disabled means the backbone constructs and
    # runs exactly the original Qwen3-VL vision path. When enabled, K and
    # T_base_cam must be supplied by the dataset/eval wrapper.
    robo_rayrope: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "num_views": 3,
            "wrist_view_idx": 2,
            "support_view_indices": [0, 1],
            "image_height": 256,
            "image_width": 256,
            "default_fovy": 45.0,
            "default_camera_translations": [
                [0.30, -0.25, 1.10],
                [0.30, 0.25, 1.10],
                [0.45, 0.00, 0.85],
            ],
            "num_depth_anchors": 8,
            "depth_anchor_mode": "global_quantile",
            "depth_anchor_stats_path": None,
            "manual_depth_min": 0.15,
            "manual_depth_max": 1.50,
            "query_chunk_size": 8,
            "gate_init": -6.0,
            "insert_layers": [-1],
            "require_geometry": True,
        }
    )

    # VTC checkpoints require video tokens; keep this field serialized with HF configs.
    use_video: bool = True
    video_length: int = 4
    video_stride: int = 2

    # Multi-embodiment parameters
    max_num_embodiments: int = 28

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)

        # Fill dataclass defaults missing after PretrainedConfig initialization.
        self._fill_missing_defaults()

    def _fill_missing_defaults(self):
        for f in self.__dataclass_fields__.values():
            if not hasattr(self, f.name):
                if f.default is not MISSING:
                    setattr(self, f.name, f.default)
                elif getattr(f, "default_factory", MISSING) is not MISSING:
                    setattr(self, f.name, f.default_factory())

    def __getattr__(self, name: str):
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def to_filtered_dict(self, exclude_augment: bool = True) -> dict:
        if is_dataclass(self):
            cfg = asdict(self)
        else:
            cfg = dict(self.__dict__)

        if exclude_augment:
            exclude_keys = {
                "random_rotation_angle",
                "color_jitter_params",
                "random_crop_fraction",
                "formalize_language",
            }
            cfg = {k: v for k, v in cfg.items() if k not in exclude_keys}

        return cfg

    def to_filtered_json(self, exclude_augment: bool = True, **kwargs) -> str:

        def default(o):
            if isinstance(o, (Path, torch.dtype, torch.device)):
                return str(o)
            if isinstance(o, Enum):
                return o.value
            return str(o)

        return json.dumps(
            self.to_filtered_dict(exclude_augment),
            indent=2,
            default=default,
            **kwargs,
        )


register_model_config("world-multidreamer-v1", WorldMultiDreamerConfig)
