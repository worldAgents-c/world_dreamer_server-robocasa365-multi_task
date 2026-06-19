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


from typing import Any

import torch
import transformers.modeling_utils as mu


# Transformers needs the serialized C64 dtype before model imports resolve weights.
mu.str_to_torch_dtype.setdefault("C64", torch.complex64)

from world_multidreamer.data.embodiment_tags import EmbodimentTag  
from world_multidreamer.data.types import ModalityConfig  

from .observation_validator import ObservationValidator  
from .policy import BasePolicy  
from .policy_loader import PolicyLoader  
from .policy_runtime import PolicyRuntime  
from .step_request import decode_options_to_step_request  


class WorldMultiDreamerPolicy(BasePolicy):

    def __init__(
        self,
        embodiment_tag: EmbodimentTag,
        model_path: str,
        *,
        device: int | str,
        strict: bool = True,
        sample_timestep_from_beta_dist: bool = False,
        denoising_timesteps: list[float] | None = None,
        verbose: bool = False,
    ):
        import world_multidreamer.model  # noqa: F401

        super().__init__(strict=strict)
        self.verbose = verbose
        self._infer_lock = __import__("threading").Lock()

        loader_result = PolicyLoader.load(
            embodiment_tag=embodiment_tag,
            model_path=model_path,
            device=device,
            sample_timestep_from_beta_dist=sample_timestep_from_beta_dist,
            denoising_timesteps=denoising_timesteps,
        )
        self.model = loader_result.model
        self.processor = loader_result.processor
        self.embodiment_tag = loader_result.embodiment_tag
        self.modality_configs = loader_result.modality_configs
        self.collate_fn = loader_result.collate_fn
        self.language_key = loader_result.language_key

        norm_params = self.processor.state_action_processor.norm_params[self.embodiment_tag.value]
        expected_state_dims = {
            k: norm_params["state"][k]["dim"].item()
            for k in self.modality_configs["state"].modality_keys
        }
        expected_action_dims = {
            k: norm_params["action"][k]["dim"].item()
            for k in self.modality_configs["action"].modality_keys
        }
        self.validator: ObservationValidator = ObservationValidator(
            modality_configs=self.modality_configs,
            expected_state_dims=expected_state_dims,
            expected_action_dims=expected_action_dims,
        )

        self.runtime: PolicyRuntime = PolicyRuntime(
            model=self.model,
            processor=self.processor,
            modality_configs=self.modality_configs,
            embodiment_tag=self.embodiment_tag,
            collate_fn=self.collate_fn,
            language_key=self.language_key,
            infer_lock=self._infer_lock,
            verbose=self.verbose,
        )

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.verbose and options is not None:
            print("\n[SERVER-LOG] === Options received ===")
            print(f"[SERVER-LOG] {options}")
        request = decode_options_to_step_request(observation, options)
        return self.runtime.step(request)

    def check_observation(self, observation: dict[str, Any]) -> None:
        self.validator.check_observation(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        self.validator.check_action(action)

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        return self.modality_configs

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"cleared_sessions": []}
