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

import numpy as np
from transformers import ProcessorMixin

from world_multidreamer.data.types import EmbodimentTag, ModalityConfig


class BaseProcessor(ProcessorMixin):
    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self._not_implemented("__call__")

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        self._not_implemented("decode_action")

    @property
    def collator(self):
        self._not_implemented("collator")

    def set_statistics(self, statistics: dict[str, Any], override: bool = False) -> None:
        self._not_implemented("set_statistics")

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def get_modality_configs(self) -> dict[str, dict[str, ModalityConfig]]:
        return self.modality_configs

    @staticmethod
    def _not_implemented(name: str):
        raise NotImplementedError(f"Processor subclass must implement {name}")
