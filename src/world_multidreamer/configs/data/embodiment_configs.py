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

from world_multidreamer.data.embodiment_tags import EmbodimentTag
from world_multidreamer.data.types import ModalityConfig


MODALITY_CONFIGS = {
    "oxe_widowx": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["image_0"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "pad",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(0, 8)),
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
            mean_std_embedding_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    },
    "oxe_google": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["image"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "x",
                "y",
                "z",
                "rx",
                "ry",
                "rz",
                "rw",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(0, 8)),
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
            mean_std_embedding_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    },
}


def register_modality_config(
    config: dict, embodiment_tag: EmbodimentTag = EmbodimentTag.GENERAL_EMBODIMENT
):
    assert embodiment_tag.value not in MODALITY_CONFIGS, (
        f"Embodiment tag {embodiment_tag} already registered"
    )
    MODALITY_CONFIGS[embodiment_tag.value] = config
