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

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any

import numpy as np

from world_multidreamer.configs.data.embodiment_configs import ModalityConfig


def apply_sin_cos_encoding(values: np.ndarray) -> np.ndarray:
    return np.concatenate((np.sin(values), np.cos(values)), axis=-1)


def nested_dict_to_numpy(data):
    if isinstance(data, dict):
        return {key: nested_dict_to_numpy(value) for key, value in data.items()}
    if isinstance(data, list):
        return np.asarray(data)
    return data


def _mask_and_span(lo, hi):
    span = hi - lo
    mask = ~np.isclose(span, 0)
    return mask, np.where(mask, span, 1)


def _normalize_interval(values, lo, hi, *, clip: bool = False):
    mask, span = _mask_and_span(lo, hi)
    scaled = 2.0 * ((values - lo) / span) - 1.0
    out = np.where(mask, scaled, 0)
    return np.clip(out, -1.0, 1.0) if clip else out


def _denormalize_interval(values, lo, hi):
    clipped = np.clip(values, -1.0, 1.0)
    return (clipped + 1.0) * 0.5 * (hi - lo) + lo


def normalize_values_minmax(values, params):
    return _normalize_interval(values, params["min"], params["max"])


def unnormalize_values_minmax(normalized_values, params):
    return _denormalize_interval(normalized_values, params["min"], params["max"])


def normalize_values_meanstd(values, params):
    mean = params["mean"]
    std = params["std"]
    mask = std != 0
    scaled = (values - mean) / np.where(mask, std, 1)
    return np.where(mask, scaled, values)


def unnormalize_values_meanstd(normalized_values, params):
    mean = params["mean"]
    std = params["std"]
    mask = std != 0
    restored = normalized_values * std + mean
    return np.where(mask, restored, normalized_values)


def normalize_values_q99(values, params):
    return _normalize_interval(values, params["q01"], params["q99"], clip=True)


def unnormalize_values_q99(normalized_values, params):
    return _denormalize_interval(normalized_values, params["q01"], params["q99"])


def to_json_serializable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_json_serializable(asdict(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Enum):
        return obj.name
    if isinstance(obj, dict):
        return {key: to_json_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_serializable(value) for value in obj]
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return str(obj)


def parse_modality_configs(
    modality_configs: dict[str, dict[str, ModalityConfig]],
) -> dict[str, dict[str, ModalityConfig]]:
    parsed = {}
    for tag, per_modality in modality_configs.items():
        parsed[tag] = {
            name: ModalityConfig(**config) if isinstance(config, dict) else config
            for name, config in per_modality.items()
        }
    return parsed
