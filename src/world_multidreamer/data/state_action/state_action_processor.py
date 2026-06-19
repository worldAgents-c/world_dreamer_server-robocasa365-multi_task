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

from copy import deepcopy

import numpy as np

from world_multidreamer.data.types import ActionRepresentation, ModalityConfig
from world_multidreamer.data.utils import (
    apply_sin_cos_encoding,
    normalize_values_meanstd,
    normalize_values_minmax,
    parse_modality_configs,
    unnormalize_values_meanstd,
    unnormalize_values_minmax,
)


StatsTree = dict[str, dict[str, dict[str, dict[str, list[float]]]]]


class StateActionProcessor:
    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: StatsTree | None = None,
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        apply_sincos_state_encoding: bool = False,
        use_relative_action: bool = False,
    ):
        self.modality_configs = parse_modality_configs(modality_configs)
        self.statistics: StatsTree = {}
        self.use_percentiles = use_percentiles
        self.clip_outliers = clip_outliers
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action
        self.norm_params: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
        if statistics is not None:
            self.set_statistics(statistics)
        self.train()

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def set_statistics(self, statistics: StatsTree, override: bool = False) -> None:
        for tag, values in statistics.items():
            if tag in self.statistics and not override:
                print(f"Embodiment tag {tag} already has statistics; keeping existing values")
                continue
            self.statistics[tag] = deepcopy(values)
        self._compute_normalization_parameters()

    def _compute_normalization_parameters(self) -> None:
        self.norm_params = {}
        for tag, tag_stats in self.statistics.items():
            self.norm_params[tag] = {}
            for modality in ("state", "action"):
                groups = tag_stats.get(modality)
                if not groups:
                    continue
                self.norm_params[tag][modality] = {
                    group: self._stats_to_params(stats) for group, stats in groups.items()
                }
            self._reject_relative_if_requested(tag)

    def _stats_to_params(self, stats: dict[str, list[float]]) -> dict[str, np.ndarray]:
        low_name, high_name = ("q01", "q99") if self.use_percentiles else ("min", "max")
        low = np.asarray(stats[low_name])
        high = np.asarray(stats[high_name])
        return {
            "min": low,
            "max": high,
            "dim": np.asarray(np.maximum(high - low, 1e-8).shape[0]),
            "mean": np.asarray(stats["mean"]),
            "std": np.asarray(stats["std"]),
        }

    def apply_state(
        self,
        state: dict[str, np.ndarray],
        embodiment_tag: str,
    ) -> dict[str, np.ndarray]:
        state = deepcopy(state)
        out = {}
        for key in self._keys(embodiment_tag, "state"):
            self._require_key(state, key, "state", embodiment_tag)
            if key in self._sin_cos_keys(embodiment_tag):
                out[key] = apply_sin_cos_encoding(state[key])
            else:
                out[key] = self._normalize(embodiment_tag, "state", key, state[key])
        return out

    def unapply_state(
        self,
        state: dict[str, np.ndarray],
        embodiment_tag: str,
    ) -> dict[str, np.ndarray]:
        out = {}
        sin_cos_keys = self._sin_cos_keys(embodiment_tag)
        for key in self._keys(embodiment_tag, "state"):
            self._require_key(state, key, "state", embodiment_tag)
            if key in sin_cos_keys:
                raise ValueError(f"Cannot invert sin/cos state encoding for '{key}'")
            out[key] = self._unnormalize(embodiment_tag, "state", key, state[key])
        return out

    def apply_action(
        self,
        action: dict[str, np.ndarray],
        embodiment_tag: str,
        state: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        self._reject_relative_if_requested(embodiment_tag)
        action = deepcopy(action)
        out = {}
        for key in self._keys(embodiment_tag, "action"):
            self._require_key(action, key, "action", embodiment_tag)
            out[key] = self._normalize(embodiment_tag, "action", key, action[key])
        return out

    def unapply_action(
        self,
        action: dict[str, np.ndarray],
        embodiment_tag: str,
        state: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        self._reject_relative_if_requested(embodiment_tag)
        out = {}
        for key in self._keys(embodiment_tag, "action"):
            self._require_key(action, key, "action", embodiment_tag)
            out[key] = self._unnormalize(embodiment_tag, "action", key, action[key])
        return out

    def apply(
        self,
        state: dict[str, np.ndarray],
        action: dict[str, np.ndarray],
        embodiment_tag: str,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        processed_state = self.apply_state(state, embodiment_tag)
        if action:
            return processed_state, self.apply_action(action, embodiment_tag, state=state)
        if self.training:
            raise AssertionError("Action is required in training mode")
        return processed_state, {}

    def unapply(
        self,
        state: dict[str, np.ndarray],
        action: dict[str, np.ndarray],
        embodiment_tag: str,
        raw_state: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        try:
            decoded_state = self.unapply_state(state, embodiment_tag)
        except ValueError as exc:
            if "sin/cos" in str(exc) and raw_state is None:
                raise ValueError("raw_state is required when state uses sin/cos encoding") from exc
            raise
        return decoded_state, self.unapply_action(
            action,
            embodiment_tag,
            state=raw_state if raw_state is not None else decoded_state,
        )

    def get_state_dim(self, embodiment_tag: str, include_sincos_expansion: bool = False) -> int:
        sin_cos = self._sin_cos_keys(embodiment_tag) if include_sincos_expansion else set()
        total = 0
        for key in self._keys(embodiment_tag, "state"):
            dim = int(self.norm_params[embodiment_tag]["state"][key]["dim"].item())
            total += dim * 2 if key in sin_cos else dim
        return total

    def get_action_dim(self, embodiment_tag: str) -> int:
        return sum(
            int(self.norm_params[embodiment_tag]["action"][key]["dim"].item())
            for key in self._keys(embodiment_tag, "action")
        )

    def _normalize(
        self,
        tag: str,
        modality: str,
        key: str,
        value: np.ndarray,
    ) -> np.ndarray:
        params = self.norm_params[tag][modality][key]
        if key in self._mean_std_keys(tag, modality):
            result = normalize_values_meanstd(value, params)
        else:
            result = normalize_values_minmax(value, params)
        return np.clip(result, -1.0, 1.0) if self.clip_outliers else result

    def _unnormalize(
        self,
        tag: str,
        modality: str,
        key: str,
        value: np.ndarray,
    ) -> np.ndarray:
        params = self.norm_params[tag][modality][key]
        if key in self._mean_std_keys(tag, modality):
            return unnormalize_values_meanstd(value, params)
        return unnormalize_values_minmax(value, params)

    def _reject_relative_if_requested(self, tag: str) -> None:
        if not self.use_relative_action:
            return
        action_config = self.modality_configs.get(tag, {}).get("action")
        if action_config is None or action_config.action_configs is None:
            return
        for key, config in zip(action_config.modality_keys, action_config.action_configs):
            if config.rep == ActionRepresentation.RELATIVE:
                raise NotImplementedError(
                    "Relative action conversion is not part of this RoboCasa365 inference package. "
                    f"Unsupported key: {key}"
                )

    def _keys(self, tag: str, modality: str) -> list[str]:
        return list(self.modality_configs[tag][modality].modality_keys)

    def _mean_std_keys(self, tag: str, modality: str) -> set[str]:
        config = self.modality_configs[tag][modality]
        return set(config.mean_std_embedding_keys or [])

    def _sin_cos_keys(self, tag: str) -> set[str]:
        if not self.apply_sincos_state_encoding:
            return set()
        config = self.modality_configs[tag].get("state")
        return set(getattr(config, "sin_cos_embedding_keys", None) or [])

    @staticmethod
    def _require_key(mapping: dict[str, np.ndarray], key: str, modality: str, tag: str) -> None:
        if key not in mapping:
            raise KeyError(f"{modality} key '{key}' not found for embodiment '{tag}'")

    def __str__(self) -> str:
        return (
            "StateActionProcessor("
            f"num_embeddings={len(self.modality_configs)}, "
            f"use_percentiles={self.use_percentiles}, "
            f"clip_outliers={self.clip_outliers}, "
            f"apply_sincos_state_encoding={self.apply_sincos_state_encoding}, "
            f"use_relative_action={self.use_relative_action})"
        )
