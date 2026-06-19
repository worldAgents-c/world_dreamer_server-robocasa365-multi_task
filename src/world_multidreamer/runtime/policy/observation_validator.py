from __future__ import annotations

from typing import Any

import numpy as np


class ObservationValidator:
    def __init__(
        self,
        modality_configs,
        expected_state_dims: dict[str, int] | None = None,
        expected_action_dims: dict[str, int] | None = None,
    ) -> None:
        self.modality_configs = modality_configs
        self.expected_state_dims = expected_state_dims or {}
        self.expected_action_dims = expected_action_dims or {}

    def check_observation(self, observation: dict[str, Any]) -> None:
        self._require_modalities(observation, ("video", "state", "language"))
        batch_size = self._validate_tensor_group(
            observation["video"],
            modality="video",
            dtype=np.uint8,
            ndim=5,
            last_dim=3,
        )
        batch_size = self._validate_tensor_group(
            observation["state"],
            modality="state",
            dtype=np.float32,
            ndim=3,
            expected_dims=self.expected_state_dims,
            batch_size=batch_size,
        )
        self._validate_language_group(observation["language"], batch_size=batch_size)

    def check_action(self, action: dict[str, Any]) -> None:
        self._validate_tensor_group(
            action,
            modality="action",
            dtype=np.float32,
            ndim=3,
            expected_dims=self.expected_action_dims,
        )

    @staticmethod
    def _require_modalities(observation: dict[str, Any], names: tuple[str, ...]) -> None:
        for name in names:
            if name not in observation:
                raise AssertionError(f"Observation must contain '{name}'")
            if not isinstance(observation[name], dict):
                raise AssertionError(
                    f"Observation '{name}' must be a dictionary. Got {type(observation[name])}"
                )

    def _validate_tensor_group(
        self,
        values: dict[str, Any],
        *,
        modality: str,
        dtype: np.dtype,
        ndim: int,
        batch_size: int | None = None,
        expected_dims: dict[str, int] | None = None,
        last_dim: int | None = None,
    ) -> int:
        config = self.modality_configs[modality]
        horizon = len(config.delta_indices)
        for key in config.modality_keys:
            if key not in values:
                raise AssertionError(f"{modality} key '{key}' is missing")
            arr = values[key]
            if not isinstance(arr, np.ndarray):
                raise AssertionError(f"{modality} key '{key}' must be a numpy array")
            if arr.dtype != dtype:
                raise AssertionError(f"{modality} key '{key}' dtype {arr.dtype} != {dtype}")
            if arr.ndim != ndim:
                raise AssertionError(f"{modality} key '{key}' shape {arr.shape} is not {ndim}D")
            if batch_size is None:
                batch_size = len(arr)
            elif len(arr) != batch_size:
                raise AssertionError(
                    f"{modality} key '{key}' batch {len(arr)} != expected {batch_size}"
                )
            if arr.shape[1] != horizon:
                raise AssertionError(
                    f"{modality} key '{key}' horizon {arr.shape[1]} != expected {horizon}"
                )
            if last_dim is not None and arr.shape[-1] != last_dim:
                raise AssertionError(
                    f"{modality} key '{key}' last dim {arr.shape[-1]} != expected {last_dim}"
                )
            expected = (expected_dims or {}).get(key)
            if expected is not None and arr.shape[-1] != expected:
                raise AssertionError(
                    f"{modality} key '{key}' dim {arr.shape[-1]} != expected {expected}"
                )
            if not np.isfinite(arr).all():
                raise AssertionError(f"{modality} key '{key}' contains non-finite values")
        return int(batch_size or 0)

    def _validate_language_group(
        self,
        values: dict[str, Any],
        *,
        batch_size: int,
    ) -> None:
        config = self.modality_configs["language"]
        horizon = len(config.delta_indices)
        for key in config.modality_keys:
            if key not in values:
                raise AssertionError(f"language key '{key}' is missing")
            seq = values[key]
            if not isinstance(seq, list):
                raise AssertionError(f"language key '{key}' must be a list")
            if len(seq) != batch_size:
                raise AssertionError(
                    f"language key '{key}' batch {len(seq)} != expected {batch_size}"
                )
            for item in seq:
                if not isinstance(item, list):
                    raise AssertionError(f"language key '{key}' batch item must be a list")
                if len(item) != horizon:
                    raise AssertionError(
                        f"language key '{key}' horizon {len(item)} != expected {horizon}"
                    )
                if len(item) != 1 or not isinstance(item[0], str):
                    raise AssertionError(f"language key '{key}' must contain one string per item")
