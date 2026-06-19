from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from world_multidreamer.data.types import ModalityConfig

from .policy import PolicyWrapper

if TYPE_CHECKING:
    from .world_multidreamer_policy import WorldMultiDreamerPolicy


ROBOCASA_VIDEO_ALIASES = {
    "video.ego_view": (
        "video.ego_view_bg_crop_pad_res256_freq20",
        "video.ego_view_pad_res256_freq20",
    ),
    "video.left_view": ("video.res256_image_side_0",),
    "video.right_view": ("video.res256_image_side_1",),
    "video.wrist_view": ("video.res256_image_wrist_0",),
}
ROBO_RAYROPE_GEOMETRY_KEYS = ("robo_rayrope_K", "robo_rayrope_T_base_cam")


class FlatObservationBridge:
    def __init__(self, modality_configs: dict[str, ModalityConfig]):
        self.modality_configs = modality_configs

    def validate_observation(self, observation: dict[str, Any]) -> None:
        obs = self.with_camera_aliases(observation)
        for video_key in self.modality_configs["video"].modality_keys:
            value = self._require(obs, f"video.{video_key}")
            self._check_ndarray(value, f"video.{video_key}", np.uint8, 5)
            self._check_horizon(value, "video", f"video.{video_key}")
            assert value.shape[-1] == 3, (
                f"Video key 'video.{video_key}' channel count must be 3. Got {value.shape[-1]}"
            )

        for state_key in self.modality_configs["state"].modality_keys:
            value = self._require(obs, f"state.{state_key}")
            self._check_ndarray(value, f"state.{state_key}", np.float32, 3)
            self._check_horizon(value, "state", f"state.{state_key}")

        for language_key in self.modality_configs["language"].modality_keys:
            value = self._require(obs, language_key)
            assert isinstance(value, (tuple, list)), (
                f"Language key '{language_key}' must be a tuple or list. Got {type(value)}"
            )
            assert len(value) > 0 and isinstance(value[0], str), (
                f"Language key '{language_key}' must contain strings"
            )

    def validate_action(self, action: dict[str, Any]) -> None:
        for action_key in self.modality_configs["action"].modality_keys:
            flat_key = f"action.{action_key}"
            value = self._require(action, flat_key)
            self._check_ndarray(value, flat_key, np.float32, 3)
            self._check_horizon(value, "action", flat_key)

    def to_policy_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        obs = self.with_camera_aliases(observation)
        nested = {
            "video": self._collect_prefixed(obs, "video"),
            "state": self._collect_prefixed(obs, "state"),
            "language": self._collect_language(obs),
        }
        for key in ROBO_RAYROPE_GEOMETRY_KEYS:
            if key in obs:
                nested[key] = obs[key]
        return nested

    @staticmethod
    def to_flat_action(action: dict[str, Any]) -> dict[str, Any]:
        return {f"action.{key}": value for key, value in action.items()}

    @staticmethod
    def with_camera_aliases(observation: dict[str, Any]) -> dict[str, Any]:
        obs = dict(observation)
        for canonical, aliases in ROBOCASA_VIDEO_ALIASES.items():
            if canonical in obs:
                continue
            for alias in aliases:
                if alias in obs:
                    obs[canonical] = obs[alias]
                    break
        return obs

    def _collect_prefixed(self, observation: dict[str, Any], modality: str) -> dict[str, Any]:
        return {
            key: self._require(observation, f"{modality}.{key}")
            for key in self.modality_configs[modality].modality_keys
        }

    def _collect_language(self, observation: dict[str, Any]) -> dict[str, list[list[str]]]:
        return {
            key: [[str(item)] for item in self._require(observation, key)]
            for key in self.modality_configs["language"].modality_keys
        }

    @staticmethod
    def _require(mapping: dict[str, Any], key: str) -> Any:
        if key not in mapping:
            raise AssertionError(f"Missing required observation/action key: {key}")
        return mapping[key]

    @staticmethod
    def _check_ndarray(value: Any, key: str, dtype: np.dtype, ndim: int) -> None:
        assert isinstance(value, np.ndarray), f"'{key}' must be a numpy array. Got {type(value)}"
        assert value.dtype == dtype, f"'{key}' must have dtype {dtype}. Got {value.dtype}"
        assert value.ndim == ndim, f"'{key}' must have {ndim} dims. Got shape {value.shape}"

    def _check_horizon(self, value: np.ndarray, modality: str, key: str) -> None:
        expected = len(self.modality_configs[modality].delta_indices)
        assert value.shape[1] == expected, f"'{key}' horizon must be {expected}. Got {value.shape[1]}"


class SimulationPolicyWrapper(PolicyWrapper):

    def __init__(self, policy: "WorldMultiDreamerPolicy", *, strict: bool = True):
        super().__init__(policy, strict=strict)
        self.policy = policy
        self.bridge = FlatObservationBridge(policy.modality_configs)
        assert len(self.policy.modality_configs["language"].delta_indices) == 1, (
            "Only one language delta index is supported"
        )

    def check_observation(self, observation: dict[str, Any]) -> None:
        self.bridge.validate_observation(observation)

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        nested_obs = self.bridge.to_policy_observation(observation)
        action, info = self.policy.get_action(nested_obs, options)
        return self.bridge.to_flat_action(action), info

    def check_action(self, action: dict[str, Any]) -> None:
        self.bridge.validate_action(action)

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        return self.policy.get_modality_config()
