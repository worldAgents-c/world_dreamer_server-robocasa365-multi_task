from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world_multidreamer.data.embodiment_tags import EmbodimentTag
from world_multidreamer.data.types import MessageType, VLAStepData

from .step_request import StepRequest


ROBO_RAYROPE_GEOMETRY_KEYS = ("robo_rayrope_K", "robo_rayrope_T_base_cam")


def _float_tree_to_dtype(value: Any, dtype: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
        return value.to(dtype=dtype)
    if isinstance(value, dict) or hasattr(value, "items"):
        return {key: _float_tree_to_dtype(item, dtype) for key, item in value.items()}
    if isinstance(value, list):
        return [_float_tree_to_dtype(item, dtype) for item in value]
    return value


class PolicyRuntime:
    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        modality_configs: dict,
        embodiment_tag: EmbodimentTag,
        collate_fn: Any,
        language_key: str,
        infer_lock,
        verbose: bool = False,
    ):
        self.model = model
        self.processor = processor
        self.modality_configs = modality_configs
        self.embodiment_tag = embodiment_tag
        self.collate_fn = collate_fn
        self.language_key = language_key
        self._infer_lock = infer_lock
        self.verbose = verbose

    def step(self, request: StepRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        _, states, collated = self._prepare_batch(request.obs)
        prediction = self._model_step(collated)
        normalized_action = prediction["action_pred"].float()
        return self._decode_action(normalized_action, states), {}

    def _prepare_batch(self, observation: dict[str, Any]) -> tuple[list[dict], list[dict], dict]:
        single_obs = self._split_batch(observation)
        processed = []
        states = []
        for item in single_obs:
            step = self._vla_step(item)
            states.append(step.states)
            processed.append(
                self.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
            )
        collated = self.collate_fn(processed)
        self._attach_rayrope_geometry(collated, single_obs)
        self._log_shapes(collated)
        return single_obs, states, _float_tree_to_dtype(collated, torch.bfloat16)

    def _split_batch(self, observation: dict[str, Any]) -> list[dict[str, Any]]:
        video = observation["video"]
        batch_size = next(iter(video.values())).shape[0]
        out = []
        for index in range(batch_size):
            item = {
                "video": {key: value[index] for key, value in observation["video"].items()},
                "state": {key: value[index] for key, value in observation["state"].items()},
                "language": {key: value[index] for key, value in observation["language"].items()},
            }
            for key in ROBO_RAYROPE_GEOMETRY_KEYS:
                if key in observation:
                    item[key] = observation[key][index]
            out.append(item)
        return out

    def _vla_step(self, observation: dict[str, Any]) -> VLAStepData:
        return VLAStepData(
            images=observation["video"],
            states=observation["state"],
            actions={},
            text=observation["language"][self.language_key][0],
            embodiment=self.embodiment_tag,
        )

    def _attach_rayrope_geometry(self, collated: dict, single_obs: list[dict[str, Any]]) -> None:
        geometry = {}
        for key in ROBO_RAYROPE_GEOMETRY_KEYS:
            packed = self._stack_optional_geometry(single_obs, key)
            if packed is not None:
                geometry[key] = packed
        if not geometry:
            return
        target = collated.get("inputs", collated)
        if not isinstance(target, dict):
            raise TypeError("Collated model input must be a dict before adding geometry")
        target.update(geometry)

    @staticmethod
    def _stack_optional_geometry(single_obs: list[dict[str, Any]], key: str) -> torch.Tensor | None:
        values = [item.get(key) for item in single_obs]
        present = [value is not None for value in values]
        if not any(present):
            return None
        if not all(present):
            raise ValueError(f"Geometry key '{key}' is missing for part of the batch")
        arrays = []
        for value in values:
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            arrays.append(np.asarray(value, dtype=np.float32))
        return torch.from_numpy(np.stack(arrays, axis=0))

    def _log_shapes(self, collated: dict) -> None:
        if not self.verbose:
            return
        print(f"[SERVER-LOG] collated keys: {list(collated.keys())}")
        for group in ("video", "state"):
            if group not in collated:
                continue
            for key, value in collated[group].items():
                print(f"[SERVER-LOG] collated[{group!r}][{key}] shape: {value.shape}")

    def _model_step(self, collated: dict) -> dict:
        with self._infer_lock:
            with (
                torch.inference_mode(),
                torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            ):
                return self.model.get_action(**collated)

    def _decode_action(self, normalized_action: torch.Tensor, states: list[dict]) -> dict[str, np.ndarray]:
        batched_states = {
            key: np.stack([state[key] for state in states], axis=0)
            for key in self.modality_configs["state"].modality_keys
        }
        action = self.processor.decode_action(
            normalized_action.cpu().numpy(),
            self.embodiment_tag,
            batched_states,
        )
        return {key: value.astype(np.float32) for key, value in action.items()}
