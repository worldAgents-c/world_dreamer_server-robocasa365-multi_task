import json
import os
from pathlib import Path
import random
import re
from typing import Any, Dict, Literal
import warnings

import albumentations as A
import numpy as np
from PIL import Image
from world_multidreamer.configs.data.embodiment_configs import ModalityConfig
from world_multidreamer.data.augmentations import apply_with_replay, build_image_transformations_albumentations
from world_multidreamer.data.embodiment_tags import EmbodimentTag
from world_multidreamer.data.interfaces import BaseProcessor
from world_multidreamer.data.state_action.state_action_processor import StateActionProcessor
from world_multidreamer.data.utils import parse_modality_configs, to_json_serializable
from world_multidreamer.utils.dist import rank_zero_print as _print
from world_multidreamer.utils.qwen_vision_process import process_vision_info as qwen_process_vision_info
import torch
import torchvision.transforms.v2 as transforms
from transformers import AutoProcessor, ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import cached_file


warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.protobuf")


EMBODIMENT_TAG_TO_PROJECTOR_INDEX = {
    "general_embodiment": 0,
    "fractal20220817_data": 1,
    "kuka": 2,
    "bridge_orig": 3,
    "taco_play": 4,
    "jaco_play": 5,
    "berkeley_cable_routing": 6,
    "roboturk": 7,
    "viola": 8,
    "berkeley_autolab_ur5": 9,
    "toto": 10,
    "language_table": 11,
    "stanford_hydra_dataset_converted_externally_to_rlds": 12,
    "austin_buds_dataset_converted_externally_to_rlds": 13,
    "nyu_franka_play_dataset_converted_externally_to_rlds": 14,
    "furniture_bench_dataset_converted_externally_to_rlds": 15,
    "ucsd_kitchen_dataset_converted_externally_to_rlds": 16,
    "austin_sailor_dataset_converted_externally_to_rlds": 17,
    "austin_sirius_dataset_converted_externally_to_rlds": 18,
    "dlr_edan_shared_control_converted_externally_to_rlds": 19,
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": 20,
    "utaustin_mutex": 21,
    "berkeley_fanuc_manipulation": 22,
    "cmu_stretch": 23,
    "bc_z": 24,
    "fmb_dataset": 25,
    "dobbe": 26,
    "droid": 27,
}


def build_processor(model_name: str, transformers_loading_kwargs: dict) -> ProcessorMixin:
    return AutoProcessor.from_pretrained(model_name, **transformers_loading_kwargs)


def _is_relative_release_path(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if os.path.isabs(value):
        return False
    if "://" in value:
        return False
    return True


def _resolve_release_model_name(model_name: str, checkpoint_ref, checkpoint_root: Path) -> str:
    if not _is_relative_release_path(model_name):
        return model_name
    search_roots = [checkpoint_root]
    if checkpoint_root.name == "processor":
        search_roots.append(checkpoint_root.parent)
    for root in search_roots:
        local_candidate = root / model_name
        if local_candidate.is_dir():
            return str(local_candidate.resolve())
    try:
        config_path = Path(cached_file(checkpoint_ref, f"{model_name}/config.json"))
    except Exception:
        return model_name
    candidate = config_path.parent
    if candidate.is_dir():
        return str(candidate)
    return model_name


class WorldMultiDreamerDataCollator:
    def __init__(
        self,
        model_name: str,
        model_type: Literal["qwen3_vl", "vtc_qwen3_vl"] = "qwen3_vl",
        transformers_loading_kwargs: dict = {},
    ):
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type
        self.model_name = model_name

    def _collate_vlm_content(self, values: list[dict]) -> dict:
        text_list = []
        image_inputs = []
        video_inputs = []
        for v in values:
            text_list.append(v["text"])
            image_inputs += v["images"]

        if "qwen" in self.model_type:
            image_inputs, _ = qwen_process_vision_info(
                [v["conversation"] for v in values], image_patch_size=16
            )

        processor_kwargs = {
            "text": text_list,
            "return_tensors": "pt",
            "padding": True,
            "do_resize": False,
        }
        if len(image_inputs) > 0:
            processor_kwargs["images"] = image_inputs
        if len(video_inputs) > 0:
            processor_kwargs["videos"] = video_inputs
            processor_kwargs["do_sample_frames"] = False

        return self.processor(**processor_kwargs)

    def __call__(self, features: list[Dict[str, Any]]) -> BatchFeature:
        batch = {}
        keys = list(set().union(*(elem.keys() for elem in features)))

        for key in keys:
            values = [elem[key] for elem in features if key in elem]
            if key == "vlm_content":
                vlm_inputs = self._collate_vlm_content(values)
                for k, v in vlm_inputs.items():
                    batch[k] = v

                if "vtc" in self.model_type:
                    batch["image_wise_encoding"] = torch.tensor(
                        [v["image_wise_encoding"] for v in values]
                    )
                    batch["num_views"] = torch.tensor([v["num_views"] for v in values])
                    if "num_frames" in values[0]:
                        batch["num_frames"] = torch.tensor([v["num_frames"] for v in values])

            elif key == "vlm_content_list":
                all_vlm_contents = []
                for sample_contents in values:
                    all_vlm_contents.extend(sample_contents)

                vlm_inputs = self._collate_vlm_content(all_vlm_contents)
                for k, v in vlm_inputs.items():
                    batch[k] = v

                if "vtc" in self.model_type:
                    batch["image_wise_encoding"] = torch.tensor([1] * len(all_vlm_contents))
                    batch["num_views"] = torch.tensor(
                        [
                            content["num_views"]
                            for sample_contents in values
                            for content in sample_contents
                        ]
                    )
                    if "num_frames" in all_vlm_contents[0]:
                        batch["num_frames"] = torch.tensor(
                            [
                                content["num_frames"]
                                for sample_contents in values
                                for content in sample_contents
                            ]
                        )

            elif key in ("pixel_values", "image_grid_thw", "attention_mask", "input_ids"):
                raise Exception("Not implemented")

            else:
                batch[key] = torch.from_numpy(np.stack(values))
        return BatchFeature(data={"inputs": batch})

    def __str__(self):
        return f"WorldMultiDreamerDataCollator(model_name={self.model_name}, model_type={self.model_type})"


class WorldMultiDreamerProcessor(BaseProcessor):
    data_collator_class = WorldMultiDreamerDataCollator

    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None = None,
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        image_max_area: int = 65536,
        image_resize_m: int = 32,
        random_crop_fraction: float | None = None,
        random_rotation_angle: int | None = None,
        color_jitter_params: dict[str, float] | None = None,
        formalize_language: bool = True,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        model_type: Literal["qwen3_vl", "vtc_qwen3_vl"] = "qwen3_vl",
        max_state_dim: int = 32,
        max_action_dim: int = 64,
        apply_sincos_state_encoding: bool = False,
        max_action_horizon: int = 16,
        use_relative_action: bool = False,
        embodiment_id_mapping: dict[str, int] | None = None,
        transformers_loading_kwargs: dict = {"trust_remote_code": True, "use_fast": True},
        general_embodiment_train_ratio: float = 0,
        conversation_image_first: bool = False,
    ):
        self.modality_configs = parse_modality_configs(modality_configs)

        self.state_action_processor = StateActionProcessor(
            modality_configs=modality_configs,
            statistics=statistics,
            use_percentiles=use_percentiles,
            clip_outliers=clip_outliers,
            apply_sincos_state_encoding=apply_sincos_state_encoding,
            use_relative_action=use_relative_action,
        )

        self.use_percentiles = use_percentiles
        self.clip_outliers = clip_outliers
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action

        self.formalize_language = formalize_language
        self.model_name = model_name
        self.model_type = model_type

        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.max_action_horizon = max_action_horizon

        self.image_max_area = image_max_area
        self.image_resize_m = image_resize_m
        self.random_crop_fraction = random_crop_fraction
        self.random_rotation_angle = random_rotation_angle
        self.color_jitter_params = color_jitter_params

        self.processor = build_processor(model_name, transformers_loading_kwargs)
        self.processor.tokenizer.padding_side = "left"
        self.embodiment_id_mapping = dict(
            embodiment_id_mapping
            if embodiment_id_mapping is not None
            else EMBODIMENT_TAG_TO_PROJECTOR_INDEX
        )

        self.general_embodiment_train_ratio = general_embodiment_train_ratio
        self.conversation_image_first = conversation_image_first

        self.train_image_transform, self.eval_image_transform = (
            build_image_transformations_albumentations(
                image_max_area=image_max_area,
                image_resize_m=image_resize_m,
                random_crop_fraction=random_crop_fraction,
                random_rotation_angle=random_rotation_angle,
                color_jitter_params=color_jitter_params,
            )
        )
        self._collator = self.data_collator_class(
            model_name=model_name,
            model_type=model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        self.train()

    @property
    def collator(self):
        return self._collator

    def train(self):
        super().train()
        self.state_action_processor.train()

    def eval(self):
        super().eval()
        self.state_action_processor.eval()

    def set_statistics(
        self,
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]],
        override: bool = False,
    ) -> None:
        self.state_action_processor.set_statistics(statistics, override=override)

        self.action_dim = {}
        for embodiment_tag in self.state_action_processor.statistics:
            self.action_dim[embodiment_tag] = self.state_action_processor.get_action_dim(
                embodiment_tag
            )

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ):
        out_dict = {}
        start_idx = 0
        joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)
        for key in joint_groups:
            joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                key
            ]["dim"].item()
            out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
            start_idx += joint_dim

        return self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=state
        )

    def _apply_vlm_processing(
        self, images: np.ndarray | list[np.ndarray], language: str
    ) -> BatchFeature:
        pil_images = [Image.fromarray(np.transpose(v, (1, 2, 0))) for v in images]

        if not self.conversation_image_first:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": language},
                        *[{"type": "image", "image": img} for img in pil_images],
                    ],
                }
            ]
        else:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in pil_images],
                        {"type": "text", "text": language},
                    ],
                }
            ]

        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )

        return {
            "vlm_content": {
                "text": text,
                "images": pil_images,
                "conversation": conversation,
            }
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
    ):
        assert len(messages) == 1
        content = messages[0]["content"]
        embodiment_tag = content.embodiment
        action_data = content.actions
        state_data = content.states

        normalized_states, normalized_actions = self.state_action_processor.apply(
            state=state_data,
            action=action_data,
            embodiment_tag=embodiment_tag.value,
        )

        if normalized_actions:
            action_keys = self.modality_configs[embodiment_tag.value]["action"].modality_keys
            normalized_actions = torch.cat(
                [torch.from_numpy(normalized_actions[key]) for key in action_keys], dim=-1
            )
            action_dim = normalized_actions.shape[1]
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        normalized_actions.shape[0],
                        self.max_action_dim - normalized_actions.shape[1],
                    ),
                ],
                dim=-1,
            )
            action_horizon = normalized_actions.shape[0]
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        self.max_action_horizon - normalized_actions.shape[0],
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )
            action_mask = torch.ones_like(normalized_actions)
            action_mask[action_horizon:] = 0
            action_mask[:, action_dim:] = 0
        else:
            assert not self.training, "Action is required in training mode"
            normalized_actions = None
            action_mask = None

        state_keys = self.modality_configs[embodiment_tag.value]["state"].modality_keys
        normalized_states = torch.cat(
            [torch.from_numpy(normalized_states[key]) for key in state_keys], dim=-1
        )
        normalized_states = torch.cat(
            [
                normalized_states,
                torch.zeros(
                    normalized_states.shape[0], self.max_state_dim - normalized_states.shape[1]
                ),
            ],
            dim=-1,
        )

        if self.training:
            image_transform = self.train_image_transform
        else:
            image_transform = self.eval_image_transform
        image_keys = self.modality_configs[embodiment_tag.value]["video"].modality_keys

        if self.formalize_language:
            language = content.text.lower()
            language = re.sub(r"[^\w\s]", "", language)
        else:
            language = content.text

        vlm_inputs = self._get_vlm_inputs(
            image_keys=image_keys,
            images=content.images,
            image_transform=image_transform,
            language=language,
        )

        transformed_inputs = {}
        transformed_inputs.update(vlm_inputs)
        if normalized_states is not None:
            transformed_inputs["state"] = normalized_states.to(torch.get_default_dtype())
        if normalized_actions is not None:
            transformed_inputs["action"] = normalized_actions.to(torch.get_default_dtype())
        if action_mask is not None:
            transformed_inputs["action_mask"] = action_mask

        if (
            self.training
            and self.general_embodiment_train_ratio != 0
            and random.random() < self.general_embodiment_train_ratio
        ):
            transformed_inputs["embodiment_id"] = self.embodiment_id_mapping["general_embodiment"]
        else:
            transformed_inputs["embodiment_id"] = self.embodiment_id_mapping[embodiment_tag.value]

        return transformed_inputs

    def _get_vlm_inputs(
        self,
        image_keys: list[str],
        images: list[Image.Image],
        image_transform: transforms.Compose | A.Compose,
        language: str,
    ):
        temporal_stacked_images = {}

        replay = None
        for view in image_keys:
            assert view in images, f"{view} not in {images}"
            transformed_images, replay = apply_with_replay(image_transform, images[view], replay)
            temporal_stacked_images[view] = torch.stack(transformed_images)

        for k, v in temporal_stacked_images.items():
            assert isinstance(k, str), f"{k} is not a string"
            assert isinstance(v, torch.Tensor), f"{v} is not a torch tensor"
            assert v.ndim == 4, f"{v} is not a 4D tensor"
            assert v.dtype == torch.uint8, f"{v} is not a uint8 tensor"
            assert v.shape[1] == 3, f"{v} is not a 3 channel tensor"

        T = temporal_stacked_images[image_keys[0]].shape[0]

        stacked_images = []
        for t in range(T):
            for view in image_keys:
                stacked_images.append(temporal_stacked_images[view][t].numpy())
        vlm_inputs = self._apply_vlm_processing(stacked_images, language)

        if "vtc" in self.model_type:
            vlm_inputs["vlm_content"]["image_wise_encoding"] = True
            vlm_inputs["vlm_content"]["num_views"] = len(image_keys)
            vlm_inputs["vlm_content"]["num_frames"] = T

            return vlm_inputs

    def save_pretrained(self, save_directory: str | Path) -> list[Path]:
        save_directory.mkdir(parents=True, exist_ok=True)
        main_config_file = Path(save_directory) / "processor_config.json"
        statistics_file = Path(save_directory) / "statistics.json"
        embodiment_id_file = Path(save_directory) / "embodiment_id.json"

        config = {
            "processor_class": self.__class__.__name__,
            "processor_kwargs": {
                "modality_configs": to_json_serializable(self.modality_configs),
                "image_max_area": self.image_max_area,
                "image_resize_m": self.image_resize_m,
                "random_crop_fraction": self.random_crop_fraction,
                "random_rotation_angle": self.random_rotation_angle,
                "color_jitter_params": self.color_jitter_params,
                "model_name": self.model_name,
                "model_type": self.model_type,
                "formalize_language": self.formalize_language,
                "max_state_dim": self.max_state_dim,
                "max_action_dim": self.max_action_dim,
                "max_action_horizon": self.max_action_horizon,
                "use_percentiles": self.use_percentiles,
                "clip_outliers": self.clip_outliers,
                "apply_sincos_state_encoding": self.apply_sincos_state_encoding,
                "use_relative_action": self.use_relative_action,
                "general_embodiment_train_ratio": self.general_embodiment_train_ratio,
                "conversation_image_first": self.conversation_image_first,
            },
        }
        with open(main_config_file, "w") as f:
            json.dump(config, f, indent=2)
        with open(statistics_file, "w") as f:
            json.dump(to_json_serializable(self.state_action_processor.statistics), f, indent=2)
        with open(embodiment_id_file, "w") as f:
            json.dump(self.embodiment_id_mapping, f, indent=2)
        return [main_config_file, statistics_file, embodiment_id_file]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs):
        transformers_loading_kwargs = kwargs.pop(
            "transformers_loading_kwargs", {"trust_remote_code": True}
        )
        pretrained_model_name_or_path = Path(pretrained_model_name_or_path)
        config_file = pretrained_model_name_or_path / "processor_config.json"
        statistics_file = pretrained_model_name_or_path / "statistics.json"
        embodiment_id_file = pretrained_model_name_or_path / "embodiment_id.json"
        is_local = os.path.isdir(pretrained_model_name_or_path)
        if not is_local:
            config_file = Path(cached_file(pretrained_model_name_or_path, "processor_config.json"))
            statistics_file = Path(cached_file(pretrained_model_name_or_path, "statistics.json"))
            embodiment_id_file = Path(
                cached_file(pretrained_model_name_or_path, "embodiment_id.json")
            )
        checkpoint_root = config_file.parent

        with open(config_file, "r") as f:
            config = json.load(f)
        with open(statistics_file, "r") as f:
            statistics = json.load(f)
        if embodiment_id_file.exists():
            with open(embodiment_id_file, "r") as f:
                embodiment_id_mapping = json.load(f)
        else:
            embodiment_id_mapping = None
        processor_kwargs = config["processor_kwargs"]
        processor_kwargs["model_name"] = _resolve_release_model_name(
            processor_kwargs.get("model_name"),
            pretrained_model_name_or_path,
            checkpoint_root,
        )
        processor_kwargs["statistics"] = statistics
        processor_kwargs["embodiment_id_mapping"] = embodiment_id_mapping

        if kwargs:
            modality_configs = kwargs.pop("modality_configs", {})
            for embodiment_tag, modality_config in modality_configs.items():
                processor_kwargs["modality_configs"][embodiment_tag] = modality_config
            override_keys = [
                "model_name",
                "model_type",
                "random_rotation_angle",
                "color_jitter_params",
                "use_relative_action",
                "general_embodiment_train_ratio",
                "max_action_horizon",
                "image_max_area",
                "image_resize_m",
                "random_crop_fraction",
                "formalize_language",
                "apply_sincos_state_encoding",
                "conversation_image_first",
            ]
            for key in override_keys:
                if key in kwargs:
                    override = kwargs.pop(key)
                    if override is not None:
                        processor_kwargs[key] = override
        return cls(**processor_kwargs, transformers_loading_kwargs=transformers_loading_kwargs)


from world_multidreamer.configs.model.world_multidreamer import WorldMultiDreamerConfig  


AutoProcessor.register(WorldMultiDreamerConfig, WorldMultiDreamerProcessor, exist_ok=True)
