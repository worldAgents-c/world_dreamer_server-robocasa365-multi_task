from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor

from world_multidreamer.data.embodiment_tags import EmbodimentTag
from world_multidreamer.data.interfaces import BaseProcessor


@dataclass(slots=True)
class LoaderResult:
    model: Any
    processor: BaseProcessor
    embodiment_tag: EmbodimentTag
    modality_configs: dict
    collate_fn: Any
    language_key: str


class PolicyLoader:
    @staticmethod
    def load(
        *,
        embodiment_tag: EmbodimentTag,
        model_path: str,
        device: int | str,
        sample_timestep_from_beta_dist: bool = False,
        denoising_timesteps: list[float] | None = None,
    ) -> LoaderResult:
        model_dir = _local_or_snapshot(model_path)
        model = _open_model(model_dir, device)
        _set_sampling_options(model, sample_timestep_from_beta_dist, denoising_timesteps)

        processor = _open_processor(model_dir, model)
        modality_configs = processor.get_modality_configs()[embodiment_tag.value]
        return LoaderResult(
            model=model,
            processor=processor,
            embodiment_tag=embodiment_tag,
            modality_configs=modality_configs,
            collate_fn=processor.collator,
            language_key=_single_language_key(modality_configs),
        )


def _local_or_snapshot(model_path: str) -> Path:
    path = Path(model_path)
    return path if path.exists() else Path(snapshot_download(model_path))


def _open_model(model_dir: Path, device: int | str) -> Any:
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_dir,
        config=config,
        device_map=device,
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return model


def _open_processor(model_dir: Path, model: Any) -> BaseProcessor:
    processor_dir = model_dir / "processor"
    processor: BaseProcessor = AutoProcessor.from_pretrained(
        processor_dir if processor_dir.exists() else model_dir
    )
    if getattr(model.config, "conversation_image_first", False):
        processor.conversation_image_first = True
        print("[WorldMultiDreamerPolicy] conversation_image_first=True")
    processor.eval()
    return processor


def _set_sampling_options(
    model: Any,
    sample_timestep_from_beta_dist: bool,
    denoising_timesteps: list[float] | None,
) -> None:
    action_model = getattr(model, "action_model", None)
    if action_model is None:
        return
    if sample_timestep_from_beta_dist:
        action_model.sample_timestep_from_beta_dist = True
        print("[Policy] inference timestep sampling: beta distribution")
    if denoising_timesteps is not None:
        action_model.denoising_timesteps = denoising_timesteps
        print(f"[Policy] fixed denoising timesteps: {denoising_timesteps}")


def _single_language_key(modality_configs: dict) -> str:
    config = modality_configs["language"]
    if len(config.delta_indices) != 1 or len(config.modality_keys) != 1:
        raise AssertionError("This RoboCasa365 runtime expects one language key and one delta index")
    return config.modality_keys[0]
