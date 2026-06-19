from __future__ import annotations

import os

from accelerate import load_checkpoint_in_model
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor

from world_multidreamer.utils.dist import rank_zero_print as _print

from .layer_wrapper import LayerWrapper
from .modeling_qwen3_vl import Qwen3VLForConditionalGeneration


def _inject_vision_configs(base_config, robo_rayrope_config=None):
    if robo_rayrope_config is None:
        return
    setattr(base_config.vision_config, "robo_rayrope", dict(robo_rayrope_config))
    _print(f"[i] Robo-RayRoPE config injected into vision_config: {robo_rayrope_config}")


class VTC_Qwen3VL(Qwen3VLForConditionalGeneration):
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        robo_rayrope_config=None,
        **kwargs,
    ):
        download_kwargs = _pop_download_kwargs(kwargs)
        is_vtc = _is_vtc_source(pretrained_model_name_or_path)
        config = _load_backbone_config(pretrained_model_name_or_path, is_vtc, download_kwargs)
        _inject_vision_configs(config, robo_rayrope_config)

        if is_vtc:
            model = Qwen3VLForConditionalGeneration._from_config(config, **kwargs)
        else:
            config_arg = {"config": config} if robo_rayrope_config is not None else {}
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                pretrained_model_name_or_path,
                **config_arg,
                **download_kwargs,
                **kwargs,
            )

        _wrap_language_layers(model)
        if is_vtc:
            _load_vtc_checkpoint(model, pretrained_model_name_or_path, download_kwargs)
        return model


def _pop_download_kwargs(kwargs: dict) -> dict:
    return {key: kwargs.pop(key) for key in ("revision", "cache_dir", "token") if key in kwargs}


def _is_vtc_source(path_or_repo: str) -> bool:
    return "vtc" in str(path_or_repo).lower()


def _load_backbone_config(path_or_repo: str, is_vtc: bool, download_kwargs: dict):
    if is_vtc:
        _print(f"[i] Loading VTC checkpoint with Qwen3-VL reference config: {path_or_repo}")
        return AutoConfig.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    _print(f"[i] Loading Qwen3-VL checkpoint: {path_or_repo}")
    return AutoConfig.from_pretrained(path_or_repo, **download_kwargs)


def _wrap_language_layers(model) -> None:
    for layer_idx, layer in enumerate(model.model.language_model.layers):
        model.model.language_model.layers[layer_idx] = LayerWrapper(
            layer,
            layer_idx=layer_idx,
            internal_projection=4,
            img_pattern=[151652],
            compression_token_count=1,
        )


def _load_vtc_checkpoint(model, path_or_repo: str, download_kwargs: dict) -> None:
    local_dir = path_or_repo if os.path.isdir(path_or_repo) else snapshot_download(path_or_repo, **download_kwargs)
    processor = AutoProcessor.from_pretrained(path_or_repo, **download_kwargs)
    model.resize_token_embeddings(len(processor.tokenizer))
    load_checkpoint_in_model(model, local_dir, device_map={"": "cpu"})
    _print(f"[VTC] weights loaded from {local_dir}")
