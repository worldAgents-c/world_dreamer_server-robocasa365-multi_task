import os
from typing import Optional

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import is_torchdynamo_compiling

from world_multidreamer.model.modules.backbone.modeling_vtc import VTC_Qwen3VL
from world_multidreamer.utils.dist import rank_zero_print as _print


# Qwen3-VL attention implementation; override with ``WMD_ATTN_IMPL``.
_DEFAULT_ATTN_IMPL = os.environ.get("WMD_ATTN_IMPL", "flash_attention_2")


class VTCQwen3VLBackbone(nn.Module):
    def __init__(
        self,
        model_name: str,
        tune_llm: bool = False,
        tune_visual: bool = False,
        select_layer: int = -1,
        reproject_vision: bool = False,
        use_flash_attention: bool = False,
        load_bf16: bool = False,
        tune_top_llm_layers: int = 0,
        trainable_params_fp32: bool = False,
        use_task_context_tokens: bool = False,
        context_output_mode: str = "context_only",
        num_context_tokens: int = 8,
        robo_rayrope_config: Optional[dict] = None,
        transformers_loading_kwargs: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__()
        assert not reproject_vision, "Reproject vision is not implemented here, set to False"

        # Normalize HF loading kwargs before passing them through load paths.
        transformers_loading_kwargs = dict(transformers_loading_kwargs or {})
        transformers_loading_kwargs.setdefault("trust_remote_code", True)

        skip_pretrained_weights = kwargs.pop("skip_pretrained_weights", False)
        if skip_pretrained_weights:
            _print("[i] Creating VTC-Qwen3-VL architecture only (weights from checkpoint)")
            from transformers import AutoConfig

            from world_multidreamer.model.modules.backbone.modeling_vtc import LayerWrapper

            backbone_config = AutoConfig.from_pretrained(model_name, **transformers_loading_kwargs)
            if robo_rayrope_config is not None:
                setattr(backbone_config.vision_config, "robo_rayrope", dict(robo_rayrope_config))
            backbone_config._attn_implementation = _DEFAULT_ATTN_IMPL
            self.qwen_model = VTC_Qwen3VL._from_config(backbone_config)
            for layer_idx in range(len(self.qwen_model.model.language_model.layers)):
                self.qwen_model.model.language_model.layers[layer_idx] = LayerWrapper(
                    self.qwen_model.model.language_model.layers[layer_idx],
                    layer_idx=layer_idx,
                    internal_projection=4,
                    img_pattern=[151652],
                    compression_token_count=1,
                )
            if load_bf16:
                self.qwen_model = self.qwen_model.to(torch.bfloat16)
        else:
            _print(f"[i] Loading VTC-Qwen3-VL model from {model_name}")
            self.qwen_model = VTC_Qwen3VL.from_pretrained(
                model_name,
                robo_rayrope_config=robo_rayrope_config,
                attn_implementation=_DEFAULT_ATTN_IMPL,
                torch_dtype=torch.bfloat16,
                **transformers_loading_kwargs,
            )
        self.qwen_linear = torch.nn.Identity()
        self.use_task_context_tokens = bool(use_task_context_tokens)
        self.context_output_mode = context_output_mode
        self.num_context_tokens = int(num_context_tokens)

        if self.use_task_context_tokens:
            feature_dim = self.qwen_model.model.language_model.config.hidden_size
            self._init_context_token_modules(feature_dim)

        total_layers = len(self.qwen_model.model.language_model.layers)

        if isinstance(select_layer, (list, tuple)):
            hs_indices = sorted({int(i) for i in select_layer})
        else:
            hs_indices = [int(select_layer)]

        for k in hs_indices:
            assert 0 <= k <= total_layers, f"select_layer {k} out of range 0..{total_layers}"

        max_k = hs_indices[-1]
        while len(self.qwen_model.model.language_model.layers) > max_k:
            self.qwen_model.model.language_model.layers.pop(-1)

        self.select_layers = hs_indices
        self._hs_idx = lambda k: k

        _print(
            f"\n[i] Select layers (hs indices): {self.select_layers} "
            f"of total_layers={total_layers}; kept {max_k} blocks"
        )

        self.set_trainable_parameters(
            tune_llm, tune_visual, tune_top_llm_layers, print_params=False
        )
        if load_bf16 and trainable_params_fp32:
            for n, p in self.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.float32)
                    _print(f"Casting trainable parameter {n} to fp32")

    def _init_context_token_modules(self, feature_dim: int) -> None:
        if self.context_output_mode not in {"full", "context_only"}:
            raise ValueError(f"Unsupported context_output_mode '{self.context_output_mode}' for VTC backbone.")
        if self.num_context_tokens <= 0:
            raise ValueError("`num_context_tokens` must be > 0 when `use_task_context_tokens` is enabled.")
        self.context_token_bank = nn.Parameter(torch.randn(self.num_context_tokens, feature_dim) * 0.02)

        _print("\n[i] context_token_bank initialized in VTCQwen3VLBackbone:")
        _print(f"  Shape: {self.context_token_bank.shape}")
        _print(f"  Dtype: {self.context_token_bank.dtype}")
        try:
            _print(f"  Min: {self.context_token_bank.min().item():.6f}")
            _print(f"  Max: {self.context_token_bank.max().item():.6f}")
            _print(f"  Mean: {self.context_token_bank.mean().item():.6f}")
            _print(f"  Std: {self.context_token_bank.std().item():.6f}")
        except RuntimeError as e:
            if "meta tensors" in str(e):
                _print("  (Statistics not available - meta tensor)")
            else:
                raise

    def set_trainable_parameters(
        self,
        tune_llm: bool,
        tune_visual: bool,
        tune_top_llm_layers: int = 0,
        print_params: bool = True,
    ):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        for p in self.parameters():
            p.requires_grad = True
        if not tune_llm:
            self.qwen_model.model.language_model.requires_grad_(False)
            self.qwen_model.lm_head.requires_grad_(False)
        if not tune_visual:
            self.qwen_model.model.visual.requires_grad_(False)
            # Keep Robo-RayRoPE trainable when the vision tower is frozen.
            if (
                hasattr(self.qwen_model.model.visual, "robo_rayrope_adapter")
                and self.qwen_model.model.visual.robo_rayrope_adapter is not None
            ):
                self.qwen_model.model.visual.robo_rayrope_adapter.requires_grad_(True)

        if tune_top_llm_layers > 0:
            for layer in self.qwen_model.model.language_model.layers[-tune_top_llm_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        if print_params:
            _print("=" * 50)
            _print(f"[i] Tune backbone llm: {self.tune_llm}")
            _print(f"[i] Tune backbone vision tower: {self.tune_visual}")
            if tune_top_llm_layers > 0:
                _print(f"[i] Tune top {tune_top_llm_layers} LLM layers")
            _print("=" * 50 + "\n")

            trainable_params = 0
            total_params = 0
            trainable_param_names = []
            for name, p in self.named_parameters():
                total_params += p.numel()
                if p.requires_grad:
                    trainable_params += p.numel()
                    trainable_param_names.append(name)

            _print(
                f"[i] Backbone trainable parameters: {trainable_params:,} / {total_params:,} "
                f"({100 * trainable_params / total_params:.2f}%)"
            )

            if not tune_llm and not tune_visual:
                for name in trainable_param_names:
                    _print(f"[i] Backbone trainable parameter: {name}")
            if trainable_params == 0:
                _print("[w] No backbone trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        if self.training:
            if self.qwen_model and not self.tune_llm:
                self.qwen_model.eval()
            if self.qwen_model.model.visual and not self.tune_visual:
                self.qwen_model.model.visual.eval()
            robo_rayrope_adapter = getattr(
                self.qwen_model.model.visual, "robo_rayrope_adapter", None
            )
            if robo_rayrope_adapter is not None:
                robo_rayrope_adapter.train()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _forward_qwen_with_context_tokens(self, qwen_input: dict):
        input_ids = qwen_input.get("input_ids", None)
        attention_mask = qwen_input.get("attention_mask", None)
        position_ids = qwen_input.get("position_ids", None)
        past_key_values = qwen_input.get("past_key_values", None)
        inputs_embeds = qwen_input.get("inputs_embeds", None)
        pixel_values = qwen_input.get("pixel_values", None)
        pixel_values_videos = qwen_input.get("pixel_values_videos", None)
        image_grid_thw = qwen_input.get("image_grid_thw", None)
        video_grid_thw = qwen_input.get("video_grid_thw", None)
        cache_position = qwen_input.get("cache_position", None)
        image_wise_encoding = qwen_input.get("image_wise_encoding", None)
        num_views = qwen_input.get("num_views", None)
        num_frames = qwen_input.get("num_frames", None)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.qwen_model.model.get_input_embeddings()(input_ids)

        device = inputs_embeds.device
        image_mask = None
        video_mask = None

        vision_kwargs = {}
        if num_frames is not None:
            vision_kwargs["num_frames"] = (
                int(num_frames[0]) if isinstance(num_frames, torch.Tensor) else int(num_frames)
            )
        if num_views is not None:
            vision_kwargs["num_views"] = (
                int(num_views[0]) if isinstance(num_views, torch.Tensor) else int(num_views)
            )
        if "robo_rayrope_K" in qwen_input:
            vision_kwargs["robo_rayrope_K"] = qwen_input["robo_rayrope_K"]
        if "robo_rayrope_T_base_cam" in qwen_input:
            vision_kwargs["robo_rayrope_T_base_cam"] = qwen_input["robo_rayrope_T_base_cam"]

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.qwen_model.model.get_image_features(
                pixel_values, image_grid_thw, **vision_kwargs
            )
            image_embeds = torch.cat(image_embeds, dim=0).to(device, inputs_embeds.dtype)
            image_mask, _ = self.qwen_model.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.qwen_model.model.get_video_features(
                pixel_values_videos, video_grid_thw
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(device, inputs_embeds.dtype)
            _, video_mask = self.qwen_model.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(
                    img_embed.device
                )
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        bsz = inputs_embeds.size(0)
        placeholder_token_id = 248068

        context_embeds = (
            self.context_token_bank.to(inputs_embeds.dtype).unsqueeze(0).expand(bsz, -1, -1)
        )
        full_emb = torch.cat([inputs_embeds, context_embeds], dim=1)

        context_mask = torch.ones(
            bsz, self.num_context_tokens, dtype=attention_mask.dtype, device=device
        )
        full_att_mask = torch.cat([attention_mask, context_mask], dim=1)

        if visual_pos_masks is not None:
            vis_pad = torch.zeros(
                bsz, self.num_context_tokens, dtype=visual_pos_masks.dtype, device=device
            )
            visual_pos_masks = torch.cat([visual_pos_masks, vis_pad], dim=1)

        context_ids = torch.full(
            (bsz, self.num_context_tokens),
            placeholder_token_id,
            dtype=input_ids.dtype,
            device=device,
        )
        extended_input_ids = torch.cat([input_ids, context_ids], dim=1)

        # 3D position_ids matching Qwen3VLModel.forward.
        if position_ids is None:
            attention_mask_tensor = (
                full_att_mask
                if not isinstance(full_att_mask, dict)
                else full_att_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = (
                        attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    )
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Compiled prefill is identified by sequence length.
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (extended_input_ids is not None and extended_input_ids.shape[1] != 1)
                or (full_emb is not None and full_emb.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (
                prefill_compiled_stage or prefill_noncompiled_stage
            ) or self.qwen_model.model.rope_deltas is None:
                position_ids, rope_deltas = self.qwen_model.model.get_rope_index(
                    extended_input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.qwen_model.model.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = full_emb.shape
                delta = (
                    (cache_position[0] + self.qwen_model.model.rope_deltas).to(device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.qwen_model.model.language_model(
            input_ids=extended_input_ids,
            position_ids=position_ids,
            attention_mask=full_att_mask,
            past_key_values=past_key_values,
            inputs_embeds=full_emb,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            output_hidden_states=True,
            image_wise_encoding=image_wise_encoding,
            num_views=num_views,
        )

        return outputs.last_hidden_state, full_att_mask

    def forward_qwen(self, vl_input: BatchFeature) -> BatchFeature:
        if "pixel_values" in vl_input and vl_input["pixel_values"].ndim == 3:
            pv = vl_input["pixel_values"]
            vl_input["pixel_values"] = pv.reshape(-1, pv.shape[-1])

        if "image_grid_thw" in vl_input and vl_input["image_grid_thw"].ndim == 3:
            grid = vl_input["image_grid_thw"]
            vl_input["image_grid_thw"] = grid.reshape(-1, 3)

        image_mask = None
        if "input_ids" in vl_input:
            image_token_id = self.qwen_model.model.config.image_token_id
            image_mask = vl_input["input_ids"] == image_token_id  # [B, L]

        if self.use_task_context_tokens:
            last_hs, attn_mask = self._forward_qwen_with_context_tokens(vl_input)

            if self.context_output_mode == "context_only":
                features = last_hs[:, -self.num_context_tokens :, :]
                attn_mask = attn_mask[:, -self.num_context_tokens :]
                if image_mask is not None:
                    image_mask = image_mask[:, -self.num_context_tokens :]
            else:
                features = last_hs

            features = self.qwen_linear(features)
            return features, attn_mask, image_mask
        else:
            qwen_output = self.qwen_model(**vl_input, output_hidden_states=True, return_dict=True)
            attn_mask = vl_input["attention_mask"]

            hs = qwen_output.hidden_states
            selected_indices = [self._hs_idx(i) for i in self.select_layers]
            feats = [hs[idx] for idx in selected_indices]

            linearized = [self.qwen_linear(feat) for feat in feats]
            features = linearized[0] if len(linearized) == 1 else linearized
            return features, attn_mask, image_mask

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()
        keys_to_use = [
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "image_wise_encoding",
            "num_views",
        ]
        filtered = {k: vl_input[k] for k in keys_to_use}
        if "num_frames" in vl_input:
            filtered["num_frames"] = vl_input["num_frames"]
        if "robo_rayrope_K" in vl_input:
            filtered["robo_rayrope_K"] = vl_input["robo_rayrope_K"]
        if "robo_rayrope_T_base_cam" in vl_input:
            filtered["robo_rayrope_T_base_cam"] = vl_input["robo_rayrope_T_base_cam"]
        vl_input = filtered
        outputs, attention_mask, image_mask = self.forward_qwen(vl_input)

        return BatchFeature(
            data={
                "backbone_features": outputs,
                "backbone_attention_mask": attention_mask,
                "image_mask": image_mask,
            }
        )
