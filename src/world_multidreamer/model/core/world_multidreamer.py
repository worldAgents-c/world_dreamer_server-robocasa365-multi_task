import os
from pathlib import Path
from typing import Tuple

from world_multidreamer.configs.model.world_multidreamer import WorldMultiDreamerConfig
from world_multidreamer.model.modules.trajectory_head.trajectory_transformer import TrajectoryHead
from world_multidreamer.model.modules.backbone.adapter import VTCQwen3VLBackbone
from world_multidreamer.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
from world_multidreamer.model.modules.prompt_routing import PromptRouter, PromptRoutingResult
from world_multidreamer.utils.dist import rank_zero_print as _print
import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import cached_file
import tree


def _is_relative_release_path(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if os.path.isabs(value):
        return False
    if "://" in value:
        return False
    # HF repo ids and local relative folders both lack a scheme. Treat a
    # single path component or relative path as release-local only when that
    # folder actually exists beside the checkpoint, or after fetching it from
    # a remote checkpoint snapshot.
    return True


def _resolve_release_model_name(model_name: str, checkpoint_ref) -> str:
    if not _is_relative_release_path(model_name):
        return model_name

    checkpoint_path = Path(str(checkpoint_ref))
    if checkpoint_path.is_dir():
        candidate = checkpoint_path / model_name
        if candidate.is_dir():
            return str(candidate.resolve())
        return model_name

    try:
        config_path = Path(cached_file(checkpoint_ref, f"{model_name}/config.json"))
    except Exception:
        return model_name
    candidate = config_path.parent
    if candidate.is_dir():
        return str(candidate)
    return model_name


def _resolve_release_file_path(path_value: str | None, checkpoint_ref) -> str | None:
    if not _is_relative_release_path(path_value):
        return path_value

    checkpoint_path = Path(str(checkpoint_ref))
    if checkpoint_path.is_dir():
        candidate = checkpoint_path / path_value
        if candidate.is_file():
            return str(candidate.resolve())
        return path_value

    try:
        return str(Path(cached_file(checkpoint_ref, path_value)))
    except Exception:
        return path_value


class WorldMultiDreamerActionModel(nn.Module):

    supports_gradient_checkpointing = True

    def __init__(self, config: WorldMultiDreamerConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        config.diffusion_model_cfg.setdefault("attention_head_dim", 64)
        config.diffusion_model_cfg.setdefault("depth_condition_fusion", 4)
        config.diffusion_model_cfg.setdefault("depth_trajectory_refinement", 8)
        config.diffusion_model_cfg.setdefault("dropout", 0.2)
        config.diffusion_model_cfg.setdefault("final_dropout", True)
        config.diffusion_model_cfg.setdefault("num_attention_heads", 24)
        config.diffusion_model_cfg.setdefault("output_dim", 1024)
        config.diffusion_model_cfg.setdefault("positional_embeddings", "rope_sa_only")
        config.diffusion_model_cfg.setdefault("rope_theta", 10000.0)
        config.diffusion_model_cfg.setdefault("temb_type", "input_token")
        config.diffusion_model_cfg.setdefault("use_swiglu", True)
        config.diffusion_model_cfg.setdefault("action_model_max_seq_len", 1024)
        config.diffusion_model_cfg.setdefault("pre_norm", "layer_norm")
        config.diffusion_model_cfg.setdefault("qk_norm", "rms_norm")
        config.diffusion_model_cfg.setdefault("sa_dim", config.input_embedding_dim)
        config.diffusion_model_cfg.setdefault("vl_dim", config.backbone_embedding_dim)
        self.model = TrajectoryHead(
            **config.diffusion_model_cfg,
        )
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        self.prompt_router = None
        self.enable_prompt_routing = bool(getattr(config, "enable_prompt_routing", False))
        self._prompt_debug_prints = 0
        if self.enable_prompt_routing:
            injection_site = getattr(config, "prompt_injection_site", "action_head_vl")
            if injection_site not in ("action_head_vl", "action_head"):
                raise ValueError(
                    "Only action-head VL condition prompt injection is supported in the "
                    f"minimal implementation; got prompt_injection_site={injection_site!r}"
                )
            condition_dim = int(getattr(self.model, "vl_dim", config.backbone_embedding_dim))
            prompt_hidden_dim = getattr(config, "prompt_hidden_dim", None)
            if prompt_hidden_dim is not None and int(prompt_hidden_dim) != condition_dim:
                raise ValueError(
                    "prompt_hidden_dim must match the action-head condition token dim "
                    f"({condition_dim}) for token append injection; got {prompt_hidden_dim}"
                )
            selector_hidden_dim = getattr(config, "selector_hidden_dim", None) or condition_dim
            self.prompt_router = PromptRouter(
                condition_dim=condition_dim,
                num_groups=getattr(config, "num_prompt_groups", 5),
                num_prompt_tokens=getattr(config, "num_prompt_tokens", 5),
                prompt_init_std=getattr(config, "prompt_init_std", 0.02),
                selector_hidden_dim=selector_hidden_dim,
                selector_type=getattr(config, "selector_type", "mlp"),
                prompt_routing=getattr(config, "prompt_routing", "softmax"),
                use_gumbel=getattr(config, "use_gumbel", False),
                gumbel_tau=getattr(config, "gumbel_tau", 1.0),
                state_dim=self.input_embedding_dim,
            )
            _print(
                "[PromptRouting] enabled: "
                f"groups={self.prompt_router.num_groups}, "
                f"tokens={self.prompt_router.num_prompt_tokens}, "
                f"condition_dim={condition_dim}, "
                f"routing={self.prompt_router.prompt_routing}, "
                f"use_gumbel={self.prompt_router.use_gumbel}"
            )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.state_dropout_prob = config.state_dropout_prob
        self.mask_token = (
            nn.Parameter(0.02 * torch.randn(1, 1, self.input_embedding_dim))
            if self.state_dropout_prob > 0
            else None
        )

        self.state_additive_noise_scale = config.state_additive_noise_scale

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        use_lora = getattr(self.config, "action_model_use_lora", False)
        if use_lora:
            tune_diffusion_model = False

        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            if self.state_dropout_prob > 0:
                self.mask_token.requires_grad_(False)

        if use_lora:
            self._apply_action_model_lora()
        elif not tune_diffusion_model:
            self.model.requires_grad_(False)

        if not tune_vlln:
            self.vlln.requires_grad_(False)

        _print(f"[TrajectoryHead] Tune action model projector: {self.tune_projector}")
        _print(f"[TrajectoryHead] Tune action model diffusion model: {self.tune_diffusion_model}")
        _print(f"[TrajectoryHead] Tune action model vlln: {self.tune_vlln}")
        _print(f"[TrajectoryHead] Action model LoRA: {use_lora}")

        if getattr(self.config, "train_prompt_only", False) or getattr(
            self.config, "freeze_base_policy", False
        ):
            if self.prompt_router is None:
                _print(
                    "[PromptRouting] train_prompt_only/freeze_base_policy requested, "
                    "but enable_prompt_routing=False; no prompt parameters were enabled."
                )
                for p in self.parameters():
                    p.requires_grad = False
            else:
                for name, p in self.named_parameters():
                    p.requires_grad = name.startswith("prompt_router.")
                prompt_trainable = sum(
                    p.numel() for p in self.prompt_router.parameters() if p.requires_grad
                )
                self.tune_projector = False
                self.tune_diffusion_model = False
                self.tune_vlln = False
                _print(
                    "[PromptRouting] Base action model frozen; "
                    f"trainable prompt/router params: {prompt_trainable:,}"
                )

        if not tune_projector and not tune_diffusion_model and not tune_vlln and not use_lora:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    _print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            _print("Warning: No action model trainable parameters found.")

    def _apply_action_model_lora(self):
        try:
            from peft import LoraConfig, inject_adapter_in_model
        except ImportError as e:
            raise ImportError(
                "peft is required for action_model_use_lora=True. Install with `pip install peft`."
            ) from e

        target_modules = list(
            getattr(
                self.config,
                "action_model_lora_target_modules",
                ["vl_qkv", "vl_proj", "sa_qkv", "sa_proj", "linear1", "linear2"],
            )
        )

        module_names = [name for name, _ in self.model.named_modules()]

        def _present(target: str) -> bool:
            dot_target = f".{target}"
            return any(n == target or n.endswith(dot_target) for n in module_names)

        filtered = [t for t in target_modules if _present(t)]
        skipped = [t for t in target_modules if t not in filtered]
        if skipped:
            _print(f"[ActionModel LoRA] Skipping absent target modules: {skipped}")
        if not filtered:
            raise ValueError(
                f"[ActionModel LoRA] None of the requested target modules "
                f"{target_modules} exist in the TrajectoryHead."
            )

        self.model.requires_grad_(False)

        lora_config = LoraConfig(
            r=int(getattr(self.config, "action_model_lora_rank", 16)),
            lora_alpha=int(getattr(self.config, "action_model_lora_alpha", 32)),
            lora_dropout=float(getattr(self.config, "action_model_lora_dropout", 0.0)),
            bias="none",
            target_modules=filtered,
        )
        inject_adapter_in_model(lora_config, self.model)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        ratio = (100.0 * trainable / total) if total > 0 else 0.0
        _print(
            f"[ActionModel LoRA] target_modules={filtered}, "
            f"r={lora_config.r}, alpha={lora_config.lora_alpha}, "
            f"dropout={lora_config.lora_dropout}"
        )
        _print(f"[ActionModel LoRA] trainable params: {trainable} / {total} ({ratio:.2f}%)")

    def set_frozen_modules_to_eval_mode(self):
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            if not self.tune_vlln:
                self.vlln.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _maybe_apply_prompt_routing(
        self,
        condition_tokens: torch.Tensor,
        state_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, PromptRoutingResult | None]:
        if self.prompt_router is None:
            return condition_tokens, attention_mask, None

        prompt_result = self.prompt_router.append_to_condition(
            condition_tokens=condition_tokens,
            attention_mask=attention_mask,
            state_tokens=state_tokens,
        )

        expected_tokens = condition_tokens.shape[1] + self.prompt_router.num_prompt_tokens
        assert prompt_result.condition_tokens.shape == (
            condition_tokens.shape[0],
            expected_tokens,
            condition_tokens.shape[2],
        ), (
            "Prompt-routed condition token shape mismatch: "
            f"base={tuple(condition_tokens.shape)}, "
            f"routed={tuple(prompt_result.condition_tokens.shape)}"
        )
        assert prompt_result.logits.shape == (
            condition_tokens.shape[0],
            self.prompt_router.num_groups,
        ), f"selector logits shape mismatch: {tuple(prompt_result.logits.shape)}"
        assert prompt_result.z_prompt.shape == (
            condition_tokens.shape[0],
            self.prompt_router.num_prompt_tokens,
            condition_tokens.shape[2],
        ), f"z_prompt shape mismatch: {tuple(prompt_result.z_prompt.shape)}"
        if attention_mask is not None:
            assert prompt_result.attention_mask is not None
            assert prompt_result.attention_mask.shape == (
                attention_mask.shape[0],
                attention_mask.shape[1] + self.prompt_router.num_prompt_tokens,
            ), f"prompt attention mask shape mismatch: {tuple(prompt_result.attention_mask.shape)}"

        debug = bool(getattr(self.config, "prompt_routing_debug", False))
        max_debug = int(getattr(self.config, "prompt_routing_debug_first_n", 1))
        if debug and self._prompt_debug_prints < max_debug:
            mask_shape = (
                None
                if prompt_result.attention_mask is None
                else tuple(prompt_result.attention_mask.shape)
            )
            _print(
                "[PromptRouting][debug] "
                f"prompt_bank={tuple(self.prompt_router.prompt_bank.shape)} "
                f"logits={tuple(prompt_result.logits.shape)} "
                f"z_prompt={tuple(prompt_result.z_prompt.shape)} "
                f"condition_tokens={tuple(prompt_result.condition_tokens.shape)} "
                f"attention_mask={mask_shape}"
            )
            self._prompt_debug_prints += 1

        return prompt_result.condition_tokens, prompt_result.attention_mask, prompt_result

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device

        embodiment_id = action_input.embodiment_id

        state_features = self.state_encoder(action_input.state, embodiment_id)

        if self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout) + self.mask_token * do_dropout

        if self.training and self.state_additive_noise_scale > 0:
            _print(
                f"Adding Gaussian noise to state features with scale {self.state_additive_noise_scale}"
            )
            noise = torch.randn_like(state_features) * self.state_additive_noise_scale
            state_features = state_features + noise

        actions = action_input.action
        batch_size = actions.shape[0]
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t_raw = self.sample_time(batch_size, device=actions.device, dtype=actions.dtype)  # (B,)
        t_tok = t_raw.unsqueeze(1).expand(-1, self.action_horizon).contiguous()
        t = t_raw[:, None, None]
        noisy_trajectory = (1 - t) * noise + t * actions

        velocity = actions - noise
        action_features = self.action_encoder(noisy_trajectory, t_tok, embodiment_id)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = torch.cat((state_features, action_features), dim=1)

        encoder_attention_mask = backbone_output.get("backbone_attention_mask", None)
        # Only pass a mask to TrajectoryHead when positions are actually masked.
        if encoder_attention_mask is not None and encoder_attention_mask.all():
            encoder_attention_mask = None

        vl_embeds, encoder_attention_mask, prompt_result = self._maybe_apply_prompt_routing(
            condition_tokens=vl_embeds,
            state_tokens=state_features,
            attention_mask=encoder_attention_mask,
        )

        # TrajectoryHead uses one scalar timestep per sample.
        model_output, _ = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            timestep=t_raw,
            return_all_hidden_states=True,
            encoder_attention_mask=encoder_attention_mask,
        )

        action_model_output = model_output

        pred = self.action_decoder(action_model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        action_mask = action_input.action_mask
        loss_mask = action_mask
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * loss_mask
        loss = action_loss.sum() / (loss_mask.sum() + 1e-6)

        results = {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }
        if prompt_result is not None:
            results.update(
                {
                    "prompt_router_logits": prompt_result.logits,
                    "prompt_router_alpha": prompt_result.alpha,
                }
            )
            if prompt_result.selected_group is not None:
                results["prompt_selected_group"] = prompt_result.selected_group
            if prompt_result.log_prob is not None:
                results["prompt_log_prob"] = prompt_result.log_prob

        return results

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        backbone_output = self.process_backbone_output(backbone_output)

        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        state_features = self.state_encoder(action_input.state, embodiment_id)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature = None,
    ) -> BatchFeature:
        vl_embeds = backbone_features

        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        dtype = vl_embeds.dtype
        horizon = self.config.action_horizon

        actions = torch.randn(
            size=(batch_size, horizon, self.action_dim),
            dtype=dtype,
            device=device,
        )

        if hasattr(self, "denoising_timesteps") and self.denoising_timesteps is not None:
            timesteps_list = list(self.denoising_timesteps) + [1.0]
        else:
            n = self.num_inference_timesteps
            timesteps_list = [t / float(n) for t in range(n)] + [1.0]

        encoder_attention_mask = backbone_output.get("backbone_attention_mask", None)
        if encoder_attention_mask is not None and encoder_attention_mask.all():
            encoder_attention_mask = None

        vl_embeds, encoder_attention_mask, prompt_result = self._maybe_apply_prompt_routing(
            condition_tokens=vl_embeds,
            state_tokens=state_features,
            attention_mask=encoder_attention_mask,
        )

        def _dit_forward(x_tau: torch.Tensor, t_scalar: torch.Tensor, t_tok: torch.Tensor):
            af = self.action_encoder(x_tau, t_tok, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(af.shape[1], dtype=torch.long, device=device)
                af = af + self.position_embedding(pos_ids).unsqueeze(0)
            sa = torch.cat((state_features, af), dim=1)
            mo = self.model(
                hidden_states=sa,
                encoder_hidden_states=vl_embeds,
                timestep=t_scalar,
                encoder_attention_mask=encoder_attention_mask,
            )
            return mo

        for i in range(len(timesteps_list) - 1):
            t_cont = float(timesteps_list[i])
            dt = float(timesteps_list[i + 1] - timesteps_list[i])

            t_scalar = torch.full((batch_size,), t_cont, device=device, dtype=dtype)
            t_tok = t_scalar.unsqueeze(1).expand(-1, horizon).clone()
            with torch.no_grad():
                mo = _dit_forward(actions, t_scalar, t_tok)
                ao = mo["action"] if isinstance(mo, dict) else mo
                pred_velocity = self.action_decoder(ao, embodiment_id)[:, -horizon:]
                actions = actions + dt * pred_velocity

        output = BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )
        if prompt_result is not None:
            output["prompt_router_logits"] = prompt_result.logits
            output["prompt_router_alpha"] = prompt_result.alpha
            if prompt_result.selected_group is not None:
                output["prompt_selected_group"] = prompt_result.selected_group
            if prompt_result.log_prob is not None:
                output["prompt_log_prob"] = prompt_result.log_prob
        return output

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
            action_input=action_input,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


class WorldMultiDreamer(PreTrainedModel):

    config_class = WorldMultiDreamerConfig
    supports_gradient_checkpointing = True

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        tlk = dict(kwargs.pop("transformers_loading_kwargs", None) or {})
        tlk.setdefault("skip_pretrained_weights", True)
        kwargs["transformers_loading_kwargs"] = tlk
        if "config" in kwargs:
            config = kwargs["config"]
            config.model_name = _resolve_release_model_name(
                config.model_name, pretrained_model_name_or_path
            )
            robo_rayrope = getattr(config, "robo_rayrope", None)
            if isinstance(robo_rayrope, dict):
                depth_stats = robo_rayrope.get("depth_anchor_stats_path")
                robo_rayrope["depth_anchor_stats_path"] = _resolve_release_file_path(
                    depth_stats, pretrained_model_name_or_path
                )
                config.robo_rayrope = robo_rayrope
        else:
            config = cls.config_class.from_pretrained(pretrained_model_name_or_path)
            config.model_name = _resolve_release_model_name(
                config.model_name, pretrained_model_name_or_path
            )
            robo_rayrope = getattr(config, "robo_rayrope", None)
            if isinstance(robo_rayrope, dict):
                depth_stats = robo_rayrope.get("depth_anchor_stats_path")
                robo_rayrope["depth_anchor_stats_path"] = _resolve_release_file_path(
                    depth_stats, pretrained_model_name_or_path
                )
                config.robo_rayrope = robo_rayrope
            kwargs["config"] = config
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

    def __init__(
        self,
        config: WorldMultiDreamerConfig,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        super().__init__(config)
        self.config = config
        kwargs = {}
        kwargs["use_task_context_tokens"] = True
        kwargs["context_output_mode"] = "context_only"
        kwargs["num_context_tokens"] = getattr(self.config, "num_context_tokens", 64)
        _print(f"\n[TrajectoryHead Configs] num_context_tokens: {kwargs['num_context_tokens']}")

        robo_rayrope_config = dict(getattr(self.config, "robo_rayrope", {}) or {})
        if robo_rayrope_config.get("enabled", False):
            kwargs["robo_rayrope_config"] = robo_rayrope_config
            _print(f"[robo_rayrope] Enabled with config: {robo_rayrope_config}")

        if config.backbone_model_type != "vtc_qwen3_vl":
            raise ValueError(
                f"Unsupported backbone_model_type={config.backbone_model_type!r}; "
                "only 'vtc_qwen3_vl' is supported."
            )
        self.backbone = VTCQwen3VLBackbone(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
            skip_pretrained_weights=transformers_loading_kwargs.pop(
                "skip_pretrained_weights", False
            ),
            **kwargs,
        )

        if getattr(config, "freeze_context_tokens", False):
            if hasattr(self.backbone, "context_token_bank"):
                self.backbone.context_token_bank.requires_grad_(False)
                _print("[i] freeze_context_tokens: context_token_bank frozen (requires_grad=False)")

        self.action_model = WorldMultiDreamerActionModel(config)

        if getattr(config, "backbone_use_lora", False):
            self._apply_backbone_lora()

        from .processing_world_multidreamer import WorldMultiDreamerDataCollator

        self.collator = WorldMultiDreamerDataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        self._apply_prompt_freeze_policy()

    def _apply_prompt_freeze_policy(self):
        if not (
            getattr(self.config, "train_prompt_only", False)
            or getattr(self.config, "freeze_base_policy", False)
        ):
            return

        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("action_model.prompt_router.")

        prompt_trainable = 0
        if getattr(self.action_model, "prompt_router", None) is not None:
            prompt_trainable = sum(
                p.numel() for p in self.action_model.prompt_router.parameters() if p.requires_grad
            )
        _print(
            "[PromptRouting] Base policy frozen at WorldMultiDreamer level; "
            f"trainable prompt/router params: {prompt_trainable:,}"
        )

    def _set_frozen_base_policy_to_eval_mode(self):
        if self.training and (
            getattr(self.config, "train_prompt_only", False)
            or getattr(self.config, "freeze_base_policy", False)
        ):
            self.backbone.eval()

    def _apply_backbone_lora(self):
        try:
            from peft import LoraConfig, inject_adapter_in_model
        except ImportError as e:
            raise ImportError(
                "peft is required for backbone_use_lora=True. Install with `pip install peft`."
            ) from e

        config = self.config
        num = int(getattr(config, "backbone_lora_num_layers", -1))
        layers = self.backbone.qwen_model.model.language_model.layers
        total = len(layers)

        if num == 0:
            _print("[Backbone LoRA] backbone_lora_num_layers=0, skipping injection")
            return

        if num < 0 or num >= total:
            layers_to_transform = list(range(total))
        else:
            layers_to_transform = list(range(total - num, total))

        target_modules = list(
            getattr(
                config,
                "backbone_lora_target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        )

        self.backbone.requires_grad_(False)

        lora_cfg = LoraConfig(
            r=int(getattr(config, "backbone_lora_rank", 16)),
            lora_alpha=int(getattr(config, "backbone_lora_alpha", 32)),
            lora_dropout=float(getattr(config, "backbone_lora_dropout", 0.0)),
            bias="none",
            target_modules=target_modules,
            layers_to_transform=layers_to_transform,
            layers_pattern="layers",
        )
        inject_adapter_in_model(lora_cfg, self.backbone)

        n_cast = 0
        for pname, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            if not any(seg.startswith("lora_") for seg in pname.split(".")):
                continue
            p.data = p.data.to(torch.float32)
            n_cast += 1
        _print(f"[Backbone LoRA] Ensured fp32 dtype on {n_cast} LoRA parameter tensors")

        trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in self.backbone.parameters())
        ratio = (100.0 * trainable / total_p) if total_p > 0 else 0.0
        _print(
            f"[Backbone LoRA] layers_to_transform={layers_to_transform} (total={total}), "
            f"r={lora_cfg.r}, alpha={lora_cfg.lora_alpha}, "
            f"dropout={lora_cfg.lora_dropout}, target_modules={target_modules}"
        )
        _print(f"[Backbone LoRA] trainable params: {trainable} / {total_p} ({ratio:.3f}%)")

    @property
    def _n_output_tokens(self) -> int:
        return getattr(self.backbone, "num_context_tokens", 64)

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        if "vlm_content" in inputs:
            vlm_content_list = inputs["vlm_content"]
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_model.prepare_input(inputs)

        def to_device_with_dtype(x):
            if not torch.is_tensor(x):
                return x
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        self._set_frozen_base_policy_to_eval_mode()
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        action_outputs = self.action_model(backbone_outputs, action_inputs)
        return action_outputs

    def get_action(self, inputs: dict = None, **kwargs) -> BatchFeature:
        self._set_frozen_base_policy_to_eval_mode()
        if inputs is None:
            inputs = kwargs
        elif kwargs:
            collision = set(inputs).intersection(kwargs)
            if collision:
                raise ValueError(
                    "get_action: keys collide between `inputs` dict and "
                    f"top-level kwargs: {sorted(collision)}. Pass each key "
                    "in exactly one place."
                )
            inputs = {**inputs, **kwargs}

        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        action_outputs = self.action_model.get_action(backbone_outputs, action_inputs)
        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


AutoConfig.register("world-multidreamer-v1", WorldMultiDreamerConfig)
AutoModel.register(WorldMultiDreamerConfig, WorldMultiDreamer)
