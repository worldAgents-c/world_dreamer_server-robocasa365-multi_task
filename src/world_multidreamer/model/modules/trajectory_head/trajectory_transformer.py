from typing import Optional

from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
import torch
from torch import nn
import torch.nn.functional as F

from world_multidreamer.model.modules.trajectory_head.fusion_layers import (
    ContextFusionLayer,
    ActionRefinementLayer,
    TimestepModulator,
    TimestepConditioning,
)
from world_multidreamer.model.modules.trajectory_head.time_position_ops import RoPEEmbedder1D, TimestepEncoder

from world_multidreamer.utils.dist import rank_zero_print as _print


__all__ = [
    "TrajectoryHeadBase",
    "TrajectoryHead",
]


class TrajectoryHeadBase(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    def _build_context_fusion_layers(
        self,
        depth,
        sa_dim,
        vl_dim,
        num_heads,
        head_dim,
        dropout,
        activation_fn,
        attention_bias,
        norm_eps,
        qk_norm: str = "none",
        use_swiglu: bool = False,
        mlp_ratio: float = 4.0,
        vl_mlp_ratio: Optional[float] = None,
        positional_embeddings: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        temb_type: str = "layerwise_mod",
        remove_bias: bool = False,
        pre_norm: str = "layer_norm",
        post_norm: str = "none",
    ):
        return nn.ModuleList(
            [
                ContextFusionLayer(
                    sa_dim=sa_dim,
                    vl_dim=vl_dim,
                    num_attention_heads=num_heads,
                    attention_head_dim=head_dim,
                    mlp_ratio=mlp_ratio,
                    vl_mlp_ratio=vl_mlp_ratio,
                    dropout=dropout,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    norm_eps=norm_eps,
                    qk_norm=qk_norm,
                    use_swiglu=use_swiglu,
                    positional_embeddings=positional_embeddings,
                    max_seq_length=max_seq_length,
                    temb_type=temb_type,
                    remove_bias=remove_bias,
                    pre_norm=pre_norm,
                    post_norm=post_norm,
                )
                for _ in range(depth)
            ]
        )

    def _build_action_refinement_layers(
        self,
        depth,
        hidden_size,
        num_heads,
        head_dim,
        dropout,
        activation_fn,
        attention_bias,
        norm_eps,
        qk_norm: str = "none",
        use_swiglu: bool = False,
        mlp_ratio: float = 4.0,
        positional_embeddings: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        temb_type: str = "layerwise_mod",
        remove_bias: bool = False,
        pre_norm: str = "layer_norm",
        post_norm: str = "none",
    ):
        return nn.ModuleList(
            [
                ActionRefinementLayer(
                    hidden_size=hidden_size,
                    num_attention_heads=num_heads,
                    attention_head_dim=head_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    norm_eps=norm_eps,
                    qk_norm=qk_norm,
                    use_swiglu=use_swiglu,
                    positional_embeddings=positional_embeddings,
                    max_seq_length=max_seq_length,
                    temb_type=temb_type,
                    remove_bias=remove_bias,
                    pre_norm=pre_norm,
                    post_norm=post_norm,
                )
                for _ in range(depth)
            ]
        )

    def _forward_inner(
        self,
        sa_embs,
        vl_embs,
        timesteps,
        return_all_hidden_states=False,
        encoder_attention_mask=None,
    ):
        temb = self.timestep_encoder(timesteps)

        time_token = None
        has_time_token = False
        if self.temb_type == "input_token":
            t_emb = self.time_token_proj(temb).unsqueeze(1)
            time_token = t_emb.repeat(1, self.num_temb_tokens, 1)
            has_time_token = True

        n_vl_for_refinement = None

        shared_modulations = None
        shared_action_modulation = None
        if self.temb_type == "shared_mod":
            sa_mod1_raw, sa_mod2_raw = self.shared_sa_mod(temb)
            vl_mod1_raw, vl_mod2_raw = self.shared_vl_mod(temb)
            shared_modulations = {
                "sa_mod1_raw": sa_mod1_raw,
                "sa_mod2_raw": sa_mod2_raw,
                "vl_mod1_raw": vl_mod1_raw,
                "vl_mod2_raw": vl_mod2_raw,
            }
            shared_action_mod_raw, _ = self.shared_action_mod(temb)
            if hasattr(self, "shared_action_mod_proj"):
                shared_action_modulation = TimestepConditioning(
                    shift=self.shared_action_mod_proj(shared_action_mod_raw.shift),
                    scale=self.shared_action_mod_proj(shared_action_mod_raw.scale),
                    gate=self.shared_action_mod_proj(shared_action_mod_raw.gate),
                )
            else:
                shared_action_modulation = shared_action_mod_raw

        sa, vl = sa_embs.contiguous(), vl_embs.contiguous()

        if has_time_token:
            # SA layout: [time_token | S | A].
            sa = torch.cat([time_token, sa], dim=1)

        all_hidden = [sa]

        pe = None
        if self.use_rope:
            B, N_vl = vl.shape[0], vl.shape[1]
            N_sa_total = sa.shape[1]
            device = sa.device

            total_len = N_vl + N_sa_total
            ids = torch.zeros(B, total_len, 2, dtype=torch.long, device=device)
            sa_start_idx = N_vl

            if self.positional_embeddings == "rope_sa_only":
                current_idx = sa_start_idx
                if has_time_token:
                    ids[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                        torch.arange(self.num_temb_tokens, device=device).unsqueeze(0).expand(B, -1)
                    )
                    current_idx += self.num_temb_tokens
                sa_len = N_sa_total - (self.num_temb_tokens if has_time_token else 0)
                start_pos = self.num_temb_tokens if has_time_token else 0
                ids[:, current_idx:, 1] = (
                    torch.arange(start_pos, start_pos + sa_len, device=device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
            elif self.positional_embeddings == "rope_vl_sa":
                ids[:, :N_vl, 0] = torch.arange(N_vl, device=device).unsqueeze(0).expand(B, -1)
                current_idx = sa_start_idx
                if has_time_token:
                    ids[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                        torch.arange(self.num_temb_tokens, device=device).unsqueeze(0).expand(B, -1)
                    )
                    current_idx += self.num_temb_tokens
                sa_len = N_sa_total - (self.num_temb_tokens if has_time_token else 0)
                start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                ids[:, current_idx:, 1] = (
                    torch.arange(start_pos, start_pos + sa_len, device=device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )

            pe = self.rope_embedder(ids)

        block_idx = 0
        for blk in self.context_fusion_layers:
            sa, vl = blk(
                sa,
                vl,
                temb,
                pe=pe,
                shared_modulations=shared_modulations,
                has_time_token=has_time_token,
                block_idx=block_idx,
                encoder_attention_mask=encoder_attention_mask,
            )
            all_hidden.append(sa)
            block_idx += 1

        if has_time_token:
            time_token = sa[:, : self.num_temb_tokens, :]
            sa = sa[:, self.num_temb_tokens :, :]

        if len(self.action_refinement_layers) > 0:
            vl_projected = self.condition_to_action_proj(vl)
            n_vl_for_refinement = vl.shape[1]

            if has_time_token:
                # Refinement layout: [VL | time_token | S | A].
                x = torch.cat([vl_projected, time_token, sa], dim=1)
            else:
                x = torch.cat([vl_projected, sa], dim=1)

        if len(self.action_refinement_layers) > 0:
            pe_refinement = None
            if self.use_rope:
                batch_refinement = x.shape[0]
                N_total = x.shape[1]
                device_refinement = x.device

                N_action_pure = sa.shape[1]
                action_start_idx_in_x = N_total - N_action_pure

                ids_refinement = torch.zeros(
                    batch_refinement, N_total, 2, dtype=torch.long, device=device_refinement
                )

                if self.positional_embeddings == "rope_sa_only":
                    current_idx = n_vl_for_refinement
                    if has_time_token:
                        ids_refinement[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                            torch.arange(self.num_temb_tokens, device=device_refinement)
                            .unsqueeze(0)
                            .expand(batch_refinement, -1)
                        )
                        current_idx += self.num_temb_tokens
                    start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                    ids_refinement[:, action_start_idx_in_x:, 1] = (
                        torch.arange(start_pos, start_pos + N_action_pure, device=device_refinement)
                        .unsqueeze(0)
                        .expand(batch_refinement, -1)
                    )
                elif self.positional_embeddings == "rope_vl_sa":
                    ids_refinement[:, :n_vl_for_refinement, 0] = (
                        torch.arange(n_vl_for_refinement, device=device_refinement)
                        .unsqueeze(0)
                        .expand(batch_refinement, -1)
                    )
                    current_idx = n_vl_for_refinement
                    if has_time_token:
                        ids_refinement[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                            torch.arange(self.num_temb_tokens, device=device_refinement)
                            .unsqueeze(0)
                            .expand(batch_refinement, -1)
                        )
                        current_idx += self.num_temb_tokens
                    start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                    ids_refinement[:, action_start_idx_in_x:, 1] = (
                        torch.arange(start_pos, start_pos + N_action_pure, device=device_refinement)
                        .unsqueeze(0)
                        .expand(batch_refinement, -1)
                    )

                pe_refinement = self.rope_embedder(ids_refinement)

            refinement_attn_mask = None
            if encoder_attention_mask is not None:
                B_mask = x.shape[0]
                N_x = x.shape[1]
                N_vl_mask = n_vl_for_refinement
                N_rest = N_x - N_vl_mask
                rest_mask = torch.ones(
                    B_mask, N_rest, device=x.device, dtype=encoder_attention_mask.dtype
                )
                kv_mask = torch.cat([encoder_attention_mask, rest_mask], dim=1)  # [B, N_x]
                refinement_attn_mask = kv_mask[:, None, None, :]  # [B, 1, 1, N_x]
                refinement_attn_mask = torch.where(
                    refinement_attn_mask == 0,
                    torch.tensor(float("-inf"), device=x.device, dtype=x.dtype),
                    torch.tensor(0.0, device=x.device, dtype=x.dtype),
                )

            for blk in self.action_refinement_layers:
                x = blk(
                    x,
                    temb,
                    pe=pe_refinement if pe_refinement is not None else pe,
                    shared_modulation=shared_action_modulation,
                    time_token=time_token if has_time_token else None,
                    block_idx=block_idx,
                    attn_mask=refinement_attn_mask,
                )
                block_idx += 1

            N_action_pure = sa.shape[1]
            sa = x[:, -N_action_pure:, :]

        out = self._output_projection(sa, temb)

        if return_all_hidden_states:
            return out, all_hidden
        return out

    def _output_projection(self, sa, temb):
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        sa = self.norm_out(sa) * (1 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(sa)


class TrajectoryHead(TrajectoryHeadBase):

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        depth_condition_fusion: int = 12,
        depth_trajectory_refinement: int = 0,
        dropout: float = 0.1,
        attention_bias: Optional[bool] = None,
        activation_fn: str = "gelu-approximate",
        norm_eps: float = 1e-6,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        action_model_max_seq_len: int = 512,
        sa_dim: int = 1536,
        vl_dim: int = 1536,
        qk_norm: str = "none",
        use_swiglu: bool = False,
        mlp_ratio: float = 4.0,
        vl_mlp_ratio: Optional[
            float
        ] = None,  # Defaults to mlp_ratio.
        temb_type: str = "layerwise_mod",  # "layerwise_mod", "shared_mod", or "input_token"
        remove_bias: bool = False,
        pre_norm: str = "layer_norm",
        post_norm: str = "none",
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=compute_dtype
        )
        self.positional_embeddings = positional_embeddings
        self.attention_head_dim = attention_head_dim
        self.temb_type = temb_type if temb_type is not None else "layerwise_mod"
        self.num_temb_tokens = 1

        if attention_bias is None:
            attention_bias = True

        if remove_bias:
            attention_bias = False
            _print(
                "[TrajectoryHead] remove_bias=True: overriding attention_bias to False for all attention layers"
            )

        if self.temb_type == "input_token":
            if self.inner_dim != sa_dim:
                self.time_token_proj = nn.Linear(self.inner_dim, sa_dim, bias=not remove_bias)
            else:
                self.time_token_proj = nn.Identity()

            self.time_token_pos_emb = None
        else:
            self.time_token_proj = None
            self.time_token_pos_emb = None

        self.freq_encoder = None
        self.freq_token_proj = None
        self.num_freq_tokens = 0

        if self.temb_type == "shared_mod":
            self.shared_sa_mod = TimestepModulator(self.inner_dim, double=True, remove_bias=remove_bias)
            self.shared_vl_mod = TimestepModulator(self.inner_dim, double=True, remove_bias=remove_bias)

            self.shared_action_mod = TimestepModulator(
                self.inner_dim, double=False, remove_bias=remove_bias
            )
            if self.inner_dim != sa_dim:
                self.shared_action_mod_proj = nn.Linear(
                    self.inner_dim, sa_dim, bias=not remove_bias
                )
            else:
                self.shared_action_mod_proj = nn.Identity()

        _print("\nInitializing TrajectoryHead...")

        if positional_embeddings == "rope_sa_only":
            _print(f"[TrajectoryHead] RoPE theta: {rope_theta}")
            self.rope_embedder = RoPEEmbedder1D(
                head_dim=attention_head_dim,
                axes_dim=[attention_head_dim // 4, attention_head_dim - attention_head_dim // 4],
                theta=rope_theta,
                max_seq_len=action_model_max_seq_len,
            )
            self.use_rope = True
        elif positional_embeddings == "rope_vl_sa":
            self.rope_embedder = RoPEEmbedder1D(
                head_dim=attention_head_dim,
                axes_dim=[attention_head_dim - attention_head_dim // 4, attention_head_dim // 4],
                theta=rope_theta,
                max_seq_len=action_model_max_seq_len,
            )
            self.use_rope = True
        else:
            self.rope_embedder = None
            self.use_rope = False

        use_pos_emb = (
            positional_embeddings == "sinusoidal" and action_model_max_seq_len is not None
        ) or self.use_rope
        _print(
            f"[TrajectoryHead] 'positional_embeddings' of TrajectoryHead: {positional_embeddings}, "
            f"action_model_max_seq_len: {action_model_max_seq_len}, enabled: {use_pos_emb}"
        )

        self.sa_dim = sa_dim
        self.vl_dim = vl_dim

        if sa_dim != vl_dim:
            self.condition_to_action_proj = nn.Linear(vl_dim, sa_dim, bias=not remove_bias)
            _print(f"[TrajectoryHead] Projecting VL dimension from {vl_dim} to {sa_dim}")
        else:
            self.condition_to_action_proj = nn.Identity()

        self.context_fusion_layers = self._build_context_fusion_layers(
            depth=depth_condition_fusion,
            sa_dim=sa_dim,
            vl_dim=vl_dim,
            num_heads=num_attention_heads,
            head_dim=attention_head_dim,
            dropout=dropout,
            activation_fn=activation_fn,
            attention_bias=attention_bias,
            norm_eps=norm_eps,
            qk_norm=qk_norm,
            use_swiglu=use_swiglu,
            mlp_ratio=mlp_ratio,
            vl_mlp_ratio=vl_mlp_ratio,
            positional_embeddings=positional_embeddings,
            max_seq_length=action_model_max_seq_len,
            temb_type=self.temb_type,
            remove_bias=remove_bias,
            pre_norm=pre_norm,
            post_norm=post_norm,
        )

        refinement_hidden_size = sa_dim
        self.action_refinement_layers = self._build_action_refinement_layers(
            depth=depth_trajectory_refinement,
            hidden_size=refinement_hidden_size,
            num_heads=num_attention_heads,
            head_dim=attention_head_dim,
            dropout=dropout,
            activation_fn=activation_fn,
            attention_bias=attention_bias,
            norm_eps=norm_eps,
            qk_norm=qk_norm,
            use_swiglu=use_swiglu,
            mlp_ratio=mlp_ratio,
            positional_embeddings=positional_embeddings,
            max_seq_length=action_model_max_seq_len,
            temb_type=self.temb_type,
            remove_bias=remove_bias,
            pre_norm=pre_norm,
            post_norm=post_norm,
        )

        has_action_refinement_layers = depth_trajectory_refinement > 0
        sa_hidden_dim = refinement_hidden_size if has_action_refinement_layers else sa_dim
        self._sa_hidden_dim = sa_hidden_dim

        self.norm_out = nn.LayerNorm(sa_hidden_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * sa_hidden_dim, bias=not remove_bias)
        self.proj_out_2 = nn.Linear(sa_hidden_dim, output_dim, bias=not remove_bias)
        _print(
            f"[TrajectoryHead] Output projection: sa_hidden_dim={sa_hidden_dim} -> output_dim={output_dim}"
        )

        self._remove_bias = remove_bias

        _print(
            "[TrajectoryHead] Total number of TrajectoryHead parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask: Optional[
            torch.Tensor
        ] = None,  # [B, N_vl] VL attention mask (1=visible, 0=masked)
    ):
        return self._forward_inner(
            hidden_states,
            encoder_hidden_states,
            timestep,
            return_all_hidden_states,
            encoder_attention_mask,
        )
