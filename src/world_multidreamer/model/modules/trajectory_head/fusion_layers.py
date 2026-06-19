from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from world_multidreamer.model.modules.trajectory_head.time_position_ops import (
    SwiGLUFFN,
    _merge_heads,
    _split_heads,
    apply_rotary_emb,
)
from world_multidreamer.model.modules.norms import create_norm_layer, create_qk_norm_layers


class FeedForward:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("use_swiglu=False is not supported; only SwiGLU MLPs are built.")


class SinusoidalPositionalEmbedding:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "positional_embeddings='sinusoidal' is not supported; "
            "use 'rope_sa_only', 'rope_vl_sa', or None."
        )


@dataclass
class TimestepConditioning:
    shift: torch.Tensor
    scale: torch.Tensor
    gate: torch.Tensor


class TimestepModulator(nn.Module):

    def __init__(self, dim: int, double: bool, remove_bias: bool = False):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=not remove_bias)

    def forward(self, vec: torch.Tensor) -> tuple[TimestepConditioning, Optional[TimestepConditioning]]:
        out = self.lin(F.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)
        return (
            TimestepConditioning(*out[:3]),
            TimestepConditioning(*out[3:]) if self.is_double else None,
        )

class ActionRefinementLayer(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        norm_eps: float = 1e-6,
        qk_norm: str = "none",
        use_swiglu: bool = False,
        positional_embeddings: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        temb_type: str = "layerwise_mod",
        remove_bias: bool = False,
        pre_norm: str = "layer_norm",
        post_norm: str = "none",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim
        self.inner_dim = num_attention_heads * attention_head_dim
        self.mlp_ratio = mlp_ratio
        self.use_swiglu = use_swiglu
        self.temb_type = temb_type

        if use_swiglu:
            mlp_expanded_dim = int(hidden_size * mlp_ratio)
            self.mlp_hidden_dim = int(2 / 3 * mlp_expanded_dim)
            mlp_in_dim = 2 * mlp_expanded_dim
            self.mlp_proj = nn.Linear(mlp_expanded_dim, self.mlp_hidden_dim, bias=not remove_bias)
        else:
            self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
            mlp_in_dim = self.mlp_hidden_dim
            self.mlp_proj = None

        self.linear1 = nn.Linear(hidden_size, self.inner_dim * 3 + mlp_in_dim, bias=attention_bias)
        self.linear2 = nn.Linear(
            self.inner_dim + self.mlp_hidden_dim, hidden_size, bias=attention_bias
        )

        self.q_norm, self.k_norm = create_qk_norm_layers(qk_norm, self.head_dim, norm_eps)

        self.pre_norm = create_norm_layer(pre_norm, hidden_size, eps=norm_eps)
        self.post_norm = create_norm_layer(post_norm, hidden_size, eps=norm_eps)
        if temb_type != "shared_mod" and temb_type != "input_token":
            self.modulation = TimestepModulator(hidden_size, double=False, remove_bias=remove_bias)

        if not use_swiglu:
            if activation_fn == "gelu-approximate":
                self.mlp_act = nn.GELU(approximate="tanh")
            elif activation_fn == "geglu":
                self.mlp_act = nn.GELU()
            else:
                self.mlp_act = nn.GELU(approximate="tanh")
        else:
            self.mlp_act = None

        self.positional_embeddings = positional_embeddings
        if positional_embeddings == "sinusoidal" and max_seq_length is not None:
            self.pos_embed = SinusoidalPositionalEmbedding(
                hidden_size, max_seq_length=max_seq_length
            )
            self.use_rope = False
        elif positional_embeddings in ("rope_sa_only", "rope_vl_sa"):
            self.pos_embed = None
            self.use_rope = True
        else:
            self.pos_embed = None
            self.use_rope = False

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
        pe: Optional[torch.Tensor] = None,
        shared_modulation: Optional[TimestepConditioning] = None,
        time_token: Optional[torch.Tensor] = None,
        block_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        use_identity_mod = time_token is not None
        if use_identity_mod:
            mod = TimestepConditioning(
                shift=torch.zeros(x.shape[0], 1, self.hidden_size, device=x.device, dtype=x.dtype),
                scale=torch.zeros(x.shape[0], 1, self.hidden_size, device=x.device, dtype=x.dtype),
                gate=torch.ones(x.shape[0], 1, self.hidden_size, device=x.device, dtype=x.dtype),
            )
        elif self.temb_type == "shared_mod":
            if shared_modulation is None:
                raise ValueError("temb_type='shared_mod' but shared_modulation is None")
            mod = shared_modulation
        else:
            if not hasattr(self, "modulation"):
                raise AttributeError(
                    f"modulation not found. temb_type={self.temb_type} may not create modulation modules."
                )
            mod, _ = self.modulation(temb)
        x_mod = (1 + mod.scale) * self.pre_norm(x) + mod.shift
        if self.pos_embed is not None:
            x_mod = self.pos_embed(x_mod)

        if self.use_swiglu:
            mlp_in_dim = 2 * int(self.hidden_size * self.mlp_ratio)
        else:
            mlp_in_dim = self.mlp_hidden_dim

        qkv, mlp = torch.split(self.linear1(x_mod), [3 * self.inner_dim, mlp_in_dim], dim=-1)

        q, k, v = qkv.chunk(3, dim=-1)  # (B, N, inner_dim)
        q = _split_heads(q, self.num_heads)  # (B, H, N, Dh)
        k = _split_heads(k, self.num_heads)  # (B, H, N, Dh)
        v = _split_heads(v, self.num_heads)  # (B, H, N, Dh)

        B, H, N, Dh = q.shape
        q = q.reshape(B * H, N, Dh)
        k = k.reshape(B * H, N, Dh)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.reshape(B, H, N, Dh)
        k = k.reshape(B, H, N, Dh)

        if self.use_rope and pe is not None:
            q, k = apply_rotary_emb(q, k, pe)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (B, H, N, Dh)
        attn = _merge_heads(attn)  # (B, N, inner_dim)

        if self.use_swiglu:
            mlp_x1, mlp_x2 = mlp.chunk(2, dim=-1)  # (B, N, expanded_dim), (B, N, expanded_dim)
            mlp_out = F.silu(mlp_x1) * mlp_x2  # (B, N, expanded_dim)
            mlp_out = self.mlp_proj(mlp_out)  # (B, N, mlp_hidden_dim)
        else:
            mlp_out = self.mlp_act(mlp)  # (B, N, mlp_hidden_dim)

        output = self.linear2(torch.cat([attn, mlp_out], dim=-1))  # (B, N, inner_dim)
        output = self.post_norm(output)
        return x + mod.gate * self.dropout(output)


class ContextFusionLayer(nn.Module):

    def __init__(
        self,
        sa_dim: int,
        vl_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
        vl_mlp_ratio: Optional[float] = None,
        dropout: float = 0.0,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        norm_eps: float = 1e-6,
        qk_norm: str = "none",
        use_swiglu: bool = False,
        positional_embeddings: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        temb_type: str = "layerwise_mod",
        remove_bias: bool = False,
        pre_norm: str = "layer_norm",
        post_norm: str = "none",
    ):
        super().__init__()
        self.sa_dim = sa_dim
        self.vl_dim = vl_dim
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim
        self.inner_dim = num_attention_heads * attention_head_dim
        self.temb_type = temb_type
        vl_mlp_ratio_actual = vl_mlp_ratio if vl_mlp_ratio is not None else mlp_ratio
        mlp_hidden_dim = int(sa_dim * mlp_ratio)

        if temb_type != "shared_mod" and temb_type != "input_token":
            self.sa_mod = TimestepModulator(self.inner_dim, double=True, remove_bias=remove_bias)
        if temb_type != "input_token":
            if self.inner_dim != sa_dim:
                self.sa_mod_proj = nn.Linear(self.inner_dim, sa_dim, bias=True)
            else:
                self.sa_mod_proj = nn.Identity()
        else:
            self.sa_mod_proj = None

        self.sa_norm1 = create_norm_layer(pre_norm, sa_dim, eps=norm_eps)
        self.sa_norm2_attn = create_norm_layer(post_norm, sa_dim, eps=norm_eps)
        self.sa_norm2_mlp = create_norm_layer(pre_norm, sa_dim, eps=norm_eps)
        self.sa_norm3_mlp = create_norm_layer(post_norm, sa_dim, eps=norm_eps)

        self.sa_qkv = nn.Linear(sa_dim, self.inner_dim * 3, bias=attention_bias)
        self.sa_proj = nn.Linear(self.inner_dim, sa_dim, bias=attention_bias)
        if use_swiglu:
            mlp_hidden_dim_sa = int(sa_dim * mlp_ratio)
            self.sa_mlp = SwiGLUFFN(sa_dim, int(2 / 3 * mlp_hidden_dim_sa))
        else:
            self.sa_mlp = FeedForward(
                sa_dim,
                dropout=dropout,
                activation_fn=activation_fn,
                inner_dim=mlp_hidden_dim,
            )

        if temb_type != "shared_mod" and temb_type != "input_token":
            self.vl_mod = TimestepModulator(self.inner_dim, double=True, remove_bias=remove_bias)
        if temb_type != "input_token":
            if self.inner_dim != vl_dim:
                self.vl_mod_proj = nn.Linear(self.inner_dim, vl_dim, bias=True)
            else:
                self.vl_mod_proj = nn.Identity()
        else:
            self.vl_mod_proj = None

        self.vl_norm1 = create_norm_layer(pre_norm, vl_dim, eps=norm_eps)
        self.vl_norm2_attn = create_norm_layer(post_norm, vl_dim, eps=norm_eps)
        self.vl_norm2_mlp = create_norm_layer(pre_norm, vl_dim, eps=norm_eps)
        self.vl_norm3_mlp = create_norm_layer(post_norm, vl_dim, eps=norm_eps)

        self.vl_qkv = nn.Linear(vl_dim, self.inner_dim * 3, bias=attention_bias)
        self.vl_proj = nn.Linear(self.inner_dim, vl_dim, bias=attention_bias)
        if use_swiglu:
            mlp_hidden_dim_vl = int(vl_dim * vl_mlp_ratio_actual)
            self.vl_mlp = SwiGLUFFN(vl_dim, int(2 / 3 * mlp_hidden_dim_vl))
        else:
            self.vl_mlp = FeedForward(
                vl_dim,
                dropout=dropout,
                activation_fn=activation_fn,
                inner_dim=int(vl_dim * vl_mlp_ratio_actual),
            )

        self.q_norm_sa, self.k_norm_sa = create_qk_norm_layers(qk_norm, self.head_dim, norm_eps)
        self.q_norm_vl, self.k_norm_vl = create_qk_norm_layers(qk_norm, self.head_dim, norm_eps)

        self.positional_embeddings = positional_embeddings
        if positional_embeddings == "sinusoidal" and max_seq_length is not None:
            self.pos_embed_sa = SinusoidalPositionalEmbedding(sa_dim, max_seq_length=max_seq_length)
            self.pos_embed_vl = SinusoidalPositionalEmbedding(vl_dim, max_seq_length=max_seq_length)
            self.use_rope = False
        elif positional_embeddings in ("rope_sa_only", "rope_vl_sa"):
            self.pos_embed_sa = None
            self.pos_embed_vl = None
            self.use_rope = True
        else:
            self.pos_embed_sa = None
            self.pos_embed_vl = None
            self.use_rope = False

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        sa_tokens: torch.Tensor,
        vl_tokens: torch.Tensor,
        temb: torch.Tensor,
        pe: Optional[torch.Tensor] = None,
        shared_modulations: Optional[dict] = None,
        has_time_token: bool = False,
        block_idx: int = 0,
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ):
        B, N_sa, _ = sa_tokens.shape
        B2, N_vl, _ = vl_tokens.shape
        assert B == B2

        use_identity_mod = has_time_token

        if use_identity_mod:
            sa_mod1 = TimestepConditioning(
                shift=torch.zeros(
                    B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype
                ),
                scale=torch.zeros(
                    B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype
                ),
                gate=torch.ones(B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype),
            )
            sa_mod2 = TimestepConditioning(
                shift=torch.zeros(
                    B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype
                ),
                scale=torch.zeros(
                    B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype
                ),
                gate=torch.ones(B, 1, self.sa_dim, device=sa_tokens.device, dtype=sa_tokens.dtype),
            )
            vl_mod1 = TimestepConditioning(
                shift=torch.zeros(
                    B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype
                ),
                scale=torch.zeros(
                    B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype
                ),
                gate=torch.ones(B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype),
            )
            vl_mod2 = TimestepConditioning(
                shift=torch.zeros(
                    B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype
                ),
                scale=torch.zeros(
                    B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype
                ),
                gate=torch.ones(B, 1, self.vl_dim, device=vl_tokens.device, dtype=vl_tokens.dtype),
            )
        elif self.temb_type == "shared_mod" and shared_modulations is not None:
            sa_mod1_raw = shared_modulations["sa_mod1_raw"]
            sa_mod2_raw = shared_modulations["sa_mod2_raw"]
            vl_mod1_raw = shared_modulations["vl_mod1_raw"]
            vl_mod2_raw = shared_modulations["vl_mod2_raw"]

            sa_mod1 = TimestepConditioning(
                shift=self.sa_mod_proj(sa_mod1_raw.shift),
                scale=self.sa_mod_proj(sa_mod1_raw.scale),
                gate=self.sa_mod_proj(sa_mod1_raw.gate),
            )
            sa_mod2 = TimestepConditioning(
                shift=self.sa_mod_proj(sa_mod2_raw.shift),
                scale=self.sa_mod_proj(sa_mod2_raw.scale),
                gate=self.sa_mod_proj(sa_mod2_raw.gate),
            )
            vl_mod1 = TimestepConditioning(
                shift=self.vl_mod_proj(vl_mod1_raw.shift),
                scale=self.vl_mod_proj(vl_mod1_raw.scale),
                gate=self.vl_mod_proj(vl_mod1_raw.gate),
            )
            vl_mod2 = TimestepConditioning(
                shift=self.vl_mod_proj(vl_mod2_raw.shift),
                scale=self.vl_mod_proj(vl_mod2_raw.scale),
                gate=self.vl_mod_proj(vl_mod2_raw.gate),
            )
        else:
            if not hasattr(self, "sa_mod") or not hasattr(self, "vl_mod"):
                raise AttributeError(
                    f"sa_mod or vl_mod not found. temb_type={self.temb_type} may not create modulation modules."
                )
            sa_mod1_raw, sa_mod2_raw = self.sa_mod(temb)
            vl_mod1_raw, vl_mod2_raw = self.vl_mod(temb)

            sa_mod1 = TimestepConditioning(
                shift=self.sa_mod_proj(sa_mod1_raw.shift),
                scale=self.sa_mod_proj(sa_mod1_raw.scale),
                gate=self.sa_mod_proj(sa_mod1_raw.gate),
            )
            sa_mod2 = TimestepConditioning(
                shift=self.sa_mod_proj(sa_mod2_raw.shift),
                scale=self.sa_mod_proj(sa_mod2_raw.scale),
                gate=self.sa_mod_proj(sa_mod2_raw.gate),
            )
            vl_mod1 = TimestepConditioning(
                shift=self.vl_mod_proj(vl_mod1_raw.shift),
                scale=self.vl_mod_proj(vl_mod1_raw.scale),
                gate=self.vl_mod_proj(vl_mod1_raw.gate),
            )
            vl_mod2 = TimestepConditioning(
                shift=self.vl_mod_proj(vl_mod2_raw.shift),
                scale=self.vl_mod_proj(vl_mod2_raw.scale),
                gate=self.vl_mod_proj(vl_mod2_raw.gate),
            )

        sa_modulated = self.sa_norm1(sa_tokens)
        sa_modulated = (1 + sa_mod1.scale) * sa_modulated + sa_mod1.shift
        if self.pos_embed_sa is not None:
            sa_modulated = self.pos_embed_sa(sa_modulated)
        sa_qkv = self.sa_qkv(sa_modulated)  # (B, N_sa, inner_dim * 3)
        sa_q, sa_k, sa_v = sa_qkv.chunk(3, dim=-1)  # (B, N_sa, inner_dim)
        sa_q = _split_heads(sa_q, self.num_heads)  # (B, H, N_sa, Dh)
        sa_k = _split_heads(sa_k, self.num_heads)  # (B, H, N_sa, Dh)
        sa_v = _split_heads(sa_v, self.num_heads)  # (B, H, N_sa, Dh)

        vl_modulated = self.vl_norm1(vl_tokens)
        vl_modulated = (1 + vl_mod1.scale) * vl_modulated + vl_mod1.shift
        if self.pos_embed_vl is not None:
            vl_modulated = self.pos_embed_vl(vl_modulated)
        vl_qkv = self.vl_qkv(vl_modulated)  # (B, N_vl, inner_dim * 3)
        vl_q, vl_k, vl_v = vl_qkv.chunk(3, dim=-1)  # (B, N_vl, inner_dim)
        vl_q = _split_heads(vl_q, self.num_heads)  # (B, H, N_vl, Dh)
        vl_k = _split_heads(vl_k, self.num_heads)  # (B, H, N_vl, Dh)
        vl_v = _split_heads(vl_v, self.num_heads)  # (B, H, N_vl, Dh)

        B, H, _, Dh = sa_q.shape
        sa_q = sa_q.reshape(B * H, N_sa, Dh)
        sa_k = sa_k.reshape(B * H, N_sa, Dh)
        vl_q = vl_q.reshape(B * H, N_vl, Dh)
        vl_k = vl_k.reshape(B * H, N_vl, Dh)

        sa_q = self.q_norm_sa(sa_q)
        sa_k = self.k_norm_sa(sa_k)
        vl_q = self.q_norm_vl(vl_q)
        vl_k = self.k_norm_vl(vl_k)

        sa_q = sa_q.reshape(B, H, N_sa, Dh)
        sa_k = sa_k.reshape(B, H, N_sa, Dh)
        vl_q = vl_q.reshape(B, H, N_vl, Dh)
        vl_k = vl_k.reshape(B, H, N_vl, Dh)

        q = torch.cat([vl_q, sa_q], dim=2)  # (B, H, N_vl + N_sa, Dh)
        k = torch.cat([vl_k, sa_k], dim=2)  # (B, H, N_vl + N_sa, Dh)
        v = torch.cat([vl_v, sa_v], dim=2)  # (B, H, N_vl + N_sa, Dh)

        if self.use_rope and pe is not None:
            q, k = apply_rotary_emb(q, k, pe)

        fusion_attn_mask = None
        if encoder_attention_mask is not None:
            B_mask = encoder_attention_mask.shape[0]
            sa_ones = torch.ones(
                B_mask,
                N_sa,
                device=encoder_attention_mask.device,
                dtype=encoder_attention_mask.dtype,
            )
            kv_mask = torch.cat([encoder_attention_mask, sa_ones], dim=1)  # [B, N_vl + N_sa]
            fusion_attn_mask = kv_mask[:, None, None, :]  # [B, 1, 1, N_kv]
            fusion_attn_mask = torch.where(
                fusion_attn_mask == 0,
                torch.tensor(float("-inf"), device=q.device, dtype=q.dtype),
                torch.tensor(0.0, device=q.device, dtype=q.dtype),
            )

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=fusion_attn_mask
        )  # (B, H, N_vl + N_sa, Dh)

        vl_attn, sa_attn = (
            attn_out[:, :, :N_vl],
            attn_out[:, :, N_vl:],
        )  # (B, H, N_vl, Dh), (B, H, N_sa, Dh)

        sa_attn = _merge_heads(sa_attn)  # (B, N_sa, inner_dim)
        sa_attn_proj = self.sa_proj(self.dropout(sa_attn))
        sa_attn_proj = self.sa_norm2_attn(sa_attn_proj)
        sa_tokens = sa_tokens + sa_mod1.gate * sa_attn_proj

        vl_attn = _merge_heads(vl_attn)  # (B, N_vl, inner_dim)
        vl_attn_proj = self.vl_proj(self.dropout(vl_attn))
        vl_attn_proj = self.vl_norm2_attn(vl_attn_proj)
        vl_tokens = vl_tokens + vl_mod1.gate * vl_attn_proj

        sa_mlp_input = (1 + sa_mod2.scale) * self.sa_norm2_mlp(sa_tokens) + sa_mod2.shift
        sa_mlp_out = self.sa_mlp(sa_mlp_input)
        sa_mlp_out = self.sa_norm3_mlp(sa_mlp_out)
        sa_tokens = sa_tokens + sa_mod2.gate * sa_mlp_out

        vl_mlp_input = (1 + vl_mod2.scale) * self.vl_norm2_mlp(vl_tokens) + vl_mod2.shift
        vl_mlp_out = self.vl_mlp(vl_mlp_input)
        vl_mlp_out = self.vl_norm3_mlp(vl_mlp_out)
        vl_tokens = vl_tokens + vl_mod2.gate * vl_mlp_out

        return sa_tokens, vl_tokens
