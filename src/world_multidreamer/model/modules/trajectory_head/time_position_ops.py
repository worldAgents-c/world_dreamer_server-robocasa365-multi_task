from __future__ import annotations

from typing import Callable

from diffusers.models.embeddings import TimestepEmbedding, Timesteps
import torch
import torch.nn.functional as F
from torch import nn


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    inv_freq = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32)[:half] / dim)
    phase = torch.outer(torch.arange(end, dtype=torch.float32), inv_freq)
    return torch.polar(torch.ones_like(phase), phase)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise AssertionError(f"x must be (B,H,N,D/2), got {tuple(x.shape)}")
    expected = (x.shape[0], x.shape[2], x.shape[-1])
    if tuple(freqs_cis.shape) != expected:
        raise AssertionError(f"freqs_cis shape {tuple(freqs_cis.shape)} != {expected}")
    return freqs_cis.unsqueeze(1)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    k_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs = reshape_for_broadcast(freqs_cis, q_complex)
    q = torch.view_as_real(q_complex * freqs).flatten(3).type_as(xq)
    k = torch.view_as_real(k_complex * freqs).flatten(3).type_as(xk)
    return q, k


class RoPEEmbedder1D(nn.Module):
    def __init__(
        self,
        head_dim: int,
        axes_dim: list[int],
        theta: float = 10000.0,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        if sum(axes_dim) != head_dim:
            raise AssertionError(f"axes_dim sum {sum(axes_dim)} != head_dim {head_dim}")
        self.head_dim = head_dim
        self.axes_dim = axes_dim
        self.theta = theta
        self.n_axes = len(axes_dim)
        self.max_seq_len = max_seq_len
        for index, axis_dim in enumerate(axes_dim):
            self.register_buffer(
                f"freqs_cis_{index}",
                precompute_freqs_cis(axis_dim, max_seq_len, theta),
                persistent=False,
            )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.shape[-1] != self.n_axes:
            raise AssertionError(f"ids last dim {ids.shape[-1]} != n_axes {self.n_axes}")
        parts = []
        for axis in range(self.n_axes):
            parts.append(getattr(self, f"freqs_cis_{axis}")[ids[..., axis]])
        return torch.cat(parts, dim=-1)


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        return self.timestep_embedder(self.time_proj(timesteps).to(dtype))


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[..., nn.Module] | None = None,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        hidden = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden, bias=bias)
        self.w3 = nn.Linear(hidden, out_features or in_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)


def _split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    batch, tokens, dim = x.shape
    head_dim = dim // num_heads
    return x.view(batch, tokens, num_heads, head_dim).transpose(1, 2).contiguous()


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    batch, heads, tokens, head_dim = x.shape
    return x.transpose(1, 2).contiguous().view(batch, tokens, heads * head_dim)
