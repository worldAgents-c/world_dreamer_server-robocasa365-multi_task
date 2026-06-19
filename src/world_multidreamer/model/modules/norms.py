import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(dtype=x.dtype)


def create_norm_layer(norm_type: str, dim: int, eps: float = 1e-6) -> nn.Module:
    builders = {
        "none": lambda: nn.Identity(),
        "layer_norm": lambda: nn.LayerNorm(dim, elementwise_affine=False, eps=eps),
        "rms_norm": lambda: RMSNorm(dim, eps=eps),
    }
    try:
        return builders[norm_type]()
    except KeyError as exc:
        raise ValueError(f"Unknown norm_type: {norm_type}") from exc


def create_qk_norm_layers(qk_norm: str, head_dim: int, eps: float = 1e-6):
    if qk_norm == "none":
        return nn.Identity(), nn.Identity()
    layer = create_norm_layer(qk_norm, head_dim, eps=eps)
    if qk_norm == "layer_norm":
        return layer, create_norm_layer(qk_norm, head_dim, eps=eps)
    if qk_norm == "rms_norm":
        return layer, create_norm_layer(qk_norm, head_dim, eps=eps)
    raise ValueError(f"Unknown qk_norm: {qk_norm}")
