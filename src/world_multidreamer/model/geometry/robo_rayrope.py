from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def load_depth_anchors_from_stats(
    stats_path: str | Path,
    num_depth_anchors: int,
    *,
    view_name: str | None = None,
) -> torch.Tensor:

    path = Path(stats_path)
    if not path.exists():
        raise FileNotFoundError(f"Depth-anchor stats file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        stats = json.load(f)

    key = f"anchors_{num_depth_anchors}"
    source = stats.get("global", {})
    if view_name is not None:
        source = stats.get("per_view", {}).get(view_name, source)
    anchors = source.get(key)
    if not anchors:
        available = sorted(k for k in source if k.startswith("anchors_"))
        raise KeyError(
            f"Missing '{key}' in {path}. Available anchor arrays: {available}"
        )
    return torch.tensor(anchors, dtype=torch.float32)


def make_patch_centers(
    image_height: int,
    image_width: int,
    grid_hw: tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    grid_h, grid_w = grid_hw
    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 0.5) * (
        float(image_height) / float(grid_h)
    )
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 0.5) * (
        float(image_width) / float(grid_w)
    )
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


def make_default_camera_geometry(
    *,
    num_views: int = 3,
    image_height: int = 256,
    image_width: int = 256,
    fovy: float = 45.0,
    translations: Sequence[Sequence[float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    focal = 0.5 * float(image_height) / math.tan(float(fovy) * math.pi / 360.0)
    K = torch.eye(3, dtype=torch.float32).repeat(int(num_views), 1, 1)
    K[:, 0, 0] = focal
    K[:, 1, 1] = focal
    K[:, 0, 2] = float(image_width) / 2.0
    K[:, 1, 2] = float(image_height) / 2.0

    if translations is None:
        translations = (
            (0.30, -0.25, 1.10),
            (0.30, 0.25, 1.10),
            (0.45, 0.00, 0.85),
        )
    if len(translations) != int(num_views):
        raise ValueError(
            f"default camera translations must have {num_views} entries, got {len(translations)}"
        )
    T_base_cam = torch.eye(4, dtype=torch.float32).repeat(int(num_views), 1, 1)
    T_base_cam[:, :3, 3] = torch.tensor(translations, dtype=torch.float32)
    return K, T_base_cam


def infer_grid_hw(num_patches: int) -> tuple[int, int]:
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(
            "patch_grid_hw must be provided when num_patches is not square; "
            f"got {num_patches}"
        )
    return side, side


def _expand_calibration(
    value: torch.Tensor,
    *,
    batch_size: int,
    num_frames: int,
    num_views: int,
    name: str,
) -> torch.Tensor:
    if value.ndim == 3:
        # [V, M, M]
        value = value.unsqueeze(0).unsqueeze(0)
    elif value.ndim == 4:
        # [B, V, M, M]
        value = value.unsqueeze(1)
    elif value.ndim != 5:
        raise ValueError(
            f"{name} must be [V,...], [B,V,...], or [B,T,V,...], got {tuple(value.shape)}"
        )

    if value.shape[0] not in (1, batch_size):
        raise ValueError(f"{name} batch mismatch: {value.shape[0]} vs {batch_size}")
    if value.shape[1] not in (1, num_frames):
        raise ValueError(f"{name} frame mismatch: {value.shape[1]} vs {num_frames}")
    if value.shape[2] != num_views:
        raise ValueError(f"{name} view mismatch: {value.shape[2]} vs {num_views}")

    return value.expand(batch_size, num_frames, num_views, *value.shape[3:])


def compute_projected_deltas(
    K: torch.Tensor,
    T_base_cam: torch.Tensor,
    *,
    wrist_view_idx: int,
    support_view_indices: Sequence[int],
    patch_centers_uv: torch.Tensor,
    depth_anchors: torch.Tensor,
    image_height: int,
    image_width: int,
    grid_hw: tuple[int, int],
    normalize_by_patch: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:

    B, T, V = K.shape[:3]
    device = K.device
    work_dtype = torch.float32
    K = K.to(dtype=work_dtype)
    T_base_cam = T_base_cam.to(dtype=work_dtype)
    centers = patch_centers_uv.to(device=device, dtype=work_dtype)
    anchors = depth_anchors.to(device=device, dtype=work_dtype)
    support_idx = torch.as_tensor(support_view_indices, device=device, dtype=torch.long)

    K_flat = K.reshape(B * T, V, 3, 3)
    T_flat = T_base_cam.reshape(B * T, V, 4, 4)
    K_support = K_flat.index_select(1, support_idx)
    T_support = T_flat.index_select(1, support_idx)
    K_wrist = K_flat[:, wrist_view_idx]
    T_wrist = T_flat[:, wrist_view_idx]

    ones = torch.ones(centers.shape[0], 1, device=device, dtype=work_dtype)
    pix_h = torch.cat([centers, ones], dim=-1)
    K_inv_support = torch.linalg.inv(K_support)
    dirs_cam = torch.einsum("bvij,nj->bvni", K_inv_support, pix_h)
    dirs_cam = F.normalize(dirs_cam, dim=-1, eps=eps)

    R_support = T_support[..., :3, :3]
    C_support = T_support[..., :3, 3]
    dirs_base = torch.einsum("bvij,bvnj->bvni", R_support, dirs_cam)
    dirs_base = F.normalize(dirs_base, dim=-1, eps=eps)

    points_base = C_support[:, :, None, None, :] + (
        dirs_base[:, :, :, None, :] * anchors.view(1, 1, 1, -1, 1)
    )

    R_wrist = T_wrist[:, :3, :3]
    C_wrist = T_wrist[:, :3, 3]
    points_cam = torch.einsum(
        "bvnai,bij->bvnaj", points_base - C_wrist[:, None, None, None, :], R_wrist
    )
    pix_wrist = torch.einsum("bij,bvnaj->bvnai", K_wrist, points_cam)
    z = points_cam[..., 2]
    uv = pix_wrist[..., :2] / pix_wrist[..., 2:3].clamp_min(eps)

    in_front = z > eps
    in_image = (
        (uv[..., 0] >= 0)
        & (uv[..., 0] <= float(image_width - 1))
        & (uv[..., 1] >= 0)
        & (uv[..., 1] <= float(image_height - 1))
    )
    valid_support = in_front & in_image

    delta = uv[:, None, :, :, :, :] - centers[None, :, None, None, None, :]
    valid = valid_support[:, None, :, :, :].expand(
        uv.shape[0], centers.shape[0], uv.shape[1], uv.shape[2], uv.shape[3]
    )

    if normalize_by_patch:
        grid_h, grid_w = grid_hw
        scale = torch.tensor(
            [float(image_width) / float(grid_w), float(image_height) / float(grid_h)],
            device=device,
            dtype=work_dtype,
        )
        delta = delta / scale

    return (
        delta.reshape(uv.shape[0], centers.shape[0], -1, anchors.numel(), 2),
        valid.reshape(uv.shape[0], centers.shape[0], -1, anchors.numel()),
    )


class WristRoboRayRoPEImageAdapter(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        wrist_view_idx: int = 2,
        support_view_indices: Sequence[int] = (0, 1),
        image_height: int = 256,
        image_width: int = 256,
        num_depth_anchors: int = 8,
        depth_anchor_mode: str = "manual",
        depth_anchor_stats_path: str | Path | None = None,
        manual_depth_min: float = 0.15,
        manual_depth_max: float = 1.50,
        rope_theta: float = 10000.0,
        query_chunk_size: int = 64,
        gate_init: float = -6.0,
        normalize_delta_by_patch: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        if not support_view_indices:
            raise ValueError("support_view_indices must be non-empty")

        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.wrist_view_idx = int(wrist_view_idx)
        self.support_view_indices = tuple(int(v) for v in support_view_indices)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.num_depth_anchors = int(num_depth_anchors)
        self.rope_theta = float(rope_theta)
        self.query_chunk_size = int(query_chunk_size)
        self.normalize_delta_by_patch = bool(normalize_delta_by_patch)
        self.eps = float(eps)
        self.residual_gate_logit = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

        self.norm_q = nn.LayerNorm(hidden_size)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.depth_anchor_head = nn.Linear(hidden_size, self.num_depth_anchors)

        if depth_anchor_mode == "manual":
            anchors = torch.linspace(manual_depth_min, manual_depth_max, self.num_depth_anchors)
        elif depth_anchor_mode == "global_quantile":
            if depth_anchor_stats_path is None:
                raise ValueError(
                    "depth_anchor_stats_path is required when depth_anchor_mode='global_quantile'"
                )
            anchors = load_depth_anchors_from_stats(depth_anchor_stats_path, self.num_depth_anchors)
        else:
            raise ValueError(f"Unsupported depth_anchor_mode: {depth_anchor_mode!r}")
        self.register_buffer("depth_anchors", anchors.to(dtype=torch.float32), persistent=True)

    def forward(
        self,
        image_tokens: torch.Tensor,
        K: torch.Tensor,
        T_base_cam: torch.Tensor,
        *,
        image_hw: tuple[int, int] | None = None,
        patch_grid_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        original_ndim = image_tokens.ndim
        if original_ndim == 4:
            tokens = image_tokens.unsqueeze(1)
        elif original_ndim == 5:
            tokens = image_tokens
        else:
            raise ValueError(f"Unsupported image_tokens ndim: {image_tokens.ndim}")

        B, T, V, N, C = tokens.shape
        if C != self.hidden_size:
            raise ValueError(f"image token hidden dim mismatch: {C} vs {self.hidden_size}")
        if self.wrist_view_idx >= V:
            raise ValueError(f"wrist_view_idx={self.wrist_view_idx} out of range for V={V}")
        if any(v >= V for v in self.support_view_indices):
            raise ValueError(f"support_view_indices={self.support_view_indices} out of range for V={V}")

        if image_hw is None:
            image_height, image_width = self.image_height, self.image_width
        else:
            image_height, image_width = int(image_hw[0]), int(image_hw[1])
        if patch_grid_hw is None:
            patch_grid_hw = infer_grid_hw(N)
        if patch_grid_hw[0] * patch_grid_hw[1] != N:
            raise ValueError(f"patch_grid_hw={patch_grid_hw} does not match N={N}")

        K = _expand_calibration(
            K.to(device=tokens.device),
            batch_size=B,
            num_frames=T,
            num_views=V,
            name="K",
        )
        T_base_cam = _expand_calibration(
            T_base_cam.to(device=tokens.device),
            batch_size=B,
            num_frames=T,
            num_views=V,
            name="T_base_cam",
        )

        centers = make_patch_centers(
            image_height,
            image_width,
            patch_grid_hw,
            device=tokens.device,
            dtype=torch.float32,
        )
        delta, valid = compute_projected_deltas(
            K,
            T_base_cam,
            wrist_view_idx=self.wrist_view_idx,
            support_view_indices=self.support_view_indices,
            patch_centers_uv=centers,
            depth_anchors=self.depth_anchors,
            image_height=image_height,
            image_width=image_width,
            grid_hw=patch_grid_hw,
            normalize_by_patch=self.normalize_delta_by_patch,
            eps=self.eps,
        )

        flat_tokens = tokens.reshape(B * T, V, N, C)
        wrist_tokens = flat_tokens[:, self.wrist_view_idx]
        support_tokens = flat_tokens[:, list(self.support_view_indices)].reshape(B * T, -1, C)
        wrist_delta = self._cross_view_delta(wrist_tokens, support_tokens, delta, valid)

        out = flat_tokens.clone()
        residual_gate = torch.sigmoid(self.residual_gate_logit).to(dtype=wrist_delta.dtype)
        out[:, self.wrist_view_idx] = wrist_tokens + residual_gate * wrist_delta
        out = out.reshape(B, T, V, N, C)
        if original_ndim == 4:
            return out[:, 0]
        return out

    def _axis_freqs(self, num_pairs: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (torch.arange(num_pairs, device=device, dtype=dtype) / max(num_pairs, 1))
        )

    def _rayrope_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        # q: [B, Q, H, D], k: [B, S, H, D], delta: [B, Q, S, A, 2]
        B, Q, H, D = q.shape
        S = k.shape[1]
        A = delta.shape[3]
        rotary_dim = (D // 4) * 4
        if rotary_dim < 4:
            base = torch.einsum("bqhd,bshd->bhqs", q, k)
            return base.unsqueeze(-1).expand(B, H, Q, S, A)

        axis_dim = rotary_dim // 2
        rest_dim = D - rotary_dim
        qx, qy = q[..., :axis_dim], q[..., axis_dim:rotary_dim]
        kx, ky = k[..., :axis_dim], k[..., axis_dim:rotary_dim]

        def axis_score(q_axis: torch.Tensor, k_axis: torch.Tensor, delta_axis: torch.Tensor) -> torch.Tensor:
            q_even, q_odd = q_axis[..., 0::2], q_axis[..., 1::2]
            k_even, k_odd = k_axis[..., 0::2], k_axis[..., 1::2]
            freqs = self._axis_freqs(q_even.shape[-1], device=q.device, dtype=q.dtype)
            angle = delta_axis.unsqueeze(-1).to(dtype=q.dtype) * freqs
            cos = angle.cos().unsqueeze(-2)
            sin = angle.sin().unsqueeze(-2)
            q_even = q_even[:, :, None, None, :, :]
            q_odd = q_odd[:, :, None, None, :, :]
            k_even = k_even[:, None, :, None, :, :]
            k_odd = k_odd[:, None, :, None, :, :]
            rotated_even = k_even * cos - k_odd * sin
            rotated_odd = k_even * sin + k_odd * cos
            score = (q_even * rotated_even + q_odd * rotated_odd).sum(dim=-1)
            return score.permute(0, 4, 1, 2, 3).contiguous()

        score = axis_score(qx, kx, delta[..., 0]) + axis_score(qy, ky, delta[..., 1])
        if rest_dim > 0:
            q_rest = q[..., rotary_dim:]
            k_rest = k[..., rotary_dim:]
            rest = torch.einsum("bqhd,bshd->bhqs", q_rest, k_rest).unsqueeze(-1)
            score = score + rest
        return score

    def _cross_view_delta(
        self,
        wrist_tokens: torch.Tensor,
        support_tokens: torch.Tensor,
        delta: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(self.norm_q(wrist_tokens)).view(
            wrist_tokens.shape[0], wrist_tokens.shape[1], self.num_heads, self.head_dim
        )
        support_norm = self.norm_kv(support_tokens)
        k = self.k_proj(support_norm).view(
            support_tokens.shape[0], support_tokens.shape[1], self.num_heads, self.head_dim
        )
        v = self.v_proj(support_norm).view(
            support_tokens.shape[0], support_tokens.shape[1], self.num_heads, self.head_dim
        )
        depth_anchor_logits = self.depth_anchor_head(support_norm)
        depth_anchor_weight = F.softmax(depth_anchor_logits.float(), dim=-1)

        q_score = q.float()
        k_score = k.float()
        v_value = v
        chunks = []
        for start in range(0, q.shape[1], self.query_chunk_size):
            end = min(start + self.query_chunk_size, q.shape[1])
            delta_chunk = delta[:, start:end]
            valid_chunk = valid[:, start:end]
            score_anchor = self._rayrope_scores(q_score[:, start:end], k_score, delta_chunk)
            anchor_weight = (
                depth_anchor_weight[:, None, None, :, :] * valid_chunk[:, None].float()
            )
            denom = anchor_weight.sum(dim=-1).clamp_min(self.eps)
            score = (score_anchor * anchor_weight).sum(dim=-1) / denom
            score = score / math.sqrt(float(self.head_dim))

            support_valid = valid_chunk.any(dim=-1)
            no_valid = ~support_valid.any(dim=-1, keepdim=True)
            support_mask = support_valid | no_valid
            score = score.masked_fill(~support_mask[:, None, :, :], torch.finfo(score.dtype).min)

            attn = F.softmax(score, dim=-1, dtype=torch.float32).to(dtype=v_value.dtype)
            chunk = torch.einsum("bhqs,bshd->bqhd", attn, v_value)
            chunks.append(chunk)

        out = torch.cat(chunks, dim=1).reshape(
            wrist_tokens.shape[0], wrist_tokens.shape[1], self.hidden_size
        )
        return self.out_proj(out)
