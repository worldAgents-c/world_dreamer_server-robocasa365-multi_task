# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from the original NVIDIA Isaac GR00T N1.7.
# Original source: https://github.com/NVIDIA/Isaac-GR00T

import math

import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        bsz, horizon = timesteps.shape
        half = self.embedding_dim // 2
        scale = torch.exp(
            torch.arange(half, device=timesteps.device, dtype=torch.float32)
            * (-math.log(10000.0) / half)
        )
        angles = timesteps.float().reshape(bsz, horizon, 1) * scale.reshape(1, 1, half)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


def _repeat_to_dim(tensor: torch.Tensor, dim: int, axis: int) -> torch.Tensor:
    current = tensor.shape[axis]
    repeats, remainder = divmod(dim, current)
    pieces = [tensor] * repeats
    if remainder:
        slicer = [slice(None)] * tensor.ndim
        slicer[axis] = slice(0, remainder)
        pieces.append(tensor[tuple(slicer)])
    return torch.cat(pieces, dim=axis)


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        weight = self.W[cat_ids]
        bias = self.b[cat_ids].unsqueeze(1)
        return torch.bmm(x, weight) + bias

    def expand_action_dimension(
        self, old_action_dim, new_action_dim, expand_input=False, expand_output=False
    ):
        if new_action_dim <= old_action_dim:
            raise ValueError(
                f"new_action_dim={new_action_dim} must be larger than old_action_dim={old_action_dim}"
            )
        if expand_input and self.W.shape[1] == old_action_dim:
            self.W = nn.Parameter(_repeat_to_dim(self.W, new_action_dim, axis=1))
        if expand_output and self.W.shape[2] == old_action_dim:
            self.W = nn.Parameter(_repeat_to_dim(self.W, new_action_dim, axis=2))
            if self.b.shape[1] == old_action_dim:
                self.b = nn.Parameter(_repeat_to_dim(self.b, new_action_dim, axis=1))


class SmallMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)

    def expand_action_dimension(self, old_action_dim, new_action_dim):
        self.layer2.expand_action_dimension(
            old_action_dim, new_action_dim, expand_input=False, expand_output=True
        )


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        bsz, horizon, _ = actions.shape
        if timesteps.dim() == 1 and timesteps.shape[0] == bsz:
            timesteps = timesteps[:, None].expand(-1, horizon)
        elif timesteps.dim() != 2 or tuple(timesteps.shape) != (bsz, horizon):
            raise ValueError(
                f"Expected timesteps shape ({bsz},) or ({bsz}, {horizon}), got {tuple(timesteps.shape)}"
            )

        action_features = self.W1(actions, cat_ids)
        time_features = self.pos_encoding(timesteps).to(dtype=action_features.dtype)
        fused = torch.cat((action_features, time_features), dim=-1)
        fused = F.silu(self.W2(fused, cat_ids))
        return self.W3(fused, cat_ids)

    def expand_action_dimension(self, old_action_dim, new_action_dim):
        self.W1.expand_action_dimension(
            old_action_dim, new_action_dim, expand_input=True, expand_output=False
        )
