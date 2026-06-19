from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical


@dataclass
class PromptRoutingResult:

    condition_tokens: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    logits: torch.Tensor
    alpha: torch.Tensor
    z_prompt: torch.Tensor
    selected_group: Optional[torch.Tensor] = None
    log_prob: Optional[torch.Tensor] = None


class PromptRouter(nn.Module):

    def __init__(
        self,
        condition_dim: int,
        num_groups: int = 5,
        num_prompt_tokens: int = 5,
        prompt_init_std: float = 0.02,
        selector_hidden_dim: Optional[int] = None,
        selector_type: str = "mlp",
        prompt_routing: str = "softmax",
        use_gumbel: bool = False,
        gumbel_tau: float = 1.0,
        state_dim: Optional[int] = None,
    ):
        super().__init__()
        if num_groups <= 0:
            raise ValueError(f"num_groups must be positive, got {num_groups}")
        if num_prompt_tokens <= 0:
            raise ValueError(f"num_prompt_tokens must be positive, got {num_prompt_tokens}")

        self.condition_dim = int(condition_dim)
        self.num_groups = int(num_groups)
        self.num_prompt_tokens = int(num_prompt_tokens)
        self.prompt_routing = prompt_routing
        self.use_gumbel = bool(use_gumbel)
        self.gumbel_tau = float(gumbel_tau)

        self.prompt_bank = nn.Parameter(
            torch.empty(self.num_groups, self.num_prompt_tokens, self.condition_dim)
        )
        nn.init.normal_(self.prompt_bank, mean=0.0, std=prompt_init_std)

        selector_hidden_dim = int(selector_hidden_dim or condition_dim)
        selector_type = selector_type.lower()
        if selector_type == "mlp":
            self.selector = nn.Sequential(
                nn.LayerNorm(self.condition_dim),
                nn.Linear(self.condition_dim, selector_hidden_dim),
                nn.GELU(),
                nn.Linear(selector_hidden_dim, self.num_groups),
            )
        elif selector_type == "linear":
            self.selector = nn.Linear(self.condition_dim, self.num_groups)
        else:
            raise ValueError(f"Unsupported selector_type={selector_type!r}")

        if state_dim is not None and int(state_dim) != self.condition_dim:
            self.state_proj = nn.Linear(int(state_dim), self.condition_dim)
        else:
            self.state_proj = nn.Identity()

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if tokens.dim() != 3:
            raise ValueError(f"Expected tokens with shape [B, T, D], got {tuple(tokens.shape)}")
        if mask is None:
            return tokens.mean(dim=1)
        if mask.dim() != 2 or mask.shape[:2] != tokens.shape[:2]:
            raise ValueError(
                "Attention mask must have shape [B, T] matching tokens; "
                f"got mask={tuple(mask.shape)}, tokens={tuple(tokens.shape)}"
            )
        mask = mask.to(device=tokens.device, dtype=tokens.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (tokens * mask.unsqueeze(-1)).sum(dim=1) / denom

    def _selector_dtype(self) -> torch.dtype:
        return next(self.selector.parameters()).dtype

    def _route(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        logits = self.selector(context)

        if self.use_gumbel or self.prompt_routing == "gumbel":
            alpha = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=False, dim=-1)
            return logits, alpha, None, None

        if self.prompt_routing == "categorical":
            if self.training:
                dist = Categorical(logits=logits)
                selected_group = dist.sample()
                log_prob = dist.log_prob(selected_group)
            else:
                selected_group = logits.argmax(dim=-1)
                log_prob = F.log_softmax(logits, dim=-1).gather(
                    1, selected_group[:, None]
                ).squeeze(1)
            alpha = F.one_hot(selected_group, num_classes=self.num_groups).to(dtype=logits.dtype)
            return logits, alpha, selected_group, log_prob

        if self.prompt_routing != "softmax":
            raise ValueError(f"Unsupported prompt_routing={self.prompt_routing!r}")
        alpha = F.softmax(logits, dim=-1)
        return logits, alpha, None, None

    def append_to_condition(
        self,
        condition_tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        state_tokens: Optional[torch.Tensor] = None,
    ) -> PromptRoutingResult:

        if condition_tokens.dim() != 3:
            raise ValueError(
                "condition_tokens must have shape [B, T_condition, D_condition], "
                f"got {tuple(condition_tokens.shape)}"
            )
        batch_size, _, condition_dim = condition_tokens.shape
        if condition_dim != self.condition_dim:
            raise ValueError(
                f"PromptRouter condition_dim={self.condition_dim} but received {condition_dim}"
            )

        selector_dtype = self._selector_dtype()
        context = self._masked_mean(condition_tokens, attention_mask).to(dtype=selector_dtype)

        if state_tokens is not None:
            state_context = self._masked_mean(state_tokens, None).to(
                device=context.device, dtype=selector_dtype
            )
            state_context = self.state_proj(state_context)
            context = context + state_context.to(dtype=context.dtype)

        logits, alpha, selected_group, log_prob = self._route(context)
        prompt_bank = self.prompt_bank.to(device=alpha.device, dtype=alpha.dtype)
        z_prompt = torch.einsum("bg,gtd->btd", alpha, prompt_bank)

        expected_prompt_shape = (batch_size, self.num_prompt_tokens, self.condition_dim)
        if tuple(z_prompt.shape) != expected_prompt_shape:
            raise RuntimeError(
                "z_prompt shape mismatch: "
                f"expected {expected_prompt_shape}, got {tuple(z_prompt.shape)}"
            )

        z_prompt_for_condition = z_prompt.to(
            device=condition_tokens.device, dtype=condition_tokens.dtype
        )
        condition_with_prompt = torch.cat([condition_tokens, z_prompt_for_condition], dim=1)

        if attention_mask is not None:
            prompt_mask = torch.ones(
                batch_size,
                self.num_prompt_tokens,
                device=attention_mask.device,
                dtype=attention_mask.dtype,
            )
            attention_mask = torch.cat([attention_mask, prompt_mask], dim=1)

        return PromptRoutingResult(
            condition_tokens=condition_with_prompt,
            attention_mask=attention_mask,
            logits=logits,
            alpha=alpha,
            z_prompt=z_prompt_for_condition,
            selected_group=selected_group,
            log_prob=log_prob,
        )
