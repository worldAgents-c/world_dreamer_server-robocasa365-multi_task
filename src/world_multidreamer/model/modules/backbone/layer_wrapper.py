from __future__ import annotations

import torch
import torch.nn as nn


class LayerWrapper(nn.Module):
    def __init__(
        self,
        layer,
        layer_idx,
        internal_projection=4,
        img_pattern=[151652],
        compression_token_count=1,
    ):
        super().__init__()
        if compression_token_count != 1:
            raise AssertionError("Only one compression token is supported")
        self.layer = layer
        self.layer_idx = layer_idx
        self.internal_projection = internal_projection
        self.compression_token_count = compression_token_count
        self.img_pattern = img_pattern

    def get_removing_indices(self, hidden_states, input_ids, num_views=None):
        starts = self._pattern_starts(input_ids, hidden_states.device)
        begin = torch.tensor([item[0] for item in starts], device=hidden_states.device).unsqueeze(1)
        if num_views is None:
            end_values = [item[-1] for item in starts]
        else:
            end_values = [item[-int(view_count)] for item, view_count in zip(starts, num_views)]
        end = torch.tensor(end_values, device=hidden_states.device).unsqueeze(1)
        return begin, end

    def left_pad_emb_list(self, emb_list):
        flipped = [value.flip(0) for value in emb_list]
        return torch.nn.utils.rnn.pad_sequence(flipped, batch_first=True, padding_value=0).flip(1)

    def forward(self, hidden_states, input_ids, *args, **kwargs):
        kwargs = self._normalize_imagewise_flag(kwargs)
        if not self._should_compress(hidden_states, kwargs):
            return self.layer(hidden_states, *args, **kwargs), kwargs

        num_views = kwargs["num_views"] if kwargs.get("image_wise_encoding") else None
        keep_front, keep_back, compress, begin = self._token_masks(
            hidden_states,
            input_ids,
            num_views,
        )
        hidden_states = self._pack_hidden_states(hidden_states, keep_front, keep_back, compress)
        self._rewrite_attention_masks(kwargs, keep_front, keep_back, compress)
        self._rewrite_position_ids(kwargs, keep_front, keep_back, compress, begin)
        self._rewrite_position_embeddings(kwargs, keep_front, keep_back, compress, begin)
        if kwargs.get("cache_position") is not None:
            kwargs["cache_position"] = kwargs["cache_position"][: hidden_states.shape[1]]
        return self.layer(hidden_states, *args, **kwargs), kwargs

    def _should_compress(self, hidden_states: torch.Tensor, kwargs: dict) -> bool:
        incremental = kwargs.get("cache_position") is not None and hidden_states.shape[1] == 1
        return self.layer_idx == self.internal_projection and not incremental

    def _pattern_starts(self, input_ids: torch.Tensor, device) -> list[torch.Tensor]:
        pattern = torch.as_tensor(self.img_pattern, device=device).view(1, 1, -1)
        windows = input_ids.unfold(dimension=1, size=len(self.img_pattern), step=1)
        matches = (windows == pattern).all(dim=-1)
        starts = [torch.nonzero(matches[index], as_tuple=False).squeeze(-1) for index in range(input_ids.shape[0])]
        if any(item.numel() == 0 for item in starts):
            raise ValueError("Image token pattern was not found in one or more samples")
        return starts

    def _token_masks(self, hidden_states, input_ids, num_views):
        batch, seq_len, _ = hidden_states.shape
        positions = torch.arange(seq_len, device=hidden_states.device).view(1, -1).expand(batch, -1)
        begin, end = self.get_removing_indices(hidden_states, input_ids, num_views=num_views)
        compress = (end > begin).reshape(-1)
        return positions < begin, positions >= end, compress, begin.reshape(-1)

    def _pack_hidden_states(self, hidden_states, keep_front, keep_back, compress):
        dropped = ~(keep_front | keep_back)
        summary = (
            (hidden_states * dropped.unsqueeze(-1)).sum(dim=1)
            / dropped.sum(dim=1, keepdim=True).clamp(min=1)
        ).reshape(hidden_states.shape[0], 1, hidden_states.shape[-1])
        parts = []
        for index in range(hidden_states.shape[0]):
            middle = summary[index] if bool(compress[index]) else hidden_states[index, :0]
            parts.append(
                torch.cat(
                    [hidden_states[index][keep_front[index]], middle, hidden_states[index][keep_back[index]]],
                    dim=0,
                )
            )
        return self.left_pad_emb_list(parts)

    def _rewrite_attention_masks(self, kwargs, keep_front, keep_back, compress) -> None:
        for name in ("attention_mask", "attention_mask_2"):
            value = kwargs.get(name)
            if value is None:
                continue
            rows = []
            for index in range(value.shape[0]):
                middle = (
                    value.new_ones((1,))
                    if bool(compress[index])
                    else value[index, :0]
                )
                rows.append(torch.cat([value[index][keep_front[index]], middle, value[index][keep_back[index]]]))
            kwargs[name] = self.left_pad_emb_list(rows)

    def _rewrite_position_ids(self, kwargs, keep_front, keep_back, compress, begin) -> None:
        value = kwargs.get("position_ids")
        if value is None:
            return
        if value.dim() == 2:
            rows = [
                self._splice_1d(value[index], keep_front[index], keep_back[index], compress[index], int(begin[index]))
                for index in range(value.shape[0])
            ]
            kwargs["position_ids"] = self.left_pad_emb_list(rows)
            return
        if value.dim() == 3:
            rows = [
                self._splice_2d(value[:, index, :], keep_front[index], keep_back[index], compress[index], int(begin[index]))
                .transpose(0, 1)
                for index in range(value.shape[1])
            ]
            kwargs["position_ids"] = self.left_pad_emb_list(rows).permute(2, 0, 1)
            return
        raise ValueError(f"Unsupported position_ids shape: {value.shape}")

    def _rewrite_position_embeddings(self, kwargs, keep_front, keep_back, compress, begin) -> None:
        value = kwargs.get("position_embeddings")
        if value is None:
            return
        updated = []
        for tensor in value:
            rows = [
                self._splice_1d(tensor[index], keep_front[index], keep_back[index], compress[index], int(begin[index]))
                for index in range(tensor.shape[0])
            ]
            updated.append(self.left_pad_emb_list(rows))
        kwargs["position_embeddings"] = tuple(updated)

    @staticmethod
    def _splice_1d(values, keep_front, keep_back, compress, begin_index: int):
        middle = values[begin_index : begin_index + 1] if bool(compress) else values[:0]
        return torch.cat([values[keep_front], middle, values[keep_back]], dim=0)

    @staticmethod
    def _splice_2d(values, keep_front, keep_back, compress, begin_index: int):
        middle = values[:, begin_index : begin_index + 1] if bool(compress) else values[:, :0]
        return torch.cat([values[:, keep_front], middle, values[:, keep_back]], dim=-1)

    @staticmethod
    def _normalize_imagewise_flag(kwargs: dict) -> dict:
        value = kwargs.get("image_wise_encoding")
        if isinstance(value, torch.Tensor):
            kwargs["image_wise_encoding"] = bool(value[0].item()) if value.numel() > 1 else bool(value.item())
        return kwargs
