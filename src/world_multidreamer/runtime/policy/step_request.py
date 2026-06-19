from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


_OPTION_FIELDS = frozenset(
    {
        "reset_session",
        "session_ids",
    }
)


@dataclass(slots=True)
class StepRequest:
    obs: dict
    batch_size: int
    sids: list[str] | None = None
    reset_mask: list[bool] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate_shapes(self) -> None:
        _expect_list("session_ids", self.sids, self.batch_size, item_type=str)
        _expect_list("reset_session", self.reset_mask, self.batch_size, item_type=(bool, int))


def infer_batch_size(obs: dict) -> int:
    for group in ("video", "state"):
        values = obs.get(group)
        if isinstance(values, dict) and values:
            first = next(iter(values.values()))
            shape = getattr(first, "shape", None)
            if shape is not None:
                return int(shape[0])
    language = obs.get("language")
    if isinstance(language, dict) and language:
        first = next(iter(language.values()))
        if isinstance(first, list):
            return len(first)
    keys = sorted(obs.keys()) if isinstance(obs, dict) else type(obs).__name__
    raise ValueError(f"Cannot infer request batch size from observation keys: {keys}")


def decode_options_to_step_request(
    obs: dict,
    options: dict | None,
    *,
    validate: bool = True,
) -> StepRequest:
    batch_size = infer_batch_size(obs)
    opts = _coerce_options(options)
    request = StepRequest(
        obs=obs,
        batch_size=batch_size,
        sids=_as_list(opts.get("session_ids")),
        reset_mask=_as_list(opts.get("reset_session")),
        extras={key: value for key, value in opts.items() if key not in _OPTION_FIELDS},
    )
    if validate:
        request.validate_shapes()
    return request


def _coerce_options(options: dict | None) -> dict:
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError(f"options must be a dict, got {type(options).__name__}")
    return options


def _as_list(value):
    if value is None or isinstance(value, list):
        return value
    return list(value)


def _expect_list(name: str, value, batch_size: int, *, item_type) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list, got {type(value).__name__}")
    if len(value) != batch_size:
        raise ValueError(f"{name} length {len(value)} != batch size {batch_size}")
    for index, item in enumerate(value):
        if not isinstance(item, item_type):
            expected = (
                " or ".join(t.__name__ for t in item_type)
                if isinstance(item_type, tuple)
                else item_type.__name__
            )
            raise ValueError(f"{name}[{index}] must be {expected}, got {type(item).__name__}")
