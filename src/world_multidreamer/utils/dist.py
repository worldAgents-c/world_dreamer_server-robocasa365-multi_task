import os
from typing import Any


def _torch_dist():
    try:
        import torch
    except Exception:
        return None
    dist = getattr(torch, "distributed", None)
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return None
    return dist


def get_global_rank() -> int:
    dist = _torch_dist()
    if dist is not None:
        try:
            return int(dist.get_rank())
        except Exception:
            pass
    return int(os.environ.get("RANK", "0"))


def is_dist_initialized() -> bool:
    return _torch_dist() is not None


def is_global_zero() -> bool:
    return get_global_rank() == 0


def rank_zero_print(*args: Any, force: bool = False, **kwargs: Any):
    if force or is_global_zero():
        print(*args, **kwargs)
