from __future__ import annotations


def get_accumulate_timestamp_idxs(
    timestamps: list[float],
    start_time: float,
    dt: float,
    next_global_idx: int,
) -> tuple[list[int], list[int], int]:
    local_idxs: list[int] = []
    global_idxs: list[int] = []
    for local_idx, timestamp in enumerate(timestamps):
        target_global_idx = int((float(timestamp) - float(start_time)) / float(dt) + 1e-6)
        while next_global_idx <= target_global_idx:
            local_idxs.append(local_idx)
            global_idxs.append(next_global_idx)
            next_global_idx += 1
    return local_idxs, global_idxs, next_global_idx
