import numpy as np


def make_target(semantic, instances):
    semantic, instances = np.asarray(semantic), np.asarray(instances)
    if semantic.ndim != 2 or instances.shape != semantic.shape:
        raise ValueError('Semantic and instance masks must be aligned 2D arrays')
    if not np.isin(semantic, np.arange(20)).all():
        raise ValueError('Unexpected PASTIS semantic labels')
    valid = semantic != 19
    target = ((semantic >= 1) & (semantic <= 18)).astype(np.uint8)
    margin = np.zeros(semantic.shape, dtype=bool)
    h, w = semantic.shape
    if h >= 2 and w >= 2:
        ids = np.lib.stride_tricks.sliding_window_view(instances, (2, 2))
        keep = np.lib.stride_tricks.sliding_window_view(valid, (2, 2))
        low = np.where(keep, ids, np.inf).min(axis=(-2, -1))
        high = np.where(keep, ids, -np.inf).max(axis=(-2, -1))
        mixed = (keep.sum(axis=(-2, -1)) >= 2) & (low != high)
        for dy in (0, 1):
            for dx in (0, 1):
                margin[dy:dy + h - 1, dx:dx + w - 1] |= mixed
    target[margin & valid] = 2
    target[~valid] = 19
    return target
