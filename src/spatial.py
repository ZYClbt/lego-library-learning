"""Derive connector indices from BrickNet geometry."""
from functools import lru_cache
import numpy as np
from src.data import STEMS
from bricknet.graph import _part_info


@lru_cache(None)
def grid(stem, end):
    info = _part_info(STEMS.index(stem))
    return {i: tuple(info.frames[i, :3, 3]) for (i, c) in enumerate(info.conns) if c[1] == ('stud', 'hole')[end]}


@lru_cache(None)
def ports(stem, end, pattern):
    points = grid(stem, end)
    # (N, 3) float64 - all connector centers on this face.
    xyz = np.array(list(points.values()))
    if not len(xyz):
        raise ValueError('no ports')
    half = np.ptp(xyz, axis=0) / 2
    (slope, intercept, offsets) = pattern
    center = xyz.min(axis=0) + half + half * slope + intercept
    result = []
    for target in center + offsets:
        hits = [p for (p, v) in points.items() if np.max(abs(v - target)) < 1e-05]
        if len(hits) != 1:
            raise ValueError('unresolved port')
        result.append(hits[0])
    return tuple(result)
