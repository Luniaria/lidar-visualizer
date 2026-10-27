"""Select valid pixels."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np

from .data import LidarFrame


@dataclass(frozen=True)
class PreparedScan:
    xyz: np.ndarray                 # N x 3, original LiDAR coordinates
    colors: np.ndarray              # N x 3, float RGB in [0, 1]
    row_indices: np.ndarray         # original organized-scan rows
    column_indices: np.ndarray      # original organized-scan columns
    source_index: int               # source frame index in MUT recording
    timestamp_ns: int


def prepare_frame(frame: LidarFrame) -> PreparedScan:
    rows, columns = np.nonzero(frame.retained)
    xyz = frame.xyz[rows, columns]
    n_rings = max(frame.ring.shape[0] - 1, 1)
    ring_values, palette_index = np.unique(frame.ring[rows, columns], return_inverse=True)
    palette = np.asarray([
        colorsys.hsv_to_rgb(0.68 * (1 - float(r) / n_rings), 0.85, 1.0)
        for r in ring_values
    ], dtype=np.float64).reshape(-1, 3)
    colors = palette[palette_index]
    return PreparedScan(
        xyz=xyz, colors=colors, row_indices=rows, column_indices=columns,
        source_index=frame.source_index, timestamp_ns=frame.timestamp_ns,
    )
