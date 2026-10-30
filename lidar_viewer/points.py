"""Select and color LiDAR returns."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, replace

import numpy as np

from .data import LidarFrame

COLOR_MODES = ("ring", "range", "intensity", "reflectivity", "ambient")
VISIBILITY_MODES = ("all", "non-land")

PALETTE = np.array([
    [0.16, 0.27, 0.65],
    [0.13, 0.75, 0.76],
    [1.00, 0.92, 0.42],
])


def ring_colors(values: np.ndarray, n_rings: int) -> np.ndarray:
    values = np.asarray(values)
    rings, indices = np.unique(values, return_inverse=True)
    denominator = max(n_rings - 1, 1)
    palette = np.array([
        colorsys.hsv_to_rgb(0.68 * (1.0 - float(r) / denominator), 0.85, 1.0)
        for r in rings
    ], dtype=np.float64).reshape(-1, 3)
    return palette[indices]


@dataclass(frozen=True)
class ColorScale:
    mode: str
    low: float
    high: float

    def colors(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if self.mode == "ring":
            return ring_colors(values, int(self.high) + 1)
        colors = np.zeros((values.size, 3), dtype=np.float64)
        finite = np.isfinite(values)
        if not finite.any():
            return colors
        values = values[finite]
        if self.mode in ("intensity", "ambient"):
            values = np.log1p(np.maximum(values, 0.0))
            low = np.log1p(max(self.low, 0.0))
            high = np.log1p(max(self.high, 0.0))
        else:
            low, high = self.low, self.high
        scaled = np.zeros(len(values), dtype=np.float64)
        if high > low:
            scaled = np.clip((values - low) / (high - low), 0, 1)
        stops = np.array([0.0, 0.5, 1.0])
        colors[finite] = np.column_stack([
            np.interp(scaled, stops, PALETTE[:, channel]) for channel in range(3)
        ])
        return colors


def make_color_scale(values: np.ndarray, mode: str) -> ColorScale:
    if mode == "ring":
        return ColorScale(mode, 0.0, float(max(np.shape(values)[0] - 1, 0)))
    if mode not in COLOR_MODES:
        raise ValueError(f"Unknown color mode: {mode}")
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if not valid.size:
        return ColorScale(mode, 0.0, 0.0)
    if mode in ("intensity", "ambient"):
        valid = np.log1p(np.maximum(valid, 0.0))
        low, high = np.expm1(np.percentile(valid, [2, 98]))
    else:
        low, high = np.percentile(valid, [2, 98])
    return ColorScale(mode, float(low), float(high))


def scalar_colors(values: np.ndarray, mode: str = "range") -> np.ndarray:
    return make_color_scale(values, mode).colors(values)


@dataclass(frozen=True)
class PreparedScan:
    xyz: np.ndarray
    colors: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    source_index: int
    timestamp_ns: int
    color_mode: str = "ring"
    color_scale: ColorScale | None = None
    environment_class: np.ndarray | None = None
    visibility: str = "all"


def prepare_frame(frame: LidarFrame, color_mode: str = "ring", *,
                  include_filtered: bool = False) -> PreparedScan:
    if color_mode not in COLOR_MODES:
        raise ValueError(f"Unknown color mode: {color_mode}")
    valid = (frame.valid_return & np.isfinite(frame.xyz).all(axis=-1)
             if include_filtered else frame.retained)
    rows, columns = np.nonzero(valid)
    xyz = frame.xyz[rows, columns]
    if color_mode == "ring":
        values = frame.ring[rows, columns]
        scale = make_color_scale(frame.ring, color_mode)
    else:
        field = getattr(frame, color_mode)
        if field is None:
            raise ValueError(f"Missing scans/{color_mode} in LiDAR HDF5")
        values = field[rows, columns]
        scale = make_color_scale(values, color_mode)
    return PreparedScan(
        xyz=xyz, colors=scale.colors(values), color_scale=scale,
        row_indices=rows, column_indices=columns,
        source_index=frame.source_index, timestamp_ns=frame.timestamp_ns,
        color_mode=color_mode,
        environment_class=(frame.environment_class[rows, columns]
                           if frame.classified else None),
    )


def display_scan(scan: PreparedScan, visibility: str) -> PreparedScan:
    if visibility not in VISIBILITY_MODES:
        raise ValueError(f"Unknown visibility mode: {visibility}")
    if visibility == "all":
        return scan
    if scan.environment_class is None:
        raise ValueError("Land/non-land classification unavailable")
    keep = scan.environment_class != 1
    return replace(
        scan, xyz=scan.xyz[keep], colors=scan.colors[keep],
        row_indices=scan.row_indices[keep], column_indices=scan.column_indices[keep],
        environment_class=scan.environment_class[keep], visibility=visibility,
    )
