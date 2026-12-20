from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np

from lidar_viewer.data import LidarFrame


@dataclass(frozen=True)
class ClusterInput:
    xyz: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    scan_shape: tuple[int, int]
    intensity: np.ndarray | None
    reflectivity: np.ndarray | None
    missing_return: np.ndarray | None = None
    row_elevation: np.ndarray | None = None


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    runtime_s: float

    @property
    def cluster_count(self) -> int:
        return int(np.unique(self.labels).size)


def make_cluster_input(frame: LidarFrame) -> ClusterInput:
    if not frame.classified or frame.environment_class is None:
        raise ValueError("Non-land classification is required for clustering")

    keep = frame.retained & (frame.environment_class == 2)
    rows, columns = np.nonzero(keep)

    def readonly(values: np.ndarray) -> np.ndarray:
        selected = np.array(values, copy=True)
        selected.setflags(write=False)
        return selected

    def select(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else readonly(values[rows, columns])

    # Estimate channel elevation from all valid returns, independent of
    # the land/non-land selection. This defines sensor geometry only.
    directions = np.asarray(frame.xyz, dtype=float)
    magnitude = np.linalg.norm(directions, axis=-1)
    suitable = frame.valid_return & np.isfinite(directions).all(axis=-1) & (magnitude > 0)
    elevation = np.full(frame.xyz.shape[:2], np.nan, dtype=float)
    elevation[suitable] = np.arcsin(np.clip(directions[..., 2][suitable] / magnitude[suitable], -1, 1))
    row_elevation = np.array([np.median(elevation[row, np.isfinite(elevation[row])])
                              if np.isfinite(elevation[row]).any() else np.nan
                              for row in range(frame.xyz.shape[0])])
    return ClusterInput(
        xyz=select(frame.xyz),
        rows=readonly(rows),
        columns=readonly(columns),
        scan_shape=frame.xyz.shape[:2],
        intensity=select(frame.intensity),
        reflectivity=select(frame.reflectivity),
        missing_return=readonly(~frame.valid_return),
        row_elevation=readonly(row_elevation),
    )


def run_cluster(data: ClusterInput, method: Callable[[ClusterInput], np.ndarray]) -> ClusterResult:
    start = perf_counter()
    labels = np.asarray(method(data))
    runtime_s = perf_counter() - start

    if labels.shape != (len(data.xyz),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected one integer cluster label per non-land measurement")
    if np.any(labels < 0):
        raise ValueError("Every non-land measurement must have a cluster label")

    return ClusterResult(labels.copy(), runtime_s)
