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

    return ClusterInput(
        xyz=select(frame.xyz),
        rows=readonly(rows),
        columns=readonly(columns),
        scan_shape=frame.xyz.shape[:2],
        intensity=select(frame.intensity),
        reflectivity=select(frame.reflectivity),
        missing_return=readonly(~frame.valid_return),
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
