from typing import Literal

import numpy as np
from sklearn.cluster import DBSCAN

from .core import ClusterInput


def dbscan_cluster(
    data: ClusterInput,
    *,
    dimensions: Literal["xy", "xyz"] = "xy",
    eps: float = 0.4,
    min_samples: int = 3,
) -> np.ndarray:
    if dimensions not in ("xy", "xyz"):
        raise ValueError("dimensions must be 'xy' or 'xyz'")
    if not np.isfinite(eps) or eps <= 0 or min_samples < 1:
        raise ValueError("eps must be finite and positive; min_samples must be >= 1")
    if data.xyz.ndim != 2 or data.xyz.shape[1] != 3:
        raise ValueError("Expected xyz with shape (N, 3)")
    if len(data.xyz) == 0:
        return np.empty(0, dtype=np.int64)

    coordinates = data.xyz[:, :2] if dimensions == "xy" else data.xyz
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coordinates)
    noise = labels == -1
    first = int(labels.max()) + 1
    labels[noise] = np.arange(first, first + int(noise.sum()))
    return labels
