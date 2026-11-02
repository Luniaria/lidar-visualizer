"""Range-image segmentation of Bogoslavskyi and Stachniss (IROS 2016)."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .core import ClusterInput


def bogoslavskyi_cluster(data: ClusterInput, *, theta_deg: float = 10.0) -> np.ndarray:
    if not np.isfinite(theta_deg) or not 0 < theta_deg < 90:
        raise ValueError("theta_deg must be between 0 and 90 degrees")

    xyz = np.asarray(data.xyz, dtype=np.float64)
    n = len(xyz)
    if xyz.shape != (n, 3):
        raise ValueError("Expected xyz with shape (N, 3)")
    if n == 0:
        return np.empty(0, dtype=np.int64)

    ranges = np.linalg.norm(xyz, axis=1)
    if not np.all(np.isfinite(ranges) & (ranges > 0)):
        raise ValueError("Selected points must have finite, positive sensor ranges")

    height, width = data.scan_shape
    indices = np.full((height, width), -1, dtype=np.int32)
    if len(data.rows) != n or len(data.columns) != n:
        raise ValueError("Scan indices must match the selected points")
    if (np.any(data.rows < 0) or np.any(data.rows >= height)
            or np.any(data.columns < 0) or np.any(data.columns >= width)):
        raise ValueError("Scan indices are out of bounds")
    indices[data.rows, data.columns] = np.arange(n, dtype=np.int32)
    if np.count_nonzero(indices >= 0) != n:
        raise ValueError("Each selected point must have a unique range-image pixel")

    sources = [indices[:, :-1].ravel(), indices[:-1, :].ravel()]
    targets = [indices[:, 1:].ravel(), indices[1:, :].ravel()]
    if width > 2:
        sources.append(indices[:, -1])
        targets.append(indices[:, 0])

    a = np.concatenate(sources)
    b = np.concatenate(targets)
    valid = (a >= 0) & (b >= 0)
    a, b = a[valid], b[valid]

    unit = xyz / ranges[:, None]
    cosine = np.clip(np.einsum("ij,ij->i", unit[a], unit[b]), -1.0, 1.0)
    sine = np.sqrt(np.maximum(0.0, 1.0 - cosine * cosine))
    d1 = np.maximum(ranges[a], ranges[b])
    d2 = np.minimum(ranges[a], ranges[b])
    beta = np.arctan2(d2 * sine, d1 - d2 * cosine)
    merge = beta > np.deg2rad(theta_deg)

    adjacency = csr_matrix(
        (np.ones(np.count_nonzero(merge), dtype=np.uint8), (a[merge], b[merge])),
        shape=(n, n),
    )
    _, labels = connected_components(adjacency, directed=False)
    return labels.astype(np.int64, copy=False)
