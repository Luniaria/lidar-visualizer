"""Euclidean connected components, with optional reflectivity-gated edges.

Poltak et al. (2026), Algorithm 1: KD-tree radius search and region growing.
Connected components are equivalent to the paper's breadth-first traversal.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .core import ClusterInput


def euclidean_cluster(data: ClusterInput, *, distance_m: float = 0.5,
                      reflectivity_threshold: float | None = None) -> np.ndarray:
    if not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError("distance_m must be finite and positive")
    if reflectivity_threshold is not None and (
        not np.isfinite(reflectivity_threshold) or reflectivity_threshold <= 0
    ):
        raise ValueError("reflectivity_threshold must be finite and positive")

    xyz = np.asarray(data.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D coordinates shaped (N, 3)")
    n = len(xyz)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    if reflectivity_threshold is not None:
        if data.reflectivity is None:
            raise ValueError("Reflectivity measurements are required")
        reflectivity = np.asarray(data.reflectivity, dtype=np.float64)
        if reflectivity.shape != (n,) or not np.isfinite(reflectivity).all():
            raise ValueError("Expected one finite reflectivity value per measurement")

    # Undirected radius graph; its connected components equal KD-tree BFS
    # region growing, including one-vertex clusters for isolated returns.
    pairs = cKDTree(xyz).query_pairs(distance_m, output_type="ndarray")
    if reflectivity_threshold is not None and len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        keep = np.abs(reflectivity[a] - reflectivity[b]) < reflectivity_threshold
        pairs = pairs[keep]
    if not len(pairs):
        return np.arange(n, dtype=np.int64)
    a, b = pairs[:, 0], pairs[:, 1]
    matrix = csr_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(n, n))
    _, labels = connected_components(matrix, directed=False)
    return labels.astype(np.int64, copy=False)


def euclidean_reflectivity_cluster(data: ClusterInput, *, distance_m: float = 0.5,
                                   reflectivity_threshold: float = 150.0) -> np.ndarray:
    return euclidean_cluster(data, distance_m=distance_m,
                             reflectivity_threshold=reflectivity_threshold)
