"""Controlled 4-connected scan-graph ablation (A/B/C/D).

Every variant uses *exactly* the same undirected immediate-neighbor edge set,
formed from the original non-land Ouster scan. No map connections, bridging,
interlacing, min-size removal, or annotation-informed graph construction.

A: geometry-only, Felzenszwalb-Huttenlocher/Vilarino component merge.
B: XYZ + Ouster reflectivity edge weights, same component merge.
C: geometry-only, hard Euclidean threshold (FLIC 0-map principle).
D: hard Euclidean AND reflectivity-difference thresholds.

This is a controlled adaptation, NOT the 4D-kNN graph in Vilarino et al.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .core import ClusterInput
from .vilarino import weighted_edges, segment_weighted_graph


def scan_graph_edges(data: ClusterInput) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected scan4 edges and squared XYZ distances, metres²."""
    # The edge set is independent of radiometry, criterion, calibration and K.
    return weighted_edges(data, graph='scan4', radiometric='none',
                          wx=1.0, wy=1.0, wz=1.0, wr=0.0)


def scan_ablation_cluster(data: ClusterInput, *, variant: str,
                          calibration: float = 0.5,
                          reflectivity_scale: float = 0.003,
                          distance_m: float = 0.8,
                          reflectivity_threshold: float = 150.0) -> np.ndarray:
    """A/B/C/D on an identical scan-structured graph.

    For B: weight = ||XYZ_i-XYZ_j||² + (reflectivity_scale*(R_i-R_j))²,
    with K/calibration in squared-feature units; A uses XYZ² weights.
    For C/D: strict distance < distance_m and strict |Delta R| < threshold.

    All included points, even isolated ones, receive a nonnegative label.
    """
    if variant not in ('A', 'B', 'C', 'D'):
        raise ValueError('variant must be A, B, C, or D')
    pairs, distance_sq = scan_graph_edges(data)
    n = len(data.xyz)
    if variant in ('B', 'D'):
        if data.reflectivity is None:
            raise ValueError('reflectivity is required for variants B and D')
        reflectivity = np.asarray(data.reflectivity, dtype=np.float64)
        if reflectivity.shape != (n,) or not np.isfinite(reflectivity).all():
            raise ValueError('reflectivity must be finite and one value per included point')
        delta_r = np.abs(reflectivity[pairs[:, 0]] - reflectivity[pairs[:, 1]])
    else:
        delta_r = None

    if variant in ('A', 'B'):
        if not np.isfinite(calibration) or calibration < 0:
            raise ValueError('calibration must be finite and nonnegative')
        if variant == 'B':
            if not np.isfinite(reflectivity_scale) or reflectivity_scale < 0:
                raise ValueError('reflectivity_scale must be finite and nonnegative')
            weights = distance_sq + np.square(reflectivity_scale * delta_r)
        else:
            weights = distance_sq
        return segment_weighted_graph(n, pairs, weights, calibration=calibration,
                                      offset_model='size', interlaced_parts=1)

    if not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError('distance_m must be finite and positive')
    accepted = distance_sq < distance_m ** 2
    if variant == 'D':
        if not np.isfinite(reflectivity_threshold) or reflectivity_threshold <= 0:
            raise ValueError('reflectivity_threshold must be finite and positive')
        accepted &= delta_r < reflectivity_threshold
    edges = pairs[accepted]
    if not len(edges):
        return np.arange(n, dtype=np.int64)
    # Unweighted connected components (same mathematical operation as 0-MC FLIC).
    adj = coo_matrix((np.ones(len(edges), dtype=np.uint8),
                      (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    return connected_components(adj, directed=False, return_labels=True)[1].astype(np.int64)
