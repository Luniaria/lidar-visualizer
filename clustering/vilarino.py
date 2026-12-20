"""Vilariño et al. (2017), graph-based LiDAR segmentation.

Published baseline: weighted 4-D (x,y,z,intensity) kNN graph, sorted
squared-Euclidean edges, Felzenszwalb--Huttenlocher component-dependent
merges (Sec. 2), optional paper's piecewise Eq. (3) and interlaced-graph
intersection (Sec. 4).

Explicit adaptations: Ouster reflectivity in place of intensity; exact
SciPy kNN rather than FLANN's approximate search; optional scan4 graph.
The calibration parameter K is in units of squared feature distance.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .core import ClusterInput
from .flic import _ordered_scan


def _checked_positive(value: float, name: str, *, zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'}")
    return float(value)


def weighted_edges(data: ClusterInput, *, graph: str = "knn4d", neighbors: int = 10,
                   radiometric: str = "intensity", radiometric_scale: float = 1.0,
                   wx: float = 0.5, wy: float = 0.5, wz: float = 1.0,
                   wr: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Produce unique undirected edges, and squared 4D feature distances.

    Weights: wx*dx² + wy*dy² + wz*dz² + wr*(scale*dR)².
    Neighbors in 'knn4d' are searched in that SAME scaled feature space.
    'scan4' connects only immediate occupied range-image neighbors.
    """
    xyz = np.asarray(data.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite xyz with shape (N, 3)")
    n = len(xyz)
    if radiometric not in ("intensity", "reflectivity", "none"):
        raise ValueError("radiometric must be intensity, reflectivity, or none")
    if graph not in ("knn4d", "scan4"):
        raise ValueError("graph must be knn4d or scan4")
    if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, (int, np.integer)) or neighbors < 1:
        raise ValueError("neighbors must be a positive integer")
    coeff = np.array([wx, wy, wz, wr], dtype=float)
    if not np.isfinite(coeff).all() or np.any(coeff < 0) or not np.any(coeff[:3] > 0):
        raise ValueError("Feature weights must be finite and nonnegative with some XYZ contribution")
    scale = _checked_positive(radiometric_scale, "radiometric_scale")
    if radiometric == "none":
        coeff[3] = 0.0
        scalar = np.zeros(n, dtype=float)
    else:
        array = getattr(data, radiometric)
        if array is None:
            raise ValueError(f"{radiometric} measurements are required")
        scalar = np.asarray(array, dtype=float)
        if scalar.shape != (n,) or not np.isfinite(scalar).all():
            raise ValueError(f"Expected one finite {radiometric} measurement per point")
    features = np.column_stack((xyz, scalar * scale)) * np.sqrt(coeff)[None, :]
    if n <= 1:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=float)

    if graph == "knn4d":
        # Exact search, unlike the paper's FLANN approximate nearest-neighbor
        # implementation. Drop self and symmetrize the per-point neighborhoods.
        k = min(neighbors + 1, n)
        tree = cKDTree(features)
        _, nearest = tree.query(features, k=k, workers=1)
        if nearest.ndim == 1:
            nearest = nearest[:, None]
        sources = np.repeat(np.arange(n, dtype=np.int32), nearest.shape[1])
        destinations = nearest.reshape(-1).astype(np.int32)
        valid = sources != destinations
        sources, destinations = sources[valid], destinations[valid]
    else:
        _, _, image = _ordered_scan(data)
        horizontal_a, horizontal_b = image[:, :-1].ravel(), image[:, 1:].ravel()
        vertical_a, vertical_b = image[:-1, :].ravel(), image[1:, :].ravel()
        sources = np.concatenate((horizontal_a, vertical_a))
        destinations = np.concatenate((horizontal_b, vertical_b))
        valid = (sources >= 0) & (destinations >= 0)
        sources, destinations = sources[valid], destinations[valid]

    pairs = np.column_stack((np.minimum(sources, destinations),
                              np.maximum(sources, destinations)))
    pairs = np.unique(pairs, axis=0)
    weight = np.einsum('ij,ij->i', features[pairs[:, 0]] - features[pairs[:, 1]],
                                  features[pairs[:, 0]] - features[pairs[:, 1]])
    return pairs.astype(np.int32), weight


def segment_weighted_graph(n: int, pairs: np.ndarray, weight: np.ndarray, *,
                           calibration: float = 100.0,
                           offset_model: str = "size",
                           xi: int = 20000,
                           interlaced_parts: int = 1) -> np.ndarray:
    """Sort edges and perform Eq. (1)+(2)/(3), optionally Sec.4 interlacing.

    size: Eq. (2), offset(C)=K/size(C).
    paper_piecewise: Eq. (3), K=calibration for edges below the mean
    weight, K=calibration/2 above; for components larger than xi,
    offset is divided by an additional factor 10. Exact xi equality is
    unspecified in the paper and assigned to the smaller size branch.

    Interlacing distributes SORTED edges to P independently segmented
    graphs round-robin, then intersects the P partitions.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    calibration = _checked_positive(calibration, "calibration", zero=True)
    if offset_model not in ("size", "paper_piecewise"):
        raise ValueError("offset_model must be size or paper_piecewise")
    if isinstance(xi, (bool, np.bool_)) or not isinstance(xi, (int, np.integer)) or xi < 1:
        raise ValueError("xi must be a positive integer")
    if isinstance(interlaced_parts, (bool, np.bool_)) or not isinstance(interlaced_parts, (int, np.integer)) or interlaced_parts < 1:
        raise ValueError("interlaced_parts must be a positive integer")
    pairs = np.asarray(pairs)
    weight = np.asarray(weight, dtype=np.float64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("pairs must be integer indices with shape (M, 2)")
    if weight.shape != (len(pairs),) or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("edge weights must be finite nonnegative numbers, one per edge")
    if len(pairs) and (pairs.min() < 0 or pairs.max() >= n):
        raise ValueError("edge endpoint outside vertex range")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if not len(pairs):
        return np.arange(n, dtype=np.int64)

    # Stable order for equal weights, specified for reproducibility (the paper
    # does not prescribe a tie-breaking rule).
    order = np.lexsort((pairs[:, 1], pairs[:, 0], weight))
    ep = pairs[order]
    ew = weight[order]
    mean_weight = float(ew.mean())

    def one_pass(sub_indices: np.ndarray) -> np.ndarray:
        parent = np.arange(n, dtype=np.int32)
        size = np.ones(n, dtype=np.int32)
        internal = np.zeros(n, dtype=np.float64)

        def find(v: int) -> int:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = int(parent[v])
            return v

        for edge_idx in sub_indices:
            a, b = ep[edge_idx]
            ra, rb = find(int(a)), find(int(b))
            if ra == rb:
                continue
            w = ew[edge_idx]
            k = calibration
            if offset_model == "paper_piecewise" and not (w < mean_weight):
                k /= 2.0
            offset_a = k / size[ra]
            offset_b = k / size[rb]
            if offset_model == "paper_piecewise":
                if size[ra] > xi:
                    offset_a /= 10.0
                if size[rb] > xi:
                    offset_b /= 10.0
            if not (w < min(internal[ra] + offset_a, internal[rb] + offset_b)):
                continue
            # Union-by-size; internal edge is the MAX edge of the MST
            # built by merges, not a mean/median of component weights.
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
            internal[ra] = max(internal[ra], internal[rb], w)

        roots = np.fromiter((find(i) for i in range(n)), dtype=np.int32, count=n)
        return np.unique(roots, return_inverse=True)[1].astype(np.int64)

    if interlaced_parts == 1:
        return one_pass(np.arange(len(ep)))
    partitions = np.column_stack([one_pass(np.arange(p, len(ep), interlaced_parts))
                                  for p in range(interlaced_parts)])
    # Partition intersection: same final label iff same group in EVERY pass.
    return np.unique(partitions, axis=0, return_inverse=True)[1].astype(np.int64)


def vilarino_cluster(data: ClusterInput, *, graph: str = "knn4d", neighbors: int = 10,
                     radiometric: str = "intensity", radiometric_scale: float = 1.0,
                     wx: float = 0.5, wy: float = 0.5, wz: float = 1.0,
                     wr: float = 0.1, calibration: float = 100.0,
                     offset_model: str = "size", xi: int = 20000,
                     interlaced_parts: int = 1) -> np.ndarray:
    edges, weights = weighted_edges(
        data, graph=graph, neighbors=neighbors, radiometric=radiometric,
        radiometric_scale=radiometric_scale, wx=wx, wy=wy, wz=wz, wr=wr)
    return segment_weighted_graph(len(data.xyz), edges, weights,
                                  calibration=calibration, offset_model=offset_model,
                                  xi=xi, interlaced_parts=interlaced_parts)
