"""Fast LiDAR Image Clustering (Hasecke et al., 2020).

The six- and fourteen-map sampling patterns approximate the published layouts.
The reflectivity criteria are adaptations for this study.
"""

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .core import ClusterInput


SECOND_NEIGHBOUR = ((2, 2, 0, 0),)
SIX_MAPS = tuple((2, 2, r, c) for r in range(2) for c in range(2)) + (
    (4, 4, 0, 0), (4, 4, 2, 2),
)
FOURTEEN_MAPS = SIX_MAPS + tuple((4, 4, r, c) for r, c in (
    (0, 2), (2, 0), (1, 1), (1, 3), (3, 1), (3, 3), (0, 1), (2, 3),
))
MAPS = {0: (), 1: SECOND_NEIGHBOUR, 6: SIX_MAPS, 14: FOURTEEN_MAPS}


def _ordered_scan(data: ClusterInput):
    """Index selected points by increasing beam elevation, then scan column."""
    xyz = np.asarray(data.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    h, w = data.scan_shape
    rows = np.asarray(data.rows, dtype=int)
    cols = np.asarray(data.columns, dtype=int)
    n = len(xyz)
    if rows.shape != (n,) or cols.shape != (n,):
        raise ValueError("Scan indices must match the selected points")
    if np.any((rows < 0) | (rows >= h) | (cols < 0) | (cols >= w)):
        raise ValueError("Scan indices out of bounds")
    radii = np.linalg.norm(xyz, axis=1)
    if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError("Non-land measurements must have finite positive sensor ranges")

    # Organized Ouster channel IDs need not be ordered by elevation. Infer
    # the order from the actual rays, not the arbitrary channel indices.
    elevation = np.arcsin(np.clip(xyz[:, 2] / radii, -1, 1))
    mean = np.full(h, np.nan)
    if data.row_elevation is not None:
        if np.shape(data.row_elevation) != (h,):
            raise ValueError("row_elevation must contain one value per channel")
        mean[:] = data.row_elevation
    else:
        for row in np.unique(rows):
            mean[row] = np.median(elevation[rows == row])
    # A missing whole channel cannot have its elevation inferred; retain its
    # original relative position. It contains no selected measurements.
    sort_value = np.where(np.isfinite(mean), mean, np.inf)
    rank = np.empty(h, dtype=int)
    rank[np.argsort(sort_value, kind="stable")] = np.arange(h)
    image = np.full((h, w), -1, dtype=np.int32)
    image[rank[rows], cols] = np.arange(n, dtype=np.int32)
    if np.count_nonzero(image >= 0) != n:
        raise ValueError("Repeated pixel indices in the organized LiDAR scan")
    return xyz, radii, image


def _near(a: np.ndarray, b: np.ndarray, xyz: np.ndarray,
          radii: np.ndarray, distance_sq: float,
          reflectivity: np.ndarray | None = None,
          reflectivity_threshold: float | None = None,
          reflectivity_scale: float | None = None) -> np.ndarray:
    """Squared XYZ distance, optionally plus scaled radiometric distance squared."""
    valid = (a >= 0) & (b >= 0)
    if not valid.any():
        return valid
    aa, bb = a[valid], b[valid]
    cosine = np.einsum("ij,ij->i", xyz[aa], xyz[bb]) / (radii[aa] * radii[bb])
    cosine = np.clip(cosine, -1.0, 1.0)
    distances_sq = np.maximum(0.0, radii[aa]**2 + radii[bb]**2
                               - 2.0 * radii[aa] * radii[bb] * cosine)
    if reflectivity_scale is not None:
        distances_sq = distances_sq + (reflectivity_scale * (reflectivity[aa] - reflectivity[bb])) ** 2
    keep = distances_sq < distance_sq
    if reflectivity_threshold is not None:
        keep &= np.abs(reflectivity[aa] - reflectivity[bb]) < reflectivity_threshold
    valid[valid] = keep
    return valid


def _sparse_map_edges(image, xyz, radii, distance_sq, specification, reflectivity=None,
                      reflectivity_threshold=None, reflectivity_scale=None):
    step_r, step_c, phase_r, phase_c = specification
    sub = image[phase_r::step_r, phase_c::step_c]
    a = np.concatenate((sub[:, :-1].reshape(-1), sub[:-1, :].reshape(-1)))
    b = np.concatenate((sub[:, 1:].reshape(-1), sub[1:, :].reshape(-1)))
    keep = _near(a, b, xyz, radii, distance_sq, reflectivity,
                 reflectivity_threshold, reflectivity_scale)
    return a[keep], b[keep]


def flic_cluster(data: ClusterInput, *, distance_m: float = 0.8,
                 map_connections: int = 0,
                 reflectivity_threshold: float | None = None,
                 reflectivity_scale: float | None = None) -> np.ndarray:
    """Four-connected range-image clustering plus optional sparse map passes.

    All existing non-land points keep a label. The paper's 100-point object
    filtering is intentionally omitted for sparse maritime targets.
    """
    if not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError("distance_m must be finite and positive")
    if isinstance(map_connections, (bool, np.bool_)) or map_connections not in MAPS:
        raise ValueError("map_connections must be one of 0, 1, 6, or 14")
    if reflectivity_threshold is not None and (
        not np.isfinite(reflectivity_threshold) or reflectivity_threshold <= 0
    ):
        raise ValueError("reflectivity_threshold must be finite and positive")

    if reflectivity_scale is not None and (not np.isfinite(reflectivity_scale) or reflectivity_scale < 0):
        raise ValueError("reflectivity_scale must be finite and nonnegative")
    xyz, radii, image = _ordered_scan(data)
    n = len(xyz)
    reflectivity = None
    if reflectivity_threshold is not None or reflectivity_scale is not None:
        if data.reflectivity is None:
            raise ValueError("Reflectivity measurements are required")
        reflectivity = np.asarray(data.reflectivity, dtype=np.float64)
        if reflectivity.shape != (n,) or not np.isfinite(reflectivity).all():
            raise ValueError("Expected one finite reflectivity value per measurement")
    if not n:
        return np.empty(0, dtype=np.int64)
    h, w = image.shape
    threshold_sq = distance_m * distance_m

    # Figure 4: interleave the occupied pixels with binary connection pixels.
    # scipy.ndimage.label uses the same 4-connected CCL as the paper.
    lattice = np.zeros((2*h - 1, 2*w - 1), dtype=bool)
    lattice[::2, ::2] = image >= 0
    horizontal = _near(image[:, :-1].reshape(-1), image[:, 1:].reshape(-1),
                       xyz, radii, threshold_sq,
                       reflectivity, reflectivity_threshold, reflectivity_scale).reshape(h, w-1)
    vertical = _near(image[:-1, :].reshape(-1), image[1:, :].reshape(-1),
                     xyz, radii, threshold_sq,
                     reflectivity, reflectivity_threshold, reflectivity_scale).reshape(h-1, w)
    lattice[::2, 1::2] = horizontal
    lattice[1::2, ::2] = vertical
    structure = ndimage.generate_binary_structure(2, 1)
    base_labels, n_components = ndimage.label(lattice, structure=structure)
    point_labels = base_labels[::2, ::2][image >= 0]
    # ``image >= 0`` iterates by scan pixel, not original point order.
    result = np.empty(n, dtype=np.int64)
    result[image[image >= 0]] = point_labels
    if map_connections == 0 or n_components <= 1:
        return result - 1

    # Sparse maps merge original components only. No new measurements are
    # generated, and skipped cells do not become graph vertices.
    links_a, links_b = [], []
    for spec in MAPS[map_connections]:
        a, b = _sparse_map_edges(image, xyz, radii, threshold_sq, spec,
                                 reflectivity, reflectivity_threshold, reflectivity_scale)
        if not len(a):
            continue
        la, lb = result[a] - 1, result[b] - 1
        distinct = la != lb
        if np.any(distinct):
            links_a.append(la[distinct])
            links_b.append(lb[distinct])
    if not links_a:
        return result - 1
    a, b = np.concatenate(links_a), np.concatenate(links_b)
    adjacency = csr_matrix((np.ones(len(a), dtype=np.uint8), (a, b)),
                           shape=(n_components, n_components))
    _, merged = connected_components(adjacency, directed=False)
    return merged[result - 1].astype(np.int64, copy=False)


def flic_reflectivity_cluster(data: ClusterInput, *, distance_m: float = 0.8,
                              map_connections: int = 0,
                              reflectivity_threshold: float = 150.0) -> np.ndarray:
    return flic_cluster(data, distance_m=distance_m,
                        map_connections=map_connections,
                        reflectivity_threshold=reflectivity_threshold)


def flic_weighted_cluster(data: ClusterInput, *, distance_m: float = 0.3,
                          map_connections: int = 0,
                          reflectivity_scale: float = 0.001) -> np.ndarray:
    """Scan-structured, fixed threshold in scaled XYZ–reflectivity feature space.

    Edge accepted iff ||p_i-p_j||² + (scale * (R_i-R_j))² < distance_m².
    """
    return flic_cluster(data, distance_m=distance_m, map_connections=map_connections,
                        reflectivity_scale=reflectivity_scale)
