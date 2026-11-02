"""Dual-decomposition mesh-graph clustering (Burger et al., ITSC 2018)."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .core import ClusterInput


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.einsum("...i,...i->...", a, b)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.divide(dot, norm, out=np.ones_like(dot), where=norm > 1e-12)
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _horizontal_edges(
    xyz: np.ndarray, pixels: np.ndarray, *, kc: float, kd: float, th: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = pixels.shape
    if width < 3:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    # Paper Algorithm 2: triplets advance by two columns.
    starts = np.arange(0, width, 2)
    columns = (starts[:, None] + np.arange(3)[None, :]) % width
    ids = pixels[:, columns]  # rows x triplets x 3
    valid = np.all(ids >= 0, axis=-1)
    if not np.any(valid):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    a, b, c = ids[valid].T
    p1, p2, p3 = xyz[a], xyz[b], xyz[c]
    d12 = np.linalg.norm(p2 - p1, axis=1)
    d23 = np.linalg.norm(p3 - p2, axis=1)
    distance = np.sqrt((d12 * d12 + d23 * d23) / 2.0)
    beta1 = _angle_deg(p1 - p2, p3 - p2)

    # Fig. 3 depicts beta2 at p1 and beta3 at p2 relative to the
    # corresponding laser rays. The paper does not specify algebraic
    # formulas for these two angles; the geometry here is explicit.
    beta2 = _angle_deg(-p1[:, :2], (p2 - p1)[:, :2])
    beta3 = _angle_deg(-p2[:, :2], (p3 - p2)[:, :2])

    angle_score = lambda beta: kd / (kd + np.abs(180.0 - beta))
    c1 = (kc / (kc + distance)) * angle_score(beta1) > th
    c2 = (kc / (kc + d12)) * angle_score(beta2) > th
    c3 = (kc / (kc + d23)) * angle_score(beta3) > th
    all_three = c1 | (c2 & c3)
    edge12 = all_three | (c2 & ~c3)
    edge23 = all_three | (~c2 & c3)
    # If beta1 fails and c2,c3 both fail, no edges are introduced.
    sources = np.concatenate((a[edge12], b[edge23])).astype(np.int32)
    targets = np.concatenate((b[edge12], c[edge23])).astype(np.int32)
    return sources, targets


def _vertical_edges(
    xyz: np.ndarray, pixels: np.ndarray, *, ka: float, kb: float, tv: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = pixels.shape
    if height < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    beam_rows = _beam_order(xyz, pixels)
    elevation = np.full(height, np.nan)
    for row in beam_rows:
        p = xyz[pixels[row, pixels[row] >= 0]]
        elevation[row] = np.median(np.arctan2(p[:, 2], np.linalg.norm(p[:, :2], axis=1)))

    src, dst = [], []
    for col in range(width):
        scan_ids = pixels[beam_rows, col]
        present = scan_ids >= 0
        ids = scan_ids[present]
        angles = elevation[beam_rows[present]]
        n = len(ids)
        if n < 2:
            continue

        grouped = np.zeros(n, dtype=bool)
        for i in range(n):
            if grouped[i]:
                continue
            centroid = xyz[ids[i]].astype(np.float64).copy()
            size = 1
            grouped[i] = True
            for j in range(i + 1, n):
                if grouped[j]:
                    continue
                point = xyz[ids[j]]
                distance_xy = np.linalg.norm(centroid[:2] - point[:2])
                height_difference = point[2] - centroid[2]
                height_loss = height_difference if height_difference > 0 else 100.0
                beam_angle = angles[j] - angles[i]
                k_height = kb + np.linalg.norm(centroid) * np.sin(beam_angle)
                score = (ka / (ka + distance_xy)) * (k_height / (k_height + height_loss))
                if score > tv:
                    src.append(int(ids[i]))
                    dst.append(int(ids[j]))
                    centroid = (centroid * size + point) / (size + 1)
                    size += 1
                    grouped[j] = True
    return np.asarray(src, dtype=np.int32), np.asarray(dst, dtype=np.int32)


def _beam_order(xyz: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    elevation = np.full(pixels.shape[0], np.nan)
    for row in range(len(elevation)):
        ids = pixels[row]
        ids = ids[ids >= 0]
        if len(ids):
            p = xyz[ids]
            elevation[row] = np.median(np.arctan2(p[:, 2], np.linalg.norm(p[:, :2], axis=1)))
    rows = np.flatnonzero(np.isfinite(elevation))
    return rows[np.argsort(elevation[rows], kind="stable")]


def _reconstruct_missing(
    xyz: np.ndarray,
    pixels: np.ndarray,
    missing_return: np.ndarray,
    *,
    max_missing: int,
    max_endpoint_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Insert virtual vertices only between real endpoints across no-return cells."""
    height, width = pixels.shape
    original = pixels.copy()
    added_xyz = []

    def add_gap(a: int, b: int, locations: list[tuple[int, int]]) -> None:
        if not 0 < len(locations) < max_missing:
            return
        if not all(original[r, c] == -1 and missing_return[r, c] for r, c in locations):
            return
        p0, p1 = xyz[a], xyz[b]
        if np.linalg.norm(p1 - p0) >= max_endpoint_distance:
            return
        r0, r1 = np.linalg.norm(p0), np.linalg.norm(p1)
        if r0 <= 1e-9 or r1 <= 1e-9:
            return
        u0, u1 = p0 / r0, p1 / r1
        for k, (r, c) in enumerate(locations, 1):
            if pixels[r, c] >= 0:
                continue
            fraction = k / (len(locations) + 1)
            direction = (1 - fraction) * u0 + fraction * u1
            norm = np.linalg.norm(direction)
            if norm <= 1e-12:
                continue
            direction /= norm
            distance = (1 - fraction) * r0 + fraction * r1
            pixels[r, c] = len(xyz) + len(added_xyz)
            added_xyz.append(direction * distance)

    # Same-beam missing returns, including the azimuth wraparound.
    for r in range(height):
        columns = np.flatnonzero(original[r] >= 0)
        if len(columns) < 2:
            continue
        for start, end in zip(columns, np.r_[columns[1:], columns[0] + width]):
            gap = int(end - start - 1)
            if 0 < gap < max_missing:
                locations = [(r, int(c % width)) for c in range(start + 1, end)]
                add_gap(int(original[r, start]), int(original[r, end % width]), locations)

    # Consecutive elevation-order rows with genuine missing returns.
    beam_rows = _beam_order(xyz, original)
    for c in range(width):
        present = np.flatnonzero(original[beam_rows, c] >= 0)
        for lo, hi in zip(present[:-1], present[1:]):
            if 0 < hi - lo - 1 < max_missing:
                locations = [(int(r), c) for r in beam_rows[lo + 1:hi]]
                add_gap(int(original[beam_rows[lo], c]),
                        int(original[beam_rows[hi], c]), locations)

    if not added_xyz:
        return xyz, pixels
    return np.vstack((xyz, np.array(added_xyz, dtype=np.float64))), pixels


def burger_cluster(
    data: ClusterInput, *,
    ka: float = 0.89, kb: float = 1.3, kc: float = 1.6, kd: float = 30.0,
    tv: float = 0.5, th: float = 0.45,
    bridge_missing: bool = False, max_missing: int = 30,
    max_endpoint_distance: float = 1.3,
) -> np.ndarray:
    """Merge vertical and horizontal scan-line partitions via graph connectivity."""
    params = (ka, kb, kc, kd, tv, th)
    if not all(np.isfinite(params)) or any(p <= 0 for p in params[:4]):
        raise ValueError("ka, kb, kc, kd must be finite and positive")
    if not 0 < tv < 1 or not 0 < th < 1:
        raise ValueError("tv and th must lie strictly between zero and one")
    if isinstance(max_missing, (bool, np.bool_)) or not isinstance(max_missing, (int, np.integer)) or max_missing < 1:
        raise ValueError("max_missing must be a positive integer")
    if not np.isfinite(max_endpoint_distance) or max_endpoint_distance <= 0:
        raise ValueError("max_endpoint_distance must be finite and positive")
    if not isinstance(bridge_missing, (bool, np.bool_)):
        raise ValueError("bridge_missing must be boolean")

    xyz = np.asarray(data.xyz, dtype=np.float64)
    n = len(xyz)
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite xyz with shape (N, 3)")
    if n == 0:
        return np.empty(0, dtype=np.int64)

    height, width = data.scan_shape
    if len(data.rows) != n or len(data.columns) != n:
        raise ValueError("Scan indices must match the number of points")
    if (np.any(data.rows < 0) or np.any(data.rows >= height)
            or np.any(data.columns < 0) or np.any(data.columns >= width)):
        raise ValueError("Scan indices are out of bounds")
    pixels = np.full((height, width), -1, dtype=np.int32)
    pixels[data.rows, data.columns] = np.arange(n, dtype=np.int32)
    if np.count_nonzero(pixels >= 0) != n:
        raise ValueError("Scan pixels must be unique")

    if bridge_missing:
        if data.missing_return is None or data.missing_return.shape != (height, width):
            raise ValueError("Missing-return mask with scan shape required for reconstruction")
        xyz, pixels = _reconstruct_missing(
            xyz, pixels, np.asarray(data.missing_return, dtype=bool),
            max_missing=max_missing, max_endpoint_distance=max_endpoint_distance,
        )

    vs, vt = _vertical_edges(xyz, pixels, ka=ka, kb=kb, tv=tv)
    hs, ht = _horizontal_edges(xyz, pixels, kc=kc, kd=kd, th=th)
    sources = np.concatenate((vs, hs))
    targets = np.concatenate((vt, ht))
    graph = coo_matrix(
        (np.ones(len(sources), dtype=np.uint8), (sources, targets)),
        shape=(len(xyz), len(xyz)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    _, original_labels = np.unique(labels[:n], return_inverse=True)
    return original_labels.astype(np.int64, copy=False)
