"""Read-only measurement helpers for selecting LiDAR returns in an Open3D view."""
from __future__ import annotations

import numpy as np

from .annotation_edit import pinhole_pixels


def pick_return(xyz_view, camera_parameters, cursor, radius_px=12.0) -> int | None:
    """Return the rendered point closest to the click (frontmost for ties).

    The indices refer to the same flattened displayed scan as PreparedScan.
    Points outside the view and points more than ``radius_px`` away are ignored.
    """
    xyz = np.asarray(xyz_view, dtype=np.float64)
    if not len(xyz):
        return None
    pixels, visible = pinhole_pixels(xyz, camera_parameters)
    cursor_xy = np.asarray(cursor, dtype=np.float64)
    if cursor_xy.shape != (2,) or not np.isfinite(cursor_xy).all():
        return None
    distances_sq = np.sum((pixels - cursor_xy) ** 2, axis=1)
    candidates = np.flatnonzero(visible & (distances_sq <= float(radius_px)**2))
    if not len(candidates):
        return None
    extrinsic = np.asarray(camera_parameters.extrinsic, dtype=np.float64)
    depths = xyz[candidates] @ extrinsic[2, :3] + extrinsic[2, 3]
    # Closest screen-space point first, then nearest positive depth on a tie.
    return int(candidates[np.lexsort((depths, distances_sq[candidates]))[0]])


def piren_z(xyz_lidar, lidar_to_piren) -> float:
    """Vertical PIREN coordinate in metres, including LiDAR pose and tilt."""
    t = np.asarray(lidar_to_piren, dtype=np.float64)
    xyz = np.asarray(xyz_lidar, dtype=np.float64)
    if t.shape != (4, 4) or xyz.shape != (3,):
        raise ValueError('Expected a 4x4 LiDAR-to-PIREN transform and XYZ coordinates')
    if not np.isfinite(t).all() or not np.isfinite(xyz).all():
        raise ValueError('Non-finite measurement coordinates or transform')
    return float(t[2, :3] @ xyz + t[2, 3])
