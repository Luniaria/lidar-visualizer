"""PIREN projection for the Open3D bird's-eye view.

PIREN coordinates are (North, East, Down). Display is (East, North, 0)."""
from __future__ import annotations

import numpy as np


def lidar_points_to_ne(xyz: np.ndarray, lidar_to_piren: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    transform = np.asarray(lidar_to_piren, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite LiDAR XYZ, shape (N, 3)")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9)):
        raise ValueError("Expected finite homogeneous lidar_to_piren (4, 4)")
    return xyz @ transform[:2, :3].T + transform[:2, 3]


def planar_xyz(xyz: np.ndarray, lidar_to_piren: np.ndarray) -> np.ndarray:
    ne = lidar_points_to_ne(xyz, lidar_to_piren)
    return np.column_stack((ne[:, 1], ne[:, 0], np.zeros(len(ne))))
