import colorsys

import numpy as np

from lidar_viewer.points import PreparedScan
from .core import make_cluster_input, run_cluster


def label_colors(labels):
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    distinct, indices = np.unique(labels, return_inverse=True)
    hues = np.mod(np.arange(len(distinct)) * 0.618033988749895, 1.0)
    palette = np.array([
        colorsys.hsv_to_rgb(float(h), 0.85, 0.95)
        for h in hues
    ])
    return palette[indices]


def clustering_scan(frame, method):
    data = make_cluster_input(frame)
    result = run_cluster(data, method)
    scan = PreparedScan(
        xyz=data.xyz,
        colors=label_colors(result.labels),
        row_indices=data.rows,
        column_indices=data.columns,
        source_index=frame.source_index,
        timestamp_ns=frame.timestamp_ns,
        color_mode="clusters",
        color_scale=None,
        environment_class=np.full(len(data.xyz), 2, dtype=np.uint8),
        visibility="non-land",
    )
    _, counts = np.unique(result.labels, return_counts=True)
    return scan, result, int(np.count_nonzero(counts == 1))
