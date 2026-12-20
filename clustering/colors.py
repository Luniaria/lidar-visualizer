import numpy as np


def cluster_colors(n_points: int, clusters):
    """Assign a reproducible random colour to each cluster."""
    colors = np.zeros((n_points, 3), dtype=np.float64)
    rng = np.random.default_rng(0)

    for cluster in clusters:
        colors[cluster] = rng.random(3)

    return colors
