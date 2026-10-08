from .scanline import scanline_cluster
from .colors import cluster_colors


def get_colors(
    xyz,
    config,
):
    """
    Returns cluster colours if clustering
    is enabled, otherwise None.
    """

    if not config.enabled:
        return None


    if config.method == "scanline":

        clusters = scanline_cluster(
            xyz,
            alpha=config.lidar_alpha,
            beta=config.lidar_beta,
        )


    else:

        raise ValueError(
            f"Unknown clustering method: {config.method}"
        )


    return cluster_colors(
        len(xyz),
        clusters,
    )