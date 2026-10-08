import numpy as np


def scanline_cluster(
    xyz: np.ndarray,
    alpha: float = 0.1,
    beta: float = 0.01,
):
    """
    Range/azimuth scanline clustering.

    Parameters
    ----------
    xyz:
        Nx3 LiDAR points

    alpha:
        Maximum allowed range jump

    beta:
        Maximum allowed angular jump


    Returns
    -------
    list[np.ndarray]
        Indices into xyz for each cluster
    """

    if len(xyz) == 0:
        return []

    if len(xyz) == 1:
        return [np.array([0])]


    x = xyz[:, 0]
    y = xyz[:, 1]


    r = np.sqrt(
        x*x + y*y
    )

    theta = np.arctan2(
        y,
        x,
    )


    sorted_indices = np.argsort(theta)


    r_sorted = r[sorted_indices]
    theta_sorted = theta[sorted_indices]


    clusters = []

    current_cluster = [0]


    for i in range(len(r_sorted)-1):

        range_distance = abs(
            r_sorted[i+1] -
            r_sorted[i]
        )


        angle_delta = abs(
            theta_sorted[i+1] -
            theta_sorted[i]
        )

        angle_distance = min(
            angle_delta,
            2*np.pi-angle_delta,
        )


        if (
            range_distance <= alpha
            and angle_distance <= beta
        ):
            current_cluster.append(i+1)

        else:
            clusters.append(
                np.asarray(current_cluster)
            )

            current_cluster = [
                i+1
            ]


    clusters.append(
        np.asarray(current_cluster)
    )


    # map back to original xyz indexing
    return [
        sorted_indices[c]
        for c in clusters
    ]