from dataclasses import dataclass


@dataclass
class ClusteringConfig:
    """
    Global clustering configuration.

    Keep parameters here (instead of command line arguments).
    """

    enabled: bool = False

    method: str = "scanline"

    # Parameters from ClusterStochastic
    lidar_alpha: float = 0.5
    lidar_beta: float = 0.01