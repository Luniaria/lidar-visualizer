"""Geometric-only FLIC high-precision tuning near 0.3 m."""
METHOD = "flic"
EXPERIMENT_NAME = "flic_high_precision_tuning"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "distance_m": (0.25, 0.275, 0.3, 0.325, 0.35, 0.4, 0.45),
    "map_connections": (0, 1),
}
