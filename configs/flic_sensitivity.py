"""FLIC: focused distance versus map-connection trade-off."""
METHOD = "flic"
EXPERIMENT_NAME = "flic_sensitivity"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "distance_m": (0.4, 0.6, 0.8),
    "map_connections": (0, 1, 6),
}
