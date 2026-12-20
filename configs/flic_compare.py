"""Unmodified FLIC comparison at matched 3D distance thresholds, no MCs."""
METHOD = "flic"
EXPERIMENT_NAME = "flic_control"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "distance_m": (0.3, 0.5, 0.8),
    "map_connections": (0,),
}
