"""FLIC: map-connection ablation at the paper's 0.8 m threshold."""
METHOD = "flic"
EXPERIMENT_NAME = "flic_map_connections"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "distance_m": (0.8,),
    "map_connections": (0, 1, 6, 14),
}
