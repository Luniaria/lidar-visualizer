"""FLIC: distance sweep without additional Map Connections."""
METHOD = "flic"
EXPERIMENT_NAME = "flic_direct"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "distance_m": (0.8, 0.3, 0.4, 0.5, 0.6, 1.0),
    "map_connections": (0,),
}
