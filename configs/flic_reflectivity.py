"""FLIC with the same reflectivity edge criterion as Poltak's Euclidean variant."""
METHOD = "flic_reflectivity"
EXPERIMENT_NAME = "flic_reflectivity"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "distance_m": (0.3, 0.5, 0.8),
    "map_connections": (0,),
    "reflectivity_threshold": (75.0, 150.0, 300.0, 600.0),
}
