"""Poltak-style Euclidean clustering adapted to Ouster raw reflectivity."""
METHOD = "euclidean_reflectivity"
EXPERIMENT_NAME = "euclidean_reflectivity"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "distance_m": (0.3, 0.5, 0.8),
    "reflectivity_threshold": (75.0, 150.0, 300.0, 600.0),
}
