# Explore gap length and endpoint distance with reconstruction enabled.
METHOD = "burger"
EXPERIMENT_NAME = "burger_missing_return_sensitivity"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "bridge_missing": (True,),
    "max_missing": (3, 10, 30),
    "max_endpoint_distance": (0.7, 1.3, 2.0),
}
