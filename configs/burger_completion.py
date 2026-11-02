# Ablation: published Burger baseline with and without missing-return reconstruction.
METHOD = "burger"
EXPERIMENT_NAME = "burger_missing_return_ablation"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "bridge_missing": (False, True),
    "max_missing": (30,),
    "max_endpoint_distance": (1.3,),
}
