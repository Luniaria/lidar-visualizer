# Ouster geometry sensitivity at the paper's decision thresholds.
METHOD = "burger"
EXPERIMENT_NAME = "burger_distance_sensitivity"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "tv": (0.50,),
    "th": (0.45,),
    "ka": (0.65, 0.89, 1.20),
    "kc": (1.20, 1.60, 2.00),
}
