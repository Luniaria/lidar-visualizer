METHOD = "dbscan"
EXPERIMENT_NAME = "dbscan_baseline"
SCENARIOS = ("scenario_1",)

PARAMETERS = {
    "dimensions": ("xy", "xyz"),
    "eps": (0.25, 0.4, 0.6),
    "min_samples": (3, 5),
}
