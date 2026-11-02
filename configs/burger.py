# Burger et al. (ITSC 2018): dual-decomposition mesh-graph clustering.
METHOD = "burger"
EXPERIMENT_NAME = "burger_baseline"
SCENARIOS = ("scenario_1",)

# Paper baseline: ka=0.89, kb=1.3, kc=1.6, kd=30, tv=0.50, th=0.45.
# Vary only the vertical and horizontal decision thresholds initially.
PARAMETERS = {
    "tv": (0.50, 0.40, 0.60),
    "th": (0.45, 0.35, 0.55),
}
