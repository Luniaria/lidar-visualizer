"""Controlled scan-graph ablation D."""
METHOD = "scan_ablation"
EXPERIMENT_NAME = "scan_ablation_d"
SCENARIOS = ("scenario_1",)
PARAMETERS = {'variant': ('D',), 'distance_m': (0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6), 'reflectivity_threshold': (75.0, 150.0, 300.0, 600.0, 1000.0)}
