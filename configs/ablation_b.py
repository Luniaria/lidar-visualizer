"""Controlled scan-graph ablation B."""
METHOD = "scan_ablation"
EXPERIMENT_NAME = "scan_ablation_b"
SCENARIOS = ("scenario_1",)
PARAMETERS = {'variant': ('B',), 'calibration': (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0), 'reflectivity_scale': (0.0003, 0.001, 0.003, 0.01)}
