"""Fixed 4D edge weight on the organized scan; not an original FLIC feature.

Every point assigned a label; sweep compares map connections 0 and 1
(the paper describes one stride-two map, but exact 1-map sampling is still an implementation detail).
"""
METHOD = "flic_weighted"
EXPERIMENT_NAME = "flic_weighted_tuning"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "distance_m": (0.25, 0.275, 0.3, 0.325, 0.35, 0.4, 0.45),
    "map_connections": (0, 1),
    "reflectivity_scale": (0.0003, 0.0007, 0.001, 0.002, 0.003),
}
