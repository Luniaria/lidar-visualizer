"""Vilariño's graph algorithm adapted to Ouster raw reflectivity.

The reflectivity scale is deliberately swept: Ouster reflectivity units are
not those of the paper's intensity. Graph construction remains 4D kNN.
"""
METHOD = "vilarino"
EXPERIMENT_NAME = "vilarino_reflectivity_knn"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "graph": ("knn4d",),
    "neighbors": (10,),
    "radiometric": ("reflectivity",),
    "radiometric_scale": (0.01, 0.03),
    "wx": (0.5,), "wy": (0.5,), "wz": (1.0,), "wr": (0.1,),
    "calibration": (5.0, 20.0, 100.0),
    "offset_model": ("size",),
    "interlaced_parts": (1, 4),
}
