"""Vilariño (2017) Eq. (2) on exact weighted-4D kNN, Ouster intensity.

Preserves the paper's XYZ/intensity weights and calibration, with an exact
KD-tree instead of FLANN's approximate kNN. These are NOT the paper's 2017
numerical results; this is a new maritime-data application.
"""
METHOD = "vilarino"
EXPERIMENT_NAME = "vilarino_paper_intensity"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "graph": ("knn4d",),
    "neighbors": (10, 20),
    "radiometric": ("intensity",),
    "radiometric_scale": (1.0,),
    "wx": (0.5,), "wy": (0.5,), "wz": (1.0,), "wr": (0.1,),
    "calibration": (100.0,),
    "offset_model": ("size",),
    "interlaced_parts": (1, 4),
}
