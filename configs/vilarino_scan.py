"""EXPERIMENTAL scan-structured adaptation: not the paper's graph topology.

Uses immediate 4-connected range-image neighbors sorted by beam elevation;
weights and component merging still follow the Vilariño/FH model.
"""
METHOD = "vilarino"
EXPERIMENT_NAME = "vilarino_reflectivity_scan4"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "graph": ("scan4",),
    "neighbors": (10,),  # unused in scan4
    "radiometric": ("reflectivity",),
    "radiometric_scale": (0.01, 0.03),
    "wx": (0.5,), "wy": (0.5,), "wz": (1.0,), "wr": (0.1,),
    "calibration": (5.0, 20.0, 100.0),
    "offset_model": ("size",),
    "interlaced_parts": (1, 4),
}
