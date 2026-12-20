"""Vilariño et al. (2017) Sec. 3 Eq. (3) calibration + Sec. 4 interlacing.

Original reported parameters, applied to OUR non-land Ouster intensity data:
wx=.5, wy=.5, wz=1, wI=.1; k=10/20; K=100 for below-mean edges,
K=50 for at/above-mean edges; xi=20,000; P=1/4.
"""
METHOD = "vilarino"
EXPERIMENT_NAME = "vilarino_paper_piecewise_intensity"
SCENARIOS = ("scenario_1",)
PARAMETERS = {
    "graph": ("knn4d",),
    "neighbors": (10, 20),
    "radiometric": ("intensity",),
    "radiometric_scale": (1.0,),
    "wx": (0.5,), "wy": (0.5,), "wz": (1.0,), "wr": (0.1,),
    "calibration": (100.0,),
    "offset_model": ("paper_piecewise",),
    "xi": (20000,),
    "interlaced_parts": (1, 4),
}
