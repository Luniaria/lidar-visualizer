"""4D-weighted scan-FLIC adaptation (geometry + Ouster reflectivity).

No original FLIC or Vilariño paper uses this particular combination of
fixed weighted threshold and scan-image graph. Scale is sensor dependent.
"""
METHOD = 'flic_weighted'
EXPERIMENT_NAME = 'flic_weighted_example'
SCENARIOS = ('scenario_1',)
PARAMETERS = {'distance_m': (0.275,), 'map_connections': (0,), 'reflectivity_scale': (0.0003,)}
