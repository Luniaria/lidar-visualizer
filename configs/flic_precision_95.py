"""Conservative observed FLIC setting for high mean vessel precision.

Selected after inspection of 50 consecutive annotated frames (NOT verified
on independent recordings). Mean vessel B³ precision ~0.975, recall ~0.665;
worst single-frame day-cruiser B³ precision ~0.853. The 0.275 m threshold
is an experimental setting, not a guarantee of precision on other data.
"""
METHOD = 'flic'
EXPERIMENT_NAME = 'flic_precision_95'
SCENARIOS = ('scenario_1',)
PARAMETERS = {'distance_m': (0.275,), 'map_connections': (0,)}
