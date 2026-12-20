import importlib.util
import json
from collections import defaultdict
from functools import partial
from itertools import product
from pathlib import Path

from .dbscan import dbscan_cluster
from .bogoslavskyi import bogoslavskyi_cluster
from .burger import burger_cluster
from .flic import flic_cluster, flic_reflectivity_cluster, flic_weighted_cluster
from .euclidean import euclidean_cluster, euclidean_reflectivity_cluster
from .vilarino import vilarino_cluster
from .scan_ablation import scan_ablation_cluster


METHODS = {"dbscan": dbscan_cluster, "bogoslavskyi": bogoslavskyi_cluster, "burger": burger_cluster, "flic": flic_cluster, "euclidean": euclidean_cluster,
           "euclidean_reflectivity": euclidean_reflectivity_cluster,
           "flic_reflectivity": flic_reflectivity_cluster,
           "flic_weighted": flic_weighted_cluster,
           "vilarino": vilarino_cluster,
           "scan_ablation": scan_ablation_cluster}


def load_config(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("clustering_experiment_config", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load clustering configuration: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("METHOD", "EXPERIMENT_NAME", "SCENARIOS", "PARAMETERS"):
        if not hasattr(module, name):
            raise ValueError(f"Missing {name} in {path}")
    if module.METHOD not in METHODS:
        raise ValueError(f"Unknown clustering method: {module.METHOD}")
    if not isinstance(module.SCENARIOS, (list, tuple)) or not module.SCENARIOS:
        raise ValueError("SCENARIOS must contain at least one scenario")
    if len(module.SCENARIOS) != len(set(module.SCENARIOS)):
        raise ValueError("Duplicate scenarios in SCENARIOS")
    if not isinstance(module.PARAMETERS, dict):
        raise ValueError("PARAMETERS must be a dictionary")
    return module


def configured_methods(config):
    keys = tuple(config.PARAMETERS)
    counts = defaultdict(int)
    seen = set()
    methods = []
    for values in product(*(config.PARAMETERS[key] for key in keys)):
        params = dict(zip(keys, values))
        signature = json.dumps([config.METHOD, params], sort_keys=True)
        if signature in seen:
            raise ValueError(f"Duplicate clustering configuration: {signature}")
        seen.add(signature)
        if config.METHOD == "bogoslavskyi":
            prefix = f"bogoslavskyi_theta{params['theta_deg']:g}"
        elif config.METHOD in ("flic", "flic_reflectivity", "flic_weighted"):
            prefix = f"{config.METHOD}_d{params['distance_m']:g}_mc{params['map_connections']}"
        elif config.METHOD in ("euclidean", "euclidean_reflectivity"):
            prefix = f"{config.METHOD}_d{params['distance_m']:g}"
        elif config.METHOD == "scan_ablation":
            prefix = (f"scan_{params['variant']}"
                      + (f"_K{params['calibration']:g}" if params['variant'] in ('A','B') else f"_d{params['distance_m']:g}")
                      + (f"_s{params['reflectivity_scale']:g}" if params['variant'] == 'B' else '')
                      + (f"_r{params['reflectivity_threshold']:g}" if params['variant'] == 'D' else ''))
        elif config.METHOD == "vilarino":
            prefix = (f"vilarino_{params.get('graph', 'knn4d')}"
                      f"_k{params.get('neighbors', 10)}"
                      f"_{params.get('radiometric', 'intensity')}"
                      f"_s{params.get('radiometric_scale', 1):g}"
                      f"_K{params.get('calibration', 100):g}"
                      f"_P{params.get('interlaced_parts', 1)}"
                      f"_{params.get('offset_model', 'size')}")
        elif config.METHOD == "burger":
            prefix = f"burger_v{params.get('tv', 0.5):g}_h{params.get('th', 0.45):g}"
            if "bridge_missing" in params:
                prefix += "_bridge" if params["bridge_missing"] else "_plain"
            if params.get("bridge_missing"):
                prefix += f"_g{params.get('max_missing', 30)}_d{params.get('max_endpoint_distance', 1.3):g}"
            for name in ("ka", "kc"):
                if name in params:
                    prefix += f"_{name}{params[name]:g}"
        else:
            prefix = f"{config.METHOD}_{params.get('dimensions', 'default')}"
        if "reflectivity_scale" in params and config.METHOD == "flic_weighted":
            prefix += f"_s{params['reflectivity_scale']:g}"
        if "reflectivity_threshold" in params and config.METHOD != "scan_ablation":
            prefix += f"_r{params['reflectivity_threshold']:g}"
        prefix = prefix.replace(".", "p")
        counts[prefix] += 1
        config_id = f"{prefix}_{counts[prefix]:02d}"
        methods.append((config_id, config.METHOD, params,
                        partial(METHODS[config.METHOD], **params)))
    if not methods:
        raise ValueError("No clustering configurations specified")
    return methods
