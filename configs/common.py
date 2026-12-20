import os
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

DATASETS = {
    "scenario_1": {
        "lidar": "lidar.h5",
        "annotations": "lidar.annotations.h5",
    },
}


def dataset_paths(scenario_id):
    if scenario_id not in DATASETS:
        raise ValueError(f"Unknown scenario: {scenario_id}")
    if scenario_id == "scenario_1" and os.getenv("LIDAR_H5") and os.getenv("LIDAR_ANNOTATIONS_H5"):
        return Path(os.environ["LIDAR_H5"]), Path(os.environ["LIDAR_ANNOTATIONS_H5"])
    dataset = DATASETS[scenario_id]
    return DATA_DIR / dataset["lidar"], (
        DATA_DIR / dataset["annotations"] if dataset.get("annotations") is not None else None
    )
