from pathlib import Path

DATA_DIR = Path("/home/emma/dev/Data_Processing_EOT/exports")

DATASETS = {
    "scenario_1": {
        "lidar": "2024-07-19-09-39-59/lidar.h5",
        "annotations": "2024-07-19-09-39-59/lidar.annotations.h5",
    },
}

RESULTS_DIR = Path("results")


def dataset_paths(scenario_id):
    if scenario_id not in DATASETS:
        raise ValueError(f"Unknown scenario: {scenario_id}")
    dataset = DATASETS[scenario_id]
    return DATA_DIR / dataset["lidar"], (
        DATA_DIR / dataset["annotations"] if dataset.get("annotations") is not None else None
    )
