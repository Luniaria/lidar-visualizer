import argparse
import csv
import json
from datetime import datetime, timezone

import h5py
import numpy as np

from clustering.core import make_cluster_input, run_cluster
from clustering.experiments import configured_methods, load_config
from clustering.metrics import vessel_metrics, vessel_cluster_composition
from configs import common
from lidar_viewer.evaluation import confirmed_frames


FRAME_FIELDS = (
    "scenario_id", "source_index", "timestamp_ns", "config_id", "n_points", "n_clusters",
    "n_singletons", "b3_precision", "b3_recall", "runtime_ms",
)
CLUSTER_FIELDS = (
    "scenario_id", "source_index", "config_id", "vessel_id", "cluster_id",
    "n_cluster_points", "n_scored_points", "n_vessel_points", "n_background_points",
    "n_other_vessel_points", "n_ambiguous_points", "vessel_purity",
)
VESSEL_FIELDS = (
    "scenario_id", "source_index", "config_id", "vessel_id", "n_vessel_points",
    "n_clusters", "b3_precision", "b3_recall",
)


def annotation_info(lidar_h5, annotations_h5):
    with h5py.File(lidar_h5, "r") as lidar, h5py.File(annotations_h5, "r") as ann:
        sequence = str(lidar["metadata"].attrs["source_sequence"])
        if str(ann.attrs["source_sequence"]) != sequence:
            raise ValueError(f"LiDAR and annotations have different source sequences: {lidar_h5}")
        names = json.loads(ann.attrs["vessel_ids_json"])
        if not names:
            raise ValueError(f"No vessel IDs in {annotations_h5}")
        vessel_ids = tuple(sorted(int(key) for key in names))
        if any(vessel_id <= 0 for vessel_id in vessel_ids):
            raise ValueError("Vessel IDs must be positive integers")
        return sequence, vessel_ids, names


def csv_number(value):
    return "" if np.isnan(value) else value


def main(config_path=None):
    if config_path is None:
        parser = argparse.ArgumentParser(description="Benchmark LiDAR clustering")
        parser.add_argument("config", help="Clustering config, e.g. configs/dbscan.py")
        config_path = parser.parse_args().config
    config = load_config(config_path)
    methods = configured_methods(config)
    output = common.RESULTS_DIR / config.EXPERIMENT_NAME
    if output.exists():
        raise FileExistsError(f"Experiment directory already exists: {output}. Change EXPERIMENT_NAME.")

    scenarios = {}
    for scenario_id in config.SCENARIOS:
        lidar_h5, annotations_h5 = common.dataset_paths(scenario_id)
        if annotations_h5 is None:
            raise ValueError(f"Scenario {scenario_id} needs annotations for benchmarking")
        sequence, vessel_ids, names = annotation_info(lidar_h5, annotations_h5)
        scenarios[scenario_id] = {
            "lidar_h5": lidar_h5,
            "annotations_h5": annotations_h5,
            "source_sequence": sequence,
            "vessel_ids": vessel_ids,
            "vessels": names,
            "frames_evaluated": 0,
        }

    output.mkdir(parents=True)
    with (output / "frame_metrics.csv").open("w", newline="") as frame_file, \
         (output / "vessel_metrics.csv").open("w", newline="") as vessel_file, \
         (output / "cluster_contamination.csv").open("w", newline="") as cluster_file:
        cluster_writer = csv.DictWriter(cluster_file, fieldnames=CLUSTER_FIELDS)
        cluster_writer.writeheader()
        frames = csv.DictWriter(frame_file, fieldnames=FRAME_FIELDS)
        vessels = csv.DictWriter(vessel_file, fieldnames=VESSEL_FIELDS)
        frames.writeheader()
        vessels.writeheader()

        for scenario_id, info in scenarios.items():
            for gt in confirmed_frames(info["lidar_h5"], info["annotations_h5"]):
                data = make_cluster_input(gt.frame)
                annotations = gt.labels[data.rows, data.columns]
                info["frames_evaluated"] += 1
                for config_id, _, _, method in methods:
                    result = run_cluster(data, method)
                    _, sizes = np.unique(result.labels, return_counts=True)
                    scores = vessel_metrics(result.labels, annotations, info["vessel_ids"])
                    frames.writerow({
                        "scenario_id": scenario_id,
                        "source_index": gt.source_index,
                        "timestamp_ns": gt.timestamp_ns,
                        "config_id": config_id,
                        "n_points": len(data.xyz),
                        "n_clusters": result.cluster_count,
                        "n_singletons": int(np.count_nonzero(sizes == 1)),
                        "b3_precision": csv_number(scores["vessel_b3_precision"]),
                        "b3_recall": csv_number(scores["vessel_b3_recall"]),
                        "runtime_ms": result.runtime_s * 1000,
                    })
                    for composition in vessel_cluster_composition(
                        result.labels, annotations, info["vessel_ids"]
                    ):
                        cluster_writer.writerow({
                            "scenario_id": scenario_id,
                            "source_index": gt.source_index,
                            "config_id": config_id,
                            **composition,
                        })
                    for vessel_id in info["vessel_ids"]:
                        vessels.writerow({
                            "scenario_id": scenario_id,
                            "source_index": gt.source_index,
                            "config_id": config_id,
                            "vessel_id": vessel_id,
                            "n_vessel_points": int(np.count_nonzero(annotations == vessel_id)),
                            "n_clusters": scores[f"clusters_vessel_{vessel_id}"],
                            "b3_precision": csv_number(scores[f"b3_precision_vessel_{vessel_id}"]),
                            "b3_recall": csv_number(scores[f"b3_recall_vessel_{vessel_id}"]),
                        })

    total_frames = sum(info["frames_evaluated"] for info in scenarios.values())
    metadata = {
        "experiment": config.EXPERIMENT_NAME,
        "config_file": str(config_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios": {
            scenario_id: {
                "lidar_h5": str(info["lidar_h5"]),
                "annotations_h5": str(info["annotations_h5"]),
                "source_sequence": info["source_sequence"],
                "vessels": info["vessels"],
                "frames_evaluated": info["frames_evaluated"],
            }
            for scenario_id, info in scenarios.items()
        },
        "frames_evaluated": total_frames,
        "runs": total_frames * len(methods),
        "non_land_selection": "valid_return & range_keep & finite(xyz) & (environment_class == 2)",
        "measurement_retention": "All selected non-land points assigned a cluster; isolated/noise points are retained",
        "annotation_handling": "-2 excluded from metrics but retained in clustering input",
        "cluster_contamination": "vessel-associated cluster compositions; ambiguous points excluded from purity denominator",
        "b3_precision": "mean over annotated vessel points per vessel; frame value is macro-mean over vessels present",
        "b3_recall": "mean per-vessel point of same-vessel members in its cluster divided by total vessel points; frame value is macro-mean over vessels present",
        "missing_vessel_scores": "blank when no evaluable points from that vessel",
        "runtime_ms": "one clustering invocation per frame/configuration, excluding input loading and evaluation",
        "configurations": {
            config_id: {"method": name, "parameters": params}
            for config_id, name, params, _ in methods
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {total_frames * len(methods)} runs from {total_frames} confirmed frames "
          f"across {len(scenarios)} scenarios to {output}")


if __name__ == "__main__":
    main()
