import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib
import sys

import h5py
from dataclasses import replace
from functools import partial

import numpy as np

from clustering.core import make_cluster_input, run_cluster
from clustering.dbscan import dbscan_cluster
from clustering.metrics import vessel_metrics, vessel_cluster_composition
from lidar_viewer.data import LidarFrame
from lidar_viewer.viewer import run_viewer
from lidar_viewer.evaluation import GroundTruthFrame
from scripts import benchmark
from configs import common
from clustering.experiments import configured_methods, load_config
from clustering.preview import clustering_scan, label_colors


class TestClustering(unittest.TestCase):
    def setUp(self):
        xyz = np.array([[
            [1, 1, 0], [1, 1, 2], [1, 1, 0], [3, 3, 0],
            [4, 4, 0], [5, 5, 0], [np.nan, 0, 0], [6, 6, 0],
        ]], dtype=float)
        env = np.array([[2, 2, 1, 0, 2, 2, 2, 2]], dtype=np.uint8)
        valid = np.ones((1, 8), dtype=bool)
        valid[0, 5] = False
        range_keep = np.ones((1, 8), dtype=bool)
        range_keep[0, 4] = False
        reflectivity = np.arange(8, dtype=float)[None, :]
        self.frame = LidarFrame(xyz, np.zeros((1, 8), dtype=int), valid,
                                range_keep, 123, 518, None,
                                intensity=reflectivity + 10, reflectivity=reflectivity,
                                environment_class=env, classified=True)

    def test_only_non_land_reaches_algorithm(self):
        data = make_cluster_input(self.frame)
        np.testing.assert_array_equal(data.columns, [0, 1, 7])
        np.testing.assert_array_equal(data.rows, [0, 0, 0])
        np.testing.assert_array_equal(data.reflectivity, [0, 1, 7])
        np.testing.assert_array_equal(data.intensity, [10, 11, 17])
        self.assertEqual(data.scan_shape, (1, 8))
        self.assertFalse(data.xyz.flags.writeable)
        self.assertFalse(data.rows.flags.writeable)
        self.assertFalse(data.reflectivity.flags.writeable)
        received = []

        def method(points):
            received.extend(points.xyz[:, 2].tolist())
            return np.arange(len(points.xyz))

        result = run_cluster(data, method)
        self.assertEqual(received, [0, 2, 0])
        self.assertEqual(result.cluster_count, 3)
        self.assertEqual(len(result.labels), 3)

    def test_xy_xyz_vertical_separation(self):
        data = make_cluster_input(self.frame)
        xy = run_cluster(data, partial(dbscan_cluster, dimensions="xy", eps=0.2, min_samples=2))
        xyz = run_cluster(data, partial(dbscan_cluster, dimensions="xyz", eps=0.2, min_samples=2))
        self.assertEqual(xy.labels[0], xy.labels[1])
        self.assertNotEqual(xyz.labels[0], xyz.labels[1])
        self.assertEqual(len(np.unique(xyz.labels)), 3)

    def test_missing_classification_rejected(self):
        with self.assertRaises(ValueError):
            make_cluster_input(replace(self.frame, classified=False))
        with self.assertRaises(ValueError):
            make_cluster_input(replace(self.frame, environment_class=None))

    def test_empty_frame(self):
        frame = replace(self.frame, environment_class=np.zeros((1, 8), dtype=np.uint8))
        data = make_cluster_input(frame)
        for dimensions in ("xy", "xyz"):
            result = run_cluster(data, partial(dbscan_cluster, dimensions=dimensions))
            self.assertEqual(result.cluster_count, 0)
            self.assertEqual(result.labels.size, 0)

    def test_rejects_dropped_measurements(self):
        data = make_cluster_input(self.frame)
        with self.assertRaises(ValueError):
            run_cluster(data, lambda points: np.zeros(len(points.xyz) - 1, dtype=int))
        with self.assertRaises(ValueError):
            run_cluster(data, lambda points: np.full(len(points.xyz), -1, dtype=int))

    def test_vessel_precision_and_fragmentation(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 2])
        truth = np.array([1, 0, 1, -2, 2, 2, 0])
        scores = vessel_metrics(labels, truth)
        self.assertAlmostEqual(scores["b3_precision_vessel_1"], (0.5 + 1) / 2)
        self.assertAlmostEqual(scores["b3_precision_vessel_2"], 2 / 3)
        self.assertAlmostEqual(scores["vessel_b3_precision"], ((0.5 + 1) / 2 + 2 / 3) / 2)
        self.assertAlmostEqual(scores["b3_recall_vessel_1"], 0.5)
        self.assertAlmostEqual(scores["b3_recall_vessel_2"], 1.0)
        self.assertAlmostEqual(scores["vessel_b3_recall"], 0.75)
        self.assertEqual(scores["clusters_vessel_1"], 2)
        self.assertEqual(scores["clusters_vessel_2"], 1)

    def test_cluster_composition_excludes_ambiguous(self):
        labels = np.array([4, 4, 4, 4, 4, 9, 9])
        truth = np.array([1, 1, 0, 2, -2, 2, 0])
        rows = vessel_cluster_composition(labels, truth, (1, 2))
        cruiser = next(r for r in rows if r["vessel_id"] == 1)
        self.assertEqual(cruiser["cluster_id"], 4)
        self.assertEqual(cruiser["n_cluster_points"], 5)
        self.assertEqual(cruiser["n_scored_points"], 4)
        self.assertEqual(cruiser["n_ambiguous_points"], 1)
        self.assertEqual(cruiser["n_background_points"], 1)
        self.assertEqual(cruiser["n_other_vessel_points"], 1)
        self.assertAlmostEqual(cruiser["vessel_purity"], 0.5)
        self.assertEqual(len(rows), 3)

    def test_recall_cluster_size_weighting(self):
        labels = np.array([0] * 9 + [1])
        truth = np.ones(10, dtype=int)
        scores = vessel_metrics(labels, truth, (1,))
        self.assertAlmostEqual(scores["b3_precision_vessel_1"], 1.0)
        self.assertAlmostEqual(scores["b3_recall_vessel_1"], 0.82)
        self.assertEqual(scores["clusters_vessel_1"], 2)

    def test_configurations(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/dbscan.py")
        configurations = configured_methods(config)
        expected = (len(config.PARAMETERS["dimensions"])
                    * len(config.PARAMETERS["eps"])
                    * len(config.PARAMETERS["min_samples"]))
        self.assertEqual(len(configurations), expected)
        self.assertEqual(len({item[0] for item in configurations}), expected)
        for _, name, params, method in configurations:
            self.assertEqual(name, "dbscan")
            self.assertEqual(set(params), {"dimensions", "eps", "min_samples"})
            self.assertEqual(len(run_cluster(make_cluster_input(self.frame), method).labels), 3)

    def test_preview_only_non_land_and_distinct_colors(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/dbscan.py")
        scan, result, singletons = clustering_scan(
            self.frame, partial(dbscan_cluster, dimensions="xyz", eps=0.2, min_samples=2)
        )
        np.testing.assert_array_equal(scan.column_indices, [0, 1, 7])
        np.testing.assert_array_equal(scan.row_indices, [0, 0, 0])
        np.testing.assert_array_equal(scan.environment_class, [2, 2, 2])
        self.assertEqual(scan.color_mode, "clusters")
        self.assertEqual(scan.visibility, "non-land")
        self.assertEqual(scan.colors.shape, (3, 3))
        self.assertEqual(singletons, 3)
        self.assertEqual(result.cluster_count, 3)
        self.assertEqual(len(np.unique(scan.colors, axis=0)), 3)
        np.testing.assert_array_equal(label_colors([0, 0, 1]), label_colors([0, 0, 1]))
        np.testing.assert_array_equal(label_colors([0, 0, 1])[0],
                                      label_colors([0, 0, 1])[1])

    def test_viewer_switches_cluster_display_without_open3d(self):
        class Sequence:
            available_color_modes = ("ring",)

            def __init__(self, frame):
                self.frame = frame

            def __len__(self):
                return 1

            def __getitem__(self, index):
                return self.frame

        scans = []
        actions = iter(("c", "c", "quit"))
        run_viewer(
            Sequence(self.frame), show_lidar=False,
            on_frame=lambda _, scan: scans.append(scan),
            poll_action=lambda: next(actions),
            camera_is_open=lambda: True,
            cluster_variants=[(
                "dbscan_xyz_01", "dbscan", {"dimensions": "xyz", "eps": 0.2, "min_samples": 2},
                partial(dbscan_cluster, dimensions="xyz", eps=0.2, min_samples=2),
            )],
        )
        self.assertEqual([scan.color_mode for scan in scans], ["clusters", "ring", "clusters"])
        self.assertEqual([scan.column_indices.tolist() for scan in scans if scan.color_mode == "clusters"],
                         [[0, 1, 7], [0, 1, 7]])

    def test_viewer_cycles_configurations_on_same_frame(self):
        class Sequence:
            available_color_modes = ("ring",)

            def __len__(self):
                return 1

            def __getitem__(self, index):
                self.assert_index(index)
                return self.frame

            def __init__(self, frame):
                self.frame = frame
                self.indices = []

            def assert_index(self, index):
                self.indices.append(index)

        calls = []

        def cluster_a(data):
            calls.append("a")
            return np.arange(len(data.xyz))

        def cluster_b(data):
            calls.append("b")
            return np.zeros(len(data.xyz), dtype=int)

        sequence = Sequence(self.frame)
        scans = []
        actions = iter(("next_config", "c", "prev_config", "next_config", "quit"))
        run_viewer(
            sequence, show_lidar=False,
            on_frame=lambda index, scan: scans.append((index, scan)),
            poll_action=lambda: next(actions),
            camera_is_open=lambda: True,
            cluster_variants=[
                ("a_01", "a", {}, cluster_a),
                ("b_01", "b", {}, cluster_b),
            ],
        )
        self.assertEqual(calls, ["a", "b", "a", "b"])
        self.assertEqual([index for index, _ in scans], [0, 0, 0, 0, 0])
        self.assertEqual([scan.color_mode for _, scan in scans],
                         ["clusters", "clusters", "ring", "clusters", "clusters"])
        self.assertEqual(len(np.unique(scans[0][1].colors, axis=0)), 3)
        self.assertEqual(len(np.unique(scans[1][1].colors, axis=0)), 1)
        self.assertEqual(sequence.indices, [0, 0, 0, 0, 0])
        for _, scan in scans:
            if scan.color_mode == "clusters":
                np.testing.assert_array_equal(scan.column_indices, [0, 1, 7])

    def test_empty_or_duplicate_configurations_rejected(self):
        empty = type("Cfg", (), {"METHOD": "dbscan", "PARAMETERS": {"eps": ()}})
        with self.assertRaisesRegex(ValueError, "No clustering configurations"):
            configured_methods(empty)
        duplicate = type("Cfg", (), {"METHOD": "dbscan", "PARAMETERS": {"eps": (0.4, 0.4)}})
        with self.assertRaisesRegex(ValueError, "Duplicate clustering configuration"):
            configured_methods(duplicate)

    def test_visualizer_cli_loads_all_configurations(self):
        runner = importlib.import_module("run")
        argv = ["run.py", "lidar.h5", "--clustering-config", "configs/dbscan.py"]
        with patch.object(sys, "argv", argv), \
             patch.object(runner, "OrganizedLidarSequence") as loader, \
             patch.object(runner, "run_viewer") as viewer:
            runner.main()
        self.assertEqual(viewer.call_args.kwargs["start_frame"], 0)
        variants = viewer.call_args.kwargs["cluster_variants"]
        self.assertEqual(len(variants), 12)
        self.assertEqual(variants[0][0], "dbscan_xy_01")
        self.assertEqual(variants[-1][0], "dbscan_xyz_06")

    def test_visualizer_cli_selects_annotated_frame(self):
        runner = importlib.import_module("run")
        argv = ["run.py", "lidar.h5", "--annotations", "annotations.h5",
                "--annotated-frame", "0", "--clustering-config", "configs/dbscan.py"]
        ground_truth = GroundTruthFrame(7, self.frame, np.zeros((1, 8)),
                                       np.ones((1, 8), dtype=bool))
        with patch.object(sys, "argv", argv), \
             patch.object(runner, "OrganizedLidarSequence"), \
             patch.object(runner, "run_viewer") as viewer, \
             patch("lidar_viewer.evaluation.confirmed_frames", return_value=iter([ground_truth])):
            runner.main()
        self.assertEqual(viewer.call_args.kwargs["start_frame"], 7)

    def test_benchmark_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lidar_path = root / "lidar.h5"
            annotation_path = root / "annotations.h5"
            with h5py.File(lidar_path, "w") as lidar:
                lidar.create_group("metadata").attrs["source_sequence"] = "sequence-a"
            with h5py.File(annotation_path, "w") as ann:
                ann.attrs["source_sequence"] = "sequence-a"
                ann.attrs["vessel_ids_json"] = json.dumps({"1": "day cruiser", "2": "kayak"})
            truth = np.array([[1, 0, -1, -1, -1, -1, -1, 0]])
            frame = GroundTruthFrame(0, self.frame, truth, np.ones((1, 8), dtype=bool))
            params = {"dimensions": "xy", "eps": 0.4, "min_samples": 2}
            test_config = type("Cfg", (), {
                "METHOD": "dbscan", "EXPERIMENT_NAME": "test_run",
                "SCENARIOS": ("scenario_1",),
                "PARAMETERS": {key: (value,) for key, value in params.items()},
            })

            with patch.dict(common.DATASETS, {"scenario_1": {"lidar": lidar_path, "annotations": annotation_path}}, clear=True), \
                 patch.object(common, "RESULTS_DIR", root / "results"), \
                 patch.object(benchmark, "load_config", return_value=test_config), \
                 patch.object(benchmark, "confirmed_frames", return_value=[frame]):
                benchmark.main("configs/dbscan.py")
                with self.assertRaises(FileExistsError):
                    benchmark.main("configs/dbscan.py")

            output = root / "results" / "test_run"
            with (output / "frame_metrics.csv").open(newline="") as file:
                frames = list(csv.DictReader(file))
            with (output / "vessel_metrics.csv").open(newline="") as file:
                vessels = list(csv.DictReader(file))
            metadata = json.loads((output / "metadata.json").read_text())
            with (output / "cluster_contamination.csv").open(newline="") as file:
                clusters = list(csv.DictReader(file))
            self.assertEqual(len(clusters), 1)
            self.assertEqual(clusters[0]["n_vessel_points"], "1")
            self.assertEqual(clusters[0]["n_background_points"], "1")
            self.assertAlmostEqual(float(clusters[0]["vessel_purity"]), 0.5)
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(vessels), 2)
            self.assertEqual(frames[0]["scenario_id"], "scenario_1")
            self.assertEqual(frames[0]["n_points"], "3")
            self.assertEqual(frames[0]["source_index"], "518")
            self.assertEqual(frames[0]["config_id"], "dbscan_xy_01")
            self.assertAlmostEqual(float(frames[0]["b3_precision"]), 0.5)
            self.assertAlmostEqual(float(frames[0]["b3_recall"]), 1.0)
            self.assertEqual(vessels[0]["scenario_id"], "scenario_1")
            self.assertEqual(vessels[0]["n_vessel_points"], "1")
            self.assertEqual(vessels[1]["n_vessel_points"], "0")
            self.assertEqual(vessels[1]["b3_precision"], "")
            self.assertEqual(vessels[1]["b3_recall"], "")
            self.assertEqual(metadata["scenarios"]["scenario_1"]["source_sequence"], "sequence-a")
            self.assertEqual(metadata["configurations"]["dbscan_xy_01"]["parameters"], params)

    def test_benchmark_multiple_scenarios_same_source_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            datasets = {}
            for name, sequence, ids in (
                ("first", "sequence-a", {"1": "day cruiser", "2": "kayak"}),
                ("second", "sequence-b", {"3": "ferry"}),
            ):
                lidar_path = root / f"{name}.h5"
                annotation_path = root / f"{name}.annotations.h5"
                with h5py.File(lidar_path, "w") as lidar:
                    lidar.create_group("metadata").attrs["source_sequence"] = sequence
                with h5py.File(annotation_path, "w") as ann:
                    ann.attrs["source_sequence"] = sequence
                    ann.attrs["vessel_ids_json"] = json.dumps(ids)
                datasets[name] = {"lidar": lidar_path, "annotations": annotation_path}

            labels = {
                "first": np.array([[1, 0, -1, -1, -1, -1, -1, 0]]),
                "second": np.array([[3, 0, -1, -1, -1, -1, -1, 0]]),
            }
            cfg = type("Cfg", (), {
                "METHOD": "dbscan", "EXPERIMENT_NAME": "two_scenarios",
                "SCENARIOS": ("first", "second"),
                "PARAMETERS": {"dimensions": ("xy",), "eps": (0.4,), "min_samples": (2,)},
            })

            def frames_for_scenario(lidar, annotations):
                name = Path(lidar).stem
                return [GroundTruthFrame(0, self.frame, labels[name], np.ones((1, 8), dtype=bool))]

            with patch.dict(common.DATASETS, datasets, clear=True), \
                 patch.object(common, "RESULTS_DIR", root / "results"), \
                 patch.object(benchmark, "load_config", return_value=cfg), \
                 patch.object(benchmark, "confirmed_frames", side_effect=frames_for_scenario):
                benchmark.main("configs/dbscan.py")

            output = root / "results" / "two_scenarios"
            with (output / "frame_metrics.csv").open(newline="") as file:
                frames = list(csv.DictReader(file))
            with (output / "vessel_metrics.csv").open(newline="") as file:
                vessels = list(csv.DictReader(file))
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(len(frames), 2)
            self.assertEqual({row["scenario_id"] for row in frames}, {"first", "second"})
            self.assertEqual([row["source_index"] for row in frames], ["518", "518"])
            self.assertEqual(len(vessels), 3)
            self.assertEqual({(row["scenario_id"], row["vessel_id"]) for row in vessels},
                             {("first", "1"), ("first", "2"), ("second", "3")})
            self.assertEqual(metadata["frames_evaluated"], 2)
            self.assertEqual(metadata["runs"], 2)
            self.assertEqual(metadata["scenarios"]["second"]["vessels"], {"3": "ferry"})

    def test_shared_dataset_directory(self):
        datasets = {
            "first": {"lidar": "first.h5", "annotations": "first.annotations.h5"},
            "second": {"lidar": "second.h5", "annotations": "second.annotations.h5"},
        }
        with patch.dict(common.DATASETS, datasets, clear=True), \
             patch.object(common, "DATA_DIR", Path("recordings")):
            self.assertEqual(common.dataset_paths("first"),
                             (Path("recordings/first.h5"), Path("recordings/first.annotations.h5")))
            self.assertEqual(common.dataset_paths("second"),
                             (Path("recordings/second.h5"), Path("recordings/second.annotations.h5")))

    def test_visualizer_cli_scenario_selection(self):
        runner = importlib.import_module("run")
        scenario = {"second": {"lidar": Path("second.h5"),
                               "annotations": Path("second.annotations.h5")}}
        argv = ["run.py", "--scenario", "second", "--clustering-config", "configs/dbscan.py"]
        with patch.dict(common.DATASETS, scenario, clear=True), \
             patch.object(common, "DATA_DIR", Path(".")), \
             patch.object(sys, "argv", argv), \
             patch.object(runner, "OrganizedLidarSequence") as loader, \
             patch.object(runner, "run_viewer") as viewer:
            runner.main()
        loader.assert_called_once_with(Path("second.h5"))
        self.assertEqual(viewer.call_args.kwargs["annotations_path"],
                         Path("second.annotations.h5"))
        self.assertEqual(len(viewer.call_args.kwargs["cluster_variants"]), 12)

    def test_undefined_scenario_rejected(self):
        runner = importlib.import_module("run")
        with patch.object(sys, "argv", ["run.py", "--scenario", "missing"]), \
             self.assertRaises(SystemExit):
            runner.main()
        cfg = type("Cfg", (), {
            "METHOD": "dbscan", "EXPERIMENT_NAME": "bad", "SCENARIOS": ("missing",),
            "PARAMETERS": {"eps": (0.4,)},
        })
        with patch.object(benchmark, "load_config", return_value=cfg), \
             self.assertRaisesRegex(ValueError, "Unknown scenario"):
            benchmark.main("configs/dbscan.py")

    def test_unannotated_measurements_rejected(self):
        with self.assertRaises(ValueError):
            vessel_metrics(np.array([0]), np.array([-1]))


if __name__ == "__main__":
    unittest.main()
