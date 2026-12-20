import unittest
from pathlib import Path

import numpy as np

from clustering.burger import burger_cluster
from clustering.core import make_cluster_input, run_cluster
from clustering.experiments import configured_methods, load_config
from lidar_viewer.data import LidarFrame


def frame_from_ranges(ranges, selected=None, classes=None):
    height, width = ranges.shape
    col = np.arange(width)[None, :]
    row = np.arange(height)[:, None]
    azimuth = col * 2 * np.pi / width
    elevation = (row - height / 2) * 0.02
    direction = np.stack(np.broadcast_arrays(
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation)), axis=-1)
    selected = np.ones((height, width), bool) if selected is None else selected
    classes = np.full((height, width), 2, dtype=np.uint8) if classes is None else classes
    return LidarFrame(
        xyz=direction * ranges[..., None],
        ring=np.broadcast_to(row, (height, width)),
        valid_return=selected, range_keep=selected,
        timestamp_ns=0, source_index=0, lidar_to_piren=None,
        environment_class=classes, classified=True,
    )


class TestBurger(unittest.TestCase):
    def cluster(self, ranges, selected=None, classes=None, **params):
        data = make_cluster_input(frame_from_ranges(ranges, selected, classes))
        return burger_cluster(data, **params)

    def test_horizontal_smooth_surface(self):
        labels = self.cluster(np.full((1, 128), 2.0))
        self.assertEqual(np.unique(labels).size, 1)

    def test_vertical_smooth_surface(self):
        selected = np.zeros((4, 128), bool)
        selected[:, 17] = True
        labels = self.cluster(np.full((4, 128), 2.0), selected)
        self.assertEqual(np.unique(labels).size, 1)

    def test_depth_jump_prevents_horizontal_merging(self):
        selected = np.zeros((1, 128), bool)
        selected[0, 4:7] = True
        selected[0, 20:23] = True
        ranges = np.full((1, 128), 5.0)
        ranges[0, 20:23] = 30.0
        labels = self.cluster(ranges, selected)
        self.assertEqual(np.unique(labels).size, 2)

    def test_land_never_enters_clustering(self):
        classes = np.ones((1, 128), dtype=np.uint8)
        classes[0, [4, 5, 6, 7]] = [2, 2, 1, 2]
        data = make_cluster_input(frame_from_ranges(np.ones((1, 128)), classes=classes))
        result = run_cluster(data, burger_cluster)
        self.assertEqual(len(result.labels), 3)
        self.assertTrue(np.all(result.labels >= 0))

    def test_noise_and_empty(self):
        selected = np.zeros((2, 128), bool)
        selected[0, 11] = True
        self.assertEqual(self.cluster(np.ones((2, 128)), selected).tolist(), [0])
        self.assertEqual(len(self.cluster(np.ones((2, 128)), np.zeros_like(selected))), 0)

    def test_invalid_parameters(self):
        data = make_cluster_input(frame_from_ranges(np.ones((2, 128))))
        for kw in ({"tv": 0}, {"th": 1}, {"ka": -0.2}, {"kd": float("nan")}):
            with self.assertRaises(ValueError):
                burger_cluster(data, **kw)

    def test_threshold_effect(self):
        ranges = np.full((2, 128), 10.0)
        ranges[:, 20:35] = 12.0
        sizes = [len(np.unique(self.cluster(ranges, tv=tv, th=th)))
                 for tv, th in [(0.30, 0.25), (0.50, 0.45), (0.70, 0.65)]]
        self.assertEqual(sizes, sorted(sizes))

    def test_experiment_configs(self):
        root = Path(__file__).resolve().parents[1]
        for path in ("configs/burger.py", "configs/burger_distance.py"):
            config = load_config(root / path)
            methods = configured_methods(config)
            self.assertEqual(len(methods), 9)
            self.assertEqual(len({entry[0] for entry in methods}), 9)
            self.assertTrue(all(entry[1] == "burger" for entry in methods))
            data = make_cluster_input(frame_from_ranges(np.ones((1, 128))))
            self.assertEqual(len(run_cluster(data, methods[0][3]).labels), 128)
        first = configured_methods(load_config(root / "configs/burger.py"))[0]
        self.assertEqual(first[2], {"tv": 0.5, "th": 0.45})

    def test_repeatable(self):
        ranges = np.full((2, 128), 7.0)
        first = self.cluster(ranges)
        second = self.cluster(ranges)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
