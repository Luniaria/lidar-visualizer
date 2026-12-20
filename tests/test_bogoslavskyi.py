import unittest
from functools import partial
from pathlib import Path

import numpy as np

from clustering.bogoslavskyi import bogoslavskyi_cluster
from clustering.core import make_cluster_input, run_cluster
from clustering.experiments import configured_methods, load_config
from lidar_viewer.data import LidarFrame


def frame_from_ranges(ranges, mask=None, classes=None):
    height, width = ranges.shape
    columns = np.arange(width)[None, :]
    rows = np.arange(height)[:, None]
    azimuth = columns * (2 * np.pi / width)
    elevation = rows * 0.01
    directions = np.stack(np.broadcast_arrays(
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ), axis=-1)
    xyz = directions * ranges[..., None]
    present = np.ones((height, width), dtype=bool) if mask is None else mask
    env = np.full((height, width), 2, dtype=np.uint8) if classes is None else classes
    return LidarFrame(
        xyz=xyz, ring=np.broadcast_to(rows, (height, width)),
        valid_return=present, range_keep=present,
        timestamp_ns=0, source_index=0, lidar_to_piren=None,
        environment_class=env, classified=True,
    )


class TestBogoslavskyi(unittest.TestCase):
    def cluster(self, ranges, mask=None, classes=None, theta=10):
        return bogoslavskyi_cluster(make_cluster_input(frame_from_ranges(ranges, mask, classes)),
                                    theta_deg=theta)

    def test_constant_range_is_one_component(self):
        labels = self.cluster(np.full((3, 16), 8.0))
        self.assertEqual(len(labels), 48)
        self.assertEqual(np.unique(labels).size, 1)

    def test_large_depth_discontinuity(self):
        mask = np.zeros((1, 16), bool)
        mask[0, 2:4] = True
        labels = self.cluster(np.array([[8 if c == 2 else 30 for c in range(16)]], float), mask)
        self.assertEqual(np.unique(labels).size, 2)

    def test_holes_are_not_bridged(self):
        mask = np.zeros((1, 16), bool)
        mask[0, [1, 3]] = True
        self.assertEqual(np.unique(self.cluster(np.full((1, 16), 8.0), mask)).size, 2)

    def test_non_land_exclusion_does_not_reconnect(self):
        classes = np.full((1, 16), 1, dtype=np.uint8)
        classes[0, [2, 3, 4]] = [2, 1, 2]
        self.assertEqual(np.unique(self.cluster(np.full((1, 16), 8.0), classes=classes)).size, 2)

    def test_azimuth_seam_is_connected(self):
        mask = np.zeros((1, 16), bool)
        mask[0, [0, 15]] = True
        self.assertEqual(np.unique(self.cluster(np.full((1, 16), 8.0), mask)).size, 1)

    def test_singleton_and_empty(self):
        mask = np.zeros((2, 16), bool)
        mask[0, 7] = True
        self.assertEqual(self.cluster(np.ones((2, 16)), mask).tolist(), [0])
        self.assertEqual(len(self.cluster(np.ones((2, 16)), np.zeros_like(mask))), 0)

    def test_threshold_monotonicity(self):
        ranges = np.full((2, 16), 10.0)
        ranges[0, :8] = 8.0
        counts = [np.unique(self.cluster(ranges, theta=t)).size for t in (5, 10, 25, 45)]
        self.assertEqual(counts, sorted(counts))

    def test_bad_threshold_rejected(self):
        data = make_cluster_input(frame_from_ranges(np.ones((1, 16))))
        for invalid in (-1, 0, 90, 100, float("nan")):
            with self.assertRaises(ValueError):
                bogoslavskyi_cluster(data, theta_deg=invalid)

    def test_config_and_run_cluster(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/bogoslavskyi.py')
        methods = configured_methods(config)
        self.assertEqual(len(methods), len(config.PARAMETERS['theta_deg']))
        self.assertEqual(methods[0][2]['theta_deg'], 10)
        self.assertTrue(all('theta' in item[0] for item in methods))
        self.assertEqual(len({method[0] for method in methods}), len(methods))
        data = make_cluster_input(frame_from_ranges(np.ones((2, 16))))
        for _, name, params, method in methods:
            self.assertEqual(name, 'bogoslavskyi')
            self.assertEqual(set(params), {'theta_deg'})
            self.assertEqual(run_cluster(data, method).cluster_count, 1)


if __name__ == '__main__':
    unittest.main()
