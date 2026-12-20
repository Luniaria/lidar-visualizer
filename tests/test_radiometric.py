import unittest
from pathlib import Path

import numpy as np

from clustering.core import ClusterInput, make_cluster_input, run_cluster
from clustering.euclidean import euclidean_cluster, euclidean_reflectivity_cluster
from clustering.experiments import load_config, configured_methods
from clustering.flic import flic_cluster, flic_reflectivity_cluster
from lidar_viewer.data import LidarFrame


def simple_input(xyz, reflectivity=None):
    xyz = np.asarray(xyz, dtype=float)
    n = len(xyz)
    return ClusterInput(xyz=xyz, rows=np.zeros(n, dtype=int),
                        columns=np.arange(n), scan_shape=(1, n),
                        intensity=None, reflectivity=None if reflectivity is None
                        else np.asarray(reflectivity, dtype=np.uint16))


def same_partition(a, b):
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


class TestEuclideanReflectivity(unittest.TestCase):
    def test_chain_and_radiometric_break(self):
        data = simple_input([[0, 0, 0], [.2, 0, 0], [.4, 0, 0]], [100, 110, 600])
        plain = euclidean_cluster(data, distance_m=.25)
        gated = euclidean_reflectivity_cluster(data, distance_m=.25, reflectivity_threshold=20)
        self.assertEqual(len(set(plain)), 1)
        self.assertEqual(len(set(gated)), 2)
        self.assertEqual(gated[0], gated[1])
        self.assertNotEqual(gated[1], gated[2])

    def test_reflectivity_uint16_does_not_wrap(self):
        data = simple_input([[0, 0, 0], [.1, 0, 0]], [100, 65530])
        labels = euclidean_reflectivity_cluster(data, distance_m=.3, reflectivity_threshold=200)
        self.assertEqual(len(set(labels)), 2)

    def test_3d_distance(self):
        data = simple_input([[0, 0, 0], [0, 0, .8]], [0, 0])
        self.assertEqual(len(set(euclidean_cluster(data, distance_m=.5))), 2)

    def test_noise_retained_and_empty(self):
        data = simple_input([[0, 0, 0], [5, 0, 0]], [200, 500])
        labels = run_cluster(data, euclidean_cluster).labels
        self.assertEqual(len(labels), 2)
        self.assertTrue(np.all(labels >= 0))
        self.assertEqual(len(set(labels)), 2)
        self.assertEqual(euclidean_cluster(simple_input(np.empty((0, 3)))).size, 0)

    def test_radiometric_edges_refine_spatial_partition(self):
        data = simple_input([[i * .1, 0, 0] for i in range(10)],
                            [100, 105, 300, 310, 315, 1500, 1510, 1700, 1701, 1705])
        spatial = euclidean_cluster(data, distance_m=.24)
        radiometric = euclidean_reflectivity_cluster(data, distance_m=.24,
                                                     reflectivity_threshold=60)
        for i in range(len(spatial)):
            for j in range(len(spatial)):
                if radiometric[i] == radiometric[j]:
                    self.assertEqual(spatial[i], spatial[j])

    def test_requires_reflectivity_and_valid_parameters(self):
        data = simple_input([[0, 0, 0]])
        with self.assertRaises(ValueError):
            euclidean_reflectivity_cluster(data)
        for value in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                euclidean_cluster(data, distance_m=value)
            with self.assertRaises(ValueError):
                euclidean_cluster(data, reflectivity_threshold=value)


class TestFlicReflectivity(unittest.TestCase):
    def make_input(self, columns, reflectivity):
        w = 64
        xyz = np.zeros((1, w, 3))
        theta = np.arange(w) * (2 * np.pi / w)
        xyz[0, :, 0] = 3 * np.cos(theta)
        xyz[0, :, 1] = 3 * np.sin(theta)
        full_r = np.full((1, w), 500, dtype=np.uint16)
        full_r[0, columns] = reflectivity
        present = np.zeros((1, w), bool)
        present[0, columns] = True
        frame = LidarFrame(
            xyz=xyz, ring=np.zeros((1, w), dtype=int),
            valid_return=present, range_keep=present,
            environment_class=np.full((1, w), 2, dtype=np.uint8),
            classified=True, timestamp_ns=0, source_index=0,
            lidar_to_piren=None, reflectivity=full_r,
        )
        return make_cluster_input(frame)

    def test_neighbor_filter_and_plain_regression(self):
        data = self.make_input([2, 3, 4], [100, 105, 500])
        plain = flic_cluster(data, distance_m=.5, map_connections=0)
        adapted = flic_reflectivity_cluster(data, distance_m=.5,
                                           map_connections=0, reflectivity_threshold=20)
        self.assertEqual(len(set(plain)), 1)
        self.assertEqual(len(set(adapted)), 2)
        self.assertTrue(same_partition(plain, flic_cluster(data, distance_m=.5)))

    def test_map_connections_are_also_reflectivity_gated(self):
        data = self.make_input([2, 4], [100, 700])
        self.assertEqual(len(set(flic_cluster(data, distance_m=.7, map_connections=1))), 1)
        self.assertEqual(len(set(flic_reflectivity_cluster(data, distance_m=.7,
                                                           map_connections=1,
                                                           reflectivity_threshold=100))), 2)

    def test_flic_requires_reflectivity_and_valid_threshold(self):
        data = self.make_input([2, 3], [100, 120])
        for v in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                flic_reflectivity_cluster(data, reflectivity_threshold=v)

    def test_method_configs_register(self):
        root = Path(__file__).resolve().parents[1]
        for filename, n in (("euclidean.py", 3),
                            ("euclidean_reflectivity.py", 12),
                            ("flic_compare.py", 3),
                            ("flic_reflectivity.py", 12)):
            module = load_config(root / "configs" / filename)
            configs = configured_methods(module)
            self.assertEqual(len(configs), n)
            self.assertEqual(len(set(row[0] for row in configs)), n)
            self.assertTrue(all(row[1] == module.METHOD for row in configs))


if __name__ == "__main__":
    unittest.main()
