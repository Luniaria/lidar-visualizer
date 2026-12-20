import unittest
from pathlib import Path

import numpy as np

from clustering.core import make_cluster_input, run_cluster
from clustering.experiments import configured_methods, load_config
from clustering.flic import MAPS, flic_cluster
from lidar_viewer.data import LidarFrame


def make_scan(ranges, *, present=None, classes=None, elevation=None):
    h, w = ranges.shape
    r = np.arange(h)[:, None]
    c = np.arange(w)[None, :]
    azimuth = c * (2*np.pi/w)
    if elevation is None:
        elevation = np.arange(h) * .003
    el = np.asarray(elevation)[:, None]
    dx, dy, dz = np.broadcast_arrays(np.cos(el)*np.cos(azimuth),
                                      np.cos(el)*np.sin(azimuth), np.sin(el))
    if present is None:
        present = np.ones((h, w), dtype=bool)
    if classes is None:
        classes = np.full((h, w), 2, dtype=np.uint8)
    return LidarFrame(
        xyz=np.stack((dx, dy, dz), axis=-1)*ranges[..., None],
        ring=np.broadcast_to(r, (h, w)), valid_return=present,
        range_keep=present, environment_class=classes,
        classified=True, timestamp_ns=0, source_index=0,
        lidar_to_piren=None)


class TestFlic(unittest.TestCase):
    def cluster(self, ranges, *, present=None, classes=None, **kwargs):
        return flic_cluster(make_cluster_input(make_scan(ranges, present=present, classes=classes)),
                            **kwargs)

    def test_smooth_surface_connected(self):
        labels = self.cluster(np.full((3, 64), 3.0), distance_m=.4)
        self.assertEqual(np.unique(labels).size, 1)

    def test_distant_surfaces_split(self):
        arr = np.full((1, 64), 3.0)
        arr[0, 32:] = 20.
        labels = self.cluster(arr, distance_m=2.5)
        self.assertEqual(np.unique(labels).size, 2)

    def test_distance_is_euclidean_not_range_difference(self):
        # Same range, but 90-degree scanline separation is much larger than 0.2m.
        labels = self.cluster(np.full((1, 4), 2.0), distance_m=.2)
        self.assertEqual(np.unique(labels).size, 4)

    def test_missing_return_second_neighbor(self):
        mask = np.zeros((1, 64), bool)
        mask[0, [2, 4]] = True
        values = np.full((1, 64), 3.0)
        no_map = self.cluster(values, present=mask, distance_m=.7, map_connections=0)
        map_one = self.cluster(values, present=mask, distance_m=.7, map_connections=1)
        self.assertEqual(np.unique(no_map).size, 2)
        self.assertEqual(np.unique(map_one).size, 1)

    def test_far_second_neighbor_does_not_connect(self):
        mask = np.zeros((1, 64), bool)
        mask[0, [2, 4]] = True
        values = np.full((1, 64), 3.0)
        values[0, 4] = 10.0
        labels = self.cluster(values, present=mask, distance_m=.7, map_connections=14)
        self.assertEqual(np.unique(labels).size, 2)

    def test_non_land_only_no_discard(self):
        classes = np.ones((1, 64), dtype=np.uint8)
        classes[0, [2, 3, 4]] = [2, 1, 2]
        data = make_cluster_input(make_scan(np.full((1, 64), 2.0), classes=classes))
        self.assertEqual(len(data.xyz), 2)
        labels = run_cluster(data, lambda d: flic_cluster(d, distance_m=.7)).labels
        self.assertEqual(np.unique(labels).size, 2)
        self.assertTrue((labels >= 0).all())

    def test_seam_is_not_connected_by_default(self):
        mask = np.zeros((1, 64), bool)
        mask[0, [0, 63]] = True
        labels = self.cluster(np.full((1, 64), 3.0), present=mask, distance_m=.7)
        self.assertEqual(np.unique(labels).size, 2)

    def test_monotonic_distance_and_map_count(self):
        arr = np.full((3, 64), 3.0)
        arr[:, 8:18] = 7.0
        c = [np.unique(self.cluster(arr, distance_m=d)).size for d in (.2, .4, .8)]
        self.assertEqual(c, sorted(c, reverse=True))
        c = [np.unique(self.cluster(arr, distance_m=.4, map_connections=m)).size
             for m in (0,1,6,14)]
        self.assertEqual(c, sorted(c, reverse=True))

    def test_empty_singleton(self):
        arr = np.full((1,64), 3.0)
        mask = np.zeros((1,64),bool)
        self.assertEqual(len(self.cluster(arr, present=mask)),0)
        mask[0,32] = True
        self.assertEqual(self.cluster(arr, present=mask).tolist(), [0])

    def test_row_order_from_full_scan(self):
        # Elevation is reversed relative to raw sensor channel indexes.
        arr = np.full((3,64), 3.0)
        frame = make_scan(arr, elevation=[.02,.01,0.0])
        data = make_cluster_input(frame)
        self.assertTrue(np.all(np.diff(np.sort(data.row_elevation)) >= 0))
        labels = flic_cluster(data, distance_m=.7)
        self.assertEqual(len(set(labels)), 1)

    def test_invalid_inputs(self):
        data = make_cluster_input(make_scan(np.full((1,64), 3.0)))
        for d in (-1,0,np.nan,np.inf):
            with self.assertRaises(ValueError):
                flic_cluster(data, distance_m=d)
        for m in (-1,2,3,15,True):
            with self.assertRaises(ValueError):
                flic_cluster(data, map_connections=m)

    def test_configs(self):
        root = Path(__file__).resolve().parents[1]
        for file, n in (("flic.py", 6), ("flic_maps.py", 4), ("flic_sensitivity.py",9)):
            config = load_config(root / "configs" / file)
            methods = configured_methods(config)
            self.assertEqual(len(methods), n)
            self.assertEqual(len({m[0] for m in methods}), n)
            self.assertTrue(all(name == "flic" for _,name,_,_ in methods))
        self.assertEqual(len(MAPS[6]),6)
        self.assertEqual(len(MAPS[14]),14)


if __name__ == "__main__":
    unittest.main()
