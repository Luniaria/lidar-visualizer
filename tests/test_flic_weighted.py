"""Tests for the explicit scan-structured 4D-weighted FLIC adaptation."""
import unittest
from dataclasses import replace

import numpy as np

from clustering.core import ClusterInput, run_cluster
from clustering.flic import flic_cluster, flic_weighted_cluster
from clustering.vilarino import weighted_edges


class TestFlicWeighted(unittest.TestCase):
    def make_data(self, values=(100., 110., 800., 810.)):
        # One ordered scanline with moderate 3D distances and a radiometric step.
        n = len(values)
        return ClusterInput(xyz=np.column_stack([np.arange(n) * .16,
                                                 np.ones(n) * 10.,
                                                 np.zeros(n)]),
                            rows=np.zeros(n, dtype=int),
                            columns=np.arange(n, dtype=int),
                            scan_shape=(1, n),
                            intensity=None,
                            reflectivity=np.asarray(values, dtype=float),
                            row_elevation=np.zeros(1))

    def test_without_scale_matches_original(self):
        d = self.make_data()
        a = flic_cluster(d, distance_m=.3, map_connections=0)
        b = flic_weighted_cluster(d, distance_m=.3, map_connections=0,
                                  reflectivity_scale=0)
        np.testing.assert_array_equal(a, b)

    def test_radiometric_boundary_is_cut_without_deleting_measurements(self):
        d = self.make_data()
        result = run_cluster(d, lambda x: flic_weighted_cluster(
            x, distance_m=.3, reflectivity_scale=.001)).labels
        self.assertEqual(len(result), len(d.xyz))
        self.assertTrue((result >= 0).all())
        self.assertEqual(result[0], result[1])
        self.assertNotEqual(result[1], result[2])
        self.assertEqual(result[2], result[3])

    def test_neighborhood_identical_to_vilarino_scan_graph(self):
        d = self.make_data()
        p0, w0 = weighted_edges(d, graph='scan4', radiometric='reflectivity',
                                radiometric_scale=.001, wx=1, wy=1, wz=1, wr=1)
        self.assertEqual(len(p0), len(d.xyz) - 1)
        result = flic_weighted_cluster(d, distance_m=.3, reflectivity_scale=.001)
        for (i, j), w in zip(p0, w0):
            self.assertEqual(bool(result[i] == result[j]), bool(w < .3**2))

    def test_map_connections_act_on_weighted_edges(self):
        n = 6
        d = self.make_data(tuple(100. for _ in range(n)))
        d = replace(d, columns=np.array([0, 2, 4, 6, 8, 10]), scan_shape=(1, 12),
                    xyz=np.column_stack([np.arange(n) * .16, np.ones(n)*10, np.zeros(n)]))
        no_maps = flic_weighted_cluster(d, distance_m=.3, map_connections=0, reflectivity_scale=.001)
        one_map = flic_weighted_cluster(d, distance_m=.3, map_connections=1, reflectivity_scale=.001)
        self.assertEqual(len(set(no_maps)),n)
        self.assertEqual(len(set(one_map)),1)

    def test_invalid_inputs(self):
        d = self.make_data()
        for s in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                flic_weighted_cluster(d, reflectivity_scale=s)
        with self.assertRaises(ValueError):
            flic_weighted_cluster(replace(d, reflectivity=None))


if __name__ == '__main__':
    unittest.main()
