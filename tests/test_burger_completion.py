import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from clustering.burger import _reconstruct_missing, burger_cluster
from clustering.core import make_cluster_input, run_cluster
from clustering.experiments import configured_methods, load_config
from tests.test_burger import frame_from_ranges


class TestBurgerCompletion(unittest.TestCase):
    def make_data(self, cols, *, width=128, classes=None, valid=None, distance=7.0):
        selected = np.zeros((1, width), bool)
        selected[0, cols] = True
        frame = frame_from_ranges(np.full((1, width), distance), selected=selected, classes=classes)
        if valid is not None:
            frame = replace(frame, valid_return=valid)
        return make_cluster_input(frame)

    def complete(self, data, **kw):
        pixels = np.full(data.scan_shape, -1, dtype=np.int32)
        pixels[data.rows, data.columns] = np.arange(len(data.xyz), dtype=np.int32)
        return _reconstruct_missing(np.asarray(data.xyz, dtype=float), pixels,
                                    data.missing_return, max_missing=kw.get('max_missing', 30),
                                    max_endpoint_distance=kw.get('max_endpoint_distance', 1.3))

    def test_real_missing_gap_is_reconstructed(self):
        data = self.make_data([10, 13, 14, 15])
        xyz, pixels = self.complete(data)
        self.assertEqual(len(xyz), len(data.xyz) + 2)
        self.assertTrue((pixels[0, 11:13] >= len(data.xyz)).all())
        np.testing.assert_allclose(np.linalg.norm(xyz[-2:], axis=1), 7, atol=1e-12)
        raw = burger_cluster(data)
        new = run_cluster(data, lambda d: burger_cluster(d, bridge_missing=True)).labels
        self.assertEqual(len(new), len(data.xyz))
        self.assertLess(len(np.unique(new)), len(np.unique(raw)))

    def test_no_bridge_over_land(self):
        classes = np.full((1, 128), 2, dtype=np.uint8)
        classes[0, 11] = 1
        valid = np.zeros((1, 128), bool)
        valid[0, [10, 11, 13, 14, 15]] = True
        # The land return at column 11 is excluded, but is not a missing return.
        data = self.make_data([10, 11, 13, 14, 15], classes=classes, valid=valid)
        xyz, _ = self.complete(data)
        self.assertEqual(len(xyz), len(data.xyz))

    def test_no_bridge_over_range_filtered_return(self):
        selected = np.zeros((1, 128), bool)
        selected[0, [10, 13, 14, 15]] = True
        valid = selected.copy()
        valid[0, 11] = True
        data = self.make_data([10, 13, 14, 15], valid=valid)
        xyz, _ = self.complete(data)
        self.assertEqual(len(xyz), len(data.xyz))

    def test_gap_and_distance_thresholds(self):
        data = self.make_data([10, 13])
        self.assertEqual(len(self.complete(data, max_missing=2)[0]), len(data.xyz))
        self.assertEqual(len(self.complete(data, max_endpoint_distance=0.5)[0]), len(data.xyz))
        self.assertEqual(len(self.complete(data, max_missing=3)[0]), len(data.xyz)+2)

    def test_vertical_gap_when_beam_order_is_known(self):
        selected = np.zeros((4, 128), bool)
        selected[0, 10] = True
        selected[3, 10] = True
        selected[1:3, 40] = True
        data = make_cluster_input(frame_from_ranges(np.full((4, 128), 7.0), selected=selected))
        xyz, pixels = self.complete(data)
        self.assertEqual(len(xyz), len(data.xyz) + 2)
        self.assertTrue((pixels[1:3, 10] >= len(data.xyz)).all())

    def test_horizontal_wraparound(self):
        data = self.make_data([1, 127])
        xyz, pixels = self.complete(data)
        self.assertEqual(len(xyz), len(data.xyz) + 1)
        self.assertGreaterEqual(pixels[0, 0], len(data.xyz))

    def test_no_measurements_ever_added_to_output(self):
        data = self.make_data([10, 13, 14, 15])
        baseline = burger_cluster(data)
        np.testing.assert_array_equal(burger_cluster(data, bridge_missing=False), baseline)
        result = run_cluster(data, lambda d: burger_cluster(d, bridge_missing=True))
        self.assertEqual(len(result.labels), 4)
        self.assertTrue((result.labels >= 0).all())

    def test_reconstruction_requires_true_missing_mask(self):
        data = self.make_data([10, 13, 14, 15])
        with self.assertRaises(ValueError):
            burger_cluster(replace(data, missing_return=None), bridge_missing=True)

    def test_invalid_parameters(self):
        data = self.make_data([10, 13])
        for params in (dict(max_missing=0), dict(max_missing=1.5),
                       dict(max_endpoint_distance=0), dict(max_endpoint_distance=np.nan),
                       dict(bridge_missing=1)):
            with self.assertRaises(ValueError):
                burger_cluster(data, **params)

    def test_configs_distinguishable(self):
        root = Path(__file__).resolve().parents[1]
        for file, count in [('configs/burger_completion.py', 2),
                            ('configs/burger_completion_sensitivity.py', 9)]:
            methods = configured_methods(load_config(root / file))
            self.assertEqual(len(methods), count)
            self.assertEqual(len({m[0] for m in methods}), count)
            self.assertEqual(len({repr(m[2]) for m in methods}), count)


if __name__ == '__main__':
    unittest.main()
