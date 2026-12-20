"""Tests for the read-only two-click vertical measurement helper."""
import unittest
from types import SimpleNamespace
import numpy as np

from lidar_viewer.measurement import pick_return, piren_z


class TestHeightMeasurement(unittest.TestCase):
    def setUp(self):
        self.params = SimpleNamespace(
            extrinsic=np.eye(4),
            intrinsic=SimpleNamespace(
                intrinsic_matrix=np.array([[100., 0., 50.],
                                           [0., 100., 50.],
                                           [0., 0., 1.]]),
                width=100, height=100,
            ),
        )

    def test_picks_visible_projected_point(self):
        points = np.array([[0., 0., 10.], [2., 1., 10.],
                           [0., 0., -10.]])
        self.assertEqual(pick_return(points, self.params, (50.5, 49.5)), 0)
        self.assertIsNone(pick_return(points, self.params, (2., 2.)))
        self.assertEqual(pick_return(points, self.params, (70., 60.)), 1)

    def test_picks_nearest_depth_on_pixel_tie(self):
        points = np.array([[0., 0., 20.], [0., 0., 5.]])
        self.assertEqual(pick_return(points, self.params, (50., 50.)), 1)

    def test_height_uses_level_frame_including_roll_and_translation(self):
        # PIREN vertical depends on LiDAR X and Z; raw sensor Z alone is wrong.
        t = np.eye(4)
        t[2, :3] = [0.6, 0., 0.8]
        t[2, 3] = 4.
        self.assertAlmostEqual(piren_z([2., 0., 1.], t), 6.)
        self.assertAlmostEqual(abs(piren_z([2., 0., 1.], t) -
                                   piren_z([2., 0., -1.], t)), 1.6)


if __name__ == '__main__':
    unittest.main()
