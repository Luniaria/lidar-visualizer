"""The kayak must use its own annotated-height bounds, not the default prism."""

import unittest
import numpy as np
from lidar_viewer.vessel_overlay import VesselOverlay, VesselState


class TestPrismBounds(unittest.TestCase):
    def test_independent_vessel_bounds(self):
        body = np.array([[-1., -.5], [1., -.5], [1., .5], [-1., .5], [-1., -.5]])
        vessels = [
            VesselState('cruiser', body, np.array([[5., 5., 0.]]), 1, 'Day cruiser'),
            VesselState('kayak', body, np.array([[12., 10., 0.]]), 2, 'Kayak'),
        ]
        overlay = VesselOverlay(vessels)
        z_bounds = [(0.1, 1.5), (0.6, 0.9)]
        for (coords, edges), expected in zip(
                overlay.prisms_lidar(0, np.eye(4), 8.0, z_bounds=z_bounds), z_bounds):
            self.assertIsNotNone(coords)
            n = len(body) - 1
            np.testing.assert_allclose(coords[:n, 2], expected[0])
            np.testing.assert_allclose(coords[n:, 2], expected[1])
            self.assertEqual(edges.shape[1], 2)

    def test_display_forward_offset_is_translation_only(self):
        body = np.array([[-1., -.5], [1., -.5], [1., .5], [-1., .5], [-1., -.5]])
        vessels = [
            VesselState('cruiser', body, np.array([[5., 5., 0.4]]), 1, 'Day cruiser'),
            VesselState('kayak', body, np.array([[12., 10., 0.4]]), 2, 'Kayak'),
        ]
        overlay = VesselOverlay(vessels)
        kwargs = dict(z_bounds=[(0.0, 1.0), (0.3, 0.7)])
        original = list(overlay.prisms_lidar(0, np.eye(4), **kwargs))
        shifted = list(overlay.prisms_lidar(
            0, np.eye(4), forward_offsets_m={2: 0.3}, **kwargs))
        np.testing.assert_allclose(shifted[0][0], original[0][0])
        expected = np.array([.3 * np.cos(.4), .3 * np.sin(.4), 0.0])
        np.testing.assert_allclose(shifted[1][0] - original[1][0],
                                   np.broadcast_to(expected, shifted[1][0].shape))
        np.testing.assert_array_equal(shifted[1][1], original[1][1])
        np.testing.assert_allclose(overlay.contour_in_piren(1, 0),
                                   body @ np.array([[np.cos(.4), np.sin(.4)],
                                                    [-np.sin(.4), np.cos(.4)]])
                                   + np.array([12.0, 10.0]))

    def test_missing_annotations_do_not_generate_fake_height(self):
        body = np.array([[-1., -.5], [1., -.5], [1., .5], [-1., .5], [-1., -.5]])
        overlay = VesselOverlay([
            VesselState('cruiser', body, np.array([[5., 5., 0.]]), 1, 'Day cruiser'),
            VesselState('kayak', body, np.array([[12., 10., 0.]]), 2, 'Kayak'),
        ])
        frames = list(overlay.prisms_lidar(0, np.eye(4), z_bounds=[(0.1, 1.5), None]))
        self.assertIsNotNone(frames[0][0])
        self.assertEqual(frames[1], (None, None))


if __name__ == '__main__':
    unittest.main()
