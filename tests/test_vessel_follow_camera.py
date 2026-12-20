import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from clustering.preview import clustering_scan
from lidar_viewer.camera import CameraViewer
from lidar_viewer.camera_sync import camera_key_action
from lidar_viewer.data import LidarFrame
from lidar_viewer.vessel_overlay import VesselOverlay, VesselState
from lidar_viewer.viewer import run_viewer


class TestVesselFollowCamera(unittest.TestCase):
    def setUp(self):
        self.transform = np.eye(4)
        self.transform[:3, 3] = [100.0, 200.0, 5.0]
        body = np.array([[-1., -0.5], [1., -0.5], [1., 0.5], [-1., 0.5], [-1., -0.5]])
        self.overlay = VesselOverlay([
            VesselState("cruiser", body, np.array([[101., 202., 0.], [105., 207., 0.]]), 1, "Day cruiser"),
            VesselState("kayak", body, np.array([[109., 215., 0.], [112., 217., 0.]]), 2, "Kayak"),
        ], buffer_m=0.)
        self.frame = LidarFrame(
            xyz=np.array([[[1., 1., 0.], [1.1, 1., 0.], [3., 3., 0.]]]),
            ring=np.zeros((1, 3), dtype=int),
            valid_return=np.ones((1, 3), bool),
            range_keep=np.ones((1, 3), bool),
            timestamp_ns=123, source_index=518,
            lidar_to_piren=self.transform,
            environment_class=np.full((1, 3), 2, np.uint8),
            classified=True,
        )

    def test_follow_centers_are_in_current_view_coordinates(self):
        np.testing.assert_allclose(self.overlay.center_xyz(0, 0, self.transform), [1, 2, 0])
        np.testing.assert_allclose(self.overlay.center_xyz(0, 1, self.transform), [5, 7, 0])
        np.testing.assert_allclose(self.overlay.center_xyz(0, 1, self.transform, bird_eye=True), [207, 105, 0])
        with self.assertRaises(ValueError):
            self.overlay.center_xyz(0, 0, np.zeros((3, 3)))

    def test_follow_remains_active_across_frames_and_bev(self):
        class View:
            def __init__(self):
                self.lookats = []
                self.zooms = []

            def set_lookat(self, xyz):
                self.lookats.append(np.array(xyz))

            def set_zoom(self, value):
                self.zooms.append(value)

            def set_constant_z_near(self, _): pass
            def set_front(self, _): pass
            def set_up(self, _): pass
            def convert_to_pinhole_camera_parameters(self): return object()
            def convert_from_pinhole_camera_parameters(self, _, allow_arbitrary=False): pass

        class PointCloud:
            def __init__(self):
                self.points = np.empty((0, 3))
                self.colors = np.empty((0, 3))

            def get_axis_aligned_bounding_box(self):
                return SimpleNamespace(get_max_extent=lambda: float(max(np.ptp(self.points, axis=0))))

        class LineSet:
            def __init__(self):
                self.points = np.empty((0, 3))
                self.lines = np.empty((0, 2), dtype=np.int32)
                self.colors = np.empty((0, 3))

        class Visualizer:
            def __init__(self):
                self.view = View()
                self.keys = {}
                self.render = SimpleNamespace(point_size=1.0)

            def create_window(self, **_): return True
            def get_view_control(self): return self.view
            def get_render_option(self): return self.render
            def add_geometry(self, *_, **__): pass
            def remove_geometry(self, *_, **__): pass
            def reset_view_point(self, **_): pass
            def update_geometry(self, *_, **__): pass
            def register_key_callback(self, key, callback): self.keys[key] = callback
            def register_key_action_callback(self, *args): pass
            def register_animation_callback(self, callback): self.animate = callback
            def destroy_window(self): pass

            def run(self):
                self.keys[ord('F')](self)
                np.testing.assert_allclose(self.view.lookats[-1], [1, 2, 0])
                initial_zoom_count = len(self.view.zooms)
                self.keys[ord(' ')](self)
                assert self.animate(self) is True  # Playback advances the frame
                np.testing.assert_allclose(self.view.lookats[-1], [5, 7, 0])
                self.keys[ord(' ')](self)
                self.keys[263](self)  # Previous frame
                np.testing.assert_allclose(self.view.lookats[-1], [1, 2, 0])
                self.keys[262](self)  # Next frame
                np.testing.assert_allclose(self.view.lookats[-1], [5, 7, 0])
                assert len(self.view.zooms) == initial_zoom_count
                self.keys[ord('B')](self)
                np.testing.assert_allclose(self.view.lookats[-1], [207, 105, 0])
                self.keys[ord('F')](self)  # Switch to kayak
                np.testing.assert_allclose(self.view.lookats[-1], [217, 112, 0])
                self.keys[ord('F')](self)  # Follow off
                n = len(self.view.lookats)
                self.keys[263](self)  # Previous frame, no longer recenter
                assert len(self.view.lookats) == n

        sequence = type('Sequence', (), {
            '__len__': lambda _: 2,
            '__getitem__': lambda _, idx: replace(
                self.frame, source_index=518 + idx, timestamp_ns=123 + idx),
            'available_color_modes': ('ring',),
        })()
        fake_vis = Visualizer()
        fake_open3d = SimpleNamespace(
            geometry=SimpleNamespace(PointCloud=PointCloud, LineSet=LineSet),
            utility=SimpleNamespace(Vector3dVector=np.asarray, Vector2iVector=np.asarray),
            visualization=SimpleNamespace(VisualizerWithKeyCallback=lambda: fake_vis),
        )
        with patch.dict(sys.modules, {'open3d': fake_open3d}):
            run_viewer(sequence, vessel_overlay=self.overlay,
                       on_frame=lambda *_: None, fps=1_000_000_000)

    def test_cluster_colors_are_projected_in_existing_camera_view(self):
        scan, _, _ = clustering_scan(self.frame, lambda data: np.array([0, 0, 1]))
        self.assertEqual(scan.color_mode, 'clusters')
        self.assertEqual(camera_key_action(ord('f')), 'f')
        self.assertEqual(camera_key_action(ord('F')), 'f')
        self.assertEqual(camera_key_action(ord(',')), 'prev_config')
        self.assertEqual(camera_key_action(ord('.')), 'next_config')

        stereo = SimpleNamespace(
            image_shape_wh=(480, 320),
            set_timestamp=lambda _: True,
            get_left_image=lambda: np.zeros((320, 480, 3), dtype=np.uint8),
            project_onto_image=lambda pts: (
                np.array([[50, 50], [65, 50], [80, 50]]),
                np.ones(len(pts), dtype=bool)),
        )
        camera = CameraViewer.__new__(CameraViewer)
        camera.stereo = stereo
        camera.timestamps = np.array([123], dtype=np.int64)
        camera.max_delta_ns = 50_000_000
        camera.transform = np.eye(4)
        camera.multiply = lambda transform, pts: pts
        camera.shift = 0
        camera.last_scan = None
        camera.annotation_editor = None
        camera.projected_points = None
        camera.projected_visible = None
        camera.selection = SimpleNamespace(reset=lambda: None)
        camera.draw_annotation = lambda _: None
        with patch('cv2.imshow'):
            camera.on_frame(0, scan)
        for x, rgb in zip((50, 65, 80), scan.colors):
            np.testing.assert_allclose(camera.base_image[50, x],
                                       np.round(rgb[::-1] * 255), atol=2)
        self.assertTrue(camera.projected_visible.all())


if __name__ == '__main__':
    unittest.main()
