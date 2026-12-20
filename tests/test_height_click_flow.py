"""Exercise height measurement mouse callbacks without a graphics display."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lidar_viewer.data import LidarFrame
from lidar_viewer.viewer import run_viewer


class TestHeightClickFlow(unittest.TestCase):
    def test_two_click_measurement_and_toggle(self):
        frame = LidarFrame(
            xyz=np.array([[[0., 0., 10.], [4., 0., 20.]]]),
            ring=np.array([[12, 23]], dtype=int),
            valid_return=np.ones((1, 2), dtype=bool),
            range_keep=np.ones((1, 2), dtype=bool),
            source_index=567, timestamp_ns=1000,
            lidar_to_piren=np.eye(4),
        )
        data = SimpleNamespace(
            __len__=None,
        )
        class Seq:
            def __len__(self): return 1
            def __getitem__(self, idx): return frame
            available_color_modes = ('ring',)

        camera_params = SimpleNamespace(
            extrinsic=np.eye(4),
            intrinsic=SimpleNamespace(
                intrinsic_matrix=np.array([[100., 0., 50.],
                                           [0., 100., 50.],
                                           [0., 0., 1.]]),
                width=100, height=100,
            ),
        )
        class View:
            def set_constant_z_near(self, *_): pass
            def convert_to_pinhole_camera_parameters(self): return camera_params
        class PointCloud:
            def __init__(self):
                self.points = np.empty((0, 3))
                self.colors = np.empty((0, 3))
        class Sphere:
            def translate(self, xyz): self.xyz = xyz
            def paint_uniform_color(self, color): self.color = color
        class TriangleMesh:
            @staticmethod
            def create_sphere(radius): return Sphere()
        class Visualizer:
            def __init__(self):
                self.view = View()
                self.keys = {}
                self.mouse_button = None
                self.mouse_move = None
                self.shapes = []
            def create_window(self, **kwargs): return True
            def get_view_control(self): return self.view
            def add_geometry(self, obj, **kwargs): self.shapes.append(obj)
            def remove_geometry(self, obj, **kwargs): self.shapes.remove(obj)
            def update_geometry(self, *a): pass
            def register_key_callback(self, key, callback): self.keys[key] = callback
            def register_key_action_callback(self, *a): pass
            def register_animation_callback(self, callback): pass
            def register_mouse_button_callback(self, callback): self.mouse_button = callback
            def register_mouse_move_callback(self, callback): self.mouse_move = callback
            def destroy_window(self): pass
            def run(self):
                self.keys[ord('5')](self)
                assert callable(self.mouse_button)
                self.mouse_move(self, 50., 50.)
                self.mouse_button(self, 0, 1, 0)
                self.mouse_move(self, 70., 50.)
                self.mouse_button(self, 0, 1, 0)
                assert len(self.shapes) == 3  # LiDAR cloud + two markers
                self.keys[ord('5')](self)
                assert self.mouse_button is None
                assert len(self.shapes) == 1

        vis = Visualizer()
        fake_o3d = SimpleNamespace(
            geometry=SimpleNamespace(PointCloud=PointCloud, TriangleMesh=TriangleMesh),
            utility=SimpleNamespace(Vector3dVector=np.asarray),
            visualization=SimpleNamespace(VisualizerWithKeyCallback=lambda: vis),
        )
        output = io.StringIO()
        with patch.dict(sys.modules, {'open3d': fake_o3d}), contextlib.redirect_stdout(output):
            run_viewer(Seq(), on_frame=lambda *_: None)
        text = output.getvalue()
        self.assertIn('ring 12', text)
        self.assertIn('ring 23', text)
        self.assertIn('VERTICAL SEPARATION: 10.000 m', text)
        self.assertIn('HEIGHT MEASUREMENT OFF', text)


if __name__ == '__main__':
    unittest.main()
