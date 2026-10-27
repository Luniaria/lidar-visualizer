"""Shared LiDAR controls for Open3D and camera views."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .plan import planar_xyz
from .points import PreparedScan, VISIBILITY_MODES, display_scan, prepare_frame

LEFT_ARROW, RIGHT_ARROW = 263, 262
KEYS = {
    "left": LEFT_ARROW, "right": RIGHT_ARROW, "space": 32,
    "b": ord("B"), "r": ord("R"), "i": ord("I"), "l": ord("L"),
    "point_1": ord("1"), "point_2": ord("2"), "point_3": ord("3"),
}


def run_viewer(
    data,
    *,
    show_lidar: bool = True,
    start_frame: int = 0,
    fps: float = 5.0,
    on_frame: Callable[[int, PreparedScan], None] | None = None,
    poll_action: Callable[[], str | None] | None = None,
    camera_is_open: Callable[[], bool] | None = None,
    auxiliary_key_handlers: dict[int, Callable[[], None]] | None = None,
) -> None:
    if not len(data) or not 0 <= start_frame < len(data):
        raise IndexError("Invalid starting frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not show_lidar and (poll_action is None or camera_is_open is None):
        raise ValueError("Camera-only mode requires camera callbacks")

    color_modes = data.available_color_modes
    current_frame = start_frame
    color_index = 0
    visibility_index = 0
    bird_eye = False
    before_plan = None
    before_point_size = None
    playing = False
    last_frame_time = time.monotonic()
    vis = None
    cloud = None
    legend = None

    if show_lidar:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud()
        if on_frame is None:
            from .colorbar import LegendWindow
            legend = LegendWindow()
            poll_action = legend.poll_action

    def load_frame() -> None:
        frame = data[current_frame]
        prepared = display_scan(prepare_frame(frame, color_modes[color_index]),
                                VISIBILITY_MODES[visibility_index])
        if show_lidar:
            if bird_eye:
                if frame.lidar_to_piren is None:
                    raise ValueError("True bird's-eye view requires frames/lidar_to_piren")
                xyz = planar_xyz(prepared.xyz, frame.lidar_to_piren)
            else:
                xyz = prepared.xyz
            cloud.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
            cloud.colors = o3d.utility.Vector3dVector(prepared.colors)
            if vis is not None:
                vis.update_geometry(cloud)
        if on_frame is not None:
            on_frame(current_frame, prepared)
        if legend is not None:
            legend.show(prepared.color_scale)
        print(f"LiDAR frame {current_frame}/{len(data) - 1} "
              f"(source {frame.source_index}) | points={len(prepared.xyz)} "
              f"| {'BEV' if bird_eye else '3D'} | color={prepared.color_mode} "
              f"| visible={prepared.visibility} "
              f"| time={frame.timestamp_ns}")

    def reframe() -> None:
        vis.remove_geometry(cloud, reset_bounding_box=False)
        vis.add_geometry(cloud, reset_bounding_box=True)
        vis.reset_view_point(reset_bounding_box=True)

    def plan_camera() -> None:
        view = vis.get_view_control()
        view.set_front([0.0, 0.0, -1.0])
        view.set_up([0.0, 1.0, 0.0])
        points = np.asarray(cloud.points)
        if len(points):
            view.set_lookat(((points.min(axis=0) + points.max(axis=0)) / 2).tolist())
        view.set_zoom(0.78)

    def toggle_plan(_):
        nonlocal bird_eye, before_plan, before_point_size
        if not show_lidar:
            return False
        view = vis.get_view_control()
        if bird_eye:
            bird_eye = False
            load_frame()
            reframe()
            vis.get_render_option().point_size = before_point_size
            if before_plan is not None:
                view.convert_from_pinhole_camera_parameters(before_plan, allow_arbitrary=True)
            before_plan = None
            before_point_size = None
            print("View: restored previous 3D camera")
        else:
            if data[current_frame].lidar_to_piren is None:
                print("BEV unavailable: frames/lidar_to_piren is missing")
                return False
            before_plan = view.convert_to_pinhole_camera_parameters()
            before_point_size = vis.get_render_option().point_size
            vis.get_render_option().point_size = 2.0
            bird_eye = True
            load_frame()
            reframe()
            plan_camera()
            print("View: true North/East bird's-eye (North up, East right)")
        return True

    def reset_plan(_):
        if show_lidar and bird_eye:
            reframe()
            plan_camera()
        return False

    def point_size(size):
        def action(_):
            if show_lidar:
                vis.get_render_option().point_size = float(size)
            return False
        return action

    def next_frame(_):
        nonlocal current_frame, playing
        playing = False
        if current_frame < len(data) - 1:
            current_frame += 1
            load_frame()
            return True
        return False

    def previous_frame(_):
        nonlocal current_frame, playing
        playing = False
        if current_frame > 0:
            current_frame -= 1
            load_frame()
            return True
        return False

    def toggle_play(_):
        nonlocal playing, last_frame_time
        playing = not playing
        last_frame_time = time.monotonic()
        return False

    def cycle_color(_):
        nonlocal color_index
        color_index = (color_index + 1) % len(color_modes)
        load_frame()
        return True

    def cycle_visibility(_):
        nonlocal visibility_index
        if not data[current_frame].classified:
            print("Land/non-land classification unavailable in this export")
            return False
        visibility_index = (visibility_index + 1) % len(VISIBILITY_MODES)
        load_frame()
        return True

    actions = {
        "left": previous_frame, "right": next_frame, "space": toggle_play,
        "b": toggle_plan, "r": reset_plan, "i": cycle_color,
        "l": cycle_visibility,
        "point_1": point_size(1), "point_2": point_size(2),
        "point_3": point_size(3),
    }

    def animate(_=None):
        nonlocal playing, current_frame, last_frame_time
        geometry_changed = False
        if poll_action is not None:
            action = poll_action()
            if action in actions:
                geometry_changed = bool(actions[action](_))
            elif action == "quit":
                return "quit"
        if playing and time.monotonic() - last_frame_time >= 1.0 / fps:
            last_frame_time = time.monotonic()
            if current_frame < len(data) - 1:
                current_frame += 1
                load_frame()
                geometry_changed = True
            else:
                playing = False
        return geometry_changed

    load_frame()
    if not show_lidar:
        while True:
            if animate() == "quit" or not camera_is_open():
                break
            time.sleep(0.01)
        return

    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name="LiDAR", width=1400, height=900):
        raise RuntimeError("Could not open Open3D window")
    vis.add_geometry(cloud)
    for name, key in KEYS.items():
        vis.register_key_callback(key, actions[name])
    for key, handler in (auxiliary_key_handlers or {}).items():
        if key in KEYS.values():
            raise ValueError(f"Camera shortcut conflicts with LiDAR key {key}")

        def invoke(_, callback=handler):
            callback()
            return False

        vis.register_key_callback(key, invoke)
    vis.register_animation_callback(lambda v: animate(v) is True)
    try:
        vis.run()
    finally:
        vis.destroy_window()
        if legend is not None:
            legend.close()


run_lidar_viewer = run_viewer
