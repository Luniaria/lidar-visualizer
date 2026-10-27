"""Open3D window with native 3D and true North/East plan modes."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .plan import planar_xyz
from .points import PreparedScan, prepare_frame

LEFT_ARROW, RIGHT_ARROW = 263, 262
KEYS = {"left": LEFT_ARROW, "right": RIGHT_ARROW, "space": 32,
        "b": ord("B"), "r": ord("R"),
        "point_1": ord("1"), "point_2": ord("2"), "point_3": ord("3")}


def run_lidar_viewer(
    data,
    *,
    start_frame: int = 0,
    fps: float = 5.0,
    on_frame: Callable[[int, PreparedScan], None] | None = None,
    poll_action: Callable[[], str | None] | None = None,
    auxiliary_key_handlers: dict[int, Callable[[], None]] | None = None,
) -> None:
    """Show identical input LiDAR measurements in both views.

    `on_frame` always receives *native* XYZ, including when B is active.
    GUI/Open3D is imported only when the viewer is actually launched.
    """
    import open3d as o3d

    if not len(data) or not 0 <= start_frame < len(data):
        raise IndexError("Invalid starting frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")

    current_frame = start_frame
    bird_eye = False
    before_plan = None
    before_point_size = None
    playing = False
    last_frame_time = time.monotonic()
    cloud = o3d.geometry.PointCloud()
    vis = None

    def load_frame() -> None:
        frame = data[current_frame]
        prepared = prepare_frame(frame)
        if bird_eye:
            if frame.lidar_to_piren is None:
                raise ValueError("True bird's-eye view requires frames/lidar_to_piren")
            displayed_xyz = planar_xyz(prepared.xyz, frame.lidar_to_piren)
        else:
            displayed_xyz = prepared.xyz
        cloud.points = o3d.utility.Vector3dVector(np.asarray(displayed_xyz, dtype=np.float64))
        cloud.colors = o3d.utility.Vector3dVector(prepared.colors)
        if vis is not None:
            vis.update_geometry(cloud)
        if on_frame is not None:
            on_frame(current_frame, prepared)   # NEVER pass flattened coordinates
        print(f"LiDAR frame {current_frame}/{len(data)-1} "
              f"(source {frame.source_index}) | points={len(prepared.xyz)} "
              f"| {'BEV' if bird_eye else '3D'} | time={frame.timestamp_ns}")

    load_frame()
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name="LiDAR", width=1400, height=900):
        raise RuntimeError("Could not open Open3D window")
    vis.add_geometry(cloud)

    def reframe() -> None:
        # update_geometry does not refresh the legacy ViewControl bounds.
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
        return False

    def reset_plan(_):
        if bird_eye:
            reframe()
            plan_camera()
        return False

    def point_size(size):
        def action(_):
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

    actions = {"left": previous_frame, "right": next_frame, "space": toggle_play,
               "b": toggle_plan, "r": reset_plan,
               "point_1": point_size(1), "point_2": point_size(2),
               "point_3": point_size(3)}

    def animate(_):
        nonlocal playing, current_frame, last_frame_time
        geometry_changed = False
        if poll_action is not None:
            action = poll_action()
            if action in actions:
                geometry_changed = bool(actions[action](_))
        if playing and time.monotonic() - last_frame_time >= 1.0 / fps:
            last_frame_time = time.monotonic()
            if current_frame < len(data) - 1:
                current_frame += 1
                load_frame()
                geometry_changed = True
            else:
                playing = False
        return geometry_changed

    for name, key in KEYS.items():
        vis.register_key_callback(key, actions[name])
    for key, handler in (auxiliary_key_handlers or {}).items():
        if key in KEYS.values():
            raise ValueError(f"Camera shortcut conflicts with LiDAR key {key}")
        def invoke(_, callback=handler):
            callback()
            return False
        vis.register_key_callback(key, invoke)
    vis.register_animation_callback(animate)
    try:
        vis.run()
    finally:
        vis.destroy_window()
