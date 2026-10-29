"""Shared LiDAR controls for Open3D and camera views."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .plan import planar_xyz
from .vessel_overlay import VesselOverlay
from .points import PreparedScan, VISIBILITY_MODES, display_scan, prepare_frame

LEFT_ARROW, RIGHT_ARROW = 263, 262
KEYS = {
    "left": LEFT_ARROW, "right": RIGHT_ARROW, "space": 32,
    "b": ord("B"), "r": ord("R"), "i": ord("I"), "l": ord("L"),
    "p": ord("P"), "f": ord("F"),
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
    trajectories_dir=None,
    vessel_buffer_m: float | None = None,
    vessel_overlay: VesselOverlay | None = None,
) -> None:
    if not len(data) or not 0 <= start_frame < len(data):
        raise IndexError("Invalid starting frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not show_lidar and (poll_action is None or camera_is_open is None):
        raise ValueError("Camera-only mode requires camera callbacks")
    if vessel_buffer_m is not None and (not np.isfinite(vessel_buffer_m) or vessel_buffer_m < 0):
        raise ValueError("--vessel-buffer-m must be finite and >= 0")

    overlay = vessel_overlay
    if show_lidar and overlay is None and hasattr(data, "path"):
        overlay = VesselOverlay.from_export(
            data.path, len(data), trajectories_dir=trajectories_dir,
            buffer_m=vessel_buffer_m,
        )
    show_vessels = overlay is not None

    color_modes = data.available_color_modes
    current_frame = start_frame
    color_index = 0
    visibility_index = 0
    bird_eye = False
    before_plan = None
    before_point_size = None
    focused_vessel = -1
    playing = False
    last_frame_time = time.monotonic()
    vis = None
    cloud = None
    legend = None
    vessel_lines = []

    if show_lidar:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud()
        if overlay is not None:
            print("GNSS vessel outlines: " + ", ".join(v.name for v in overlay.vessels))
            print(f"Hull: bright | {overlay.buffer_m:g} m buffer: dim | P: show/hide")
            for i, _ in enumerate(overlay.vessels):
                bright = overlay.COLORS[i % len(overlay.COLORS)]
                dim = tuple(c * 0.55 for c in bright)
                vessel_lines.append((o3d.geometry.LineSet(), o3d.geometry.LineSet(), bright, dim))
        if on_frame is None:
            from .colorbar import LegendWindow
            legend = LegendWindow()
            poll_action = legend.poll_action

    def set_line(lineset, coords, color) -> None:
        if coords is None or len(coords) < 2:
            lineset.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            lineset.lines = o3d.utility.Vector2iVector(np.empty((0, 2), dtype=np.int32))
            lineset.colors = o3d.utility.Vector3dVector(np.empty((0, 3)))
            return
        coords = np.asarray(coords, dtype=np.float64)
        edges = np.column_stack((np.arange(len(coords) - 1),
                                 np.arange(1, len(coords)))).astype(np.int32)
        lineset.points = o3d.utility.Vector3dVector(coords)
        lineset.lines = o3d.utility.Vector2iVector(edges)
        lineset.colors = o3d.utility.Vector3dVector(np.tile(color, (len(edges), 1)))

    def update_vessels(frame_index, transform) -> None:
        if overlay is None:
            return
        if show_vessels:
            if bird_eye:
                outlines = overlay.outlines_piren(frame_index)
            else:
                if transform is None:
                    raise ValueError("Vessel outlines require frames/lidar_to_piren")
                outlines = overlay.outlines_lidar(frame_index, transform)
        else:
            outlines = [(None, None)] * len(vessel_lines)
        for (hull_set, buffer_set, bright, dim), (hull, buffered) in zip(vessel_lines, outlines):
            if bird_eye:
                if hull is not None:
                    hull = np.column_stack((hull[:, 1], hull[:, 0],
                                            np.full(len(hull), 0.02)))
                if buffered is not None and len(buffered):
                    buffered = np.column_stack((buffered[:, 1], buffered[:, 0],
                                                np.full(len(buffered), 0.02)))
            set_line(hull_set, hull, bright)
            set_line(buffer_set, buffered if overlay.buffer_m > 0 else None, dim)
            if vis is not None:
                vis.update_geometry(hull_set)
                vis.update_geometry(buffer_set)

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
            update_vessels(current_frame, frame.lidar_to_piren)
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
        for hull_set, buffer_set, *_ in vessel_lines:
            vis.remove_geometry(hull_set, reset_bounding_box=False)
            vis.remove_geometry(buffer_set, reset_bounding_box=False)
        vis.reset_view_point(reset_bounding_box=True)
        for hull_set, buffer_set, *_ in vessel_lines:
            vis.add_geometry(hull_set, reset_bounding_box=False)
            vis.add_geometry(buffer_set, reset_bounding_box=False)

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

    def reset_view(_):
        if show_lidar:
            reframe()
            if bird_eye:
                plan_camera()
        return False

    def focus_vessel(_):
        nonlocal focused_vessel
        if overlay is None or not overlay.vessels or not show_lidar:
            print("No vessel trajectories available for focus")
            return False
        focused_vessel = (focused_vessel + 1) % len(overlay.vessels)
        frame = data[current_frame]
        if bird_eye:
            hull = list(overlay.outlines_piren(current_frame))[focused_vessel][0]
            hull = np.column_stack((hull[:, 1], hull[:, 0], np.zeros(len(hull))))
        else:
            hull = list(overlay.outlines_lidar(
                current_frame, frame.lidar_to_piren))[focused_vessel][0]
        hull = np.asarray(hull[:-1], dtype=np.float64)
        center = hull.mean(axis=0)
        diameter = float(np.ptp(hull, axis=0).max())
        extent = cloud.get_axis_aligned_bounding_box().get_max_extent()
        view = vis.get_view_control()
        view.set_lookat(center)
        view.set_zoom(min(0.8, (diameter + 2.0) / max(extent, 1.0)))
        print(f"Focused vessel {focused_vessel + 1}/{len(overlay.vessels)}: "
              f"{overlay.vessels[focused_vessel].name}")
        return False

    def navigation_key(direction, depth_in_plan=False):
        def action(_, key_action, mods):
            if key_action in (1, 2):
                forward, right, up = direction
                if bird_eye and depth_in_plan:
                    forward, up = up, forward
                vis.get_view_control().camera_local_translate(
                    forward * 0.5, right * 0.5, up * 0.5)
            return False
        return action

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

    def toggle_vessels(_):
        nonlocal show_vessels
        if overlay is None or not show_lidar:
            print("No GNSS vessel outlines available in this view")
            return False
        show_vessels = not show_vessels
        update_vessels(current_frame, data[current_frame].lidar_to_piren)
        print("GNSS vessel outlines: " + ("visible" if show_vessels else "hidden"))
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
        "b": toggle_plan, "r": reset_view, "f": focus_vessel, "i": cycle_color,
        "l": cycle_visibility, "p": toggle_vessels,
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
    vis.get_view_control().set_constant_z_near(0.05)
    for hull_set, buffer_set, *_ in vessel_lines:
        vis.add_geometry(hull_set, reset_bounding_box=False)
        vis.add_geometry(buffer_set, reset_bounding_box=False)
    for name, key in KEYS.items():
        vis.register_key_callback(key, actions[name])
    for key, direction in {
        "W": (0, 0, 1), "S": (0, 0, -1),
        "A": (0, -1, 0), "D": (0, 1, 0),
        "E": (0, 0, 1), "Z": (0, 0, -1),
    }.items():
        vis.register_key_action_callback(
            ord(key), navigation_key(direction, depth_in_plan=key in ("E", "Z")))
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
