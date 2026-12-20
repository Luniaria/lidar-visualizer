"""Shared LiDAR controls for Open3D and camera views."""
from __future__ import annotations

import time
from dataclasses import replace
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .annotation import AnnotationStore, scan_hash
from .vessel_ids import ID_TO_NAME
from .annotation_edit import AnnotationEditor, ScreenSelection, pinhole_pixels
from .measurement import pick_return, piren_z
from .plan import planar_xyz
from .vessel_overlay import VesselOverlay
from .points import PreparedScan, VISIBILITY_MODES, display_scan, prepare_frame

KAYAK_CONTOUR_FORWARD_M = 0.30


def sensor_facing_side_front(lidar_to_piren, vessel_ne, heading):
    """Return an Open3D front vector for the LiDAR-facing vessel side.

    Open3D's ``front`` points from the look-at target toward the virtual
    camera. This function uses the LiDAR origin from the frame transform to
    choose the correct side, keeping the view perpendicular to vessel heading.
    """
    transform = np.asarray(lidar_to_piren, dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    lateral_piren = np.array([-s, c, 0.0], dtype=np.float64)
    lidar_ne = transform[:2, 3]
    if np.dot(lidar_ne - np.asarray(vessel_ne), lateral_piren[:2]) < 0.0:
        lateral_piren = -lateral_piren
    front = np.linalg.solve(transform[:3, :3], lateral_piren)
    return front / np.linalg.norm(front)

LEFT_ARROW, RIGHT_ARROW = 263, 262
KEYS = {
    "left": LEFT_ARROW, "right": RIGHT_ARROW, "space": 32,
    "b": ord("B"), "r": ord("R"), "i": ord("I"), "l": ord("L"),
    "p": ord("P"), "f": ord("F"), "n": ord("N"),
    "m": ord("M"), "t": ord("T"), "v": ord("V"),
    "x": ord("X"), "o": ord("O"), "h": ord("H"),
    "y": ord("Y"), "c": ord("C"), "g": ord("G"), "enter": 257,
    "point_1": ord("1"), "point_2": ord("2"), "point_3": ord("3"),
    "side": ord("4"), "height": ord("5"),
    "prev_config": ord(","), "next_config": ord("."),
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
    annotations_path=None,
    migrate_vessel_ids=False,
    vessel_prism_height_m: float = 8.0,
    annotation_client=None,
    cluster_variants=None,
) -> None:
    if not len(data) or not 0 <= start_frame < len(data):
        raise IndexError("Invalid starting frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not show_lidar and (poll_action is None or camera_is_open is None):
        raise ValueError("Camera-only mode requires camera callbacks")
    if vessel_buffer_m is not None and (not np.isfinite(vessel_buffer_m) or vessel_buffer_m < 0):
        raise ValueError("--vessel-buffer-m must be finite and >= 0")

    if not np.isfinite(vessel_prism_height_m) or vessel_prism_height_m <= 0:
        raise ValueError("--vessel-prism-height-m must be positive and finite")

    overlay = vessel_overlay
    if overlay is None and hasattr(data, "path"):
        overlay = VesselOverlay.from_export(
            data.path, len(data), trajectories_dir=trajectories_dir,
            buffer_m=vessel_buffer_m,
        )
    show_vessels = overlay is not None
    if overlay is not None:
        print("Annotation IDs: 1 = Day cruiser; 2 = Kayak (fixed for every scenario)")

    color_modes = data.available_color_modes
    current_frame = start_frame
    color_index = 0
    visibility_index = 0
    bird_eye = False
    side_view = False
    before_plan = None
    before_point_size = None
    focused_vessel = -1
    playing = False
    last_frame_time = time.monotonic()
    vis = None
    cloud = None
    legend = None
    vessel_lines = []
    annotation_mode = False
    clustering_enabled = bool(cluster_variants)
    cluster_index = 0
    annotations = None
    editor = None
    mouse_edit = False
    measuring = False
    height_picks = []
    selection_3d = ScreenSelection()
    last_mouse = (0.0, 0.0)
    prepared_current = None
    cloud_points = None

    if show_lidar:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud()
        if overlay is not None:
            print("GNSS vessel outlines: " + ", ".join(v.name for v in overlay.vessels))
            print("Vessel contours: annotation-fitted heights when available | P: show/hide")
            for i, vessel in enumerate(overlay.vessels, 1):
                print(f"  vessel ID {vessel.vessel_id}: {vessel.kind} [{vessel.name}]")
            for vessel in overlay.vessels:
                bright = overlay.COLORS[(vessel.vessel_id - 1) % len(overlay.COLORS)]
                dim = tuple(c * 0.55 for c in bright)
                vessel_lines.append((o3d.geometry.LineSet(), o3d.geometry.LineSet(), bright, dim))
        if on_frame is None:
            from .colorbar import LegendWindow
            legend = LegendWindow()
            poll_action = legend.poll_action

    def set_line(lineset, coords, color, edges=None) -> None:
        if coords is None or len(coords) < 2:
            lineset.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            lineset.lines = o3d.utility.Vector2iVector(np.empty((0, 2), dtype=np.int32))
            lineset.colors = o3d.utility.Vector3dVector(np.empty((0, 3)))
            return
        coords = np.asarray(coords, dtype=np.float64)
        if edges is None:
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
                prisms = None
            else:
                if transform is None:
                    raise ValueError("Vessel outlines require frames/lidar_to_piren")
                outlines = overlay.outlines_lidar(frame_index, transform)
                z_bounds = annotated_vessel_z_bounds(frame_index)
                prisms = list(
                    overlay.prisms_lidar(
                        frame_index, transform, vessel_prism_height_m,
                        z_bounds=z_bounds,
                        forward_offsets_m=(
                            {2: KAYAK_CONTOUR_FORWARD_M}
                            if z_bounds is not None else None
                        ),
                    )
                )
        else:
            outlines = [(None, None)] * len(vessel_lines)
            prisms = None
        for i, ((hull_set, buffer_set, bright, dim), (hull, buffered)) in enumerate(
                zip(vessel_lines, outlines)):
            if bird_eye:
                if hull is not None:
                    hull = np.column_stack((hull[:, 1], hull[:, 0],
                                            np.full(len(hull), 0.02)))
                if buffered is not None and len(buffered):
                    buffered = np.column_stack((buffered[:, 1], buffered[:, 0],
                                                np.full(len(buffered), 0.02)))
            if prisms is not None:
                coords, edges = prisms[i]
                set_line(hull_set, coords, bright, edges)
            else:
                set_line(hull_set, hull, bright)
            set_line(buffer_set, None, dim)
            if vis is not None:
                vis.update_geometry(hull_set)
                vis.update_geometry(buffer_set)

    def saved_vessel_labels(frame_index, frame):
        """Read current-frame annotations even when the editor is not active.

        Unlike AnnotationStore.get(), this never creates or changes annotations.
        """
        if editor is not None and editor.index == frame_index and editor.labels is not None:
            return editor.labels

        def read_labels(h5):
            ds = h5.get(f"labels/{frame.source_index}")
            if ds is None:
                return None
            if (tuple(ds.shape) != frame.valid_return.shape
                    or int(ds.attrs.get("timestamp_ns", -1)) != frame.timestamp_ns
                    or ds.attrs.get("scan_sha256") != scan_hash(frame)):
                raise ValueError(
                    f"Saved vessel annotations do not match LiDAR frame "
                    f"{frame.source_index}"
                )
            return ds[:]

        if annotations is not None:
            return read_labels(annotations.file)
        if not hasattr(data, "path"):
            return None
        path = (Path(annotations_path) if annotations_path is not None
                else Path(data.path).with_suffix(".annotations.h5"))
        if not path.is_file():
            return None
        import h5py
        with h5py.File(path, "r") as h5:
            return read_labels(h5)

    def annotated_vessel_z_bounds(frame_index):
        """Return min/max PIREN z for *each* annotated vessel in this frame."""
        if overlay is None:
            return None
        frame = data[frame_index]
        labels = saved_vessel_labels(frame_index, frame)
        if labels is None:
            return None  # No annotations: retain the existing default outline.

        xyz = np.asarray(frame.xyz, dtype=np.float64)
        valid = (np.asarray(frame.valid_return, dtype=bool)
                 & np.isfinite(xyz).all(axis=-1))
        z_piren = xyz @ frame.lidar_to_piren[2, :3] + frame.lidar_to_piren[2, 3]

        bounds = []
        for vessel in overlay.vessels:
            mask = valid & (labels == vessel.vessel_id)
            if not np.any(mask):
                # Avoid an arbitrary 8-m-high kayak when this frame has no
                # annotated returns for that vessel.
                bounds.append(None)
                continue
            z = z_piren[mask]
            z0, z1 = float(np.min(z)), float(np.max(z))
            bounds.append((z0, max(z1, z0 + 0.1)))
        return bounds


    def side_elevation_camera() -> None:
        """Look side-on from the LiDAR-facing side of the vessel."""
        if vis is None or overlay is None or not overlay.vessels:
            return
        frame = data[current_frame]
        transform = frame.lidar_to_piren
        if transform is None:
            return
        idx = focused_vessel if focused_vessel >= 0 else 0
        vessel = overlay.vessels[idx]
        north, east, heading = vessel.states[current_frame]
        front = sensor_facing_side_front(transform, (north, east), heading)
        rotation = np.asarray(transform[:3, :3], dtype=np.float64)
        up = np.linalg.solve(rotation, np.array([0.0, 0.0, -1.0]))
        up -= front * np.dot(up, front)
        up /= np.linalg.norm(up)

        z_bounds = annotated_vessel_z_bounds(current_frame)
        z_ref = float(transform[2, 3])
        if z_bounds is not None and z_bounds[idx] is not None:
            z_ref = float(sum(z_bounds[idx]) / 2.0)
        target = np.array([north, east, z_ref, 1.0], dtype=np.float64)
        target_lidar = np.linalg.solve(transform, target)[:3]
        view = vis.get_view_control()
        view.set_front(front.tolist())
        view.set_up(up.tolist())
        view.set_lookat(target_lidar.tolist())

    def update_follow() -> None:
        if vis is None:
            return
        if side_view:
            side_elevation_camera()
            return
        if focused_vessel < 0:
            return
        frame = data[current_frame]
        center = overlay.center_xyz(
            focused_vessel, current_frame, frame.lidar_to_piren, bird_eye=bird_eye)
        vis.get_view_control().set_lookat(center)

    def clear_height_picks():
        for marker, _ in height_picks:
            vis.remove_geometry(marker, reset_bounding_box=False)
        height_picks.clear()

    def load_frame() -> None:
        nonlocal prepared_current, cloud_points
        clear_height_picks()
        frame = data[current_frame]
        cluster_summary = None
        if clustering_enabled:
            from clustering.preview import clustering_scan
            config_id, _, params, method = cluster_variants[cluster_index]
            prepared, result, singletons = clustering_scan(frame, method)
            settings = ", ".join(f"{key}={value}" for key, value in params.items())
            cluster_summary = (
                f"{cluster_index + 1}/{len(cluster_variants)} | {config_id}"
                + (f" | {settings}" if settings else "")
                + f"\nclusters={result.cluster_count} | singletons={singletons} "
                f"| runtime={result.runtime_s * 1000:.2f} ms"
            )
        else:
            prepared = display_scan(
                prepare_frame(frame, color_modes[color_index], include_filtered=annotation_mode),
                VISIBILITY_MODES[visibility_index],
            )
            if editor is not None and annotation_mode:
                editor.load(current_frame, frame)
                prepared = replace(prepared, colors=editor.colors(prepared))
        prepared_current = prepared
        if show_lidar:
            if bird_eye:
                if frame.lidar_to_piren is None:
                    raise ValueError("True bird's-eye view requires frames/lidar_to_piren")
                xyz = planar_xyz(prepared.xyz, frame.lidar_to_piren)
            else:
                xyz = prepared.xyz
            # Clustering inputs are read-only. Open3D needs a writable buffer.
            cloud_points = np.require(xyz, dtype=np.float64, requirements=["C", "W"])
            cloud.points = o3d.utility.Vector3dVector(cloud_points)
            cloud.colors = o3d.utility.Vector3dVector(prepared.colors)
            if vis is not None:
                vis.update_geometry(cloud)
            update_vessels(current_frame, frame.lidar_to_piren)
            update_follow()
        if on_frame is not None:
            on_frame(current_frame, prepared)
        if legend is not None:
            legend.show(prepared.color_scale, editor if annotation_mode else None,
                        annotations.completed_count() if annotations else 0, len(data),
                        prepared.visibility, cluster_info=cluster_summary)
        cluster_text = cluster_summary.replace("\n", " | ") if cluster_summary else None
        print(f"LiDAR frame {current_frame}/{len(data) - 1} "
              f"(source {frame.source_index}) | points={len(prepared.xyz)} "
              f"| {'BEV' if bird_eye else '3D'} | color={prepared.color_mode} "
              f"| visible={prepared.visibility} "
              f"| annotations={'proposal' if annotation_mode else 'off'} "
              f"| time={frame.timestamp_ns}"
              + (f" | {cluster_text}" if cluster_text else ""))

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
        nonlocal bird_eye, side_view, before_plan, before_point_size
        if not show_lidar:
            return False
        side_view = False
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
            update_follow()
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
            update_follow()
            print("View: true North/East bird's-eye (North up, East right)")
        return True

    def reset_view(_):
        nonlocal focused_vessel, side_view
        if show_lidar:
            side_view = False
            if focused_vessel >= 0:
                focused_vessel = -1
                print("Vessel follow: off")
            reframe()
            if bird_eye:
                plan_camera()
        return False

    def side_elevation(_):
        nonlocal side_view
        if not show_lidar or vis is None:
            return False
        if overlay is None or not overlay.vessels:
            print("Side elevation requires GNSS vessel trajectories")
            return False
        if data[current_frame].lidar_to_piren is None:
            print("Side elevation requires frames/lidar_to_piren")
            return False
        if bird_eye:
            toggle_plan(None)  # Return from flattened BEV to original 3D points.
        side_view = True
        side_elevation_camera()
        vessel = overlay.vessels[focused_vessel if focused_vessel >= 0 else 0]
        print(f"Side elevation: {vessel.kind} (press F to select vessel, R to reset)")
        return False

    def focus_vessel(_):
        nonlocal focused_vessel
        if overlay is None or not overlay.vessels or not show_lidar:
            print("No vessel trajectories available for follow")
            return False
        focused_vessel += 1
        if focused_vessel == len(overlay.vessels):
            focused_vessel = -1
            print("Vessel follow: off")
            return False
        frame = data[current_frame]
        if bird_eye:
            hull = list(overlay.outlines_piren(current_frame))[focused_vessel][0]
            hull = np.column_stack((hull[:, 1], hull[:, 0], np.zeros(len(hull))))
        else:
            hull = list(overlay.outlines_lidar(
                current_frame, frame.lidar_to_piren))[focused_vessel][0]
        diameter = float(np.ptp(np.asarray(hull[:-1]), axis=0).max())
        extent = cloud.get_axis_aligned_bounding_box().get_max_extent()
        update_follow()
        vis.get_view_control().set_zoom(min(0.8, (diameter + 2.0) / max(extent, 1.0)))
        print(f"Following vessel {overlay.vessels[focused_vessel].vessel_id}: "
              f"{overlay.vessels[focused_vessel].kind} (F: next / off)")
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
            selection_3d.reset()
            current_frame += 1
            load_frame()
            return True
        return False

    def previous_frame(_):
        nonlocal current_frame, playing
        playing = False
        if current_frame > 0:
            selection_3d.reset()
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
        if not clustering_enabled:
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

    def toggle_height(_):
        nonlocal measuring, playing
        if annotation_mode:
            print("Leave annotation mode before measuring height")
            return False
        if not measuring and data[current_frame].lidar_to_piren is None:
            print("Height measurement requires frames/lidar_to_piren")
            return False
        playing = False
        measuring = not measuring
        clear_height_picks()
        vis.register_mouse_button_callback(on_3d_button if measuring else None)
        vis.register_mouse_move_callback(on_3d_move if measuring else None)
        print("HEIGHT MEASUREMENT ON | Click two returns" if measuring else "HEIGHT MEASUREMENT OFF")
        return True

    def measure_height():
        params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        i = pick_return(cloud_points, params, last_mouse)
        if i is None:
            return False
        frame = data[current_frame]
        xyz = prepared_current.xyz[i]
        ring = frame.ring[prepared_current.row_indices[i], prepared_current.column_indices[i]]
        z = piren_z(xyz, frame.lidar_to_piren)
        if len(height_picks) == 2:
            clear_height_picks()
        marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.04)
        marker.translate(cloud_points[i])
        marker.paint_uniform_color([0, 0, 1] if height_picks else [1, 0, 0])
        vis.add_geometry(marker, reset_bounding_box=False)
        height_picks.append((marker, z))
        print(f"ring {ring} | LiDAR XYZ {xyz} | PIREN z {z:.3f} m")
        if len(height_picks) == 2:
            print(f"VERTICAL SEPARATION: {abs(z - height_picks[0][1]):.3f} m")
        return True

    def set_mouse_edit(enabled):
        nonlocal mouse_edit
        if not show_lidar or vis is None:
            return
        mouse_edit = bool(enabled)
        vis.register_mouse_button_callback(on_3d_button if mouse_edit else None)
        vis.register_mouse_move_callback(on_3d_move if mouse_edit else None)
        selection_3d.reset()
        print("3D mouse: " + ("annotation selection" if mouse_edit else "normal navigation"))

    def toggle_annotations(_):
        nonlocal annotation_mode, annotations, editor, playing, current_frame, clustering_enabled
        if overlay is None:
            print("Annotation proposals require GNSS vessel trajectories")
            return False
        if measuring:
            toggle_height(None)
        new_session = annotations is None
        if annotations is None:
            from pathlib import Path
            path = annotations_path or Path(data.path).with_suffix(".annotations.h5")
            annotations = AnnotationStore(path, data, overlay, migrate_vessel_ids=migrate_vessel_ids)
            editor = AnnotationEditor(annotations, overlay)
            print(f"Annotations: {path}")
        playing = False
        if clustering_enabled:
            clustering_enabled = False
            print("Clustering view disabled for annotation editing")
        annotation_mode = not annotation_mode
        if annotation_mode and new_session and annotations.status(int(annotations.source_indices[current_frame])) == "complete":
            next_index = annotations.next_unconfirmed(current_frame)
            if next_index is not None:
                current_frame = next_index
                print(f"Resuming at unconfirmed frame {current_frame + 1}/{len(data)}")
        if not annotation_mode and mouse_edit:
            set_mouse_edit(False)
        if annotation_client is not None:
            annotation_client.set_annotations(editor if annotation_mode else None)
        selection_3d.reset()
        load_frame()
        print("Annotations: " + ("editing enabled" if annotation_mode else "hidden"))
        if annotation_mode:
            print("T tool | V next vessel | X exclude | O background | H unannotated | "
                  "Y undo | G confirm/next (or reopen) | right: next/skip | L show/hide land | "
                  "Enter polygon | C cancel | M 3D mouse edit/navigation")
        return True

    def confirm_frame(_):
        nonlocal current_frame, playing
        if not annotation_mode or editor is None:
            print("Press N to enable annotations")
            return False
        playing = False
        if editor.status == "complete":
            editor.reopen()
        else:
            editor.confirm()
            following = annotations.next_unconfirmed(current_frame)
            if following is not None:
                current_frame = following
            else:
                print("No more pending frames ahead; use arrows to revisit earlier frames")
        selection_3d.reset()
        if annotation_client is not None:
            annotation_client.cancel_selection()
        load_frame()
        return True

    def toggle_mouse(_):
        if not annotation_mode or not show_lidar:
            print("Press N to enable annotations first")
            return False
        set_mouse_edit(not mouse_edit)
        return False

    def choose_tool(_):
        if annotation_mode:
            editor.cycle_tool()
            selection_3d.reset()
            if annotation_client is not None:
                annotation_client.cancel_selection()
        return False

    def choose_label(label):
        def action(_):
            if annotation_mode:
                editor.set_target(label)
                if annotation_client is not None:
                    annotation_client.refresh_overlay()
            return False
        return action

    def next_vessel(_):
        if annotation_mode:
            editor.next_vessel()
            if annotation_client is not None:
                annotation_client.refresh_overlay()
        return False

    def undo(_):
        if annotation_mode and editor.undo():
            load_frame()
            return True
        return False

    def cancel_selection(_):
        selection_3d.reset()
        if annotation_client is not None:
            annotation_client.cancel_selection()
        if show_lidar and vis is not None:
            load_frame()
        return False

    def paint_3d(vertices):
        if editor is None or prepared_current is None or cloud_points is None:
            return False
        pixels, visible = pinhole_pixels(
            cloud_points, vis.get_view_control().convert_to_pinhole_camera_parameters())
        chosen = selection_3d.mask(editor.tool, pixels, vertices) & visible
        if editor.paint(prepared_current, chosen):
            load_frame()
            return True
        return False

    def finish_polygon(_):
        if not annotation_mode:
            return False
        vertices = selection_3d.finish(editor.tool)
        if vertices is not None and show_lidar and vis is not None:
            paint_3d(vertices)
        if annotation_client is not None:
            annotation_client.finish_polygon()
        return False

    def preview_3d():
        if not mouse_edit or prepared_current is None or cloud_points is None:
            return False
        vertices = list(selection_3d.vertices)
        if not vertices:
            return False
        if editor.tool == "rectangle" and selection_3d.cursor is not None:
            vertices = [vertices[0], selection_3d.cursor]
        elif editor.tool == "polygon":
            if selection_3d.cursor is not None:
                vertices.append(selection_3d.cursor)
            if len(vertices) < 3:
                return False
        elif editor.tool == "brush" and selection_3d.cursor is not None:
            vertices.append(selection_3d.cursor)
        pixels, visible = pinhole_pixels(
            cloud_points, vis.get_view_control().convert_to_pinhole_camera_parameters())
        chosen = selection_3d.mask(editor.tool, pixels, vertices) & visible
        colors = prepared_current.colors.copy()
        colors[chosen] = (1.0, 1.0, 0.05)
        cloud.colors = o3d.utility.Vector3dVector(colors)
        return True

    def on_3d_button(_, button, action, mods):
        if button != 0:
            return False
        if measuring:
            return measure_height() if action == 1 else False
        if not mouse_edit or editor is None:
            return False
        if action == 1:
            selection_3d.press(editor.tool, *last_mouse)
            return preview_3d()
        if action == 0:
            vertices = selection_3d.finish(editor.tool, *last_mouse)
            if vertices is not None:
                return paint_3d(vertices)
        return False

    def on_3d_move(_, x, y):
        nonlocal last_mouse
        last_mouse = float(x), float(y)
        if mouse_edit and editor is not None:
            selection_3d.move(editor.tool, x, y)
            if selection_3d.vertices:
                return preview_3d()
        return False

    def toggle_clustering(_):
        nonlocal clustering_enabled, playing
        if annotation_mode:
            return cancel_selection(_)
        if not cluster_variants:
            print("Clustering unavailable: pass --clustering-config configs/dbscan.py")
            return False
        playing = False
        clustering_enabled = not clustering_enabled
        load_frame()
        print("Clustering view: " + ("on" if clustering_enabled else "off"))
        return True

    def cycle_cluster_config(direction):
        def action(_):
            nonlocal cluster_index, clustering_enabled, playing
            if annotation_mode or not cluster_variants:
                return False
            playing = False
            cluster_index = (cluster_index + direction) % len(cluster_variants)
            clustering_enabled = True
            load_frame()
            return True
        return action

    def cycle_visibility(_):
        nonlocal visibility_index
        if clustering_enabled:
            print("Clustering view always shows only non-land measurements")
            return False
        if not data[current_frame].classified:
            print("Land/non-land classification unavailable in this export")
            return False
        visibility_index = (visibility_index + 1) % len(VISIBILITY_MODES)
        print(f"LiDAR visibility: {VISIBILITY_MODES[visibility_index]} (display only)")
        load_frame()
        return True

    actions = {
        "left": previous_frame, "right": next_frame, "space": toggle_play,
        "b": toggle_plan, "r": reset_view, "f": focus_vessel, "i": cycle_color,
        "side": side_elevation, "height": toggle_height,
        "l": cycle_visibility, "p": toggle_vessels, "n": toggle_annotations,
        "m": toggle_mouse, "t": choose_tool, "v": next_vessel,
        "x": choose_label(-2), "o": choose_label(0), "h": choose_label(-1),
        "y": undo, "c": toggle_clustering, "g": confirm_frame, "enter": finish_polygon,
        "prev_config": cycle_cluster_config(-1), "next_config": cycle_cluster_config(1),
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
            elif action == "annotation_dirty":
                load_frame()
                geometry_changed = True
        if playing and time.monotonic() - last_frame_time >= 1.0 / fps:
            last_frame_time = time.monotonic()
            if current_frame < len(data) - 1:
                selection_3d.reset()
                current_frame += 1
                load_frame()
                geometry_changed = True
            else:
                playing = False
        return geometry_changed

    load_frame()
    if not show_lidar:
        try:
            while True:
                if animate() == "quit" or not camera_is_open():
                    break
                time.sleep(0.01)
        finally:
            if annotations is not None:
                annotations.close()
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
        if annotations is not None:
            annotations.close()


run_lidar_viewer = run_viewer
