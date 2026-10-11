#!/usr/bin/env python3

from __future__ import annotations

import argparse
import colorsys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import h5py
import numpy as np
import open3d as o3d

from segmentation import segmented_cloud
from clustering import get_colors
from clustering.config import ClusteringConfig

from maritime_urban_tracking import sequences as mut_sequences
from maritime_urban_tracking.sequences import (
    homogeneous_multiplication,
    invert_transformation,
)

from maritime_urban_tracking.single_stereo_camera import StereoCamera


LEFT_ARROW = 263
RIGHT_ARROW = 262
SPACE = 32
CLUSTER_KEY = ord("C")
SEGMENT_KEY = ord("S")



# These are the official MUT sequence objects. We do not derive a camera
# recording from a processed HDF5 filename or a camera-directory guess.
OSLO_TIME = ZoneInfo("Europe/Oslo")


def find_official_sequence(frame_timestamps_ns: np.ndarray):
    """Identify which officially documented LiDAR recording contains this HDF5.

    MUT's play_all_together.py selects a Sequence manually. Here we identify
    that Sequence using the timestamps *inside* the processed LiDAR file and
    MUT's documented raw-LiDAR recording start times. The chosen Sequence
    supplies both the camera folder and the extrinsic calibration.

    This is a proposal, not a guarantee: verify_recording_timestamps() must
    additionally confirm real image trigger timestamps before any projection.
    """
    if not len(frame_timestamps_ns):
        raise ValueError("No LiDAR frame timestamps")
    if not np.all(np.diff(frame_timestamps_ns) > 0):
        raise ValueError("LiDAR timestamps are not strictly increasing")

    entries = []
    for attr in dir(mut_sequences):
        if not attr.startswith("SEQUENCE_MULTI_TARGET_"):
            continue
        seq = getattr(mut_sequences, attr)
        start_name = Path(seq.path_lidar_and_ins).name
        try:
            local_start = datetime.strptime(start_name, "%Y-%m-%d-%H-%M-%S")
        except ValueError:
            continue
        start_ns = int(local_start.replace(tzinfo=OSLO_TIME).timestamp()) * 1_000_000_000
        entries.append((start_ns, attr, seq))
    entries.sort(key=lambda row: row[0])

    # Compare all frame times to the original LiDAR recording intervals.
    # Bound the final interval too: if outside the documented recording dates,
    # fail rather than silently associating it with the last entry.
    if not entries:
        raise RuntimeError("No official MUT multi-target sequences are available")

    count = len(frame_timestamps_ns)
    candidates = []
    for i, (start_ns, attr, seq) in enumerate(entries):
        end_ns = entries[i + 1][0] if i + 1 < len(entries) else start_ns + 10 * 60 * 1_000_000_000
        within = int(np.count_nonzero(
            (frame_timestamps_ns >= start_ns) & (frame_timestamps_ns < end_ns)
        ))
        candidates.append((within, start_ns, attr, seq))

    candidates.sort(key=lambda c: c[0], reverse=True)
    best_count, _start_ns, best_attr, best_seq = candidates[0]
    second_count = candidates[1][0] if len(candidates) > 1 else 0

    if best_count <= count // 2 or best_count == second_count:
        first_local = datetime.fromtimestamp(int(frame_timestamps_ns[0]) / 1e9, OSLO_TIME)
        raise RuntimeError(
            f"Cannot unambiguously identify the original MUT LiDAR recording "
            f"from {count} frame timestamps (first: {first_local.isoformat()}). "
            "Refusing to guess a camera sequence."
        )
    return best_attr, best_seq


def nearest_camera_match(camera_timestamps_ns: np.ndarray, timestamp_ns: int):
    """Return (index, signed difference in ns) using exact integer arithmetic."""
    i = int(np.searchsorted(camera_timestamps_ns, timestamp_ns))
    candidates = []
    if i < len(camera_timestamps_ns):
        candidates.append(i)
    if i > 0:
        candidates.append(i - 1)
    if not candidates:
        raise ValueError("Camera folder contains no timestamped images")
    best = min(candidates, key=lambda k: abs(int(camera_timestamps_ns[k]) - timestamp_ns))
    return best, int(camera_timestamps_ns[best]) - timestamp_ns


def verify_recording_timestamps(frame_timestamps_ns, camera_timestamps_ns, max_delta_ns):
    """Fail closed on a wrong recording; per-frame rejection still applies."""
    offsets = np.array([
        nearest_camera_match(camera_timestamps_ns, int(t))[1]
        for t in frame_timestamps_ns
    ], dtype=np.int64)
    valid = np.abs(offsets) <= max_delta_ns
    matching = int(np.count_nonzero(valid))
    total = len(frame_timestamps_ns)
    print(f"Frame synchronization: {matching}/{total} scans within "
          f"{max_delta_ns / 1e6:.1f} ms of a camera trigger")
    if matching:
        print(f"Max |camera-LiDAR| of accepted pairs: "
              f"{np.max(np.abs(offsets[valid])) / 1e6:.3f} ms")
    if matching == 0:
        raise RuntimeError(
            "No LiDAR scan has a camera image within the timestamp tolerance. "
            "Refusing to display an unverified camera recording. "
            "Check the processed LiDAR timestamps and camera image files."
        )
    if matching < 0.5 * total:
        raise RuntimeError(
            f"Only {matching}/{total} LiDAR scans have an image within the "
            "timestamp tolerance. Likely incomplete or mismatched recording. "
            "Refusing to continue."
        )
    if matching != total:
        print(f"Warning: {total - matching} scans have no acceptable camera image; "
              "the camera view will be blank for those frames.")


def ring_colors(rings: np.ndarray, n_rings: int) -> np.ndarray:
    colors = np.empty((len(rings), 3), dtype=np.float64)

    denominator = max(n_rings - 1, 1)

    for i, ring in enumerate(rings):
        t = ring / denominator
        hue = 0.68 * (1.0 - t)
        colors[i] = colorsys.hsv_to_rgb(hue, 0.85, 1.0)

    return colors


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "h5",
        type=Path,
        help="Processed LiDAR HDF5 file",
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Root folder of the downloaded Maritime Urban Tracking dataset",
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="LiDAR frame to start at",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=5.0,
        help="Playback speed",
    )

    parser.add_argument(
        "--max-sync-ms", type=float, default=50.0,
        help="Maximum allowed absolute camera-LiDAR trigger difference in "
             "milliseconds (default 50). Unmatched frames are not projected.",
    )

    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError("--fps must be > 0")

    # ============================================================
    # LiDAR HDF5
    # ============================================================

    h5 = h5py.File(args.h5, "r")

    frame_keys = sorted(h5["frames"].keys())

    if not frame_keys:
        raise RuntimeError("No frames found in HDF5 file")

    if not 0 <= args.frame < len(frame_keys):
        raise IndexError(
            f"Frame {args.frame} outside valid range "
            f"0..{len(frame_keys) - 1}"
        )

    # ============================================================
    # Official MUT association, automatic from LiDAR frame timestamps.
    # No user-supplied sequence name and no dependence on HDF5 filenames.
    # ============================================================

    if not np.isfinite(args.max_sync_ms) or args.max_sync_ms <= 0:
        raise ValueError("--max-sync-ms must be a finite positive number")
    max_delta_ns = int(args.max_sync_ms * 1_000_000)

    frame_timestamps_ns = np.array([
        int(h5["frames"][key].attrs["timestamp_ns"]) for key in frame_keys
    ], dtype=np.int64)
    official_name, sequence = find_official_sequence(frame_timestamps_ns)
    dataset_subpath = Path(sequence.path_stereo_camera_left).relative_to(
        Path(mut_sequences.DATASET_FOLDER)
    )
    camera_dir = args.dataset_root / dataset_subpath
    if not camera_dir.is_dir():
        raise FileNotFoundError(
            f"Official MUT {official_name} camera folder not found: {camera_dir}"
        )
    print(f"Matched official MUT recording: {official_name}")
    print(f"Camera folder: {camera_dir}")
    stereo_camera_left = StereoCamera(str(camera_dir))
    camera_timestamps_ns = np.asarray(
        stereo_camera_left._timestamps, dtype=np.int64
    )
    if len(camera_timestamps_ns) == 0:
        raise RuntimeError(f"Camera recording has no paired images: {camera_dir}")
    verify_recording_timestamps(
        frame_timestamps_ns, camera_timestamps_ns, max_delta_ns
    )

    # Same extrinsic transformation chain as official play_all_together.py.
    H_points_lidar_from_right_cam = invert_transformation(
        sequence.H_points_right_cam_from_lidar
    )
    H_points_left_cam_from_lidar = invert_transformation(
        H_points_lidar_from_right_cam
        @ sequence.H_points_right_cam_from_left_cam
    )

    # ============================================================
    # State
    # ============================================================

    current_frame = args.frame
    playing = False
    last_frame_time = time.monotonic()

    # Clustering state. Parameters live in clustering/config.py, just like
    # in lidar_visualizer.py.
    cluster_config = ClusteringConfig(
        enabled=False,
    )

    cloud = o3d.geometry.PointCloud()
    segmentation_enabled = False

    # ============================================================
    # Camera display
    # ============================================================

    CAMERA_WINDOW = "MUT camera + LiDAR projection"

    cv2.namedWindow(
        CAMERA_WINDOW,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        CAMERA_WINDOW,
        1200,
        800,
    )

    def show_no_camera_frame(timestamp_ns: int):
        """
        The LiDAR recording starts slightly before the camera recording,
        so the first few LiDAR frames may have no corresponding image.
        """

        width, height = stereo_camera_left.image_shape_wh

        image = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        cv2.putText(
            image,
            "No camera frame within sync tolerance",
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            f"LiDAR timestamp: {timestamp_ns}",
            (50, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(CAMERA_WINDOW, image)
        cv2.waitKey(1)

    def update_camera(
        frame_index: int,
        timestamp_ns: int,
        xyz_lidar: np.ndarray,
        colors: np.ndarray,
    ):
        # Frame synchronization: nearest integer-nanosecond trigger,
        # with a hard maximum time error. Never silently show a wrong frame.
        index, delta_ns = nearest_camera_match(
            camera_timestamps_ns, int(timestamp_ns)
        )
        if abs(delta_ns) > max_delta_ns:
            show_no_camera_frame(timestamp_ns)
            return
        camera_timestamp_ns = int(camera_timestamps_ns[index])
        if not stereo_camera_left.set_timestamp(camera_timestamp_ns):
            raise RuntimeError("Internal camera timestamp lookup failed")
        timestamp_difference_ms = delta_ns / 1e6

        # --------------------------------------------------------
        # Transform LiDAR XYZ into left-camera frame.
        #
        # Same as MUT:
        #
        # pc_xyz_left_cam =
        #     homogeneous_multiplication(
        #         H_points_left_cam_from_lidar,
        #         pc_xyz_lidar
        #     )
        # --------------------------------------------------------

        xyz_left_camera = homogeneous_multiplication(
            H_points_left_cam_from_lidar,
            xyz_lidar,
        )

        # --------------------------------------------------------
        # Project onto camera image.
        #
        # This calls MUT's project_onto_image(), which internally
        # uses cv2.projectPoints with K_left and D_left.
        # --------------------------------------------------------

        image_points, visible_mask = (
            stereo_camera_left.project_onto_image(
                xyz_left_camera
            )
        )

        # --------------------------------------------------------
        # Read left image.
        #
        # MUT returns RGB.
        # --------------------------------------------------------

        image_rgb = stereo_camera_left.get_left_image()

        # Same brightening operation used in play_all_together.py
        image_rgb = (
            image_rgb.astype(np.float32)
            * 127.0 / 255.0
            + 128.0
        ).astype(np.uint8)

        # --------------------------------------------------------
        # Use exactly the same point colours as the LiDAR viewer.
        # This means pressing C changes both the 3-D point cloud and
        # the projected camera points to cluster colours.
        # --------------------------------------------------------

        visible_colors = colors[visible_mask]

        # image_rgb really is RGB here.
        # We therefore write RGB tuples into it first, and convert
        # to BGR only afterwards for cv2.imshow().
        for point, color in zip(
            image_points,
            visible_colors,
        ):
            x = int(round(point[0]))
            y = int(round(point[1]))

            color_255 = tuple(
                int(channel * 255)
                for channel in color
            )

            cv2.circle(
                image_rgb,
                (x, y),
                radius=2,
                color=color_255,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

        # --------------------------------------------------------
        # Add synchronization information
        # --------------------------------------------------------

        cv2.putText(
            image_rgb,
            f"LiDAR frame: {frame_index}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            image_rgb,
            f"camera - lidar: {timestamp_difference_ms:+.1f} ms",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # --------------------------------------------------------
        # OpenCV display expects BGR.
        # --------------------------------------------------------

        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR,
        )

        cv2.imshow(
            CAMERA_WINDOW,
            image_bgr,
        )

        cv2.waitKey(1)

    # ============================================================
    # Load one HDF5 LiDAR frame
    # ============================================================

    def load_frame(frame_index: int):
        key = frame_keys[frame_index]
        frame = h5["frames"][key]

        points = frame["organized_points"][:]
        status = frame["scan_status"][:]

        timestamp_ns = int(
            frame.attrs["timestamp_ns"]
        )

        # Retained measurements only.
        mask = status == 2

        rings, columns = np.nonzero(mask)

        xyz = points[rings, columns]

        # ----------------------------------------------------
        # Colouring
        # ----------------------------------------------------

        colors = get_colors(
            xyz,
            cluster_config,
        )

        if colors is None:
            colors = ring_colors(
                rings,
                points.shape[0],
            )

        if segmentation_enabled:
            xyz, colors, counts = segmented_cloud(frame)
            print('Segmentation counts:', counts)

        # Update Open3D cloud.
        cloud.points = o3d.utility.Vector3dVector(
            xyz.astype(np.float64)
        )

        cloud.colors = o3d.utility.Vector3dVector(
            colors
        )

        # Update synchronized camera.
        update_camera(
            frame_index=frame_index,
            timestamp_ns=timestamp_ns,
            xyz_lidar=xyz,
            colors=colors,
        )

        if cluster_config.enabled:
            print("Scanline clustering enabled")

        print(
            f"Frame {frame_index}/{len(frame_keys) - 1}"
            f" | points={len(xyz)}"
            f" | timestamp={timestamp_ns}"
        )

    # ============================================================
    # Initial frame
    # ============================================================

    load_frame(current_frame)

    # ============================================================
    # Open3D viewer
    # ============================================================

    vis = o3d.visualization.VisualizerWithKeyCallback()

    vis.create_window(
        window_name="LiDAR",
        width=1400,
        height=900,
    )

    vis.add_geometry(cloud)

    # Sensor coordinate frame at (0,0,0)
    sensor_frame = (
        o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=1.0,
            origin=[0.0, 0.0, 0.0],
        )
    )

    vis.add_geometry(sensor_frame)

    # Red sphere marking sensor position
    sensor_marker = (
        o3d.geometry.TriangleMesh.create_sphere(
            radius=0.2
        )
    )

    sensor_marker.compute_vertex_normals()

    sensor_marker.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    vis.add_geometry(sensor_marker)

    # ============================================================
    # Key callbacks
    # ============================================================

    def next_frame(vis):
        nonlocal current_frame
        nonlocal playing

        playing = False

        if current_frame < len(frame_keys) - 1:
            current_frame += 1
            load_frame(current_frame)

            return True

        return False

    def previous_frame(vis):
        nonlocal current_frame
        nonlocal playing

        playing = False

        if current_frame > 0:
            current_frame -= 1
            load_frame(current_frame)

            return True

        return False

    def toggle_segmentation(vis):
        nonlocal segmentation_enabled
        segmentation_enabled = not segmentation_enabled
        print('Segmentation:', 'ON' if segmentation_enabled else 'OFF')
        load_frame(current_frame)
        return True

    def toggle_clustering(vis):
        cluster_config.enabled = not cluster_config.enabled

        print(
            "Clustering:",
            "ON" if cluster_config.enabled else "OFF",
        )

        # Reload the current frame so that both Open3D and the camera
        # projection are recoloured consistently.
        load_frame(current_frame)

        return True

    def toggle_playback(vis):
        nonlocal playing
        nonlocal last_frame_time

        playing = not playing
        last_frame_time = time.monotonic()

        print(
            "Playing"
            if playing
            else "Paused"
        )

        return False

    def sensor_view(vis):
        """
        Put Open3D camera at LiDAR origin,
        looking along sensor +x.

        LiDAR coordinates:
            x = forward
            y = right
            z = down
        """

        view = vis.get_view_control()

        params = (
            view.convert_to_pinhole_camera_parameters()
        )

        params.extrinsic = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        view.convert_from_pinhole_camera_parameters(
            params,
            allow_arbitrary=True,
        )

        return False

    # ============================================================
    # Playback callback
    # ============================================================

    def animation(vis):
        nonlocal current_frame
        nonlocal playing
        nonlocal last_frame_time

        # Keep OpenCV camera window responsive.
        cv2.waitKey(1)

        if not playing:
            return False

        now = time.monotonic()

        if (
            now - last_frame_time
            < 1.0 / args.fps
        ):
            return False

        last_frame_time = now

        if current_frame >= len(frame_keys) - 1:
            playing = False
            print("Reached final frame")
            return False

        current_frame += 1

        load_frame(current_frame)

        return True

    # ============================================================
    # Register controls
    # ============================================================

    vis.register_key_callback(
        RIGHT_ARROW,
        next_frame,
    )

    vis.register_key_callback(
        LEFT_ARROW,
        previous_frame,
    )

    vis.register_key_callback(
        SPACE,
        toggle_playback,
    )

    vis.register_key_callback(SEGMENT_KEY, toggle_segmentation)

    vis.register_key_callback(
        CLUSTER_KEY,
        toggle_clustering,
    )

    vis.register_key_callback(
        ord("V"),
        sensor_view,
    )

    vis.register_animation_callback(
        animation
    )

    # ============================================================
    # Run
    # ============================================================

    try:
        vis.run()

    finally:
        vis.destroy_window()
        cv2.destroyAllWindows()
        h5.close()


if __name__ == "__main__":
    main()