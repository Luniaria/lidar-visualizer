#!/usr/bin/env python3

from __future__ import annotations

import argparse
import colorsys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import open3d as o3d

from clustering import get_colors
from clustering.config import ClusteringConfig

from maritime_urban_tracking.sequences import (
    SEQUENCE_MULTI_TARGET_PASS_1,
    homogeneous_multiplication,
    invert_transformation,
)
from maritime_urban_tracking.single_stereo_camera import StereoCamera


LEFT_ARROW = 263
RIGHT_ARROW = 262
SPACE = 32
CLUSTER_KEY = ord("C")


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
    # Camera
    #
    # From MUT sequences.py:
    #
    # SEQUENCE_MULTI_TARGET_PASS_1:
    #
    # 2024-07-19 Multi target/
    #     images/
    #         2024-07-19-09-37-01_SN46650164
    #
    # We construct the path ourselves because MUT's sequences.py
    # has DATASET_FOLDER hard-coded to the original author's machine.
    # ============================================================

    camera_dir = (
        args.dataset_root
        / "2024-07-19 Multi target"
        / "images"
        / "2024-07-19-09-37-01_SN46650164"
    )

    if not camera_dir.exists():
        raise FileNotFoundError(
            f"Camera folder does not exist:\n{camera_dir}"
        )

    print(f"Camera folder: {camera_dir}")

    stereo_camera_left = StereoCamera(str(camera_dir))

    # ============================================================
    # Calibration
    #
    # This is the same transform chain used in
    # MUT examples/play_all_together.py.
    # ============================================================

    sequence = SEQUENCE_MULTI_TARGET_PASS_1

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
            "No camera frame available",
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
        # --------------------------------------------------------
        # Same idea as MUT play_all_together.py:
        #
        # timestamp = lidar.get_timestamp()
        # stereo_camera_left.set_timestamp(timestamp)
        # --------------------------------------------------------

        success = stereo_camera_left.set_timestamp(
            timestamp_ns
        )

        if not success:
            show_no_camera_frame(timestamp_ns)
            return

        camera_timestamp_ns = int(
            stereo_camera_left.get_timestamp()
        )

        timestamp_difference_ms = (
            camera_timestamp_ns - timestamp_ns
        ) * 1e-6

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