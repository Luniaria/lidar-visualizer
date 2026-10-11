#!/usr/bin/env python3

from __future__ import annotations

import argparse
import colorsys
import time
from pathlib import Path

import h5py
import numpy as np
import open3d as o3d

from segmentation import segmented_cloud
from clustering import get_colors
from clustering.config import ClusteringConfig


LEFT_ARROW = 263
RIGHT_ARROW = 262
SPACE = 32
CLUSTER_KEY = ord("C")
SEGMENT_KEY = ord("S")


def ring_colors(rings: np.ndarray, n_rings: int) -> np.ndarray:
    colors = np.empty((len(rings), 3), dtype=np.float64)

    denominator = max(n_rings - 1, 1)

    for i, ring in enumerate(rings):
        t = ring / denominator
        hue = 0.68 * (1.0 - t)
        colors[i] = colorsys.hsv_to_rgb(
            hue,
            0.85,
            1.0,
        )

    return colors


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "h5",
        type=Path,
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Frame index to start at",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=5.0,
        help="Playback speed",
    )

    args = parser.parse_args()


    h5 = h5py.File(args.h5, "r")

    frame_keys = sorted(
        h5["frames"].keys()
    )

    if not frame_keys:
        raise RuntimeError(
            "No frames found"
        )

    if not 0 <= args.frame < len(frame_keys):
        raise IndexError(
            f"Frame {args.frame} outside valid range "
            f"0..{len(frame_keys)-1}"
        )


    current_frame = args.frame

    playing = False

    last_frame_time = time.monotonic()


    # Clustering state
    cluster_config = ClusteringConfig(
        enabled=False,
    )


    cloud = o3d.geometry.PointCloud()
    segmentation_enabled = False


    def load_frame(frame_index: int):

        key = frame_keys[frame_index]

        frame = h5["frames"][key]


        points = frame["organized_points"][:]

        status = frame["scan_status"][:]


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

        # ----------------------------------------------------
        # Update cloud
        # ----------------------------------------------------

        cloud.points = o3d.utility.Vector3dVector(
            xyz.astype(np.float64)
        )

        cloud.colors = o3d.utility.Vector3dVector(
            colors
        )


        if cluster_config.enabled:
            print(
                "Scanline clustering enabled"
            )


        print(
            f"Frame {frame_index}/{len(frame_keys)-1}"
            f" | points: {len(xyz)}"
        )


    load_frame(current_frame)


    vis = o3d.visualization.VisualizerWithKeyCallback()



    def sensor_view(vis):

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



    vis.create_window(
        width=1400,
        height=900,
    )


    vis.add_geometry(cloud)


    sensor_frame = (
        o3d.geometry.TriangleMesh
        .create_coordinate_frame(
            size=1.0,
            origin=[0.0, 0.0, 0.0],
        )
    )

    vis.add_geometry(sensor_frame)



    sensor_marker = (
        o3d.geometry.TriangleMesh
        .create_sphere(
            radius=0.2
        )
    )

    sensor_marker.compute_vertex_normals()

    sensor_marker.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    vis.add_geometry(sensor_marker)



    def toggle_segmentation(vis):
        nonlocal segmentation_enabled
        segmentation_enabled = not segmentation_enabled
        print('Segmentation:', 'ON' if segmentation_enabled else 'OFF')
        load_frame(current_frame)
        return True

    def toggle_clustering(vis):

        cluster_config.enabled = (
            not cluster_config.enabled
        )


        print(
            "Clustering:",
            "ON"
            if cluster_config.enabled
            else "OFF",
        )


        load_frame(current_frame)

        return True



    def next_frame(vis):

        nonlocal current_frame
        nonlocal playing


        playing = False


        if current_frame < len(frame_keys)-1:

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



    def animation(vis):

        nonlocal current_frame
        nonlocal playing
        nonlocal last_frame_time


        if not playing:
            return False


        now = time.monotonic()


        if now - last_frame_time < 1.0 / args.fps:
            return False


        last_frame_time = now


        if current_frame >= len(frame_keys)-1:

            playing = False

            print(
                "Reached final frame"
            )

            return False


        current_frame += 1

        load_frame(current_frame)


        return True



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


    try:

        vis.run()

    finally:

        vis.destroy_window()

        h5.close()



if __name__ == "__main__":
    main()