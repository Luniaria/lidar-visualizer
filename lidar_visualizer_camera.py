#!/usr/bin/env python3
"""Synchronized MUT camera projection."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from lidar_viewer.camera_sync import (
    camera_key_action,
    find_official_sequence,
    left_camera_from_lidar,
    nearest_camera_match,
    verify_recording_timestamps,
)
from lidar_viewer.data import OrganizedLidarSequence
from lidar_viewer.points import PreparedScan
from lidar_viewer.viewer import run_lidar_viewer

CAMERA_WINDOW = "Camera and LiDAR projection"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path, help="Processed MUT lidar.h5")
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Downloaded original MUT dataset root")
    parser.add_argument("--frame", type=int, default=0, help="Zero-based HDF5 frame")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max-sync-ms", type=float, default=50.0,
                        help="Maximum absolute timestamp difference for automatic pairing")
    args = parser.parse_args()
    if not np.isfinite(args.max_sync_ms) or args.max_sync_ms <= 0:
        parser.error("--max-sync-ms must be positive and finite")
    max_delta_ns = int(args.max_sync_ms * 1e6)

    from maritime_urban_tracking import sequences as mut_sequences
    from maritime_urban_tracking.sequences import (
        homogeneous_multiplication,
        invert_transformation,
    )
    from maritime_urban_tracking.single_stereo_camera import StereoCamera

    with OrganizedLidarSequence(args.h5) as data:
        name, sequence = find_official_sequence(data.timestamps)
        relative = Path(sequence.path_stereo_camera_left).relative_to(
            Path(mut_sequences.DATASET_FOLDER))
        camera_dir = args.dataset_root / relative
        if not camera_dir.is_dir():
            raise FileNotFoundError(f"MUT camera folder not found: {camera_dir}")
        print(f"Matched MUT recording: {name} | camera: {camera_dir}")
        stereo = StereoCamera(str(camera_dir))
        camera_timestamps = np.asarray(stereo._timestamps, dtype=np.int64)
        verify_recording_timestamps(data.timestamps, camera_timestamps, max_delta_ns)

        H_left_from_lidar = left_camera_from_lidar(sequence, invert_transformation)

        camera_shift = 0              # relative to nearest image for each scan
        last_scan: tuple[int, PreparedScan] | None = None

        cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CAMERA_WINDOW, 1200, 800)

        def draw_buttons(image):
            h, w = image.shape[:2]
            if w < 350 or h < 70:
                return
            for i, label in enumerate(("J Previous", "U Nearest", "K Next")):
                x = w - 352 + i * 114
                cv2.rectangle(image, (x, 10), (x + 108, 43), (39, 44, 51), -1)
                cv2.rectangle(image, (x, 10), (x + 108, 43), (125, 135, 145), 1)
                cv2.putText(image, label, (x + 8, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1,
                            cv2.LINE_AA)

        def update_camera():
            if last_scan is None:
                return
            frame_index, prepared = last_scan
            nearest_idx, nearest_delta = nearest_camera_match(
                camera_timestamps, prepared.timestamp_ns)
            selected = nearest_idx + camera_shift
            if not 0 <= selected < len(camera_timestamps):
                print("Camera selection is outside the recording")
                return
            timestamp = int(camera_timestamps[selected])
            delta_ns = timestamp - prepared.timestamp_ns
            if camera_shift == 0 and abs(nearest_delta) > max_delta_ns:
                w, h = stereo.image_shape_wh
                image_bgr = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(image_bgr, "No synchronized camera frame",
                            (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)
            else:
                if not stereo.set_timestamp(timestamp):
                    raise RuntimeError("Camera timestamp lookup failed")
                xyz_cam = homogeneous_multiplication(
                    H_left_from_lidar, prepared.xyz)
                image_pixels, visible = stereo.project_onto_image(xyz_cam)
                visible = np.asarray(visible, dtype=bool)
                image_pixels = np.asarray(image_pixels)
                if len(visible) != len(prepared.xyz) or len(image_pixels) != visible.sum():
                    raise RuntimeError("Projected point count / visibility mask mismatch")
                image_rgb = stereo.get_left_image()
                image_rgb = (image_rgb.astype(np.float32) * 127.0 / 255.0
                             + 128.0).astype(np.uint8)
                for pixel, rgb in zip(image_pixels, prepared.colors[visible]):
                    x, y = (int(round(pixel[0])), int(round(pixel[1])))
                    cv2.circle(image_rgb, (x, y), radius=1,
                               color=tuple(int(c * 255) for c in rgb),
                               thickness=-1, lineType=cv2.LINE_AA)
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            label = (f"LiDAR {frame_index} | camera {selected} "
                     f"({camera_shift:+d}) | dt={delta_ns / 1e6:+.1f} ms")
            if abs(delta_ns) > max_delta_ns:
                label += " [manual / out of tolerance]" if camera_shift else " [no match]"
            cv2.putText(image_bgr, label, (18, image_bgr.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1,
                        cv2.LINE_AA)
            draw_buttons(image_bgr)
            cv2.imshow(CAMERA_WINDOW, image_bgr)

        def on_lidar_frame(frame_index: int, scan: PreparedScan):
            nonlocal last_scan
            last_scan = (frame_index, scan)
            update_camera()

        def change_camera(action: str):
            nonlocal camera_shift
            if last_scan is None:
                return
            nearest, _ = nearest_camera_match(camera_timestamps, last_scan[1].timestamp_ns)
            candidate = (camera_shift - 1 if action == "camera_prev"
                         else camera_shift + 1 if action == "camera_next" else 0)
            if 0 <= nearest + candidate < len(camera_timestamps):
                camera_shift = candidate
                update_camera()
            else:
                print("Beginning/end of camera recording")

        def mouse_callback(event, x, y, flags, userdata):
            if event != cv2.EVENT_LBUTTONDOWN or last_scan is None:
                return
            w, h = stereo.image_shape_wh

            def hit(px, py):
                for i, action in enumerate(("camera_prev", "camera_nearest", "camera_next")):
                    x0 = w - 352 + i * 114
                    if x0 <= px <= x0 + 108 and 10 <= py <= 43:
                        return action
                return None

            action = hit(x, y)
            if action is None:
                try:
                    _wx, _wy, ww, wh = cv2.getWindowImageRect(CAMERA_WINDOW)
                    if ww > 0 and wh > 0:
                        action = hit(int(x * w / ww), int(y * h / wh))
                except (cv2.error, AttributeError):
                    pass
            if action is not None:
                change_camera(action)

        cv2.setMouseCallback(CAMERA_WINDOW, mouse_callback)

        def poll_camera_action() -> str | None:
            action = camera_key_action(cv2.waitKeyEx(1))
            if action is not None and action.startswith("camera_"):
                change_camera(action)
                return None
            return action

        try:
            run_lidar_viewer(
                data, start_frame=args.frame, fps=args.fps,
                on_frame=on_lidar_frame, poll_action=poll_camera_action,
                auxiliary_key_handlers={
                    ord("J"): lambda: change_camera("camera_prev"),
                    ord("K"): lambda: change_camera("camera_next"),
                    ord("U"): lambda: change_camera("camera_nearest"),
                },
            )
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
