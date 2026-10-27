"""Camera projection and synchronization controls."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .camera_sync import (
    camera_key_action,
    find_official_sequence,
    left_camera_from_lidar,
    nearest_camera_match,
    verify_recording_timestamps,
)
from .points import PreparedScan
from .colorbar import render_colorbar

CAMERA_WINDOW = "Camera and LiDAR projection"
CAMERA_ACTIONS = ("camera_prev", "camera_nearest", "camera_next")


class CameraViewer:
    def __init__(self, data, dataset_root: Path, max_sync_ms: float = 50.0):
        if not np.isfinite(max_sync_ms) or max_sync_ms <= 0:
            raise ValueError("--max-sync-ms must be positive and finite")

        from maritime_urban_tracking import sequences as mut_sequences
        from maritime_urban_tracking.sequences import (
            homogeneous_multiplication,
            invert_transformation,
        )
        from maritime_urban_tracking.single_stereo_camera import StereoCamera

        name, sequence = find_official_sequence(data.timestamps)
        relative = Path(sequence.path_stereo_camera_left).relative_to(
            Path(mut_sequences.DATASET_FOLDER))
        camera_dir = Path(dataset_root) / relative
        if not camera_dir.is_dir():
            raise FileNotFoundError(f"MUT camera folder not found: {camera_dir}")
        print(f"Matched MUT recording: {name} | camera: {camera_dir}")
        self.stereo = StereoCamera(str(camera_dir))
        self.timestamps = np.asarray(self.stereo._timestamps, dtype=np.int64)
        self.max_delta_ns = int(max_sync_ms * 1e6)
        verify_recording_timestamps(data.timestamps, self.timestamps, self.max_delta_ns)
        self.transform = left_camera_from_lidar(sequence, invert_transformation)
        self.multiply = homogeneous_multiplication
        self.shift = 0
        self.last_scan: tuple[int, PreparedScan] | None = None

        cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CAMERA_WINDOW, 1200, 800)
        cv2.setMouseCallback(CAMERA_WINDOW, self.on_mouse)

    def on_frame(self, index: int, scan: PreparedScan) -> None:
        self.last_scan = index, scan
        self.update()

    def update(self) -> None:
        if self.last_scan is None:
            return
        frame_index, scan = self.last_scan
        nearest, nearest_delta = nearest_camera_match(self.timestamps, scan.timestamp_ns)
        selected = nearest + self.shift
        if not 0 <= selected < len(self.timestamps):
            print("Camera selection is outside the recording")
            return
        timestamp = int(self.timestamps[selected])
        delta_ns = timestamp - scan.timestamp_ns
        if self.shift == 0 and abs(nearest_delta) > self.max_delta_ns:
            width, height = self.stereo.image_shape_wh
            image_bgr = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(image_bgr, "No synchronized camera frame", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            if not self.stereo.set_timestamp(timestamp):
                raise RuntimeError("Camera timestamp lookup failed")
            image_rgb = self.stereo.get_left_image()
            image_rgb = (image_rgb.astype(np.float32) * 127.0 / 255.0
                         + 128.0).astype(np.uint8)
            if len(scan.xyz):
                camera_xyz = self.multiply(self.transform, scan.xyz)
                pixels, visible = self.stereo.project_onto_image(camera_xyz)
                pixels = np.asarray(pixels)
                visible = np.asarray(visible, dtype=bool)
                if len(visible) != len(scan.xyz) or len(pixels) != visible.sum():
                    raise RuntimeError("Projected point count / visibility mask mismatch")
                for pixel, rgb in zip(pixels, scan.colors[visible]):
                    x, y = (int(round(pixel[0])), int(round(pixel[1])))
                    cv2.circle(image_rgb, (x, y), 1,
                               tuple(int(c * 255) for c in rgb), -1, cv2.LINE_AA)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        label = (f"LiDAR {frame_index} | camera {selected} ({self.shift:+d}) "
                 f"| {scan.color_mode} | {scan.visibility} | dt={delta_ns / 1e6:+.1f} ms")
        if abs(delta_ns) > self.max_delta_ns:
            label += " [manual / out of tolerance]" if self.shift else " [no match]"
        cv2.putText(image_bgr, label, (18, image_bgr.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1, cv2.LINE_AA)
        self.draw_buttons(image_bgr)
        if scan.color_scale is not None:
            legend = render_colorbar(scan.color_scale, width=min(image_bgr.shape[1], 650))
            footer = np.full((legend.shape[0], image_bgr.shape[1], 3),
                             (28, 29, 34), dtype=np.uint8)
            footer[:, :legend.shape[1]] = legend
            image_bgr = np.vstack((image_bgr, footer))
        self.display_shape = image_bgr.shape[:2]
        cv2.imshow(CAMERA_WINDOW, image_bgr)

    @staticmethod
    def draw_buttons(image) -> None:
        h, w = image.shape[:2]
        if w < 350 or h < 70:
            return
        for i, label in enumerate(("J Previous", "U Nearest", "K Next")):
            x = w - 352 + i * 114
            cv2.rectangle(image, (x, 10), (x + 108, 43), (39, 44, 51), -1)
            cv2.rectangle(image, (x, 10), (x + 108, 43), (125, 135, 145), 1)
            cv2.putText(image, label, (x + 8, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.41, (255, 255, 255), 1, cv2.LINE_AA)

    def change_camera(self, action: str) -> None:
        if self.last_scan is None:
            return
        nearest, _ = nearest_camera_match(self.timestamps, self.last_scan[1].timestamp_ns)
        shift = (self.shift - 1 if action == "camera_prev" else
                 self.shift + 1 if action == "camera_next" else 0)
        if 0 <= nearest + shift < len(self.timestamps):
            self.shift = shift
            self.update()
        else:
            print("Beginning/end of camera recording")

    def on_mouse(self, event, x, y, flags, userdata) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self.last_scan is None:
            return
        width, height = self.stereo.image_shape_wh

        def hit(px, py):
            for i, action in enumerate(CAMERA_ACTIONS):
                x0 = width - 352 + i * 114
                if x0 <= px <= x0 + 108 and 10 <= py <= 43:
                    return action
            return None

        action = hit(x, y)
        if action is None:
            try:
                _, _, window_width, window_height = cv2.getWindowImageRect(CAMERA_WINDOW)
                if window_width > 0 and window_height > 0:
                    display_height, display_width = self.display_shape
                    action = hit(int(x * display_width / window_width),
                                 int(y * display_height / window_height))
            except (cv2.error, AttributeError):
                pass
        if action is not None:
            self.change_camera(action)

    def poll_action(self) -> str | None:
        action = camera_key_action(cv2.waitKeyEx(1))
        if action in CAMERA_ACTIONS:
            self.change_camera(action)
            return None
        return action

    def is_open(self) -> bool:
        try:
            return cv2.getWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def close(self) -> None:
        try:
            cv2.destroyWindow(CAMERA_WINDOW)
        except cv2.error:
            pass
