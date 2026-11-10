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
from .annotation_edit import ScreenSelection
from .review_ui import (draw_review_controls, hit_review_button, hit_skip_button,
                        hit_undo_button, can_undo)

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
        self.annotation_editor = None
        self.selection = ScreenSelection()
        self.pending_refresh = False
        self.pending_action = None
        self.projected_points = None
        self.projected_visible = None

        cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CAMERA_WINDOW, 1200, 800)
        cv2.setMouseCallback(CAMERA_WINDOW, self.on_mouse)

    def set_annotations(self, editor) -> None:
        self.annotation_editor = editor
        self.selection.reset()
        if self.last_scan is not None:
            self.refresh_overlay()

    def on_frame(self, index: int, scan: PreparedScan) -> None:
        if self.last_scan is not None and self.last_scan[0] != index:
            self.selection.reset()
        self.last_scan = index, scan
        self.update()

    def update(self) -> None:
        if self.last_scan is None:
            return
        frame_index, scan = self.last_scan
        self.projected_points = np.full((len(scan.xyz), 2), np.nan, dtype=np.float64)
        self.projected_visible = np.zeros(len(scan.xyz), dtype=bool)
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

            image = image_rgb.astype(np.float32)

            contrast = 1.10
            brightness = 1.00

            image = (image - 127.5) * contrast + 127.5
            image_rgb = np.clip(image * brightness, 0, 255).astype(np.uint8)
            if len(scan.xyz):
                camera_xyz = self.multiply(self.transform, scan.xyz)
                pixels, visible = self.stereo.project_onto_image(camera_xyz)
                pixels = np.asarray(pixels)
                visible = np.asarray(visible, dtype=bool)
                if len(visible) != len(scan.xyz) or len(pixels) != visible.sum():
                    raise RuntimeError("Projected point count / visibility mask mismatch")
                self.projected_points[visible] = pixels
                self.projected_visible = visible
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
        self.base_image = image_bgr
        self.refresh_overlay()

    def refresh_overlay(self):
        if not hasattr(self, "base_image") or self.last_scan is None:
            return
        scan = self.last_scan[1]
        image_bgr = self.base_image.copy()
        self.draw_annotation(image_bgr)
        if self.annotation_editor is not None:
            editor = self.annotation_editor
            draw_review_controls(image_bgr, editor,
                                 editor.store.completed_count(), len(editor.store.source_indices),
                                 scan.visibility)
            self.draw_buttons(image_bgr)
            if scan.environment_class is not None:
                self.draw_land_button(image_bgr, scan.visibility)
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

    @staticmethod
    def land_button_rect(width):
        return width - 181, 59, width - 18, 105

    @classmethod
    def draw_land_button(cls, image, visibility):
        x0, y0, x1, y1 = cls.land_button_rect(image.shape[1])
        cv2.rectangle(image, (x0, y0), (x1, y1), (44, 53, 64), -1)
        cv2.rectangle(image, (x0, y0), (x1, y1), (150, 160, 170), 1)
        label = "SHOW LAND (L)" if visibility == "non-land" else "HIDE LAND (L)"
        cv2.putText(image, label, (x0 + 8, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (255, 255, 255), 1, cv2.LINE_AA)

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

    def draw_annotation(self, image) -> None:
        editor = self.annotation_editor
        if editor is None:
            return
        pts = np.asarray(self.selection.vertices, dtype=np.int32)
        if not len(pts):
            return
        if editor.tool == "rectangle" and self.selection.cursor is not None:
            cv2.rectangle(image, tuple(pts[0]), tuple(map(int, self.selection.cursor)),
                          (0, 255, 255), 1)
        elif editor.tool == "polygon":
            if len(pts) > 1:
                cv2.polylines(image, [pts], False, (0, 255, 255), 1, cv2.LINE_AA)
            if self.selection.cursor is not None:
                cv2.line(image, tuple(pts[-1]), tuple(map(int, self.selection.cursor)),
                         (0, 255, 255), 1, cv2.LINE_AA)
        elif editor.tool == "brush":
            cv2.polylines(image, [pts], False, (0, 255, 255),
                          max(1, int(self.selection.radius * 2)))

    def edit_selection(self, vertices) -> None:
        if self.annotation_editor is None or self.last_scan is None:
            return
        pixels = self.projected_points
        if pixels is None:
            return
        mask = self.selection.mask(self.annotation_editor.tool, pixels, vertices)
        mask &= self.projected_visible
        if self.annotation_editor.paint(self.last_scan[1], mask):
            self.pending_refresh = True

    def finish_polygon(self) -> None:
        if self.annotation_editor is None or self.annotation_editor.tool != "polygon":
            return
        vertices = self.selection.finish("polygon")
        if vertices is not None:
            self.edit_selection(vertices)
        self.refresh_overlay()

    def cancel_selection(self) -> None:
        self.selection.reset()
        self.refresh_overlay()

    def on_mouse(self, event, x, y, flags, userdata) -> None:
        if self.last_scan is None:
            return
        def hit(px, py):
            w = self.stereo.image_shape_wh[0]
            for i, action in enumerate(CAMERA_ACTIONS):
                x0 = w - 352 + i * 114
                if x0 <= px <= x0 + 108 and 10 <= py <= 43:
                    return action
            return None

        width, height = self.stereo.image_shape_wh
        if self.display_shape[1] != width:
            x = int(x * width / self.display_shape[1])
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.annotation_editor is not None and self.last_scan[1].environment_class is not None:
                x0, y0, x1, y1 = self.land_button_rect(width)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.pending_action = "l"
                    return
            if self.annotation_editor is not None and hit_review_button(x, y):
                self.pending_action = "g"
                return
            if self.annotation_editor is not None and hit_skip_button(x, y):
                self.pending_action = "right"
                return
            if self.annotation_editor is not None and hit_undo_button(x, y):
                if can_undo(self.annotation_editor):
                    self.pending_action = "y"
                return
            action = hit(x, y)
            if action is not None:
                self.change_camera(action)
                return
        if self.annotation_editor is None or not (0 <= x < width and 112 <= y < height):
            return
        tool = self.annotation_editor.tool
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selection.press(tool, x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if not self.selection.vertices:
                return
            self.selection.move(tool, x, y)
        elif event == cv2.EVENT_LBUTTONUP and tool != "polygon":
            vertices = self.selection.finish(tool, x, y)
            if vertices is not None:
                self.edit_selection(vertices)
        else:
            return
        self.refresh_overlay()

    def poll_action(self) -> str | None:
        action = camera_key_action(cv2.waitKeyEx(1))
        if self.pending_action is not None:
            action, self.pending_action = self.pending_action, None
        if action in CAMERA_ACTIONS:
            self.change_camera(action)
            return None
        if action is None and self.pending_refresh:
            self.pending_refresh = False
            return "annotation_dirty"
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
