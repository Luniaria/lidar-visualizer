"""Color scale legend for LiDAR displays."""
from __future__ import annotations

import cv2
import numpy as np

from .points import ColorScale

WINDOW = "LiDAR color scale"
HEIGHT = 100
WIDTH = 600
BG = (28, 29, 34)
REVIEW_WIDTH = 900
REVIEW_HEIGHT = 212


def format_value(value: float) -> str:
    return f"{value:.3g}" if abs(value) < 10000 else f"{value:,.0f}"


def render_colorbar(scale: ColorScale, width: int = WIDTH) -> np.ndarray:
    image = np.full((HEIGHT, width, 3), BG, dtype=np.uint8)
    if width < 200:
        return image
    title = scale.mode.capitalize()
    note = ("ring ID" if scale.mode == "ring" else
            "log; 2-98% per scan" if scale.mode in ("intensity", "ambient") else
            "2-98% per scan (clipped)")
    cv2.putText(image, f"{title}  |  {note}", (18, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

    left, right = 22, width - 22
    fractions = np.linspace(0, 1, right - left)
    values = scale.low + fractions * (scale.high - scale.low)
    if scale.mode == "ring":
        values = np.rint(values)
    rgb = scale.colors(values)
    bar = (np.clip(rgb, 0, 1)[:, ::-1] * 255).astype(np.uint8)
    image[37:61, left:right] = bar[np.newaxis, :, :]
    cv2.rectangle(image, (left, 37), (right - 1, 60), (180, 180, 180), 1)

    count = 5 if width >= 380 else 3
    for frac in np.linspace(0, 1, count):
        x = left + round(frac * (right - left - 1))
        val = scale.low + frac * (scale.high - scale.low)
        label = str(int(round(val))) if scale.mode == "ring" else format_value(val)
        cv2.line(image, (x, 62), (x, 68), (200, 200, 200), 1)
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        tx = max(0, min(width - size[0], x - size[0] // 2))
        cv2.putText(image, label, (tx, 85), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (230, 230, 230), 1, cv2.LINE_AA)
    return image


class LegendWindow:
    def __init__(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
        self.pending_action = None
        self.has_review = False
        self.undo_available = False
        cv2.setMouseCallback(WINDOW, self.on_mouse)

    def show(self, scale: ColorScale | None, editor=None, completed=0, total=0,
             visibility="all", cluster_info=None) -> None:
        self.has_review = editor is not None
        from .review_ui import can_undo
        self.undo_available = can_undo(editor)
        if editor is None:
            if cluster_info is not None:
                image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
                cv2.putText(image, "Clustering | non-land only | , / . to switch", (18, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
                for y, line in zip((51, 75), cluster_info.splitlines()):
                    cv2.putText(image, line, (18, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
            else:
                image = render_colorbar(scale)
            cv2.imshow(WINDOW, image)
            cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
            return
        from .review_ui import draw_review_controls
        image = np.full((REVIEW_HEIGHT, REVIEW_WIDTH, 3), BG, dtype=np.uint8)
        draw_review_controls(image, editor, completed, total, visibility)
        image[112:] = render_colorbar(scale, width=REVIEW_WIDTH)
        cv2.imshow(WINDOW, image)
        cv2.resizeWindow(WINDOW, REVIEW_WIDTH, REVIEW_HEIGHT)

    def on_mouse(self, event, x, y, flags, userdata):
        from .review_ui import hit_review_button, hit_skip_button, hit_undo_button
        if self.has_review and event == cv2.EVENT_LBUTTONDOWN:
            if hit_review_button(x, y):
                self.pending_action = "g"
            elif hit_skip_button(x, y):
                self.pending_action = "right"
            elif hit_undo_button(x, y) and self.undo_available:
                self.pending_action = "y"

    def poll_action(self) -> str | None:
        from .camera_sync import camera_key_action
        key = camera_key_action(cv2.waitKeyEx(1))
        if self.pending_action is not None:
            key, self.pending_action = self.pending_action, None
        return key

    def close(self) -> None:
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass
