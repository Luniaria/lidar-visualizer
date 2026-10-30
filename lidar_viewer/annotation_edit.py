from __future__ import annotations

import numpy as np
from shapely import intersects_xy
from shapely.geometry import Polygon

from .annotation import AMBIGUOUS, UNANNOTATED, BACKGROUND, colored_points
from .vessel_ids import ID_TO_NAME

TOOLS = ("rectangle", "polygon", "brush")


class AnnotationEditor:
    def __init__(self, store, overlay):
        self.store = store
        self.overlay = overlay
        self.index = None
        self.frame = None
        self.labels = None
        self.tool = TOOLS[0]
        self.target = min(v.vessel_id for v in overlay.vessels)
        self.history = []
        self.status = "unreviewed"

    def load(self, index, frame):
        if self.index != index:
            self.labels = self.store.get(index, frame, self.overlay)
            self.index = index
            self.frame = frame
            self.status = self.store.status(frame.source_index)
            self.history.clear()

    def counts(self):
        if self.labels is None:
            return None
        valid = self.frame.valid_return
        labels = self.labels[valid]
        return {
            "points": int(valid.sum()),
            "vessel": int((labels > 0).sum()),
            "excluded": int((labels == AMBIGUOUS).sum()),
            "background": int((labels == BACKGROUND).sum()),
            "unannotated": int((labels == UNANNOTATED).sum()),
        }

    def confirm(self):
        if self.status == "complete":
            return False
        valid = self.frame.valid_return
        if np.any(valid & ~np.isfinite(self.frame.xyz).all(axis=-1)):
            raise ValueError("Cannot confirm real returns with invalid XYZ coordinates")
        labels = self.labels.copy()
        count = int((valid & (labels == UNANNOTATED)).sum())
        labels[valid & (labels == UNANNOTATED)] = BACKGROUND
        self.store.save(self.frame, labels, status="complete")
        self.labels = labels
        self.status = "complete"
        self.history.clear()
        print(f"Frame confirmed: {count} previously unlabeled returns set to background")
        return True

    def reopen(self):
        if self.status != "complete":
            return False
        self.status = "in_progress"
        self.store.save(self.frame, self.labels, status=self.status)
        self.history.clear()
        print("Frame reopened for editing; confirm again after corrections")
        return True

    def colors(self, scan):
        return colored_points(scan, self.labels)

    def set_target(self, label):
        if label not in (-2, -1, 0) and label not in {v.vessel_id for v in self.overlay.vessels}:
            return
        self.target = label
        print(f"Annotation label: {label}" + (
            f" ({ID_TO_NAME[label]})" if label > 0 else ""))

    def next_vessel(self):
        ids = [v.vessel_id for v in self.overlay.vessels]
        self.set_target(ids[(ids.index(self.target) + 1) % len(ids)] if self.target in ids else ids[0])

    def cycle_tool(self):
        self.tool = TOOLS[(TOOLS.index(self.tool) + 1) % len(TOOLS)]
        print(f"Annotation tool: {self.tool}")

    def paint(self, scan, chosen):
        if self.status == "complete":
            print("Frame is complete. Click Reopen (G) before editing")
            return False
        if chosen is None or not np.any(chosen):
            return False
        rows = scan.row_indices[chosen]
        cols = scan.column_indices[chosen]
        different = self.labels[rows, cols] != self.target
        if not different.any():
            return False
        self.history.append((self.labels.copy(), self.status))
        self.history = self.history[-20:]
        self.labels[rows[different], cols[different]] = self.target
        self.status = "in_progress"
        self.store.save(self.frame, self.labels, status=self.status)
        print(f"Labeled {different.sum()} points as {self.target}")
        return True

    def undo(self):
        if self.status == "complete":
            print("Frame is complete. Click Reopen (G) before editing")
            return False
        if not self.history:
            print("Nothing to undo in this frame")
            return False
        self.labels, self.status = self.history.pop()
        self.store.save(self.frame, self.labels, status=self.status)
        return True


class ScreenSelection:
    def __init__(self, radius=9.0):
        self.radius = radius
        self.vertices = []
        self.dragging = False
        self.cursor = None

    def reset(self):
        self.vertices.clear()
        self.dragging = False
        self.cursor = None

    def press(self, tool, x, y):
        pos = (float(x), float(y))
        self.cursor = pos
        if tool == "polygon":
            self.vertices.append(pos)
        else:
            self.vertices = [pos]
            self.dragging = True

    def move(self, tool, x, y):
        self.cursor = (float(x), float(y))
        if tool == "brush" and self.dragging:
            if np.linalg.norm(np.subtract(self.cursor, self.vertices[-1])) >= 2:
                self.vertices.append(self.cursor)

    def finish(self, tool, x=None, y=None):
        if tool == "polygon":
            if len(self.vertices) < 3:
                return None
        elif not self.dragging:
            return None
        elif x is not None:
            self.move(tool, x, y)
        result = list(self.vertices)
        if tool == "rectangle" and self.cursor is not None:
            result = [result[0], self.cursor]
        self.reset()
        return result

    def mask(self, tool, pixels, vertices):
        if not vertices or not len(pixels):
            return np.zeros(len(pixels), dtype=bool)
        p = np.asarray(pixels, dtype=np.float64)
        if tool == "rectangle":
            lo = np.minimum(vertices[0], vertices[-1])
            hi = np.maximum(vertices[0], vertices[-1])
            return ((p >= lo) & (p <= hi)).all(axis=1)
        if tool == "polygon":
            polygon = Polygon(vertices)
            if not polygon.is_valid or polygon.area == 0:
                print("Invalid polygon")
                return np.zeros(len(p), dtype=bool)
            return intersects_xy(polygon, p[:, 0], p[:, 1])
        selected = np.zeros(len(p), dtype=bool)
        for a, b in zip(vertices, vertices[1:]):
            a, b = np.asarray(a), np.asarray(b)
            d = b - a
            denom = float(d @ d)
            t = np.clip(((p - a) @ d) / denom, 0, 1) if denom else 0
            nearest = a + np.asarray(t)[..., None] * d
            selected |= ((p - nearest) ** 2).sum(axis=1) <= self.radius ** 2
        if len(vertices) == 1:
            selected |= ((p - vertices[0]) ** 2).sum(axis=1) <= self.radius ** 2
        return selected


def pinhole_pixels(xyz, parameters):
    points = np.asarray(xyz, dtype=np.float64)
    camera = points @ parameters.extrinsic[:3, :3].T + parameters.extrinsic[:3, 3]
    depth = camera[:, 2]
    visible = np.isfinite(camera).all(axis=1) & (depth > 1e-5)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    if visible.any():
        p = camera[visible] @ parameters.intrinsic.intrinsic_matrix.T
        pixels[visible] = p[:, :2] / p[:, 2, None]
    width, height = parameters.intrinsic.width, parameters.intrinsic.height
    visible &= ((pixels[:, 0] >= 0) & (pixels[:, 0] < width)
                & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    return pixels, visible
