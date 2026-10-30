from __future__ import annotations

import cv2

from .vessel_ids import ID_TO_NAME

CONFIRM_BUTTON = (18, 10, 213, 49)
SKIP_BUTTON = (225, 10, 348, 49)
UNDO_BUTTON = (360, 10, 473, 49)


def _hit(rect, x, y):
    x0, y0, x1, y1 = rect
    return x0 <= x <= x1 and y0 <= y <= y1


def hit_review_button(x, y):
    return _hit(CONFIRM_BUTTON, x, y)


def hit_skip_button(x, y):
    return _hit(SKIP_BUTTON, x, y)


def hit_undo_button(x, y):
    return _hit(UNDO_BUTTON, x, y)


def can_undo(editor):
    return editor is not None and editor.status != "complete" and bool(editor.history)


def draw_review_controls(image, editor, completed, total, visibility="all"):
    if editor is None or editor.labels is None:
        return
    height, width = image.shape[:2]
    if width < 720 or height < 120:
        return
    complete = editor.status == "complete"
    title = "REOPEN FRAME (G)" if complete else "CONFIRM FRAME (G)"
    cv2.rectangle(image, (0, 0), (width, 112), (25, 28, 33), -1)
    for rect, label, color in (
        (CONFIRM_BUTTON, title, (82, 65, 51) if complete else (52, 112, 48)),
        (SKIP_BUTTON, "NEXT / SKIP", (55, 63, 72)),
        (UNDO_BUTTON, "UNDO (Y)", (62, 87, 119) if can_undo(editor) else (47, 51, 57)),
    ):
        x0, y0, x1, y1 = rect
        cv2.rectangle(image, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(image, (x0, y0), (x1, y1), (170, 180, 190), 1)
        cv2.putText(image, label, (x0 + 8, y0 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    status = editor.status.replace("_", " ").upper()
    cv2.putText(image,
                f"Frame {editor.index + 1}/{total} | {status} | Confirmed {completed}/{total}",
                (487, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (140, 225, 150) if complete else (255, 255, 255), 1, cv2.LINE_AA)
    counts = editor.counts()
    cv2.putText(image,
                f"Vessel {counts['vessel']} | Ambiguous {counts['excluded']} | "
                f"Background {counts['background']} | Unlabeled {counts['unannotated']} | "
                f"Real returns {counts['points']}",
                (18, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (232, 235, 238), 1, cv2.LINE_AA)
    selected = ID_TO_NAME.get(editor.target, {
        -2: "Ambiguous", -1: "Unannotated", 0: "Background"
    }.get(editor.target, ""))
    land = "HIDDEN" if visibility == "non-land" else "VISIBLE"
    cv2.putText(image,
                f"1 Day cruiser | 2 Kayak | Selected {editor.target} {selected} | "
                f"{editor.tool} | Land {land} (L)",
                (18, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (180, 205, 240), 1, cv2.LINE_AA)
