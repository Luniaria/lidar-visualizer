"""Associate exported LiDAR timestamps with an official MUT stereo recording."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

OSLO_TIME = ZoneInfo("Europe/Oslo")


def find_official_sequence(frame_timestamps_ns: np.ndarray):
    from maritime_urban_tracking import sequences as mut_sequences

    timestamps = np.asarray(frame_timestamps_ns, dtype=np.int64)
    if not len(timestamps) or not np.all(np.diff(timestamps) > 0):
        raise ValueError("LiDAR timestamps must be nonempty and strictly increasing")
    entries = []
    for name in dir(mut_sequences):
        if not name.startswith((
            "SEQUENCE_MULTI_TARGET_",
            "SEQUENCE_SINGLE_TARGET_",
        )):
            continue
        sequence = getattr(mut_sequences, name)
        start_name = Path(sequence.path_lidar_and_ins).name
        try:
            start = datetime.strptime(start_name, "%Y-%m-%d-%H-%M-%S")
        except ValueError:
            continue
        start_ns = int(start.replace(tzinfo=OSLO_TIME).timestamp()) * 1_000_000_000
        entries.append((start_ns, name, sequence))
    entries.sort(key=lambda entry: entry[0])
    if not entries:
        raise RuntimeError("No official MUT multi-target sequences available")
    counts = []
    for i, (start, name, sequence) in enumerate(entries):
        end = (entries[i + 1][0] if i + 1 < len(entries)
               else start + 10 * 60 * 1_000_000_000)
        matching = int(np.count_nonzero((timestamps >= start) & (timestamps < end)))
        counts.append((matching, name, sequence))
    counts.sort(key=lambda item: item[0], reverse=True)
    if (counts[0][0] <= len(timestamps) // 2
            or (len(counts) > 1 and counts[0][0] == counts[1][0])):
        raise RuntimeError("Cannot unambiguously match LiDAR timestamps to a MUT recording")
    return counts[0][1], counts[0][2]


def left_camera_from_lidar(sequence, invert_transformation):
    """Exactly the MUT calibration chain; accepts the SDK inverse function."""
    lidar_from_right = invert_transformation(sequence.H_points_right_cam_from_lidar)
    return invert_transformation(
        lidar_from_right @ sequence.H_points_right_cam_from_left_cam
    )


def nearest_camera_match(camera_timestamps_ns: np.ndarray, timestamp_ns: int):
    timestamps = np.asarray(camera_timestamps_ns, dtype=np.int64)
    if not len(timestamps):
        raise ValueError("No camera timestamps")
    i = int(np.searchsorted(timestamps, timestamp_ns))
    options = [j for j in (i - 1, i) if 0 <= j < len(timestamps)]
    best = min(options, key=lambda j: abs(int(timestamps[j]) - timestamp_ns))
    return best, int(timestamps[best]) - int(timestamp_ns)


def verify_recording_timestamps(lidar_ns, camera_ns, max_delta_ns: int):
    """Reject obviously wrong recordings."""
    offsets = [nearest_camera_match(camera_ns, int(t))[1] for t in lidar_ns]
    good = sum(abs(delta) <= max_delta_ns for delta in offsets)
    print(f"Camera synchronization: {good}/{len(offsets)} scans within "
          f"{max_delta_ns / 1e6:g} ms")
    if good < 0.5 * len(offsets):
        raise RuntimeError("Camera recording does not match most LiDAR timestamps")


def camera_key_action(key: int) -> str | None:
    """Translate OpenCV-window keys to viewer/camera actions."""
    if key < 0:
        return None
    if key in (0x250000, 65361, 63234):
        return "left"
    if key in (0x270000, 65363, 63235):
        return "right"
    if key == 32:
        return "space"
    char = key & 0xff
    if ord("a") <= char <= ord("z"):
        char -= 32
    return {ord("B"): "b", ord("R"): "r", ord("1"): "point_1",
            ord("2"): "point_2", ord("3"): "point_3",
            ord("J"): "camera_prev", ord("K"): "camera_next",
            ord("U"): "camera_nearest", ord("I"): "i", ord("L"): "l",
            ord("P"): "p", ord("F"): "f", ord("N"): "n", ord("M"): "m",
            ord("T"): "t", ord("V"): "v", ord("X"): "x",
            ord("O"): "o", ord("H"): "h", ord("Y"): "y",
            ord("C"): "c", ord(","): "prev_config", ord("."): "next_config",
            ord("G"): "g", 13: "enter", 10: "enter",
            ord("Q"): "quit", 27: "quit"}.get(char)
