"""Binary LiDAR view: orange land, blue water and vessels."""
import numpy as np

LAND_COLOR = (0.85, 0.45, 0.10)
WATER_COLOR = (0.10, 0.50, 1.00)


def segmented_cloud(frame):
    """Return classified points, RGB colors, and per-dataset counts."""
    xyz_parts, rgb_parts, counts = [], [], {}
    names = ["land_points", "water_points"] + sorted(
        name for name in frame.keys()
        if name.startswith("vessel_") and name.endswith("_points")
    )
    for name in names:
        if name not in frame:
            continue
        points = np.asarray(frame[name][:], dtype=np.float64).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        counts[name] = len(points)
        if len(points):
            color = LAND_COLOR if name == "land_points" else WATER_COLOR
            xyz_parts.append(points)
            rgb_parts.append(np.tile(color, (len(points), 1)))
    if not xyz_parts:
        return np.empty((0, 3)), np.empty((0, 3)), counts
    return np.concatenate(xyz_parts), np.concatenate(rgb_parts), counts
