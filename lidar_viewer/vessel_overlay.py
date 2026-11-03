"""Display-only GNSS vessel hulls and buffers."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .vessel_ids import ID_TO_NAME, vessel_id

import numpy as np


def hull_body_points(extent_params: dict) -> np.ndarray:
    from scipy.interpolate import interp1d

    L = float(extent_params["L"])
    W = float(extent_params["W"])
    D = float(extent_params["D"])
    dangles = float(extent_params["dangles"])
    shape = extent_params["ship_type"]
    if min(L, W, dangles) <= 0 or not np.all(np.isfinite([L, W, D, dangles])):
        raise ValueError("Invalid dimensions/angular spacing in vessel metadata")
    angles = np.arange(0, 2 * np.pi, dangles)
    n = len(angles)

    if shape == "ellipsis":
        x = np.linspace(-L / 2, L / 2, n // 2)
        y = (W / 2) * np.sqrt(1 - (x / (L / 2)) ** 2)
        xx = np.concatenate([x, x[::-1]])
        yy = np.concatenate([y, -y])
        a = np.mod(np.arctan2(yy, xx), 2 * np.pi)
        r = np.hypot(xx, yy)
        order = np.argsort(a)
        radii = np.interp(angles, a[order], r[order])
    elif shape == "boxParabolicBow":
        if D <= 0:
            raise ValueError("boxParabolicBow requires a positive bow depth D")
        x = np.linspace(L / 2 - D, L / 2, n)
        y = -W / (2 * D**2) * (x - (L / 2 - D)) ** 2 + W / 2
        a = np.arctan2(y, x)
        r = np.hypot(x, y)
        theta1 = np.arctan2(W / 2, L / 2 - D)
        theta2 = np.arctan2(W, -L)
        radii = np.empty(n)
        for i in range(n):
            theta = abs(np.arctan2(np.sin(angles[i]), np.cos(angles[i])))
            if theta <= theta1:
                radii[i] = interp1d(a, r, kind="cubic")(theta)
            elif theta <= theta2:
                radii[i] = W / 2 / np.sin(theta)
            else:
                radii[i] = -L / 2 / np.cos(theta)
    else:
        raise ValueError(
            f"Unsupported hull type {shape!r}; only ellipsis/boxParabolicBow "
            "are implemented in this visualizer"
        )

    body = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return np.vstack([body, body[0]])


@dataclass(frozen=True)
class VesselState:
    name: str
    body: np.ndarray
    states: np.ndarray
    vessel_id: int
    kind: str


class VesselOverlay:
    """A read-only GNSS-hull overlay; does not alter LiDAR points or labels."""

    COLORS = ((0.05, 0.88, 0.98), (1., 0.63, 0.16), (0.64, 0.86, 0.36))

    def __init__(self, vessels: list[VesselState], *, buffer_m: float = 0.5):
        if not np.isfinite(buffer_m) or buffer_m < 0:
            raise ValueError("--vessel-buffer-m must be finite and >= 0")
        ids = [v.vessel_id for v in vessels]
        if len(ids) != len(set(ids)) or any(i not in ID_TO_NAME for i in ids):
            raise ValueError("Each known vessel identity may appear only once")
        self.vessels = sorted(vessels, key=lambda vessel: vessel.vessel_id)
        self.buffer_m = float(buffer_m)

    @classmethod
    def from_export(cls, lidar_h5: str | Path, n_frames: int,
                    *, trajectories_dir: str | Path | None = None,
                    buffer_m: float | None = None):
        """Read trajectories aligned with exported LiDAR frames."""
        import h5py
        import pandas as pd

        lidar_h5 = Path(lidar_h5)
        root = (Path(trajectories_dir) if trajectories_dir is not None
                else lidar_h5.parent / "Trajectories")
        if not root.is_dir():
            if trajectories_dir is not None:
                raise FileNotFoundError(f"Trajectories directory does not exist: {root}")
            return None
        directories = sorted(p for p in root.iterdir() if p.is_dir())
        if not directories:
            raise ValueError(f"Trajectories directory has no vessel subfolders: {root}")

        with h5py.File(lidar_h5, "r") as f:
            if "frames/lidar_to_piren" not in f:
                raise ValueError("Missing frames/lidar_to_piren; cannot overlay PIREN GNSS hulls")
            if f["frames/lidar_to_piren"].shape != (n_frames, 4, 4):
                raise ValueError("Invalid frames/lidar_to_piren dimensions")
            if buffer_m is None:
                metadata = f.get("metadata")
                buffer_m = (float(metadata.attrs.get("vessel_buffer_distance", 0.5))
                            if metadata is not None else 0.5)
                if buffer_m == 0 and (metadata is None or not metadata.attrs.get("classify_trajectories", False)):
                    buffer_m = 0.5
            sequence = str(f["metadata"].attrs.get("source_sequence", "")) if "metadata" in f else ""
            n_masks = (f["derived/trajectory_polygon_masks"].shape[1]
                       if "derived/trajectory_polygon_masks" in f else None)

        if n_masks is not None and n_masks != len(directories):
            raise ValueError(
                f"Export has {n_masks} trajectory masks but found {len(directories)} "
                f"trajectory folders in {root}; cannot verify vessel identity mapping"
            )
        vessels = []
        for directory in directories:
            meta_path = directory / "metadata.json"
            state_path = directory / "xkin.parquet"
            if not meta_path.is_file() or not state_path.is_file():
                raise FileNotFoundError(f"Incomplete GNSS trajectory export: {directory}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            df = pd.read_parquet(state_path)
            if not {"N", "E", "heading"}.issubset(df.columns):
                raise ValueError(f"Missing N/E/heading in {state_path}")
            if len(df) != n_frames:
                raise ValueError(
                    f"{directory.name}: {len(df)} trajectory states, but {n_frames} "
                    "LiDAR frames. Refusing to guess the frame alignment."
                )
            if "timestamp_ns" in df.columns:
                with h5py.File(lidar_h5, "r") as f:
                    actual = f["frames/source_timestamp_ns"][:]
                if not np.array_equal(df["timestamp_ns"].to_numpy(), actual):
                    raise ValueError(
                        f"{directory.name}: trajectory timestamps differ from LiDAR timestamps"
                    )
            identity, evidence = vessel_id(directory, meta, sequence)
            print(f"GNSS {directory.name}: ID {identity} {ID_TO_NAME[identity]} ({evidence})")
            body = hull_body_points(meta["extent_params"])
            states = df[["N", "E", "heading"]].to_numpy(dtype=np.float64)
            if not np.isfinite(states).all():
                raise ValueError(f"Non-finite vessel trajectory states: {state_path}")
            vessels.append(VesselState(directory.name, body, states, identity, ID_TO_NAME[identity]))
        return cls(vessels, buffer_m=buffer_m)

    def center_xyz(self, vessel_index: int, frame_index: int,
                   lidar_to_piren: np.ndarray, *, bird_eye: bool = False) -> np.ndarray:
        north, east = self.vessels[vessel_index].states[frame_index, :2]
        if bird_eye:
            return np.array([east, north, 0.0])
        transform = np.asarray(lidar_to_piren, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid lidar_to_piren matrix")
        piren = np.array([north, east, transform[2, 3], 1.0])
        return np.linalg.solve(transform, piren)[:3]

    def contour_in_piren(self, vessel_index: int, frame_index: int) -> np.ndarray:
        vessel = self.vessels[vessel_index]
        north, east, heading = vessel.states[frame_index]
        c, s = np.cos(heading), np.sin(heading)
        rotation = np.array([[c, -s], [s, c]])
        return vessel.body @ rotation.T + np.array([north, east])

    def outlines_piren(self, frame_index: int):
        """Yield hull and buffer in PIREN North/East."""
        for idx, _vessel in enumerate(self.vessels):
            hull = self.contour_in_piren(idx, frame_index)
            if self.buffer_m > 0:
                from shapely.geometry import Polygon
                buffered = np.asarray(
                    Polygon(hull).buffer(self.buffer_m).exterior.coords,
                    dtype=np.float64,
                )
            else:
                buffered = np.empty((0, 2), dtype=np.float64)
            yield hull, buffered

    def outlines_lidar(self, frame_index: int, lidar_to_piren: np.ndarray):
        """Yield horizontal footprints at the LiDAR sensor height."""
        transform = np.asarray(lidar_to_piren, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid lidar_to_piren matrix")
        inv = np.linalg.inv(transform)
        plane_z = float(transform[2, 3])
        for idx, _vessel in enumerate(self.vessels):
            xy = self.contour_in_piren(idx, frame_index)
            if self.buffer_m > 0:
                from shapely.geometry import Polygon
                outer = np.asarray(Polygon(xy).buffer(self.buffer_m).exterior.coords)
            else:
                outer = xy
            contours = []
            for coords in (xy, outer):
                piren = np.column_stack([coords, np.full(len(coords), plane_z),
                                         np.ones(len(coords))])
                lidar = piren @ inv.T
                contours.append(lidar[:, :3])
            yield tuple(contours)

    def prisms_lidar(self, frame_index: int, lidar_to_piren: np.ndarray,
                     height_m: float = 8.0):
        transform = np.asarray(lidar_to_piren, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid lidar_to_piren matrix")
        if not np.isfinite(height_m) or height_m <= 0:
            raise ValueError("Prism height must be positive and finite")
        inverse = np.linalg.inv(transform)
        depth = transform[2, 3]
        for i in range(len(self.vessels)):
            hull = self.contour_in_piren(i, frame_index)[:-1]
            n = len(hull)
            layers = []
            for d in (depth - height_m / 2, depth + height_m / 2):
                points = np.column_stack((hull, np.full(n, d), np.ones(n)))
                layers.append((points @ inverse.T)[:, :3])
            coords = np.vstack(layers)
            indices = np.arange(n, dtype=np.int32)
            edges = [np.column_stack((indices, (indices + 1) % n)),
                     np.column_stack((indices + n, (indices + 1) % n + n))]
            supports = np.unique(np.linspace(0, n - 1, min(n, 12), dtype=np.int32))
            edges.append(np.column_stack((supports, supports + n)))
            yield coords, np.vstack(edges)
