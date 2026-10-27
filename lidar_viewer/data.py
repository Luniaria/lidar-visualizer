"""Read organized LiDAR scans from MUT preprocessing export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

SCALAR_FIELDS = ("range", "intensity", "reflectivity", "ambient")

REQUIRED = (
    "scans/xyz", "scans/ring", "masks/valid_return", "masks/range_keep",
    "frames/source_index", "frames/source_timestamp_ns",
)


@dataclass(frozen=True)
class LidarFrame:
    xyz: np.ndarray                    # H x W x 3 in *native* LiDAR coordinates
    ring: np.ndarray                   # H x W
    valid_return: np.ndarray           # H x W
    range_keep: np.ndarray             # H x W (export preprocessing mask)
    timestamp_ns: int
    source_index: int
    lidar_to_piren: np.ndarray | None  # 4 x 4, required only in plan view
    range: np.ndarray | None = None
    intensity: np.ndarray | None = None
    reflectivity: np.ndarray | None = None
    ambient: np.ndarray | None = None
    environment_class: np.ndarray | None = None
    classified: bool = False

    @property
    def retained(self) -> np.ndarray:
        return self.valid_return & self.range_keep & np.isfinite(self.xyz).all(axis=-1)


class OrganizedLidarSequence:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        try:
            missing = [key for key in REQUIRED if key not in self._file]
            if missing:
                raise ValueError(f"Not an organized MUT lidar.h5; missing: {missing}")
            shape = self._file["scans/xyz"].shape
            if len(shape) != 4 or shape[-1] != 3:
                raise ValueError(f"Invalid scans/xyz shape: {shape}")
            self.count, self.height, self.width, _ = shape
            keys = ["scans/ring", "masks/valid_return", "masks/range_keep"]
            if "masks/environment_class" in self._file:
                keys.append("masks/environment_class")
            keys += [f"scans/{name}" for name in (*SCALAR_FIELDS, "range_raw")
                     if f"scans/{name}" in self._file]
            for key in keys:
                if self._file[key].shape != shape[:3]:
                    raise ValueError(f"Invalid {key} shape")
            for key in ("frames/source_index", "frames/source_timestamp_ns"):
                if self._file[key].shape != (self.count,):
                    raise ValueError(f"Invalid {key} shape")
            self.classified = bool(
                self._file["metadata"].attrs.get("classify_land_water", False)
            ) if "metadata" in self._file else False
            if self.classified and "masks/environment_class" not in self._file:
                raise ValueError("Missing masks/environment_class in classified export")
            if "frames/lidar_to_piren" in self._file and (
                self._file["frames/lidar_to_piren"].shape != (self.count, 4, 4)
            ):
                raise ValueError("Invalid frames/lidar_to_piren shape")
        except Exception:
            self.close()
            raise

    def __len__(self) -> int:
        return self.count

    @property
    def available_color_modes(self) -> tuple[str, ...]:
        return ("ring", *(name for name in SCALAR_FIELDS
                          if f"scans/{name}" in self._file or
                          (name == "range" and "scans/range_raw" in self._file)))

    @property
    def timestamps(self) -> np.ndarray:
        return np.asarray(self._file["frames/source_timestamp_ns"][:], dtype=np.int64)

    def __getitem__(self, index: int) -> LidarFrame:
        if not 0 <= index < len(self):
            raise IndexError(index)
        f = self._file
        channels = {}
        for name in SCALAR_FIELDS:
            key = "scans/range_raw" if name == "range" and "scans/range_raw" in f else f"scans/{name}"
            channels[name] = f[key][index] if key in f else None
        return LidarFrame(
            xyz=f["scans/xyz"][index],
            ring=f["scans/ring"][index],
            valid_return=f["masks/valid_return"][index],
            range_keep=f["masks/range_keep"][index],
            environment_class=(f["masks/environment_class"][index]
                               if self.classified else None),
            classified=self.classified,
            timestamp_ns=int(f["frames/source_timestamp_ns"][index]),
            source_index=int(f["frames/source_index"][index]),
            lidar_to_piren=(f["frames/lidar_to_piren"][index]
                            if "frames/lidar_to_piren" in f else None),
            **channels,
        )

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
