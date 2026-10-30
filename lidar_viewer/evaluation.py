from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .annotation import SCHEMA, scan_hash
from .data import OrganizedLidarSequence, LidarFrame


@dataclass(frozen=True)
class GroundTruthFrame:
    frame_index: int
    frame: LidarFrame
    labels: np.ndarray
    mask: np.ndarray

    @property
    def source_index(self):
        return self.frame.source_index

    @property
    def timestamp_ns(self):
        return self.frame.timestamp_ns


def confirmed_frames(lidar_h5: str | Path, annotations_h5: str | Path, *,
                     retained_only=False):
    with OrganizedLidarSequence(lidar_h5) as scans, h5py.File(annotations_h5, "r") as ann:
        if ann.attrs.get("schema_version") != SCHEMA:
            raise ValueError("Expected full-frame annotation schema v2")
        source_indices = scans._file["frames/source_index"][:]
        if (not np.array_equal(ann["source_indices"][:], source_indices)
                or not np.array_equal(ann["source_timestamps_ns"][:], scans.timestamps)
                or tuple(ann.attrs["scan_shape"]) != (scans.height, scans.width)):
            raise ValueError("Annotation file does not match the processed LiDAR recording")
        for index, source_index in enumerate(source_indices):
            key = str(int(source_index))
            if key not in ann["labels"]:
                continue
            ds = ann["labels"][key]
            status = ds.attrs.get("status")
            confirmed = bool(ds.attrs.get("confirmed", False))
            if confirmed != (status == "complete"):
                raise ValueError(f"Confirmation status mismatch in frame {key}")
            if not confirmed:
                continue
            frame = scans[index]
            labels = ds[:]
            valid = frame.valid_return
            if (labels.shape != valid.shape
                    or ds.attrs["timestamp_ns"] != frame.timestamp_ns
                    or ds.attrs["scan_sha256"] != scan_hash(frame)
                    or key not in ann["valid_return"]
                    or not np.array_equal(ann["valid_return"][key][:], valid)
                    or np.any(labels[~valid] != -1)
                    or np.any(labels[valid] == -1)):
                raise ValueError(f"Invalid confirmed annotation for source frame {key}")
            use = (frame.retained if retained_only else
                   valid & np.isfinite(frame.xyz).all(axis=-1))
            yield GroundTruthFrame(index, frame, labels, use & (labels != -2))


def main():
    parser = argparse.ArgumentParser(description="Summarize confirmed annotation frames")
    parser.add_argument("lidar_h5", type=Path)
    parser.add_argument("annotations_h5", type=Path)
    parser.add_argument("--retained-only", action="store_true")
    args = parser.parse_args()
    n, counts = 0, np.zeros(3, dtype=np.int64)
    for gt in confirmed_frames(args.lidar_h5, args.annotations_h5,
                               retained_only=args.retained_only):
        n += 1
        counts += np.array([(gt.labels[gt.mask] == 0).sum(),
                            (gt.labels[gt.mask] == 1).sum(),
                            (gt.labels[gt.mask] == 2).sum()])
    print(f"Confirmed frames: {n}")
    print(f"Evaluable returns: background={counts[0]}, day cruiser={counts[1]}, kayak={counts[2]}")


if __name__ == "__main__":
    main()
