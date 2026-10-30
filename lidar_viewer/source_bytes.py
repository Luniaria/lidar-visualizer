from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np

POINT = np.dtype({
    "names": ["x", "y", "z", "intensity", "t_raw", "reflectivity", "ring", "ambient", "range_raw"],
    "formats": ["<f4", "<f4", "<f4", "<f4", "<u4", "<u2", "<u2", "<u2", "<u4"],
    "offsets": [0, 4, 8, 16, 20, 24, 26, 28, 32],
    "itemsize": 48,
})


def read_bytes(path: str | Path, *, shape=(32, 1024)) -> np.ndarray:
    points = np.fromfile(path, dtype=POINT)
    if points.size != np.prod(shape):
        raise ValueError(f"Expected {np.prod(shape)} 48-byte records, got {points.size}")
    return points.reshape(shape)


def source_timestamp(bytes_path: str | Path) -> int:
    timestamp = re.match(r"\d{19}", Path(bytes_path).name)
    if timestamp is None:
        raise ValueError("Raw .bytes filename must start with its 19-digit source timestamp")
    return int(timestamp.group())


def match_frame(h5_path: str | Path, bytes_path: str | Path) -> int:
    timestamp = source_timestamp(bytes_path)
    with h5py.File(h5_path, "r") as f:
        positions = np.flatnonzero(f["frames/source_timestamp_ns"][:] == timestamp)
        if len(positions) != 1:
            raise ValueError("Source timestamp is not present in this .h5; cannot verify point order")
        index = int(positions[0])
        shape = f["scans/ring"].shape[1:]
        raw = read_bytes(bytes_path, shape=shape)
        comparisons = {
            "scans/xyz": np.stack((raw["x"], raw["y"], raw["z"]), axis=-1),
            **{f"scans/{name}": raw[name] for name in
               ("intensity", "t_raw", "reflectivity", "ring", "ambient", "range_raw")},
        }
        for key, original in comparisons.items():
            if key not in f:
                raise ValueError(f"Missing {key}; cannot verify all original point fields")
            if not np.array_equal(f[key][index], original, equal_nan=True):
                raise ValueError(f"Source-point mismatch at {key}, source index {int(f['frames/source_index'][index])}")
        if not np.array_equal(f["masks/valid_return"][index], raw["range_raw"] > 0):
            raise ValueError("Source valid-return mask differs from .bytes")
        return int(f["frames/source_index"][index])


def labels_for_bytes(annotations_path: str | Path, bytes_path: str | Path, *,
                     return_valid=False):
    timestamp = source_timestamp(bytes_path)
    with h5py.File(annotations_path, "r") as f:
        if f.attrs.get("schema_version") != "mut-point-annotations-v2":
            raise ValueError("Expected full-frame MUT annotation schema v2")
        positions = np.flatnonzero(f["source_timestamps_ns"][:] == timestamp)
        if len(positions) != 1:
            raise ValueError("Raw scan timestamp not present in annotation file")
        source_index = str(int(f["source_indices"][int(positions[0])]))
        if source_index not in f["labels"]:
            raise ValueError("Raw scan has not been annotated")
        ds = f["labels"][source_index]
        if ds.attrs.get("status") != "complete" or not bool(ds.attrs.get("confirmed", False)):
            raise ValueError("Only confirmed frames can be exported")
        labels = ds[:]
        shape = tuple(f.attrs["scan_shape"])
        if labels.shape != shape:
            raise ValueError("Annotation grid shape mismatch")
        if source_index not in f["valid_return"]:
            raise ValueError("Missing stored return-validity mask")
        stored_valid = f["valid_return"][source_index][:]
        expected_hash = ds.attrs["scan_sha256"]
    raw = read_bytes(bytes_path, shape=shape)
    raw_valid = raw["range_raw"] > 0
    if not np.array_equal(raw_valid, stored_valid):
        raise ValueError("Raw scan return-validity mask does not match annotations")
    import hashlib
    digest = hashlib.sha256()
    for array in (np.stack((raw["x"], raw["y"], raw["z"]), axis=-1),
                  raw["ring"], raw_valid):
        digest.update(np.ascontiguousarray(array).tobytes())
    if digest.hexdigest() != expected_hash:
        raise ValueError("Raw scan point ordering or geometry differs from annotations")
    if np.any(labels[~raw_valid] != -1) or np.any(labels[raw_valid] == -1):
        raise ValueError("Confirmed scan contains missing or unannotated real returns")
    return (labels, stored_valid) if return_valid else labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify original MUT scans or export raw-order labels")
    actions = parser.add_subparsers(dest="action", required=True)
    verify = actions.add_parser("verify")
    verify.add_argument("h5", type=Path)
    verify.add_argument("bytes", type=Path)
    export = actions.add_parser("export")
    export.add_argument("annotations", type=Path)
    export.add_argument("bytes", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "verify":
            source_index = match_frame(args.h5, args.bytes)
            print(f"Verified original point order and channels for source frame {source_index}")
        else:
            labels, valid = labels_for_bytes(args.annotations, args.bytes, return_valid=True)
            output = args.output if args.output.suffix == ".npy" else Path(str(args.output) + ".npy")
            np.save(output, labels)
            valid_path = output.with_name(output.stem + ".valid.npy")
            np.save(valid_path, valid)
            from .vessel_ids import ID_TO_NAME
            info = {
                "source_timestamp_ns": source_timestamp(args.bytes),
                "shape": list(labels.shape),
                "point_order": "raw .bytes record order, row-major",
                "valid_return": "original .bytes range_raw > 0",
                "valid_mask_file": valid_path.name,
                "evaluation_mask": "confirmed frame AND valid_return AND label != -2",
                "labels": {"-2": "ambiguous", "-1": "empty cell (confirmed frames); unannotated elsewhere",
                           "0": "background", **{str(i): n for i, n in ID_TO_NAME.items()}},
            }
            Path(str(output) + ".json").write_text(json.dumps(info, indent=2) + "\n")
            print(f"Saved raw-order labels, validity mask, and metadata: {output}")
    except ValueError as exc:
        parser.error(str(exc))
