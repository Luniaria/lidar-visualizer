from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from shapely import intersects_xy
from shapely.geometry import Polygon

from .vessel_ids import ID_TO_NAME

AMBIGUOUS = -2
UNANNOTATED = -1
BACKGROUND = 0
SCHEMA = "mut-point-annotations-v2"
STATES = ("unreviewed", "in_progress", "complete")
VESSEL_COLORS = np.array([
    [1.0, 0.08, 0.56],
    [0.00, 0.80, 0.85],
    [0.75, 0.18, 1.0],
    [0.12, 1.0, 0.45],
], dtype=np.float64)


def proposal(frame, overlay, frame_index: int) -> np.ndarray:
    labels = np.full(frame.valid_return.shape, UNANNOTATED, dtype=np.int16)
    valid = frame.valid_return & np.isfinite(frame.xyz).all(axis=-1)
    if not valid.any():
        return labels
    if frame.lidar_to_piren is None:
        raise ValueError("Cannot propose vessels without frames/lidar_to_piren")
    xyz = frame.xyz[valid].astype(np.float64)
    ne = xyz @ frame.lidar_to_piren[:2, :3].T + frame.lidar_to_piren[:2, 3]
    selected = np.full(len(xyz), UNANNOTATED, dtype=np.int16)
    for index, vessel in enumerate(overlay.vessels):
        vessel_id = vessel.vessel_id
        hull = Polygon(overlay.contour_in_piren(index, frame_index))
        if not hull.is_valid:
            raise ValueError(f"Invalid hull for vessel {vessel_id}")
        inside = intersects_xy(hull, ne[:, 0], ne[:, 1])
        overlap = inside & (selected != UNANNOTATED)
        selected[inside & ~overlap] = vessel_id
        selected[overlap] = AMBIGUOUS
    labels[valid] = selected
    return labels


def colored_points(prepared, labels: np.ndarray) -> np.ndarray:
    colors = prepared.colors.copy()
    displayed = labels[prepared.row_indices, prepared.column_indices]
    for vessel_id in np.unique(displayed[displayed > 0]):
        colors[displayed == vessel_id] = VESSEL_COLORS[(vessel_id - 1) % len(VESSEL_COLORS)]
    colors[displayed == AMBIGUOUS] = (0.5, 0.5, 0.5)
    return colors


def scan_hash(frame) -> str:
    digest = hashlib.sha256()
    for array in (frame.xyz, frame.ring, frame.valid_return):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class AnnotationStore:
    def __init__(self, path: str | Path, data, overlay, *, migrate_vessel_ids=False):
        if overlay is None or not overlay.vessels:
            raise ValueError("Annotations require GNSS vessel trajectories")
        self.path = Path(path)
        if self.path.resolve() == Path(data.path).resolve():
            raise ValueError("Annotations must not overwrite the source .h5")
        self.data = data
        self.names = {v.vessel_id: v.name for v in overlay.vessels}
        self.ids = set(self.names)
        self.file = h5py.File(self.path, "a")
        try:
            timestamps = np.asarray(data.timestamps, dtype=np.int64)
            indices = np.asarray(data._file["frames/source_index"][:], dtype=np.int64)
            self.source_indices = indices
            if np.unique(indices).size != len(indices):
                raise ValueError("Duplicate source indices in .h5")
            if self.file.attrs.get("schema_version") is None:
                if len(self.file):
                    raise ValueError("Annotation file has no recognized schema")
                self.file.attrs["schema_version"] = SCHEMA
                self.file.attrs["point_order"] = "row_major_32x1024_verify_against_original_bytes"
                self.file.attrs["labels"] = "-2:exclude, -1:unannotated, 0:background, 1+:vessel"
                self.file.attrs["vessel_ids_json"] = json.dumps(self.names)
                self.file.attrs["vessel_classes_json"] = json.dumps(ID_TO_NAME)
                self.file.attrs["source_sequence"] = str(data._file["metadata"].attrs.get("source_sequence", "")) if "metadata" in data._file else ""
                self.file.attrs["source_h5_name"] = data.path.name
                self.file.create_dataset("source_timestamps_ns", data=timestamps)
                self.file.create_dataset("source_indices", data=indices)
                self.file.attrs["scan_shape"] = (data.height, data.width)
                self.file.require_group("labels")
                self.file.require_group("valid_return")
                self.file.flush()
            else:
                if (self.file.attrs["schema_version"] != SCHEMA
                        or not np.array_equal(self.file["source_indices"][:], indices)
                        or not np.array_equal(self.file["source_timestamps_ns"][:], timestamps)
                        or tuple(self.file.attrs["scan_shape"]) != (data.height, data.width)):
                    raise ValueError("Annotation file uses an incompatible schema or scan sequence. "
                                     "Start a new annotation file for full-frame review.")
                old = json.loads(self.file.attrs["vessel_ids_json"])
                new = {str(i): n for i, n in self.names.items()}
                if old != new:
                    if not migrate_vessel_ids:
                        raise ValueError(
                            f"Stored vessel IDs {old} differ from fixed IDs {new}. "
                            "Use --migrate-vessel-ids to back up and remap this annotation file."
                        )
                    self._migrate_ids(old, new)
                classes = self.file.attrs.get("vessel_classes_json")
                if classes is not None and json.loads(classes) != {str(i): n for i, n in ID_TO_NAME.items()}:
                    raise ValueError("Vessel class definitions differ from fixed global IDs")
                self.file.attrs["vessel_classes_json"] = json.dumps(ID_TO_NAME)
                self.file.flush()
            self.file.require_group("valid_return")
            self._completed = {
                int(index) for index in indices if self.status(int(index)) == "complete"
            }
        except Exception:
            self.file.close()
            raise

    def _migrate_ids(self, old: dict, new: dict) -> None:
        if (len(set(old.values())) != len(old)
                or set(old.values()) != set(new.values())):
            raise ValueError(f"Cannot safely migrate vessel IDs: old={old}, new={new}")
        mapping = {int(i): int(next(j for j, name in new.items() if name == folder))
                   for i, folder in old.items()}
        group = self.file["labels"]
        for ds in group.values():
            if np.any((ds[:] > 0) & ~np.isin(ds[:], list(mapping))):
                raise ValueError("Annotation contains unknown vessel ID; refusing migration")
        backup = self.path.with_name(self.path.name + ".before-id-migration.bak")
        if backup.exists():
            raise FileExistsError(f"Migration backup already exists: {backup}")
        self.file.flush()
        self.file.close()
        shutil.copy2(self.path, backup)
        self.file = h5py.File(self.path, "a")
        for ds in self.file["labels"].values():
            labels = ds[:]
            remapped = labels.copy()
            for old_id, new_id in mapping.items():
                remapped[labels == old_id] = new_id
            ds[:] = remapped
        self.file.attrs["vessel_ids_json"] = json.dumps(new)
        self.file.flush()
        print(f"Remapped existing annotations {mapping}; backup: {backup}")

    def status(self, source_index: int) -> str:
        group = self.file["labels"]
        name = str(source_index)
        if name not in group:
            return "unreviewed"
        ds = group[name]
        state = ds.attrs.get("status")
        if state not in STATES:
            raise ValueError(f"Invalid annotation status: {state}")
        if bool(ds.attrs.get("confirmed", False)) != (state == "complete"):
            raise ValueError(f"Confirmation/status mismatch for scan {name}")
        return str(state)

    def completed_count(self) -> int:
        return len(self._completed)

    def next_unconfirmed(self, frame_index: int) -> int | None:
        for index in range(frame_index + 1, len(self.source_indices)):
            if self.status(int(self.source_indices[index])) != "complete":
                return index
        return None

    def get(self, frame_index: int, frame, overlay) -> np.ndarray:
        name = str(frame.source_index)
        if name not in self.file["labels"]:
            labels = proposal(frame, overlay, frame_index)
            self.save(frame, labels, status="unreviewed")
            return labels
        dataset = self.file["labels"][name]
        if (tuple(dataset.shape) != frame.valid_return.shape
                or int(dataset.attrs["timestamp_ns"]) != frame.timestamp_ns
                or dataset.attrs["scan_sha256"] != scan_hash(frame)):
            raise ValueError(f"Annotation/source mismatch for scan {name}")
        labels = dataset[:]
        if np.any(labels[~frame.valid_return] != UNANNOTATED):
            labels[~frame.valid_return] = UNANNOTATED
            self.save(frame, labels, status=self.status(frame.source_index))
        elif name not in self.file["valid_return"]:
            self.file["valid_return"].create_dataset(
                name, data=frame.valid_return, compression="gzip", compression_opts=4)
            self.file.flush()
        elif not np.array_equal(self.file["valid_return"][name][:], frame.valid_return):
            raise ValueError(f"Validity mask/source mismatch for scan {name}")
        return labels

    def save(self, frame, labels: np.ndarray, *, status: str = "in_progress") -> None:
        if status not in STATES:
            raise ValueError(f"Invalid status: {status}")
        if labels.shape != frame.valid_return.shape or labels.dtype != np.int16:
            raise ValueError("Invalid annotation label grid")
        if np.any((labels > 0) & ~np.isin(labels, list(self.ids))) or np.any(labels < AMBIGUOUS):
            raise ValueError("Out-of-range annotation vessel ID")
        valid = frame.valid_return
        if np.any(labels[~valid] != UNANNOTATED):
            raise ValueError("Empty scan cells must stay -1; use valid_return to exclude them")
        if status == "complete" and np.any(labels[valid] == UNANNOTATED):
            raise ValueError("Cannot confirm a frame with unannotated real returns")
        name = str(frame.source_index)
        group = self.file["labels"]
        if name in group:
            ds = group[name]
            if (int(ds.attrs["timestamp_ns"]) != frame.timestamp_ns
                    or ds.attrs["scan_sha256"] != scan_hash(frame)):
                raise ValueError("Cannot overwrite annotation for a different source scan")
            ds[:] = labels
        else:
            ds = group.create_dataset(name, data=labels, compression="gzip", compression_opts=4)
            ds.attrs["timestamp_ns"] = frame.timestamp_ns
            ds.attrs["scan_sha256"] = scan_hash(frame)
        masks = self.file["valid_return"]
        if name not in masks:
            masks.create_dataset(name, data=valid, compression="gzip", compression_opts=4)
        elif not np.array_equal(masks[name][:], valid):
            raise ValueError(f"Validity mask/source mismatch for scan {name}")
        ds.attrs["confirmed"] = status == "complete"
        ds.attrs["status"] = status
        if status == "complete":
            self._completed.add(frame.source_index)
        else:
            self._completed.discard(frame.source_index)
        self.file.flush()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
