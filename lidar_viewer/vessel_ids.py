from __future__ import annotations

import re

ID_TO_NAME = {1: "Day cruiser", 2: "Kayak"}


def vessel_id(directory, metadata: dict, sequence: str = "") -> tuple[int, str]:
    hints = [directory.name]
    for key in ("vessel_type", "vessel_class", "target_type", "target_name", "name", "class"):
        value = metadata.get(key)
        if isinstance(value, str):
            hints.append(value)
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()) for s in hints)
    compact = text.replace(" ", "")
    names = set()
    if "day cruiser" in text or "daycruiser" in compact:
        names.add(1)
    if re.search(r"\bkayak\b", text) or "kayak" in compact:
        names.add(2)
    if len(names) > 1:
        raise ValueError(f"Conflicting vessel identities in {directory}: {hints}")

    width = metadata.get("extent_params", {}).get("W")
    try:
        width = float(width)
    except (TypeError, ValueError):
        width = None
    size_id = 2 if width is not None and 0.3 <= width <= 1.1 else (
        1 if width is not None and 1.5 <= width <= 4.0 else None)

    if names:
        result = names.pop()
        if sequence.startswith("2024-07-17-") and result != 1:
            raise ValueError(f"Unexpected kayak trajectory in single-target recording: {directory}")
        if size_id is not None and result != size_id:
            raise ValueError(f"Vessel type conflicts with width W={width:g} m in {directory}")
        return result, "metadata/name"
    if sequence.startswith("2024-07-17-"):
        if size_id == 2:
            raise ValueError(f"Unexpected kayak-sized trajectory in single-target recording: {directory}")
        return 1, "single-target recording"
    if size_id is not None:
        return size_id, f"hull width {width:g} m"
    raise ValueError(
        f"Cannot identify {directory} as day cruiser or kayak from its metadata. "
        "Add an explicit vessel_type ('day_cruiser' or 'kayak') to metadata.json."
    )
