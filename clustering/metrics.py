import numpy as np


def vessel_metrics(
    cluster_labels: np.ndarray,
    annotations: np.ndarray,
    vessel_ids: tuple[int, ...] = (1, 2),
) -> dict[str, float | int]:
    if cluster_labels.shape != annotations.shape or cluster_labels.ndim != 1:
        raise ValueError("Cluster labels and annotations must be aligned 1D arrays")
    if np.any(annotations == -1):
        raise ValueError("Unannotated measurements in confirmed frame")
    if np.any((annotations < 0) & (annotations != -2)):
        raise ValueError("Unexpected annotation label")

    scored = annotations != -2
    ground_truth = annotations[scored]
    _, cluster_indices = np.unique(cluster_labels[scored], return_inverse=True)
    sizes = np.bincount(cluster_indices)
    result: dict[str, float | int] = {}
    precisions = []

    for vessel_id in vessel_ids:
        selected = ground_truth == vessel_id
        counts = np.bincount(cluster_indices[selected], minlength=len(sizes))
        result[f"clusters_vessel_{vessel_id}"] = int(np.count_nonzero(counts))
        if selected.any():
            score = float(np.mean(counts[cluster_indices[selected]] / sizes[cluster_indices[selected]]))
            precisions.append(score)
        else:
            score = float("nan")
        result[f"b3_precision_vessel_{vessel_id}"] = score

    if np.any((ground_truth > 0) & ~np.isin(ground_truth, vessel_ids)):
        raise ValueError("Ground-truth vessel ID missing from vessel_ids")
    result["vessel_b3_precision"] = float(np.mean(precisions)) if precisions else float("nan")
    return result
