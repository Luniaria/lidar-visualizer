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
    recalls = []

    for vessel_id in vessel_ids:
        selected = ground_truth == vessel_id
        counts = np.bincount(cluster_indices[selected], minlength=len(sizes))
        result[f"clusters_vessel_{vessel_id}"] = int(np.count_nonzero(counts))
        if selected.any():
            score = float(np.mean(counts[cluster_indices[selected]] / sizes[cluster_indices[selected]]))
            precisions.append(score)
            recall = float(np.sum(counts * counts) / (np.count_nonzero(selected) ** 2))
            recalls.append(recall)
        else:
            score = float("nan")
            recall = float("nan")
        result[f"b3_precision_vessel_{vessel_id}"] = score
        result[f"b3_recall_vessel_{vessel_id}"] = recall

    if np.any((ground_truth > 0) & ~np.isin(ground_truth, vessel_ids)):
        raise ValueError("Ground-truth vessel ID missing from vessel_ids")
    result["vessel_b3_precision"] = float(np.mean(precisions)) if precisions else float("nan")
    result["vessel_b3_recall"] = float(np.mean(recalls)) if recalls else float("nan")
    return result


def vessel_cluster_composition(
    cluster_labels: np.ndarray,
    annotations: np.ndarray,
    vessel_ids: tuple[int, ...],
) -> list[dict[str, int | float]]:
    """Composition of every cluster containing an annotated vessel point."""
    if cluster_labels.shape != annotations.shape or cluster_labels.ndim != 1:
        raise ValueError("Cluster labels and annotations must be aligned 1D arrays")
    if np.any((annotations < 0) & (annotations != -2)):
        raise ValueError("Unexpected annotation label")

    rows = []
    for label in np.unique(cluster_labels[annotations > 0]):
        cluster = cluster_labels == label
        truth = annotations[cluster]
        evaluated = truth[truth != -2]
        background_count = int(np.count_nonzero(evaluated == 0))
        for vessel_id in vessel_ids:
            count = int(np.count_nonzero(evaluated == vessel_id))
            if not count:
                continue
            others = int(np.count_nonzero((evaluated > 0) & (evaluated != vessel_id)))
            size = len(evaluated)
            rows.append({
                "vessel_id": int(vessel_id),
                "cluster_id": int(label),
                "n_cluster_points": int(truth.size),
                "n_scored_points": size,
                "n_vessel_points": count,
                "n_background_points": background_count,
                "n_other_vessel_points": others,
                "n_ambiguous_points": int(truth.size - size),
                "vessel_purity": count / size,
            })
    return rows
