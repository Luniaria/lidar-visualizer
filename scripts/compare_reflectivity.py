"""Compare matched Euclidean/FLIC baselines and reflectivity-gated variants."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.plot_results import load_results, save, style, summarize

METHODS = {
    "euclidean": "Euclidean",
    "euclidean_reflectivity": "Euclidean + reflectivity",
    "flic": "FLIC (0 MC)",
    "flic_reflectivity": "FLIC + reflectivity (0 MC)",
}
COLORS = {"euclidean": "#256c91", "flic": "#d87938"}
SHAPES = {"euclidean": "s", "flic": "o"}


def load_comparison(folders):
    parts = []
    reference = None
    for folder in folders:
        frames, vessels, _ = load_results(Path(folder))
        methods = frames.method.unique()
        if len(methods) != 1 or methods[0] not in METHODS:
            raise ValueError(f"Expected one supported method in {folder}: {methods}")
        method = methods[0]
        grid = (frames[["scenario_id", "source_index", "n_points"]]
                .drop_duplicates().sort_values(["scenario_id", "source_index"])
                .reset_index(drop=True))
        if reference is not None and not grid.equals(reference):
            raise ValueError("The four benchmarks must use the same frames and point sets")
        reference = grid
        summary = summarize(frames, vessels)
        summary["method"] = method
        summary["family"] = "euclidean" if method.startswith("euclidean") else "flic"
        if "reflectivity_threshold" not in summary:
            summary["reflectivity_threshold"] = np.nan
        if method.startswith("flic") and any(frames.map_connections != 0):
            raise ValueError("Use FLIC with zero Map Connections for a controlled comparison")
        parts.append(summary)
    data = pd.concat(parts, ignore_index=True)
    if set(data.method) != set(METHODS):
        raise ValueError("Supply one benchmark each for Euclidean, Euclidean+R, FLIC and FLIC+R")
    return data


def paired_changes(data):
    base = data[data.reflectivity_threshold.isna()][
        ["scenario_id", "family", "distance_m", "b3_precision", "b3_recall",
         "total_clusters", "runtime_median_ms"]
    ].rename(columns={col: f"baseline_{col}" for col in
                       ("b3_precision", "b3_recall", "total_clusters", "runtime_median_ms")})
    augmented = data[data.reflectivity_threshold.notna()]
    joined = augmented.merge(base, on=["scenario_id", "family", "distance_m"], validate="many_to_one")
    for col in ("b3_precision", "b3_recall", "total_clusters", "runtime_median_ms"):
        joined[f"delta_{col}"] = joined[col] - joined[f"baseline_{col}"]
    return joined


def plot_precision_recall(data, scenario, output):
    data = data[data.scenario_id == scenario]
    distances = sorted(data.distance_m.unique())
    fig, axes = plt.subplots(1, len(distances), figsize=(5 * len(distances), 5.6),
                             squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.18, top=.77, wspace=.13)
    for ax, distance in zip(axes[0], distances):
        subset = data[data.distance_m == distance]
        for family in ("euclidean", "flic"):
            group = subset[subset.family == family].sort_values("reflectivity_threshold")
            base = group[group.reflectivity_threshold.isna()].iloc[0]
            augmented = group[group.reflectivity_threshold.notna()]
            color = COLORS[family]
            ax.plot(augmented.b3_recall.tolist() + [base.b3_recall],
                    augmented.b3_precision.tolist() + [base.b3_precision],
                    color=color, linewidth=1.3, alpha=.5, zorder=1)
            ax.scatter(base.b3_recall, base.b3_precision,
                       s=95, marker=SHAPES[family], facecolors="white",
                       edgecolors=color, linewidths=2, zorder=3)
            for row in augmented.itertuples():
                ax.scatter(row.b3_recall, row.b3_precision,
                           s=55, marker=SHAPES[family], color=color,
                           edgecolors="white", linewidths=.8, zorder=4)
                ax.annotate(f"{row.reflectivity_threshold:g}",
                            (row.b3_recall, row.b3_precision), xytext=(4, 5),
                            textcoords="offset points", fontsize=7.2, color=color)
        ax.set_title(f"Distance = {distance:g} m", fontsize=11)
        ax.set_xlabel("Mean vessel B³ recall  →")
        ax.grid(alpha=.7)
    axes[0, 0].set_ylabel("Mean vessel B³ precision  ↑")
    y_min = min(data.b3_precision.min() - .055, .8)
    x_min = min(data.b3_recall.min() - .07, .65)
    for ax in axes[0]:
        ax.set(xlim=(max(0, x_min), 1.02), ylim=(max(0, y_min), 1.02))
    fig.suptitle(f"Reflectivity and scan structure · {scenario}", x=.08, y=.98,
                 ha="left", fontsize=16, fontweight="semibold")
    fig.text(.08, .91,
             "Hollow markers: geometry only. Solid markers: reflectivity gated (labels show ΔR threshold).",
             fontsize=9, color="#64727c")
    handles = [Line2D([], [], marker=SHAPES[f], color=COLORS[f], linestyle="-",
                      markersize=7, label=f.upper() if f == "flic" else "Euclidean")
               for f in ("euclidean", "flic")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .86),
               frameon=False, ncol=2)
    save(fig, output, f"{scenario}_01_precision_recall_comparison")


def plot_effects(joined, scenario, output):
    data = joined[joined.scenario_id == scenario]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), sharex=True)
    fig.subplots_adjust(left=.11, right=.95, bottom=.13, top=.78, hspace=.30, wspace=.20)
    metrics = [("delta_b3_precision", "Change in B³ precision"),
               ("delta_b3_recall", "Change in B³ recall")]
    families = [("euclidean", "Euclidean"), ("flic", "FLIC (0 MC)")]
    levels = sorted(data.distance_m.unique())
    palette = ("#256c91", "#328575", "#d87938", "#8a6aa5")
    for i, (family, title) in enumerate(families):
        subset = data[data.family == family]
        for j, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            for k, distance in enumerate(levels):
                points = subset[subset.distance_m == distance].sort_values("reflectivity_threshold")
                ax.plot(points.reflectivity_threshold, points[metric], marker="o",
                        color=palette[k], linewidth=2, markersize=5,
                        label=f"d={distance:g} m")
            ax.axhline(0, color="#657480", linewidth=1, linestyle="--")
            ax.grid(alpha=.75)
            ax.set_title(f"{title} · {ylabel}", fontsize=11)
            ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Maximum adjacent reflectivity difference (sensor units)")
    fig.suptitle(f"Effect of the reflectivity condition · {scenario}", x=.11, y=.98,
                 ha="left", fontsize=16, fontweight="semibold")
    fig.text(.11, .92, "Changes are relative to the same method without reflectivity, at the same distance.",
             fontsize=9, color="#64727c")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False,
               bbox_to_anchor=(.55, .865), ncol=len(levels), fontsize=9)
    save(fig, output, f"{scenario}_02_paired_reflectivity_effect")


def main(folders=None, output=None):
    if folders is None:
        parser = argparse.ArgumentParser(description="Compare four matched spatial/radiometric clustering methods")
        parser.add_argument("experiments", nargs=4, type=Path,
                            help="Euclidean, Euclidean+R, FLIC, and FLIC+R experiment directories (any order)")
        parser.add_argument("--output", type=Path, default=Path("results/reflectivity_comparison"))
        args = parser.parse_args()
        folders, output = args.experiments, args.output
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style()
    data = load_comparison(folders)
    changes = paired_changes(data)
    data.to_csv(output / "comparison_summary.csv", index=False)
    changes.to_csv(output / "paired_reflectivity_effect.csv", index=False)
    for scenario in sorted(data.scenario_id.unique()):
        plot_precision_recall(data, scenario, output)
        plot_effects(changes, scenario, output)
    print(f"Saved four-method comparison to {output}")


if __name__ == "__main__":
    main()
