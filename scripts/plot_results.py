import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PALETTE = ("#256c91", "#d87938", "#328575", "#8a6aa5", "#a77b23", "#bd586a")
SYMBOLS = ("o", "s", "D", "^", "v", "P")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.labelsize": 10, "axes.edgecolor": "#bcc5cb",
        "axes.labelcolor": "#283845", "xtick.color": "#52616a",
        "ytick.color": "#52616a", "text.color": "#243744",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "grid.color": "#e3e8ec",
        "grid.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        "pdf.fonttype": 42,
    })


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_results(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    frames = pd.read_csv(folder / "frame_metrics.csv")
    vessels = pd.read_csv(folder / "vessel_metrics.csv")
    if "scenario_id" not in frames or "scenario_id" not in vessels:
        scenarios = meta.get("scenarios", {})
        if len(scenarios) > 1:
            raise ValueError("Missing scenario_id in multi-scenario results")
        name = next(iter(scenarios), "scenario_1")
        frames["scenario_id"] = name
        vessels["scenario_id"] = name

    join_keys = ["scenario_id", "source_index", "config_id"]
    required = (
        (frames, {"b3_precision", "b3_recall", "runtime_ms", "n_clusters", "n_points"}, join_keys),
        (vessels, {"vessel_id", "n_clusters", "n_vessel_points", "b3_precision", "b3_recall"},
         join_keys + ["vessel_id"]),
    )
    for data, fields, keys in required:
        missing = fields.union(keys) - set(data)
        if missing:
            raise ValueError(f"Missing result columns: {sorted(missing)}. Re-run the benchmark if results predate B³ recall.")
        if data.duplicated(keys).any():
            raise ValueError("Duplicate benchmark result rows")

    configs = meta["configurations"]
    if not set(frames.config_id).issubset(configs) or not set(vessels.config_id).issubset(configs):
        raise ValueError("Configuration missing from metadata")
    config_df = pd.DataFrame.from_dict({
        key: {"method": value["method"], **value["parameters"]}
        for key, value in configs.items()
    }, orient="index").rename_axis("config_id").reset_index()
    return (frames.merge(config_df, on="config_id", validate="many_to_one"),
            vessels.merge(config_df, on="config_id", validate="many_to_one"), meta)


def summarize(frames, vessels):
    present = vessels[vessels.n_vessel_points > 0]
    per_frame = (present.groupby(["scenario_id", "source_index", "config_id"], as_index=False)
                 .agg(clusters_per_vessel=("n_clusters", "mean")))
    summary = (frames.groupby(["scenario_id", "config_id"], as_index=False)
               .agg(b3_precision=("b3_precision", "mean"),
                    b3_recall=("b3_recall", "mean"),
                    total_clusters=("n_clusters", "mean"),
                    runtime_median_ms=("runtime_ms", "median")))
    fragments = (per_frame.groupby(["scenario_id", "config_id"], as_index=False)
                 .agg(clusters_per_vessel=("clusters_per_vessel", "mean")))
    columns = ["config_id", "method"] + [col for col in frames if col not in (
        "scenario_id", "source_index", "timestamp_ns", "n_points", "n_clusters", "n_singletons",
        "b3_precision", "b3_recall", "runtime_ms", "config_id", "method"
    )]
    return (summary.merge(fragments, on=["scenario_id", "config_id"], how="left")
            .merge(frames[columns].drop_duplicates("config_id"), on="config_id", validate="many_to_one"))


def ordered(data):
    cols = [key for key in ("method", "dimensions", "eps", "min_samples", "config_id") if key in data]
    return data.sort_values(cols).reset_index(drop=True)


def config_label(row):
    if "eps" in row and pd.notna(row["eps"]):
        dim = str(row.get("dimensions", "")).upper()
        m = f" · m={int(row['min_samples'])}" if "min_samples" in row and pd.notna(row["min_samples"]) else ""
        return f"{dim} · ε={row['eps']:g}{m}"
    return str(row["config_id"])


class Encodings:
    def __init__(self, data):
        if "method" in data and data.method.nunique() > 1:
            self.color_by = "method"
        elif "dimensions" in data and data.dimensions.nunique() > 1:
            self.color_by = "dimensions"
        else:
            self.color_by = "method"
        self.colors = {value: PALETTE[i % len(PALETTE)] for i, value in enumerate(
            sorted(data[self.color_by].dropna().unique()))}
        self.marker_by = "min_samples" if "min_samples" in data and 1 < data.min_samples.nunique() <= 6 else None
        self.markers = ({value: SYMBOLS[i] for i, value in enumerate(sorted(data[self.marker_by].dropna().unique()))}
                        if self.marker_by else {})

    def color(self, row):
        return self.colors.get(row.get(self.color_by), "#657480")

    def marker(self, row):
        return self.markers.get(row.get(self.marker_by), "o") if self.marker_by else "o"

    def legend(self, fig):
        entries = [Line2D([], [], linestyle="none", marker="o", color=color, markersize=7,
                          label=str(key).upper() if self.color_by == "dimensions" else str(key))
                   for key, color in self.colors.items()]
        entries += [Line2D([], [], linestyle="none", marker=marker, color="#657480", markersize=7,
                           label=f"min_samples={int(key)}")
                    for key, marker in self.markers.items()]
        if entries:
            fig.legend(handles=entries, frameon=False, ncol=min(len(entries), 5),
                       loc="upper center", bbox_to_anchor=(0.5, 0.91), fontsize=9)


def plot_points(ax, data, x, y, enc, annotate=True):
    for row in data.to_dict("records"):
        if not (np.isfinite(row[x]) and np.isfinite(row[y])):
            continue
        ax.scatter(row[x], row[y], s=74, c=enc.color(row), marker=enc.marker(row),
                   edgecolors="white", linewidths=1, zorder=3)
        if annotate and len(data) <= 16 and "eps" in row and pd.notna(row["eps"]):
            ax.annotate(f"{row['eps']:g}", (row[x], row[y]), xytext=(5, 6),
                        textcoords="offset points", fontsize=7.4, color="#475865")
    ax.grid(alpha=0.8)


def header(fig, title, subtitle):
    fig.suptitle(title, x=0.11, y=0.98, ha="left", fontsize=16, fontweight="semibold")
    fig.text(0.11, 0.93, subtitle, color="#64727c", fontsize=9)


def plot_tradeoff(summary, folder, scenario, enc, x, filename, title, subtitle, xlabel):
    use_facets = "eps" in summary and 1 < summary.eps.nunique() <= 5
    levels = sorted(summary.eps.unique()) if use_facets else [None]
    fig, axes = plt.subplots(1, len(levels), figsize=(4.35 * len(levels) + 0.9, 5.45),
                             squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.19, top=0.77, wspace=0.19)
    ymin = max(0, float(summary.b3_precision.min()) - 0.08)
    xmax = 1.015 if x == "b3_recall" else max(float(summary.total_clusters.max()) * 1.08, 1)
    for ax, level in zip(axes[0], levels):
        subset = summary if level is None else summary[summary.eps == level]
        plot_points(ax, subset, x, "b3_precision", enc, annotate=False)
        ax.set_ylim(ymin, 1.015)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel)
        if level is not None:
            ax.set_title(f"ε = {level:g} m")
    axes[0, 0].set_ylabel("Mean vessel B³ precision ↑")
    header(fig, f"{title} · {scenario}", subtitle)
    enc.legend(fig)
    save(fig, folder, filename)


def plot_quality(summary, folder, scenario, enc):
    plot_tradeoff(summary, folder, scenario, enc,
                  "b3_recall", "01_precision_recall", "Precision–recall trade-off",
                  "Each marker is one configuration; higher precision is especially important.",
                  "Mean vessel B³ recall →")


def plot_total_clusters(summary, folder, scenario, enc):
    plot_tradeoff(summary, folder, scenario, enc,
                  "total_clusters", "02_precision_total_clusters", "Purity versus cluster count",
                  "Cluster counts include background clusters and singleton measurements.",
                  "Mean clusters per frame ← fewer")


def plot_vessel_fragmentation(vessels, meta, folder, scenario, enc):
    present = vessels[vessels.n_vessel_points > 0]
    if present.empty:
        return
    groups = (present.groupby(["vessel_id", "config_id"], as_index=False)
              .agg(b3_precision=("b3_precision", "mean"),
                   b3_recall=("b3_recall", "mean"),
                   n_clusters=("n_clusters", "mean")))
    params = vessels[[col for col in ("config_id", "method", "dimensions", "eps", "min_samples")
                      if col in vessels]].drop_duplicates("config_id")
    groups = groups.merge(params, on="config_id", validate="many_to_one")
    vessel_ids = sorted(groups.vessel_id.unique())
    names = meta.get("scenarios", {}).get(scenario, {}).get("vessels", {})
    fig, axes = plt.subplots(len(vessel_ids), 2, figsize=(11.2, 3.25 * len(vessel_ids) + 1.5),
                             squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.10,
                        hspace=0.48, wspace=0.26)
    for i, vessel_id in enumerate(vessel_ids):
        subset = groups[groups.vessel_id == vessel_id]
        name = str(names.get(str(int(vessel_id)), f"Vessel {vessel_id}")).replace("_", " ").title()
        for j, (metric, name_metric) in enumerate((("b3_precision", "Precision"), ("b3_recall", "Recall"))):
            ax = axes[i, j]
            plot_points(ax, subset, "n_clusters", metric, enc, annotate=False)
            ax.set(xlabel="Mean clusters per vessel  ← fewer", ylabel=f"B³ {name_metric.lower()}",
                   title=f"{name} · {name_metric.lower()}")
            ax.set_xlim(left=0)
            ax.set_ylim(0, 1.02)
    header(fig, f"Vessel-level fragmentation · {scenario}",
           "Each point summarizes one configuration for a particular vessel.")
    enc.legend(fig)
    save(fig, folder, "03_vessel_fragmentation")


def plot_runtime(frames, summary, folder, scenario, enc):
    summary = ordered(summary)
    fig, ax = plt.subplots(figsize=(9.4, max(5.3, 0.43 * len(summary) + 2.0)))
    fig.subplots_adjust(left=0.30, right=0.96, top=0.85, bottom=0.12)
    for i, row in enumerate(summary.to_dict("records")):
        values = frames.loc[frames.config_id == row["config_id"], "runtime_ms"].dropna()
        if values.empty:
            continue
        lo, median, hi = np.percentile(values, [10, 50, 90])
        color = enc.color(row)
        ax.plot([lo, hi], [i, i], color=color, alpha=0.66, linewidth=3,
                solid_capstyle="round")
        ax.scatter(median, i, s=50, color=color, edgecolors="white", linewidth=0.9, zorder=3)
    ax.set_yticks(range(len(summary)), [config_label(row) for row in summary.to_dict("records")], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Runtime per frame (ms)")
    ax.grid(axis="x")
    header(fig, f"Clustering runtime · {scenario}",
           "Marker: median; interval: 10th–90th percentile of frames.")
    fig.text(0.30, 0.045, "One timing per frame, excluding loading and evaluation; intervals are not confidence bounds.",
             fontsize=8.2, color="#64727c")
    save(fig, folder, "04_runtime")


def plot_frame_variation(frames, summary, folder, scenario):
    ordered_configs = ordered(summary)
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5.0, len(summary) * 0.40 + 1.7)))
    fig.subplots_adjust(left=0.22, right=0.91, top=0.80, bottom=0.16, wspace=0.21)
    for ax, metric, title in zip(axes,
                                 ("b3_precision", "b3_recall"),
                                 ("B³ precision", "B³ recall")):
        matrix = frames.pivot(index="config_id", columns="source_index", values=metric)
        matrix = matrix.reindex(ordered_configs.config_id)
        im = ax.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1,
                       cmap="viridis", aspect="auto", interpolation="nearest")
        ax.set_title(title)
        ticks = np.linspace(0, len(matrix.columns) - 1, min(7, len(matrix.columns))).astype(int)
        ax.set_xticks(ticks, [str(matrix.columns[k]) for k in ticks])
        ax.set_xlabel("LiDAR frame")
        ax.set_yticks(range(len(ordered_configs)),
                      [config_label(row) for row in ordered_configs.to_dict("records")]
                      if ax is axes[0] else [])
        ax.tick_params(length=0, labelsize=8.4)
    bar = fig.colorbar(im, ax=axes, pad=0.024, fraction=0.035)
    bar.set_label("Score")
    header(fig, f"Quality across annotated frames · {scenario}",
           "Each row is one configuration; darker cells indicate lower scores.")
    save(fig, folder, "05_frame_quality")


def main(experiment=None):
    if experiment is None:
        parser = argparse.ArgumentParser(description="Plot clustering benchmark results")
        parser.add_argument("experiment", type=Path, help="Directory containing benchmark CSVs and metadata")
        experiment = parser.parse_args().experiment
    experiment = Path(experiment)
    frames, vessels, meta = load_results(experiment)
    style()
    output = experiment / "plots"
    output.mkdir(exist_ok=True)
    summary = summarize(frames, vessels)
    summary.to_csv(output / "config_summary.csv", index=False)
    for scenario in frames.scenario_id.unique():
        f = frames[frames.scenario_id == scenario]
        v = vessels[vessels.scenario_id == scenario]
        s = summary[summary.scenario_id == scenario]
        folder = output / str(scenario)
        folder.mkdir(exist_ok=True)
        enc = Encodings(s)
        plot_quality(s, folder, scenario, enc)
        plot_total_clusters(s, folder, scenario, enc)
        plot_vessel_fragmentation(v, meta, folder, scenario, enc)
        plot_runtime(f, s, folder, scenario, enc)
        plot_frame_variation(f, s, folder, scenario)
    print(f"Saved plots to {output}")


if __name__ == "__main__":
    main()
