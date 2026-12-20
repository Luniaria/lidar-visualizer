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
    cols = [key for key in ("method", "graph", "radiometric", "radiometric_scale", "neighbors", "calibration", "interlaced_parts", "offset_model", "dimensions", "eps", "min_samples", "distance_m", "map_connections", "reflectivity_threshold", "theta_deg", "tv", "th", "ka", "kc", "bridge_missing", "max_missing", "max_endpoint_distance", "config_id") if key in data]
    return data.sort_values(cols).reset_index(drop=True)


def config_label(row):
    if row.get("method") == "vilarino":
        return (f"{row.get('graph', 'knn4d')} · "
                f"{row.get('radiometric', 'intensity')} "
                f"s={row.get('radiometric_scale', 1):g} · "
                f"k={int(row.get('neighbors', 10))} · "
                f"K={row.get('calibration', 100):g} · "
                f"P={int(row.get('interlaced_parts', 1))} · "
                f"{row.get('offset_model', 'size')}")
    if "eps" in row and pd.notna(row["eps"]):
        dim = str(row.get("dimensions", "")).upper()
        m = f" · m={int(row['min_samples'])}" if "min_samples" in row and pd.notna(row["min_samples"]) else ""
        return f"{dim} · ε={row['eps']:g}{m}"
    if "distance_m" in row and pd.notna(row["distance_m"]):
        label = f"d={row['distance_m']:g} m"
        if "map_connections" in row and pd.notna(row["map_connections"]):
            label += f" · {int(row['map_connections'])} MC"
        if "reflectivity_threshold" in row and pd.notna(row["reflectivity_threshold"]):
            label += f" · ΔR<{row['reflectivity_threshold']:g}"
        return label
    if "theta_deg" in row and pd.notna(row["theta_deg"]):
        return f"θ={row['theta_deg']:g}°"
    if "tv" in row and pd.notna(row["tv"]):
        label = f"t_v={row['tv']:.2f}, t_h={row['th']:.2f}" if "th" in row else f"t_v={row['tv']:.2f}"
        if "ka" in row and pd.notna(row["ka"]):
            label += f", k_a={row['ka']:.2f}"
        if "kc" in row and pd.notna(row["kc"]):
            label += f", k_c={row['kc']:.2f}"
        if "bridge_missing" in row and pd.notna(row["bridge_missing"]):
            if bool(row["bridge_missing"]):
                label += f" · fill <{int(row['max_missing'])}, d<{row['max_endpoint_distance']:g}m"
            else:
                label += " · no fill"
        return label
    return str(row["config_id"])


class Encodings:
    def __init__(self, data):
        if "method" in data and data.method.nunique() > 1:
            self.color_by = "method"
        elif "calibration" in data and data.calibration.nunique() > 1:
            self.color_by = "calibration"
        elif "radiometric_scale" in data and data.radiometric_scale.nunique() > 1:
            self.color_by = "radiometric_scale"
        elif "neighbors" in data and data.neighbors.nunique() > 1:
            self.color_by = "neighbors"
        elif "dimensions" in data and data.dimensions.nunique() > 1:
            self.color_by = "dimensions"
        elif "bridge_missing" in data and data.bridge_missing.nunique() > 1:
            self.color_by = "bridge_missing"
        elif "distance_m" in data and data.distance_m.nunique() > 1:
            self.color_by = "distance_m"
        elif "map_connections" in data and data.map_connections.nunique() > 1:
            self.color_by = "map_connections"
        elif "max_missing" in data and data.max_missing.nunique() > 1:
            self.color_by = "max_missing"
        elif "tv" in data and data.tv.nunique() > 1:
            self.color_by = "tv"
        elif "ka" in data and data.ka.nunique() > 1:
            self.color_by = "ka"
        else:
            self.color_by = "method"
        self.colors = {value: PALETTE[i % len(PALETTE)] for i, value in enumerate(
            sorted(data[self.color_by].dropna().unique()))}
        if "interlaced_parts" in data and 1 < data.interlaced_parts.nunique() <= 6:
            self.marker_by = "interlaced_parts"
        elif "min_samples" in data and 1 < data.min_samples.nunique() <= 6:
            self.marker_by = "min_samples"
        elif "map_connections" in data and 1 < data.map_connections.nunique() <= 6 and self.color_by != "map_connections":
            self.marker_by = "map_connections"
        elif "reflectivity_threshold" in data and 1 < data.reflectivity_threshold.nunique() <= 6:
            self.marker_by = "reflectivity_threshold"
        elif "max_endpoint_distance" in data and 1 < data.max_endpoint_distance.nunique() <= 6:
            self.marker_by = "max_endpoint_distance"
        elif "th" in data and 1 < data.th.nunique() <= 6:
            self.marker_by = "th"
        elif "kc" in data and 1 < data.kc.nunique() <= 6:
            self.marker_by = "kc"
        else:
            self.marker_by = None
        self.markers = ({value: SYMBOLS[i] for i, value in enumerate(sorted(data[self.marker_by].dropna().unique()))}
                        if self.marker_by else {})

    def color(self, row):
        return self.colors.get(row.get(self.color_by), "#657480")

    def marker(self, row):
        return self.markers.get(row.get(self.marker_by), "o") if self.marker_by else "o"

    def legend(self, fig):
        entries = [Line2D([], [], linestyle="none", marker="o", color=color, markersize=7,
                          label=(str(key).upper() if self.color_by == "dimensions"
                                 else ("With reconstruction" if key else "Without reconstruction") if self.color_by == "bridge_missing"
                                 else f"K={key:g}" if self.color_by == "calibration"
                                 else f"scale={key:g}" if self.color_by == "radiometric_scale"
                                 else f"k={int(key)}" if self.color_by == "neighbors"
                                 else f"max_missing={int(key)}" if self.color_by == "max_missing"
                                 else f"d={key:g}m" if self.color_by == "distance_m"
                                 else f"{int(key)} MC" if self.color_by == "map_connections"
                                 else f"t_v={key:g}" if self.color_by == "tv"
                                 else f"k_a={key:g}" if self.color_by == "ka"
                                 else str(key)))
                   for key, color in self.colors.items()]
        entries += [Line2D([], [], linestyle="none", marker=marker, color="#657480", markersize=7,
                           label=(f"P={int(key)}" if self.marker_by == "interlaced_parts"
                                  else f"min_samples={int(key)}" if self.marker_by == "min_samples"
                                  else f"{int(key)} MC" if self.marker_by == "map_connections"
                                  else f"ΔR<{key:g}" if self.marker_by == "reflectivity_threshold"
                                  else f"d_max={key:g}m" if self.marker_by == "max_endpoint_distance"
                                  else f"t_h={key:g}" if self.marker_by == "th"
                                  else f"k_c={key:g}" if self.marker_by == "kc"
                                  else str(key)))
                    for key, marker in self.markers.items()]
        if entries:
            fig.legend(handles=entries, frameon=False, ncol=min(len(entries), 5),
                       loc="upper center", bbox_to_anchor=(0.5, 0.91), fontsize=9)


def plot_points(ax, data, x, y, enc, annotate=True):
    flic_distinct_distance = ("distance_m" in data and data.distance_m.nunique() > 1)
    for row in data.to_dict("records"):
        if not (np.isfinite(row[x]) and np.isfinite(row[y])):
            continue
        ax.scatter(row[x], row[y], s=74, c=enc.color(row), marker=enc.marker(row),
                   edgecolors="white", linewidths=1, zorder=3)
        if annotate and len(data) <= 16:
            value = (f"θ={row['theta_deg']:g}°" if "theta_deg" in row and pd.notna(row["theta_deg"])
                     else f"ΔR<{row['reflectivity_threshold']:g}" if "reflectivity_threshold" in row and pd.notna(row["reflectivity_threshold"])
                     else f"{row['distance_m']:g} m" if flic_distinct_distance and "distance_m" in row and pd.notna(row["distance_m"])
                     else f"{row['eps']:g}" if "eps" in row and pd.notna(row["eps"])
                     else None)
            if value:
                ax.annotate(value, (row[x], row[y]), xytext=(5, 6),
                            textcoords="offset points", fontsize=7.4, color="#475865")
    ax.grid(alpha=0.8)


def header(fig, title, subtitle):
    fig.suptitle(title, x=0.11, y=0.98, ha="left", fontsize=16, fontweight="semibold")
    fig.text(0.11, 0.93, subtitle, color="#64727c", fontsize=9)


def plot_tradeoff(summary, folder, scenario, enc, x, filename, title, subtitle, xlabel):
    facet = ("distance_m" if "distance_m" in summary and 1 < summary.distance_m.nunique() <= 5
             else "eps" if "eps" in summary and 1 < summary.eps.nunique() <= 5
             else "tv" if "tv" in summary and 1 < summary.tv.nunique() <= 5
             else None)
    levels = sorted(summary[facet].unique()) if facet is not None else [None]
    fig, axes = plt.subplots(1, len(levels), figsize=(4.35 * len(levels) + 0.9, 5.45),
                             squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.19, top=0.77, wspace=0.19)
    ymin = max(0, float(summary.b3_precision.min()) - 0.08)
    xmax = 1.015 if x == "b3_recall" else max(float(summary.total_clusters.max()) * 1.08, 1)
    for ax, level in zip(axes[0], levels):
        subset = summary if level is None else summary[summary[facet] == level]
        plot_points(ax, subset, x, "b3_precision", enc, annotate=True)
        ax.set_ylim(ymin, 1.015)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel)
        if level is not None:
            ax.set_title(f"Distance = {level:g} m" if facet == "distance_m" else f"ε = {level:g} m" if facet == "eps" else f"Vertical threshold tᵥ = {level:g}")
    axes[0, 0].set_ylabel("Mean vessel B³ precision ↑")
    header(fig, f"{title} · {scenario}", subtitle)
    enc.legend(fig)
    save(fig, folder, filename)


def plot_quality(summary, folder, scenario, enc):
    plot_tradeoff(summary, folder, scenario, enc,
                  "b3_recall", "01_precision_recall", "Precision–recall trade-off",
                  "Each marker is one configuration; higher precision is especially important.",
                  "Mean vessel B³ recall →")


def plot_vessel_fragmentation(vessels, meta, folder, scenario, enc):
    present = vessels[vessels.n_vessel_points > 0]
    if present.empty:
        return
    groups = (present.groupby(["vessel_id", "config_id"], as_index=False)
              .agg(b3_precision=("b3_precision", "mean"),
                   b3_recall=("b3_recall", "mean"),
                   n_clusters=("n_clusters", "mean")))
    params = vessels[[col for col in ("config_id", "method", "dimensions", "eps", "min_samples", "distance_m", "map_connections", "reflectivity_threshold", "theta_deg", "tv", "th", "ka", "kc", "bridge_missing", "max_missing", "max_endpoint_distance")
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
    save(fig, folder, "02_vessel_fragmentation")


def plot_runtime(frames, summary, folder, scenario, enc):
    summary = ordered(summary)
    fig, ax = plt.subplots(figsize=(9.4, max(5.3, 0.43 * len(summary) + 2.0)))
    fig.subplots_adjust(left=0.30, right=0.96, top=0.84, bottom=0.20)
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
    save(fig, folder, "03_runtime")


def vessel_names(meta, scenario):
    names = meta.get("scenarios", {}).get(scenario, {}).get("vessels", {})
    return {int(key): str(value).replace("_", " ").title() for key, value in names.items()}


def annotated_indices(frames):
    return {value: i for i, value in enumerate(sorted(frames.source_index.unique()))}


def plot_precision_variability(vessels, frames, meta, folder, scenario, enc):
    present = vessels[(vessels.n_vessel_points > 0) & vessels.b3_precision.notna()].copy()
    if present.empty:
        return
    present["annotated_frame_index"] = present.source_index.map(annotated_indices(frames))
    present.sort_values(["b3_precision", "source_index"]).to_csv(
        folder / "frame_precision_cases.csv", index=False)

    keys = ["vessel_id", "config_id"]
    summary = (present.groupby(keys, as_index=False)
               .agg(n_frames=("b3_precision", "size"),
                    precision_median=("b3_precision", "median"),
                    precision_p10=("b3_precision", lambda x: x.quantile(0.10)),
                    precision_p90=("b3_precision", lambda x: x.quantile(0.90)),
                    precision_mean=("b3_precision", "mean")))
    worst = (present.sort_values(["b3_precision", "source_index"])
             .drop_duplicates(keys)[keys + ["source_index", "annotated_frame_index", "b3_precision"]]
             .rename(columns={"source_index": "worst_source_index",
                              "annotated_frame_index": "worst_annotated_frame_index",
                              "b3_precision": "precision_min"}))
    summary = summary.merge(worst, on=keys, validate="one_to_one")
    config_cols = [k for k in ("config_id", "method", "dimensions", "eps", "min_samples", "distance_m", "map_connections", "reflectivity_threshold", "theta_deg", "tv", "th", "ka", "kc", "bridge_missing", "max_missing", "max_endpoint_distance")
                   if k in present.columns]
    config_info = present[config_cols].drop_duplicates("config_id")
    summary = summary.merge(config_info, on="config_id", validate="many_to_one")
    summary = ordered(summary)
    summary.to_csv(folder / "precision_tail_by_config.csv", index=False)

    configs = ordered(config_info)
    config_ids = list(configs.config_id)
    labels = [config_label(r) for r in configs.to_dict("records")]
    ids = sorted(summary.vessel_id.unique())
    names = vessel_names(meta, scenario)
    fig, axes = plt.subplots(1, len(ids), figsize=(5.8 * len(ids) + 2.7,
                                                   max(5.8, 0.45 * len(configs) + 2.4)),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.77, bottom=0.14, wspace=0.24)
    for ax, vessel_id in zip(axes[0], ids):
        by_config = summary[summary.vessel_id == vessel_id].set_index("config_id")
        for y, config in enumerate(configs.to_dict("records")):
            config_id = config["config_id"]
            if config_id not in by_config.index:
                continue
            row = by_config.loc[config_id]
            color = enc.color(config)
            ax.plot([row.precision_p10, row.precision_p90], [y, y],
                    color=color, linewidth=3.2, alpha=0.72, solid_capstyle="round")
            ax.scatter(row.precision_median, y, color=color, s=56,
                       edgecolors="white", linewidths=0.9, zorder=4)
            ax.scatter(row.precision_min, y, color="#be4d4d", marker="x",
                       s=42, linewidths=1.8, zorder=5)
            ax.annotate(f"{int(row.worst_source_index)}",
                        (row.precision_min, y), xytext=(0, -13),
                        textcoords="offset points", color="#a24343",
                        ha="center", fontsize=7.1)
        ax.set_yticks(range(len(labels)), labels, fontsize=8.6)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("Vessel B³ precision")
        ax.set_title(names.get(int(vessel_id), f"Vessel {vessel_id}"))
        ax.grid(axis="x")
    header(fig, f"Precision variability by configuration · {scenario}",
           "Each row is one configuration; the red × marks its worst observed frame (number shown).")
    fig.text(0.26, 0.055,
             "Colored dot: median  ·  Line: 10th–90th percentile  ·  Red ×: minimum and source-frame index",
             color="#64727c", fontsize=8.8)
    save(fig, folder, "04_precision_variability")


def plot_contamination_by_config(cluster_data, frames, meta, folder, scenario):
    if cluster_data is None or cluster_data.empty:
        return
    configs = frames[[col for col in ("config_id", "method", "dimensions", "eps", "min_samples", "distance_m", "map_connections", "reflectivity_threshold", "theta_deg", "tv", "th", "ka", "kc", "bridge_missing", "max_missing", "max_endpoint_distance")
                      if col in frames]].drop_duplicates("config_id")
    cases = cluster_data.merge(configs, on="config_id", validate="many_to_one")
    cases["precision_loss_points"] = cases.n_vessel_points * (1 - cases.vessel_purity)
    cases["annotated_frame_index"] = cases.source_index.map(annotated_indices(frames))
    cases = cases.sort_values(["precision_loss_points", "vessel_purity"],
                              ascending=[False, True]).reset_index(drop=True)
    cases.to_csv(folder / "cluster_contamination_cases.csv", index=False)

    # A fixed quota per configuration and vessel prevents one bad setting
    # from taking over the diagnostic.
    eligible = cases[cases.n_vessel_points >= 3]
    worst = eligible.drop_duplicates(["config_id", "vessel_id"]).copy()
    worst.sort_values(["vessel_id", "config_id"]).to_csv(
        folder / "worst_cluster_by_config.csv", index=False)
    if worst.empty:
        return

    ordered_configs = ordered(configs)
    ids = sorted(worst.vessel_id.unique())
    names = vessel_names(meta, scenario)
    labels = [config_label(row) for row in ordered_configs.to_dict("records")]
    fig, axes = plt.subplots(1, len(ids),
                             figsize=(5.8 * len(ids) + 2.7,
                                      max(5.8, 0.45 * len(ordered_configs) + 2.4)),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.77, bottom=0.14, wspace=0.24)
    fills = (("n_vessel_points", PALETTE[0], "Vessel"),
             ("n_background_points", "#aab5bd", "Background"),
             ("n_other_vessel_points", PALETTE[1], "Other vessel"))
    for ax, vessel_id in zip(axes[0], ids):
        by_config = worst[worst.vessel_id == vessel_id].set_index("config_id")
        for y, config in enumerate(ordered_configs.to_dict("records")):
            config_id = config["config_id"]
            if config_id not in by_config.index:
                continue
            row = by_config.loc[config_id]
            left = 0.0
            for col, color, _ in fills:
                width = 100 * row[col] / row.n_scored_points
                ax.barh(y, width, left=left, height=0.55,
                        color=color, edgecolor="white", linewidth=0.3)
                left += width
            ax.text(102, y, f"{int(row.source_index)}", va="center", fontsize=7.8,
                    color="#52616a", clip_on=False)
        ax.set_yticks(range(len(labels)), labels, fontsize=8.6)
        ax.invert_yaxis()
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Composition of selected cluster (%)")
        ax.set_title(names.get(int(vessel_id), f"Vessel {vessel_id}"))
        ax.grid(axis="x")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=color, label=label) for _, color, label in fills],
               frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 0.84), fontsize=9)
    header(fig, f"Worst cluster per configuration · {scenario}",
           "One cluster per configuration and vessel, ranked by vessel precision loss; right column: source frame.")
    fig.text(0.26, 0.055,
             "Ambiguous labels excluded; requires ≥3 vessel points. All clusters are retained in CSV.",
             color="#64727c", fontsize=8.8)
    save(fig, folder, "05_contamination_by_config")


def load_cluster_contamination(experiment, frames):
    path = experiment / "cluster_contamination.csv"
    if not path.exists():
        return None
    clusters = pd.read_csv(path)
    required = {"scenario_id", "source_index", "config_id", "vessel_id", "cluster_id",
                "n_cluster_points", "n_scored_points", "n_vessel_points",
                "n_background_points", "n_other_vessel_points", "n_ambiguous_points", "vessel_purity"}
    if required - set(clusters):
        raise ValueError(f"Missing cluster contamination columns: {sorted(required - set(clusters))}")
    if clusters.duplicated(["scenario_id", "source_index", "config_id", "vessel_id", "cluster_id"]).any():
        raise ValueError("Duplicate cluster contamination rows")
    if not set(clusters.config_id).issubset(set(frames.config_id)):
        raise ValueError("Cluster contamination configuration not found in frame results")
    return clusters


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
    cluster_data = load_cluster_contamination(experiment, frames)
    summary.to_csv(output / "config_summary.csv", index=False)
    for scenario in frames.scenario_id.unique():
        f = frames[frames.scenario_id == scenario]
        v = vessels[vessels.scenario_id == scenario]
        s = summary[summary.scenario_id == scenario]
        folder = output / str(scenario)
        folder.mkdir(exist_ok=True)
        enc = Encodings(s)
        plot_quality(s, folder, scenario, enc)
        for obsolete in ("02_precision_total_clusters", "03_vessel_fragmentation",
                         "04_runtime", "05_frame_quality", "04_worst_frame_precision", "05_worst_cluster_contamination", "05_contamination_by_config"):
            if obsolete == "05_contamination_by_config" and cluster_data is not None:
                continue
            for extension in ("png", "pdf"):
                (folder / f"{obsolete}.{extension}").unlink(missing_ok=True)
        plot_vessel_fragmentation(v, meta, folder, scenario, enc)
        plot_runtime(f, s, folder, scenario, enc)
        plot_precision_variability(v, f, meta, folder, scenario, enc)
        if cluster_data is not None:
            c = cluster_data[cluster_data.scenario_id == scenario]
            plot_contamination_by_config(c, f, meta, folder, scenario)
    print(f"Saved plots to {output}")


if __name__ == "__main__":
    main()
