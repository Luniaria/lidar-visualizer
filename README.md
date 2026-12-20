# LiDAR clustering and visualization

View and annotate MUT LiDAR scans and compare clustering methods. Requires preprocessing of dataset by M. Baerveldt.

## Overview

| Directory | Contents |
| --- | --- |
| `lidar_viewer/` | 3D viewer, camera projection and vessel annotations |
| `clustering/` | Clustering methods and evaluation metrics |
| `configs/` | Recording paths and experiment parameters |
| `scripts/`, `plots/` | Benchmarks, comparisons and figures |
| `results/reference/` | Earlier DBSCAN and FLIC results |

## Setup

From the project root, create a Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dataset is not included. Use the default paths or edit `configs/common.py`.

- `data/lidar.h5` — processed MUT recording with land classification for clustering
- `data/lidar.annotations.h5` — confirmed annotations for benchmarking

## Viewer

```bash
python run.py --scenario scenario_1
python run.py --scenario scenario_1 --clustering-config configs/flic.py
```

For camera projection, install `maritime_urban_tracking` separately and add
`--mode both --dataset-root /path/to/MUT`.

| Key | Action |
| --- | --- |
| ← / → | Previous / next scan |
| Space | Play / pause |
| I / L | Cycle point colors / toggle land |
| C | Toggle cluster colors |
| `,` / `.` | Previous / next parameter set |
| B / R | Toggle bird's-eye view / reset view |
| N | Edit annotations (requires GNSS trajectories) |
| 5 | Click two returns to measure vertical separation |

On annotated scans, the 3D kayak outline is shifted 0.30 m forward for display only.

## Benchmark

```bash
python -m scripts.benchmark configs/flic.py
python -m scripts.plot_results results/flic_direct
```

The benchmark reports vessel-level B³ precision and recall, cluster counts
and runtime. Change `EXPERIMENT_NAME` before rerunning.

Run the tests without data using `python -m unittest discover -s tests`.
