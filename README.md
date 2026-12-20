# LiDAR visualizer

```bash
python run.py lidar.h5 --mode lidar
python run.py lidar.h5 --mode camera --dataset-root /path/to/MUT
python run.py lidar.h5 --mode both --dataset-root /path/to/MUT
```

| Key | Action |
| --- | --- |
| Left / Right | Previous / next LiDAR frame |
| Space | Play / pause |
| I | Ring → range → intensity → reflectivity → ambient |
| L | Show all ↔ non-land only (normal view) |
| C | Toggle clustering / normal colors; cancel selection in annotation mode |
| , / . | Previous / next clustering configuration (same frame and camera position) |
| N | Toggle annotation editing (disables clustering view) |
| P | Show/hide vessel estimate and buffer |
| B | Toggle true bird's-eye view |
| R | Reset view |
| F | Follow next GNSS vessel continuously; cycle through vessels and then turn follow off |
| W / S | Pan up / down |
| A / D | Move left / right |
| E / Z | Move up / down in 3D; towards / away from bird's-eye plane |
| 1 / 2 / 3 | LiDAR point size |
| 5 | Toggle two-point height measurement in LiDAR window |
| J / K | Previous / next camera image, LiDAR frame unchanged |
| U | Restore nearest camera image |
| Q / Escape | Quit camera-only window |

### Optional visual-only kayak contour adjustment

For thesis screenshots, the displayed 3D kayak contour is shifted **0.30 m**
forward along its GNSS heading on frames with saved annotations. Its original
shape, width, length, height and heading are unchanged. This does not change
the GNSS trajectory, annotations, clustering, camera projection or the 2D
bird's-eye contour. Adjust `KAYAK_CONTOUR_FORWARD_M` near the top of
`lidar_viewer/viewer.py` to fine-tune the offset (negative values move it back).
This shifted outline is an illustrative visual guide, not the original GNSS position.

### Measure vertical separation (key 5)

In the LiDAR window, press **5**, then left-click two displayed points (red then blue
markers). The terminal prints each point's laser ring, original LiDAR XYZ, and
its vertical coordinate in the transformed PIREN frame, followed by the absolute
vertical difference in metres. A third click starts a fresh pair. Press **5** again
to restore normal mouse navigation. Zoom in first to select the desired returns
accurately. The click is matched to the nearest displayed point within 12 pixels.

This is a **point-to-point vertical difference**, not a measurement of the waterline.
The measuring mode does not modify annotations or LiDAR measurements. It requires
`frames/lidar_to_piren` and can be used without enabling annotation editing.

## Clustering configuration

Register each recording once in `configs/common.py`:

```python
from pathlib import Path

DATA_DIR = Path("data")

DATASETS = {
    "scenario_1": {
        "lidar": "lidar.h5",
        "annotations": "lidar.annotations.h5",
    },
    "scenario_2": {
        "lidar": "other.h5",
        "annotations": "other.annotations.h5",
    },
}

RESULTS_DIR = Path("results")
```

Configure `DATA_DIR` for your dataset location; relative paths are resolved
from the directory in which you run the commands. The second entry is an example.

Choose the scenarios and parameter combinations in `configs/dbscan.py`:

```python
METHOD = "dbscan"
EXPERIMENT_NAME = "dbscan_baseline"
SCENARIOS = ("scenario_1", "scenario_2")

PARAMETERS = {
    "dimensions": ("xy", "xyz"),
    "eps": (0.25, 0.4, 0.6),
    "min_samples": (3, 5),
}
```

The supplied config initially selects only `scenario_1`. Add registered scenario names
when you want to benchmark them. `PARAMETERS` is shared by the viewer and benchmark;
its Cartesian product gives 12 configurations in this example. Other clustering
methods can have separate experiment config files.

### Visualize clusters

```bash
python run.py --scenario scenario_1 --clustering-config configs/dbscan.py
```

The viewer starts in clustering mode using the **first** configuration. Press **.** for the next configuration or **,** for the previous one; the current frame and camera view stay unchanged. Configuration changes rerun clustering only for the selected configuration on the displayed frame. The current `config_id`, parameters, number of clusters, and runtime are printed and shown in the legend window.

Press **C** to switch between clustering and normal colors. Cycling configurations also turns clustering view back on. The LiDAR camera projection uses the same cluster colors in `--mode both` or `--mode camera`. The camera retains the original LiDAR-to-camera projection and image synchronization; only the projected point colors change. Press **C** in either window to toggle the cluster overlay, and **,** / **.** to switch configurations.

To see clusters in both Open3D and the camera image:

```bash
python run.py --scenario scenario_1 --mode both --dataset-root /path/to/MUT \
    --clustering-config configs/dbscan.py --annotated-frame 0
```

Press **F** to follow the current vessel across LiDAR frames, including during playback and in bird's-eye view. Repeated **F** presses select the next vessel and, after the last one, disable following. **R** resets the view and disables following. GNSS trajectories are required (`Trajectories` directory or `--trajectories-dir`).

To start at the first confirmed annotated frame without knowing its source index:

```bash
python run.py --scenario scenario_1 \
    --annotated-frame 0 --clustering-config configs/dbscan.py
```

Use `--scenario scenario_2` to inspect a different registered scenario.
The visualizer displays one scenario at a time and can also be launched with a direct HDF5 path.

`--annotated-frame` is zero-based among confirmed annotations; `--frame` is zero-based among all scans stored in the processed LiDAR HDF5. They cannot be used together. You do **not** need annotations to display clusters on an ordinary frame.

Clustering always uses **valid, range-retained, finite points with `environment_class == 2`**. Land and unclassified points are excluded, independently of the normal viewer's `L` visibility mode. All selected non-land points are retained; DBSCAN noise becomes singleton clusters. Clustering is automatically disabled when annotation editing starts so annotation controls and colors remain unchanged.

### Benchmark

```bash
python -m scripts.benchmark configs/dbscan.py
```

The benchmark finds confirmed annotated frames automatically in **each selected scenario**
and runs every combination in `PARAMETERS`. All selected scenarios must have
matching annotation files. It writes:

```text
results/dbscan_baseline/
    frame_metrics.csv
    vessel_metrics.csv
    cluster_contamination.csv
    metadata.json
```

The CSV files join on `(scenario_id, source_index, config_id)`; the JSON maps configuration IDs to parameters and records the file paths, source sequence,
vessel identities, and frame count for each scenario. The frame score is the macro-average over vessels present in that frame. Missing vessel scores are blank, not zero. Ambiguous annotated points (`-2`) remain in the clustering input but do not enter the metrics. Runtime excludes loading and scoring.

Existing experiment folders are not overwritten; change `EXPERIMENT_NAME` to save another run.

Run the tests:

```bash
python -m unittest discover -s tests
```

### Plot benchmark results

After running the benchmark, generate plots with:

```bash
python -m scripts.plot_results results/dbscan_baseline
```

This creates `results/dbscan_baseline/plots/config_summary.csv` and the
following PNG/PDF figures per scenario:

- `01_precision_recall`: vessel-restricted B³ precision versus recall.
- `02_vessel_fragmentation`: precision and recall versus clusters per vessel, separately for each vessel.
- `03_runtime`: median runtime with 10th–90th percentile intervals across frames.
- `04_precision_variability`: per-configuration vessel B³ precision (median,
  10th–90th percentile, and observed minimum). Each minimum is labeled with its
  source-frame index, so one poor configuration cannot dominate the display.
- `05_contamination_by_config`: one highest-impact vessel-associated cluster
  per configuration **and vessel**, showing vessel, background, and other-vessel
  composition (requires `cluster_contamination.csv`).

The old precision–total-clusters plot and frame-quality heatmap are removed.
The plots use the same method encodings and metadata. The diagnostic CSVs are:

- `frame_precision_cases.csv`: every frame/vessel/configuration score, sorted by
  B³ precision.
- `precision_tail_by_config.csv`: median, 10th/90th percentile, minimum, and
  worst frame for **each** configuration and vessel. The percentiles are
  empirical across annotated frames, not confidence intervals.
- `cluster_contamination_cases.csv`: every vessel-associated cluster, sorted by
  impact on vessel precision, including frame, configuration, cluster ID,
  vessel points, background points, other-vessel points, and purity.
- `worst_cluster_by_config.csv`: the selected worst cluster from **each**
  configuration and vessel, ranked within the group by
  `n_vessel_points * (1 - vessel_purity)` and requiring ≥3 vessel points.

The complete case CSVs retain events omitted from the figures. Use their
`annotated_frame_index` with `run.py --annotated-frame <index>` to inspect a
case in the visualizer.

The updated benchmark writes `cluster_contamination.csv` alongside the original
`frame_metrics.csv`, `vessel_metrics.csv`, and `metadata.json`. Purity is the
fraction of **non-ambiguous annotated points** in that cluster belonging to the
named vessel. Ambiguous points (`-2`) are included in clustering but excluded
from the purity denominator. The cluster-composition plot takes at most one representative cluster per
configuration and vessel. It excludes ambiguous labels from purity, and
selects the most consequential cluster by the number of vessel points
multiplied by its contamination fraction. A low precision-loss configuration
can therefore still show a nearly pure cluster.

Existing benchmark results can generate the per-configuration precision plot;
the cluster-composition plot requires `cluster_contamination.csv`.

The original benchmark CSVs are never changed by plotting.

Results created before B³ recall was added cannot be plotted by this version;
run the benchmark again under a **new** `EXPERIMENT_NAME`. The benchmark never
overwrites an existing experiment directory.

### Bogoslavskyi–Stachniss range-image segmentation (IROS 2016)

The implementation in `clustering/bogoslavskyi.py` follows the paper's four-neighbor
range-image connectivity criterion. For each neighboring pair, it computes

`beta = atan2(d2 * sin(alpha), d1 - d2 * cos(alpha))`,

with `d1 >= d2` and `alpha` the angle between their beam directions. A pair
is connected when `beta > theta_deg`; connected components become clusters.
The horizontal range-image boundary wraps around. Missing, land, and
unclassified pixels cannot connect two clusters; isolated non-land pixels
remain singleton clusters.

The beam separation `alpha` is computed from the directions of the stored
sensor-frame XYZ points rather than assuming constant angular increments.
This is appropriate for the organized 32×1024 Ouster data in this project.
It does not use intensity, reflectivity, vessel annotation labels, or
information from other frames. The method has **one tunable parameter**,
`theta_deg`. The paper uses 10° as its default. The grid stays in the
export's stored scan layout; no additional destaggering is performed.

To inspect the result:

```bash
python run.py --scenario scenario_1 \
  --clustering-config configs/bogoslavskyi.py --annotated-frame 0
```

The first configuration is **10°**. Press `.` or `,` to cycle through the
other threshold values, and `C` to toggle cluster coloring. For the camera
projection, add `--mode both --dataset-root /path/to/MUT`.

Benchmark and plot with exactly the same scripts as DBSCAN:

```bash
python -m scripts.benchmark configs/bogoslavskyi.py
python -m scripts.plot_results results/bogoslavskyi_baseline
```

The benchmark writes the same vessel-restricted B³ precision/recall,
cluster counts, runtime, and per-cluster contamination metrics. It will not
overwrite existing experiment directories; change `EXPERIMENT_NAME` to rerun.

**Implementation distinction:** the paper labels connected components using
BFS, whereas this implementation constructs the equivalent four-neighbor
adjacency graph and labels its connected components using SciPy. Processing
starts from the already organized XYZ export rather than raw range packets.
Consequently, timing measurements are **not** directly comparable to the
paper's original C++ implementation. No separate ground-removal stage is used:
the existing preprocessing classification already determines which non-land
measurements are eligible for clustering.

Reference: I. Bogoslavskyi and C. Stachniss, *Fast Range Image-Based
Segmentation of Sparse 3D Laser Scans for Online Operation*, IROS 2016.
https://www.ipb.uni-bonn.de/pdfs/bogoslavskyi16iros.pdf

### Burger–Naujoks–Wünsche dual-decomposition mesh-graph clustering (ITSC 2018)

`clustering/burger.py` implements the paper's three-stage organization:

1. **Vertical bottom-up clustering** groups ordered laser returns using the
   current cluster centroid and the paper's combined horizontal-distance and
   height-difference score (Equations 1–5).
2. **Horizontal scan-line clustering** evaluates overlapping three-point
   neighborhoods, their straightness and the two ray-relative pair angles
   (Equations 6–9; Algorithm 2). It advances two columns per triplet.
3. **Fusion** forms connected components from the vertical and horizontal
   associations, corresponding to Algorithm 3.

Only valid, retained, classified non-land returns are input to the algorithm.
There is no minimum cluster size or point removal; isolated measurements get
singleton labels. Neither the clusterer nor its parameter selection uses
vessel ground-truth labels.

The paper gives these nominal settings:

| Parameter | Nominal | Interpretation |
| --- | ---: | --- |
| `ka` | 0.89 | Vertical XY-distance scale |
| `kb` | 1.3 | Vertical height-difference scale |
| `kc` | 1.6 | Horizontal 3D-distance scale |
| `kd` | 30 | Horizontal angle-loss scale, degrees |
| `tv` | 0.50 | Vertical merging score threshold |
| `th` | 0.45 | Horizontal merging score threshold |

Two independent, nine-configuration sweeps are provided. Their first entries
are always the original paper settings:

- `configs/burger.py` varies `tv = (0.50, 0.40, 0.60)` and
  `th = (0.45, 0.35, 0.55)` with the published steepness factors.
- `configs/burger_distance.py` keeps `tv = 0.50, th = 0.45` and varies
  `ka = (0.65, 0.89, 1.20)`, `kc = (1.20, 1.60, 2.00)`.

Inspect either sweep in the existing LiDAR visualizer:

```bash
python run.py --scenario scenario_1 --clustering-config configs/burger.py --annotated-frame 0
python run.py --scenario scenario_1 --clustering-config configs/burger_distance.py --annotated-frame 0
```

For the original camera overlay, add `--mode both --dataset-root /path/to/MUT`.
Use `.` / `,` to cycle configurations, `C` to toggle cluster colors, and `F`
to follow a GNSS vessel across frames. Configuration changes do not use the
annotations except when selecting an annotated starting frame.

Run evaluations and plot the standard metrics:

```bash
python -m scripts.benchmark configs/burger.py
python -m scripts.plot_results results/burger_baseline

python -m scripts.benchmark configs/burger_distance.py
python -m scripts.plot_results results/burger_distance_sensitivity
```

If a results directory exists, change `EXPERIMENT_NAME` before benchmarking.
`configs/common.py` specifies where the LiDAR and annotation files live.

**Differences from the publication:** The paper uses a calibrated Velodyne
HDL-64 mesh built from packet timing and beam geometry, with synthetic vertices for missing returns and a randomly offset horizontal
starting position. Here the input is the exported 32×1024 Ouster grid; laser
channels are sorted by their observed elevation. Optional reconstructed vertices
are supported, but no timing-based mesh correction or beam destaggering is performed. Horizontal
triplets start deterministically at column zero, and the angle definitions
for `beta2` and `beta3` follow the geometry of Fig. 3 because the paper
provides no separate algebraic expressions for them. Graph fusion is
performed with SciPy connected components instead of the authors' BFS. This
is a paper-based **adaptation**, not a bit-exact reproduction of their original
implementation. The synthetic-vertex interpolation is an approximation,
not reconstruction with original Velodyne beam calibration.

Publication: P. Burger, B. Naujoks and H.-J. Wünsche,
*Fast Dual Decomposition based Mesh-Graph Clustering for Point Clouds*,
ITSC 2018, pp. 1129–1135, DOI: 10.1109/ITSC.2018.8569999.

### Optional missing-return reconstruction (Burger & Wünsche, IV 2018)

The earlier Burger & Wünsche paper, Section III-D.4, specifies interpolation
between obstacle returns when a run of invalid returns contains fewer than
`tgmax=30` vertices and the endpoints are closer than `tdmax=1.3 m`.
`burger_cluster(..., bridge_missing=True)` implements this step on the Ouster
range-image grid before the original vertical/horizontal clustering and fusion.

- Only genuine no-return cells (`valid_return == False`) can be filled.
  Land, unclassified valid returns, and range-filtered returns cannot be bridged.
- Both endpoints must be existing, retained, classified non-land measurements.
- Missing ranges are linearly interpolated; intermediate ray directions are
  estimated by normalized interpolation between endpoint directions. This is
  an Ouster adaptation because native beam intrinsics and packet timing are
  unavailable in the HDF5 export. Vertical filling is limited to beams whose
  elevation order can be inferred from retained points.
- Artificial vertices exist only during graph construction; final labels and
  all evaluation metrics refer exclusively to the original non-land returns.
  No synthetic LiDAR measurements are passed to the PMBM tracker.

The default `bridge_missing=False` preserves the previous Burger baseline.
Two new configurations separate the reconstruction effect from sensitivity:

| Config | Parameters | Runs on 50 frames |
| --- | --- | ---: |
| `configs/burger_completion.py` | Reconstruction off/on; 30, 1.3 m | 100 |
| `configs/burger_completion_sensitivity.py` | `max_missing=(3,10,30)`, `max_endpoint_distance=(0.7,1.3,2.0)` | 450 |

```bash
python run.py --scenario scenario_1 --clustering-config configs/burger_completion.py --annotated-frame 0
python -m scripts.benchmark configs/burger_completion.py
python -m scripts.plot_results results/burger_missing_return_ablation

python -m scripts.benchmark configs/burger_completion_sensitivity.py
python -m scripts.plot_results results/burger_missing_return_sensitivity
```

As usual, set the LiDAR and annotation paths in `configs/common.py` and change
`EXPERIMENT_NAME` before rerunning an existing experiment.

Reference: P. Burger and H.-J. Wünsche, *Fast Multi-Pass 3D Point Segmentation
Based on a Structured Mesh Graph for Ground Vehicles*, IEEE IV, 2018,
Section III-D.4.

## FLIC — Fast LiDAR Image Clustering

Reference: F. Hasecke, L. Hahn, A. Kummert, *FLIC: Fast Lidar Image Clustering*, arXiv:2003.00575v2, Sections III-B.1–2 (2020); ICPRAM 2021.

**Run the visualizer**

```bash
python run.py --scenario scenario_1 --clustering-config configs/flic.py --annotated-frame 0
```

Cycle configurations with `,` / `.`, or select `configs/flic_maps.py` and `configs/flic_sensitivity.py` for the Map Connection variants.

**Run the benchmarks**

```bash
python -m scripts.benchmark configs/flic.py
python -m scripts.plot_results results/flic_direct
python -m scripts.benchmark configs/flic_maps.py
python -m scripts.plot_results results/flic_map_connections
python -m scripts.benchmark configs/flic_sensitivity.py
python -m scripts.plot_results results/flic_sensitivity
```

All experiments use the datasets specified in `configs/common.py`. Change `EXPERIMENT_NAME` before repeating an experiment; the benchmark will not overwrite earlier results. The plotted benchmark still evaluates vessel-restricted B³ precision and recall, fragmentation, runtime, and the per-configuration contamination tails.

### Method and fidelity

* The algorithm is run on the **native organized scan**. The 32 Ouster channels are sorted by their inferred actual elevation rather than assuming channel ID represents elevation order. Beam elevation is estimated from valid sensor returns before the non-land restriction, but only selected non-land points participate in clustering.
* Adjacent **horizontal and vertical** range-image measurements are tested with Equation (4), the cosine-law **squared 3D Euclidean distance**, against `distance_m**2`. There is **no diagonal or global k-NN search** in the direct-neighbor method.
* Three binary images (occupancy, horizontal connections, vertical connections) are represented by an interleaved binary lattice and labeled using **four-connected `scipy.ndimage.label`**, following Figure 4 and Section III-B.1.
* Map Connections use **separately sampled, reduced-resolution maps**. Existing component IDs are merged when two map-connected measurements satisfy the same 3D distance test; no artificial measurements are inserted.
* No ground extraction is performed. The project's existing valid, range-retained, `environment_class == 2` selection replaces FLIC's ground extraction for an apples-to-apples comparison with the other methods. No land (1) or unclassified (0) point enters the clustering.
* FLIC's **100-point minimum object size** is deliberately omitted. In this tracking study every selected point, including isolated points and small kayak clusters, must have a cluster label. Hence these results are not directly comparable to the paper's instance-detection scores.
* The paper does not explicitly state whether to join the scan seam. As an image CCL implementation, this code does **not** connect the left and right image boundaries, following the paper's ordinary nonperiodic binary-image labeling.

**Important reproducibility limitation (Map Connections):** The paper explicitly describes one connection map linking each second range-image measurement and illustrates the six-map layout in Figure 7, but does **not** publish a full machine-readable list of map phases, sampling offsets and the 14-map layout. An author-verified reference implementation was not available. Consequently the direct-neighbor core follows the documented method, while the six- and fourteen-map schedules in `clustering/flic.py` are **explicit, deterministic figure-inspired approximations**, **not claims of exact reproduction** of the author's MC schedules. The configurations intentionally retain the paper's names (0, 1, 6, 14) for comparison, and the precise schedule is available as `MAPS` in that module. Do not attribute numbers from these two approximations to the authors' actual implementation.

Map schedules: each tuple `(row_stride, col_stride, row_phase, col_phase)` samples a sparse map and connects immediate neighbors *of that map*, subject to the same 3D distance threshold. `1 MC` samples the even/even stride-two map. `6 MC` includes all four stride-two phases and two stride-four phases. `14 MC` adds eight further stride-four phases. These maps are nested so additional maps cannot split an existing component.

The published distance of **0.8 m** is evaluated explicitly. Additional values 0.3–1.0 m are provided for the different 32-beam Ouster resolution. Runtime refers to this Python implementation on the current system, **not** to the paper's published sensor or CPU.

## Controlled reflectivity comparison

This addition tests the four variants below with identical distance thresholds:

| Config | Geometry | Radiometry |
| --- | --- | --- |
| `configs/euclidean.py` | 3D KD-tree Euclidean connected components | None |
| `configs/euclidean_reflectivity.py` | Same Euclidean graph | Raw Ouster reflectivity difference |
| `configs/flic_compare.py` | FLIC's four-neighbor range-image graph; 0 Map Connections | None |
| `configs/flic_reflectivity.py` | Same FLIC graph; 0 Map Connections | Raw Ouster reflectivity difference |

Spatial thresholds are `0.3`, `0.5`, `0.8` meters. The radiometric variants test
`75`, `150`, `300`, `600` **raw sensor-provided reflectivity units**. Unlike the
paper's Hesai intensity threshold (`4.4`), these thresholds are exploratory and
cannot be carried directly across sensor models. All radiometric comparisons use
`abs(R_i - R_j) < reflectivity_threshold`, computed after casting `uint16` readings
to floating point to prevent unsigned subtraction wraparound.

The Euclidean implementation follows Algorithm 1 of Poltak et al. (2026): 3D
KD-tree radius neighborhoods connected by region growing. It uses sparse graph
connected components, which give exactly the same partition as the paper's BFS.
The optional separate `r` and `d_th` in that paper are here both represented by
one `distance_m` threshold; the paper's reported experiment likewise tests a
single `d_th=0.3 m`. It does not impose a minimum size or discard isolated
points. FLIC and FLIC+R use the *same* scan neighbors and distances, with the
radiometric criterion applied after the geometric test. In these matched runs,
Map Connections are disabled in both FLIC variants, preventing an additional
confounding factor. The original `configs/flic.py`/`configs/flic_maps.py` are
still available. These adaptations use reflectivity rather than intensity,
and therefore are **not claimed to reproduce Poltak's original sensor results**.

All methods cluster only retained non-land points (`environment_class == 2`).
Even isolated points form singleton clusters. Ground-truth annotations are
never used as clustering input.

Launch a particular method in the LiDAR viewer:

```bash
python run.py --scenario scenario_1 --clustering-config configs/euclidean_reflectivity.py --annotated-frame 0
python run.py --scenario scenario_1 --clustering-config configs/flic_reflectivity.py --annotated-frame 0
```

Run each of the four experiments and generate the established evaluation plots:

```bash
python -m scripts.benchmark configs/euclidean.py
python -m scripts.benchmark configs/euclidean_reflectivity.py
python -m scripts.benchmark configs/flic_compare.py
python -m scripts.benchmark configs/flic_reflectivity.py

python -m scripts.plot_results results/euclidean_control
python -m scripts.plot_results results/euclidean_reflectivity
python -m scripts.plot_results results/flic_control
python -m scripts.plot_results results/flic_reflectivity
```

Use a new `EXPERIMENT_NAME` to avoid overwriting existing results. To produce
matched, cross-method figures and a per-configuration summary:

```bash
python -m scripts.compare_reflectivity \
  results/euclidean_control results/euclidean_reflectivity \
  results/flic_control results/flic_reflectivity \
  --output results/reflectivity_comparison
```

The four-method figures show baseline (open markers) and radiometric (filled
markers), for each 3D distance threshold, plus the paired change in B³
precision and recall as the radiometric threshold changes.

### Vilariño et al. (2017) graph-based segmentation

Reference: D. L. Vilariño, J. C. Cabaleiro, J. Martínez, F. F. Rivera,
T. F. Pena, *Graph-based approach for airborne light detection and ranging
segmentation*, Journal of Applied Remote Sensing **11** (2017), 015020,
DOI: 10.1117/1.JRS.11.015020. Paper supplied by the thesis author.

`clustering/vilarino.py` provides the **published core algorithm** plus
explicitly distinguished optional adaptations:

1. A 4-D feature vector `(x,y,z,I)` with paper feature weights
   `(wx,wy,wz,wI)=(0.5,0.5,1,0.1)`. The implementation uses the squared
   weighted Euclidean metric `wx*dx²+wy*dy²+wz*dz²+wI*dI²` for both
   neighborhood search and edge weights (Sec. 2.1). The feature-weight
   distance is described in the paper, but its exact FLANN scaling and
   handling of tied neighbors are **not specified**. We use an **exact**
   `scipy.spatial.cKDTree` rather than the authors' approximate FLANN search;
   the graph need not be bit-identical. `neighbors=k` counts *other* points.
   Each directed kNN relation contributes one undirected edge (unique pairs).
2. Sort edges by **increasing weight** and initialize singleton components.
   Accept an edge between different components A and B iff
   `w < min(Int(A)+offset(A), Int(B)+offset(B))`, where `Int` is the **largest
   accepted MST edge** in the component, initially zero (Eq. 1). Each merge
   updates component size and `Int=max(IntA, IntB, w)`. Equal-weight edges
   use a deterministic endpoint order; the paper does not specify tie order.
3. `offset_model='size'` uses the paper's Eq. (2), `K/|C|`, with
   `calibration=K`. `offset_model='paper_piecewise'` implements its Eq. (3):
   `K=100` for edges **below the global mean edge weight** and `K=50` for
   edges at or above the mean (`calibration=100`), with offset `K/|C|` when
   `|C|<=xi` and `K/(10|C|)` for larger components (`xi=20000`). Equality
   at `xi`, unspecified in the paper, uses the smaller-size branch.
   This paper's dataset-based calibration is *not* expected to transfer
   unchanged to the Ouster intensity distribution.
4. `interlaced_parts=P` implements Sec. 4 and Algorithm 1: distribute the
   already sorted edge list into P disjoint, round-robin sets; segment each
   graph independently using all input nodes; finally **intersect** the P
   partitions. A pair of points shares a final label only if it shares a
   component in **every** partial segmentation. `P=1` is the ordinary
   algorithm; the paper reports `P=4` as a useful setting for its datasets.
   This implementation is sequential; **runtime is not comparable** to the
   authors' OpenMP implementation.
5. All valid, retained, non-land input points get a label. Even singleton
   components are preserved. No vertex is removed merely for being small;
   this differs from the paper's optional exclusion of clusters with 15 or
   fewer points from *some reported statistics*. No labels from ground-truth
   vessel annotations enter graph construction.

**Three independently selectable experiments:**

- `configs/vilarino.py`: paper Eq. (2) using **Ouster intensity** and original
  weights; k=10/20, P=1/4.
- `configs/vilarino_paper_piecewise.py`: paper Sec. 3 calibrated Eq. (3)
  using Ouster intensity; same k and P choices.
- `configs/vilarino_reflectivity.py`: **adaptation**, replacing intensity with
  Ouster reflectivity; sweeps feature scale, K and interlacing. The original
  authors did **not** test Ouster reflectivity; their raw intensity and our
  reflectivity units are not interchangeable.
- `configs/vilarino_scan.py`: **additional thesis adaptation**; replaces the
  paper's 4-D kNN graph with four-neighbor connectivity on the organized
  scan (beam rows sorted by inferred elevation). Uses the same adaptive
  weight/merge criterion, but this is **not Vilariño's published graph**.
  No wrap-around at the horizontal scan seam, following existing FLIC code.
  Interlacing an extremely sparse scan graph can degenerate to singleton
  components: each separate graph has too few alternate connecting paths.

A feature scale of `0.01` means an Ouster reflectivity difference of 100
enters the weighted metric as difference 1 before multiplication by `wI`.
Without such a scale, the raw 16-bit reflectivity channel could dominate the
meter-valued XYZ coordinates. The feature scale is an **experimental
adaptation** and must be reported in any thesis comparison. The calibration
parameter `K` has units of weighted **squared feature distance**, not meters.

To visualize/benchmark/plot any of the configs:

```bash
python run.py --scenario scenario_1 \
    --clustering-config configs/vilarino_reflectivity.py --annotated-frame 0
python -m scripts.benchmark configs/vilarino_reflectivity.py
python -m scripts.plot_results results/vilarino_reflectivity_knn
```

Cycle configurations using `.` and `,`. Update the `DATA_DIR` and dataset
entries in `configs/common.py` if needed. The existing B³, cluster
contamination, cluster-count and runtime reporting are unchanged.

**Fair comparison:** Paper-original 4D kNN and scan4 differ in neighborhood
structure, and the numerical edge weights differ between intensity and
scaled reflectivity. For clean ablation, keep `K`, `P`, feature weights,
feature scale, and the included input measurements constant when comparing
candidate graph topologies. Do not claim one method is better on the basis
of a single setting: different neighborhood structure changes the
weighted-edge distribution, so calibration requires a sweep.

To combine the separate benchmark runs into one comparison table:

```bash
python -m scripts.compare_vilarino \
  results/vilarino_paper_intensity \
  results/vilarino_paper_piecewise_intensity \
  results/vilarino_reflectivity_knn \
  results/vilarino_reflectivity_scan4 \
  --output results/vilarino_comparison.csv
```

The comparison CSV records both mean B³ scores, mean cluster count and
median runtime together with the full parameter settings. Use it to compare
matching configurations; do not compare the intensity and reflectivity
versions without accounting for their different sensor units and scales.

## Controlled scan-graph ablation: A/B/C/D

The controlled experiment requested for the thesis is implemented in
`clustering/scan_ablation.py`. **This is NOT the original four-dimensional
KNN algorithm from Vilariño et al.** It is a scan-structured adaptation that
isolates the effects of (a) the merging rule and (b) reflectivity.

All four methods use exactly the same graph: vertices are all retained valid
non-land measurements (`environment_class == 2`); undirected edges connect
horizontally or vertically adjacent occupied cells in the elevation-ordered
range image. There is no horizontal seam wrap, no FLIC map connections,
no missing-return completion, no interlacing, no minimum cluster size, and
no use of vessel annotations during clustering. Every included point gets a
cluster label. The graph's nodes and candidate edges are identical for A–D.

| Variant | Edge weight | Rule |
|---------|-------------|------|
| A | `||p_i - p_j||²` | FH/Vilariño adaptive merging, `Int(C)+K/size(C)` |
| B | `||p_i-p_j||² + (s (R_i-R_j))²` | Same FH/Vilariño adaptive merging |
| C | `||p_i-p_j||²` | Fixed test `||p_i-p_j|| < d` + connected components |
| D | XYZ plus Ouster reflectivity | Fixed tests `||p_i-p_j|| < d` **and** `abs(R_i-R_j)<t` + CC |

The *calibration K* in A/B has units of squared feature distance because edge
weights are squared. The reflectivity scale `s` converts the raw Ouster
reflectivity difference into an equivalent distance-like feature component.
It is **not** the intensity scaling used in Vilariño's airborne experiments.
A and B compare at identical `K` (but their weights change); C and D compare
at identical `d` (the extra radiometric threshold filters edges). Adaptive
merging does not have a separate hard spatial-distance gate; the four variants
share edge topology, not necessarily identical acceptance behavior.

### Run the benchmark

The original `configs/common.py` defaults remain usable on the original
machine. To use other file locations, the benchmark also accepts these two
environment variables:

```bash
export LIDAR_H5='/path/to/lidar.h5'
export LIDAR_ANNOTATIONS_H5='/path/to/lidar.annotations.h5'
python -m scripts.benchmark configs/ablation_a.py
python -m scripts.benchmark configs/ablation_b.py
python -m scripts.benchmark configs/ablation_c.py
python -m scripts.benchmark configs/ablation_d.py
python -m scripts.compare_scan_ablation
```

The benchmark refuses to overwrite an existing experiment directory. For a
rerun, archive or remove the corresponding `results/scan_ablation_<letter>`
directory first. The visualizer accepts any of the config files, e.g.:

```bash
python run.py --scenario scenario_1 \
  --clustering-config configs/ablation_b.py --annotated-frame 0
```

Run the whole regression suite:

```bash
python -m unittest discover -s tests -q
```

### Scope and preliminary findings (50 consecutive annotated frames)

The sweep uses 13 A settings (`K`), 52 B settings (`K x s`), 13 C settings
(`d`), and 65 D settings (`d x t`), **7,150 clustering runs**. Source frames
are consecutive and correlated; descriptive averages are not confidence
intervals or estimates of generalization to other sequences. Weights and
thresholds were explored on the evaluation frames, not chosen on a separate
training set. The standalone B³ metrics do not establish tracking performance.

| Example | Mean B³ precision | Mean B³ recall | Mean clusters/scan | Median runtime |
|---------|------------------:|---------------:|-------------------:|---------------:|
| A, K=200 | 0.841 | 0.947 | 54.6 | 5.23 ms |
| B, K=200, s=.003 | 0.874 | 0.905 | 58.0 | 5.94 ms |
| C, d=.8 m | 0.881 | 0.829 | 65.6 | 0.99 ms |
| D, d=.8 m, t=600 | 0.895 | 0.738 | 79.7 | 1.00 ms |
| A, K=5 | 0.919 | 0.747 | 71.9 | 5.49 ms |
| B, K=5, s=.001 | 0.918 | 0.650 | 78.3 | 6.41 ms |

Fixed C and D were verified to yield *identical partitions* to existing
0-Map-Connection FLIC at five threshold combinations on all 50 real frames
(250 comparisons). The independent suite contains 93 passing tests.

`results/scan_ablation_comparison/configuration_summary.csv` has all 143
configurations and quantiles of per-frame B³ precision;
`matched_effects.csv` compares each B with its same-K A, and each D with its
same-distance C. `matched_frame_effects.csv` records all frame-level deltas.
All four original benchmark folders contain frame/vessel metrics and
vessel-cluster contamination reports, as well as metadata with exact settings.

**Interpretation:** At identical fixed spatial thresholds, adding reflectivity
improves precision at the cost of recall. The adaptive method shows a similar
tendency, but because its edge ordering and region thresholds respond to the
new weights, its response is not strictly monotone. Some B configurations are
competitive on the precision/recall frontier, though adaptive segmentation
is appreciably slower than fixed scan-neighbor thresholding in this Python
implementation. Inspect worst contaminated cases and perform tracking-level
evaluation before selecting a final method.

## High-precision FLIC and 4D-weighted scan-edge experiment (November 2026)

### Implementation / provenance

New method `flic_weighted` in `clustering/flic.py` uses the same organized scan
neighborhood as original zero-map FLIC, and adds a **soft, squared 4D edge
weight** instead of the previous independent reflectivity hard gate:

    squared_cost(i,j) = ||xyz[i]-xyz[j]||^2 + (reflectivity_scale*(R[i]-R[j]))^2
    connected iff squared_cost(i,j) < distance_m^2

The geometry term is in metres squared. `reflectivity_scale` is in metres
per reflectivity unit. It is not the Hesai intensity calibration used in the
Vilariño paper. This is an original *adaptation* of the 4D feature-weighting
idea to FLIC's scan-structured candidate edges, not a reproduction of either
paper's full algorithm. The earlier `scan_ablation` variant B already combines
these 4D weighted edges with the Felzenszwalb--Huttenlocher adaptive merging
rule; `flic_weighted` tests the same type of cost using a fixed threshold.

The implementation retains every included `environment_class == 2` point,
including isolated points. No vessel annotations are used to build edges.
`map_connections=1` uses the project's existing stride-two phase-0 schedule;
other map counts remain approximate reconstructions, not author-verified.

### Run in the viewer

    python run.py --scenario scenario_1 --clustering-config configs/flic_precision_95.py --annotated-frame 0
    python run.py --scenario scenario_1 --clustering-config configs/flic_weighted_example.py --annotated-frame 0

### Reproduce the high-precision study

Set `LIDAR_H5` and `LIDAR_ANNOTATIONS_H5` to the corrected input paths, then:

    python scripts/tune_flic_weighted.py
    python -m unittest discover -s tests -q

The script tests 84 combinations on the 50 annotated scans, in both halves:
- FLIC geometrical only: distance_m 0.25, 0.275, 0.3, 0.325, 0.35, 0.4, 0.45;
  map connections 0 or 1.
- Weighted 4D: same geometry and maps, with scales 0.0003, 0.0007, 0.001,
  0.002, 0.003 metres/reflectivity-unit.

Metrics are macro-averaged across vessels present per frame, then across
frames. The script selects a configuration on the *first* 25 frames subject
to mean B³ precision >= 0.95, maximizing mean B³ recall. It reports the
*last* 25 frames without retuning. Because all 50 frames are consecutive,
the split is temporally correlated; evaluation on independent recordings is
still required. Choosing 0.275 m for more reliable mean precision is informed
by the full exploratory data and is not an unseen test result.

### Main observations

| Method | Mean precision (50) | Mean recall (50) |
|---|---:|---:|
| FLIC 0.30 m, 0 map connections | 0.955 | 0.696 |
| FLIC 0.275 m, 0 map connections | 0.975 | 0.665 |
| Weighted FLIC 0.275 m, 0 maps, 0.0003 scale | 0.979 | 0.603 |

For the 0.275 m geometry-only FLIC configuration, the worst day-cruiser
precision on an evaluated frame was approximately 0.853. Although the **mean**
precision exceeds 0.95, this does not imply all frames or all vessels do.
The 4D reflectivity term did not improve the observed precision--recall
tradeoff over the geometry-only method in this parameter sweep. Avoid
claiming that this rules out local reflectivity statistics or other graph
criteria.

The complete outputs are in `results/flic_high_precision_study/`:
`per_frame_results.csv`, `split_summary.csv`,
`train_selected_test_evaluation.csv`, `study_metadata.json`, and plots.
