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
| L | Show all ↔ non-land only (when classified) |
| P | Show/hide vessel estimate and buffer (LiDAR window) |
| B | Toggle true bird's-eye view in the LiDAR window |
| R | Reset bird's-eye view |
| 1 / 2 / 3 | LiDAR point size |
| J / K | Previous / next camera image, LiDAR frame unchanged |
| U | Restore nearest camera image |
| Q / Escape | Quit from camera-only window |

The camera projection always uses the original 3D LiDAR points, including
when the LiDAR window is in bird's-eye mode. The bird's-eye view uses
`frames/lidar_to_piren` and displays East right / North up.
### Vessel outlines

When `Trajectories/` exists next to `lidar.h5`, the LiDAR window shows
GNSS vessel footprints (bright) and their buffers (dim). Press `P` to
toggle both. Outlines work in 3D and BEV without changing LiDAR data.
The 3D outline is a horizontal footprint at the sensor's height, not a
3D vessel model. Camera projection remains unchanged.

Use `--trajectories-dir /path/to/Trajectories` to specify another folder,
and `--vessel-buffer-m 0.5` to override the buffer in meters. Otherwise,
the export's `vessel_buffer_distance` metadata is used when available.
Trajectory files require `pandas`, `pyarrow`, `scipy` and `shapely`.
