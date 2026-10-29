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
| B | Toggle bird's-eye view in the LiDAR window |
| R | Reset the current 3D or bird's-eye view |
| F | Focus on the next vessel (cycles through available vessels) |
| W / S | Pan up / down in the current view |
| A / D | Move left / right |
| E / Z | Move up / down in 3D; towards / away from the plane in bird's-eye view |
| 1 / 2 / 3 | LiDAR point size |
| J / K | Previous / next camera image, LiDAR frame unchanged |
| U | Restore nearest camera image |
| Q / Escape | Quit from camera-only window |