#!/usr/bin/env python3
"""Minimal LiDAR viewer with 3D and BEV."""
import argparse
from pathlib import Path

from lidar_viewer.data import OrganizedLidarSequence
from lidar_viewer.viewer import run_lidar_viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path, help="Processed MUT lidar.h5")
    parser.add_argument("--frame", type=int, default=0, help="Zero-based HDF5 frame index")
    parser.add_argument("--fps", type=float, default=5.0)
    args = parser.parse_args()
    with OrganizedLidarSequence(args.h5) as scans:
        run_lidar_viewer(scans, start_frame=args.frame, fps=args.fps)


if __name__ == "__main__":
    main()
