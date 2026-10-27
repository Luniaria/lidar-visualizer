#!/usr/bin/env python3
"""Run the LiDAR viewer, camera projection, or both."""
import argparse
from pathlib import Path

from lidar_viewer.data import OrganizedLidarSequence
from lidar_viewer.viewer import run_viewer


def main(default_mode: str = "lidar"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path, help="Processed MUT lidar.h5")
    parser.add_argument("--mode", choices=("lidar", "camera", "both"), default=default_mode)
    parser.add_argument("--dataset-root", type=Path, help="Original MUT dataset root")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max-sync-ms", type=float, default=50.0)
    parser.add_argument("--trajectories-dir", type=Path)
    parser.add_argument("--vessel-buffer-m", type=float)
    args = parser.parse_args()

    if args.mode in ("camera", "both") and args.dataset_root is None:
        parser.error("--dataset-root is required for camera and both modes")

    with OrganizedLidarSequence(args.h5) as data:
        camera = None
        if args.mode != "lidar":
            from lidar_viewer.camera import CameraViewer
            camera = CameraViewer(data, args.dataset_root, args.max_sync_ms)
        try:
            run_viewer(
                data, show_lidar=args.mode != "camera",
                start_frame=args.frame, fps=args.fps,
                trajectories_dir=args.trajectories_dir,
                vessel_buffer_m=args.vessel_buffer_m,
                on_frame=camera.on_frame if camera else None,
                poll_action=camera.poll_action if camera else None,
                camera_is_open=camera.is_open if camera else None,
                auxiliary_key_handlers={
                    ord("J"): lambda: camera.change_camera("camera_prev"),
                    ord("K"): lambda: camera.change_camera("camera_next"),
                    ord("U"): lambda: camera.change_camera("camera_nearest"),
                } if camera else None,
            )
        finally:
            if camera:
                camera.close()


if __name__ == "__main__":
    main()
