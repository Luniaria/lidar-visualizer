#!/usr/bin/env python3
"""Run the LiDAR viewer, camera projection, or both."""
import argparse
from pathlib import Path

from lidar_viewer.data import OrganizedLidarSequence
from lidar_viewer.viewer import run_viewer


def main(default_mode: str = "lidar"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path, nargs="?", help="Processed MUT lidar.h5")
    parser.add_argument("--scenario", help="Scenario ID from configs/common.py")
    parser.add_argument("--mode", choices=("lidar", "camera", "both"), default=default_mode)
    parser.add_argument("--dataset-root", type=Path, help="Original MUT dataset root")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frame", type=int, default=0)
    selection.add_argument("--annotated-frame", type=int)
    parser.add_argument("--clustering-config", type=Path)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max-sync-ms", type=float, default=50.0)
    parser.add_argument("--trajectories-dir", type=Path)
    parser.add_argument("--vessel-buffer-m", type=float)
    parser.add_argument("--vessel-prism-height-m", type=float, default=8.0)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--migrate-vessel-ids", action="store_true")
    args = parser.parse_args()

    if args.scenario is not None:
        if args.h5 is not None:
            parser.error("Specify either a positional HDF5 path or --scenario, not both")
        from configs.common import dataset_paths
        try:
            args.h5, registered_annotations = dataset_paths(args.scenario)
        except ValueError as exc:
            parser.error(str(exc))
        if args.annotations is None:
            args.annotations = registered_annotations
    elif args.h5 is None:
        parser.error("Provide an HDF5 file or --scenario")

    if args.mode in ("camera", "both") and args.dataset_root is None:
        parser.error("--dataset-root is required for camera and both modes")

    cluster_variants = None
    if args.clustering_config is not None:
        from clustering.experiments import configured_methods, load_config
        config = load_config(args.clustering_config)
        cluster_variants = configured_methods(config)

    if args.annotated_frame is not None:
        if args.annotated_frame < 0:
            parser.error("--annotated-frame must be nonnegative")
        from lidar_viewer.evaluation import confirmed_frames
        annotation_path = args.annotations or args.h5.with_suffix(".annotations.h5")
        for i, gt in enumerate(confirmed_frames(args.h5, annotation_path)):
            if i == args.annotated_frame:
                args.frame = gt.frame_index
                break
        else:
            parser.error(f"Confirmed annotated frame {args.annotated_frame} not found")
        print(f"Annotated frame {args.annotated_frame} -> stored frame {args.frame}")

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
                vessel_prism_height_m=args.vessel_prism_height_m,
                annotations_path=args.annotations,
                migrate_vessel_ids=args.migrate_vessel_ids,
                on_frame=camera.on_frame if camera else None,
                poll_action=camera.poll_action if camera else None,
                camera_is_open=camera.is_open if camera else None,
                annotation_client=camera,
                cluster_variants=cluster_variants,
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
