#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

VESSEL_LABEL = 1
BACKGROUND_LABEL = 0
NON_LAND_CLASS = 2


def source_to_row(h5, source_frame):
    indices = np.asarray(h5['frames/source_index'][:])
    matches = np.flatnonzero(indices == source_frame)
    if len(matches) != 1:
        raise ValueError(
            f'Expected one source frame {source_frame}; got {len(matches)} matches '
            'in frames/source_index.'
        )
    return int(matches[0])


def frame_arrays(h5, ann, frame):
    row = source_to_row(h5, frame)
    label_path = f'labels/{frame}'
    if label_path not in ann:
        raise ValueError(f'Missing annotation dataset {label_path}')

    xy = np.asarray(h5['scans/xyz'][row, ..., :2], dtype=np.float64)
    refl = np.asarray(h5['scans/reflectivity'][row], dtype=np.float64)
    labels = np.asarray(ann[label_path][:])
    valid = (
        np.asarray(h5['masks/valid_return'][row], dtype=bool)
        & np.asarray(h5['masks/range_keep'][row], dtype=bool)
        & (np.asarray(h5['masks/environment_class'][row]) == NON_LAND_CLASS)
        & np.isfinite(xy).all(axis=-1)
        & np.isfinite(refl)
    )
    if xy.shape[:-1] != labels.shape or labels.shape != refl.shape:
        raise ValueError('LiDAR and annotation arrays have inconsistent shapes')
    return xy, refl, labels, valid


def track_motion_direction(h5, ann, frame, radius=10):
    """Estimate vessel motion using annotated centers in neighboring frames.

    Only disambiguates the sign of the PCA axis. This is not ground-truth heading.
    """
    available = set(int(v) for v in h5['frames/source_index'][:])
    times, centers = [], []
    for f in range(frame - radius, frame + radius + 1):
        if f not in available or f'labels/{f}' not in ann:
            continue
        xy, _, labels, valid = frame_arrays(h5, ann, f)
        vessel = valid & (labels == VESSEL_LABEL)
        if vessel.sum() < 10:
            continue
        times.append(float(f - frame))
        centers.append(np.median(xy[vessel], axis=0))
    if len(times) < 3:
        return None
    motion = np.polyfit(np.asarray(times), np.asarray(centers), 1)[0]
    length = np.linalg.norm(motion)
    if not np.isfinite(length) or length < 1e-5:
        return None
    return motion / length


def vessel_aligned_coordinates(xy, vessel, motion=None, reverse_axis=False):
    """Project onto principal axis of annotated returns, origin at their XY median.

    Rotation preserves distances in XY. The PCA sign can be arbitrary if motion
    is unavailable; --reverse-axis can correct the visual direction.
    """
    center = np.median(xy[vessel], axis=0)
    centered_vessel = xy[vessel] - center
    _, _, vh = np.linalg.svd(centered_vessel, full_matrices=False)
    longitudinal = vh[0].copy()
    if motion is not None and np.dot(longitudinal, motion) < 0:
        longitudinal *= -1
    if reverse_axis:
        longitudinal *= -1
    lateral = np.array([-longitudinal[1], longitudinal[0]])
    return (xy - center) @ longitudinal, (xy - center) @ lateral


def select_points(x, y, vessel, background, aft_margin, fore_margin, side_margin):
    """Keep all vessel points and background in an expanded PCA-aligned region."""
    vx, vy = x[vessel], y[vessel]
    xmin, xmax = float(vx.min()), float(vx.max())
    ymin, ymax = float(vy.min()), float(vy.max())
    region = (
        (x >= xmin - aft_margin) & (x <= xmax + fore_margin)
        & (y >= ymin - side_margin) & (y <= ymax + side_margin)
    )
    return vessel & region, background & region


def orient_lateral(x, y, vessel, bg_plot, flip=False, wake_down=True):
    """Optionally put trailing background returns on lower side of plot."""
    if wake_down:
        # The longitudinal origin is at the vessel's median, not its aft limit.
        trailing = bg_plot & (x < float(x[vessel].min()))
        if trailing.sum() >= 3 and np.median(y[trailing]) > 0:
            y = -y
    if flip:
        y = -y
    return y


def plot(args):
    for name in ('aft_margin', 'fore_margin', 'side_margin', 'padding'):
        if getattr(args, name) < 0:
            raise ValueError(f'--{name.replace("_", "-")} must be nonnegative')
    if (args.vmin is not None and args.vmax is not None
            and args.vmin >= args.vmax):
        raise ValueError('--vmin must be strictly less than --vmax')

    with h5py.File(args.lidar, 'r') as h5, h5py.File(args.annotations, 'r') as ann:
        xy, refl, labels, valid = frame_arrays(h5, ann, args.frame)
        vessel = valid & (labels == VESSEL_LABEL)
        background = valid & (labels == BACKGROUND_LABEL)
        if vessel.sum() < 3:
            raise ValueError(f'Frame {args.frame}: fewer than 3 valid vessel returns')
        motion = track_motion_direction(h5, ann, args.frame, args.heading_window)
        x, y = vessel_aligned_coordinates(xy, vessel, motion, args.reverse_axis)
        vessel_plot, bg_plot = select_points(
            x, y, vessel, background,
            args.aft_margin, args.fore_margin, args.side_margin,
        )
        y = orient_lateral(x, y, vessel, bg_plot,
                           args.flip_lateral, not args.no_wake_down)

    if not bg_plot.any():
        print('Warning: no annotated background points in the selection area.')

    visible = vessel_plot | bg_plot
    samples = refl[visible]
    if np.min(samples) == np.max(samples):
        auto_min, auto_max = float(samples[0] - 1), float(samples[0] + 1)
    else:
        auto_min, auto_max = np.percentile(samples, [2, 98])
        if auto_min >= auto_max:
            auto_min, auto_max = float(np.min(samples)), float(np.max(samples) + 1)
    vmin = float(args.vmin) if args.vmin is not None else auto_min
    vmax = float(args.vmax) if args.vmax is not None else auto_max
    if vmin >= vmax:
        raise ValueError('Color limits must satisfy vmin < vmax')

    fig, ax = plt.subplots(figsize=(12, 5.6), layout='constrained')

    # Annotated vessel squares, then non-vessel circles on top.
    vessel_scatter = ax.scatter(
        x[vessel_plot], y[vessel_plot],
        c=refl[vessel_plot], cmap='viridis', vmin=vmin, vmax=vmax,
        marker='s', s=24, alpha=.98, linewidths=0,
        zorder=2, label='Day cruiser', rasterized=True,
    )
    ax.scatter(
        x[bg_plot], y[bg_plot],
        c=refl[bg_plot], cmap='viridis', vmin=vmin, vmax=vmax,
        marker='o', s=38, alpha=.98,
        edgecolors=(0, 0, 0, .30), linewidths=.24,
        zorder=3, label='Non-vessel returns', rasterized=True,
    )

    if args.vessel_box:
        # Bounds of the observed and annotated returns, NOT ground-truth hull.
        vx, vy = x[vessel_plot], y[vessel_plot]
        bx0, bx1 = float(vx.min()), float(vx.max())
        by0, by1 = float(vy.min()), float(vy.max())
        ax.add_patch(Rectangle(
            (bx0, by0), bx1 - bx0, by1 - by0,
            fill=False, edgecolor='black', linewidth=1.1, alpha=.85,
            zorder=4, label='Approximate vessel bounds',
        ))

    xmin, xmax = float(x[visible].min()), float(x[visible].max())
    ymin, ymax = float(y[visible].min()), float(y[visible].max())
    ax.set_xlim(xmin - args.padding, xmax + args.padding)
    ax.set_ylim(ymin - max(.15, .65 * args.padding),
                ymax + max(.15, .65 * args.padding))
    ax.set_aspect('auto')  # Presentation choice; not equal XY scale on screen.
    ax.set_xlabel('Longitudinal position (m)', fontsize=14)
    ax.set_ylabel('Lateral position (m)', fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(False)

    colorbar = fig.colorbar(vessel_scatter, ax=ax, fraction=.038, pad=.025, shrink=.97)
    colorbar.set_label('Reflectivity (raw sensor values)', fontsize=13)
    colorbar.ax.tick_params(labelsize=11)

    # Outside the axes: no legend covers the actual measurements.
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    order = ['Day cruiser', 'Non-vessel returns', 'Approximate vessel bounds']
    wanted = [name for name in order if name in by_label]
    ax.legend([by_label[name] for name in wanted], wanted,
              loc='lower left', bbox_to_anchor=(0, 1.012),
              ncol=3, frameon=False, fontsize=12, borderaxespad=0,
              handlelength=1.5, columnspacing=1.5, markerscale=1.3)

    dest = Path(args.output)
    if dest.suffix.lower() not in ('.png', '.pdf'):
        raise ValueError('--output must end in .png or .pdf')
    dest.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = dest.with_suffix('.png'), dest.with_suffix('.pdf')
    fig.savefig(png, dpi=args.dpi, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')
    if args.show:
        plt.show()
    plt.close(fig)

    print(f'Frame {args.frame}: {vessel_plot.sum()} day-cruiser returns and '
          f'{bg_plot.sum()} non-vessel returns')
    print(f'Saved: {png}\n       {pdf}')
    if motion is None:
        print('Warning: travel direction could not be estimated; '
              'use --reverse-axis if needed.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lidar', required=True, help='LiDAR HDF5 path')
    parser.add_argument('--annotations', required=True, help='Annotation HDF5 path')
    parser.add_argument('--frame', required=True, type=int,
                        help='Source frame index (e.g., 567)')
    parser.add_argument('--output', default='reflectivity.png',
                        help='Output .png or .pdf; saves both formats')
    parser.add_argument('--aft-margin', type=float, default=4.0,
                        help='Extra distance behind annotated returns (m)')
    parser.add_argument('--fore-margin', type=float, default=.6,
                        help='Extra distance ahead of annotated returns (m)')
    parser.add_argument('--side-margin', type=float, default=1.5,
                        help='Extra distance on EACH side of annotated returns (m)')
    parser.add_argument('--padding', type=float, default=.35,
                        help='Plot padding around actual selected measurements (m)')
    parser.add_argument('--heading-window', type=int, default=10,
                        help='Nearby frames each side used to infer travel direction')
    parser.add_argument('--reverse-axis', action='store_true',
                        help='Reverse inferred longitudinal direction')
    parser.add_argument('--flip-lateral', action='store_true',
                        help='Invert the lateral display direction')
    parser.add_argument('--no-wake-down', action='store_true',
                        help='Do not automatically put trailing background below vessel')
    parser.add_argument('--no-vessel-box', dest='vessel_box', action='store_false',
                        help='Hide the rectangle around annotated vessel returns')
    parser.add_argument('--vmin', type=float,
                        help='Fixed reflectivity color scale minimum for cross-frame comparison')
    parser.add_argument('--vmax', type=float,
                        help='Fixed reflectivity color scale maximum for cross-frame comparison')
    parser.add_argument('--dpi', type=int, default=200)
    parser.add_argument('--show', action='store_true', help='Show matplotlib window')
    parser.set_defaults(vessel_box=True)
    args = parser.parse_args(argv)
    if args.heading_window < 0:
        parser.error('--heading-window must be nonnegative')
    plot(args)


if __name__ == '__main__':
    main()
