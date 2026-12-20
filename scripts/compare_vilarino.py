"""Summarize Vilariño benchmark sweeps in one comparable CSV."""
import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(folders):
    tables = []
    for folder in map(Path, folders):
        meta = json.loads((folder / 'metadata.json').read_text())
        frames = pd.read_csv(folder / 'frame_metrics.csv')
        params = {key: spec['parameters'] for key, spec in meta['configurations'].items()}
        grouped = frames.groupby(['scenario_id', 'config_id'], as_index=False).agg(
            b3_precision=('b3_precision', 'mean'),
            b3_recall=('b3_recall', 'mean'),
            mean_clusters=('n_clusters', 'mean'),
            median_runtime_ms=('runtime_ms', 'median'),
            n_frames=('source_index', 'nunique'),
        )
        for name, values in params.items():
            rows = grouped[grouped.config_id == name].copy()
            for key, value in values.items():
                rows[key] = value
            rows['experiment'] = meta['experiment']
            tables.append(rows)
    if not tables:
        raise ValueError('At least one experiment directory is required')
    return pd.concat(tables, ignore_index=True).sort_values(
        ['experiment','radiometric_scale','calibration','interlaced_parts','neighbors']
    ).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results/vilarino_comparison.csv'))
    args = parser.parse_args()
    table = summarize(args.folders)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f'Saved {len(table)} configurations to {args.output}')


if __name__ == '__main__':
    main()
