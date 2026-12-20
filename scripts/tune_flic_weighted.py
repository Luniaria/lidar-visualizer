"""Controlled high-precision FLIC sweep, with a time-ordered 25/25 validation.

Uses the annotated frames for scoring only. No annotation enters graph construction.
Selects by train precision >= 0.95, highest train recall (per family), then
reports unchanged configs on the last 25 frames. Consecutive frames remain
correlated and do not constitute an independent scene-level test.
"""
from __future__ import annotations
import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clustering.core import make_cluster_input
from clustering.experiments import load_config, configured_methods
from clustering.metrics import vessel_metrics
from lidar_viewer.evaluation import confirmed_frames


def main():
    lidar = Path(os.environ.get('LIDAR_H5', '/mnt/data/lidar(6).h5'))
    ann = Path(os.environ.get('LIDAR_ANNOTATIONS_H5', '/mnt/data/lidar.annotations(1).h5'))
    if not lidar.exists() or not ann.exists():
        raise FileNotFoundError('Set LIDAR_H5 and LIDAR_ANNOTATIONS_H5 to available datasets')
    out = ROOT / 'results' / 'flic_high_precision_study'
    out.mkdir(parents=True, exist_ok=True)
    configs = [('geometric', 'flic_high_precision_tuning.py'),
               ('4D-weighted', 'flic_weighted_tuning.py')]
    cases = []
    for family, filename in configs:
        for cid, name, params, fn in configured_methods(load_config(ROOT / 'configs' / filename)):
            cases.append((family, cid, params, fn))

    frames = []
    for gt in confirmed_frames(lidar, ann):
        inp = make_cluster_input(gt.frame)
        truth = gt.labels[inp.rows, inp.columns]
        frames.append((gt.source_index, inp, truth))
    if len(frames) != 50:
        raise ValueError(f'Expected 50 corrected annotated frames; found {len(frames)}')
    frames.sort(key=lambda f: f[0])
    train_ids = [int(f[0]) for f in frames[:25]]
    test_ids = [int(f[0]) for f in frames[25:]]
    records = []
    for fno, (source_index, inp, truth) in enumerate(frames):
        for family, cid, params, fn in cases:
            start = perf_counter()
            labels = fn(inp)
            elapsed = (perf_counter() - start) * 1000
            metric = vessel_metrics(labels, truth, (1, 2))
            counts = np.bincount(np.unique(labels, return_inverse=True)[1])
            records.append(dict(family=family, config_id=cid,
                                source_index=int(source_index), split='train' if fno < 25 else 'test',
                                distance_m=params['distance_m'], map_connections=params['map_connections'],
                                reflectivity_scale=params.get('reflectivity_scale', 0),
                                precision=metric['vessel_b3_precision'],
                                recall=metric['vessel_b3_recall'],
                                vessel1_precision=metric['b3_precision_vessel_1'],
                                vessel2_precision=metric['b3_precision_vessel_2'],
                                vessel1_recall=metric['b3_recall_vessel_1'],
                                vessel2_recall=metric['b3_recall_vessel_2'],
                                vessel1_clusters=metric['clusters_vessel_1'],
                                vessel2_clusters=metric['clusters_vessel_2'],
                                n_clusters=int(len(counts)),
                                n_singletons=int(np.sum(counts==1)),
                                runtime_ms=elapsed))
        if (fno+1) % 10 == 0:
            print(f'Evaluated {fno+1}/{len(frames)} frames; {len(records)} runs', flush=True)
    raw = pd.DataFrame(records)
    raw.to_csv(out / 'per_frame_results.csv', index=False)
    summary = (raw.groupby(['family', 'config_id', 'split', 'distance_m', 'map_connections',
                            'reflectivity_scale'], as_index=False)
                  .agg(precision=('precision','mean'),recall=('recall','mean'),
                       precision_p10=('precision',lambda x: np.quantile(x,.1)),
                       worst_precision=('precision','min'),
                       median_runtime_ms=('runtime_ms','median'),
                       clusters=('n_clusters','mean'),
                       singletons=('n_singletons','mean'),
                       vessel1_precision=('vessel1_precision','mean'),
                       vessel2_precision=('vessel2_precision','mean'),
                       vessel1_recall=('vessel1_recall','mean'),
                       vessel2_recall=('vessel2_recall','mean'),
                       vessel1_clusters=('vessel1_clusters','mean'),
                       vessel2_clusters=('vessel2_clusters','mean')))
    summary.to_csv(out / 'split_summary.csv', index=False)
    # A/B selection only on the first half. A common fixed FLIC .3 setting
    # is reported alongside, since it was already examined in prior work.
    selected = []
    for family in ('geometric','4D-weighted'):
        train = summary[(summary.family == family) & (summary.split == 'train')]
        feasible = train[train.precision >= .95]
        if feasible.empty:
            candidate = train.sort_values(['precision','recall'],ascending=[False,False]).iloc[0]
            status='no feasible train candidate'
        else:
            candidate = feasible.sort_values(['recall','precision'],ascending=[False,False]).iloc[0]
            status='train precision >= .95'
        for spl in ('train','test'):
            row = summary[(summary.config_id == candidate.config_id) & (summary.split == spl)].iloc[0].to_dict()
            selected.append({**row, 'selection_status':status})
    baseline_id = 'flic_d0p3_mc0_01'
    for split in ('train','test'):
        row = summary[(summary.config_id == baseline_id) & (summary.split == split)].iloc[0].to_dict()
        selected.append({**row, 'selection_status': 'pre-existing 0.3m baseline'})
    pd.DataFrame(selected).to_csv(out / 'train_selected_test_evaluation.csv',index=False)
    (out / 'study_metadata.json').write_text(json.dumps({
        'frames':len(frames),'runs':len(records),
        'train_source_indices':train_ids,'test_source_indices':test_ids,
        'selection':'precision >= .95 on train, then maximize train recall within family',
        'caution':'Adjacent frames are temporally correlated; test is not an independent scenario.',
        'cluster_input':'only valid retained non-land environment_class==2 points',
        'annotation_input':'evaluation only; -2 excluded from score denominator',
        'edge_weights':'XYZ squared plus squared (reflectivity_scale times reflectivity difference)',
        'map_connection_caveat':'0 is exact 4-neighbor graph; 1 uses implementation stride-2 phase 0 schedule',
    }, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for split in ('train','test'):
        fig, ax = plt.subplots(figsize=(9.2,6.6))
        for family, m in [('geometric','o'),('4D-weighted','x')]:
            for mc in (0,1):
                sub=summary[(summary.split==split) & (summary.family==family) & (summary.map_connections==mc)]
                ax.scatter(sub.precision,sub.recall, label=f'{family}, maps={mc}', marker=m, s=38 if mc==0 else 19, alpha=.78)
        ax.axvline(.95,linestyle='--',linewidth=1.2,label='0.95 precision')
        ax.set_xlabel('Mean vessel B³ precision')
        ax.set_ylabel('Mean vessel B³ recall')
        ax.set_title(f'FLIC fixed vs scaled 4D-weighted edges — {split} 25 frames')
        ax.set_xlim(.75,1.005)
        ax.set_ylim(0,1)
        ax.grid(alpha=.2)
        ax.legend(loc='lower left', fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f'{split}_precision_recall.png', dpi=185)
        plt.close(fig)

    print('\nSelected configurations (train then test):',flush=True)
    print(pd.DataFrame(selected)[['family','config_id','split','precision','recall','clusters','worst_precision','vessel1_precision','vessel2_precision']].to_string(index=False),flush=True)
    print('\nOutput:',out,flush=True)


if __name__=='__main__':
    main()
