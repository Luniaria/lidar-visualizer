"""Controlled scan-graph ablation: summaries, matched effects and diagnostics.

Run after `python -m scripts.benchmark configs/ablation_{a,b,c,d}.py`.
No annotation labels influence clustering. Each frame is evaluated independently.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path('results')
OUTPUT = BASE / 'scan_ablation_comparison'


def read():
    frames = []
    vessels = []
    for v in 'abcd':
        folder = BASE / f'scan_ablation_{v}'
        meta = json.loads((folder / 'metadata.json').read_text())
        f = pd.read_csv(folder / 'frame_metrics.csv')
        g = pd.read_csv(folder / 'vessel_metrics.csv')
        for table in (f, g):
            table['variant'] = v.upper()
            table['calibration'] = np.nan
            table['reflectivity_scale'] = np.nan
            table['distance_m'] = np.nan
            table['reflectivity_threshold'] = np.nan
            for config_id, spec in meta['configurations'].items():
                index = table.config_id == config_id
                for key, val in spec['parameters'].items():
                    if key in table.columns and key != 'variant':
                        table.loc[index, key] = val
        frames.append(f)
        vessels.append(g)
    f = pd.concat(frames, ignore_index=True)
    v = pd.concat(vessels, ignore_index=True)
    expected = 50 * (13 + 52 + 13 + 65)
    assert len(f) == expected, (len(f), expected)
    assert f.groupby('config_id').size().eq(50).all()
    return f, v


def describe(frames, vessels):
    mean = frames.groupby(['config_id', 'variant'], as_index=False).agg(
        b3_precision=('b3_precision','mean'), b3_recall=('b3_recall','mean'),
        mean_clusters=('n_clusters','mean'), median_runtime_ms=('runtime_ms','median'),
        precision_p10=('b3_precision',lambda x: x.quantile(.1)),
        worst_frame_precision=('b3_precision','min'),
        n_frames=('source_index','nunique'))
    per_vessel = vessels[vessels.n_vessel_points>0].groupby(['config_id','source_index'],as_index=False).agg(
        mean_vessel_fragments=('n_clusters','mean'))
    fragment = per_vessel.groupby('config_id',as_index=False).agg(
        mean_vessel_fragments=('mean_vessel_fragments','mean'))
    params = frames[['config_id','calibration','reflectivity_scale','distance_m','reflectivity_threshold']].drop_duplicates('config_id')
    return mean.merge(fragment,on='config_id').merge(params,on='config_id')


def paired_deltas(frames, summary):
    refs = summary[summary.variant.isin(['A','C'])]
    current = summary[summary.variant.isin(['B','D'])]
    pairs = []
    detailed = []
    for row in current.itertuples(index=False):
        ref_v = 'A' if row.variant=='B' else 'C'
        key = 'calibration' if row.variant=='B' else 'distance_m'
        value = getattr(row,key)
        matched = refs[(refs.variant==ref_v) & (refs[key]==value)]
        assert len(matched)==1, (row.config_id, len(matched))
        baseline = matched.iloc[0]
        left = frames[frames.config_id==baseline.config_id].sort_values(['scenario_id','source_index'])
        right = frames[frames.config_id==row.config_id].sort_values(['scenario_id','source_index'])
        assert (left[['scenario_id','source_index']].to_numpy() == right[['scenario_id','source_index']].to_numpy()).all()
        diff_p = right.b3_precision.to_numpy()-left.b3_precision.to_numpy()
        diff_r = right.b3_recall.to_numpy()-left.b3_recall.to_numpy()
        diff_n = right.n_clusters.to_numpy()-left.n_clusters.to_numpy()
        pairs.append(dict(variant=row.variant,reference_variant=ref_v,config_id=row.config_id,
                          reference_config_id=baseline.config_id,
                          calibration=row.calibration,reflectivity_scale=row.reflectivity_scale,
                          distance_m=row.distance_m,reflectivity_threshold=row.reflectivity_threshold,
                          delta_mean_precision=float(diff_p.mean()),delta_mean_recall=float(diff_r.mean()),
                          delta_mean_clusters=float(diff_n.mean()),
                          improved_precision_frames=int((diff_p>1e-12).sum()),
                          reduced_recall_frames=int((diff_r< -1e-12).sum()),
                          n_frames=len(diff_p)))
        detailed.extend(dict(config_id=row.config_id,reference_config_id=baseline.config_id,
                             source_index=int(src),delta_precision=float(dp),
                             delta_recall=float(dr), delta_clusters=int(dn))
                        for src,dp,dr,dn in zip(left.source_index,diff_p,diff_r,diff_n))
    return pd.DataFrame(pairs),pd.DataFrame(detailed)


def charts(summary,paired):
    plt.rcParams.update({'figure.dpi':120,'savefig.dpi':180,'font.size':10})
    fig,ax=plt.subplots(figsize=(8.5,6.2))
    for v,name,marker in [('A','A: adaptive XYZ','o'),('B','B: adaptive XYZ + R','^'),
                          ('C','C: fixed XYZ','s'),('D','D: fixed XYZ + R','D')]:
        d=summary[summary.variant==v]
        ax.scatter(d.b3_recall,d.b3_precision,label=f'{name} ({len(d)} settings)',
                   marker=marker,alpha=.55 if v in 'BD' else .95, s=36 if v in 'BD' else 46)
    ax.set(xlabel='B³ recall (vessel macro-average)',ylabel='B³ precision (vessel macro-average)',
           title='Matched scan-neighbor graph: four merging criteria',xlim=(0,1.02),ylim=(.7,1.005))
    ax.grid(alpha=.2)
    ax.legend(loc='lower left',fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT/'01_precision_recall_all.png');fig.savefig(OUTPUT/'01_precision_recall_all.pdf')
    plt.close(fig)

    # Matched comparisons as arrows, same calibration K or distance d.
    for v, settings, title, suffix in [
        ('B', {'reflectivity_scale':.003},'Adaptive merging: same K, add reflectivity','02_adaptive_matched'),
        ('D', {'reflectivity_threshold':600.},'Fixed-threshold: same distance, add reflectivity','03_fixed_matched')]:
        x=paired[(paired.variant==v)].copy()
        for key,val in settings.items(): x=x[np.isclose(x[key],val)]
        x=x.sort_values('calibration' if v=='B' else 'distance_m')
        summary_idx=summary.set_index('config_id')
        fig,ax=plt.subplots(figsize=(8,6))
        for _,p in x.iterrows():
            a=summary_idx.loc[p.reference_config_id]
            b=summary_idx.loc[p.config_id]
            ax.annotate('',xy=(b.b3_recall,b.b3_precision),xytext=(a.b3_recall,a.b3_precision),
                        arrowprops=dict(arrowstyle='->',linewidth=1.1,alpha=.55))
            ax.scatter([a.b3_recall],[a.b3_precision],marker='o',s=28)
            ax.scatter([b.b3_recall],[b.b3_precision],marker='x',s=26)
        # Avoid coverage with faint endpoint labels on key, interpretable settings.
        ax.set(xlabel='B³ recall', ylabel='B³ precision',
               title=title+'\nArrows: geometry only → reflectivity')
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(OUTPUT/(suffix+'.png'));fig.savefig(OUTPUT/(suffix+'.pdf'))
        plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    f,v=read()
    summary=describe(f,v)
    paired,per_frame=paired_deltas(f,summary)
    summary.to_csv(OUTPUT/'configuration_summary.csv',index=False)
    paired.to_csv(OUTPUT/'matched_effects.csv',index=False)
    per_frame.to_csv(OUTPUT/'matched_frame_effects.csv',index=False)
    charts(summary,paired)
    print('SUMMARY',len(summary),'configs',len(f),'frame-runs')
    print('PAIR CHECKS',len(paired),'matched comparisons; files in',OUTPUT)
    for vid,params in [
        ('A',dict(calibration=200)),('B',dict(calibration=200,reflectivity_scale=.003)),
        ('C',dict(distance_m=.8)),('D',dict(distance_m=.8,reflectivity_threshold=600)),
        ('A',dict(calibration=5)),('B',dict(calibration=5,reflectivity_scale=.001)),
        ('C',dict(distance_m=1.2)),('D',dict(distance_m=1.2,reflectivity_threshold=600))]:
        s=summary[summary.variant==vid]
        for key,val in params.items(): s=s[np.isclose(s[key],val)]
        assert len(s)==1,(vid,params,len(s))
        q=s.iloc[0]
        print(vid,params,'precision %.4f recall %.4f clusters %.1f median ms %.2f'%(q.b3_precision,q.b3_recall,q.mean_clusters,q.median_runtime_ms))

if __name__=='__main__':
    main()
