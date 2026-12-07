"""Seed-level quality tables; preserve separate full-run and first-episode reports."""
import csv,json
from pathlib import Path
import numpy as np

def flatten(value,prefix=''):
    out={}
    for k,v in value.items():
        key=f'{prefix}{k}'
        if isinstance(v,dict):out.update(flatten(v,key+'.'))
        elif v is None or isinstance(v,(int,float,bool)):out[key]=v
    return out

def aggregate(root):
    root=Path(root);rows=[]
    for method in ('omni','current_pipeline'):
        for p in sorted((root/method).glob('seed_*/quality_summary.json')):
            row=dict(method=method,seed=int(p.parent.name.split('_')[1]))
            row.update(flatten(json.loads(p.read_text())))
            for filename,prefix in [('stability_summary.json','full_run_stability.'),('summary.json','rollout.')]:
                data=json.loads((p.parent/filename).read_text())
                row.update(flatten(data.get('overall',data),prefix))
            rows.append(row)
    if not rows:raise ValueError('No extended quality results found')
    fields=['method','seed']+sorted(set().union(*(r.keys() for r in rows))-{'method','seed'})
    with (root/'quality_trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    matched=[]
    seeds=sorted({r['seed'] for r in rows})
    for seed in seeds:
        files=[root/m/f'seed_{seed:02d}'/'tracking.npz' for m in ('omni','current_pipeline')]
        if not all(p.exists() for p in files): continue
        data=[]
        for p in files:
            with np.load(p,allow_pickle=False) as d:data.append({k:d[k].copy() for k in d.files})
        ends=[int(np.flatnonzero(d['reset'])[0])+1 if d['reset'].any() else len(d['reset']) for d in data]
        end=min(ends)
        # Same wall-time prefix for both methods; no padded post-reset coverage.
        for method,d in zip(('omni','current_pipeline'),data):
            row=dict(method=method,seed=seed,samples=end,duration_s=end*float(d['dt']))
            row.update({k:float(d[k][:end].mean()) for k in
                ('joint_rmse_rad','aligned_body_mpjpe_m','max_ankle_z_error_m','max_wrist_z_error_m')})
            matched.append(row)
    if matched:
        with (root/'quality_matched_prefix.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(matched[0]));w.writeheader();w.writerows(matched)
    stats={} 
    for method in ('omni','current_pipeline'):
        stats[method]={}
        own=[r for r in rows if r['method']==method]
        for k in fields[2:]:
            a=np.array([r[k] for r in own if r.get(k) is not None],float)
            a=a[np.isfinite(a)]
            stats[method][k]=dict(n=len(a),mean=float(a.mean()) if len(a) else None,
                std=float(a.std(ddof=1)) if len(a)>1 else None)
    (root/'quality_comparison.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print('Saved extended quality tables:',root)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True)
    aggregate(p.parse_args().input_dir)
