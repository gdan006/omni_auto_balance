"""Offline reference QA for the dance1_subject1 comparison (no policy run)."""
import argparse,csv,os
from pathlib import Path
from quality_metrics import ROOT, reference_quality

def compare(motions, xml, output):
    reports={name:reference_quality(path,xml,Path(output)/name/'reference_quality') for name,path in motions.items()}
    names=list(reports)
    a,b=(reports[n] for n in names)
    if (a['fps'],a['frames'])!=(b['fps'],b['frames']):
        raise ValueError('Compare references with the same FPS and frame count')
    rows=[]
    for key in a:
        row={'metric':key,names[0]:a[key],names[1]:b[key], 'new_minus_old':None}
        if a[key] is not None and b[key] is not None:row['new_minus_old']=b[key]-a[key]
        rows.append(row)
    with (Path(output)/'reference_quality_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return reports

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omni-motion',type=Path,default=ROOT/'converted_results/dance1_subject1_3945/omni_original/dance1_subject1.npz')
    p.add_argument('--balance-motion',type=Path,default=ROOT/'converted_results/dance1_subject1_3945/current_pipeline/dance1_subject1currentpipeline.npz')
    p.add_argument('--output-dir',type=Path,default=ROOT/'eval_results/dance1_subject1_reference_quality')
    args=p.parse_args();compare({'omni':args.omni_motion,'current_pipeline':args.balance_motion},
        ROOT/'src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml',args.output_dir)
    print('Saved reference QA:',args.output_dir)
