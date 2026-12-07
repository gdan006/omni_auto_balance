"""Plot a fixed snapshot of completed paired quality evaluations, including partial campaigns."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=('omni','current_pipeline');COLORS=('#e58b24','#187fb8')

def load(p):return json.loads(p.read_text())
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(root,labels):
    needed=('summary.json','quality_summary.json','stability_summary.json','tracking.npz','reset_events.json')
    sets=[{p.parent.name for p in (root/m).glob('seed_*/quality_summary.json')
           if all((p.parent/n).exists() for n in needed)} for m in METHODS]
    seeds=sorted(sets[0]&sets[1]);out=root/'quality_plots';out.mkdir(exist_ok=True)
    if not seeds:raise ValueError('No completed paired seeds')
    rows=[];events=[]
    for seed in seeds:
        data=[]
        for m in METHODS:
            p=root/m/seed
            data.append((load(p/'summary.json'),load(p/'quality_summary.json'),load(p/'stability_summary.json')))
        common=min(int(round(d[0]['first_episode_duration_s']/d[0]['dt'])) for d in data)
        for m,(r,q,s) in zip(METHODS,data):
            if not q['full_reference_horizon_requested']:raise ValueError('Exclude smoke tests before plotting survival')
            h=q['first_episode_hardware'];t=q['tracking']['first_episode'];st=q['first_episode_stability']
            row=dict(method=m,seed=int(seed.split('_')[1]),completed=int(r['no_reset_over_horizon']),
                first_episode_s=r['first_episode_duration_s'],resets=r['resets'],
                matched_prefix_s=common*r['dt'],
                first_episode_slip_p95_cm_s=100*st['slip_p95_m_s'] if st['slip_p95_m_s'] is not None else None,
                first_episode_com_outside_pct=100*st['com_outside_fraction'] if st['com_outside_fraction'] is not None else None,
                first_episode_torque_rms_Nm=h['torque_rms_Nm'],first_episode_jerk_rms_rad_s3=h['jerk_rms_rad_s3'],
                first_episode_power_W=h['absolute_mechanical_power_mean_W'],
                first_episode_torque_near_limit_pct=100*h['torque_near_limit_fraction'],
                first_episode_torque_rate_rms_Nm_s=h['torque_rate_rms_Nm_s'],
                first_episode_body_orientation_error_deg=t['body_orientation_error_rad']['mean']*180/np.pi,
                full_run_root_xy_error_m=s['overall']['root_xy_error_mean_m'])
            with np.load(root/m/seed/'tracking.npz') as d:
                row.update(matched_body_error_cm=100*float(d['aligned_body_mpjpe_m'][:common].mean()),
                    matched_joint_rmse_rad=float(d['joint_rmse_rad'][:common].mean()),
                    matched_wrist_z_error_cm=100*float(d['max_wrist_z_error_m'][:common].mean()),
                    matched_ankle_z_error_cm=100*float(d['max_ankle_z_error_m'][:common].mean()))
            rows.append(row)
            events += [dict(method=m,seed=row['seed'],**event) for event in load(root/m/seed/'reset_events.json')]
    write_csv(out/'paired_quality_snapshot.csv',rows)
    manifest=dict(paired_seeds=[int(s.split('_')[1]) for s in seeds],completed_seeds_by_method={m:len(s) for m,s in zip(METHODS,sets)},
        notes=['Snapshot only; later seeds excluded','Tracking uses same pre-reset time prefix within each pair',
               'First-episode hardware/stability windows differ when reset times differ',
               'Survival/completion refer to tracking termination, not validated absence of falls',
               'Own reference per method; CoM hull is geometric diagnostic'])
    (out/'snapshot.json').write_text(json.dumps(manifest,indent=2))
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    def panel(ax,key,title,ylabel):
        for i,m in enumerate(METHODS):
            vals=np.array([r[key] for r in rows if r['method']==m and r[key] is not None])
            if not len(vals):continue
            ax.bar(i,vals.mean(),yerr=vals.std(ddof=1) if len(vals)>1 else 0,color=COLORS[i],alpha=.55,capsize=4)
            ax.scatter(i+np.linspace(-.12,.12,len(vals)),vals,color=COLORS[i],s=12,alpha=.65)
        ax.set_xticks([0,1],labels);ax.set_title(title,fontsize=11);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
    fig,axes=plt.subplots(2,3,figsize=(15,8.8),layout='constrained')
    for i,m in enumerate(METHODS):
        own=[r for r in rows if r['method']==m];times=np.array([r['first_episode_s'] for r in own]);tt=np.linspace(0,131.46,1000)
        axes[0,0].plot(tt,[100*np.mean(times>=t) for t in tt],label=labels[i],color=COLORS[i],linewidth=2)
        done=sum(r['completed'] for r in own)
        axes[0,1].bar(i,100*done/len(own),color=COLORS[i]);axes[0,1].text(i,100*done/len(own)+2,f'{done}/{len(own)}',ha='center')
    axes[0,0].set(title='Time before first tracking reset',xlabel='Elapsed time (s)',ylabel='Runs with no reset yet (%)',ylim=(0,105));axes[0,0].legend();axes[0,0].grid(alpha=.2)
    axes[0,1].set(title='No tracking reset over 131.46 s',ylabel='Runs (%)',ylim=(0,105));axes[0,1].set_xticks([0,1],labels)
    for ax,args in zip([axes[0,2],*axes[1]],[
        ('resets','Resets in full rollout','Count/run'),
        ('matched_body_error_cm','Aligned body MPJPE, matched pre-reset prefix','cm'),
        ('matched_joint_rmse_rad','Joint RMSE, matched pre-reset prefix','rad'),
        ('matched_wrist_z_error_cm','Wrist Z error, matched pre-reset prefix','cm')]):panel(ax,*args)
    fig.suptitle(f'Dance1 subject1 - {len(seeds)} completed paired seeds (snapshot)\nBars: seed mean +/- SD; dots: individual seeds. Own reference per method.')
    save(fig,'01_completion_tracking')
    fig,axes=plt.subplots(2,3,figsize=(15,8.8),layout='constrained')
    for ax,args in zip(axes.flat,[
        ('first_episode_slip_p95_cm_s','Stance contact slip P95','cm/s'),
        ('first_episode_com_outside_pct','CoM outside force-contact hull','Supported samples (%)'),
        ('first_episode_torque_rms_Nm','Commanded torque RMS','Nm'),
        ('first_episode_jerk_rms_rad_s3','Unfiltered joint jerk RMS','rad/s^3'),
        ('first_episode_power_W','Absolute joint mechanical power','W'),
        ('first_episode_torque_near_limit_pct','Torque at >=95% effort limit','Sample-joints (%)')]):panel(ax,*args)
    fig.suptitle(f'First episode only - {len(seeds)} paired seeds; windows end at each policy\'s first reset\nUnequal durations: interpret alongside survival. CoM/slip are diagnostics, not fall labels.')
    save(fig,'02_stability_hardware')
    summary={}
    for m in METHODS:
        own=[r for r in rows if r['method']==m];summary[m]={}
        for key in rows[0]:
            if key in ('method','seed'):continue
            a=np.array([r[key] for r in own if r[key] is not None]);summary[m][key]=dict(mean=float(a.mean()) if len(a) else None,std=float(a.std(ddof=1)) if len(a)>1 else None)
        summary[m]['completed_count']=sum(r['completed'] for r in own)
        summary[m]['total_resets']=sum(r['resets'] for r in own)
    (out/'paired_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    # Exact reset bodies: a single reset may violate more than one body threshold.
    counts=[]
    for m in METHODS:
        es=[e for e in events if e['method']==m]
        for body in ['left_wrist_yaw_link','right_wrist_yaw_link','left_ankle_roll_link','right_ankle_roll_link']:
            counts.append(dict(method=m,trigger=body,count=sum(body in e.get('violating_bodies',[]) for e in es)))
        for condition in ['reference_height','reference_orientation']:
            counts.append(dict(method=m,trigger=condition,count=sum(condition in e.get('triggered_conditions',[]) for e in es)))
    write_csv(out/'reset_trigger_counts.csv',counts)
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');keys=[c['trigger'] for c in counts[:6]];x=np.arange(len(keys))
    for i,m in enumerate(METHODS):ax.bar(x+(i-.5)*.35,[c['count'] for c in counts if c['method']==m],width=.35,label=labels[i],color=COLORS[i])
    ax.set_xticks(x,['L wrist Z','R wrist Z','L ankle Z','R ankle Z','Torso Z','Torso orientation']);ax.set(ylabel='Reset events containing trigger',title=f'Exact terminal-state reset triggers - {len(seeds)} paired seeds\nTriggers may overlap within one reset');ax.legend();save(fig,'03_reset_triggers')
    reference_paths=[root/m/'reference_quality/reference_quality.json' for m in METHODS]
    if all(p.exists() for p in reference_paths):
        refs=[load(p)['overall'] for p in reference_paths]
        fig,axes=plt.subplots(2,3,figsize=(15,8.5),layout='constrained')
        specs=[('joint_acceleration_rms_rad_s2','Reference joint acceleration RMS','rad/s^2',1),
            ('joint_jerk_rms_rad_s3','Reference joint jerk RMS','rad/s^3',1),
            ('estimated_stance_sole_speed_mean_m_s','Reference sole speed in estimated stance','cm/s',100),
            ('com_outside_estimated_hull_fraction','Reference CoM outside estimated hull','Supported frames (%)',100),
            ('double_support_com_margin_below_5cm_fraction','Reference DS margin below 5 cm','DS frames (%)',100),
            ('sole_penetration_max_m','Maximum reference sole penetration','mm',1000)]
        for ax,(key,title,unit,scale) in zip(axes.flat,specs):
            vals=[r[key]*scale if r[key] is not None else np.nan for r in refs]
            ax.bar([0,1],vals,color=COLORS,alpha=.7);ax.set_xticks([0,1],labels)
            ax.set(title=title,ylabel=unit);ax.grid(axis='y',alpha=.2)
            for i,v in enumerate(vals):
                if np.isfinite(v):ax.text(i,v,f'{v:.3g}',ha='center',va='bottom')
        fig.suptitle('Reference-motion diagnostics (one trajectory per method, no policy)\nEstimated contacts and simplified CoM geometry; not dynamic-feasibility guarantees.')
        save(fig,'04_reference_motion')
    print(json.dumps(dict(snapshot=manifest,summary=summary,output=str(out)),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--labels',nargs=2,default=['Omni original 16k','Omni + balance 16k'])
    args=p.parse_args();main(args.input_dir,args.labels)
