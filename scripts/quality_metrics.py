"""Read-only metrics shared by reference motion and live policy evaluation."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def utility(name):
    """Load existing NumPy/MuJoCo utilities without switching Holosoma packages."""
    module_name = '_quality_' + name
    if module_name not in sys.modules:
        path = ROOT / 'src/holosoma/holosoma/utils' / (name + '.py')
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


def stat(x, kind='mean'):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x): return None
    return float(np.sqrt(np.mean(x*x)) if kind == 'rms' else np.percentile(x, 95) if kind == 'p95' else np.mean(x))


def reference_quality(path, xml, output):
    """Kinematic reference only; no policy, forces, or inferred success label."""
    import mujoco
    support = utility('stability_metrics')
    m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
    with np.load(path, allow_pickle=False) as z:
        q = z['joint_pos'].copy() if 'joint_pos' in z else z['qpos'].copy()
        fps = float(np.asarray(z['fps']).item())
        names = z['joint_names'].tolist() if 'joint_names' in z else [m.joint(i).name for i in range(1,m.njnt)]
    expected = [m.joint(i).name for i in range(1,m.njnt)]
    if q.shape[1] != m.nq or len(names) != m.njnt-1:
        raise ValueError('Reference must contain full free-root qpos and named robot joints')
    q[:,7:] = q[:,7:][:,[names.index(n) for n in expected]]
    if not np.isfinite(q).all() or len(q)<4: raise ValueError('Invalid reference trajectory')
    root = int(m.jnt_bodyid[0]); foot_ids = []
    radii = []
    for side in ('left','right'):
        ids = [mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'{side}_ankle_roll_sphere_{i}_link') for i in range(1,5)]
        if min(ids)<0: raise ValueError('Reference QA currently requires G1 sole marker model')
        foot_ids.append(ids)
        radii.append([max(m.geom_size[g,0] for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE) for b in ids])
    com=[];feet=[]
    for pose in q:
        d.qpos[:]=pose;mujoco.mj_forward(m,d)
        com.append(d.subtree_com[root].copy());feet.append(d.xpos[foot_ids].copy())
    com=np.array(com);feet=np.array(feet);radii=np.array(radii)
    dt=1/fps; derivative=lambda a: np.gradient(a,dt,axis=0,edge_order=2)
    vel=derivative(q[:,7:]);acc=derivative(vel);jerk=derivative(acc)
    footvel=derivative(feet);clearance=(feet[...,2]-radii).min(axis=2)
    contacts=(clearance<=.02)&(np.abs(derivative(clearance))<=.2)
    margin=np.full(len(q),np.nan);xmargin=margin.copy()
    cv=derivative(com)
    xcom=com[:,:2]+cv[:,:2]/np.sqrt(9.81/np.maximum(com[:,2:3],.05))
    for i in np.flatnonzero(contacts.any(axis=1)):
        points=feet[i,contacts[i],:,:2].reshape(-1,2)
        margin[i]=support.hull_margin(com[i,:2],points)[0]
        xmargin[i]=support.hull_margin(xcom[i],points)[0]
    limits=m.jnt_range[1:];limited=m.jnt_limited[1:].astype(bool)
    excess=np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited]
    speed=np.linalg.norm(footvel[...,:2],axis=-1)
    stance=np.broadcast_to(contacts[:,:,None],speed.shape)
    ds=contacts.all(axis=1);valid=np.isfinite(margin)
    report=dict(frames=len(q),fps=fps,duration_s=(len(q)-1)/fps,
        joint_limit_violating_frame_fraction=float(np.mean(np.any(excess>1e-6,axis=1))),
        joint_limit_max_excess_rad=float(max(0.,excess.max())),
        joint_velocity_rms_rad_s=stat(vel,'rms'),joint_acceleration_rms_rad_s2=stat(acc,'rms'),
        joint_jerk_rms_rad_s3=stat(jerk,'rms'),joint_speed_abs_p95_rad_s=stat(abs(vel),'p95'),
        estimated_stance_sole_speed_mean_m_s=stat(speed[stance]),estimated_stance_sole_speed_p95_m_s=stat(speed[stance],'p95'),
        sole_penetration_max_m=float(max(0.,-clearance.min())),
        estimated_double_support_fraction=float(ds.mean()),estimated_flight_fraction=float((~contacts.any(axis=1)).mean()),
        com_outside_estimated_hull_fraction=float((margin[valid]<-1e-6).mean()) if valid.any() else None,
        com_outside_estimated_hull_distance_p95_m=stat(np.maximum(-margin,0),'p95'),
        double_support_com_margin_mean_m=stat(margin[ds]),
        double_support_com_margin_below_5cm_fraction=float((margin[ds]<.05).mean()) if ds.any() else None,
        lipm_xcom_outside_estimated_hull_fraction=float((xmargin[valid]<-1e-6).mean()) if valid.any() else None)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'reference_quality.npz',com=com,feet=feet,estimated_contacts=contacts,
        com_margin_m=margin,lipm_xcom_margin_m=xmargin,sole_clearance_m=clearance,
        joint_velocity=vel,joint_acceleration=acc,joint_jerk=jerk,fps=fps)
    (output/'reference_quality.json').write_text(json.dumps(dict(overall=report,source=str(Path(path).resolve()),
        definitions=dict(contacts='Estimated sole clearance <=2cm and vertical speed <=0.2m/s, not measured force',
          slip='Kinematic XY sole marker speed in estimated stance; includes pivoting',
          xcom='LIPM diagnostic c_xy + v_xy/sqrt(g/h); not a full dynamics feasibility test',
          derivatives='Unfiltered central differences at reference FPS; compare only at identical FPS',
          comparison='Own-reference quality; these metrics do not prove physical realizability')),indent=2,allow_nan=False))
    return report


class QualityRecorder:
    def __init__(self, env, command, reference, folder):
        self.env,self.command,self.folder=env,command,Path(folder)
        self.support=utility('stability_metrics').SupportRecorder(env,reference)
        terms=[t for _,t in env.action_manager.iter_terms() if hasattr(t,'torques_substep')]
        if len(terms)!=1: raise ValueError('Quality recording needs one joint PD term')
        self.term=terms[0];self.rows=[];self.support_rows=[];self.events=[]
        self.signals=[]
        self.buffers={k:[] for k in ('q_substep','dq_substep','tau_substep','target_q','raw_action')}
    def pre(self):
        c=self.command
        self.pending=dict(reference_frame=int(c.time_steps[0]),root_xy_error_m=float(
            (c.robot_root_pos_w[0,:2]-c.root_pos_w[0,:2]).norm()))
        self.support_rows.append(self.support.sample(self.pending['reference_frame'],not self.rows or self.rows[-1]['reset']))
        self.default=self.env.default_dof_pos[0].detach().cpu().numpy().copy()
        to_np=lambda t: t[0].detach().cpu().numpy().copy()
        quat=to_np(c.body_quat_w); robot_quat=to_np(c.robot_body_quat_w)
        dot=np.abs(np.sum(quat*robot_quat,axis=-1))/(np.linalg.norm(quat,axis=-1)*np.linalg.norm(robot_quat,axis=-1))
        m,d=self.support.model,self.support.data
        sim=self.env.simulator
        pelvis=int(sim.body_ids[list(sim.body_names).index('pelvis')])
        torso=int(sim.body_ids[list(sim.body_names).index('torso_link')])
        nonfoot=set()
        for i in range(d.ncon):
            contact=d.contact[i]
            geom=int(contact.geom2) if contact.geom1 in self.support.ground else int(contact.geom1) if contact.geom2 in self.support.ground else -1
            if geom<0: continue
            body=int(m.geom_bodyid[geom])
            if body not in self.support.robot_ids or any(body in ids for ids in self.support.foot_bodies): continue
            wrench=np.zeros(6); self.support.mj.mj_contactForce(m,d,i,wrench)
            if wrench[0]>=self.support.config.force_on_N: nonfoot.add(body)
        self.signals.append(dict(joint_error_rad=to_np(c.robot_joint_pos-c.joint_pos),
            joint_velocity_error_rad_s=to_np(c.robot_joint_vel-c.joint_vel),
            aligned_body_error_m=np.linalg.norm(to_np(c.robot_body_pos_w-c.body_pos_relative_w),axis=-1),
            body_orientation_error_rad=2*np.arccos(np.clip(dot,0,1)),
            pelvis_z_m=float(d.xpos[pelvis,2]),
            torso_tilt_rad=float(np.arccos(np.clip(d.xmat[torso].reshape(3,3)[2,2],-1,1))),
            nonfoot_ground_contact=bool(nonfoot)))
    def post(self,state):
        t=self.term
        row=dict(self.pending,reset=bool(state['dones'][0]))
        self.rows.append(row)
        for key,tensor in [('q_substep',t.dof_pos_substep),('dq_substep',t.dof_vel_substep),('tau_substep',t.torques_substep)]:
            self.buffers[key].append(tensor[0].detach().cpu().numpy().copy())
        self.buffers['target_q'].append((t._actions_after_delay[0]*t.action_scales).detach().cpu().numpy().copy()+self.default)
        self.buffers['raw_action'].append(state['actions'][0].detach().cpu().numpy().copy())
        detail=getattr(self.env,'_quality_termination_detail',None)
        if row['reset']:
            self.events.append(dict(step=len(self.rows),time_s=len(self.rows)*float(self.env.dt),
                timeout=bool(state.get('extras',{}).get('time_outs',self.env.time_out_buf)[0]),
                **(detail or {'subconditions_recorded':False})))
    def finish(self):
        rows={k:np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        self.support.save(self.folder,self.support_rows,rows)
        raw={k:np.stack(v) for k,v in self.buffers.items()}
        raw.update(physics_dt=float(self.env.sim_dt),control_dt=float(self.env.dt),
            joint_names=np.asarray(self.env.simulator.dof_names),
            effort_limits=self.env.torque_limits.detach().cpu().numpy().copy(),
            velocity_limits=self.env.dof_vel_limits.detach().cpu().numpy().copy(),
            episode_start=np.r_[True,rows['reset'][:-1]],reset_after=rows['reset'])
        hw=utility('hardware_metrics');hw.save_hardware(self.folder,raw)
        resets=np.flatnonzero(rows['reset']);stop=int(resets[0])+1 if len(resets) else len(self.rows)
        first_raw={k:v[:stop] if isinstance(v,np.ndarray) and k in self.buffers else v for k,v in raw.items()}
        first_raw['episode_start']=raw['episode_start'][:stop];first_raw['reset_after']=raw['reset_after'][:stop]
        first_hardware=hw.analyze_hardware(first_raw)[0]
        s=self.support_rows[:stop];margins=np.array([x['com_margin_m'] for x in s]);valid=np.isfinite(margins)
        signals={key:np.asarray([x[key] for x in self.signals]) for key in self.signals[0]}
        np.savez_compressed(self.folder/'quality_tracking.npz',**signals,
            reference_frame=rows['reference_frame'],reset=rows['reset'],dt=float(self.env.dt),
            tracked_body_names=np.asarray(self.command.motion_cfg.body_names_to_track))
        tracking_windows={}
        for window,end in [('full_run',len(self.rows)),('first_episode',stop)]:
            tracking_windows[window]={key:{'mean':stat(np.abs(a[:end])),'p95':stat(np.abs(a[:end]),'p95'),
                'rms':stat(a[:end],'rms')} for key,a in signals.items() if a.ndim==2}
            tracking_windows[window].update(pelvis_z_min_m=float(signals['pelvis_z_m'][:end].min()),
                nonfoot_ground_contact_fraction=float(signals['nonfoot_ground_contact'][:end].mean()))
        body_reports=[]
        for i,name in enumerate(self.command.motion_cfg.body_names_to_track):
            body_reports.append(dict(body=name,mean_aligned_error_m=stat(signals['aligned_body_error_m'][:,i]),
                p95_aligned_error_m=stat(signals['aligned_body_error_m'][:,i],'p95'),
                mean_orientation_error_rad=stat(signals['body_orientation_error_rad'][:,i])))
        (self.folder/'quality_per_body.json').write_text(json.dumps(body_reports,indent=2))
        report=dict(tracking=tracking_windows,rollout_steps=len(self.rows),
            reference_duration_s=(len(self.support.reference_contacts)-1)/self.support.reference_fps,
            full_reference_horizon_requested=len(self.rows)*float(self.env.dt)>=(len(self.support.reference_contacts)-1)/self.support.reference_fps-1e-6,
            unique_reference_frame_fraction=float(len(np.unique(rows['reference_frame']))/len(self.support.reference_contacts)),
            maximum_reference_frame=int(rows['reference_frame'].max()),full_run_hardware=hw.analyze_hardware(raw)[0],first_episode_hardware=first_hardware,
            first_episode_stability=dict(duration_s=stop*float(self.env.dt),
                com_outside_fraction=float((margins[valid]<-1e-6).mean()) if valid.any() else None,
                slip_mean_m_s=stat([x['contact_slip_speed_m_s'] for x in s]),
                slip_p95_m_s=stat([x['contact_slip_speed_m_s'] for x in s],'p95')),
            definitions=dict(reset='Exact saved termination subconditions; not a separate fall label',
                windows='Full run includes post-reset episodes; first episode stops at first reset',
                hardware='Commanded torque and mechanical joint power, not electrical consumption'))
        (self.folder/'quality_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        (self.folder/'reset_events.json').write_text(json.dumps(self.events,indent=2,allow_nan=False))
