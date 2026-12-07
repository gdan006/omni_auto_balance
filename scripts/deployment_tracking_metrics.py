"""Read-only metrics for original ONNX deployment, sampled from MuJoCo."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class DeploymentRecorder:
    def __init__(self, simulator, reference, session):
        self.simulator = simulator
        self.model = simulator.root_model
        resolve_name = getattr(simulator, '_get_prefixed_name', lambda name: name)
        self.session = Path(session)
        with np.load(reference, allow_pickle=False) as data:
            self.reference = {key: data[key].copy() for key in data.files}
        names = [str(n) for n in self.reference['joint_names']]
        # Match MotionCommand's named-joint selection; some files retain extra
        # trailing object/dummy columns without joint_names entries.
        for key in ('joint_pos', 'joint_vel'):
            if self.reference[key].shape[1] < len(names):
                raise ValueError(f'{key} has fewer columns than joint_names')
            self.reference[key] = self.reference[key][:, :len(names)]
        self.q_indices = [int(self.model.joint(resolve_name(n)).qposadr[0]) for n in names]
        self.v_indices = [int(self.model.joint(resolve_name(n)).dofadr[0]) for n in names]
        source_body_names = [str(n) for n in self.reference['body_names']]
        tracked = ['pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
                   'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link', 'torso_link',
                   'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
                   'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link']
        source_indices = [source_body_names.index(n) for n in tracked]
        for key in ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'):
            self.reference[key] = self.reference[key][:, source_indices]
        self.reference['body_names'] = np.asarray(tracked)
        self.body_names = tracked
        self.body_ids = [self.model.body(resolve_name(n)).id for n in self.body_names]
        self.tracked = [self.body_names.index(n) for n in tracked]
        self.feet = [self.body_names.index(s + '_ankle_roll_link') for s in ('left', 'right')]
        self.wrists = [self.body_names.index(s + '_wrist_yaw_link') for s in ('left', 'right')]
        self.anchor = self.body_names.index('torso_link')
        self.rows = []
        self.trial = None
        self.last_sample = -np.inf
        self.summaries = []

    def start(self, trial):
        self.trial = trial
        self.rows = []
        self.last_sample = -np.inf

    def sample(self, policy, wall_time):
        data = self.simulator.root_data
        if self.trial is None or policy.get('trial') != self.trial:
            return
        if not policy.get('tracking'):
            return
        if data.time < self.last_sample + .02 - 1e-9:
            return
        frame = int(policy.get('command_frame', 0))
        if frame < 0 or frame >= len(self.reference['joint_pos']):
            return
        # A fresh, forward-clock policy timestamp is required after reset.
        policy_wall = policy.get('sample_wall_time', 0.)
        age = wall_time - policy_wall
        if not 0. <= age <= .5:
            return
        self.rows.append(dict(time=float(data.time), frame=frame, sync_age_s=age,
                              q=data.qpos[self.q_indices].copy(),
                              dq=data.qvel[self.v_indices].copy(),
                              tau=data.qfrc_actuator[self.v_indices].copy(),
                              body=data.xpos[self.body_ids].copy(),
                              quat=data.xquat[self.body_ids].copy()))
        self.last_sample = float(data.time)

    def finish(self, reached_end=False):
        if self.trial is None:
            return
        trial = self.trial
        self.trial = None
        folder = self.session / f'trial_{trial:03d}'
        folder.mkdir(exist_ok=True)
        if not self.rows:
            (folder / 'error.json').write_text(json.dumps({'error': 'No synchronized tracking samples'}))
            raise RuntimeError('No synchronized tracking samples recorded')
        raw = {key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]}
        np.savez_compressed(folder / 'robot_states.npz', **raw,
                            joint_names=self.reference['joint_names'], body_names=self.reference['body_names'])
        frame = raw['frame']
        ref = self.reference['body_pos_w'][frame].copy()
        ref_quat = self.reference['body_quat_w'][frame]
        robot = raw['body']
        anchor = self.anchor
        # Fix only the initial deployment XY translation and yaw for world-error reporting.
        def rotations(quat):
            return Rotation.from_quat(quat[..., [1, 2, 3, 0]])
        initial_delta = rotations(raw['quat'][0, anchor]) * rotations(ref_quat[0, anchor]).inv()
        yaw = initial_delta.as_euler('xyz')[2]
        initial_rotation = Rotation.from_euler('z', yaw)
        origin = ref[0, anchor].copy()
        destination = robot[0, anchor].copy()
        destination[2] = origin[2]
        deployed_ref = initial_rotation.apply((ref - origin).reshape(-1, 3)).reshape(ref.shape) + destination
        world = np.linalg.norm(robot - deployed_ref, axis=-1)
        aligned_ref = np.empty_like(ref)
        for i in range(len(ref)):
            delta = rotations(raw['quat'][i, anchor]) * rotations(ref_quat[i, anchor]).inv()
            yaw_rotation = Rotation.from_euler('z', delta.as_euler('xyz')[2])
            offset = robot[i, anchor].copy()
            offset[2] = ref[i, anchor, 2]
            aligned_ref[i] = yaw_rotation.apply(ref[i] - ref[i, anchor]) + offset
        aligned = np.linalg.norm(robot - aligned_ref, axis=-1)
        joint_error = raw['q'] - self.reference['joint_pos'][frame]
        ankle_z = np.max(np.abs(robot[:, self.feet, 2] - aligned_ref[:, self.feet, 2]), axis=1)
        wrist_z = np.max(np.abs(robot[:, self.wrists, 2] - aligned_ref[:, self.wrists, 2]), axis=1)
        torso_z = np.abs(robot[:, anchor, 2] - ref[:, anchor, 2])
        robot_vertical = rotations(raw['quat'][:, anchor]).as_matrix()[:, 2, 2]
        ref_vertical = rotations(ref_quat[:, anchor]).as_matrix()[:, 2, 2]
        gravity_error = np.abs(robot_vertical - ref_vertical)
        bad = (ankle_z > .25) | (wrist_z > .25) | (torso_z > .5) | (gravity_error > .8)
        times = raw['time'] - raw['time'][0]
        metrics = dict(time_s=times, reference_frame=frame,
                       joint_rmse_rad=np.sqrt(np.mean(joint_error ** 2, axis=1)),
                       aligned_body_mpjpe_m=aligned[:, self.tracked].mean(axis=1),
                       deployment_world_body_mpjpe_m=world[:, self.tracked].mean(axis=1),
                       deployment_world_ankle_error_m=world[:, self.feet].mean(axis=1),
                       max_ankle_z_error_m=ankle_z, max_wrist_z_error_m=wrist_z,
                       torso_z_error_m=torso_z, gravity_z_error=gravity_error,
                       tracking_threshold_violation=bad,
                       torque_rms_nm=np.sqrt(np.mean(raw['tau'] ** 2, axis=1)),
                       absolute_mechanical_power_w=np.sum(np.abs(raw['tau'] * raw['dq']), axis=1),
                       policy_state_age_s=raw['sync_age_s'])
        if len(times) >= 3:
            acceleration = np.gradient(raw['dq'], times, axis=0)
            jerk = np.gradient(acceleration, times, axis=0)
            torque_rate = np.gradient(raw['tau'], times, axis=0)
            metrics.update(joint_acceleration_rms_rad_s2=np.sqrt(np.mean(acceleration ** 2, axis=1)),
                           joint_jerk_rms_rad_s3=np.sqrt(np.mean(jerk ** 2, axis=1)),
                           torque_rate_rms_nm_s=np.sqrt(np.mean(torque_rate ** 2, axis=1)))
        np.savez_compressed(folder / 'metrics.npz', **metrics)
        with (folder / 'metrics.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(metrics.keys())
            writer.writerows(zip(*metrics.values()))
        violations = np.flatnonzero(bad)
        reasons = []
        if len(violations):
            i = violations[0]
            reasons = [name for name, condition in [('ankle_z', ankle_z[i] > .25),
                       ('wrist_z', wrist_z[i] > .25), ('torso_z', torso_z[i] > .5),
                       ('gravity_z', gravity_error[i] > .8)] if condition]
        summary = dict(trial=trial, samples=len(frame), sampled_duration_s=float(times[-1]),
                       unique_reference_frames=int(len(np.unique(frame))),
                       maximum_sample_gap_s=float(np.diff(raw['time']).max()) if len(frame) > 1 else None,
                       reference_end_reached=bool(reached_end),
                       tracking_thresholds_passed=not bool(bad.any()),
                       first_tracking_violation_s=float(times[violations[0]]) if len(violations) else None,
                       first_tracking_violation_reasons=','.join(reasons),
                       mean_joint_rmse_rad=float(metrics['joint_rmse_rad'].mean()),
                       mean_aligned_body_mpjpe_m=float(metrics['aligned_body_mpjpe_m'].mean()),
                       mean_deployment_world_body_mpjpe_m=float(metrics['deployment_world_body_mpjpe_m'].mean()),
                       mean_torque_rms_nm=float(metrics['torque_rms_nm'].mean()),
                       mean_absolute_mechanical_power_w=float(metrics['absolute_mechanical_power_w'].mean()),
                       synchronization_age_p95_s=float(np.percentile(raw['sync_age_s'], 95)))
        for name in ('joint_acceleration_rms_rad_s2', 'joint_jerk_rms_rad_s3', 'torque_rate_rms_nm_s'):
            summary['mean_' + name] = float(metrics[name].mean()) if name in metrics else None
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
        self.summaries.append(summary)
        with (self.session / 'trials.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary))
            writer.writeheader()
            writer.writerows(self.summaries)
        (self.session / 'metric_definitions.json').write_text(json.dumps(dict(
            reference='Each policy uses its own NPZ, matched by the most recent published commanded reference frame.',
            sampling='MuJoCo simulation time, at most 50 Hz. Policy state is exchanged asynchronously; age is recorded. This is not a lockstep replay.',
            world_error='Reference transformed once by initial deployment yaw and XY translation; Z remains the original reference height.',
            aligned_error='Per-sample torso XY and relative yaw aligned; reference torso height retained.',
            termination='Diagnostic BadTracking-style thresholds using torso reference. Violations are recorded without auto-reset. These sampled checks are not the original evaluator termination implementation.',
            reward='No training reward is available from this ONNX deployment pipeline.',
            success='Reaching final reference frame alone does not establish successful physical execution.',
        ), indent=2))
        self.rows = []
