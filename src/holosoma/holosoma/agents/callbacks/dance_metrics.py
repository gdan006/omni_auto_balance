"""Read-only reward and tracking recorder for the standard eval_agent entrypoint."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from holosoma.agents.callbacks.base_callback import RLEvalCallback


@dataclass(frozen=True)
class DanceMetricsConfig:
    output_dir: str
    hardware: bool = False
    stability: bool = False
    reference_npz: str = ''
    stability_config: str = ''


@dataclass(frozen=True)
class DanceMetricsCallbackConfig:
    config: DanceMetricsConfig
    _target_: str = 'holosoma.agents.callbacks.dance_metrics.DanceMetricsCallback'


class DanceMetricsCallback(RLEvalCallback):
    def on_pre_evaluate_policy(self):
        self.records = []
        self.pending = None
        self.env = self.training_loop._unwrap_env()
        self.command = self.env.command_manager.get_state('motion_command')
        self.feet = [list(self.command.motion_cfg.body_names_to_track).index(name)
                     for name in ('left_ankle_roll_link', 'right_ankle_roll_link')]
        if self.config.stability:
            from holosoma.utils.stability_metrics import SupportRecorder

            self.support_recorder = SupportRecorder(self.env, self.config.reference_npz,
                                                    self.config.stability_config)
            self.support_records = []
        if self.config.hardware:
            terms = [term for _, term in self.env.action_manager.iter_terms()
                     if all(hasattr(term, key) for key in
                            ('torques_substep', 'dof_pos_substep', 'dof_vel_substep', '_actions_after_delay'))]
            if len(terms) != 1 or self.env.robot_config.control.control_type != 'P':
                raise ValueError('Hardware recording requires one position-PD joint control term')
            self.hardware_term = terms[0]
            self.hardware_buffers = {k: [] for k in ('q_substep', 'dq_substep', 'tau_substep', 'target_q', 'raw_action')}

    def on_pre_eval_env_step(self, actor_state):
        # PPO calls this hook once before its loop, without a step. Record only
        # actual loop iterations to avoid a duplicated initial sample.
        if 'step' not in actor_state:
            return actor_state
        command = self.command
        if self.config.hardware:
            self.hardware_default = self.env.default_dof_pos[0].detach().cpu().numpy().copy()
        error = torch.linalg.vector_norm(command.robot_body_pos_w - command.body_pos_w, dim=-1)[0]
        aligned = torch.linalg.vector_norm(command.robot_body_pos_w - command.body_pos_relative_w, dim=-1)[0]
        joint = torch.sqrt(torch.mean((command.robot_joint_pos - command.joint_pos) ** 2))
        self.pending = dict(
            time_s=actor_state['step'] * float(self.env.dt), reference_frame=int(command.time_steps[0]),
            episode_step=int(self.env.episode_length_buf[0]), joint_rmse_rad=float(joint),
            body_error_m=float(error.mean()), aligned_body_error_m=float(aligned.mean()),
            foot_error_m=float(error[self.feet].mean()),
        )
        if self.config.stability:
            self.pending['root_xy_error_m'] = float(torch.linalg.vector_norm(
                command.robot_root_pos_w[0, :2] - command.root_pos_w[0, :2]))
            start = not self.records or self.records[-1]['reset']
            self.support_records.append(self.support_recorder.sample(int(command.time_steps[0]), start))
        return actor_state

    def on_post_eval_env_step(self, actor_state):
        # Capture the returned reward, including weights, dt, penalties and
        # clipping. The simulator may have auto-reset by this point, so do not
        # use its new pose for the tracking error of the transition just taken.
        self.pending.update(reward=float(actor_state['rewards'][0]), reset=bool(actor_state['dones'][0]),
                            timeout=bool(self.env.time_out_buf[0]))
        self.records.append(self.pending)
        if self.config.hardware:
            term = self.hardware_term
            for key, tensor in (('q_substep', term.dof_pos_substep), ('dq_substep', term.dof_vel_substep),
                                ('tau_substep', term.torques_substep)):
                self.hardware_buffers[key].append(tensor[0].detach().cpu().numpy().copy())
            # Delayed PD input and substep histories survive ActionTerm.reset;
            # the plain term.torques buffer does not, so never record that here.
            target = (term._actions_after_delay[0] * term.action_scales).detach().cpu().numpy().copy()
            self.hardware_buffers['target_q'].append(target + self.hardware_default)
            self.hardware_buffers['raw_action'].append(actor_state['actions'][0].detach().cpu().numpy().copy())
        self.pending = None
        if len(self.records) % 500 == 0:
            print(f'Evaluation: {len(self.records)} control steps recorded', flush=True)
        return actor_state

    def on_post_evaluate_policy(self):
        if not self.records:
            return
        folder = Path(self.config.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        rows = {k: np.asarray([row[k] for row in self.records]) for k in self.records[0]}
        for key in ('reward', 'joint_rmse_rad', 'body_error_m', 'aligned_body_error_m', 'foot_error_m'):
            if not np.isfinite(rows[key]).all():
                raise RuntimeError(f'Evaluation has nonfinite {key}')
        np.savez_compressed(folder / 'metrics.npz', **rows)
        with (folder / 'metrics.csv').open('w') as file:
            writer = csv.DictWriter(file, fieldnames=list(self.records[0]))
            writer.writeheader()
            writer.writerows(self.records)
        if self.config.hardware:
            from holosoma.utils.hardware_metrics import save_hardware

            raw = {key: np.stack(values) for key, values in self.hardware_buffers.items()}
            raw.update(physics_dt=float(self.env.sim_dt), control_dt=float(self.env.dt),
                       joint_names=np.asarray(self.env.simulator.dof_names, dtype=str),
                       effort_limits=self.env.torque_limits.detach().cpu().numpy().copy(),
                       velocity_limits=self.env.dof_vel_limits.detach().cpu().numpy().copy(),
                       episode_start=np.r_[True, rows['reset'][:-1]], reset_after=rows['reset'])
            save_hardware(folder, raw)
        if self.config.stability:
            self.support_recorder.save(folder, self.support_records, rows)
