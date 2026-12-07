"""Paired evaluations using the new repository's evaluation session with the MuJoCo backend."""
from __future__ import annotations
import argparse
from dataclasses import dataclass, replace
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get('HOLOSOMA_EVAL_REPO', ROOT / 'new_holosoma/holosoma')).resolve()
sys.path.insert(0, str(REPO / 'src/holosoma'))
from holosoma.agents.callbacks.base_callback import RLEvalCallback

@dataclass(frozen=True)
class RecorderConfig:
    config: str
    _target_: str = 'evaluate_newrepo_mujoco_pair.RewardRecorder'
    reference: str = ''

class RewardRecorder(RLEvalCallback):
    def __init__(self, config, training_loop, reference=''):
        super().__init__(config, training_loop)
        self.reference = reference

    def on_pre_evaluate_policy(self):
        self.rows = []
        self.contact_events = []
        self.pelvis_samples = []
        self.pelvis_events = []
        self.tracking_rows = []
        self.env = self.training_loop._unwrap_env()
        self.command = self.env.command_manager.get_state('motion_command')
        names = list(self.command.motion_cfg.body_names_to_track)
        self.feet = [names.index(n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
        self.wrists = [names.index(n) for n in ('left_wrist_yaw_link', 'right_wrist_yaw_link')]
        self.quality = None
        if os.environ.get('HOLOSOMA_PAIR_QUALITY') == '1':
            from quality_metrics import QualityRecorder
            self.quality = QualityRecorder(self.env, self.command, self.reference, self.config)
    def on_pre_eval_env_step(self, state):
        # Sample before auto-reset can replace the pose and reference frame.
        if self.quality is not None:
            self.quality.pre()
        command = self.command
        error = command.robot_body_pos_w[0] - command.body_pos_w[0]
        aligned = command.robot_body_pos_w[0] - command.body_pos_relative_w[0]
        joint_error = command.robot_joint_pos[0] - command.joint_pos[0]
        self.tracking_rows.append([
            float((joint_error.square().mean()).sqrt()),
            float(aligned.norm(dim=-1).mean()),
            float(error.norm(dim=-1).mean()),
            float(error[self.feet].norm(dim=-1).mean()),
            float(aligned[self.feet, 2].abs().max()),
            float(aligned[self.wrists, 2].abs().max()),
            int(command.time_steps[0]),
        ])
        return state
    def on_post_eval_env_step(self, state):
        if self.quality is not None:
            self.quality.post(state)
        extras = state.get('extras', {})
        pelvis = getattr(self.env, '_pelvis_height_sample', None)
        if pelvis is not None:
            sample = dict(step=len(self.rows)+1, time_s=(len(self.rows)+1)*float(self.env.dt), **pelvis)
            self.pelvis_samples.append(sample)
            if pelvis['triggered']:
                self.pelvis_events.append(sample)
        hits = getattr(self.env, '_body_ground_hits', [])
        if hits:
            self.contact_events.append(dict(step=len(self.rows) + 1, time_s=(len(self.rows) + 1) * float(self.env.dt), bodies=hits))
        timeout = extras.get('time_outs', getattr(self.env, 'time_out_buf', None))
        self.rows.append((float(state['rewards'][0]), bool(state['dones'][0]),
                          bool(timeout[0]) if timeout is not None else False))
        if len(self.rows) % 500 == 0:
            print(f'Recorded {len(self.rows)} evaluation steps', flush=True)
        return state
    def on_post_evaluate_policy(self):
        if not self.rows:
            raise RuntimeError('Original evaluator produced no recorded steps')
        folder = Path(self.config)
        arr = np.asarray(self.rows)
        dt = float(self.env.dt)
        ends = np.flatnonzero(arr[:, 1]) + 1
        lengths = np.diff(np.r_[0, ends]) * dt
        summary = dict(steps=len(arr), dt=dt, mean_reward=float(arr[:, 0].mean()),
                       first_episode_duration_s=float((ends[0] if len(ends) else len(arr)) * dt),
                       mean_ended_episode_duration_s=float(lengths.mean()) if len(lengths) else None,
                       resets=int(arr[:, 1].sum()), timeouts=int((arr[:, 1].astype(bool) & arr[:, 2].astype(bool)).sum()),
                       non_timeout_resets=int((arr[:, 1].astype(bool) & ~arr[:, 2].astype(bool)).sum()),
                       no_reset_over_horizon=not bool(len(ends)))
        np.savez(folder / 'metrics.npz', reward=arr[:, 0], reset=arr[:, 1].astype(bool), timeout=arr[:, 2].astype(bool), dt=dt)
        tracking = np.asarray(self.tracking_rows)
        np.savez(folder / 'tracking.npz',
                 joint_rmse_rad=tracking[:, 0], aligned_body_mpjpe_m=tracking[:, 1],
                 world_body_mpjpe_m=tracking[:, 2], world_ankle_error_m=tracking[:, 3],
                 max_ankle_z_error_m=tracking[:, 4], max_wrist_z_error_m=tracking[:, 5],
                 reference_frame=tracking[:, 6].astype(int),
                 reset=arr[:, 1].astype(bool), dt=dt)
        if os.environ.get('HOLOSOMA_PAIR_BODY_GROUND') == '1':
            summary['body_ground_resets'] = len(self.contact_events)
            summary['completed_without_body_ground_contact'] = not bool(self.contact_events)
            summary['first_body_ground_contact_s'] = self.contact_events[0]['time_s'] if self.contact_events else None
            (folder / 'body_ground_events.json').write_text(json.dumps(self.contact_events, indent=2))
        if os.environ.get('HOLOSOMA_PAIR_PELVIS_Z') is not None:
            summary.update(pelvis_height_resets=len(self.pelvis_events),
                pelvis_z_threshold_m=float(os.environ['HOLOSOMA_PAIR_PELVIS_Z']),
                first_pelvis_height_reset_s=self.pelvis_events[0]['time_s'] if self.pelvis_events else None,
                min_pelvis_z_m=min(x['pelvis_z_m'] for x in self.pelvis_samples) if self.pelvis_samples else None,
                completed_without_pelvis_height_reset=not bool(self.pelvis_events))
            (folder / 'pelvis_height_events.json').write_text(json.dumps(self.pelvis_events, indent=2))
            np.savez(folder / 'pelvis_height.npz',
                pelvis_z_m=np.array([x['pelvis_z_m'] for x in self.pelvis_samples]),
                triggered=np.array([x['triggered'] for x in self.pelvis_samples]), dt=dt)
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
        if self.quality is not None:
            self.quality.finish()


def paths(method):
    checkpoint = ROOT / 'src/holosoma/holosoma' / ('omni/model_23999.pt' if method == 'omni' else 'current_pipeline/model_19999 (1).pt')
    override = os.environ.get('HOLOSOMA_PAIR_OMNI_CHECKPOINT' if method == 'omni'
                              else 'HOLOSOMA_PAIR_BALANCE_CHECKPOINT')
    if override:
        checkpoint = Path(override).expanduser().resolve()
    motion = ROOT / 'converted_results/dance1_subject1_3945' / ('omni_original' if method == 'omni' else 'current_pipeline') / 'dance1_subject1.npz'
    if method == 'current_pipeline' and not motion.is_file():
        motion = motion.with_name('dance1_subject1currentpipeline.npz')
    motion_override = os.environ.get('HOLOSOMA_PAIR_OMNI_MOTION' if method == 'omni' else 'HOLOSOMA_PAIR_BALANCE_MOTION')
    if motion_override:
        motion = Path(motion_override).expanduser().resolve()
    return checkpoint, motion


def worker(args):
    if args.viewer:
        # Initialize Torch/Triton native libraries before MuJoCo opens its GL
        # viewer thread. Lazy Triton loading after GL initialization segfaults
        # in this environment (AdamW -> torch._dynamo -> triton.knobs).
        import torch._dynamo
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma.utils.config_registry import parse_config
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.eval_agent import run_eval_with_tyro
    checkpoint, motion = paths(args.worker)
    saved, wandb_path = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    evaluation = saved.get_eval_config()
    from holosoma.config_types.simulator import MujocoBackend
    # Select the cross-simulator backend, then set the episode cap from the clip.
    evaluation = replace(evaluation, simulator=replace(
        evaluation.simulator,
        _target_='holosoma.simulator.mujoco.mujoco.MuJoCo',
        config=replace(evaluation.simulator.config, name='mujoco',
                       mujoco_backend=MujocoBackend.CLASSIC,
                       sim=replace(evaluation.simulator.config.sim, render_mode='fake'))))
    if evaluation.training.num_envs != 1:
        raise ValueError('Original checkpoint eval_overrides must specify one env for this recorder')
    with np.load(motion, allow_pickle=False) as data:
        seconds = (len(data['joint_pos']) - 1) / float(data['fps'].item())
    dt = evaluation.simulator.config.sim.control_decimation_steps / evaluation.simulator.config.sim.fps
    folder = args.output_dir / args.worker / f'seed_{args.seed:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    options = ['--randomization.ignore-unsupported', 'True', '--training.headless', str(not args.viewer), '--training.seed', str(args.seed),
               '--training.max-eval-steps', str(args.steps or round(seconds / dt)), '--training.export-onnx', 'False',
               '--simulator.config.sim.max-episode-length-s', str(seconds),
               '--command.setup-terms.motion-command.params.motion-config.motion-dir', '',
               '--command.setup-terms.motion-command.params.motion-config.motion-file', str(motion)]
    cfg = parse_config(ExperimentConfig, default=evaluation, args=options)
    if cfg.termination != evaluation.termination:
        raise ValueError('Termination conditions must match the checkpoint evaluator')
    if os.environ.get('HOLOSOMA_PAIR_BODY_GROUND') == '1':
        from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
        cfg = replace(cfg, termination=TerminationManagerCfg(terms={
            'body_ground_contact': TerminationTermCfg(func='body_ground_termination:body_ground_contact'),
            'timeout': TerminationTermCfg(func='holosoma.managers.termination.terms.common:timeout_exceeded', is_timeout=True),
        }))
    pelvis_threshold = os.environ.get('HOLOSOMA_PAIR_PELVIS_Z')
    if pelvis_threshold is not None:
        if os.environ.get('HOLOSOMA_PAIR_BODY_GROUND') == '1':
            raise ValueError('Select either pelvis height or body contact reset')
        from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
        cfg = replace(cfg, termination=TerminationManagerCfg(terms={
            'pelvis_height': TerminationTermCfg(func='pelvis_height_termination:pelvis_height_below',
                                               params={'threshold': float(pelvis_threshold)}),
            'timeout': TerminationTermCfg(func='holosoma.managers.termination.terms.common:timeout_exceeded', is_timeout=True),
        }))
    if os.environ.get('HOLOSOMA_PAIR_QUALITY') == '1':
        terms = {name: (replace(term, func='quality_termination:RecordedBadTrackingZOnly')
            if term.func == 'holosoma.managers.termination.terms.wbt:BadTrackingZOnly' else term)
            for name, term in cfg.termination.terms.items()}
        cfg = replace(cfg, termination=replace(cfg.termination, terms=terms))
    cfg.save_config(str(folder / 'eval_config.yaml'))
    callbacks = dict(cfg.algo.config.eval_callbacks or {})
    callbacks['paired_reward_recorder'] = RecorderConfig(str(folder), reference=str(motion))
    object.__setattr__(cfg.algo.config, 'eval_callbacks', callbacks)
    (folder / 'provenance.json').write_text(json.dumps(dict(checkpoint=str(checkpoint), reference=str(motion), seed=args.seed,
        repo=str(REPO), episode_limit_s=cfg.simulator.config.sim.max_episode_length_s,
        entrypoint='holosoma.eval_agent.run_eval_with_tyro', overrides=options,
        termination_terms=list(cfg.termination.terms),
        note=(f'Pelvis world Z <= {pelvis_threshold} m termination; tracking/contact termination disabled.' if pelvis_threshold is not None else 'Body-ground contact termination, feet allowed; tracking termination disabled.' if os.environ.get('HOLOSOMA_PAIR_BODY_GROUND') == '1' else 'MuJoCo cross-simulator evaluation; timeout equals full reference duration. Saved PD, timing, tracking termination, reward and initial-pose noise retained. Unsupported randomization terms are skipped with warnings by the repository manager.')), indent=2))
    try:
        run_eval_with_tyro(cfg, CheckpointConfig(checkpoint=str(checkpoint)), saved, wandb_path)
    except KeyboardInterrupt:
        if not args.viewer:
            raise
        print('Viewer evaluation stopped by user.', flush=True)
    finally:
        if args.viewer:
            # MuJoCo Handle.close() requests exit asynchronously. Wait for its
            # daemon GL thread before Python unloads the native libraries.
            import threading
            for thread in threading.enumerate():
                target = getattr(thread, '_target', None)
                if (getattr(target, '__module__', '') == 'mujoco.viewer'
                        and getattr(target, '__name__', '') == '_launch_internal'):
                    thread.join(timeout=5.0)



def plot(output, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = []
    method_labels = [os.environ.get('HOLOSOMA_PAIR_OMNI_LABEL', 'Omni 24k'), os.environ.get('HOLOSOMA_PAIR_BALANCE_LABEL', 'Omni + balance 20k')]
    for method in ('omni', 'current_pipeline'):
        for seed in range(1, trials + 1):
            p = output / method / f'seed_{seed:02d}' / 'summary.json'
            records.append(dict(method=method, seed=seed, **json.loads(p.read_text())))
    with (output / 'trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    keys = ['mean_reward', 'mean_ended_episode_duration_s', 'first_episode_duration_s', 'non_timeout_resets']
    labels = ['Mean reward / control step', 'Mean ended episode duration (s)', 'First episode duration, capped (s)', 'Non-timeout resets / run']
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for ax, key, label in zip(axes.flat, keys, labels):
        for i, method in enumerate(('omni', 'current_pipeline')):
            values = [r[key] for r in records if r['method'] == method and r[key] is not None]
            color = ['#e58b24', '#187fb8'][i]
            if values:
                ax.bar(i, np.mean(values), yerr=np.std(values, ddof=1) if len(values)>1 else 0., color=color, alpha=.55, capsize=5)
                ax.scatter(i + np.linspace(-.12, .12, len(values)), values, color=color, s=18)
            else: ax.text(i, .5, 'No ended episodes', ha='center')
        ax.set_xticks([0,1], method_labels); ax.set_ylabel(label); ax.grid(axis='y', alpha=.25)
    fig.suptitle(f'MuJoCo cross-evaluation — {trials} paired seeds/method; mean ± SD')
    for ext in ['png','pdf']: fig.savefig(output / f'comparison.{ext}', dpi=180)
    plt.close(fig)
    rates = [np.mean([r['no_reset_over_horizon'] for r in records if r['method']==m]) for m in ('omni','current_pipeline')]
    fig, ax = plt.subplots(figsize=(6,4), layout='constrained'); ax.bar(method_labels, np.array(rates)*100, color=['#e58b24','#187fb8'])
    ax.set(ylabel='Runs without any reset over evaluation horizon (%)', ylim=(0,110), title=(f'Pelvis Z <= {os.environ["HOLOSOMA_PAIR_PELVIS_Z"]} m; full-motion horizon' if os.environ.get('HOLOSOMA_PAIR_PELVIS_Z') is not None else 'Full-motion timeout; body-ground termination' if os.environ.get('HOLOSOMA_PAIR_BODY_GROUND') == '1' else 'Full-motion timeout; saved tracking termination'))
    for i, rate in enumerate(rates):ax.text(i, rate*100+2, f'{round(rate*trials)}/{trials}', ha='center')
    for ext in ['png','pdf']:fig.savefig(output / f'no_reset_rate.{ext}', dpi=180)
    plt.close(fig)
    print('Saved CSV and PNG/PDF plots:', output)
    tracking_plotter = ROOT / 'scripts/plot_pair_tracking_bars.py'
    if list(output.glob('*/seed_*/tracking.npz')):
        subprocess.run([sys.executable, str(tracking_plotter), '--input-dir', str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--worker', choices=['omni','current_pipeline'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--viewer', action='store_true', help='Open the MuJoCo viewer for a single worker')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--steps', type=int, help='Optional short diagnostic rollout; default full motion')
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error('--steps must be positive')
    if args.viewer and not args.worker:
        parser.error('--viewer requires --worker')
    default_output = ROOT / 'eval_results/dance1_subject1_newrepo_mujoco_full_timeout_omni24k_balance20k_10runs'
    args.output_dir = (args.output_dir or (default_output.with_name(default_output.name + '_replay')
                                          if args.viewer else default_output)).resolve()
    if args.worker:
        os.chdir(REPO)
        worker(args)
        return
    if args.trials < 1: parser.error('--trials must be positive')
    if not args.plot_only:
        from holosoma.utils.eval_utils import CheckpointConfig,load_saved_experiment_config
        for method in ['omni','current_pipeline']:
            checkpoint,motion=paths(method)
            if not motion.is_file():raise FileNotFoundError(motion)
            cfg,_=load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
            print('Migrated checkpoint:', method, cfg.env_class, flush=True)
        if args.check_only:
            print('Config migration and input files checked; no simulator started.')
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if os.environ.get('HOLOSOMA_PAIR_QUALITY') == '1':
            from evaluate_reference_quality import compare
            compare({method: paths(method)[1] for method in ('omni', 'current_pipeline')},
                    ROOT/'src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml', args.output_dir)
        for seed in range(1,args.trials+1):
            for method in ['omni','current_pipeline']:
                folder=args.output_dir/method/f'seed_{seed:02d}';folder.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',method,'--seed',str(seed),'--output-dir',str(args.output_dir)]
                if args.steps:
                    cmd += ['--steps', str(args.steps)]
                print(f'{method}: seed {seed}/{args.trials}; log={folder / "console.log"}',flush=True)
                with (folder/'console.log').open('w') as stream:
                    result=subprocess.run(cmd,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode:
                    tail = (folder/'console.log').read_text(errors='replace').splitlines()[-35:]
                    print('\n'.join(tail), file=sys.stderr)
                    raise RuntimeError(f'Evaluation failed; see {folder / "console.log"}')
    plot(args.output_dir,args.trials)
    if os.environ.get('HOLOSOMA_PAIR_QUALITY') == '1':
        from aggregate_quality import aggregate
        aggregate(args.output_dir)

if __name__=='__main__':main()
