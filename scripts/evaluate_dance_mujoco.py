"""Evaluate two G1 PPO policies with their own references; save reward/tracking plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/holosoma'))

import numpy as np

from holosoma.agents.callbacks.dance_metrics import DanceMetricsCallbackConfig, DanceMetricsConfig
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.eval_agent import run_eval_with_tyro
from holosoma.utils.config_registry import parse_config
from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config


def summarize(rows, dt, frames):
    failed = np.flatnonzero(rows['reset'] & ~rows['timeout'])
    first = int(failed[0]) if len(failed) else len(rows['reward'])
    return dict(
        steps=len(rows['reward']), duration_s=len(rows['reward']) * dt,
        mean_reward_per_step=float(rows['reward'].mean()),
        total_reward=float(rows['reward'].sum()),
        resets=int(rows['reset'].sum()), non_timeout_resets=len(failed),
        first_non_timeout_reset_s=float((first + 1) * dt) if len(failed) else None,
        unique_reference_frame_fraction=float(len(np.unique(rows['reference_frame'])) / frames),
        mean_joint_rmse_rad=float(rows['joint_rmse_rad'].mean()),
        mean_body_error_m=float(rows['body_error_m'].mean()),
        mean_aligned_body_error_m=float(rows['aligned_body_error_m'].mean()),
        mean_foot_error_m=float(rows['foot_error_m'].mean()),
        mean_body_error_before_first_failure_m=float(rows['body_error_m'][:first + 1].mean()),
    )


def evaluate(variant, args):
    reference = 'omni_original' if variant == 'omni' else 'current_pipeline'
    model = (getattr(args, f'{variant}_checkpoint', None)
             or ROOT / f'src/holosoma/holosoma/{variant}/model_16000.pt').resolve()
    motion_dir = (args.motion_root or ROOT / 'converted_results/dance1_subject1_3945') / reference
    with np.load(motion_dir / 'dance1_subject1.npz') as motion:
        frames = len(motion['joint_pos'])
        fps = float(motion['fps'].item())
    saved, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(model)))
    folder = args.output_dir / variant
    folder.mkdir(parents=True, exist_ok=True)
    options = [
        'simulator:mujoco', 'logger:disabled', '--training.headless', str(not args.viewer),
        '--training.num-envs', '1', '--training.seed', str(args.seed),
        '--training.export-onnx', 'False', '--randomization.ignore-unsupported', 'True',
        '--simulator.config.sim.max-episode-length-s', str(frames / fps + 5),
        '--command.setup-terms.motion-command.params.motion-config.motion-dir', str(motion_dir),
        '--command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale', '0',
    ]
    cfg = parse_config(ExperimentConfig, default=saved.get_eval_config(), args=options)
    dt = cfg.simulator.config.sim.control_decimation_steps / cfg.simulator.config.sim.fps
    count = args.steps or max(1, round((frames - 1) / fps / dt))
    object.__setattr__(cfg.training, 'max_eval_steps', count)
    stability_config = str(args.stability_config.resolve()) if args.stability_config else ''
    if args.stability_config:
        values = json.loads(Path(stability_config).read_text())
        if values.get('reference_contacts_npz'):
            values['reference_contacts_npz'] = values['reference_contacts_npz'].format(variant=variant)
        stability_config = str(folder / 'stability_config.json')
        Path(stability_config).write_text(json.dumps(values, indent=2))
    object.__setattr__(cfg.algo.config, 'eval_callbacks', {
        'dance_metrics': DanceMetricsCallbackConfig(DanceMetricsConfig(
            str(folder), hardware=args.hardware, stability=args.stability,
            reference_npz=str(motion_dir / 'dance1_subject1.npz'), stability_config=stability_config)),
    })
    cfg.save_config(str(folder / 'eval_config.yaml'))
    # Same entrypoint as README: only inject a read-only metrics callback.
    run_eval_with_tyro(cfg, CheckpointConfig(checkpoint=str(model)), saved, None)
    with np.load(folder / 'metrics.npz') as recorded:
        rows = {key: recorded[key].copy() for key in recorded.files}
    report = summarize(rows, dt, frames)
    report.update(checkpoint=str(model),
                  iteration=int(model.stem.split('_')[-1]) if model.stem.split('_')[-1].isdigit() else None,
                  reference=str(motion_dir),
                  seed=args.seed, dt=dt, reference_frames=frames,
                  full_reference_horizon_requested=args.steps is None,
                  reward_config=saved.to_serializable_dict()['reward'])
    (folder / 'summary.json').write_text(json.dumps(report, indent=2))
    print(variant, {k: report[k] for k in ('mean_reward_per_step', 'total_reward', 'non_timeout_resets')}, flush=True)
    return rows, report


def plot(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'omni': '#e58b24', 'current_pipeline': '#187fb8'}
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout='constrained')
    for variant, (rows, report) in results.items():
        t = rows['time_s'] + report['dt']
        reward = rows['reward']
        color = colors[variant]
        axes[0].plot(t, reward, color=color, alpha=.2, linewidth=.7)
        window = min(len(reward), max(1, round(1 / report['dt'])))
        smooth = np.convolve(reward, np.ones(window) / window, mode='valid')
        axes[0].plot(t[window - 1:], smooth, color=color, label=variant)
        axes[1].plot(t, np.cumsum(reward), color=color, label=variant)
        reset_t = t[rows['reset']]
        axes[0].scatter(reset_t, reward[rows['reset']], color=color, marker='x', s=25)
    axes[0].set(title='MuJoCo evaluation reward — selected checkpoints', ylabel='Reward / control step')
    axes[1].set(ylabel='Cumulative reward (across resets)', xlabel='Elapsed simulation time (s)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(output / 'reward_comparison.png', dpi=180)
    fig.savefig(output / 'reward_comparison.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    for ax, key, label in zip(axes.flat,
                             ['joint_rmse_rad', 'body_error_m', 'aligned_body_error_m', 'foot_error_m'],
                             ['Joint RMSE (rad)', 'World body MPJPE (m)', 'Aligned body MPJPE (m)', 'World ankle error (m)']):
        for variant, (rows, report) in results.items():
            ax.plot(rows['time_s'], rows[key], color=colors[variant], label=variant, linewidth=1)
            for t in (rows['time_s'] + report['dt'])[rows['reset']]:
                ax.axvline(t, color=colors[variant], alpha=.15, linestyle='--')
        ax.set(ylabel=label, xlabel='Elapsed simulation time (s)')
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Tracking against each policy’s own reference — selected checkpoints')
    fig.savefig(output / 'tracking_comparison.png', dpi=180)
    fig.savefig(output / 'tracking_comparison.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, help='Control steps per policy; default is one full clip duration')
    parser.add_argument('--omni-checkpoint', type=Path, help='Override Omni checkpoint; default model_16000.pt')
    parser.add_argument('--current-pipeline-checkpoint', type=Path, help='Override balance checkpoint; default model_16000.pt')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--variant', choices=('both', 'omni', 'current_pipeline'), default='both')
    parser.add_argument('--no-plots', action='store_true', help='Record a trial without individual figures')
    parser.add_argument('--hardware', action='store_true', help='Record physics-rate joint/torque data and hardware metrics')
    parser.add_argument('--stability', action='store_true', help='Record actual ground contacts, support hull and slip')
    parser.add_argument('--stability-config', type=Path, help='Optional shared contact/event threshold JSON')
    parser.add_argument('--motion-root', type=Path, help='Optional reference root containing omni_original/ and current_pipeline/')
    parser.add_argument('--viewer', action='store_true', help='Open viewer; default is headless')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000')
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error('--steps must be positive')
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Evaluate separately but with the same seed, simulation duration and setup.
    variants = ('omni', 'current_pipeline') if args.variant == 'both' else (args.variant,)
    results = {variant: evaluate(variant, args) for variant in variants}
    reports = {variant: report for variant, (_, report) in results.items()}
    same_reward = (reports['omni']['reward_config'] == reports['current_pipeline']['reward_config']
                   if len(reports) == 2 else None)
    comparison_name = 'comparison.json' if len(reports) == 2 else f'comparison_{args.variant}.json'
    (args.output_dir / comparison_name).write_text(json.dumps(dict(
        policies=reports, same_checkpoint_reward_config=same_reward,
        note='Each policy tracks its own reference. Non-timeout resets are not necessarily physical falls.',
    ), indent=2))
    if not args.no_plots:
        plot(results, args.output_dir)
        if args.hardware:
            from holosoma.utils.hardware_metrics import plot_hardware_reports

            plot_hardware_reports({v: [json.loads((args.output_dir / v / 'hardware_summary.json').read_text())]
                                   for v in variants}, args.output_dir)
    print(f'Evaluation and plots saved: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
