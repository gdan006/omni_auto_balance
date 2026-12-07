"""Paired independent-seed MuJoCo trials, episode statistics and mean/std plots."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('omni', 'current_pipeline')
COLORS = {'omni': '#e58b24', 'current_pipeline': '#187fb8'}


def episode_records(rows, dt):
    """Separate ended episodes from the right-censored final partial episode."""
    episodes, start = [], 0
    for end in np.flatnonzero(rows['reset']) + 1:
        end = int(end)
        episodes.append(dict(start_step=start, end_step=end, length_s=(end - start) * dt,
                             return_value=float(rows['reward'][start:end].sum()), censored=False,
                             timeout=bool(rows['timeout'][end - 1])))
        start = end
    if start < len(rows['reward']):
        end = len(rows['reward'])
        episodes.append(dict(start_step=start, end_step=end, length_s=(end - start) * dt,
                             return_value=float(rows['reward'][start:end].sum()), censored=True,
                             timeout=False))
    return episodes


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None,
                std=float(a.std(ddof=1)) if len(a) > 1 else (0. if len(a) else None))


def survival(durations, events):
    """Kaplan-Meier curve for time until the first reset (horizon is censored)."""
    durations, events = np.asarray(durations), np.asarray(events, dtype=bool)
    x, y, remaining = [0.], [1.], 1.
    for t in np.unique(durations[events]):
        deaths = np.sum((durations == t) & events)
        at_risk = np.sum(durations >= t)
        remaining *= 1 - deaths / at_risk
        x.append(float(t))
        y.append(float(remaining))
    x.append(float(durations.max()))
    y.append(float(remaining))
    return x, y


def checkpoint_for(variant, args):
    override = getattr(args, f'{variant}_checkpoint', None)
    return (override or ROOT / f'src/holosoma/holosoma/{variant}/model_16000.pt').resolve()


def trial(variant, seed, args):
    folder = args.output_dir / 'runs' / f'seed_{seed:02d}'
    log = folder / f'{variant}.log'
    folder.mkdir(parents=True, exist_ok=True)
    if args.resume:
        result_dir = folder / variant
        required = ['summary.json', 'metrics.npz']
        if args.hardware:
            required.append('hardware_summary.json')
        if args.stability:
            required.extend(['stability_summary.json', 'stability_raw.npz'])
        if all((result_dir / name).is_file() for name in required):
            report = json.loads((result_dir / 'summary.json').read_text())
            with np.load(result_dir / 'metrics.npz', allow_pickle=False) as data:
                valid = (len(data['reward']) == report['steps'] and np.isfinite(data['reward']).all())
            valid = valid and report['seed'] == seed
            valid = valid and (report['steps'] == args.steps if args.steps is not None
                               else report['full_reference_horizon_requested'])
            if not valid:
                raise ValueError(f'Existing result incompatible with resume: {result_dir}')
            return variant, seed, report, 0.
    command = [sys.executable, str(ROOT / 'scripts/evaluate_dance_mujoco.py'),
               '--variant', variant, '--seed', str(seed), '--no-plots', '--output-dir', str(folder),
               '--' + variant.replace('_', '-') + '-checkpoint', str(checkpoint_for(variant, args))]
    if args.steps:
        command += ['--steps', str(args.steps)]
    if args.hardware:
        command += ['--hardware']
    if args.stability:
        command += ['--stability']
    if args.stability_config:
        command += ['--stability-config', str(args.stability_config.resolve())]
    if args.motion_root:
        command += ['--motion-root', str(args.motion_root.resolve())]
    start = time.monotonic()
    with log.open('w') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                            'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    report = json.loads((folder / variant / 'summary.json').read_text())
    return variant, seed, report, time.monotonic() - start


def write_csv(path, records):
    with path.open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def aggregate(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    trials, episodes, arrays, summaries = [], [], {}, {}
    reward_configs = []
    for variant in VARIANTS:
        runs = []
        for seed in range(args.start_seed, args.start_seed + args.trials):
            folder = args.output_dir / 'runs' / f'seed_{seed:02d}' / variant
            report = json.loads((folder / 'summary.json').read_text())
            reward_configs.append(report['reward_config'])
            with np.load(folder / 'metrics.npz') as data:
                rows = {k: data[k].copy() for k in data.files}
            dt = report['dt']
            eps = episode_records(rows, dt)
            first = eps[0]
            ended = [ep['length_s'] for ep in eps if not ep['censored']]
            row = dict(variant=variant, seed=seed, first_episode_length_capped_s=first['length_s'],
                       first_episode_censored=first['censored'],
                       mean_completed_episode_length_s=float(np.mean(ended)) if ended else None,
                       resets=int(rows['reset'].sum()),
                       non_timeout_resets=int((rows['reset'] & ~rows['timeout']).sum()),
                       mean_reward=float(rows['reward'].mean()), total_reward=float(rows['reward'].sum()),
                       aligned_body_error_m=float(rows['aligned_body_error_m'].mean()),
                       world_body_error_m=float(rows['body_error_m'].mean()),
                       joint_rmse_rad=float(rows['joint_rmse_rad'].mean()),
                       reference_coverage=report['unique_reference_frame_fraction'])
            trials.append(row)
            episodes += [dict(variant=variant, seed=seed, episode_index=i, **ep) for i, ep in enumerate(eps)]
            runs.append(rows)
        own = [r for r in trials if r['variant'] == variant]
        completed = [ep['length_s'] for ep in episodes if ep['variant'] == variant and not ep['censored']]
        arrays[variant] = runs
        summaries[variant] = {k: stats([r[k] for r in own]) for k in (
            'first_episode_length_capped_s', 'resets', 'non_timeout_resets', 'mean_reward',
            'total_reward', 'aligned_body_error_m', 'world_body_error_m', 'joint_rmse_rad', 'reference_coverage')}
        summaries[variant].update(
            completed_episode_lengths_pooled=stats(completed),
            mean_completed_episode_length_across_runs=stats(
                [r['mean_completed_episode_length_s'] for r in own
                 if r['mean_completed_episode_length_s'] is not None]),
            first_episodes_reaching_horizon=sum(r['first_episode_censored'] for r in own),
            first_episode_horizon_s=len(runs[0]['reward']) * dt,
        )
    write_csv(args.output_dir / 'trials.csv', trials)
    write_csv(args.output_dir / 'episodes.csv', episodes)
    summary = dict(trials_per_method=args.trials, seeds=list(range(args.start_seed, args.start_seed + args.trials)),
                   policies=summaries, same_reward_config=all(c == reward_configs[0] for c in reward_configs),
                   note='First episode lengths are capped at the evaluation horizon. Last partial episodes are censored, not failures. Repeats use evaluation seeds, not independent training seeds.')
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    t = arrays['omni'][0]['time_s']
    if any(not np.array_equal(r['time_s'], t) for runs in arrays.values() for r in runs):
        raise ValueError('Trials have different time grids')
    dt = float(t[1] - t[0]) if len(t) > 1 else report['dt']

    def save(fig, name):
        fig.savefig(args.output_dir / f'{name}.png', dpi=180)
        fig.savefig(args.output_dir / f'{name}.pdf')
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout='constrained')
    for variant, runs in arrays.items():
        rewards = np.stack([r['reward'] for r in runs])
        window = min(len(t), max(1, round(1 / dt)))
        smoothed = np.stack([np.convolve(r, np.ones(window) / window, mode='valid') for r in rewards])
        for ax, x, values in ((axes[0], (t + dt)[window - 1:], smoothed),
                               (axes[1], t + dt, np.cumsum(rewards, axis=1))):
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1])
            ax.plot(x, mean, color=COLORS[variant], label=variant)
            ax.fill_between(x, mean - std, mean + std, color=COLORS[variant], alpha=.18)
    axes[0].set(ylabel='Reward / step (1 s rolling mean)', title=f'Selected checkpoints — {args.trials} trials per method; mean ± SD')
    axes[1].set(ylabel='Cumulative reward across resets', xlabel='Elapsed simulation time (s)')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    save(fig, 'reward_mean_std')

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    for ax, key, label in zip(axes.flat,
                             ['joint_rmse_rad', 'body_error_m', 'aligned_body_error_m', 'foot_error_m'],
                             ['Joint RMSE (rad)', 'World body MPJPE (m)', 'Aligned body MPJPE (m)', 'World ankle error (m)']):
        for variant, runs in arrays.items():
            values = np.stack([r[key] for r in runs])
            mean, std = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1])
            ax.plot(t, mean, color=COLORS[variant], label=variant)
            ax.fill_between(t, mean - std, mean + std, color=COLORS[variant], alpha=.18)
        ax.set(ylabel=label, xlabel='Elapsed simulation time (s)')
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(f'Tracking each policy’s own reference — {args.trials} trials; mean ± SD')
    save(fig, 'tracking_mean_std')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for index, variant in enumerate(VARIANTS):
        own = [r for r in trials if r['variant'] == variant]
        lengths = np.array([r['first_episode_length_capped_s'] for r in own])
        events = np.array([not r['first_episode_censored'] for r in own])
        xj = index + np.linspace(-.12, .12, len(own))
        color = COLORS[variant]
        stat = stats(lengths)
        axes[0, 0].bar(index, stat['mean'], yerr=stat['std'], capsize=5, color=color, alpha=.35)
        axes[0, 0].scatter(xj[events], lengths[events], color=color, s=30)
        axes[0, 0].scatter(xj[~events], lengths[~events], color=color, marker='^', s=45)
        sx, sy = survival(lengths, events)
        axes[0, 1].step(sx, sy, where='post', color=color, label=variant)
        completed = [r['mean_completed_episode_length_s'] for r in own
                     if r['mean_completed_episode_length_s'] is not None]
        if completed:
            st = stats(completed)
            axes[1, 0].bar(index, st['mean'], yerr=st['std'], capsize=5, color=color, alpha=.6)
            axes[1, 0].annotate(f'n={len(completed)} runs', (index, st['mean']), xytext=(0, 8), textcoords='offset points', ha='center')
        else:
            axes[1, 0].text(index, .5, 'No ended\nepisodes', ha='center', transform=axes[1, 0].get_xaxis_transform())
        resets = [r['non_timeout_resets'] for r in own]
        st = stats(resets)
        axes[1, 1].bar(index, st['mean'], yerr=st['std'], capsize=5, color=color, alpha=.35)
        axes[1, 1].scatter(xj, resets, color=color, s=30)
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.set_xticks([0, 1], VARIANTS)
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.25)
    axes[0, 0].set(ylabel='First episode duration (s), capped', title='Mean ± SD across runs; triangles = still alive at horizon')
    axes[0, 1].set(xlabel='Time since episode start (s)', ylabel='Probability of no reset', ylim=(-.02, 1.05), title='First episode survival (Kaplan–Meier)')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=.25)
    axes[1, 0].set(ylabel='Mean ended-episode duration per run (s)', title='Mean ± SD across runs with ended episodes; tails excluded')
    axes[1, 1].set(ylabel='Non-timeout resets / run', title='Mean ± SD across runs')
    save(fig, 'episode_length_comparison')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--omni-checkpoint', type=Path)
    parser.add_argument('--current-pipeline-checkpoint', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--start-seed', type=int, default=1)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse completed trials in the same compatible campaign')
    parser.add_argument('--hardware', action='store_true', help='Also record and aggregate physics-rate hardware metrics')
    parser.add_argument('--stability', action='store_true', help='Also record actual contacts/support and plot balance metrics')
    parser.add_argument('--stability-config', type=Path)
    parser.add_argument('--motion-root', type=Path, help='Optional root with two reference directories')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_10runs')
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1 or (args.steps is not None and args.steps < 1):
        parser.error('Trial count, worker count and step count must be positive')
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        campaign = dict(trials=args.trials, workers=args.workers, start_seed=args.start_seed,
                        steps=args.steps, hardware=args.hardware, stability=args.stability,
                        stability_config=json.loads(args.stability_config.read_text()) if args.stability_config else None,
                        checkpoint_sha256={
                            v: hashlib.sha256(checkpoint_for(v, args).read_bytes()).hexdigest()
                            for v in VARIANTS})
        campaign['checkpoints'] = {v: str(checkpoint_for(v, args)) for v in VARIANTS}
        if args.motion_root:
            campaign['motion_root'] = str(args.motion_root.resolve())
            campaign['reference_sha256'] = {
                v: hashlib.sha256((args.motion_root / ('omni_original' if v == 'omni' else v)
                                   / 'dance1_subject1.npz').read_bytes()).hexdigest() for v in VARIANTS}
        manifest = args.output_dir / 'campaign.json'
        if args.resume and manifest.is_file():
            previous = json.loads(manifest.read_text())
            for key in ('steps', 'hardware', 'stability', 'stability_config', 'checkpoint_sha256', 'motion_root', 'reference_sha256'):
                if previous.get(key) != campaign.get(key):
                    raise ValueError(f'Cannot resume: campaign setting {key} changed; use a new output directory')
        elif args.resume and list((args.output_dir / 'runs').glob('seed_*/*/summary.json')):
            raise ValueError('Cannot resume existing results without campaign.json')
        (args.output_dir / 'campaign.json').write_text(json.dumps(campaign, indent=2))
        jobs = [(v, seed) for seed in range(args.start_seed, args.start_seed + args.trials) for v in VARIANTS]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(trial, v, seed, args) for v, seed in jobs]
            for i, future in enumerate(as_completed(pending), 1):
                variant, seed, report, seconds = future.result()
                print(f'[{i}/{len(jobs)}] {variant} seed={seed}: {seconds:.1f}s; reward={report["mean_reward_per_step"]:.5f}; resets={report["resets"]}', flush=True)
    summary = aggregate(args)
    if args.hardware:
        sys.path.insert(0, str(ROOT / 'src/holosoma'))
        from holosoma.utils.hardware_metrics import plot_hardware_reports

        hardware = {v: [json.loads((args.output_dir / 'runs' / f'seed_{seed:02d}' / v / 'hardware_summary.json').read_text())
                        for seed in range(args.start_seed, args.start_seed + args.trials)] for v in VARIANTS}
        values, combined = [], {}
        for v, reports in hardware.items():
            for seed, report in zip(range(args.start_seed, args.start_seed + args.trials), reports):
                values.append(dict(variant=v, seed=seed, **report['overall']))
            combined[v] = {key: stats([r['overall'][key] for r in reports if r['overall'][key] is not None])
                           for key in reports[0]['overall']}
        write_csv(args.output_dir / 'hardware_trials.csv', values)
        (args.output_dir / 'hardware_summary.json').write_text(json.dumps(combined, indent=2))
        plot_hardware_reports(hardware, args.output_dir)
    if args.stability:
        from plot_balance_evaluation import aggregate_balance

        aggregate_balance(args.output_dir, range(args.start_seed, args.start_seed + args.trials), args.hardware)
    print(json.dumps(summary['policies'], indent=2), flush=True)
    print(f'Finished: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
