"""50 paired-seed MuJoCo evaluations and confidence-interval comparisons."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('omni', 'current_pipeline')


def mean_ci(values, rng, repeats=10000):
    x = np.asarray(values, float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty trial values')
    samples = rng.integers(0, len(x), size=(repeats, len(x)))
    low, high = np.quantile(x[samples].mean(axis=1), [.025, .975])
    return dict(n=len(x), mean=float(x.mean()), ci95_low=float(low), ci95_high=float(high))


def wilson(values):
    x = np.asarray(values, float)
    if not len(x) or not np.isin(x, [0, 1]).all():
        raise ValueError('Expected binary completion observations')
    n, p, z = len(x), float(x.mean()), 1.959963984540054
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(n=n, mean=p, ci95_low=max(0., float(center - half)), ci95_high=min(1., float(center + half)))


def confidence_report(folder, start_seed, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = Path(folder)
    campaign_summary = json.loads((folder / 'summary.json').read_text())
    if not campaign_summary['same_reward_config']:
        raise ValueError('Different reward definitions; refusing reward comparison')
    with (folder / 'trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    selected = {m: {} for m in METHODS}
    for row in rows:
        method, seed = row['variant'], int(row['seed'])
        if method in selected and start_seed <= seed < start_seed + trials:
            if seed in selected[method]:
                raise ValueError('Duplicate seed/method in trials.csv')
            selected[method][seed] = row
    seeds = list(range(start_seed, start_seed + trials))
    if any(sorted(selected[m]) != seeds for m in METHODS):
        raise ValueError('Missing paired seeds in trials.csv')
    horizons = []
    for method in METHODS:
        for seed in seeds:
            p = folder / 'runs' / f'seed_{seed:02d}' / method / 'summary.json'
            report = json.loads(p.read_text())
            horizons.append((report['duration_s'], report['full_reference_horizon_requested']))
    if any(h != horizons[0] for h in horizons):
        raise ValueError('Different evaluation horizons')
    full = horizons[0][1]
    onset_path = folder / 'onset_analysis.json'
    onset = json.loads(onset_path.read_text()) if onset_path.is_file() else None
    panels = [
        ('completion_rate', 'Post-onset completion rate' if onset and full else
         'Full-clip completion rate' if full else 'Requested-horizon completion rate'),
        ('first_episode_length_capped_s', 'First episode duration, capped (s)'),
        ('mean_reward', 'Mean reward / control step'),
        ('aligned_body_error_m', 'Aligned body MPJPE (m)'),
        ('joint_rmse_rad', 'Joint RMSE (rad)'),
        ('non_timeout_resets', 'Non-timeout resets / run'),
    ]
    rng = np.random.default_rng(20261128)
    summaries = {m: {} for m in METHODS}
    differences, table = {}, []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for ax, (key, title) in zip(axes.flat, panels):
        paired_values = {}
        for i, (method, color) in enumerate(zip(METHODS, ('#e58b24', '#187fb8'))):
            values = np.array([float(selected[method][seed]['first_episode_censored'].lower() == 'true')
                               if key == 'completion_rate' else float(selected[method][seed][key]) for seed in seeds])
            paired_values[method] = values
            st = wilson(values) if key == 'completion_rate' else mean_ci(values, rng)
            summaries[method][key] = st
            table.append(dict(variant=method, metric=key, **st))
            ax.bar(i, st['mean'], color=color, alpha=.4)
            ax.plot([i, i], [st['ci95_low'], st['ci95_high']], color='black', linewidth=1.2)
            for bound in (st['ci95_low'], st['ci95_high']):
                ax.plot([i - .06, i + .06], [bound, bound], color='black', linewidth=1.2)
            ax.scatter(i + np.linspace(-.13, .13, trials), values, color=color, alpha=.65, s=13)
        differences[key] = mean_ci(paired_values['current_pipeline'] - paired_values['omni'], rng)
        ax.set_xticks([0, 1], ['Omni', 'Omni + balance'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
        if key == 'completion_rate':
            ax.set_ylim(0, 1.05)
    fig.suptitle(f'MuJoCo — {trials} paired evaluation seeds/method; mean and 95% CI; points = runs')
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'comparison_ci95.{suffix}', dpi=180)
    plt.close(fig)
    with (folder / 'confidence_intervals.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (folder / 'confidence_intervals.json').write_text(json.dumps(dict(
        policies=summaries, paired_difference_current_minus_omni=differences,
        trials_per_method=trials, horizon_s=horizons[0][0], full_reference_horizon=full,
        evaluation_scope='post-onset suffix' if onset else 'original clip',
        original_start_time_s=onset['start_time_s'] if onset else 0.,
        definitions='Completion means no reset during the requested horizon. First episode time capped at horizon; unfinished tails are censored. Completion CIs: Wilson; other mean/difference CIs: 10000 seed-level percentile bootstrap replicates. Differences resample paired seeds, not individual timesteps.',
        limitations='One trained checkpoint per method; inference concerns these checkpoints, not training-seed variability. Degenerate bootstrap intervals may occur with constant observations. Tracking averages over whole runs may cover different motion phases after resets.'
    ), indent=2, allow_nan=False))
    print(f'95% confidence interval comparison: {folder / "comparison_ci95.pdf"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--omni-checkpoint', type=Path)
    parser.add_argument('--current-pipeline-checkpoint', type=Path)
    parser.add_argument('--trials', type=int, default=50)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--start-seed', type=int, default=1)
    parser.add_argument('--steps', type=int, help='Default: full clip; shortened runs are not full-clip completion tests')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--rerun', action='store_true', help='Rerun completed trials instead of resuming')
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--stability', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_mujoco_50runs')
    args = parser.parse_args()
    if min(args.trials, args.workers) < 1 or (args.steps is not None and args.steps < 1):
        parser.error('Counts must be positive')
    args.output_dir = args.output_dir.resolve()
    command = [sys.executable, str(ROOT / 'scripts/evaluate_dance_trials.py'), '--trials', str(args.trials),
               '--workers', str(args.workers), '--start-seed', str(args.start_seed), '--output-dir', str(args.output_dir)]
    for variant in METHODS:
        checkpoint = getattr(args, f'{variant}_checkpoint')
        if checkpoint is not None:
            command += ['--' + variant.replace('_', '-') + '-checkpoint', str(checkpoint.resolve())]
    if not args.rerun:
        command.append('--resume')
    for flag in ('aggregate_only', 'hardware', 'stability'):
        if getattr(args, flag):
            command.append('--' + flag.replace('_', '-'))
    if args.steps is not None:
        command += ['--steps', str(args.steps)]
    subprocess.run(command, cwd=ROOT, check=True)
    confidence_report(args.output_dir, args.start_seed, args.trials)


if __name__ == '__main__':
    main()
