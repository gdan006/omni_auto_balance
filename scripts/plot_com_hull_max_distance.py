"""Read saved evaluations and compare maximum projected-CoM distance outside support.

Does not load policies or run MuJoCo. Uses recorded signed com_margin_m:
positive inside hull, negative outside; absent support is NaN and excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('omni', 'current_pipeline')
LABELS = ('Omni', 'Omni + balance')
COLORS = ('#e58b24', '#187fb8')


def read_peak(path, first_episode_only=False):
    with np.load(path, allow_pickle=False) as data:
        margin = np.asarray(data['com_margin_m'], float)
        frames = data['reference_frame']
        dt = float(data['control_dt'])
        reset = np.asarray(data['reset'], bool)
        dimension = data['support_dimension']
    if margin.ndim != 1 or not len(margin) or any(len(a) != len(margin) for a in (frames, reset, dimension)):
        raise ValueError(f'Invalid recording dimensions: {path}')
    stop = len(margin)
    if first_episode_only and reset.any():
        stop = int(np.flatnonzero(reset)[0]) + 1
    valid = np.flatnonzero(np.isfinite(margin[:stop]))
    row = dict(max_outside_distance_m=None, peak_step=None, peak_time_s=None,
               peak_reference_frame=None, peak_support_dimension=None,
               supported_samples=len(valid), no_support_samples=stop - len(valid),
               observed_duration_s=stop * dt, peak_exists_outside=False)
    if len(valid):
        distance = np.maximum(-margin[valid], 0.)
        i = int(valid[np.argmax(distance)])
        outside = bool(distance.max() > 0)
        row.update(max_outside_distance_m=float(distance.max()), peak_exists_outside=outside)
        if outside:
            row.update(peak_step=i, peak_time_s=i * dt, peak_reference_frame=int(frames[i]),
                       peak_support_dimension=int(dimension[i]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_balance_5runs')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--trials', type=int, help='Require this many paired seeds; default: discover all paired seeds')
    parser.add_argument('--first-episode-only', action='store_true', help='Exclude samples after first reset')
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error('--trials must be positive')
    directories = sorted((args.input_dir / 'runs').glob('seed_*'))
    seeds, incomplete = [], []
    for directory in directories:
        paths = [directory / m / 'stability_raw.npz' for m in METHODS]
        (seeds if all(p.is_file() for p in paths) else incomplete).append(directory)
    if incomplete:
        parser.error('Missing stability_raw.npz for paired runs: ' + ', '.join(str(p) for p in incomplete)
                     + '. Older reward/hardware-only recordings cannot reconstruct CoM/hull.')
    if not seeds or (args.trials is not None and len(seeds) != args.trials):
        parser.error(f'Found {len(seeds)} paired seeds in {args.input_dir}; '
                     f'requested {args.trials if args.trials is not None else "at least 1"}. '
                     'Need stability_raw.npz recorded with --stability for BOTH methods.')
    rows = []
    for directory in seeds:
        for method in METHODS:
            rows.append(dict(seed=directory.name, variant=method,
                             **read_peak(directory / method / 'stability_raw.npz', args.first_episode_only)))
    output = args.output_dir or args.input_dir / ('com_hull_max_first_episode' if args.first_episode_only else 'com_hull_max')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'com_hull_max_trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = {}
    for method in METHODS:
        values = np.array([r['max_outside_distance_m'] for r in rows
                           if r['variant'] == method and r['max_outside_distance_m'] is not None])
        summaries[method] = dict(n=int(len(values)), mean_max_m=float(values.mean()) if len(values) else None,
                                 sd_max_m=float(values.std(ddof=1)) if len(values) > 1 else (0. if len(values) else None),
                                 largest_max_m=float(values.max()) if len(values) else None)
    (output / 'com_hull_max_summary.json').write_text(json.dumps(dict(
        policies=summaries, paired_seeds=len(seeds), total_runs=len(rows),
        first_episode_only=args.first_episode_only,
        definition='Per run: max_t max(0, -com_margin_m[t]); only finite samples with actual foot support. Inside hull gives zero. No-support phases excluded, not assigned zero.',
        note='Hull uses force-bearing contact points, including point/line support. Means/SD are across per-run maxima. Whole-run and first-episode results may observe different motion phases; this is not alone a test of dynamic stability.'
    ), indent=2, allow_nan=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    x = np.arange(len(seeds))
    for j, (method, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
        values = np.array([np.nan if r['max_outside_distance_m'] is None else r['max_outside_distance_m'] * 100
                           for r in rows if r['variant'] == method])
        axes[0].bar(x + (j - .5) * .36, values, .36, label=label, color=color, alpha=.75)
        finite = values[np.isfinite(values)]
        if len(finite):
            axes[1].bar(j, finite.mean(), yerr=finite.std(ddof=1) if len(finite) > 1 else 0,
                        capsize=5, color=color, alpha=.4)
            axes[1].scatter(j + np.linspace(-.10, .10, len(finite)), finite, color=color, s=30)
        else:
            axes[1].text(j, .5, 'No supported samples', ha='center', rotation=90,
                         transform=axes[1].get_xaxis_transform())
    axes[0].set_xticks(x, [p.name.replace('seed_', '') for p in seeds])
    axes[0].set(xlabel='Paired evaluation seed', title='Maximum outside distance per run')
    axes[0].legend()
    axes[1].set_xticks([0, 1], LABELS)
    axes[1].set(title='Mean ± SD of per-run maxima; points = runs')
    for ax in axes:
        ax.set(ylabel='Max projected-CoM distance outside support (cm)', ylim=(0, None))
        ax.grid(axis='y', alpha=.25)
    scope = 'First episode' if args.first_episode_only else 'Whole evaluation, including episodes after resets'
    fig.suptitle(f'{scope} — {len(seeds)} runs/method; no-support samples excluded')
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'com_hull_max_comparison.{suffix}', dpi=180)
    plt.close(fig)
    print(f'Read {len(rows)} runs ({len(seeds)} per method). Results: {output.resolve()}')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
