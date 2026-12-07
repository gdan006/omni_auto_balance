"""Plot full-motion completion from a saved paired MuJoCo campaign; no evaluation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_mujoco_50runs import wilson

ROOT = Path(__file__).resolve().parents[1]


def reset_outcome(reset, dt, cutoff=None):
    indices = np.flatnonzero(reset)
    first = float((int(indices[0]) + 1) * dt) if len(indices) else None
    excluded = cutoff is not None and first is not None and first < cutoff - 1e-9
    return dict(completed=not bool(len(indices)), first_reset_s=first, excluded_before_onset=bool(excluded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_mujoco_50runs')
    parser.add_argument('--exclude-reset-before', type=float,
                        help='Exclude whole trials whose first reset precedes this original-motion time (seconds)')
    args = parser.parse_args()
    if args.exclude_reset_before is not None and (not np.isfinite(args.exclude_reset_before) or args.exclude_reset_before < 0):
        parser.error('Invalid reset cutoff')
    folder = args.input_dir.resolve()
    onset_path = folder / 'onset_analysis.json'
    onset = json.loads(onset_path.read_text()) if onset_path.is_file() else None
    if onset and args.exclude_reset_before is not None:
        parser.error('Use the original frame-zero campaign for this filter; this campaign is already cropped at onset')
    with (folder / 'trials.csv').open() as stream:
        trials = list(csv.DictReader(stream))
    methods = ('omni', 'current_pipeline')
    seeds, records, horizons, decisions = {}, [], [], []
    for method in methods:
        rows = [r for r in trials if r['variant'] == method]
        seeds[method] = [int(r['seed']) for r in rows]
        if not rows or len(set(seeds[method])) != len(rows):
            raise ValueError('Missing runs or duplicate seeds')
        completed = []
        for row in rows:
            p = folder / 'runs' / f'seed_{int(row["seed"]):02d}' / method
            report = json.loads((p / 'summary.json').read_text())
            if not report['full_reference_horizon_requested']:
                raise ValueError('Shortened evaluation cannot be labeled full-motion completion')
            horizons.append(report['duration_s'])
            with np.load(p / 'metrics.npz', allow_pickle=False) as data:
                if len(data['reset']) != report['steps']:
                    raise ValueError('Incomplete recording')
                outcome = reset_outcome(data['reset'], report['dt'], args.exclude_reset_before)
                success = outcome['completed']
            if success != (row['first_episode_censored'].lower() == 'true'):
                raise ValueError('CSV and raw recording disagree')
            decisions.append(dict(variant=method, seed=int(row['seed']), **outcome))
            if not outcome['excluded_before_onset']:
                completed.append(success)
        if not completed:
            raise ValueError(f'No eligible trials remain for {method}; cannot estimate a rate')
        st = wilson(completed)
        records.append(dict(variant=method, total_trials=len(rows), excluded_early_resets=len(rows) - len(completed),
                            completed=int(sum(completed)), trials=len(completed),
                            completion_percent=100 * st['mean'], ci95_low_percent=100 * st['ci95_low'],
                            ci95_high_percent=100 * st['ci95_high']))
    if sorted(seeds[methods[0]]) != sorted(seeds[methods[1]]) or any(t != horizons[0] for t in horizons):
        raise ValueError('Methods must share seeds and evaluation horizon')
    name = 'completion_rate_conditional' if args.exclude_reset_before is not None else 'completion_rate'
    with (folder / f'{name}.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (folder / f'{name}_trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    # Supplement: both methods on the SAME subset of seeds that survived onset.
    eligible = {m: {r['seed'] for r in decisions if r['variant'] == m and not r['excluded_before_onset']} for m in methods}
    common = eligible[methods[0]] & eligible[methods[1]]
    common_rates = []
    if args.exclude_reset_before is not None and common:
        for m in methods:
            values = [r['completed'] for r in decisions if r['variant'] == m and r['seed'] in common]
            common_rates.append(dict(variant=m, completed=sum(values), eligible_trials=len(values), **wilson(values)))
    (folder / f'{name}.json').write_text(json.dumps(dict(
        methods=records, horizon_s=horizons[0],
        definition=('Conditional completion among trials whose first reset was not before onset. Early-reset trials excluded from numerator and denominator; later resets remain failures. No early reset reclassified as success.'
                    if args.exclude_reset_before is not None else
                    'Post-onset suffix without any reset; robot reinitialized at onset, not completion from original frame zero.'
                    if onset else 'Full requested motion duration without any reset; checked against raw metrics.npz.'),
        excluded_reset_before_s=args.exclude_reset_before,
        common_eligible_seeds=sorted(common) if args.exclude_reset_before is not None else None,
        common_eligible_subset=common_rates,
        selection_note='Method-specific filtering changes denominators and can favor different subsets. This conditional metric does not replace end-to-end completion; unfiltered results retained.',
        original_start_time_s=onset['start_time_s'] if onset else 0.,
        intervals='95% Wilson intervals across evaluation trials; one trained checkpoint per method.'
    ), indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    for i, (r, color) in enumerate(zip(records, ('#e58b24', '#187fb8'))):
        ax.bar(i, r['completion_percent'], width=.55, color=color, alpha=.8)
        low, high = r['ci95_low_percent'], r['ci95_high_percent']
        ax.plot([i, i], [low, high], color='black', linewidth=1.3)
        for y in (low, high):
            ax.plot([i - .07, i + .07], [y, y], color='black', linewidth=1.3)
        ax.text(i, min(98, high + 2), f'{r["completion_percent"]:.1f}% ({r["completed"]}/{r["trials"]})',
                ha='center', va='bottom', fontsize=12)
    ax.set_xticks([0, 1], ['Omni', 'Omni + balance'])
    ax.set(ylabel='Completion conditional on surviving onset (%)' if args.exclude_reset_before is not None else
           'Post-onset completion rate (%)' if onset else 'Full-motion completion rate (%)', ylim=(0, 100),
           title=f'MuJoCo — dance1_subject1, selected checkpoints\n{len(seeds[methods[0]])} trials/method; error bars: 95% Wilson CI')
    if onset:
        ax.set_xlabel(f'Reinitialized at original frame {onset["start_frame_50hz"]} ({onset["start_time_s"]:.2f}s)')
    if args.exclude_reset_before is not None:
        ax.set_xlabel(f'Exclude first reset before {args.exclude_reset_before:.2f}s; early exclusions: '
                      f'{records[0]["excluded_early_resets"]} Omni, {records[1]["excluded_early_resets"]} balance', fontsize=9)
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    for suffix in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{suffix}', dpi=200)
    plt.close(fig)
    print(json.dumps(records, indent=2))
    print(f'Saved: {folder / (name + ".pdf")}')
    if common_rates:
        print('Same eligible seed subset:', json.dumps(common_rates))


if __name__ == '__main__':
    main()
