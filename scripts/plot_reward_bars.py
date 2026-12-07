"""Compare saved MuJoCo evaluation rewards; no policy or simulator execution."""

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


def read_trial(folder):
    report = json.loads((folder / 'summary.json').read_text())
    with np.load(folder / 'metrics.npz', allow_pickle=False) as data:
        reward = np.asarray(data['reward'], dtype=float)
    if reward.ndim != 1 or not len(reward) or not np.isfinite(reward).all():
        raise ValueError(f'Invalid rewards: {folder}')
    return dict(steps=len(reward), duration_s=len(reward) * float(report['dt']),
                mean_reward_per_step=float(reward.mean()), total_reward=float(reward.sum())), report['reward_config']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_balance_5runs')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    seeds = sorted((args.input_dir / 'runs').glob('seed_*'))
    if not seeds:
        parser.error(f'No saved runs in {args.input_dir / "runs"}')
    rows, configs = [], []
    for seed in seeds:
        for method in METHODS:
            folder = seed / method
            if not (folder / 'metrics.npz').is_file() or not (folder / 'summary.json').is_file():
                parser.error(f'Missing metrics.npz or summary.json: {folder}')
            row, config = read_trial(folder)
            rows.append(dict(seed=seed.name, variant=method, **row))
            configs.append(config)
    if not all(c == configs[0] for c in configs):
        parser.error('Reward configurations differ; raw rewards are not directly comparable.')
    if len({(r['steps'], round(r['duration_s'], 8)) for r in rows}) != 1:
        parser.error('Runs have different step counts/durations; use a campaign with a shared evaluation horizon.')
    output = args.output_dir or args.input_dir / 'reward_bars'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'reward_trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for key in ('mean_reward_per_step', 'total_reward'):
            values = np.array([r[key] for r in rows if r['variant'] == method])
            summary[method][key] = dict(n=len(values), mean=float(values.mean()),
                                        sd=float(values.std(ddof=1)) if len(values) > 1 else 0.)
    (output / 'reward_summary.json').write_text(json.dumps(dict(
        policies=summary, same_reward_config=True, runs_per_method=len(seeds),
        duration_s=rows[0]['duration_s'], steps=rows[0]['steps'],
        note='Actual returned evaluation reward; sums include all episodes after resets. Each policy tracks its own reference. Error bars are SD across evaluation seeds, not confidence intervals.'
    ), indent=2, allow_nan=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, key, title in zip(axes, ('mean_reward_per_step', 'total_reward'),
                               ('Mean reward / control step', 'Total reward across evaluation')):
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            values = np.array([r[key] for r in rows if r['variant'] == method])
            stat = summary[method][key]
            ax.bar(i, stat['mean'], yerr=stat['sd'], capsize=5, color=color, alpha=.4)
            ax.scatter(i + np.linspace(-.12, .12, len(values)), values, color=color, s=30)
        ax.set_xticks([0, 1], LABELS)
        ax.set(title=title, ylabel='Reward')
        ax.axhline(0, color='black', linewidth=.6)
        ax.grid(axis='y', alpha=.25)
    fig.suptitle(f'{len(seeds)} runs per method — mean ± SD; points = runs; higher is better')
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'reward_bar_comparison.{suffix}', dpi=180)
    plt.close(fig)
    print(f'Read {len(rows)} saved runs. Results: {output.resolve()}')


if __name__ == '__main__':
    main()
