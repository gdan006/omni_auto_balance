"""Offline reward, tracking and censored episode reports. Does not run a policy."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def episode_rows(rows, dt):
    result, start = [], 0
    reward, reset = rows['reward'], rows['reset']
    for end in np.flatnonzero(reset) + 1:
        end = int(end)
        result.append(dict(start_step=start, end_step=end, duration_s=(end - start) * dt,
                           episode_return=float(reward[start:end].sum()), censored=False,
                           timeout=bool(rows['timeout'][end - 1])))
        start = end
    if start < len(reward):
        end = len(reward)
        result.append(dict(start_step=start, end_step=end, duration_s=(end - start) * dt,
                           episode_return=float(reward[start:end].sum()), censored=True, timeout=False))
    return result


def stats(values):
    x = np.asarray([v for v in values if v is not None], float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=float(x.mean()) if len(x) else None,
                sd=float(x.std(ddof=1)) if len(x) > 1 else (0. if len(x) else None))


def write_csv(path, rows):
    with Path(path).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, folder, name):
    import matplotlib.pyplot as plt
    for suffix in ('png', 'pdf'):
        fig.savefig(Path(folder) / f'{name}.{suffix}', dpi=180)
    plt.close(fig)


def report_run(folder, dt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = Path(folder)
    with np.load(folder / 'metrics.npz', allow_pickle=False) as data:
        rows = {key: data[key].copy() for key in data.files}
    eps = episode_rows(rows, dt)
    ended = [e for e in eps if not e['censored']]
    summary = dict(steps=len(rows['reward']), dt=dt, duration_s=len(rows['reward']) * dt,
                   mean_reward_per_step=float(rows['reward'].mean()), total_reward=float(rows['reward'].sum()),
                   ended_episodes=len(ended), non_timeout_resets=int((rows['reset'] & ~rows['timeout']).sum()),
                   mean_ended_episode_return=stats([e['episode_return'] for e in ended])['mean'],
                   mean_ended_episode_duration_s=stats([e['duration_s'] for e in ended])['mean'],
                   first_episode_duration_capped_s=eps[0]['duration_s'], first_episode_censored=eps[0]['censored'],
                   note='Last unfinished episode is right-censored, excluded from ended-episode means; all rewards retained in whole-run mean/total')
    for key in ('joint_rmse_rad', 'body_error_m', 'aligned_body_error_m', 'foot_error_m'):
        summary[f'mean_{key}'] = float(rows[key].mean())
    write_csv(folder / 'episodes.csv', eps)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    t = rows['time_s'] + dt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    window = min(len(t), max(1, round(1 / dt)))
    axes[0, 0].plot(t, rows['reward'], alpha=.2, linewidth=.6)
    axes[0, 0].plot(t[window - 1:], np.convolve(rows['reward'], np.ones(window) / window, mode='valid'),
                    label='1 s rolling mean')
    axes[0, 0].set(ylabel='Reward / step', xlabel='Simulation time (s)')
    axes[0, 0].legend()
    axes[0, 1].plot(t, np.cumsum(rows['reward']))
    axes[0, 1].set(ylabel='Cumulative reward, including resets', xlabel='Simulation time (s)')
    for ax, key, label in ((axes[1, 0], 'duration_s', 'Episode duration (s)'),
                            (axes[1, 1], 'episode_return', 'Episode return')):
        for i, e in enumerate(eps):
            ax.bar(i + 1, e[key], color='#187fb8', alpha=.3 if e['censored'] else .75)
            if e['censored']:
                ax.scatter(i + 1, e[key], marker='^', color='black', label='Unfinished tail (censored)')
        ax.set(xlabel='Episode index', ylabel=label)
        if any(e['censored'] for e in eps):
            ax.legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle('Original IsaacSim evaluation — recorded results')
    save(fig, folder, 'reward_episodes')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    for ax, key, label in zip(axes.flat,
                             ('joint_rmse_rad', 'body_error_m', 'aligned_body_error_m', 'foot_error_m'),
                             ('Joint RMSE (rad)', 'World body MPJPE (m)', 'Aligned body MPJPE (m)', 'World ankle error (m)')):
        ax.plot(rows['time_s'], rows[key], linewidth=.8)
        ax.set(ylabel=label, xlabel='Simulation time (s)')
        ax.grid(alpha=.2)
    save(fig, folder, 'tracking')
    return summary


def report_method(folder, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = Path(folder)
    records = [dict(seed=seed, **json.loads((folder / f'seed_{seed:02d}' / 'summary.json').read_text())) for seed in seeds]
    write_csv(folder / 'trials.csv', records)
    keys = ('mean_reward_per_step', 'mean_ended_episode_return', 'mean_ended_episode_duration_s',
            'first_episode_duration_capped_s', 'non_timeout_resets', 'mean_aligned_body_error_m')
    summaries = {key: stats([r[key] for r in records]) for key in keys}
    (folder / 'summary.json').write_text(json.dumps(dict(metrics=summaries,
        note='Means and SD across evaluation seeds; missing ended episodes remain missing, not zero. These are repeats of one trained checkpoint.'
    ), indent=2, allow_nan=False))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    labels = ('Reward / control step', 'Mean ended-episode return', 'Mean ended-episode duration (s)',
              'First episode duration, capped (s)', 'Non-timeout resets', 'Aligned body MPJPE (m)')
    for ax, key, label in zip(axes.flat, keys, labels):
        values = [r[key] for r in records if r[key] is not None]
        stat = summaries[key]
        if values:
            ax.bar(0, stat['mean'], yerr=stat['sd'], alpha=.4, color='#187fb8', capsize=4)
            ax.scatter(np.linspace(-.12, .12, len(values)), values, color='#187fb8')
        else:
            ax.text(0, .5, 'No ended episodes', ha='center', transform=ax.get_xaxis_transform())
        ax.set_xticks([0], [folder.name])
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'{folder.name} — {len(records)} runs; mean ± SD; dots = runs')
    save(fig, folder, 'summary_bars')
