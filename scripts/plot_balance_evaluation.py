"""Aggregate recorded balance trials. This module does not run a policy."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

METHODS = ('omni', 'current_pipeline')
COLORS = {'omni': '#e58b24', 'current_pipeline': '#187fb8'}


def statistics(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=float(x.mean()) if len(x) else None,
                std=float(x.std(ddof=1)) if len(x) > 1 else (0. if len(x) else None))


def first_episode_frame_map(frames, reset, values, total):
    """One observation per reference frame in the first episode; no extrapolation."""
    output = np.full(total, np.nan)
    stops = np.flatnonzero(reset)
    stop = int(stops[0] + 1) if len(stops) else len(frames)
    for i in range(stop):
        f = int(frames[i])
        if not 0 <= f < total:
            raise ValueError('Reference frame out of range')
        if not np.isfinite(output[f]) and np.isfinite(values[i]):
            output[f] = values[i]
    return output


def nan_mean_sd(values):
    n = np.isfinite(values).sum(axis=0)
    mean = np.full(values.shape[1], np.nan)
    np.divide(np.nansum(values, axis=0), n, out=mean, where=n > 0)
    sd = np.zeros_like(mean)
    np.divide(np.nansum((values - mean) ** 2, axis=0), n - 1, out=sd, where=n > 1)
    sd = np.sqrt(sd)
    sd[n == 0] = np.nan
    return mean, sd, n


def aggregate_balance(output, seeds, hardware=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output, seeds = Path(output), list(seeds)
    all_rows, phase_data, phase_rows, report_config = [], {}, [], {}
    frame_total = None
    labels = [
        ('horizon_completion_fraction', 'First episode reaches evaluation horizon (0/1)'),
        ('first_episode_s', 'First episode duration, capped (s)'),
        ('unplanned_touchdown_candidates_per_min', 'Unplanned touchdown candidates / min'),
        ('stance_contact_slip_mean_m_s', 'Stance contact-point slip mean (m/s)'),
        ('stance_contact_slip_p95_m_s', 'Stance contact-point slip P95 (m/s)'),
        ('com_outside_support_fraction', 'CoM outside actual support: supported-time fraction'),
        ('com_outside_distance_p95_m', 'CoM outside support distance P95 (m)'),
        ('no_foot_support_fraction', 'No-foot-support time fraction'),
        ('aligned_body_error_m', 'Aligned body MPJPE (m)'),
        ('root_xy_error_mean_m', 'Root XY error (m)'),
        ('degenerate_support_fraction', 'Point/line support: supported-time fraction'),
        ('mean_reward', 'Mean reward / control step'),
    ]
    smooth_labels = [
        ('jerk_rms_rad_s3', 'Joint jerk RMS (rad/s³)'),
        ('jerk_abs_p99_rad_s3', 'Joint |jerk| P99 (rad/s³)'),
        ('torque_rate_rms_Nm_s', 'Torque rate RMS (Nm/s)'),
        ('torque_rate_abs_p99_Nm_s', '|Torque rate| P99 (Nm/s)'),
        ('absolute_mechanical_power_mean_W', 'Absolute mechanical power (W)'),
        ('torque_near_limit_fraction', 'Near-limit torque sample-joint fraction'),
    ]
    phase_keys = ['aligned_body_error_m', 'root_xy_error_m', 'com_outside_distance_m',
                  'stance_slip_m_s'] + (['jerk_rms_rad_s3', 'torque_rate_rms_Nm_s', 'power_W', 'pd_target_rate_rad_s']
                                        if hardware else [])
    for method in METHODS:
        method_phase = {key: [] for key in phase_keys}
        for seed in seeds:
            folder = output / 'runs' / f'seed_{seed:02d}' / method
            report = json.loads((folder / 'summary.json').read_text())
            support = json.loads((folder / 'stability_summary.json').read_text())
            report_config[f'{method}/{seed}'] = dict(config=support['config'],
                                                    reference_contacts_source=support['reference_contacts_source'])
            with np.load(folder / 'metrics.npz', allow_pickle=False) as data:
                metrics = {k: data[k].copy() for k in data.files}
            with np.load(folder / 'stability_raw.npz', allow_pickle=False) as data:
                raw = {k: data[k].copy() for k in data.files}
            total = report['reference_frames']
            if frame_total is not None and frame_total != total:
                raise ValueError('References must share the same frame grid for matched-frame analysis')
            frame_total = total
            resets = np.flatnonzero(metrics['reset'])
            first_s = (int(resets[0]) + 1 if len(resets) else len(metrics['reset'])) * report['dt']
            row = dict(variant=method, seed=seed, horizon_completion_fraction=int(not len(resets)),
                       first_episode_s=first_s, aligned_body_error_m=float(np.mean(metrics['aligned_body_error_m'])),
                       mean_reward=float(np.mean(metrics['reward'])), **support['overall'])
            series = dict(aligned_body_error_m=metrics['aligned_body_error_m'], root_xy_error_m=metrics['root_xy_error_m'],
                          com_outside_distance_m=np.maximum(-raw['com_margin_m'], 0))
            slip = raw['contact_slip_speed_m_s']
            valid = np.isfinite(slip).sum(axis=1)
            series['stance_slip_m_s'] = np.divide(np.nansum(slip, axis=1), valid,
                                                 out=np.full(len(slip), np.nan), where=valid > 0)
            if hardware:
                hw_report = json.loads((folder / 'hardware_summary.json').read_text())
                row.update(hw_report['overall'])
                with np.load(folder / 'hardware_series.npz', allow_pickle=False) as hw:
                    n = len(metrics['reset'])
                    for key in ('jerk', 'torque_rate'):
                        values = hw[key].reshape(n, -1)
                        counts = np.isfinite(values).sum(axis=1)
                        square = np.divide(np.nansum(values ** 2, axis=1), counts,
                                           out=np.full(n, np.nan), where=counts > 0)
                        series[f'{key}_rms_' + ('rad_s3' if key == 'jerk' else 'Nm_s')] = np.sqrt(square)
                    series['power_W'] = hw['absolute_mechanical_power_W'].reshape(n, -1).mean(axis=1)
                    target = hw['pd_target_rate']
                    count = np.isfinite(target).sum(axis=1)
                    series['pd_target_rate_rad_s'] = np.sqrt(np.divide(
                        np.nansum(target ** 2, axis=1), count, out=np.full(n, np.nan), where=count > 0))
            all_rows.append(row)
            for key in phase_keys:
                method_phase[key].append(first_episode_frame_map(metrics['reference_frame'], metrics['reset'], series[key], total))
        phase_data[method] = {k: np.asarray(v) for k, v in method_phase.items()}
    with (output / 'balance_trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    keys = [key for key in all_rows[0] if key not in ('variant', 'seed')]
    summary = {m: {k: statistics([r[k] for r in all_rows if r['variant'] == m]) for k in keys} for m in METHODS}
    paired = {k: statistics([(b[k] - a[k]) if a[k] is not None and b[k] is not None else None
                            for a, b in zip([r for r in all_rows if r['variant'] == 'omni'],
                                            [r for r in all_rows if r['variant'] == 'current_pipeline'])]) for k in keys}
    (output / 'balance_summary.json').write_text(json.dumps(dict(
        trials_per_method=len(seeds), policies=summary, paired_difference_current_minus_omni=paired,
        settings=report_config, note='Five evaluation seeds are not independent training replicates. Completion is at requested horizon; see campaign.json for full clip vs truncated run. Recovery labels are touchdown candidates, not proven forced recovery. CoM containment is diagnostic.'
    ), indent=2, allow_nan=False))

    def save(fig, name):
        for suffix in ('png', 'pdf'):
            fig.savefig(output / f'{name}.{suffix}', dpi=180)
        plt.close(fig)

    def bars(panels, name, title, columns=3):
        fig, axes = plt.subplots((len(panels) + columns - 1) // columns, columns,
                                 figsize=(5 * columns, 3.4 * ((len(panels) + columns - 1) // columns)),
                                 squeeze=False, layout='constrained')
        for ax, (key, label) in zip(axes.flat, panels):
            for i, method in enumerate(METHODS):
                values = [r[key] for r in all_rows if r['variant'] == method and r[key] is not None]
                if values:
                    st = statistics(values)
                    ax.bar(i, st['mean'], yerr=st['std'], capsize=4, color=COLORS[method], alpha=.35)
                    ax.scatter(i + np.linspace(-.12, .12, len(values)), values, s=22, color=COLORS[method])
            ax.set_xticks([0, 1], ['Omni', 'Omni + balance'])
            ax.set(ylabel=label, ylim=(0, None))
            ax.grid(axis='y', alpha=.25)
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(title)
        save(fig, name)
    bars(labels, 'balance_comparison', 'Whole evaluation — mean ± SD; points = runs')
    if hardware:
        bars(smooth_labels, 'smoothness_load_comparison', 'Simulation smoothness and actuator load — mean ± SD')

    # Paired mask per seed and metric; absent phases remain absent in BOTH methods.
    fig, axes = plt.subplots(len(phase_keys) + 1, 1, figsize=(13, 2.5 * (len(phase_keys) + 1)),
                             sharex=True, squeeze=False, layout='constrained')
    paired_phase_summary = {}
    for ax, key in zip(axes[:, 0], phase_keys):
        a, b = (phase_data[m][key] for m in METHODS)
        mask = np.isfinite(a) & np.isfinite(b)
        pair_stats = []
        for i, seed in enumerate(seeds):
            for method in METHODS:
                values = phase_data[method][key][i, mask[i]]
                value = (float(np.sqrt(np.mean(values ** 2))) if 'rms' in key or 'target_rate' in key
                         else float(np.mean(values))) if len(values) else None
                phase_rows.append(dict(metric=key, seed=seed, variant=method, paired_frames=int(mask[i].sum()), value=value))
            pair_stats.append(phase_rows[-1]['value'] - phase_rows[-2]['value'] if mask[i].any() else None)
        paired_phase_summary[key] = statistics(pair_stats)
        for method in METHODS:
            values = np.where(mask, phase_data[method][key], np.nan)
            mean, sd, n = nan_mean_sd(values)
            ax.plot(np.arange(frame_total), mean, color=COLORS[method], label=method, linewidth=.9)
            ax.fill_between(np.arange(frame_total), mean - sd, mean + sd, color=COLORS[method], alpha=.18)
        ax.set_ylabel(key.replace('_', ' '), fontsize=9)
        ax.grid(alpha=.2)
        ax.legend()
    count = (np.isfinite(phase_data['omni']['aligned_body_error_m'])
             & np.isfinite(phase_data['current_pipeline']['aligned_body_error_m'])).sum(axis=0)
    axes[-1, 0].step(np.arange(frame_total), count, where='mid', color='black')
    axes[-1, 0].set(xlabel='Reference frame (first episode only)', ylabel='Paired runs available', ylim=(-.1, len(seeds) + .2))
    fig.suptitle('Matched reference frames — mean ± SD across paired seeds; gaps = no paired observations')
    save(fig, 'matched_reference_comparison')
    with (output / 'matched_reference_trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phase_rows[0]))
        writer.writeheader()
        writer.writerows(phase_rows)
    (output / 'matched_reference_summary.json').write_text(json.dumps(dict(
        difference_current_minus_omni=paired_phase_summary,
        note='First visit per frame in first episode. Per-seed intersection only; missing phases never extrapolated. Support/slip panels additionally exclude no-support samples. Jerk and torque-rate values are RMS; others means.'
    ), indent=2, allow_nan=False))
    np.savez_compressed(output / 'matched_reference_series.npz', **{
        f'{m}__{k}': value for m in METHODS for k, value in phase_data[m].items()})
    print(f'Balance plots and CSV written: {output}', flush=True)
