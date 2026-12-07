"""Hardware-facing simulation metrics. NumPy only; never modifies control signals."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def derivative(values, starts, dt):
    """Backward differences; no stencil may cross an episode boundary."""
    out = np.full(np.shape(values), np.nan, dtype=float)
    valid = ~np.asarray(starts, dtype=bool)[1:]
    out[1:][valid] = np.diff(values, axis=0)[valid] / dt
    return out


def rms(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a))) if len(a) else None


def abs_p99(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    return float(np.percentile(np.abs(a), 99)) if len(a) else None


def write_csv(path, rows):
    with Path(path).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_hardware(raw):
    dt = float(raw['physics_dt'])
    control_dt = float(raw['control_dt'])
    q = np.asarray(raw['q_substep'], dtype=float)
    dq = np.asarray(raw['dq_substep'], dtype=float)
    tau = np.asarray(raw['tau_substep'], dtype=float)
    if q.ndim != 3 or q.shape != dq.shape or q.shape != tau.shape or not len(q):
        raise ValueError('Expected matching nonempty [control steps, substeps, joints] arrays')
    steps, substeps, joints = q.shape
    limits = np.asarray(raw['effort_limits'], dtype=float)
    speeds = np.asarray(raw['velocity_limits'], dtype=float)
    target = np.asarray(raw['target_q'], dtype=float)
    starts_control = np.asarray(raw['episode_start'], dtype=bool)
    if (dt <= 0 or control_dt <= 0 or not np.isclose(dt * substeps, control_dt)
            or limits.shape != (joints,) or speeds.shape != (joints,)
            or target.shape != (steps, joints) or starts_control.shape != (steps,)
            or np.any(limits <= 0) or np.any(speeds <= 0)):
        raise ValueError('Invalid sample rates, joint limits or command dimensions')
    for value in (q, dq, tau, limits, speeds, target):
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite hardware input')
    names = np.asarray(raw['joint_names']).tolist()
    if len(names) != joints or len(set(names)) != joints:
        raise ValueError('Joint names must be unique and match signal width')
    starts = np.zeros(steps * substeps, dtype=bool)
    starts[::substeps] = starts_control
    starts[0] = True
    starts_control = starts_control.copy()
    starts_control[0] = True
    q, dq, tau = [x.reshape(-1, joints) for x in (q, dq, tau)]
    acceleration = derivative(dq, starts, dt)
    jerk = derivative(acceleration, starts, dt)
    torque_rate = derivative(tau, starts, dt)
    target_rate = derivative(target, starts_control, control_dt)
    target_acc = derivative(target_rate, starts_control, control_dt)
    util = np.abs(tau) / limits
    speed_util = np.abs(dq) / speeds
    power = tau * dq
    saturation = util >= .95
    per_joint = []
    for j, name in enumerate(names):
        per_joint.append(dict(
            joint=name, effort_limit_Nm=float(limits[j]), velocity_limit_rad_s=float(speeds[j]),
            acceleration_rms_rad_s2=rms(acceleration[:, j]), jerk_rms_rad_s3=rms(jerk[:, j]),
            torque_rate_rms_Nm_s=rms(torque_rate[:, j]), torque_rms_Nm=rms(tau[:, j]),
            jerk_abs_p99_rad_s3=abs_p99(jerk[:, j]), torque_rate_abs_p99_Nm_s=abs_p99(torque_rate[:, j]),
            torque_peak_abs_Nm=float(np.abs(tau[:, j]).max()), torque_utilization_rms=rms(util[:, j]),
            torque_utilization_peak=float(util[:, j].max()), torque_near_limit_fraction=float(saturation[:, j].mean()),
            velocity_utilization_p95=float(np.percentile(speed_util[:, j], 95)),
            velocity_utilization_peak=float(speed_util[:, j].max()),
            absolute_mechanical_power_mean_W=float(np.abs(power[:, j]).mean()),
            absolute_mechanical_energy_J=float(np.abs(power[:, j]).sum() * dt),
            pd_target_rate_rms_rad_s=rms(target_rate[:, j]), pd_target_acceleration_rms_rad_s2=rms(target_acc[:, j]),
        ))
    overall = dict(
        duration_s=steps * control_dt, physics_samples=len(q), physics_hz=1 / dt, control_hz=1 / control_dt,
        episode_segments=int(starts.sum()),
        acceleration_rms_rad_s2=rms(acceleration), jerk_rms_rad_s3=rms(jerk),
        torque_rate_rms_Nm_s=rms(torque_rate), torque_rms_Nm=rms(tau),
        jerk_abs_p99_rad_s3=abs_p99(jerk), torque_rate_abs_p99_Nm_s=abs_p99(torque_rate),
        torque_utilization_rms=rms(util), torque_near_limit_fraction=float(saturation.mean()),
        absolute_mechanical_power_mean_W=float(np.abs(power).sum(1).mean()),
        absolute_mechanical_energy_J=float(np.abs(power).sum() * dt),
        positive_mechanical_power_mean_W=float(np.maximum(power, 0).sum(1).mean()),
        negative_mechanical_power_magnitude_mean_W=float(np.maximum(-power, 0).sum(1).mean()),
        velocity_utilization_p95=float(np.percentile(speed_util, 95)),
        velocity_utilization_peak=float(speed_util.max()), pd_target_rate_rms_rad_s=rms(target_rate),
        pd_target_acceleration_rms_rad_s2=rms(target_acc),
        worst_joint_torque_near_limit_fraction=max(r['torque_near_limit_fraction'] for r in per_joint),
        worst_joint_jerk_rms_rad_s3=max((r['jerk_rms_rad_s3'] for r in per_joint
                                       if r['jerk_rms_rad_s3'] is not None), default=None),
    )
    series = dict(physics_time_s=np.arange(len(q)) * dt, episode_start=starts,
                  acceleration=acceleration, jerk=jerk, torque_rate=torque_rate,
                  torque_utilization=util, velocity_utilization=speed_util,
                  absolute_mechanical_power_W=np.abs(power).sum(1),
                  control_time_s=np.arange(steps) * control_dt,
                  pd_target_rate=target_rate, pd_target_acceleration=target_acc)
    return overall, per_joint, series


def save_hardware(folder, raw):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'hardware_raw.npz', **raw)
    overall, joints, series = analyze_hardware(raw)
    np.savez_compressed(folder / 'hardware_series.npz', **series)
    write_csv(folder / 'hardware_per_joint.csv', joints)
    def row_rms(matrix):
        count = np.isfinite(matrix).sum(axis=1)
        mean = np.full(len(matrix), np.nan)
        np.divide(np.nansum(matrix ** 2, axis=1), count, out=mean, where=count > 0)
        return np.sqrt(mean)

    signals = dict(
        time_s=series['physics_time_s'], episode_start=series['episode_start'],
        acceleration_rms_rad_s2=row_rms(series['acceleration']), jerk_rms_rad_s3=row_rms(series['jerk']),
        torque_rate_rms_Nm_s=row_rms(series['torque_rate']),
        absolute_mechanical_power_W=series['absolute_mechanical_power_W'],
        torque_near_limit_joint_fraction=(series['torque_utilization'] >= .95).mean(1),
        max_joint_velocity_utilization=series['velocity_utilization'].max(1),
    )
    write_csv(folder / 'hardware_timeseries.csv', [
        {key: (value.item() if np.isfinite(value) else None)
         for key, array in signals.items() for value in (array[i],)}
        for i in range(len(series['physics_time_s']))
    ])
    metadata = dict(
        torque_signal='Post-controller-clipping torque command passed to simulator, not measured motor torque/current',
        torque_limits='Configured environment effort limits, not confirmed continuous/thermal ratings',
        power='Joint mechanical power estimate tau_command * dq at pre-physics substep; not electrical/battery power',
        thermal='Torque RMS is load only; temperature, continuous duty and electrical losses are not inferred',
        derivatives='Unfiltered backward differences; reset-crossing stencils excluded; torque and q/dq physics rate; PD target control rate',
        saturation_threshold_fraction=.95,
    )
    (folder / 'hardware_summary.json').write_text(json.dumps(dict(overall=overall, per_joint=joints,
                                                                 definitions=metadata), indent=2))
    return overall


PANELS = [
    ('acceleration_rms_rad_s2', 'Joint acceleration RMS (rad/s²)'),
    ('jerk_rms_rad_s3', 'Joint jerk RMS (rad/s³)'),
    ('torque_rate_rms_Nm_s', 'Torque rate RMS (Nm/s)'),
    ('torque_utilization_rms', 'Torque utilization RMS (fraction of limit)'),
    ('torque_near_limit_fraction', 'Time-joint fraction near torque limit (≥95%)'),
    ('absolute_mechanical_power_mean_W', 'Total absolute mechanical power (W)'),
    ('velocity_utilization_p95', 'Velocity utilization P95 (fraction of limit)'),
    ('pd_target_rate_rms_rad_s', 'PD target rate RMS (rad/s)'),
]


def plot_hardware_reports(reports, output):
    """reports maps method to a list of per-trial hardware_summary dictionaries."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    methods = list(reports)
    colors = {'omni': '#e58b24', 'current_pipeline': '#187fb8'}
    names = [j['joint'] for j in reports[methods[0]][0]['per_joint']]
    for runs in reports.values():
        for report in runs:
            if [j['joint'] for j in report['per_joint']] != names:
                raise ValueError('Different joint ordering in hardware reports')
    fig, axes = plt.subplots(4, 2, figsize=(13, 13), layout='constrained')
    for ax, (key, label) in zip(axes.flat, PANELS):
        for i, method in enumerate(methods):
            values = [r['overall'][key] for r in reports[method] if r['overall'][key] is not None]
            if not values:
                continue
            ax.bar(i, np.mean(values), yerr=np.std(values, ddof=1) if len(values) > 1 else 0,
                   capsize=4, alpha=.4, color=colors[method])
            ax.scatter(i + np.linspace(-.1, .1, len(values)), values, color=colors[method], s=16)
        ax.set_xticks(range(len(methods)), methods)
        ax.set_ylabel(label)
        ax.set_xlim(-.5, len(methods) - .5)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.25)
    fig.suptitle('Hardware-facing simulation metrics — per-trial mean ± SD; points = trials')
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'hardware_comparison.{suffix}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    for ax, key, label in zip(axes.flat,
                             ['torque_rms_Nm', 'jerk_rms_rad_s3', 'torque_near_limit_fraction', 'velocity_utilization_p95'],
                             ['Torque RMS (Nm)', 'Jerk RMS (rad/s³)', 'Near-limit torque fraction', 'Velocity utilization P95']):
        for i, method in enumerate(methods):
            values = np.array([[j[key] if j[key] is not None else np.nan for j in r['per_joint']]
                               for r in reports[method]], dtype=float)
            mean = np.nanmean(values, axis=0)
            sd = np.nanstd(values, axis=0, ddof=1) if len(values) > 1 else np.zeros(len(names))
            ax.bar(np.arange(len(names)) + (i - (len(methods) - 1) / 2) * .35,
                   mean, width=.35, yerr=sd, color=colors[method], alpha=.7, label=method)
        ax.set_xticks(range(len(names)), [n.replace('_joint', '') for n in names], rotation=90, fontsize=7)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.25)
        ax.legend()
    fig.suptitle('Per-joint hardware metrics — mean ± SD across trials')
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'hardware_per_joint.{suffix}', dpi=180)
    plt.close(fig)
