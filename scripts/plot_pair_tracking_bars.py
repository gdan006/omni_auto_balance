"""Plot seed-level tracking errors against each policy's own motion reference."""
import argparse
import os
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    'joint_rmse_rad': 'Joint RMSE (rad)',
    'aligned_body_mpjpe_m': 'Aligned body MPJPE (m)',
    'world_body_mpjpe_m': 'World body MPJPE (m)',
    'world_ankle_error_m': 'World ankle error (m)',
    'max_ankle_z_error_m': 'Mean of maximum ankle Z error (m)',
    'max_wrist_z_error_m': 'Mean of maximum wrist Z error (m)',
}


def plot_tracking(folder):
    records = []
    seed_sets = []
    for method in ('omni', 'current_pipeline'):
        files = sorted((folder / method).glob('seed_*/tracking.npz'))
        seed_sets.append({p.parent.name for p in files})
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                dt = float(data['dt'])
                resets = np.flatnonzero(data['reset'])
                # Include only the first episode, capped at five seconds.
                stop = min(len(data['reset']), round(5. / dt),
                           int(resets[0]) + 1 if len(resets) else len(data['reset']))
                for window, end in [('full_run', len(data['reset'])), ('initial_episode_5s', stop)]:
                    record = dict(method=method, seed=int(path.parent.name.split('_')[-1]),
                                  window=window, samples=end, duration_s=end * dt)
                    record.update({key: float(np.mean(data[key][:end])) for key in METRICS})
                    records.append(record)
    if not seed_sets[0] or seed_sets[0] != seed_sets[1]:
        raise ValueError('Both methods need tracking.npz for the same seeds; rerun evaluation with tracking recording.')
    with (folder / 'tracking_trials.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for window in ('full_run', 'initial_episode_5s'):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
        for ax, (key, label) in zip(axes.flat, METRICS.items()):
            for index, method in enumerate(('omni', 'current_pipeline')):
                values = [r[key] for r in records if r['method'] == method and r['window'] == window]
                color = ('#e58b24', '#187fb8')[index]
                sd = np.std(values, ddof=1) if len(values) > 1 else 0.
                ax.bar(index, np.mean(values), yerr=sd, capsize=4, color=color, alpha=.5)
                ax.scatter(index + np.linspace(-.14, .14, len(values)), values, color=color, s=14)
            ax.set_xticks([0, 1], [os.environ.get('HOLOSOMA_PAIR_OMNI_LABEL','Omni'), os.environ.get('HOLOSOMA_PAIR_BALANCE_LABEL','Omni + balance')])
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=.2)
        title = 'Whole evaluation, including episodes after resets' if window == 'full_run' else 'First episode, capped at 5 s; earlier resets shorten the window'
        fig.suptitle(f'{title}\nOwn reference per policy; mean ± SD across {len(seed_sets[0])} paired seeds; lower is better')
        for extension in ('png', 'pdf'):
            fig.savefig(folder / f'tracking_bars_{window}.{extension}', dpi=180)
        plt.close(fig)
    print('Saved tracking bars and tracking_trials.csv in', folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    plot_tracking(parser.parse_args().input_dir.resolve())
