"""Evaluate only new Omni seeds; compare with saved current-pipeline trials."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import evaluate_dance_trials as trials
from evaluate_mujoco_50runs import confidence_report

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_current(source):
    campaign = json.loads((source / 'campaign.json').read_text())
    if (campaign['trials'] != 50 or campaign['steps'] is not None
            or campaign.get('hardware') or campaign.get('stability')
            or campaign.get('motion_root') or campaign.get('stability_config')):
        raise ValueError('Expected the original full-clip 50-run campaign with default settings')
    seeds = list(range(campaign['start_seed'], campaign['start_seed'] + campaign['trials']))
    signatures, horizons = {}, set()
    for seed in seeds:
        folder = source / 'runs' / f'seed_{seed:02d}' / 'current_pipeline'
        report = json.loads((folder / 'summary.json').read_text())
        if report['seed'] != seed or not report['full_reference_horizon_requested']:
            raise ValueError(f'Incompatible cached seed: {seed}')
        with np.load(folder / 'metrics.npz', allow_pickle=False) as data:
            if len(data['reward']) != report['steps'] or not np.isfinite(data['reward']).all():
                raise ValueError(f'Incomplete cached seed: {seed}')
        horizons.add((report['steps'], report['dt'], report['reference_frames']))
        for name in ('summary.json', 'metrics.npz'):
            signatures[f'{seed}/{name}'] = digest(folder / name)
    if len(horizons) != 1:
        raise ValueError('Cached trials have inconsistent evaluation horizons')
    return campaign, seeds, signatures, list(horizons)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached-current-dir', type=Path,
                        default=ROOT / 'eval_results/dance1_subject1_16000_mujoco_50runs')
    parser.add_argument('--omni-checkpoint', type=Path,
                        default=ROOT / 'src/holosoma/holosoma/omni/model_19999.pt')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'eval_results/dance1_subject1_omni20000_vs_cached_current16000_50runs')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--prepare-only', action='store_true', help='Check inputs without evaluation or writes')
    parser.add_argument('--aggregate-only', action='store_true', help='Only redraw existing results')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    source, output = args.cached_current_dir.resolve(), args.output_dir.resolve()
    checkpoint = args.omni_checkpoint.resolve()
    if source == output:
        parser.error('Output must differ from the original cached campaign')
    campaign, seeds, signatures, horizon = cached_current(source)
    manifest = dict(omni_checkpoint=str(checkpoint), omni_sha256=digest(checkpoint),
                    cached_current_source=str(source), cached_current_files=signatures,
                    current_checkpoint_sha256=campaign['checkpoint_sha256']['current_pipeline'],
                    seeds=seeds, horizon=list(horizon),
                    reference_sha256={method: digest(ROOT / 'converted_results/dance1_subject1_3945'
                                                    / method / 'dance1_subject1.npz')
                                      for method in ('omni_original', 'current_pipeline')},
                    evaluation_mode='Only Omni evaluated; current_pipeline copied from saved paired seeds')
    print(f'Only Omni will run: {len(seeds)} seeds, {seeds[0]}..{seeds[-1]}; '
          f'reusing {len(seeds)} current_pipeline trials from {source}', flush=True)
    if args.prepare_only:
        print(f'Inputs verified. Output: {output}')
        return
    output.mkdir(parents=True, exist_ok=True)
    record = output / 'reuse_campaign.json'
    if record.is_file():
        if json.loads(record.read_text()) != manifest:
            raise ValueError('Inputs changed; use a new output directory')
    elif list((output / 'runs').glob('seed_*/*/summary.json')):
        raise ValueError('Output already has trials without a matching reuse manifest')
    record.write_text(json.dumps(manifest, indent=2))
    for seed in seeds:
        src = source / 'runs' / f'seed_{seed:02d}' / 'current_pipeline'
        dst = output / 'runs' / f'seed_{seed:02d}' / 'current_pipeline'
        dst.mkdir(parents=True, exist_ok=True)
        for name in ('summary.json', 'metrics.npz'):
            if not (dst / name).exists():
                shutil.copy2(src / name, dst / name)
            elif digest(dst / name) != signatures[f'{seed}/{name}']:
                raise ValueError(f'Cached result differs: {dst / name}')
    evaluation = argparse.Namespace(output_dir=output, resume=True, steps=None,
                                    hardware=False, stability=False, stability_config=None, motion_root=None,
                                    omni_checkpoint=checkpoint, trials=len(seeds), start_seed=seeds[0])
    if not args.aggregate_only:
        # No current_pipeline jobs: missing cached inputs fail above.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(trials.trial, 'omni', seed, evaluation) for seed in seeds]
            for i, future in enumerate(as_completed(pending), 1):
                _, seed, report, seconds = future.result()
                if (report['steps'], report['dt'], report['reference_frames']) != horizon:
                    raise ValueError(f'Omni seed {seed}: horizon differs from cached current results')
                print(f'[{i}/{len(seeds)}] Omni seed={seed}, {seconds:.1f}s, '
                      f'reward={report["mean_reward_per_step"]:.5f}, resets={report["resets"]}', flush=True)
    trials.aggregate(evaluation)
    confidence_report(output, seeds[0], len(seeds))
    for script in ('plot_reward_bars.py', 'plot_completion_rate.py'):
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--input-dir', str(output)], check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/plot_completion_rate.py'), '--input-dir', str(output),
                    '--exclude-reset-before', '3.54'], check=True)
    print(f'Results and plots: {output}', flush=True)


if __name__ == '__main__':
    main()
