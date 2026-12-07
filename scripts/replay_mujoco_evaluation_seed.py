"""Replay one recorded evaluation seed using its saved config and checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/holosoma'))


def load_replay(input_dir, variant, seed, output_dir, steps=None):
    from holosoma.agents.callbacks.dance_metrics import DanceMetricsConfig
    from holosoma.agents.callbacks.replay_metrics import ReplayMetricsConfig
    from holosoma.config_types.experiment import ExperimentConfig

    folder = input_dir / 'runs' / f'seed_{seed:02d}' / variant
    report = json.loads((folder / 'summary.json').read_text())
    raw = yaml.safe_load((folder / 'eval_config.yaml').read_text())
    cfg = ExperimentConfig(**raw)
    if cfg.simulator.config.name != 'mujoco' or cfg.training.seed != seed:
        raise ValueError('Saved config does not match requested MuJoCo seed')
    checkpoint = Path(report['checkpoint'])
    manifest = json.loads((input_dir / 'campaign.json').read_text())
    expected_hash = manifest['checkpoint_sha256'][variant]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Checkpoint changed since evaluation; cannot reproduce this trial')
    callbacks = raw['algo']['config']['eval_callbacks']
    if list(callbacks) != ['dance_metrics']:
        raise ValueError('Expected the saved read-only dance_metrics callback')
    parameters = dict(callbacks['dance_metrics']['config'])
    parameters['output_dir'] = str(output_dir)
    object.__setattr__(cfg.algo.config, 'eval_callbacks', {
        'replay_metrics': ReplayMetricsConfig(DanceMetricsConfig(**parameters))})
    object.__setattr__(cfg.training, 'headless', False)
    if steps is not None:
        object.__setattr__(cfg.training, 'max_eval_steps', steps)
    return cfg, checkpoint, folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('omni', 'current_pipeline'), nargs='?', default='current_pipeline')
    parser.add_argument('seed', type=int, nargs='?', default=2)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_mujoco_50runs')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--steps', type=int, help='Optional short replay; default retains recorded evaluation length')
    parser.add_argument('--check-only', action='store_true', help='Validate config/hash without opening or running simulator')
    args = parser.parse_args()
    if args.seed < 0 or (args.steps is not None and args.steps < 1):
        parser.error('Invalid seed or step count')
    output = args.output_dir or ROOT / 'eval_results/mujoco_seed_replays' / f'seed_{args.seed:02d}' / args.variant
    output = output.resolve()
    source = args.input_dir / 'runs' / f'seed_{args.seed:02d}' / args.variant
    if output == source.resolve():
        parser.error('Replay output must not overwrite original evaluation')
    cfg, checkpoint, source = load_replay(args.input_dir.resolve(), args.variant, args.seed, output, args.steps)
    with np.load(source / 'metrics.npz', allow_pickle=False) as data:
        expected = (np.flatnonzero(data['reset']) + 1) * float(cfg.simulator.config.sim.control_decimation_steps / cfg.simulator.config.sim.fps)
    print(f'{args.variant}, seed={args.seed}; recorded reset times: {expected.tolist()} s', flush=True)
    print(f'Using saved eval_config.yaml. Viewer enabled; replay output: {output}', flush=True)
    if args.check_only:
        print('Config and checkpoint hash validated. Simulator not started.')
        return
    from holosoma.eval_agent import run_eval_with_tyro
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config

    output.mkdir(parents=True, exist_ok=True)
    cfg.save_config(str(output / 'replay_config.yaml'))
    saved, wandb_path = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    run_eval_with_tyro(cfg, CheckpointConfig(checkpoint=str(checkpoint)), saved, wandb_path)
    with np.load(output / 'metrics.npz', allow_pickle=False) as data:
        dt = cfg.simulator.config.sim.control_decimation_steps / cfg.simulator.config.sim.fps
        actual = (np.flatnonzero(data['reset']) + 1) * dt
    print(f'Recorded reset times: {expected.tolist()} s; replay reset times: {actual.tolist()} s')


if __name__ == '__main__':
    main()
