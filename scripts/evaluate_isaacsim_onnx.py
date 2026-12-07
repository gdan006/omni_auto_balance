"""Evaluate ONNX actors in saved IsaacSim physics; record reward/episode bars.

Parent launches isolated sequential trials. No training or retargeting is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/holosoma'))
METHODS = ('omni', 'current_pipeline')


def episodes(rewards, resets, timeouts, dt):
    rows, start = [], 0
    for end in np.flatnonzero(resets) + 1:
        end = int(end)
        rows.append(dict(start_step=start, end_step=end, length_s=(end - start) * dt,
                         return_value=float(rewards[start:end].sum()), censored=False,
                         timeout=bool(timeouts[end - 1])))
        start = end
    if start < len(rewards):
        rows.append(dict(start_step=start, end_step=len(rewards), length_s=(len(rewards) - start) * dt,
                         return_value=float(rewards[start:].sum()), censored=True, timeout=False))
    return rows


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def onnx_feed(input_names, actor_obs, time_step):
    names = set(input_names)
    if names == {'actor_obs'}:
        return {'actor_obs': np.asarray(actor_obs, np.float32)}
    if names == {'obs', 'time_step'}:
        return {'obs': np.asarray(actor_obs, np.float32),
                'time_step': np.asarray([[time_step]], np.float32)}
    raise ValueError(f'Unsupported ONNX inputs: {sorted(names)}')


def worker(args):
    import onnxruntime as ort
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.utils.config_registry import parse_config
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

    checkpoint = args.omni_checkpoint if args.worker == 'omni' else args.balance_checkpoint
    saved, wandb_path = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    if saved.simulator.config.name != 'isaacsim':
        raise ValueError('Checkpoint was not trained in IsaacSim; refusing to change its simulator silently')
    reference = ROOT / 'converted_results/dance1_subject1_3945' / (
        'omni_original' if args.worker == 'omni' else 'current_pipeline')
    # Saved training config is the base: retain physics, rewards, PD, noise,
    # randomization and TRAINING episode limit; do not apply get_eval_config's
    # different max-episode-length override.
    cfg = parse_config(ExperimentConfig, default=saved, args=[
        'logger:disabled', '--training.num-envs', '1', '--training.seed', str(args.seed),
        '--training.headless', str(not args.viewer), '--training.export-onnx', 'False',
        '--command.setup-terms.motion-command.params.motion-config.motion-dir', str(reference),
    ])
    folder = args.output_dir / 'runs' / f'seed_{args.seed:02d}' / args.worker
    folder.mkdir(parents=True, exist_ok=True)
    cfg.save_config(str(folder / 'eval_config.yaml'))
    given = args.omni_onnx if args.worker == 'omni' else args.balance_onnx
    onnx_path = given or args.output_dir / 'onnx' / args.worker / 'model_16000.onnx'
    if given and not given.is_file():
        raise FileNotFoundError(f'Explicit ONNX path does not exist: {given}')
    env, device, app = setup_simulation_environment(cfg)
    try:
        import torch
        algo = get_class(cfg.algo._target_)(device=device, env=env, config=cfg.algo.config,
                                          log_dir=str(folder), multi_gpu_cfg=None)
        algo.setup()
        algo.attach_checkpoint_metadata(saved, wandb_path)
        algo.load(str(checkpoint))
        algo._eval_mode()
        env.set_is_evaluating()
        obs = env.reset_all()
        actor_obs = torch.cat([obs[k] for k in algo.actor_obs_keys], dim=1)
        if not onnx_path.is_file():
            from holosoma.utils.inference_helpers import export_policy_as_onnx
            with torch.inference_mode():
                export_policy_as_onnx(algo.actor_onnx_wrapper, str(onnx_path), {'actor_obs': actor_obs})
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        input_names = [i.name for i in session.get_inputs()]
        outputs = [o.name for o in session.get_outputs()]
        action_output = 'action' if 'action' in outputs else 'actions' if 'actions' in outputs else None
        if action_output is None:
            raise ValueError('Expected ONNX action or actions output')
        def infer(tensor):
            motion = env.command_manager.get_state('motion_command')
            feed = onnx_feed(input_names, tensor.detach().cpu().numpy(), int(motion.time_steps[0]))
            value = session.run([action_output], feed)[0]
            if value.shape != (1, algo.num_act) or not np.isfinite(value).all():
                raise ValueError(f'Invalid ONNX action shape/values: {value.shape}')
            return value
        with torch.inference_mode():
            expected = algo.actor_onnx_wrapper(actor_obs).cpu().numpy()
        actual = infer(actor_obs)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4,
                                   err_msg='ONNX does not match checkpoint actor/normalization')
        parity_error = float(np.max(np.abs(actual - expected)))
        dt = float(env.dt)
        rewards, dones, timeouts = [], [], []
        with torch.inference_mode():
            for step in range(args.steps):
                actor_obs = torch.cat([obs[k] for k in algo.actor_obs_keys], dim=1)
                action = torch.from_numpy(infer(actor_obs)).to(device)
                obs, reward, done, _ = env.step({'actions': action})
                rewards.append(float(reward[0]))
                dones.append(bool(done[0]))
                timeouts.append(bool(env.time_out_buf[0]))
                if (step + 1) % 500 == 0:
                    print(f'{args.worker} seed={args.seed}: {step + 1}/{args.steps}', flush=True)
        rewards, dones, timeouts = np.asarray(rewards), np.asarray(dones), np.asarray(timeouts)
        if not np.isfinite(rewards).all():
            raise ValueError('Nonfinite rewards')
        np.savez_compressed(folder / 'metrics.npz', reward=rewards, reset=dones, timeout=timeouts, dt=dt)
        eps = episodes(rewards, dones, timeouts, dt)
        write_csv(folder / 'episodes.csv', eps)
        complete = [e for e in eps if not e['censored']]
        report = dict(variant=args.worker, seed=args.seed, steps=args.steps, duration_s=args.steps * dt,
                      mean_reward_per_step=float(rewards.mean()), total_reward=float(rewards.sum()),
                      completed_episodes=len(complete),
                      mean_completed_episode_return=float(np.mean([e['return_value'] for e in complete])) if complete else None,
                      mean_completed_episode_length_s=float(np.mean([e['length_s'] for e in complete])) if complete else None,
                      first_episode_length_capped_s=eps[0]['length_s'], first_episode_censored=eps[0]['censored'],
                      checkpoint=str(checkpoint.resolve()), onnx=str(onnx_path.resolve()),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      onnx_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                      onnx_initial_action_max_error=parity_error, simulator=cfg.simulator.config.name,
                      training_episode_limit_s=saved.simulator.config.sim.max_episode_length_s,
                      reward_config=saved.to_serializable_dict()['reward'],
                      protocol='Saved training physics/reward/noise/episode limit; 1 env; deterministic ONNX actor; evaluation resets start at motion beginning')
        (folder / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        if app:
            close_simulation_app(app)


def aggregate(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows, all_eps, reports = [], [], []
    keys = ('mean_reward_per_step', 'mean_completed_episode_return', 'mean_completed_episode_length_s')
    for seed in range(args.start_seed, args.start_seed + args.trials):
        for method in METHODS:
            folder = args.output_dir / 'runs' / f'seed_{seed:02d}' / method
            report = json.loads((folder / 'summary.json').read_text())
            reports.append(report)
            rows.append({k: report[k] for k in ('variant', 'seed', *keys, 'total_reward', 'completed_episodes',
                                               'first_episode_length_capped_s', 'first_episode_censored')})
            with (folder / 'episodes.csv').open() as stream:
                all_eps.extend(dict(variant=method, seed=seed, **r) for r in csv.DictReader(stream))
    if any(r['reward_config'] != reports[0]['reward_config'] for r in reports):
        raise ValueError('Different reward definitions across runs; refusing raw reward comparison')
    if len({(r['steps'], r['duration_s'], r['training_episode_limit_s']) for r in reports}) != 1:
        raise ValueError('Different evaluation horizons or episode limits')
    write_csv(args.output_dir / 'trials.csv', rows)
    write_csv(args.output_dir / 'episodes.csv', all_eps)
    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
    for ax, key, title in zip(axes, keys, ('Reward / control step', 'Mean ended-episode return', 'Mean ended-episode duration (s)')):
        for i, (method, color) in enumerate(zip(METHODS, ('#e58b24', '#187fb8'))):
            values = [r[key] for r in rows if r['variant'] == method and r[key] is not None]
            st = dict(n=len(values), mean=float(np.mean(values)) if values else None,
                      sd=float(np.std(values, ddof=1)) if len(values) > 1 else (0. if values else None))
            summary.setdefault(method, {})[key] = st
            if values:
                ax.bar(i, st['mean'], yerr=st['sd'], color=color, alpha=.4, capsize=4)
                ax.scatter(i + np.linspace(-.10, .10, len(values)), values, color=color)
            else:
                ax.text(i, .5, 'No ended episodes', rotation=90, ha='center', transform=ax.get_xaxis_transform())
        ax.set_xticks([0, 1], ['Omni', 'Omni + balance'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
    fig.suptitle(f'IsaacSim / ONNX — {args.trials} seeds per method; mean ± SD; points = runs')
    for suffix in ('png', 'pdf'):
        fig.savefig(args.output_dir / f'reward_episode_bars.{suffix}', dpi=180)
    plt.close(fig)
    (args.output_dir / 'summary.json').write_text(json.dumps(dict(policies=summary,
        note='End-episode metrics exclude censored tails; means/SD across runs, not pooled episodes. This retains training episode cap, so episode duration does not measure full-clip completion. Evaluation starts at frame zero rather than training adaptive sampling.'
    ), indent=2, allow_nan=False))
    print(f'Plots and CSV: {args.output_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--start-seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=5000, help='Control steps/run; 5000 = 100 s at 50 Hz')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--worker', choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument('--omni-checkpoint', type=Path, default=ROOT / 'src/holosoma/holosoma/omni/model_16000.pt')
    parser.add_argument('--balance-checkpoint', type=Path, default=ROOT / 'src/holosoma/holosoma/current_pipeline/model_16000.pt')
    parser.add_argument('--omni-onnx', type=Path)
    parser.add_argument('--balance-onnx', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_isaacsim_onnx_5runs')
    args = parser.parse_args()
    if args.steps < 1 or args.trials < 1:
        parser.error('--steps and --trials must be positive')
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
        return
    if not args.aggregate_only:
        for seed in range(args.start_seed, args.start_seed + args.trials):
            for method in METHODS:
                log = args.output_dir / f'{method}_seed_{seed:02d}.log'
                command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker', method, '--seed', str(seed)]
                print(f'Evaluating {method}, seed={seed}; log: {log}', flush=True)
                with log.open('w') as stream:
                    result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'Evaluation failed; see {log}')
    aggregate(args)


if __name__ == '__main__':
    main()
