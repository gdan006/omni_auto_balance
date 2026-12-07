"""Paired evaluations using the new repository's original evaluation session."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get('HOLOSOMA_EVAL_REPO', ROOT / 'new_holosoma/holosoma')).resolve()
sys.path.insert(0, str(REPO / 'src/holosoma'))
from holosoma.agents.callbacks.base_callback import RLEvalCallback

@dataclass(frozen=True)
class RecorderConfig:
    config: str
    _target_: str = 'evaluate_original_repo_pair.RewardRecorder'

class RewardRecorder(RLEvalCallback):
    def on_pre_evaluate_policy(self):
        self.rows = []
        self.env = self.training_loop._unwrap_env()
    def on_pre_eval_env_step(self, state):
        return state
    def on_post_eval_env_step(self, state):
        extras = state.get('extras', {})
        timeout = extras.get('time_outs', getattr(self.env, 'time_out_buf', None))
        self.rows.append((float(state['rewards'][0]), bool(state['dones'][0]),
                          bool(timeout[0]) if timeout is not None else False))
        if len(self.rows) % 500 == 0:
            print(f'Recorded {len(self.rows)} evaluation steps', flush=True)
        return state
    def on_post_evaluate_policy(self):
        if not self.rows:
            raise RuntimeError('Original evaluator produced no recorded steps')
        folder = Path(self.config)
        arr = np.asarray(self.rows)
        dt = float(self.env.dt)
        ends = np.flatnonzero(arr[:, 1]) + 1
        lengths = np.diff(np.r_[0, ends]) * dt
        summary = dict(steps=len(arr), dt=dt, mean_reward=float(arr[:, 0].mean()),
                       first_episode_duration_s=float((ends[0] if len(ends) else len(arr)) * dt),
                       mean_ended_episode_duration_s=float(lengths.mean()) if len(lengths) else None,
                       resets=int(arr[:, 1].sum()), timeouts=int((arr[:, 1].astype(bool) & arr[:, 2].astype(bool)).sum()),
                       non_timeout_resets=int((arr[:, 1].astype(bool) & ~arr[:, 2].astype(bool)).sum()),
                       no_reset_over_horizon=not bool(len(ends)))
        np.savez(folder / 'metrics.npz', reward=arr[:, 0], reset=arr[:, 1].astype(bool), timeout=arr[:, 2].astype(bool), dt=dt)
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2))


def paths(method):
    checkpoint = ROOT / 'src/holosoma/holosoma' / ('omni/model_23999.pt' if method == 'omni' else 'current_pipeline/model_19999 (1).pt')
    motion = ROOT / 'converted_results/dance1_subject1_3945' / ('omni_original' if method == 'omni' else 'current_pipeline') / 'dance1_subject1.npz'
    if method == 'current_pipeline' and not motion.is_file():
        motion = motion.with_name('dance1_subject1currentpipeline.npz')
    return checkpoint, motion


def worker(args):
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma.utils.config_registry import parse_config
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.eval_agent import run_eval_with_tyro
    checkpoint, motion = paths(args.worker)
    saved, wandb_path = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    evaluation = saved.get_eval_config()
    if evaluation.training.num_envs != 1:
        raise ValueError('Original checkpoint eval_overrides must specify one env for this recorder')
    with np.load(motion, allow_pickle=False) as data:
        seconds = (len(data['joint_pos']) - 1) / float(data['fps'].item())
    dt = evaluation.simulator.config.sim.control_decimation_steps / evaluation.simulator.config.sim.fps
    folder = args.output_dir / args.worker / f'seed_{args.seed:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    options = ['--training.headless', 'True', '--training.seed', str(args.seed),
               '--training.max-eval-steps', str(round(seconds / dt)), '--training.export-onnx', 'False',
               '--command.setup-terms.motion-command.params.motion-config.motion-dir', '',
               '--command.setup-terms.motion-command.params.motion-config.motion-file', str(motion)]
    cfg = parse_config(ExperimentConfig, default=evaluation, args=options)
    cfg.save_config(str(folder / 'eval_config.yaml'))
    callbacks = dict(cfg.algo.config.eval_callbacks or {})
    callbacks['paired_reward_recorder'] = RecorderConfig(str(folder))
    object.__setattr__(cfg.algo.config, 'eval_callbacks', callbacks)
    (folder / 'provenance.json').write_text(json.dumps(dict(checkpoint=str(checkpoint), reference=str(motion), seed=args.seed,
        repo=str(REPO), episode_limit_s=cfg.simulator.config.sim.max_episode_length_s,
        entrypoint='holosoma.eval_agent.run_eval_with_tyro', overrides=options,
        note='No simulator, PD, physics, reset, episode-cap, reward, or initial-pose-noise overrides.'), indent=2))
    run_eval_with_tyro(cfg, CheckpointConfig(checkpoint=str(checkpoint)), saved, wandb_path)


def plot(output, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = []
    for method in ('omni', 'current_pipeline'):
        for seed in range(1, trials + 1):
            p = output / method / f'seed_{seed:02d}' / 'summary.json'
            records.append(dict(method=method, seed=seed, **json.loads(p.read_text())))
    with (output / 'trials.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    keys = ['mean_reward', 'mean_ended_episode_duration_s', 'first_episode_duration_s', 'non_timeout_resets']
    labels = ['Mean reward / control step', 'Mean ended episode duration (s)', 'First episode duration, capped (s)', 'Non-timeout resets / run']
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for ax, key, label in zip(axes.flat, keys, labels):
        for i, method in enumerate(('omni', 'current_pipeline')):
            values = [r[key] for r in records if r['method'] == method and r[key] is not None]
            color = ['#e58b24', '#187fb8'][i]
            if values:
                ax.bar(i, np.mean(values), yerr=np.std(values, ddof=1) if len(values)>1 else 0., color=color, alpha=.55, capsize=5)
                ax.scatter(i + np.linspace(-.12, .12, len(values)), values, color=color, s=18)
            else: ax.text(i, .5, 'No ended episodes', ha='center')
        ax.set_xticks([0,1], ['Omni 24k', 'Omni + balance 20k']); ax.set_ylabel(label); ax.grid(axis='y', alpha=.25)
    fig.suptitle(f'Original repo evaluator — {trials} paired seeds/method; mean ± SD')
    for ext in ['png','pdf']: fig.savefig(output / f'comparison.{ext}', dpi=180)
    plt.close(fig)
    rates = [np.mean([r['no_reset_over_horizon'] for r in records if r['method']==m]) for m in ('omni','current_pipeline')]
    fig, ax = plt.subplots(figsize=(6,4), layout='constrained'); ax.bar(['Omni 24k','Omni + balance 20k'], np.array(rates)*100, color=['#e58b24','#187fb8'])
    ax.set(ylabel='Runs without any reset over evaluation horizon (%)', ylim=(0,110), title='Original episode/reset settings retained')
    for i, rate in enumerate(rates):ax.text(i, rate*100+2, f'{round(rate*trials)}/{trials}', ha='center')
    for ext in ['png','pdf']:fig.savefig(output / f'no_reset_rate.{ext}', dpi=180)
    plt.close(fig)
    print('Saved CSV and PNG/PDF plots:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'eval_results/dance1_subject1_original_repo_omni24k_balance20k_10runs')
    parser.add_argument('--worker', choices=['omni','current_pipeline'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args(); args.output_dir = args.output_dir.resolve()
    if args.worker: worker(args); return
    if args.trials < 1: parser.error('--trials must be positive')
    if not args.plot_only:
        from holosoma.utils.eval_utils import CheckpointConfig,load_saved_experiment_config
        for method in ['omni','current_pipeline']:
            checkpoint,motion=paths(method)
            if not motion.is_file():raise FileNotFoundError(motion)
            cfg,_=load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
            print('Migrated checkpoint:', method, cfg.env_class, flush=True)
        if args.check_only:return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for seed in range(1,args.trials+1):
            for method in ['omni','current_pipeline']:
                folder=args.output_dir/method/f'seed_{seed:02d}';folder.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',method,'--seed',str(seed),'--output-dir',str(args.output_dir)]
                print(f'{method}: seed {seed}/{args.trials}; log={folder / "console.log"}',flush=True)
                with (folder/'console.log').open('w') as stream:
                    result=subprocess.run(cmd,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(f'Evaluation failed; see {folder / "console.log"}')
    plot(args.output_dir,args.trials)

if __name__=='__main__':main()
