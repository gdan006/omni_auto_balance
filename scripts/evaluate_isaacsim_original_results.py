"""Launch unmodified eval_agent.py with its original evaluation loop and headless recorder."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/holosoma'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('omni', 'current_pipeline', 'both'), nargs='?', default='both')
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--start-seed', type=int, default=1)
    parser.add_argument('--steps', type=int, help='Default: one full motion duration at saved control rate')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_isaacsim_original')
    args = parser.parse_args()
    if args.trials < 1 or (args.steps is not None and args.steps < 1):
        parser.error('Trial and step counts must be positive')
    args.output_dir = args.output_dir.resolve()
    methods = ('omni', 'current_pipeline') if args.variant == 'both' else (args.variant,)
    seeds = list(range(args.start_seed, args.start_seed + args.trials))
    for method in methods:
        folder = args.output_dir / method
        folder.mkdir(parents=True, exist_ok=True)
        if not args.aggregate_only:
            import numpy as np
            from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config

            checkpoint = ROOT / f'src/holosoma/holosoma/{method}/model_16000.pt'
            saved, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
            eval_cfg = saved.get_eval_config()
            if eval_cfg.simulator.config.name != 'isaacsim' or eval_cfg.training.num_envs != 1:
                raise ValueError('Expected original saved IsaacSim evaluation settings with one environment')
            reference = ROOT / 'converted_results/dance1_subject1_3945' / ('omni_original' if method == 'omni' else method)
            dt = eval_cfg.simulator.config.sim.control_decimation_steps / eval_cfg.simulator.config.sim.fps
            with np.load(reference / 'dance1_subject1.npz', allow_pickle=False) as data:
                count = args.steps or max(1, round((len(data['joint_pos']) - 1) / float(data['fps'].item()) / dt))
            manifest = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            original_entrypoint='src/holosoma/holosoma/eval_agent.py', steps=count, seeds=seeds,
                            original_eval_episode_limit_s=eval_cfg.simulator.config.sim.max_episode_length_s,
                            changes='CLI headless, finite number of evaluation steps, seed, local motion path, read-only results callback. No ONNX inference, no physics/PD/reward/reset/episode-cap changes.')
            (folder / 'campaign.json').write_text(json.dumps(manifest, indent=2))
            for seed in seeds:
                target = folder / f'seed_{seed:02d}'
                target.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(ROOT / 'src/holosoma/holosoma/eval_agent.py'),
                           '--checkpoint', str(checkpoint), '--training.headless', 'True',
                           '--training.max-eval-steps', str(count), '--training.seed', str(seed),
                           '--command.setup-terms.motion-command.params.motion-config.motion-dir', str(reference),
                           '--results.config.enabled', '--results.config.output-dir', str(target)]
                (target / 'command.json').write_text(json.dumps(command, indent=2))
                log = target / 'console.log'
                print(f'{method}: seed={seed}, {count} steps; log={log}', flush=True)
                with log.open('w') as stream:
                    result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'Original evaluator failed; see {log}')
                if not (target / 'summary.json').is_file():
                    raise RuntimeError(f'Original evaluator finished without results; see {log}')
        from holosoma.utils.eval_results_report import report_method

        report_method(folder, seeds)
        print(f'Results and figures: {folder}', flush=True)


if __name__ == '__main__':
    main()
