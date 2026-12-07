"""Resume a trusted checkpoint with its saved training config up to model_29999.pt."""
import argparse
import json
from pathlib import Path


def build_resume(checkpoint, motion, name, log_dir):
    import torch
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config

    contents = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for key in ('actor_optimizer_state_dict', 'critic_optimizer_state_dict',
                'actor_obs_normalizer_state_dict', 'critic_obs_normalizer_state_dict'):
        if key not in contents:
            raise ValueError(f'Missing resume state: {key}')
    step = int(contents['iter'])
    if step not in (23998, 23999):
        raise ValueError(f'Expected a 24k checkpoint, got iter={step}')
    saved, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    original = saved.to_serializable_dict()
    # Work on a separate serialized copy, retaining every unlisted saved value.
    import copy
    values = copy.deepcopy(original)
    values['training'].update(checkpoint=str(checkpoint), name=name, headless=True)
    values['algo']['config'].update(num_learning_iterations=30000 - step, load_optimizer=True)
    values['logger']['base_dir'] = str(log_dir)
    config = values['command']['setup_terms']['motion_command']['params']['motion_config']
    config.update(motion_dir='', motion_file=str(motion))
    resumed = ExperimentConfig(**values)
    actual = resumed.to_serializable_dict()
    allowed = {
        'training.checkpoint', 'training.name', 'training.headless',
        'algo.config.num_learning_iterations', 'algo.config.load_optimizer',
        'logger.base_dir',
        'command.setup_terms.motion_command.params.motion_config.motion_dir',
        'command.setup_terms.motion_command.params.motion_config.motion_file',
    }
    differences = []

    def compare(before, after, prefix=''):
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(before.keys() | after.keys()):
                compare(before.get(key), after.get(key), f'{prefix}.{key}'.strip('.'))
        elif before != after:
            if prefix not in allowed:
                raise ValueError(f'Unexpected training config change: {prefix}')
            differences.append(dict(field=prefix, before=before, after=after))

    compare(original, actual)
    return resumed, original, differences, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--log-dir', type=Path, default=Path('/vol/holosoma-wbt-runs'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.motion.is_file():
        raise FileNotFoundError(args.motion)
    cfg, original, differences, step = build_resume(
        args.checkpoint, args.motion, args.name, args.log_dir)
    print(json.dumps(dict(saved_iter=step, trainer_loops=30000-step,
                          final_checkpoint='model_29999.pt', changes=differences), indent=2), flush=True)
    if args.check_only:
        return
    audit = args.log_dir / 'resume_config_audits' / args.name
    audit.mkdir(parents=True, exist_ok=True)
    (audit / 'saved_config.json').write_text(json.dumps(original, indent=2))
    (audit / 'changes.json').write_text(json.dumps(differences, indent=2))
    cfg.save_config(str(audit / 'resumed_config.yaml'))
    from holosoma.train_agent import train
    train(cfg)


if __name__ == '__main__':
    main()
