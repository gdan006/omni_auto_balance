"""Resume a saved experiment locally, using one motion clip by default.

Run in the simulator environment used by the checkpoint. Extra configuration
arguments are parsed on top of the saved training config (not eval defaults).
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=root / "model_41999.pt")
    motions = parser.add_mutually_exclusive_group()
    motions.add_argument("--motion-file", type=Path)
    motions.add_argument("--motion-dir", type=Path)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=1000, help="Additional PPO training iterations")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print config without starting simulation")
    args, overrides = parser.parse_known_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error("--num-envs and --iterations must be positive")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    motion_dir = args.motion_dir.expanduser().resolve() if args.motion_dir else None
    motion_file = (args.motion_file or root / "converted_results/sub3_largebox_003_mj_w_obj.npz").expanduser().resolve()
    if motion_dir:
        if not motion_dir.is_dir() or not any(motion_dir.glob("*.npz")):
            parser.error(f"No .npz files directly inside {motion_dir}")
    elif not motion_file.is_file():
        parser.error(f"Motion file does not exist: {motion_file}")

    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.config_types.logger import DisabledLoggerConfig
    from holosoma.utils.config_registry import parse_config
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config

    saved, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
    if "ppo" not in saved.algo._target_.lower():
        parser.error("This launcher currently supports PPO checkpoints only")
    terms = dict(saved.command.setup_terms)
    term = terms["motion_command"]
    params = dict(term.params)
    motion = params["motion_config"]
    changes = {"motion_dir": str(motion_dir) if motion_dir else "", "motion_file": "" if motion_dir else str(motion_file)}
    params["motion_config"] = (
        dataclasses.replace(motion, **changes) if dataclasses.is_dataclass(motion) else {**motion, **changes}
    )
    terms["motion_command"] = dataclasses.replace(term, params=params)
    local = dataclasses.replace(
        saved,
        command=dataclasses.replace(saved.command, setup_terms=terms),
        training=dataclasses.replace(
            saved.training, checkpoint=str(checkpoint), num_envs=args.num_envs,
            headless=True, name="local-resume",
        ),
        algo=dataclasses.replace(saved.algo, config=dataclasses.replace(
            saved.algo.config, num_learning_iterations=args.iterations, load_optimizer=True,
        )),
        logger=DisabledLoggerConfig(base_dir=str(root / "logs/local-resume")),
    )
    config = parse_config(ExperimentConfig, default=local, args=overrides)
    if args.dry_run:
        import json

        print(json.dumps(config.to_serializable_dict(), indent=2))
        return
    from holosoma.train_agent import train

    train(config)


if __name__ == "__main__":
    main()
