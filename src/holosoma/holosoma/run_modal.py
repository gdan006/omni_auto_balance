"""Resume full-dataset WBT training on Modal with standard terminations.

Launch with ``modal run --detach src/holosoma/holosoma/run_modal.py``.

By default this resumes ``model_55999.pt`` on every robot-object motion with
the original robot, object, and timeout termination conditions enabled.

Reads GHCR credentials from HOLOSOMA_GHCR_ENV (default:
~/.config/holosoma/ghcr.env). This overrides any workspace `ghcr` secret
for this invocation; it does not overwrite a persistent workspace secret.
If the default local file is absent, the existing named `ghcr` secret is used.
Requires the Modal secret `wandb` and motion files in holosoma-wbt-data.
The current Holosoma source is overlaid on the existing GHCR image at runtime.

"""



import os
from pathlib import Path

import modal


app = modal.App("holosoma-wbt")


def load_registry_secret():
    """Prefer the current local token on each launch, without bundling its file."""
    if modal.is_local():
        override = os.environ.get("HOLOSOMA_GHCR_ENV")
        path = Path(override or "~/.config/holosoma/ghcr.env").expanduser()
        if override and not path.is_file():
            raise FileNotFoundError(f"GHCR credential file not found: {path}")
        if path.is_file():
            from dotenv import dotenv_values

            values = dotenv_values(path, interpolate=False)
            keys = ("REGISTRY_USERNAME", "REGISTRY_PASSWORD")
            if any(not isinstance(values.get(key), str) or not values[key].strip() for key in keys):
                raise ValueError("GHCR credential file requires REGISTRY_USERNAME and REGISTRY_PASSWORD")
            return modal.Secret.from_dict({key: values[key] for key in keys})
    return modal.Secret.from_name("ghcr")


registry_secret = load_registry_secret()


# Modal cannot see files on the machine that invokes `modal run` unless they
# are explicitly added to the image (or uploaded to a Volume).  Keep the local
# and container paths separate so the latter can safely be passed to training.
LOCAL_CHECKPOINT = Path("model_48000.pt")
REMOTE_CHECKPOINT = f"/workspace/checkpoints/{LOCAL_CHECKPOINT.name}"


image = (
    modal.Image.from_registry(
        "ghcr.io/gdan006/holosoma-wbt:isaacsim-5.1.0",
        secret=registry_secret,
        add_python="3.11",
    )
    # Keep the heavy Isaac Sim image, but overlay the current Holosoma source so
    # config and multi-motion changes take effect without rebuilding/pushing it.
    .add_local_dir(
        "src/holosoma",
        remote_path="/workspace/holosoma/src/holosoma",
        ignore=[
            "**/__pycache__/**",
            "**/*.pyc",
            # Motion datasets belong in the mounted Modal Volume, not the code overlay.
            "holosoma/OmniRetarget_Dataset/**",
        ],
    )
    .add_local_file(LOCAL_CHECKPOINT, remote_path=REMOTE_CHECKPOINT)
)


motion_volume = modal.Volume.from_name("holosoma-wbt-data")
runs_volume = modal.Volume.from_name("holosoma-wbt-runs", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb")

MOTION_FILE = "/vol/holosoma-wbt-data/motions/walk1_subject_finally_fuckinggay_fuckmit.npz"
MOTION_DIR = "/vol/holosoma-wbt-data/motions/converted_results/robot-object"


@app.function(
    image=image,
    gpu="L40S",  # Isaac Sim requires RT cores; A100 is unsupported.
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 24,
    volumes={"/vol/holosoma-wbt-data": motion_volume, "/vol/holosoma-wbt-runs": runs_volume},
    secrets=[wandb_secret],
)
def train(
    motion_file: str = MOTION_FILE,
    motion_dir: str = MOTION_DIR,
    checkpoint: str = REMOTE_CHECKPOINT,
    experiment: str = "g1-29dof-wbt-w-object",
    num_envs: int = 4096,
    iterations: int = 4000,
    disable_object_termination: bool = False,
    name: str = "resume-55999-full-motions-all-terminations",
):
    import os
    import shlex
    import subprocess
    from pathlib import Path

    print(
        f"Starting Modal training: experiment={experiment}, num_envs={num_envs}, "
        f"iterations={iterations}, motion_dir={motion_dir or '<single file>'}, "
        f"object_termination={'disabled' if disable_object_termination else 'enabled'}",
        flush=True,
    )

    if experiment not in {"g1-29dof-wbt", "g1-29dof-wbt-w-object"}:
        raise ValueError(f"Unsupported experiment: {experiment}")
    if num_envs < 1 or iterations < 1:
        raise ValueError("num_envs and iterations must be positive")
    if disable_object_termination and experiment != "g1-29dof-wbt-w-object":
        raise ValueError("Object termination can only be disabled for g1-29dof-wbt-w-object")
    if checkpoint and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint missing from Modal container: {checkpoint}")
    if motion_dir:
        motion_dirs = [Path(item.strip()) for item in motion_dir.split(",") if item.strip()]
        if not motion_dirs:
            raise ValueError("motion_dir does not contain a directory")
        missing_dirs = [str(path) for path in motion_dirs if not path.is_dir()]
        if missing_dirs:
            raise FileNotFoundError(f"Motion directories missing from Modal container: {missing_dirs}")
        motion_files = [path for directory in motion_dirs for path in sorted(directory.glob("*.npz"))]
        if not motion_files:
            raise FileNotFoundError(f"No .npz files found in: {motion_dir}")

        if experiment == "g1-29dof-wbt-w-object":
            from zipfile import BadZipFile, ZipFile

            object_keys = {
                "object_pos_w",
                "object_quat_w",
                "object_lin_vel_w",
                "object_ang_vel_w",
            }
            invalid_files = []
            for path in motion_files:
                try:
                    # NPZ is a ZIP archive containing one <key>.npy entry per
                    # array. Inspecting its member names avoids importing NumPy
                    # in Modal's lightweight function-runtime Python; training
                    # itself runs later inside the image's hssim conda env.
                    with ZipFile(path) as archive:
                        keys = {
                            Path(member).stem
                            for member in archive.namelist()
                            if member.endswith(".npy")
                        }
                except BadZipFile:
                    invalid_files.append(f"{path}: invalid or corrupt NPZ archive")
                    continue
                missing_keys = sorted(object_keys.difference(keys))
                if missing_keys:
                    if "qpos" in keys:
                        invalid_files.append(
                            f"{path}: raw OmniRetarget qpos format; convert it to Holosoma training format first"
                        )
                    else:
                        invalid_files.append(f"{path}: missing {', '.join(missing_keys)}")
            if invalid_files:
                preview = "\n".join(invalid_files[:10])
                raise ValueError(
                    "Object motions are not ready for Holosoma training.\n"
                    f"{preview}"
                )
        print(f"Training with {len(motion_files)} motion files from {motion_dir}", flush=True)
    elif not Path(motion_file).is_file():
        raise FileNotFoundError(f"Motion file missing from Modal container: {motion_file}")

    args = [
        "python", "-u", "src/holosoma/holosoma/train_agent.py",
        f"exp:{experiment}",
        "logger:wandb",
        "--training.headless", "True",
        "--training.num-envs", str(num_envs),
        "--training.project", "holosoma-wbt",
        "--training.name", name,
        "--training.seed", "1",
        "--algo.config.num-learning-iterations", str(iterations),
        "--logger.base-dir", "/vol/holosoma-wbt-runs",
        "--logger.video.enabled", "False",
    ]
    if checkpoint:
        args.extend(
            [
                "--training.checkpoint", checkpoint,
                "--algo.config.load-optimizer", "True",
            ]
        )
    if checkpoint and experiment == "g1-29dof-wbt-w-object":
        args.extend(
            [
                "--reward.terms.object-global-ref-position-error-exp.weight",
                "3.0",
                "--reward.terms.object-global-ref-position-error-exp.params.sigma",
                "0.5",
                "--reward.terms.object-global-ref-orientation-error-exp.weight",
                "1.0",
                "--reward.terms.object-global-ref-orientation-error-exp.params.sigma",
                "0.6",
            ]
        )
    motion_option = "motion-dir" if motion_dir else "motion-file"
    motion_value = motion_dir if motion_dir else motion_file
    args.extend(
        [f"--command.setup-terms.motion-command.params.motion-config.{motion_option}", motion_value]
    )
    if disable_object_termination:
        # BadTrackingZOnly ORs robot and object failures together.  Infinite
        # object thresholds disable only those two object comparisons; robot
        # position/orientation/body tracking thresholds remain unchanged.
        args.extend(
            [
                "--termination.terms.bad-tracking.params.bad-object-pos-threshold", "inf",
                "--termination.terms.bad-tracking.params.bad-object-ori-threshold", "inf",
            ]
        )
    # Stop immediately if environment setup fails; quote every CLI argument.
    command = "set -e; source scripts/source_isaacsim_setup.sh; exec " + shlex.join(args)
    print(f"Launching training command: {shlex.join(args)}", flush=True)
    try:
        subprocess.run(
            ["bash", "-c", command],
            cwd="/workspace/holosoma",
            env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "1"},
            check=True,
        )
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main(
    motion_file: str = MOTION_FILE,
    motion_dir: str = MOTION_DIR,
    checkpoint: str = REMOTE_CHECKPOINT,
    experiment: str = "g1-29dof-wbt-w-object",
    num_envs: int = 4096,
    iterations: int = 8000,
    disable_object_termination: bool = False,
    name: str = "resume-55999-full-motions-all-terminations",
):
    # Spawn a durable call so Ctrl+C cannot cancel training together with the
    # synchronous `remote()` input. `--detach` keeps this ephemeral app alive
    # after the local client exits.
    call = train.spawn(
        motion_file=motion_file,
        motion_dir=motion_dir,
        checkpoint=checkpoint,
        experiment=experiment,
        num_envs=num_envs,
        iterations=iterations,
        disable_object_termination=disable_object_termination,
        name=name,
    )
    print(f"Training submitted. Function call ID: {call.object_id}", flush=True)
    print("Streaming logs. Press Ctrl+C to detach; the spawned training call will continue.", flush=True)
    try:
        for entry in call.logs.stream():
            print(entry.message, end="", flush=True)
    except KeyboardInterrupt:
        print(
            f"\nDetached from logs. Training is still running (call ID: {call.object_id}).",
            flush=True,
        )
