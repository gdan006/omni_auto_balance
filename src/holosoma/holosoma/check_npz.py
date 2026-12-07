"""Inspect Holosoma motion ``.npz`` files without starting the simulator.

Examples:
    python src/holosoma/holosoma/check_npz.py
    python src/holosoma/holosoma/check_npz.py path/to/motion.npz
    python src/holosoma/holosoma/check_npz.py path/to/motions
    python src/holosoma/holosoma/check_npz.py path/to/motion.npz --frames
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REQUIRED_KEYS = {
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_names",
    "body_names",
}

# Must match config_values/wbt/g1/command.py. MotionCommand selects these body
# states, in this order, when it builds the WBT tracking targets.
G1_TRACKED_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


def find_npz_files(path: Path) -> list[Path]:
    """Return one input file or all NPZ files below an input directory."""
    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(f"Not an .npz file: {path}")
        return [path]
    if path.is_dir():
        files = sorted(path.rglob("*.npz"))
        if not files:
            raise ValueError(f"No .npz files found in: {path}")
        return files
    raise FileNotFoundError(f"Path does not exist: {path}")


def format_vector(values: np.ndarray, precision: int) -> str:
    """Format a vector without NumPy truncation."""
    return "[" + ", ".join(f"{float(value):.{precision}f}" for value in values) + "]"


def print_training_rows(path: Path, precision: int) -> bool:
    """Print one unlabeled, flattened row per frame as consumed by G1 WBT."""
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = REQUIRED_KEYS - set(data.files)
            if missing:
                raise ValueError(f"missing keys: {', '.join(sorted(missing))}")

            body_names = [str(name) for name in data["body_names"].tolist()]
            missing_bodies = [name for name in G1_TRACKED_BODY_NAMES if name not in body_names]
            if missing_bodies:
                raise ValueError(
                    "missing G1 tracked bodies: " + ", ".join(missing_bodies)
                )
            body_indexes = [body_names.index(name) for name in G1_TRACKED_BODY_NAMES]

            # These transformations mirror MotionLoader: root DOFs are removed,
            # values become float32, tracked bodies are selected in config order,
            # and quaternions are converted from wxyz to xyzw.
            joint_pos = data["joint_pos"][:, 7:].astype(np.float32)
            joint_vel = data["joint_vel"][:, 6:].astype(np.float32)
            body_pos = data["body_pos_w"][:, body_indexes].astype(np.float32)
            body_quat = data["body_quat_w"][:, body_indexes][:, :, [1, 2, 3, 0]].astype(np.float32)
            body_lin_vel = data["body_lin_vel_w"][:, body_indexes].astype(np.float32)
            body_ang_vel = data["body_ang_vel_w"][:, body_indexes].astype(np.float32)

            parts = [
                joint_pos,
                joint_vel,
                body_pos.reshape(len(joint_pos), -1),
                body_quat.reshape(len(joint_pos), -1),
                body_lin_vel.reshape(len(joint_pos), -1),
                body_ang_vel.reshape(len(joint_pos), -1),
            ]
            if "object_pos_w" in data.files:
                required_object_keys = {
                    "object_pos_w",
                    "object_quat_w",
                    "object_lin_vel_w",
                }
                missing_object_keys = required_object_keys - set(data.files)
                if missing_object_keys:
                    raise ValueError(
                        "missing object keys: " + ", ".join(sorted(missing_object_keys))
                    )
                object_quat = data["object_quat_w"][:, [1, 2, 3, 0]].astype(np.float32)
                parts.extend(
                    [
                        data["object_pos_w"].astype(np.float32),
                        object_quat,
                        data["object_lin_vel_w"].astype(np.float32),
                    ]
                )

            rows = np.concatenate(parts, axis=1)
            np.savetxt(sys.stdout, rows, fmt=f"%.{precision}g")
            return True
    except (OSError, ValueError, IndexError) as error:
        print(f"Cannot export {path}: {error}", file=sys.stderr)
        return False


def print_frames(data: np.lib.npyio.NpzFile, precision: int) -> None:
    """Print all named robot/body/object state stored for every frame."""
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    joint_names = [str(name) for name in data["joint_names"].tolist()]
    body_names = [str(name) for name in data["body_names"].tolist()]
    joint_pos = data["joint_pos"]
    joint_vel = data["joint_vel"]

    print("\n=== STORED CONFIG / NAMES ===")
    print(f"fps = {fps}")
    print(f"joint_names ({len(joint_names)}) = {joint_names}")
    print(f"body_names ({len(body_names)}) = {body_names}")

    mesh_keys = [
        key
        for key in data.files
        if "mesh" in key.lower()
        or "tetra" in key.lower()
        or "point" in key.lower()
        or "vertices" in key.lower()
    ]
    if mesh_keys:
        print(f"interaction-mesh-like keys = {mesh_keys}")
    else:
        print(
            "[NOTE] File does not store interaction-mesh vertices/tetrahedra. "
            "body_pos_w below contains every named body origin, not sampled mesh points."
        )

    known_keys = {
        "fps",
        "joint_names",
        "body_names",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "object_pos_w",
        "object_quat_w",
        "object_lin_vel_w",
        "object_ang_vel_w",
    }
    static_extra_keys = [
        key
        for key in data.files
        if key not in known_keys
        and (data[key].ndim == 0 or data[key].shape[0] != joint_pos.shape[0])
    ]
    if static_extra_keys:
        print("extra static/config arrays:")
        for key in static_extra_keys:
            print(
                f"  {key} = "
                f"{np.array2string(data[key], precision=precision, threshold=np.inf)}"
            )

    for frame_index in range(joint_pos.shape[0]):
        root_pos_xyz = joint_pos[frame_index, :3]
        root_quat_wxyz = joint_pos[frame_index, 3:7]
        root_lin_vel_xyz = joint_vel[frame_index, :3]
        root_ang_vel_xyz = joint_vel[frame_index, 3:6]

        print(f"\n--- frame={frame_index} time={frame_index / fps:.6f}s ---")
        print(f"root.position_xyz       = {format_vector(root_pos_xyz, precision)}")
        print(f"root.quaternion_wxyz    = {format_vector(root_quat_wxyz, precision)}")
        print(f"root.linear_velocity    = {format_vector(root_lin_vel_xyz, precision)}")
        print(f"root.angular_velocity   = {format_vector(root_ang_vel_xyz, precision)}")
        print("joints (radian, radian/s):")
        for joint_index, joint_name in enumerate(joint_names):
            position = joint_pos[frame_index, joint_index + 7]
            velocity = joint_vel[frame_index, joint_index + 6]
            print(
                f"  {joint_name:32} "
                f"position={position: .{precision}f}  velocity={velocity: .{precision}f}"
            )

        print("body points / rigid-body states (world frame):")
        for body_index, body_name in enumerate(body_names):
            print(f"  {body_name}:")
            print(
                "    position_xyz     = "
                f"{format_vector(data['body_pos_w'][frame_index, body_index], precision)}"
            )
            print(
                "    quaternion_wxyz  = "
                f"{format_vector(data['body_quat_w'][frame_index, body_index], precision)}"
            )
            print(
                "    linear_velocity  = "
                f"{format_vector(data['body_lin_vel_w'][frame_index, body_index], precision)}"
            )
            print(
                "    angular_velocity = "
                f"{format_vector(data['body_ang_vel_w'][frame_index, body_index], precision)}"
            )

        if "object_pos_w" in data.files:
            print(f"object.position_xyz     = {format_vector(data['object_pos_w'][frame_index], precision)}")
            print(f"object.quaternion_wxyz  = {format_vector(data['object_quat_w'][frame_index], precision)}")
            print(f"object.linear_velocity  = {format_vector(data['object_lin_vel_w'][frame_index], precision)}")
            print(f"object.angular_velocity = {format_vector(data['object_ang_vel_w'][frame_index], precision)}")

        extra_frame_keys = [
            key
            for key in data.files
            if key not in known_keys
            and data[key].ndim > 0
            and data[key].shape[0] == joint_pos.shape[0]
        ]
        if extra_frame_keys:
            print("extra per-frame arrays:")
            for key in extra_frame_keys:
                print(
                    f"  {key} = "
                    f"{np.array2string(data[key][frame_index], precision=precision, threshold=np.inf)}"
                )


def inspect_npz(path: Path, show_frames: bool = False, precision: int = 6) -> bool:
    """Print arrays and basic Holosoma consistency checks for one NPZ file."""
    print(f"\n=== {path} ===")

    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            for key in data.files:
                array = data[key]
                print(f"{key:20} shape={str(array.shape):18} dtype={array.dtype}")

            problems: list[str] = []
            missing = sorted(REQUIRED_KEYS - keys)
            if missing:
                problems.append(f"missing keys: {', '.join(missing)}")

            if REQUIRED_KEYS <= keys:
                frame_counts = {
                    key: data[key].shape[0]
                    for key in (
                        "joint_pos",
                        "joint_vel",
                        "body_pos_w",
                        "body_quat_w",
                        "body_lin_vel_w",
                        "body_ang_vel_w",
                    )
                }
                if len(set(frame_counts.values())) != 1:
                    problems.append(f"frame counts do not match: {frame_counts}")

                joint_count = len(data["joint_names"])
                if data["joint_pos"].shape[1] != joint_count + 7:
                    problems.append(
                        "joint_pos columns must equal len(joint_names) + 7 root DOFs"
                    )
                if data["joint_vel"].shape[1] != joint_count + 6:
                    problems.append(
                        "joint_vel columns must equal len(joint_names) + 6 root DOFs"
                    )

                body_count = len(data["body_names"])
                for key in (
                    "body_pos_w",
                    "body_quat_w",
                    "body_lin_vel_w",
                    "body_ang_vel_w",
                ):
                    if data[key].shape[1] != body_count:
                        problems.append(
                            f"{key} has {data[key].shape[1]} bodies, expected {body_count}"
                        )

            if problems:
                for problem in problems:
                    print(f"[ERROR] {problem}")
                return False

            frame_count = data["joint_pos"].shape[0]
            fps = np.asarray(data["fps"]).reshape(-1)[0]
            print(f"[OK] {frame_count} frames, fps={fps}")
            if show_frames:
                print_frames(data, precision)
            return True
    except (OSError, ValueError) as error:
        print(f"[ERROR] Cannot read file: {error}")
        return False


def main() -> None:
    default_path = Path(__file__).resolve().parent / "data" / "motions"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_path,
        help=f"NPZ file or directory to inspect (default: {default_path})",
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--frames",
        action="store_true",
        help="Print all stored root, joint, body, object and extra state for every frame",
    )
    output_mode.add_argument(
        "--train-raw",
        action="store_true",
        help="Print unlabeled numeric rows in the order consumed by G1 WBT training",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Number of decimal places used with --frames (default: 6)",
    )
    args = parser.parse_args()
    if args.precision < 0:
        parser.error("--precision must be zero or greater")

    try:
        files = find_npz_files(args.path.expanduser().resolve())
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if args.train_raw:
        if not all(print_training_rows(path, args.precision) for path in files):
            raise SystemExit(1)
        return

    valid_count = sum(inspect_npz(path, args.frames, args.precision) for path in files)
    print(f"\nResult: {valid_count}/{len(files)} valid file(s)")
    if valid_count != len(files):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
