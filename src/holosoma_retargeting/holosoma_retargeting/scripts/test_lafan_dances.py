#!/usr/bin/env python3
"""Prepare and retarget LAFAN dances, using human motion and the current leg10 flow."""

import argparse
import json
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

DANCES = [f"dance1_subject{i}" for i in range(1, 4)] + [f"dance2_subject{i}" for i in range(1, 6)]


def prepare(name, frames, start_frame):
    source = ROOT / "demo_data/lafan" / f"{name}.npy"
    if not source.exists():
        bvh = ROOT / "demo_data/lafan_bvh" / f"{name}.bvh"
        if not bvh.exists():
            archive = ROOT / "ubisoft-laforge-animation-dataset/lafan1/lafan1.zip"
            with zipfile.ZipFile(archive) as bundle:
                members = [n for n in bundle.namelist() if Path(n).name == bvh.name]
                if len(members) != 1:
                    raise ValueError(f"Expected one {bvh.name} in {archive}; found {len(members)}")
                bvh.parent.mkdir(parents=True, exist_ok=True)
                bvh.write_bytes(bundle.read(members[0]))
        sys.path.insert(0, str(ROOT / "ubisoft-laforge-animation-dataset"))
        from holosoma_retargeting.data_utils.extract_global_positions import extract_global_positions  # noqa: PLC0415

        source.parent.mkdir(parents=True, exist_ok=True)
        np.save(source, extract_global_positions(str(bvh))["positions"])
    motion = np.load(source, allow_pickle=False)
    if motion.ndim != 3 or motion.shape[1:] != (22, 3) or not np.isfinite(motion).all():
        raise ValueError(f"{source}: expected finite (T, 22, 3) motion")
    if frames is None and start_frame is None:
        # Full motion: do not search for or silently trim a supported subclip.
        # Contact/model validation remains owned by the existing retargeter.
        return name, 0, len(motion), source.parent
    if frames is None:
        frames = len(motion) - start_frame
    start = 0 if start_frame is None else start_frame
    if frames < 5 or start < 0 or start + frames > len(motion):
        raise ValueError(f"{name}: invalid frame range [{start}, {start + frames}) for {len(motion)} frames")
    # Preserve the requested timeline, including flight. The retargeter routes
    # unsupported frames through ordinary Omni and resumes balance on contact.
    clip = motion[start : start + frames].copy()
    directory = ROOT / "demo_data/lafan_dance_tests"
    directory.mkdir(parents=True, exist_ok=True)
    task = f"{name}_f{start}_n{frames}"
    np.save(directory / f"{task}.npy", clip)
    return task, start, frames, directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", nargs="+", choices=DANCES, default=DANCES)
    parser.add_argument("--frames", type=int, default=None, help="Optional test clip length; default: entire motion")
    parser.add_argument("--start-frame", type=int, help="Explicit start; default: frame 0")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Extract/convert/select clips and print commands, no IK"
    )
    parser.add_argument("--save-dir", type=Path, default=ROOT / "demo_results/g1/lafan_dance_suite")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 5:
        parser.error("--frames must be at least 5")
    args.save_dir = args.save_dir.resolve()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.motions:
        row = {"motion": name}
        try:
            task, start, count, data_directory = prepare(name, args.frames, args.start_frame)
            destination = args.save_dir / name
            cmd = [
                sys.executable,
                "examples/robot_retarget_socp_leg10.py",
                "--task-type",
                "robot_only",
                "--robot",
                "g1",
                "--data-format",
                "lafan",
                "--data-path",
                str(data_directory),
                "--task-name",
                task,
                "--save-dir",
                str(destination),
                "--task-config.ground-range",
                "-10",
                "10",
                "--retargeter.foot-sticking-tolerance",
                "0.02",
                "--retargeter.balance.preview-source",
                "human",
                "--retargeter.balance.xcom-support-padding",
                "0.10",
                "--retargeter.balance.max-iterations",
                "10",
                "--retargeter.balance.leg-stance-shift-ratio",
                "0.15",
            ]
            row.update(
                start_frame=start,
                end_frame=start + count - 1,
                frame_count=count,
                output=str(destination / f"{task}.npz"),
                command=shlex.join(cmd),
            )
            print(f"\n=== {name}: source frames {start}..{start + count - 1} ===", flush=True)
            print(shlex.join(cmd), flush=True)
            if args.prepare_only:
                row["status"] = "prepared"
            else:
                result = subprocess.run(cmd, cwd=ROOT, check=False)
                row.update(status="finished" if result.returncode == 0 else "failed", returncode=result.returncode)
        except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
            row.update(status="failed", error=str(exc))
            print(f"{name}: FAILED: {exc}", file=sys.stderr, flush=True)
        rows.append(row)
        report = args.save_dir / ("prepared.json" if args.prepare_only else "results.json")
        report.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print("\nResults:", flush=True)
    for row in rows:
        print(f"  {row['motion']}: {row['status']} {row.get('output', row.get('error', ''))}")
    print(f"Report: {report}")
    return int(any(row["status"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
