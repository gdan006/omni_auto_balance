#!/usr/bin/env python3
"""List, replay or retarget paired examples; do not modify saved results."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "src/holosoma_retargeting/holosoma_retargeting"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    retarget = sub.add_parser("retarget")
    retarget.add_argument("case")
    retarget.add_argument("--reuse-nominal", action="store_true")
    retarget.add_argument("--dry-run", action="store_true")
    replay = sub.add_parser("replay")
    replay.add_argument("case")
    replay.add_argument("--variant", choices=["balance", "nominal"], default="balance")
    replay.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    cases = json.loads((ROOT / "samples/catalog.json").read_text())["cases"]
    if args.action == "list":
        if extra:
            parser.error("Unexpected arguments")
        for case in cases:
            print(f'{case["id"]:26} frames={case["frames"]:5} fps={case["fps"]:g} '
                  f'converged={case["balance_converged"]} variant={case["historical_variant"]}')
        return 0
    selected = next((case for case in cases if case["id"] == args.case), None)
    if selected is None:
        parser.error("Unknown case; use: python scripts/sample.py list")
    if args.action == "retarget":
        data = (ROOT / selected["input"]).parent
        if selected["robot"] == "g1":
            command = ["bash", str(ROOT / "scripts/retarget_g1_balance.sh"),
                       selected["input_format"], str(data), selected["motion"]]
        else:
            if args.reuse_nominal:
                parser.error("R1 uniform-scale entry requires fresh nominal initialization")
            command = ["bash", str(ROOT / "scripts/retarget_r1_balance.sh"),
                       str(data), selected["motion"], str(selected["frames"])]
        if args.reuse_nominal:
            command += ["--resume-retargeted", str(ROOT / selected["nominal"])]
    else:
        if args.variant == "balance":
            command = ["bash", str(ROOT / "scripts/replay_balance.sh"),
                       selected["robot"], str(ROOT / selected["balance"])]
        else:
            model = "models/g1/g1_29dof" if selected["robot"] == "g1" else "models/r1/r1_26dof_balance"
            command = [sys.executable, str(RUNTIME / "viser_player.py"),
                       "--qpos-npz", str(ROOT / selected["nominal"]),
                       "--robot-urdf", str(RUNTIME / (model + ".urdf")),
                       "--robot-xml", str(RUNTIME / (model + ".xml")),
                       "--no-assume-object-in-qpos", "--no-show-motion-annotations", "--loop"]
    command += extra
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(command, cwd=ROOT)

if __name__ == "__main__":
    raise SystemExit(main())
