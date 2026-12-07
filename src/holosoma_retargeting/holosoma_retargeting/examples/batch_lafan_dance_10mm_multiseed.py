"""Sequential full-pipeline dance batch; retain logs and continue after failures."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from zoneinfo import ZoneInfo

PACKAGE = Path(__file__).resolve().parents[1]


def discover_motions(source):
    return sorted(p for p in source.glob("dance*.npy") if re.fullmatch(r"dance\d+_subject\d+", p.stem))


def save_report(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(notification="Local report only; no automatic ChatGPT web notification", motions=records)
    temporary = folder / "summary.json.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(folder / "summary.json")
    lines = ["# Dance batch — hull 10 mm, independent IK per seed", "",
             "Báo cáo cập nhật sau mỗi motion. Không gửi thông báo tự động tới ChatGPT web.", "",
             "| Motion | Frames | Trạng thái | Lỗi / ghi chú | Log |",
             "|---|---:|---|---|---|"]
    for row in records:
        reason = str(row.get("reason", "")).replace("|", "/").replace("\n", " ")
        log = Path(row["log"]).name
        lines.append(f"| {row['motion']} | {row.get('frames', '?')} | {row['status']} | {reason} | [{log}]({log}) |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_logged(command, log_path):
    tail = deque(maxlen=40)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # The launcher invokes `python`; select the same interpreter as this batch.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        with subprocess.Popen(command, cwd=PACKAGE, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                    if line.strip():
                        tail.append(line.strip())
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    return code, list(tail)


def check_result(path, count):
    with np.load(path, allow_pickle=False) as saved:
        qpos = saved["qpos"]
        if qpos.ndim != 2 or len(qpos) != count or not np.isfinite(qpos).all():
            raise ValueError("Output thiếu frame hoặc chứa NaN/Inf")
        if not np.isclose(float(saved["balance_hull_maximum_clearance"]), .010):
            raise ValueError("Output không phải ngưỡng hull 10 mm")
        return bool(saved["balance_converged"]) if "balance_converged" in saved else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, help="Limit each motion to its first N frames; default: full length")
    parser.add_argument("--dry-run", action="store_true", help="List clips and commands without running or writing files")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 5:
        parser.error("--frames must be >= 5")
    motions = discover_motions(PACKAGE / "demo_data/lafan")
    if not motions:
        parser.error("No raw danceN_subjectN.npy motions found in demo_data/lafan")
    stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y%m%d_%H%M%S_%f")
    folder = PACKAGE / "demo_results/g1/lafan_omni_height_10mm_multiseed/batch_reports" / stamp
    records = []
    if not args.dry_run:
        save_report(folder, records)
        print(f"Report: {folder / 'summary.md'}", flush=True)
    interrupted = False
    for index, source in enumerate(motions, 1):
        row = dict(motion=source.stem, status="running", log=str(folder / f"{source.stem}.log"))
        if not args.dry_run:
            records.append(row)
        try:
            data = np.load(source, mmap_mode="r", allow_pickle=False)
            if data.ndim != 3 or data.shape[1:] != (22, 3) or len(data) < 5:
                raise ValueError(f"Invalid source shape: {data.shape}")
            count = len(data) if args.frames is None else min(args.frames, len(data))
            row["frames"] = count
            task = f"{source.stem}_omni_height_10mm_multiseed_f0_n{count}"
            result = PACKAGE / "demo_results/g1/lafan_omni_height_10mm_multiseed" / task / f"{task}.npz"
            row["result"] = str(result)
            command = ["bash", "scripts/test_lafan_omni_height_10mm_multiseed.sh", source.stem, str(count)]
            print(f"\n[{index}/{len(motions)}] {source.stem}: {count} frames\n{shlex.join(command)}", flush=True)
            if args.dry_run:
                continue
            save_report(folder, records)
            code, tail = run_logged(command, Path(row["log"]))
            row["exit_code"] = code
            if code:
                row.update(status="failed", reason=tail[-1][-1500:] if tail else f"Exit code {code}")
            else:
                converged = check_result(result, count)
                row.update(status="completed", balance_converged=converged,
                           reason=f"Motion saved; balance_converged={converged}")
        except KeyboardInterrupt:
            row.update(status="interrupted", reason="User interrupted this batch")
            interrupted = True
        except Exception as exc:
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        if not args.dry_run:
            if not Path(row["log"]).exists():
                Path(row["log"]).write_text(row.get("reason", "") + "\n", encoding="utf-8")
            save_report(folder, records)
            print(f"[{row['status'].upper()}] {source.stem}: {row.get('reason', '')}", flush=True)
        if interrupted:
            break
    if args.dry_run:
        return 0
    failed = [row["motion"] for row in records if row["status"] == "failed"]
    print(f"\nFailed motions ({len(failed)}): {', '.join(failed) or 'none'}")
    print(f"Report: {folder / 'summary.md'}")
    print(f"JSON: {folder / 'summary.json'}")
    return 130 if interrupted else 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
