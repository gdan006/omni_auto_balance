"""Screen local human motions with the existing G1 mass-weighted CoM proxy; no IK."""

import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import mujoco
import numpy as np
from scipy.signal import savgol_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "ubisoft-laforge-animation-dataset"))

from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.data_utils.extract_global_positions import extract_global_positions
from holosoma_retargeting.src.balance_human_preview import mapped_mass_weights
from holosoma_retargeting.src.utils import calculate_scale_factor, load_intermimic_data, transform_y_up_to_z_up


def main():
    output = ROOT / "demo_results/g1/motion_abruptness_scan"
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models/g1/g1_29dof.xml"))
    rows, curves, errors = [], {}, []

    def measure(name, dataset, points, dt, scale):
        cfg = MotionDataConfig(data_format="lafan" if dataset == "lafan" else "smplh", robot_type="g1")
        mapping = cfg.resolved_joints_mapping
        indices = [cfg.resolved_demo_joints.index(key) for key in mapping]
        weights = mapped_mass_weights(model, list(mapping.values()))
        com = np.einsum("j,tjk->tk", weights, points[:, indices] * scale)
        velocity = savgol_filter(com, 7, 3, deriv=1, delta=dt, axis=0)
        acceleration = savgol_filter(com, 7, 3, deriv=2, delta=dt, axis=0)
        horizontal_acc = np.linalg.norm(acceleration[:, :2], axis=1)
        valid = (com[:, 2] > 0.20) & (np.arange(len(com)) >= 4) & (np.arange(len(com)) < len(com) - 4)
        xcom = np.full((len(com), 2), np.nan)
        xcom[valid] = com[valid, :2] + velocity[valid, :2] * np.sqrt(com[valid, 2:3] / 9.81)
        change = np.r_[np.nan, np.linalg.norm(np.diff(xcom, axis=0), axis=1)]
        acceleration_valid = horizontal_acc[4:-4]
        peak_frame = int(np.nanargmax(change))
        acc_frame = int(np.argmax(acceleration_valid)) + 4
        rows.append(dict(
            dataset=dataset, motion=name, frames=len(com), fps=float(1/dt), scale=float(scale),
            com_acc_xy_p99_m_s2=float(np.percentile(acceleration_valid, 99)),
            com_acc_xy_max_m_s2=float(np.max(acceleration_valid)), com_acc_peak_frame=acc_frame,
            xcom_step_p99_m=float(np.nanpercentile(change, 99)),
            xcom_step_max_m=float(np.nanmax(change)), xcom_peak_frame=peak_frame,
            xcom_peak_time_s=peak_frame * dt,
            valid_xcom_fraction=float(np.mean(valid)),
        ))
        curves[name] = (horizontal_acc, change, dt)
        print(f"{dataset}/{name}: acc-p99={rows[-1]['com_acc_xy_p99_m_s2']:.3f}, "
              f"xcom-step-p99={rows[-1]['xcom_step_p99_m']:.4f} m", flush=True)

    archive = ROOT / "ubisoft-laforge-animation-dataset/lafan1/lafan1.zip"
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(prefix="lafan-abruptness-") as temp:
        for member in sorted(n for n in bundle.namelist() if n.endswith(".bvh")):
            name = Path(member).stem
            try:
                content = bundle.read(member)
                dt = float(re.search(rb"Frame Time:\s+([\d.]+)", content).group(1))
                path = Path(temp) / Path(member).name
                path.write_bytes(content)
                data = extract_global_positions(str(path))
                cfg = MotionDataConfig(data_format="lafan", robot_type="g1")
                # BVH stores left first; the retarget constants store right first.
                names = [name.replace("ToeBase", "Toe") for name in cfg.resolved_demo_joints]
                reorder = [data["joint_names"].index(name) for name in names]
                points = transform_y_up_to_z_up(data["positions"][:, reorder])
                points[:, cfg.resolved_demo_joints.index("Spine1"), 2] -= 0.06
                measure(name, "lafan", points, dt, cfg.default_scale_factor or 1.0)
                path.unlink()
            except Exception as exc:
                errors.append(dict(motion=name, error=str(exc)))
                print(f"ERROR {name}: {exc}", flush=True)
    for path in sorted((ROOT / "demo_data/OMOMO_new").glob("*.pt")):
        try:
            points, _ = load_intermimic_data(str(path))
            measure(path.stem, "omomo", points, 1/30, calculate_scale_factor(path.stem, 1.32))
        except Exception as exc:
            errors.append(dict(motion=path.stem, error=str(exc)))
    rows.sort(key=lambda row: row["com_acc_xy_p99_m_s2"], reverse=True)
    if not rows:
        raise RuntimeError(str(errors))
    with (output / "ranking.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(dict(
        method="G1 body-mass-weighted mapped human landmarks; proxy, not robot FK or true human CoM",
        derivatives="Savitzky-Golay window=7 polynomial=3; boundary four frames excluded",
        xcom="c_xy + v_xy*sqrt(c_z/9.81), source ground z=0, only c_z>0.20m",
        omomo_fps="assumed 30 Hz, matching current retarget pipeline",
        ranking=rows, errors=errors,
    ), indent=2))
    selected = rows[:5] + [next(row for row in rows if row["motion"] == "dance2_subject1")]
    fig, axes = plt.subplots(len(selected), 2, figsize=(14, 2.4*len(selected)))
    for axes_row, row in zip(axes, selected):
        acc, change, dt = curves[row["motion"]]
        for ax, values, label in zip(axes_row, [acc, change*100], ["CoM proxy acceleration XY (m/s²)", "XCoM proxy step (cm/frame)"]):
            ax.plot(np.arange(len(values)), values, lw=0.7)
            ax.set(title=row["motion"], ylabel=label, xlabel="Frame (zero-based)")
            ax.grid(alpha=0.25)
    fig.suptitle("Human-source screening at G1 scale | NOT retargeted robot CoM", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output / "top_motion_abruptness.png", dpi=140)
    print(f"Saved {len(rows)} motions, {len(errors)} errors: {output}", flush=True)


if __name__ == "__main__":
    main()
