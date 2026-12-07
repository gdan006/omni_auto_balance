#!/usr/bin/env python3
"""Compare original/proposed CoM or XCoM distance to own foot hull, frame by frame."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import mujoco
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from holosoma_retargeting.config_types.robot import RobotConfig  # noqa: E402
from holosoma_retargeting.src.balance import RobotBalanceKinematics, foot_side, outside_support, sole_polygon  # noqa: E402
from holosoma_retargeting.src.original_xcom_overlay import xcom_from_com  # noqa: E402


def hull_distances(xcom, feet, contacts, sides, margin, *, both_feet_projected=False):
    """Distance to the closed polygon: zero inside; NaN for flight/invalid geometry."""
    # sole_polygon uses XY only: including an elevated foot is exactly its
    # vertical projection to the common ground plane, without changing XCoM.
    contacts = np.ones_like(contacts, dtype=bool) if both_feet_projected else contacts
    result = np.full(len(xcom), np.nan)
    status = np.full(len(xcom), "no_contact", dtype="U20")
    for frame in np.flatnonzero(contacts.any(axis=1)):
        if not np.isfinite(xcom[frame]).all():
            status[frame] = "invalid_xcom"
            continue
        try:
            polygon = sole_polygon(feet[frame, contacts[frame, sides]], margin)
            result[frame] = outside_support(xcom[frame], polygon)
            status[frame] = "valid"
        except ValueError:
            status[frame] = "invalid_hull"
    return result, status


def paired_statistics(old, new):
    valid = np.isfinite(old) & np.isfinite(new)
    if not valid.any():
        raise ValueError("No common valid supported frames to compare")
    difference = new[valid] - old[valid]
    stats = {"paired_valid_frames": int(valid.sum()), "excluded_frames": int((~valid).sum())}
    for label, data in (("omni", old[valid]), ("proposed", new[valid])):
        stats[label] = {
            "mean_m": float(data.mean()),
            "median_m": float(np.median(data)),
            "p95_m": float(np.quantile(data, 0.95)),
            "max_m": float(data.max()),
            "outside_frames": int((data > 1e-9).sum()),
            "outside_fraction": float((data > 1e-9).mean()),
        }
    stats.update(
        improved_frames=int((difference < -1e-6).sum()),
        worsened_frames=int((difference > 1e-6).sum()),
        tied_frames=int((abs(difference) <= 1e-6).sum()),
        mean_difference_m=float(difference.mean()),
        improved_mean_percent=float(100 * (old[valid].mean() - new[valid].mean()) / old[valid].mean())
        if old[valid].mean() > 0
        else None,
    )
    return stats


def plot_comparison(old, new, destination, title, note="gaps = no contact or invalid hull/XCoM"):
    frame = np.arange(len(old))
    delta = new - old
    fig, axes = plt.subplots(
        2, 1, figsize=(15, 7), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2.2, 1]}
    )
    axes[0].plot(frame, old, color="#8e44ad", linewidth=0.85, alpha=0.8, label="Omni original")
    axes[0].plot(frame, new, color="#e53935", linewidth=0.85, alpha=0.8, label="Proposed method")
    axes[0].set(title=title, ylabel="Distance to hull (m)")
    axes[0].legend(loc="upper right")
    axes[1].plot(frame, delta, color="#475569", linewidth=0.65)
    axes[1].fill_between(frame, delta, 0, where=delta < 0, color="#16a34a", alpha=0.55, label="Proposed closer")
    axes[1].fill_between(frame, delta, 0, where=delta > 0, color="#ef4444", alpha=0.45, label="Proposed farther")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set(xlabel="Frame (zero-based)", ylabel="Proposed - Omni (m)")
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xlim(0, len(old) - 1)
    fig.suptitle(f"dance2_subject1 | inside hull = 0 | {note}", fontsize=11)
    fig.savefig(destination.with_suffix(".png"), dpi=180)
    fig.savefig(destination.with_suffix(".svg"))
    plt.close(fig)

    interactive = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.7, 0.3])
    for label, data, color in (("Omni original", old, "#8e44ad"), ("Proposed method", new, "#e53935")):
        interactive.add_trace(
            go.Scatter(
                x=frame,
                y=data,
                name=label,
                mode="lines",
                connectgaps=False,
                line={"color": color, "width": 1.2},
                hovertemplate="Frame %{x}<br>Distance %{y:.6f} m<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
    interactive.add_trace(
        go.Scatter(
            x=frame,
            y=delta,
            name="Proposed - Omni",
            mode="lines",
            connectgaps=False,
            line={"color": "#475569", "width": 1.0},
            hovertemplate="Frame %{x}<br>Difference %{y:.6f} m<extra></extra>",
        ),
        row=2,
        col=1,
    )
    interactive.add_hline(y=0, line_width=1, row=2, col=1)
    interactive.update_layout(
        title=f"{title}<br><sup>Zero inside; lower is better; {note}</sup>",
        template="plotly_white",
        height=780,
        hovermode="x unified",
    )
    interactive.update_yaxes(title_text="Distance (m)", row=1, col=1)
    interactive.update_yaxes(title_text="New - Omni (m)", row=2, col=1)
    interactive.update_xaxes(title_text="Frame (zero-based)", row=2, col=1)
    interactive.write_html(destination.with_suffix(".html"), include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--omni", type=Path, default=ROOT / "demo_results/g1/lafan_omni_original/dance2_subject1/dance2_subject1.npz"
    )
    parser.add_argument(
        "--proposed", type=Path, default=ROOT / "demo_results/g1/lafan_dance_suite/dance2_subject1/dance2_subject1.npz"
    )
    parser.add_argument("--quantity", choices=["xcom", "com"], default="xcom")
    parser.add_argument("--robot-xml", type=Path, default=ROOT / "models/g1/g1_29dof.xml")
    parser.add_argument(
        "--support-mode",
        choices=["contacts", "both_projected"],
        default="contacts",
        help="Use actual contacting feet, or project both feet including swing/flight",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    projected = args.support_mode == "both_projected"
    display_name = "CoM" if args.quantity == "com" else "XCoM"
    if args.output_dir is None:
        name = "dance2_subject1_both_feet_projected" if projected else "dance2_subject1"
        args.output_dir = ROOT / "demo_results/g1/xcom_comparison" / name
    with np.load(args.omni, allow_pickle=False) as old, np.load(args.proposed, allow_pickle=False) as new:
        old_q, new_q = old["qpos"].copy(), new["qpos"].copy()
        fps = float(new["fps"])
        if len(old_q) != len(new_q) or not np.isclose(float(old["fps"]), fps):
            raise ValueError("Motions must have the same frame count/FPS; no resampling/truncation is performed")
        if not np.array_equal(old["human_joints"], new["human_joints"]):
            raise ValueError("Different human source data; motions are not aligned")
        hull_penalty_recorded = "balance_xcom_hull_weight" in new
        contacts = new["balance_contacts"].astype(bool)
        margin = float(new["balance_support_margin"])
        ground = float(new["balance_ground_height"]) if "balance_ground_height" in new else 0.0
    if contacts.shape != (len(new_q), 2):
        raise ValueError("Invalid recorded contact schedule")
    model = mujoco.MjModel.from_xml_path(str(args.robot_xml))
    links = RobotConfig(robot_type="g1").FOOT_STICKING_LINKS
    kin = RobotBalanceKinematics(model, links)
    sides = np.array([foot_side(link) for link in links])
    old_com, old_feet = kin.trajectory(old_q[:, : model.nq])
    new_com, new_feet = kin.trajectory(new_q[:, : model.nq])
    old_point, new_point = (
        xcom_from_com(c, fps, ground) if args.quantity == "xcom" else c[:, :2] for c in (old_com, new_com)
    )
    old_raw, old_status = hull_distances(old_point, old_feet, contacts, sides, 0.0, both_feet_projected=projected)
    new_raw, new_status = hull_distances(new_point, new_feet, contacts, sides, 0.0, both_feet_projected=projected)
    old_safe, old_safe_status = hull_distances(
        old_point, old_feet, contacts, sides, margin, both_feet_projected=projected
    )
    new_safe, new_safe_status = hull_distances(
        new_point, new_feet, contacts, sides, margin, both_feet_projected=projected
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    note = "both feet projected, including swing/flight" if projected else "gaps = no contact or invalid hull/XCoM"
    title = (
        f"{display_name} distance to each method's BOTH-FEET projected convex hull"
        if projected
        else f"{display_name} distance to each method's own support convex hull"
    )
    plot_comparison(old_raw, new_raw, args.output_dir / f"{args.quantity}_convex_hull", title, note)
    inset_title = "Projected two-feet hull" if projected else "Algorithm support region"
    plot_comparison(
        old_safe,
        new_safe,
        args.output_dir / (f"{args.quantity}_inset_projected_hull" if projected else f"{args.quantity}_algorithm_hull"),
        f"{display_name} distance to {inset_title} (inward margin {margin * 1000:g} mm)",
        note,
    )
    csv = args.output_dir / f"{args.quantity}_distances_by_frame.csv"
    with csv.open("w") as handle:
        handle.write(
            "frame,time_s,left_contact,right_contact,omni_xcom_x,omni_xcom_y,new_xcom_x,new_xcom_y,"
            "omni_hull_distance_m,new_hull_distance_m,new_minus_omni_m,omni_status,new_status,"
            "omni_inset_distance_m,new_inset_distance_m,omni_inset_status,new_inset_status\n".replace(
                "xcom", args.quantity
            )
        )
        for frame in range(len(old_q)):
            row = [
                frame,
                frame / fps,
                int(contacts[frame, 0]),
                int(contacts[frame, 1]),
                *old_point[frame],
                *new_point[frame],
                old_raw[frame],
                new_raw[frame],
                new_raw[frame] - old_raw[frame],
                old_status[frame],
                new_status[frame],
                old_safe[frame],
                new_safe[frame],
                old_safe_status[frame],
                new_safe_status[frame],
            ]
            handle.write(",".join(map(str, row)) + "\n")
    stats = {
        "motion": "dance2_subject1",
        "frames": len(old_q),
        "quantity": args.quantity,
        "proposed_input_has_two_feet_hull_penalty": hull_penalty_recorded,
        "fps": fps,
        "source_aligned": True,
        "source_contact_schedule": str(args.proposed.resolve()),
        "support_mode": args.support_mode,
        "physical_support_region": not projected,
        "includes_swing_and_flight_feet": projected,
        "omni_file": str(args.omni.resolve()),
        "proposed_file": str(args.proposed.resolve()),
        "robot_xml": str(args.robot_xml.resolve()),
        "ground_height_m": ground,
        "flight_frames": int((~contacts.any(axis=1)).sum()),
        "point_formula": (
            "c_xy from robot subtree CoM via FK; no velocity term"
            if args.quantity == "com"
            else "c_xy + causal_velocity_xy / sqrt(9.81 / (c_z - ground_height))"
        ),
        "velocity_formula": None if args.quantity == "com" else "v0=0; v1=(c1-c0)/dt; vt=(3ct-4c[t-1]+c[t-2])/(2dt)",
        "distance_definition": f"min(norm({args.quantity}_xy-p), p in closed polygon); zero inside",
        "hull_definition": (
            "convex hull of each method own BOTH feet projected onto XY, including swing/flight"
            if projected
            else "convex hull of each method own actual FK sole markers, common human contact schedule"
        ),
        "raw_hull": paired_statistics(old_raw, new_raw),
        "algorithm_inset_margin_m": margin,
        "projected_inset_hull" if projected else "algorithm_hull": paired_statistics(old_safe, new_safe),
    }
    (args.output_dir / ("com_summary.json" if args.quantity == "com" else "summary.json")).write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))
    print("Artifacts:", args.output_dir)


if __name__ == "__main__":
    main()
