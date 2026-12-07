"""Audit persisted stage outputs; never infer missing IK iterates or rerun retargeting."""

import ast
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from holosoma_retargeting.src.balance_human_preview import causal_velocity


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    source = ROOT / "demo_results/g1/lafan_socp_best_feasible/sprint1_subject4_f0_n1000/sprint1_subject4_f0_n1000.npz"
    destination = ROOT / "demo_results/g1/sprint1_subject4_1000_stage_audit"
    destination.mkdir(parents=True, exist_ok=True)
    keys = [
        "qpos", "qpos_before_balance", "balance_com", "balance_contacts", "balance_flight_frames",
        "balance_resume_frames", "balance_contact_phases", "balance_phase_shifts", "balance_search_history",
        "balance_search_window_frames", "balance_triggered_frames", "balance_trigger_distances",
        "balance_frame_iterations", "balance_feasible_frames", "balance_edited_frames",
        "balance_plan_execution_failed", "balance_motion_fallback", "balance_feet_after",
        "balance_feet_before", "balance_foot_targets", "balance_execution_foot_targets",
        "balance_ipop_rejection_details", "balance_soft_foot_error_xy", "balance_xcom_support_padding",
    ]
    with np.load(source, allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in keys}
        fps = float(saved["fps"])
    q = data["qpos"]
    failed = data["balance_plan_execution_failed"]
    frozen = np.r_[False, np.max(np.abs(np.diff(q, axis=0)), axis=1) < 1e-10]
    edges = np.diff(np.r_[False, failed, False].astype(int))
    runs = [(int(a), int(b - 1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    details = {int(frame): {"counts": ast.literal_eval(counts), "first_examples": ast.literal_eval(examples)}
               for frame, counts, examples in data["balance_ipop_rejection_details"]}
    phases = data["balance_contact_phases"]
    com = data["balance_com"]
    acceleration = savgol_filter(com, 5, 3, deriv=2, delta=1/fps, axis=0)
    invalid = ((com[:, 2] <= 0) | (9.81 + acceleration[:, 2] <= 0)) & data["balance_contacts"].any(axis=1)
    rows, traces = [], []
    for frame in range(len(q)):
        future = [(int(start), index, int(side)) for index, (side, start, _) in enumerate(phases) if start > frame]
        upcoming = min(future) if future else None
        prediction_frame = max(0, frame - 1)
        velocity = causal_velocity(com, prediction_frame, 1/fps)
        xi = com[prediction_frame, :2] + velocity[:2] * np.sqrt(com[prediction_frame, 2]/9.81)
        interrupted = bool(upcoming and data["balance_flight_frames"][prediction_frame:upcoming[0]+1].any())
        history = data["balance_search_history"]
        history = history[history[:, 0] == frame]
        row = dict(
            frame=frame, time_s=frame/fps, left_contact=bool(data["balance_contacts"][frame, 0]),
            right_contact=bool(data["balance_contacts"][frame, 1]), frozen=bool(frozen[frame]),
            ik_execution_failed=bool(failed[frame]), fallback=str(data["balance_motion_fallback"][frame]),
            search_window=bool(data["balance_search_window_frames"][frame]),
            gate_distance_after_10cm_m=data["balance_trigger_distances"][frame],
            search_triggered=bool(data["balance_triggered_frames"][frame]),
            preview_crosses_flight=interrupted, next_touchdown=upcoming[0] if upcoming else None,
            next_foot_side=upcoming[2] if upcoming else None,
            socp_iterations=int(data["balance_frame_iterations"][frame]),
            feasible_foot_candidate=bool(data["balance_feasible_frames"][frame]),
            plan_changed=bool(data["balance_edited_frames"][frame]),
            final_best_predicted_distance_m=history[-1, 5] if len(history) else None,
            final_best_objective=history[-1, 6] if len(history) else None,
            com_x=com[frame, 0], com_y=com[frame, 1], com_z=com[frame, 2],
            causal_gate_xcom_x=xi[0], causal_gate_xcom_y=xi[1],
            measured_g_plus_ddot_cz=9.81 + acceleration[frame, 2],
            invalid_measured_vhip=bool(invalid[frame]),
            rejection=json.dumps(details.get(frame, {})),
        )
        rows.append(clean(row))
        if failed[frame]:
            traces.append(clean(dict(
                **row,
                seed_q=data["qpos_before_balance"][frame], previous_q=q[prediction_frame], output_q=q[frame],
                human_reference_feet=data["balance_feet_before"][frame],
                persisted_requested_feet=data["balance_foot_targets"][frame],
                persisted_execution_feet=data["balance_execution_foot_targets"][frame],
                actual_feet_after=data["balance_feet_after"][frame], socp_history=history,
                missing=["exact per-frame source offsets", "predicted touchdown DCM coordinates",
                         "candidate shifts at each SOCP iteration", "IK solver status and exception",
                         "intermediate IK poses/costs/anchor errors", "failed trial pose before fallback"],
            )))
    for filename, selected in [("all_frames.csv", rows), ("failed_frames.csv", [row for row in rows if row["ik_execution_failed"]])]:
        with (destination / filename).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    reject_counts = Counter(reason for item in details.values() for reason in item["counts"])
    triggered = data["balance_triggered_frames"]
    summary = clean(dict(
        input=str(source), frames=len(q), fps=fps, failed_frames=np.flatnonzero(failed), frozen_frames=int(frozen.sum()),
        failure_runs=[dict(start=a, end=b, frames=b-a+1, duration_s=(b-a+1)/fps) for a, b in runs],
        failure_frames_with_foot_search=int(np.count_nonzero(failed & triggered)),
        rejection_frames_by_reason=dict(reject_counts), search_triggered_frames=int(triggered.sum()),
        counterfactual_30cm_gate_retained_on_same_recorded_trajectory=int(np.count_nonzero(triggered & (data["balance_trigger_distances"] > 0.21))),
        counterfactual_note="Gate-only comparison on fixed outputs, not a 30cm rerun or stability improvement",
        supported_invalid_vhip_frames=np.flatnonzero(invalid),
        note="Failure metadata cannot distinguish no numeric IK solution from rejection after FK",
    ))
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (destination / "failed_stage_outputs.json").write_text(json.dumps(traces, indent=2, allow_nan=False))
    header = "".join(f"<th>{html.escape(key)}</th>" for key in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row.values()) + "</tr>"
                   for row in rows if row["ik_execution_failed"])
    (destination / "failed_frames.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Sprint stage audit</title>'
        '<style>body{font:14px sans-serif}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}'
        'th{position:sticky;top:0;background:#eee}pre{white-space:pre-wrap}</style>'
        '<h1>Persisted stage outputs: sprint1_subject4, first 1000 frames</h1>'
        '<p>Missing intermediate solver outputs are explicitly marked; no IK replay was performed.</p>'
        f'<pre>{html.escape(json.dumps(summary, indent=2))}</pre><table><tr>{header}</tr>{body}</table>'
    )
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {destination}")


if __name__ == "__main__":
    main()
