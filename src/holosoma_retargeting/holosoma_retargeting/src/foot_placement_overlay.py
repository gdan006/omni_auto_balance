"""Recorded foot placement comparison; no re-retargeting during playback."""

from pathlib import Path
import mujoco
import numpy as np
from holosoma_retargeting.src.balance import RobotBalanceKinematics, foot_side, sole_polygon


def contact_phases(contacts):
    """Return (side, inclusive start, inclusive end) in touchdown order."""
    phases = []
    for side in (0, 1):
        edges = np.diff(np.r_[False, contacts[:, side], False].astype(int))
        phases.extend((side, int(a), int(b - 1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    return sorted(phases, key=lambda phase: (phase[1], phase[0]))


def stance_motion(feet, contacts, sides, fps):
    """Per-frame maximum marker displacement from contact entry and step speed."""
    drift = np.zeros((len(feet), 2))
    speed = np.zeros_like(drift)
    for side, start, end in contact_phases(contacts):
        points = feet[start:end + 1, sides == side]
        drift[start:end + 1, side] = np.linalg.norm(points - points[:1], axis=-1).max(axis=1)
        if end > start:
            speed[start + 1:end + 1, side] = np.linalg.norm(np.diff(points, axis=0), axis=-1).max(axis=1) * fps
    return drift, speed


def load_foot_comparison(npz_path, robot_xml):
    """New files use stored FK; older files reconstruct from the saved poses."""
    with np.load(npz_path, allow_pickle=False) as saved:
        if 'balance_contacts' not in saved:
            raise ValueError('Foot comparison requires balance_contacts in the motion NPZ.')
        contacts = saved['balance_contacts'].astype(bool)
        fps = float(np.asarray(saved['fps']).reshape(-1)[0]) if 'fps' in saved else 30.
        if all(k in saved for k in ('balance_feet_before', 'balance_feet_after', 'balance_foot_sides')):
            old, actual, sides = (saved[k].copy() for k in ('balance_feet_before', 'balance_feet_after', 'balance_foot_sides'))
        else:
            model = mujoco.MjModel.from_xml_path(str(robot_xml))
            if 'balance_foot_links' in saved:
                links = saved['balance_foot_links'].tolist()
            else:
                links = []
                for prefix in ('ankle_roll', 'foot'):
                    candidate = [f'{side}_{prefix}_sphere_{i}_link' for i in range(1, 5) for side in ('left', 'right')]
                    if all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0 for name in candidate):
                        links = candidate
                        break
                if not links or saved['balance_foot_targets'].shape[1] != len(links):
                    raise ValueError('Legacy marker layout unknown; use a new export with balance_foot_links.')
            kin = RobotBalanceKinematics(model, links)
            if 'qpos_before_balance' not in saved:
                raise ValueError('Original poses unavailable: qpos_before_balance is missing.')
            old = kin.trajectory(saved['qpos_before_balance'][:, :model.nq])[1]
            actual = kin.trajectory(saved['qpos'][:, :model.nq])[1]
            sides = np.asarray([foot_side(name) for name in links])
        planned = saved['balance_foot_targets'].copy()
    if old.shape != actual.shape or planned.shape != actual.shape or contacts.shape != (len(actual), 2):
        raise ValueError('Inconsistent foot comparison shapes.')
    return old, planned, actual, contacts, sides, fps


def _frame_outlines(feet, sides):
    """Only the two feet at this recorded frame, projected onto XY."""
    segments = []
    for side in (0, 1):
        polygon = sole_polygon(feet[sides == side], 0)
        points = np.c_[polygon, np.full(len(polygon), .008)]
        segments.extend(np.stack([points, np.roll(points, -1, axis=0)], axis=1))
    return np.asarray(segments, dtype=np.float32).reshape(-1, 2, 3)


def create_foot_placement_overlay(server, config):
    xml = config.robot_xml or str(Path(config.robot_urdf).with_suffix('.xml'))
    old, planned, actual, contacts, sides, fps = load_foot_comparison(config.qpos_npz, xml)
    drift, speed = stance_motion(actual, contacts, sides, fps)
    old_drift, _ = stance_motion(old, contacts, sides, fps)
    print(f'[feet] Maximum stance marker drift: before={old_drift.max() * 1000:.2f} mm, '
          f'after={drift.max() * 1000:.2f} mm; maximum within-stance speed={speed.max():.4f} m/s')
    handles = []
    for name, points, color, width in (
        ('original_current', old, (255, 155, 40), 5),
        ('planned_current', planned, (255, 60, 180), 4),
        ('after_ik_current', actual, (40, 200, 255), 3),
    ):
        handles.append(server.scene.add_line_segments(f'/foot_comparison/{name}',
            points=_frame_outlines(points[0], sides), colors=color, line_width=width))
    with server.gui.add_folder('Foot placement comparison'):
        server.gui.add_markdown(
            'Orange: original/source reference at the current frame.  \n'
            'Pink: recorded planner foot targets at the current frame.  \n'
            'Cyan: actual feet after offset + IK at the current frame.  \n'
            'Outlines projected onto XY; these are not safety regions.')
        visible = server.gui.add_checkbox('Show foot comparison', initial_value=True)
        info = server.gui.add_markdown('')
    @visible.on_update
    def _(_event):
        for handle in handles:
            handle.visible = visible.value
    def on_frame(frame, interp_u):
        handles[0].points = _frame_outlines(old[frame], sides)
        handles[1].points = _frame_outlines(planned[frame], sides)
        handles[2].points = _frame_outlines(actual[frame], sides)
        info.content = (
            f'Frame **{frame}** | contacts L/R: {contacts[frame].tolist()}  \n'
            f'Target-to-actual max marker error: **{np.linalg.norm(planned[frame] - actual[frame], axis=1).max() * 1000:.2f} mm**  \n'
            f'Stance drift L/R (mm): {np.round(drift[frame] * 1000, 2).tolist()}  \n'
            f'Stance speed L/R (m/s): {np.round(speed[frame], 4).tolist()}')
    on_frame(0, 0)
    return on_frame
