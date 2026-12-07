"""Read-only contact/support measurements for single-env classic MuJoCo evaluation.

Geometry/event helpers are NumPy-only. MuJoCo is imported only by SupportRecorder.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SupportConfig:
    force_on_N: float = 10.
    force_off_N: float = 5.
    reference_clearance_m: float = .02
    reference_vertical_speed_m_s: float = .2
    touchdown_match_s: float = .1
    min_swing_s: float = .08
    min_stance_s: float = .06
    # Optional authoritative contacts[T,2] on the converted reference's time grid.
    # May contain {variant}; substituted by the campaign before starting trials.
    reference_contacts_npz: str = ''

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key != 'reference_contacts_npz' and (not np.isfinite(value) or value < 0):
                raise ValueError(f'Invalid support setting: {key}')
        if self.force_on_N <= self.force_off_N:
            raise ValueError('force_on_N must exceed force_off_N')


def hull_margin(point, points):
    """Signed distance to convex hull: positive inside, negative outside.

    Point/segment hulls have zero interior. Empty support returns NaN, dimension -1.
    """
    p = np.asarray(point, dtype=float)
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    if len(pts) == 0:
        return np.nan, -1
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    def cross(a, b, c):
        x, y = b - a, c - a
        return x[0] * y[1] - x[1] * y[0]
    lower, upper = [], []
    for chain, values in ((lower, pts), (upper, pts[::-1])):
        for v in values:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], v) <= 1e-12:
                chain.pop()
            chain.append(v)
    hull = np.asarray(lower[:-1] + upper[:-1]) if len(pts) > 1 else pts
    if len(hull) == 1:
        return -float(np.linalg.norm(p - hull[0])), 0
    edge = np.roll(hull, -1, axis=0) - hull
    t = np.clip(np.sum((p - hull) * edge, axis=1) / np.sum(edge * edge, axis=1), 0, 1)
    distance = float(np.linalg.norm(p - (hull + t[:, None] * edge), axis=1).min())
    inside = len(hull) > 2 and all(cross(a, b, p) >= -1e-12 for a, b in zip(hull, np.roll(hull, -1, axis=0)))
    return (distance if inside else -distance), (2 if len(hull) > 2 else 1)


def touchdown_events(contacts, min_swing, min_stance):
    """Exclude initial contact, short bounce, and incomplete boundary events."""
    x = np.asarray(contacts, dtype=bool)
    events, previous_end = [], 0
    boundaries = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1, len(x)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if x[a]:
            if a > 0 and a - previous_end >= min_swing and b - a >= min_stance:
                events.append(int(a))
            previous_end = b
    return events


def recovery_events(actual, reference, frames, resets, dt, reference_fps, config):
    """Unmatched touchdown candidates; not a definitive label of forced recovery."""
    result = []
    starts = np.r_[0, np.flatnonzero(resets[:-1]) + 1]
    ends = np.r_[starts[1:], len(frames)]
    for episode, (a, b) in enumerate(zip(starts, ends)):
        for foot in range(2):
            ref_events = touchdown_events(reference[:, foot], max(1, round(config.min_swing_s * reference_fps)),
                                         max(1, round(config.min_stance_s * reference_fps)))
            eligible = [e for e in ref_events if frames[a] <= e <= frames[b - 1]]
            used = set()
            for offset in touchdown_events(actual[a:b, foot], max(1, round(config.min_swing_s / dt)),
                                            max(1, round(config.min_stance_s / dt))):
                i = a + offset
                choices = [(abs(frames[i] - e), e) for e in eligible if e not in used]
                match = min(choices, default=(np.inf, -1))
                matched = match[0] <= config.touchdown_match_s * reference_fps
                if matched:
                    used.add(match[1])
                result.append(dict(step=int(i), time_s=float(i * dt), episode=episode, foot='LR'[foot],
                                   reference_frame=int(frames[i]), matched_reference=bool(matched),
                                   matched_reference_frame=int(match[1]) if matched else None))
    return result


def finite_stat(values, kind='mean'):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return float(np.percentile(x, 95) if kind == 'p95' else np.mean(x))


class SupportRecorder:
    def __init__(self, env, reference_npz, config_path=''):
        import mujoco

        self.mj, self.env = mujoco, env
        self.model, self.data = env.simulator.root_model, env.simulator.root_data
        if self.model is None or self.data is None or env.num_envs != 1:
            raise ValueError('Support recording requires single-env classic MuJoCo')
        self.config = SupportConfig(**(json.loads(Path(config_path).read_text()) if config_path else {}))
        m = self.model
        self.robot_ids = np.asarray(env.simulator.body_ids, dtype=int)
        def descendants(body):
            return {int(i) for i in self.robot_ids if self._descends(int(i), body)}
        self.foot_bodies = [descendants(env.simulator.body_ids[env.simulator.body_names.index(f'{s}_ankle_roll_link')])
                            for s in ('left', 'right')]
        self.foot_geoms = [{g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies
                            and (m.geom_contype[g] or m.geom_conaffinity[g])} for bodies in self.foot_bodies]
        self.ground = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                       and m.geom_bodyid[g] == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])}
        if not self.ground or not all(self.foot_geoms):
            raise ValueError('Expected collision-enabled foot geoms and world ground plane')
        if any(not np.allclose(self.data.geom_xmat[g].reshape(3, 3)[:, 2], [0, 0, 1]) for g in self.ground):
            raise ValueError('Support metrics currently require horizontal ground')
        self.active = np.zeros(2, bool)
        self.jac = np.zeros((3, m.nv))
        self.reference_contacts, self.reference_fps = self._reference_contacts(reference_npz)

    def _descends(self, body, ancestor):
        while body:
            if body == ancestor:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def _reference_contacts(self, path):
        """Independent FK workspace: never overwrites the running simulator state."""
        mj, m = self.mj, self.model
        with np.load(path, allow_pickle=False) as source:
            q, names, fps = source['joint_pos'], source['joint_names'].tolist(), float(source['fps'].item())
        if self.config.reference_contacts_npz:
            with np.load(self.config.reference_contacts_npz, allow_pickle=False) as source:
                contacts = source['contacts']
            if contacts.shape != (len(q), 2) or not np.isin(contacts, [0, 1]).all():
                raise ValueError('Reference contacts must be boolean contacts[T,2] matching converted reference')
            self.schedule_source = 'explicit reference contact schedule'
            return contacts.astype(bool), fps
        data = mj.MjData(m)
        root = [j for j in range(m.njnt) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
                and m.jnt_bodyid[j] in self.robot_ids]
        if len(root) != 1 or q.shape[1] != len(names) + 7:
            raise ValueError('Unsupported reference root/joint layout')
        root_addr = int(m.jnt_qposadr[root[0]])
        simulator = self.env.simulator
        joint_addresses = [simulator.dof_qpos_addrs[simulator.dof_names.index(n)] for n in names]
        clearance = np.empty((len(q), 2))
        origin = simulator.scene.env_origins[0].detach().cpu().numpy()
        for i, pose in enumerate(q):
            data.qpos[root_addr:root_addr + 7] = pose[:7]
            data.qpos[root_addr:root_addr + 3] += origin
            data.qpos[joint_addresses] = pose[7:]
            mj.mj_kinematics(m, data)
            for f, geoms in enumerate(self.foot_geoms):
                clearance[i, f] = min(mj.mj_geomDistance(m, data, g, plane, 10., None)
                                      for g in geoms for plane in self.ground)
        vz = np.gradient(clearance, 1 / fps, axis=0) if len(q) > 1 else np.zeros_like(clearance)
        self.schedule_source = 'estimated: own reference FK sole clearance and vertical speed'
        return ((clearance <= self.config.reference_clearance_m)
                & (np.abs(vz) <= self.config.reference_vertical_speed_m_s)), fps

    def sample(self, frame, start):
        mj, m, d = self.mj, self.model, self.data
        if not 0 <= frame < len(self.reference_contacts):
            raise ValueError(f'Reference frame out of range: {frame}')
        if start:
            self.active[:] = False
        force = np.zeros(2)
        weighted_speed = np.zeros(2)
        points = [[], []]
        wrench = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            foot_geom = int(c.geom2) if c.geom1 in self.ground else int(c.geom1) if c.geom2 in self.ground else -1
            foot = next((f for f, geoms in enumerate(self.foot_geoms) if foot_geom in geoms), None)
            if foot is None:
                continue
            mj.mj_contactForce(m, d, i, wrench)
            fn = max(0., float(wrench[0]))
            if fn <= 0:
                continue
            force[foot] += fn
            points[foot].append(np.array(c.pos[:2], copy=True))
            mj.mj_jac(m, d, self.jac, None, c.pos, int(m.geom_bodyid[foot_geom]))
            weighted_speed[foot] += fn * np.linalg.norm((self.jac @ d.qvel)[:2])
        self.active = np.where(self.active, force > self.config.force_off_N, force >= self.config.force_on_N)
        support = [p for f in range(2) if self.active[f] for p in points[f]]
        mass = m.body_mass[self.robot_ids]
        com = np.sum(d.xipos[self.robot_ids] * mass[:, None], axis=0) / mass.sum()
        margin, dim = hull_margin(com[:2], support)
        speed = np.full(2, np.nan)
        np.divide(weighted_speed, force, out=speed, where=self.active & (force > 0))
        return dict(com_xy=com[:2].copy(), com_margin_m=margin, support_dimension=dim,
                    support_points_xy=np.asarray(support).reshape(-1, 2),
                    contacts=self.active.copy(), normal_force_N=force, contact_slip_speed_m_s=speed)

    def save(self, folder, records, rows):
        folder = Path(folder)
        raw = {key: np.asarray([r[key] for r in records]) for key in records[0] if key != 'support_points_xy'}
        counts = np.asarray([len(r['support_points_xy']) for r in records])
        points = np.full((len(records), int(counts.max()), 2), np.nan)
        for i, record in enumerate(records):
            points[i, :counts[i]] = record['support_points_xy']
        raw.update(support_point_count=counts, support_points_xy=points)
        raw.update(reference_contacts=self.reference_contacts, reference_fps=self.reference_fps,
                   reference_frame=rows['reference_frame'], reset=rows['reset'], control_dt=float(self.env.dt))
        np.savez_compressed(folder / 'stability_raw.npz', **raw)
        with (folder / 'stability_timeseries.csv').open('w') as stream:
            fields = ['time_s', 'reference_frame', 'com_x_m', 'com_y_m', 'com_margin_m', 'support_dimension',
                      'left_contact', 'right_contact', 'left_force_N', 'right_force_N',
                      'left_slip_m_s', 'right_slip_m_s', 'reset_after']
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i in range(len(records)):
                writer.writerow([i * self.env.dt, rows['reference_frame'][i], *raw['com_xy'][i],
                                 raw['com_margin_m'][i], raw['support_dimension'][i], *raw['contacts'][i],
                                 *raw['normal_force_N'][i], *raw['contact_slip_speed_m_s'][i], rows['reset'][i]])
        events = recovery_events(raw['contacts'], self.reference_contacts, rows['reference_frame'], rows['reset'],
                                 float(self.env.dt), self.reference_fps, self.config)
        with (folder / 'touchdown_events.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=['step', 'time_s', 'episode', 'foot', 'reference_frame',
                                                       'matched_reference', 'matched_reference_frame'])
            writer.writeheader()
            writer.writerows(events)
        margin = raw['com_margin_m']
        supported = np.isfinite(margin)
        outside = np.maximum(-margin, 0)
        slip = raw['contact_slip_speed_m_s']
        count = sum(not e['matched_reference'] for e in events)
        summary = dict(
            unplanned_touchdown_candidates=count, unplanned_touchdown_candidates_per_min=count / (len(records) * self.env.dt / 60),
            stance_contact_slip_mean_m_s=finite_stat(slip), stance_contact_slip_p95_m_s=finite_stat(slip, 'p95'),
            com_outside_support_fraction=float(np.mean(margin[supported] < -1e-6)) if supported.any() else None,
            com_outside_distance_mean_m=finite_stat(outside), com_outside_distance_p95_m=finite_stat(outside, 'p95'),
            no_foot_support_fraction=float(np.mean(~supported)),
            degenerate_support_fraction=float(np.mean(raw['support_dimension'][supported] < 2)) if supported.any() else None,
            root_xy_error_mean_m=float(np.mean(rows['root_xy_error_m'])),
        )
        report = dict(overall=summary, config=asdict(self.config), reference_contacts_source=self.schedule_source,
                      definitions=dict(support='Convex hull of force-bearing foot-ground contact points; no swing-foot projection or buffer',
                                       com='Mass-weighted robot body CoM projected onto horizontal ground; support containment is diagnostic, not dynamic stability proof',
                                       slip='Force-weighted XY contact-point speed, conditioned on stance; rolling/pivoting can contribute',
                                       recovery='Unmatched sustained touchdown candidates relative to own reference; heuristic labels require video validation',
                                       sampling='Pre-control-step state at control rate; no reset-crossing derivatives; no-foot-support excludes ground contacts on other body parts'))
        (folder / 'stability_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
