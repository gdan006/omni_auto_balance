"""Human-motion lookahead, aligned to actual robot CoM and velocity; no future IK."""

from dataclasses import dataclass
from functools import cached_property

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import savgol_filter


def causal_velocity(com, frame, dt):
    """Use only already computed robot states, never an unprocessed robot pose."""
    if frame == 0:
        return np.zeros(3)
    if frame == 1:
        return (com[1] - com[0]) / dt
    return (3 * com[frame] - 4 * com[frame - 1] + com[frame - 2]) / (2 * dt)


def mapped_mass_weights(model, links):
    """Attach robot body mass to its nearest mapped human landmark ancestor.

    This is a proxy trajectory, not true human CoM or future robot FK. Root and
    unmapped proximal bodies use the first mapped torso/root landmark.
    """
    roots = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if len(roots) != 1:
        raise ValueError("Human lookahead requires one floating robot root")
    root = int(model.jnt_bodyid[roots[0]])
    body_to_point = {}
    for index, name in enumerate(links):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise ValueError(f"Human preview mapped body is absent: {name}")
        body_to_point.setdefault(body, index)
    weights = np.zeros(len(links))
    for body in range(1, model.nbody):
        ancestor = body
        while ancestor not in (0, root):
            ancestor = int(model.body_parentid[ancestor])
        if ancestor != root:
            continue
        owner = body
        while owner not in body_to_point and owner not in (0, root):
            owner = int(model.body_parentid[owner])
        index = body_to_point.get(owner, 0)
        weights[index] += model.body_mass[body]
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Robot mass weights for human preview are invalid")
    return weights / weights.sum()


@dataclass
class HumanMotionPreview:
    proxy: np.ndarray
    source_velocity: np.ndarray
    weights: np.ndarray
    dt: float
    velocity_time: float

    @classmethod
    def from_motion(cls, points, model, links, dt, velocity_time=0.2):
        points = np.asarray(points, dtype=float)
        if points.shape != (len(points), len(links), 3) or len(points) < 5 or not np.isfinite(points).all():
            raise ValueError("Human preview needs five finite mapped source frames (T, joints, 3)")
        if not np.isfinite([dt, velocity_time]).all() or dt <= 0 or velocity_time <= 0:
            raise ValueError("Human preview dt and velocity matching time must be positive")
        weights = mapped_mass_weights(model, links)
        proxy = np.einsum("j,tjk->tk", weights, points)
        velocity = savgol_filter(proxy, 5, 3, deriv=1, delta=dt, axis=0)
        return cls(proxy, velocity, weights, dt, velocity_time)

    @cached_property
    def curve(self):
        return CubicHermiteSpline(np.arange(len(self.proxy)) * self.dt, self.proxy, self.source_velocity)

    def forecast(self, frame, current_com, current_velocity, times):
        """Match c and dc/dt at time zero, then follow human XYZ displacement."""
        tau = np.asarray(times, dtype=float)
        source = self.curve(frame * self.dt + tau)
        mismatch = current_velocity - self.source_velocity[frame]
        return current_com + source - self.proxy[frame] + (tau * np.exp(-tau / self.velocity_time))[:, None] * mismatch

    def trajectory(self, com, frame, touchdown):
        """Private prediction with actual history and human-derived future XYZ.

        Return only the interval needed for touchdown plus derivative samples.
        Never modify robot motion, committed CoM, source data or contact timing.
        """
        if not 0 <= frame < touchdown < len(self.proxy) or len(com) != len(self.proxy):
            raise ValueError("Invalid human-preview touchdown interval")
        end = min(len(com) - 1, touchdown + 2)
        start = max(0, min(frame - 2, end - 4))
        velocity = causal_velocity(com, frame, self.dt)
        prediction = com[start : end + 1].copy()
        future = np.arange(frame + 1, end + 1)
        prediction[frame - start + 1 :] = self.forecast(frame, com[frame], velocity, (future - frame) * self.dt)
        velocities = np.zeros_like(prediction)
        velocities[frame - start] = velocity
        return prediction, velocities, frame - start, touchdown - start
