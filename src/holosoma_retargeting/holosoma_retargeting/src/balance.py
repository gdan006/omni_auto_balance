"""Frame-wise XCoM safe-region touchdown adjustment and post-IK ZMP checks.

For each frame: detect XCoM outside current support, predict its touchdown
position, choose the next foot XY position, reconstruct with IK, and recheck.
No full-clip dynamics optimization, initial-state optimization, height
reconstruction, sole projection, or independent swing-path optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, QhullError

from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src.balance_lookahead import predict_touchdown as lookahead_touchdown
from holosoma_retargeting.src.balance_vhip import predict_touchdown as vhip_touchdown

GRAVITY = 9.81


class BalanceRefinementError(RuntimeError):
    """A rejected candidate, with numeric diagnostics for the caller to save."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


def foot_side(name: str) -> int:
    lower = name.lower()
    if lower.startswith("l"):
        return 0
    if lower.startswith("r"):
        return 1
    raise ValueError(f"Cannot determine foot side from {name!r}")


def contact_mask(sequences: list[dict[str, bool]]) -> np.ndarray:
    result = np.zeros((len(sequences), 2), dtype=bool)
    for frame, values in enumerate(sequences):
        if sorted(foot_side(key) for key in values) != [0, 1]:
            raise ValueError("Contacts require one left and one right flag")
        for key, value in values.items():
            result[frame, foot_side(key)] = bool(value)
    return result


def motion_states(com: np.ndarray, dt: float, height: float | np.ndarray, model="constant_zmp", *, support_mask=None):
    """Measured-height formulas on supported frames; no support/ZMP is invented in flight."""
    if len(com) < 5 or com.shape != (len(com), 3) or not np.isfinite(com).all() or dt <= 0:
        raise ValueError("Expected at least five finite CoM samples (T, 3) and positive dt")
    supported = np.ones(len(com), dtype=bool) if support_mask is None else np.asarray(support_mask, dtype=bool)
    if supported.shape != (len(com),):
        raise ValueError("Expected one support flag per CoM frame")
    heights = np.broadcast_to(np.asarray(height, dtype=float), (len(com),))
    if not np.isfinite(heights[supported]).all() or np.any(heights[supported] <= 0):
        raise ValueError("Every supported CoM height must be positive above the ground")
    velocity = savgol_filter(com, 5, 3, deriv=1, delta=dt, axis=0)
    acceleration = savgol_filter(com, 5, 3, deriv=2, delta=dt, axis=0)
    numerator = GRAVITY + acceleration[:, 2] if model == "vhip" else GRAVITY
    stiffness = np.full(len(com), np.nan)
    np.divide(numerator, heights, out=stiffness, where=supported)
    invalid = np.flatnonzero(supported & (stiffness <= 0))
    if len(invalid):
        raise ValueError(f"VHIP requires g+ddot(c_z)>0 at frames {invalid.tolist()}; no clamping")
    omega = np.sqrt(stiffness)[:, None]
    return velocity, com[:, :2] + velocity[:, :2] / omega, com[:, :2] - acceleration[:, :2] / omega**2


def capture_point_at_touchdown(xcom: np.ndarray, zmp: np.ndarray, remaining: float, height: float):
    """Local constant-height, constant-ZMP prediction until scheduled touchdown."""
    if height <= 0 or remaining < 0:
        raise ValueError("height must be positive and remaining time nonnegative")
    predicted = zmp + np.exp(np.sqrt(GRAVITY / height) * remaining) * (xcom - zmp)
    if not np.isfinite(predicted).all():
        raise ValueError("Touchdown prediction is nonfinite; check state and remaining time")
    return predicted


def sole_polygon(points: np.ndarray, margin: float) -> np.ndarray:
    """Inset each edge of a convex XY footprint by exactly ``margin`` metres."""
    try:
        hull = ConvexHull(points[:, :2])
    except QhullError as exc:
        raise ValueError("Each sole requires three non-collinear marker links") from exc
    vertices = points[hull.vertices, :2]
    if margin == 0:
        return vertices.copy()
    # Clip the polygon against its original inward-offset half-spaces. Scaling
    # about the centroid would inset different edges by different distances.
    for equation in hull.equations:
        clipped = []
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            a = float(equation[:2] @ start + equation[2] + margin)
            b = float(equation[:2] @ end + equation[2] + margin)
            if a <= 0:
                clipped.append(start)
            if (a <= 0) != (b <= 0):
                clipped.append(start + a / (a - b) * (end - start))
        vertices = np.asarray(clipped, dtype=float).reshape(-1, 2)
        if len(vertices) < 3:
            break
    area = (
        0.0
        if len(vertices) < 3
        else abs(
            float(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) - vertices[:, 1] * np.roll(vertices[:, 0], -1)))
        )
    )
    if area < 1e-14:
        raise ValueError("support_margin leaves an empty sole polygon")
    return vertices


def project_support(point: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the closed convex support polygon."""
    hull = ConvexHull(vertices)
    if np.max(hull.equations[:, :2] @ point + hull.equations[:, 2]) <= 1e-12:
        return np.asarray(point, dtype=float).copy()
    starts = vertices[hull.vertices]
    edges = np.roll(starts, -1, axis=0) - starts
    fraction = np.clip(np.sum((point - starts) * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
    candidates = starts + fraction[:, None] * edges
    return candidates[np.argmin(np.sum((candidates - point) ** 2, axis=1))].copy()


def outside_support(point: np.ndarray, vertices: np.ndarray) -> float:
    """Euclidean distance; zero inside the current XY support hull."""
    return float(np.linalg.norm(point - project_support(point, vertices)))


@dataclass
class ContactPhase:
    side: int
    start: int
    end: int
    points: np.ndarray
    polygon: np.ndarray


@dataclass
class BalanceTarget:
    com: np.ndarray | None
    feet: np.ndarray
    contacts: np.ndarray
    track_swing: bool = True
    track_xy_sides: np.ndarray | None = None  # Hard XY tracking for an accepted foot plan only.
    soft_xy_sides: np.ndarray | None = None
    landing_z_sides: np.ndarray | None = None
    relative_stance: bool = False  # Original Omni per-marker XY window against q_t_last.
    fixed_stance_center: bool = False  # Keep the landing centre, permit in-place yaw.
    soft_z_sides: np.ndarray | None = None  # Smooth descent; never force a scheduled airborne touchdown.
    stance_center_xy_only: bool = False  # Opt-in: centre XY anchor, ground witness supplied separately.
    exact_stance_center_xy: bool = False  # Opt-in: equality to achieved touchdown XY, not a +/- tracking window.
    exact_stance_center_sides: np.ndarray | None = None  # Scope equality to corrected touchdowns only.


def source_foot_sides(names):
    """Map only source ankle/foot/toe points; never translate knees or the pelvis."""
    result = np.full(len(names), -1, dtype=int)
    for i, name in enumerate(names):
        lower = name.lower()
        if any(part in lower for part in ("ankle", "foot", "toe")):
            result[i] = foot_side(name)
    if not all(np.any(result == side) for side in (0, 1)):
        raise ValueError("Source mesh balance needs mapped foot/ankle/toe points for both feet")
    return result


def shifted_source_vertices(vertices, point_sides, xy_offsets):
    """Apply an absolute XY correction to a copy of the immutable human source."""
    if np.shape(xy_offsets) != (2, 2) or not np.isfinite(xy_offsets).all():
        raise ValueError("Expected finite left/right XY source offsets (2, 2)")
    result = vertices.copy()
    for side in (0, 1):
        indices = np.flatnonzero(point_sides == side)
        result[indices, :2] += xy_offsets[side]
    return result


@dataclass
class FootPlacementUpdate:
    phase_index: int
    touchdown: int
    predicted_xcom: np.ndarray
    ideal_position: np.ndarray
    position: np.ndarray
    shift: np.ndarray
    targets: np.ndarray
    current_error: np.ndarray
    touchdown_projection: np.ndarray
    ideal_shift: np.ndarray


class RobotBalanceKinematics:
    """Robot subtree properties, excluding independent objects."""

    def __init__(self, model: mujoco.MjModel, foot_links: list[str]):
        self.model = model
        self.data = mujoco.MjData(model)
        roots = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
        if not len(roots) or model.jnt_qposadr[roots[0]] != 0:
            raise ValueError("A floating robot root at qpos[0:7] is required")
        self.root = int(model.jnt_bodyid[roots[0]])
        self.foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_links]
        if any(body < 0 for body in self.foot_ids):
            raise ValueError("A configured sole marker is absent from the model")
        self.marker_heights = np.zeros(len(self.foot_ids))
        for marker, body in enumerate(self.foot_ids):
            spheres = np.flatnonzero(
                (model.geom_bodyid == body)
                & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE))
                & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
            )
            if len(spheres):
                if np.max(np.abs(model.geom_pos[spheres])) > 1e-8:
                    raise ValueError("Sole sphere geometry must be centered at its marker origin")
                self.marker_heights[marker] = float(np.max(model.geom_size[spheres, 0]))

    def forward(self, q):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        return self.data.subtree_com[self.root].copy(), self.data.xpos[self.foot_ids].copy()

    def trajectory(self, qpos):
        samples = [self.forward(q) for q in qpos]
        return np.array([value[0] for value in samples]), np.array([value[1] for value in samples])

    def com_jacobian(self, q, indices):
        com, _ = self.forward(q)
        jac_velocity = np.zeros((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac_velocity, self.root)
        transform = np.empty((self.model.nv, len(indices)))
        for col, index in enumerate(indices):
            perturbed = q.copy()
            perturbed[index] += 1e-7
            mujoco.mj_normalizeQuat(self.model, perturbed)
            tangent = np.empty(self.model.nv)
            mujoco.mj_differentiatePos(self.model, tangent, 1e-7, q, perturbed)
            transform[:, col] = tangent
        return com, jac_velocity @ transform


class BalanceSchedule:
    """Known contact timing; stance shapes/Z stay exactly as in the nominal clip."""

    def __init__(self, feet, contacts, sides, cfg, marker_heights=None, *, allow_flight=False):
        if feet.ndim != 3 or feet.shape[2] != 3 or contacts.shape != (len(feet), 2):
            raise ValueError("Expected feet (T, markers, 3) and contacts (T, 2)")
        if len(feet) < 5 or not np.isfinite(feet).all():
            raise ValueError("Expected at least five finite foot samples")
        if sides.shape != (feet.shape[1],) or set(sides) != {0, 1}:
            raise ValueError("Expected side labels 0/1 for each marker")
        self.contacts, self.sides, self.cfg = contacts.copy(), sides, cfg
        self.marker_heights = np.zeros(feet.shape[1]) if marker_heights is None else np.asarray(marker_heights)
        if self.marker_heights.shape != (feet.shape[1],) or not np.isfinite(self.marker_heights).all():
            raise ValueError("Invalid sole marker heights")
        if np.any(self.marker_heights < 0):
            raise ValueError("Marker heights must be nonnegative")
        # Only repair the legacy detector's undefined first-frame flags. A tilted
        # sole can touch via one edge; do not flatten or translate its pose.
        if not self.contacts[0].any():
            for side in range(2):
                markers = sides == side
                error = feet[0, markers, 2] - cfg.ground_height - self.marker_heights[markers]
                self.contacts[0, side] = self.contacts[1, side] and np.min(np.abs(error)) <= cfg.plane_tolerance
        missing = np.flatnonzero(~self.contacts.any(axis=1))
        if missing.size and not allow_flight:
            raise ValueError(f"Các frame không có chân trụ: {missing.tolist()}")
        self.supported = self.contacts.any(axis=1)
        self.phase_ids = np.full(self.contacts.shape, -1, dtype=int)
        self.phases = []
        self.base_feet = feet.copy()
        for side in range(2):
            markers = sides == side
            if markers.sum() < 3:
                raise ValueError("Each foot needs at least three sole markers")
            changes = np.diff(np.r_[False, self.contacts[:, side], False].astype(int))
            for begin, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                points = feet[begin, markers].copy()
                distance = np.min(np.abs(points[:, 2] - cfg.ground_height - self.marker_heights[markers]))
                if distance > cfg.plane_tolerance:
                    raise ValueError(
                        f"No nominal sole marker near ground: foot={side}, frame={begin}, "
                        f"distance={distance:.6f} m. The algorithm will not project the foot onto the floor."
                    )
                phase = ContactPhase(side, int(begin), int(stop - 1), points, sole_polygon(points, cfg.support_margin))
                self.phase_ids[begin:stop, side] = len(self.phases)
                self.phases.append(phase)
                for frame in range(begin, stop):
                    self.base_feet[frame, markers] = points
        self.correction_weights = np.zeros((len(feet), 2, len(self.phases)))
        for side in range(2):
            indices = [j for j, phase in enumerate(self.phases) if phase.side == side]
            for frame in range(len(feet)):
                active = self.phase_ids[frame, side]
                if active >= 0:
                    self.correction_weights[frame, side, active] = 1
                    continue
                previous = next((j for j in reversed(indices) if self.phases[j].end < frame), None)
                following = next((j for j in indices if self.phases[j].start > frame), None)
                begin = self.phases[previous].end if previous is not None else 0
                end = self.phases[following].start if following is not None else len(feet) - 1
                fraction = (frame - begin) / max(end - begin, 1)
                blend = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
                if previous is not None:
                    self.correction_weights[frame, side, previous] = 1 - blend
                if following is not None:
                    self.correction_weights[frame, side, following] = blend
                elif previous is not None:
                    self.correction_weights[frame, side, previous] = 1

    def foot_targets(self, shifts):
        targets = self.base_feet.copy()
        for side in range(2):
            targets[:, self.sides == side, :2] += (self.correction_weights[:, side] @ shifts)[:, None, :]
        return targets

    def support_vertices(self, frame, shifts):
        if not self.supported[frame]:
            return np.empty((0, 2))
        points = np.vstack([self.phases[j].points[:, :2] + shifts[j] for j in self.phase_ids[frame] if j >= 0])
        return sole_polygon(points, self.cfg.support_margin)

    def actual_support(self, frame, feet):
        if not self.supported[frame]:
            return np.empty((0, 2))
        points = feet[self.contacts[frame, self.sides]]
        return sole_polygon(points, self.cfg.support_margin)

    def candidate_template(self, frame, phase_index, shifts, targets, actual_feet):
        """Affine remaining-swing template: XY = zero_target + coefficient * shift."""
        phase = self.phases[phase_index]
        if phase.start <= frame:
            raise ValueError("Cannot move a foot that has already touched down")
        next_phase = min((p.start, j) for j, p in enumerate(self.phases) if p.start > frame)[1]
        if phase_index != next_phase:
            raise ValueError("Only the next scheduled touchdown may be adjusted")
        markers = self.sides == phase.side
        zero_shifts = shifts.copy()
        zero_shifts[phase_index] = 0
        zero = targets.copy()
        zero[frame:, markers] = self.foot_targets(zero_shifts)[frame:, markers]
        coefficient = self.correction_weights[:, phase.side, phase_index].copy()
        coefficient[:frame] = 0
        # A source-derived nominal anchor may differ from the actual current
        # stance. Never pull a planted foot back to that source anchor while
        # optimizing its NEXT touchdown. Lock both current stance feet to their
        # actual poses, through the remainder of their current contact phases.
        for side in (0, 1):
            active = self.phase_ids[frame, side]
            if active < 0:
                continue
            stance_markers = self.sides == side
            stop = self.phases[active].end + 1
            zero[frame:stop, stance_markers] = actual_feet[stance_markers]
            if side == phase.side:
                coefficient[frame:stop] = 0
        previous = [p.end for p in self.phases if p.side == phase.side and p.end < phase.start]
        begin = max(frame, max(previous, default=0))
        offset = (zero[begin, markers, :2] - self.base_feet[begin, markers, :2]).mean(axis=0)
        if begin == frame and not self.contacts[frame, phase.side]:
            offset = (actual_feet[markers, :2] - self.base_feet[frame, markers, :2]).mean(axis=0)
        for k in range(begin, phase.start + 1):
            if k == begin and self.contacts[k, phase.side]:
                coefficient[k] = 0
                continue  # The last sample of the current stance is still locked.
            fraction = (k - begin) / (phase.start - begin)
            blend = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
            zero[k, markers, :2] = self.base_feet[k, markers, :2] + (1 - blend) * offset
            coefficient[k] = blend
        if begin == frame and not self.contacts[frame, phase.side]:
            zero[frame, markers] = actual_feet[markers]
        return zero, coefficient


class BalancePlanner:
    """Project predicted XCoM onto the next nominal sole's safe region; no b_des."""

    def __init__(self, schedule: BalanceSchedule, cfg: BalanceConfig):
        self.schedule, self.cfg = schedule, cfg

    def propose(self, frame, com, velocity, zmp, actual_feet, shifts, targets, pending_phase=None):  # noqa: PLR0917
        cfg, schedule = self.cfg, self.schedule
        height = float(com[frame, 2] - cfg.ground_height)
        xi = com[frame, :2] + velocity[frame, :2] / np.sqrt(GRAVITY / height)
        current_error = xi - project_support(xi, schedule.actual_support(frame, actual_feet))
        if np.linalg.norm(current_error) <= cfg.xcom_trigger_threshold and pending_phase is None:
            return None
        upcoming = [(p.start, j) for j, p in enumerate(schedule.phases) if p.start > frame]
        if not upcoming:
            raise RuntimeError(f"Frame {frame}: XCoM outside support, but no future touchdown is available")
        touchdown, index = min(upcoming)
        if pending_phase is not None and pending_phase != index:
            raise ValueError("Only the next scheduled touchdown may be adjusted")
        phase = schedule.phases[index]
        if cfg.touchdown_predictor == "lookahead":
            predicted = lookahead_touchdown(com, velocity, touchdown, cfg.ground_height)
        elif cfg.touchdown_predictor == "vhip":
            predicted = vhip_touchdown(com, velocity, frame, touchdown, 1 / cfg.fps, cfg.ground_height)
        else:
            predicted = capture_point_at_touchdown(xi, zmp[frame], (touchdown - frame) / cfg.fps, height)
        nominal = phase.points[:, :2].mean(axis=0)
        projection = project_support(predicted, phase.polygon)
        ideal_shift = predicted - projection
        ideal = nominal + ideal_shift
        shift = cp.Variable(2)
        position = nominal + shift
        zero, coefficient = schedule.candidate_template(frame, index, shifts, targets, actual_feet)
        constraints = [
            cp.norm(shift, 2) <= cfg.max_step_adjustment,
            cp.norm(position - com[touchdown, :2], 2) <= cfg.max_leg_reach_xy,
        ]
        markers = schedule.sides == phase.side
        for k in range(frame + 1, touchdown + 1):
            if schedule.contacts[k, phase.side] and schedule.contacts[k - 1, phase.side]:
                continue
            changes = zero[k, markers] - zero[k - 1, markers]
            weight = coefficient[k] - coefficient[k - 1]
            constraints.extend(
                cp.norm(cp.hstack([step[:2] + weight * shift, step[2]]), 2) <= cfg.max_swing_speed / cfg.fps
                for step in changes
            )
        objective = cp.sum_squares(shift - ideal_shift)
        problem = cp.Problem(cp.Minimize(objective), constraints)
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError as exc:
            raise RuntimeError(
                f"Frame {frame}, touchdown {touchdown}: placement solver failed; constraints unchanged"
            ) from exc
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(
                f"Frame {frame}, touchdown {touchdown}: foot-placement constraints infeasible. "
                "Initial state, contact timing, nominal swing shape and limits were not changed."
            )
        if (
            shift.value is None
            or not np.isfinite(shift.value).all()
            or any(np.max(constraint.violation()) > 1e-6 for constraint in constraints)
        ):
            raise RuntimeError(f"Frame {frame}, touchdown {touchdown}: placement solver returned an invalid candidate")
        candidate = zero.copy()
        candidate[:, markers, :2] += coefficient[:, None, None] * shift.value[None, None, :]
        return FootPlacementUpdate(
            index,
            touchdown,
            predicted,
            ideal,
            position.value,
            shift.value,
            candidate,
            current_error,
            projection,
            ideal_shift,
        )


def balance_errors(  # noqa: PLR0917
    com,
    feet,
    targets,
    schedule,
    cfg,
    frame,
    end,
    phase_index=None,
    *,
    relative_stance_tolerance=None,
    fixed_stance_center=False,
):
    """Check reconstructed ZMP and stance anchors; never equate planned with actual state."""
    supported = schedule.contacts.any(axis=1)
    _, xi, zmp = motion_states(
        com, 1 / cfg.fps, com[:, 2] - cfg.ground_height, model=cfg.touchdown_predictor, support_mask=supported
    )
    zmp_violation = 0.0
    contact_error = 0.0
    swing_speed_violation = 0.0
    for k in range(frame, end + 1):
        if not supported[k]:
            continue
        zmp_violation = max(zmp_violation, outside_support(zmp[k], schedule.actual_support(k, feet[k])))
        stance = schedule.contacts[k, schedule.sides]
        if fixed_stance_center:
            for side in (0, 1):
                mask = (schedule.sides == side) & stance
                if mask.any():
                    contact_error = max(
                        contact_error,
                        float(np.max(np.abs(feet[k, mask].mean(axis=0) - targets[k, mask].mean(axis=0)))),
                        float(np.max(np.abs(feet[k, mask, 2] - targets[k, mask, 2]))),
                    )
        elif relative_stance_tolerance is not None:
            if k > 0 and np.isfinite(relative_stance_tolerance):
                continuing = stance & schedule.contacts[k - 1, schedule.sides]
                contact_error = max(
                    contact_error,
                    float(np.max(np.abs(feet[k, continuing, :2] - feet[k - 1, continuing, :2]), initial=0)),
                )
        else:
            contact_error = max(contact_error, float(np.max(np.abs(feet[k, stance] - targets[k, stance]), initial=0)))
        if k > frame and supported[k - 1]:
            swinging = ~(schedule.contacts[k, schedule.sides] & schedule.contacts[k - 1, schedule.sides])
            speed = np.linalg.norm(feet[k, swinging] - feet[k - 1, swinging], axis=1) * cfg.fps
            swing_speed_violation = max(swing_speed_violation, float(np.max(speed, initial=0)) - cfg.max_swing_speed)
    capture_error = 0.0
    if phase_index is not None:
        phase = schedule.phases[phase_index]
        polygon = sole_polygon(feet[phase.start, schedule.sides == phase.side], cfg.support_margin)
        capture_error = outside_support(xi[phase.start], polygon)
    return {
        **({"contact_tolerance": relative_stance_tolerance} if relative_stance_tolerance is not None else {}),
        "capture_error": capture_error,
        "zmp_violation": zmp_violation,
        "contact_error": contact_error,
        "swing_speed_violation": max(0.0, swing_speed_violation),
    }


def balance_converged(errors, cfg):
    return (
        errors["capture_error"] <= cfg.xcom_tolerance
        and errors["zmp_violation"] <= cfg.zmp_tolerance
        and errors["contact_error"] <= errors.get("contact_tolerance", cfg.contact_tolerance) * 1.1
        and errors["swing_speed_violation"] <= 1e-3
        and errors.get("kinematic_violation", 0) <= 1e-5
    )


def balance_window_diagnostics(com, feet, schedule, cfg, *, frame, end):
    """Locate a real ZMP violation without clipping it or changing acceptance."""
    _, xi, zmp = motion_states(com, 1 / cfg.fps, com[:, 2] - cfg.ground_height, model=cfg.touchdown_predictor)
    frames = np.arange(frame, end + 1)
    zmp_error = np.array([zmp[k] - project_support(zmp[k], schedule.actual_support(k, feet[k])) for k in frames])
    worst = int(frames[np.argmax(np.linalg.norm(zmp_error, axis=1))])
    return {
        "balance_com": com,
        "balance_feet": feet,
        "balance_xcom": xi,
        "balance_zmp": zmp,
        "balance_checked_frames": frames,
        "balance_checked_zmp_safe_error": zmp_error,
        "balance_worst_zmp_frame": worst,
        "balance_current_zmp_violation": outside_support(zmp[frame], schedule.actual_support(frame, feet[frame])),
    }
