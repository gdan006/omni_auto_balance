"""Forward-first scalar SOCP foot search with area-expanding angular fallback."""

import json
import logging
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import contact_mask, foot_side, outside_support, project_support, sole_polygon
from holosoma_retargeting.src.balance_com_hull_double_support import CoMHullDoubleSupportRetargeter, preferred_side
from holosoma_retargeting.src.balance_human_preview import causal_velocity
from holosoma_retargeting.src.foot_placement_overlay import contact_phases

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForwardCenterConfig:
    angular_fallback: bool = True
    """After a failed forward candidate, try area-expanding directions on the same budget."""
    fallback_angles_deg: tuple[float, ...] = (15.0, 30.0, 45.0)
    preferred_max_shift: float = 0.60
    center_tolerance: float = 0.02
    center_weight: float = 0.0
    outside_weight: float = 10.0
    shift_weight: float = 0.001
    min_speed: float = 0.01

    def __post_init__(self):
        if not np.isfinite(self.center_weight) or self.center_weight < 0:
            raise ValueError("Center weight must be finite and nonnegative")
        if any(
            not np.isfinite(value) or value <= 0
            for name, value in vars(self).items()
            if name not in ("center_weight", "angular_fallback", "fallback_angles_deg")
        ):
            raise ValueError("Forward-search parameters must be finite and positive")
        angles = self.fallback_angles_deg
        if not angles or any(not np.isfinite(value) or not 0 < value < 90 for value in angles):
            raise ValueError("Fallback angles must be finite, positive and less than 90 degrees")
        if tuple(sorted(set(angles))) != tuple(angles):
            raise ValueError("Fallback angles must be distinct and increasing")


def polygon_centroid(polygon):
    """Area centroid, not a mean of sole markers or hull vertices."""
    points = np.asarray(polygon, dtype=float)
    following = np.roll(points, -1, axis=0)
    cross = points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]
    area_twice = float(cross.sum())
    if abs(area_twice) < 1e-12:
        raise ValueError("Hull has no area centroid")
    return np.sum((points + following) * cross[:, None], axis=0) / (3 * area_twice)


def polygon_area(polygon):
    points = np.asarray(polygon)
    following = np.roll(points, -1, axis=0)
    return float(abs(np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1])) / 2)


def area_expanding_directions(direction, stance, moving, angles, probe):
    """Forward first; then outward 15/30/45 degrees, followed by their opposites.

    Ranking uses geometry only, with no extra SOCP/IK solves. Probe translations
    are never committed as poses. Every actual candidate still passes IK/FK.
    """
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return [dict(angle_deg=0.0, direction=direction.copy(), probe_area=0.0)]
    direction = direction / norm
    normal = np.array([-direction[1], direction[0]])

    def candidate(angle):
        radians = np.deg2rad(angle)
        ray = np.cos(radians) * direction + np.sin(radians) * normal
        shifted = moving.copy()
        shifted[:, :2] += probe * ray
        area = polygon_area(sole_polygon(np.vstack([stance, shifted]), 0.0))
        return dict(angle_deg=float(angle), direction=ray, probe_area=area)

    favored, opposite = [], []
    for angle in angles:
        positive, negative = candidate(angle), candidate(-angle)
        first, second = (positive, negative) if positive["probe_area"] >= negative["probe_area"] else (negative, positive)
        favored.append(first)
        opposite.append(second)
    return [candidate(0)] + favored + opposite


def placement_improves(candidate, previous, angular_fallback):
    if candidate["merit"] < previous["merit"] - 1e-9:
        return True
    return bool(
        angular_fallback
        and abs(candidate["merit"] - previous["merit"]) <= 1e-9
        and candidate["hull_area"] > previous["hull_area"] + 1e-9
    )


def center_metrics(com, feet, cfg):
    polygon = sole_polygon(feet, 0.0)
    center = polygon_centroid(polygon)
    outside = outside_support(np.asarray(com)[:2], polygon)
    error = float(np.linalg.norm(np.asarray(com)[:2] - center))
    return dict(
        distance=float(outside),
        center=center.tolist(),
        center_error=error,
        merit=cfg.outside_weight * outside**2 + cfg.center_weight * error**2,
        hull_area=polygon_area(polygon),
    )


def forward_direction(nominal_com, frame, feet, fps, cfg, *, current_com=None):
    """Follow nominal CoM velocity; no arbitrary world-X choice at near-zero speed."""
    velocity = causal_velocity(nominal_com, frame, 1 / fps)[:2]
    if np.linalg.norm(velocity) >= cfg.min_speed:
        return velocity / np.linalg.norm(velocity), "nominal_com_velocity"
    future = min(len(nominal_com) - 1, frame + 5)
    displacement = nominal_com[future, :2] - nominal_com[frame, :2]
    if future > frame and np.linalg.norm(displacement) >= cfg.min_speed * (future - frame) / fps:
        return displacement / np.linalg.norm(displacement), "nominal_com_lookahead"
    position = nominal_com[frame] if current_com is None else current_com
    delta = position[:2] - polygon_centroid(sole_polygon(feet, 0.0))
    if np.linalg.norm(delta) > 1e-9:
        return delta / np.linalg.norm(delta), "stationary_center_to_com"
    return np.zeros(2), "stationary_at_center"


def ray_allowance(position, origin, direction, radius):
    """Maximum nonnegative advance on a ray inside the phase displacement disk."""
    offset = np.asarray(position) - origin
    b = float(offset @ direction)
    discriminant = b * b + radius * radius - float(offset @ offset)
    if discriminant < 0:
        return 0.0
    upper = -b + np.sqrt(discriminant)
    return max(0.0, float(upper))


def find_forward_shift(point, stance, moving, direction, max_advance, cfg, trust_radius=0.05, fd_step=0.001):
    """Nine geometric seeds plus one scalar SOCP update per alternating attempt."""

    def evaluate(advance):
        translated = moving.copy()
        translated[:, :2] += advance * direction
        polygon = sole_polygon(np.vstack([stance, translated]), 0.0)
        point_xy = np.asarray(point)[:2]
        outside = point_xy - project_support(point_xy, polygon)
        centroid_error = polygon_centroid(polygon) - point_xy
        residual = np.r_[np.sqrt(cfg.outside_weight) * outside, np.sqrt(cfg.center_weight) * centroid_error]
        return residual, float(residual @ residual + cfg.shift_weight * advance**2)

    if max_advance <= 1e-8 or np.linalg.norm(direction) < 1e-9:
        return np.zeros(2), dict(advance=0.0, reason="no_forward_search_interval")
    samples = np.linspace(0, max_advance, 9)
    scored = [(float(value), *evaluate(float(value))) for value in samples]
    advance, residual, score = min(scored, key=lambda row: row[2])
    baseline_score = scored[0][2]
    low, high = max(0.0, advance - fd_step), min(max_advance, advance + fd_step)
    status = "no_derivative_interval"
    if high > low:
        jacobian = (evaluate(high)[0] - evaluate(low)[0]) / (high - low)
        delta = cp.Variable()
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(residual + jacobian * delta) + cfg.shift_weight * cp.square(advance + delta)),
            [advance + delta >= 0, advance + delta <= max_advance, cp.abs(delta) <= trust_radius],
        )
        try:
            problem.solve(solver=cp.CLARABEL)
            status = str(problem.status)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and delta.value is not None:
                candidate = float(advance + delta.value)
                if np.isfinite(candidate) and -1e-7 <= candidate <= max_advance + 1e-7:
                    candidate = float(np.clip(candidate, 0, max_advance))
                    candidate_residual, candidate_score = evaluate(candidate)
                    if candidate_score < score:
                        advance, residual, score = candidate, candidate_residual, candidate_score
        except cp.error.SolverError as exc:
            status = str(exc)
    if score >= baseline_score - 1e-10:
        advance = 0.0
    return advance * direction, dict(
        advance=advance, max_advance=max_advance, status=status, objective=score, baseline_objective=baseline_score
    )


class ForwardCenterRetargeter(CoMHullDoubleSupportRetargeter):
    def __init__(self, *args, forward_center=None, **kwargs):
        self.forward_center = forward_center or ForwardCenterConfig()
        super().__init__(*args, **kwargs)
        if self.forward_center.preferred_max_shift < self.com_hull.max_shift:
            raise ValueError("Preferred-foot range must not be smaller than the other-foot range")

    def _planning_metrics(self, com, feet, cfg):
        return center_metrics(com, feet, cfg)

    def _planning_shift(self, *args):
        return find_forward_shift(*args)

    def _planning_area_proposal_allowed(self):
        return True

    def _refine_double_support(self, motion, metadata, contexts, sequences, locked, nominal, original):
        cfg = self.forward_center
        contacts = contact_mask(sequences)
        sides = np.array([foot_side(name) for name in self.foot_links])
        nominal_omni = np.asarray(metadata.get("qpos_before_balance", motion)).copy()
        nominal_com, _ = self._balance_kinematics.trajectory(nominal_omni)
        com, feet = self._balance_kinematics.trajectory(motion)
        reference = metadata["balance_feet_before"].copy()
        phases = contact_phases(contacts)
        ids = np.full((len(motion), 2), -1, dtype=int)
        origins, phase_limits = {}, {}
        for index, (side, start, stop) in enumerate(phases):
            ids[start : stop + 1, side] = index
            origins[index] = feet[start, sides == side, :2].mean(axis=0).copy()
            phase_limits[index] = self.com_hull.max_shift
        changed = np.zeros(len(motion), dtype=bool)
        accepted_frames = np.asarray(metadata.get("balance_com_hull_changed_frames", changed), dtype=bool).copy()
        triggered = np.zeros(len(motion), dtype=bool)
        fallback = np.zeros(len(motion), dtype=bool)
        failures, events = [], []
        tolerance = getattr(self, '_planning_containment_tolerance', self.com_hull.containment_tolerance)

        def reached(metrics):
            return metrics["distance"] <= tolerance and (
                cfg.center_weight == 0 or metrics["center_error"] <= cfg.center_tolerance
            )

        for frame in np.flatnonzero(contacts.all(axis=1)):
            frame = int(frame)
            support = getattr(self, "_current_support_contacts", None)
            if support is not None and not support(feet[frame], contacts[frame]).all():
                events.append(dict(frame=frame, accepted=False, reason="no_ground_witness_for_current_hull", attempts=[]))
                continue
            initial = self._planning_metrics(com[frame], feet[frame], cfg)
            if reached(initial):
                continue
            triggered[frame] = True
            priority = preferred_side(contacts, frame)
            phase_limits[ids[frame, priority]] = cfg.preferred_max_shift
            direction, direction_source = forward_direction(
                nominal_com, frame, feet[frame], self.balance.fps, cfg, current_com=com[frame]
            )
            best_pose, best_com, best_feet = motion[frame].copy(), com[frame].copy(), feet[frame].copy()
            best = initial
            caps = {}
            direction_failures = {0: 0, 1: 0}
            fans = {
                side: area_expanding_directions(
                    direction, best_feet[sides != side], best_feet[sides == side],
                    cfg.fallback_angles_deg if cfg.angular_fallback else (), self.com_hull.trust_radius,
                ) for side in (0, 1)
            }
            event = dict(
                frame=frame,
                priority_side=priority,
                direction=direction.tolist(),
                direction_source=direction_source,
                initial=initial,
                accepted=False,
                attempts=[],
            )
            for attempt in range(self.double_support.max_attempts):
                if reached(best):
                    break
                side = (priority + attempt) % 2
                mask = sides == side
                ray_index = min(direction_failures[side], len(fans[side]) - 1)
                ray = fans[side][ray_index]
                search_direction = ray["direction"]
                cap_key = (side, ray_index)
                maximum = min(
                    caps.get(cap_key, cfg.preferred_max_shift),
                    ray_allowance(
                        best_feet[mask, :2].mean(axis=0),
                        origins[ids[frame, side]],
                        search_direction,
                        phase_limits[ids[frame, side]],
                    ),
                )
                shift, geometry = self._planning_shift(
                    best_com,
                    best_feet[~mask],
                    best_feet[mask],
                    search_direction,
                    maximum,
                    cfg,
                    self.com_hull.trust_radius,
                    self.com_hull.fd_step,
                )
                # On a flat distance plateau, widening the actual hull can
                # enable the following alternating step. Do not accept an
                # area-only proposal unless geometry and FK both stay no worse.
                if self._planning_area_proposal_allowed() and cfg.angular_fallback and ray_index > 0 and np.linalg.norm(shift) <= 1e-7:
                    area_shift = min(maximum, self.com_hull.trust_radius) * search_direction
                    area_feet = best_feet.copy()
                    area_feet[mask, :2] += area_shift
                    area_metrics = self._planning_metrics(best_com, area_feet, cfg)
                    if placement_improves(area_metrics, best, True) and area_metrics["distance"] <= best["distance"] + 1e-7:
                        shift = area_shift
                        geometry.update(
                            advance=float(np.linalg.norm(shift)), reason="area_expansion_on_distance_plateau",
                            objective=area_metrics["merit"] + cfg.shift_weight * float(shift @ shift),
                        )
                record = dict(
                    attempt=attempt + 1, side=side, shift=shift.tolist(), geometry=geometry, accepted=False,
                    direction=search_direction.tolist(), angle_deg=ray["angle_deg"],
                    direction_probe_area=ray["probe_area"],
                )
                if np.linalg.norm(shift) <= 1e-7:
                    record["reason"] = "no_improving_forward_shift"
                    direction_failures[side] += int(cfg.angular_fallback)
                    event["attempts"].append(record)
                    LOGGER.info(
                        "FORWARD-CENTER frame=%d attempt=%d/%d side=%d angle=%.1f: no improving shift",
                        frame, attempt + 1, self.double_support.max_attempts, side, ray["angle_deg"],
                    )
                    continue
                goals = best_feet.copy()
                goals[mask, :2] += shift
                goals[:, 2] = feet[frame, :, 2]
                hard = contacts[frame].copy()
                hard[side] = False
                soft = np.zeros(2, dtype=bool)
                soft[side] = True
                try:
                    candidate, candidate_com, candidate_feet = self._ds_solve_pose(
                        frame,
                        best_pose,
                        best_pose,
                        goals,
                        hard,
                        soft,
                        reference[frame],
                        contexts,
                        contacts,
                        locked,
                        nominal,
                        original,
                        side,
                    )
                    for foot in (0, 1):
                        total = candidate_feet[sides == foot, :2].mean(axis=0) - origins[ids[frame, foot]]
                        if np.linalg.norm(total) > phase_limits[ids[frame, foot]] + tolerance:
                            raise RuntimeError("actual foot displacement exceeds phase search limit")
                    actual = self._planning_metrics(candidate_com, candidate_feet, cfg)
                    record["actual"] = actual
                    if actual["distance"] > max(tolerance, best["distance"]) + 1e-7:
                        raise RuntimeError("post-IK containment became worse")
                    if not placement_improves(actual, best, cfg.angular_fallback):
                        raise RuntimeError("post-IK center/containment objective did not improve")
                    area_only = actual["merit"] >= best["merit"] - 1e-9
                    best_pose, best_com, best_feet, best = candidate, candidate_com, candidate_feet, actual
                    record.update(
                        accepted=True,
                        reason=("contained" if cfg.center_weight == 0 else "centered") if reached(best)
                        else "expanded_area_at_equal_distance" if area_only else "improved",
                    )
                except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                    record["reason"] = str(exc)
                    # Shrink only this ray; a different angle keeps its own range.
                    caps[cap_key] = min(caps.get(cap_key, cfg.preferred_max_shift), np.linalg.norm(shift) / 2)
                if not record["accepted"]:
                    direction_failures[side] += int(cfg.angular_fallback)
                event["attempts"].append(record)
                LOGGER.info(
                    "FORWARD-CENTER frame=%d attempt=%d/%d side=%d angle=%.1f accepted=%s outside=%.6f hull_area=%.6f",
                    frame,
                    attempt + 1,
                    self.double_support.max_attempts,
                    side,
                    ray["angle_deg"],
                    record["accepted"],
                    best["distance"],
                    best["hull_area"],
                )
            if placement_improves(best, initial, cfg.angular_fallback):
                frame_failures, successes = [], []
                motion, goals_log, end = self._ds_propagate(
                    motion,
                    feet,
                    frame,
                    best_pose,
                    best_feet,
                    reference,
                    contexts,
                    contacts,
                    locked,
                    nominal,
                    original,
                    phases,
                    ids,
                    fallback_motion=nominal_omni,
                    accepted_frames=accepted_frames,
                    failures=frame_failures,
                    successful_frames=successes,
                )
                com, feet = self._balance_kinematics.trajectory(motion)
                for k, goal in goals_log.items():
                    metadata["balance_foot_targets"][k] = goal
                changed[successes] = accepted_frames[successes] = True
                fallback[successes] = False
                for failure in frame_failures:
                    if failure["fallback"] == "original_omni":
                        fallback[failure["frame"]] = True
                failures.extend(frame_failures)
                event.update(
                    accepted=True,
                    final=best,
                    propagation_end=end,
                    propagation_failed_frames=[failure["frame"] for failure in frame_failures],
                    reason=("contained" if cfg.center_weight == 0 else "centered")
                    if reached(best)
                    else ("improved_not_contained" if cfg.center_weight == 0 else "improved_not_centered"),
                )
            else:
                event.update(final=initial, reason="no_accepted_forward_center_candidate")
            events.append(event)
        distances = np.full(len(motion), np.nan)
        centers = np.full(len(motion), np.nan)
        for frame in np.flatnonzero(contacts.all(axis=1)):
            support = getattr(self, "_current_support_contacts", None)
            if support is not None and not support(feet[frame], contacts[frame]).all():
                continue
            metrics = self._planning_metrics(com[frame], feet[frame], cfg)
            distances[frame], centers[frame] = metrics["distance"], metrics["center_error"]
        valid = np.isfinite(distances)
        metadata.update(
            balance_com=com,
            balance_feet_after=feet,
            balance_frame_flow=(
                "nominal_touchdown_then_forward_1d_containment_double_support"
                if cfg.center_weight == 0
                else "nominal_touchdown_then_forward_1d_hull_centroid_double_support"
            ),
            balance_com_hull_ds_events=np.asarray([json.dumps(event) for event in events], dtype=str),
            balance_com_hull_ds_triggered_frames=triggered,
            balance_com_hull_ds_changed_frames=changed,
            balance_com_hull_ds_fallback_frames=fallback,
            balance_com_hull_ds_propagation_failures=np.asarray(
                [json.dumps(failure) for failure in failures], dtype=str
            ),
            balance_com_hull_ds_fallback_policy="per_frame_original_omni_preserve_accepted_frames",
            balance_com_hull_ds_distances=distances,
            balance_com_hull_ds_center_errors=centers,
            balance_com_hull_ds_search_mode=(
                "forward_then_area_expanding_angled_rays_shared_budget" if cfg.angular_fallback
                else "nonnegative_scalar_along_nominal_com_forward_direction"
            ),
            balance_com_hull_ds_fallback_angles_deg=np.asarray(cfg.fallback_angles_deg),
            balance_com_hull_ds_preferred_max_shift=cfg.preferred_max_shift,
            balance_com_hull_ds_center_tolerance=cfg.center_tolerance,
            balance_com_hull_ds_center_weight=cfg.center_weight,
            balance_com_hull_ds_converged=bool(
                np.all(distances[valid] <= tolerance)
                and (cfg.center_weight == 0 or np.all(centers[valid] <= cfg.center_tolerance))
            ),
        )
        touchdown_distances = np.array(
            [
                self._planning_metrics(com[json.loads(event)["touchdown"]], feet[json.loads(event)["touchdown"]], cfg)[
                    "distance"
                ]
                for event in metadata.get("balance_com_hull_events", [])
            ]
        )
        metadata["balance_com_hull_touchdown_distances_after_ds"] = touchdown_distances
        metadata["balance_converged"] = (
            bool(metadata["balance_converged"])
            and metadata["balance_com_hull_ds_converged"]
            and bool(np.all(touchdown_distances <= tolerance))
        )
        return motion, metadata
