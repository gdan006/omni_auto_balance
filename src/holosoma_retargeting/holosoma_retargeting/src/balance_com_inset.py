"""Opt-in hard CoM inset during double support only; other phases retain existing balance."""
from dataclasses import dataclass
import cvxpy as cp
from holosoma_retargeting.src.balance_com_hull_forward_center import center_metrics
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from holosoma_retargeting.src.balance import BalanceRefinementError
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter

@dataclass(frozen=True)
class CoMInsetConfig:
    margin: float = .05
    tolerance: float = 1e-6
    def __post_init__(self):
        if not np.isfinite(self.margin) or self.margin <= 0:
            raise ValueError('CoM inset margin must be finite and positive')
        if not np.isfinite(self.tolerance) or not 0 < self.tolerance <= 1e-5:
            raise ValueError('CoM inset tolerance must be in (0, 1e-5] m')


def inset_geometry(com, points, margin):
    """CCW hull edges and signed residuals; <=0 means at least margin inside."""
    hull = ConvexHull(np.asarray(points)[:, :2])
    indices = hull.vertices
    a = np.asarray(points)[indices, :2]
    b = np.roll(a, -1, axis=0)
    edge = b - a
    lengths = np.linalg.norm(edge, axis=1)
    normals = np.column_stack((edge[:, 1], -edge[:, 0])) / lengths[:, None]
    residual = np.einsum('ij,ij->i', normals, np.asarray(com)[:2] - a) + margin
    return indices, normals, lengths, residual


def inset_linearization(com, points, jcom, jpoints, margin):
    """Differentiate both CoM and moving hull edges, retaining the local hull topology."""
    indices, normals, lengths, residual = inset_geometry(com, points, margin)
    a = points[indices, :2]
    ja = jpoints[indices, :2]
    jb = np.roll(ja, -1, axis=0)
    de = jb - ja
    rotated = np.stack((de[:, 1], -de[:, 0]), axis=1)
    dn = (rotated - normals[:, :, None] * np.einsum('ei,eij->ej', normals, rotated)[:, None]) / lengths[:, None, None]
    gradient = (np.einsum('ei,eij->ej', normals, jcom[None, :2] - ja)
                + np.einsum('ei,eij->ej', np.asarray(com)[:2] - a, dn))
    return residual, gradient


def find_inset_shift(point, stance, moving, direction, max_advance, cfg, margin=.05, tolerance=1e-6, trust_radius=.05, fd_step=.001):
    """Sequential scalar SOCP: hard inset halfspaces on the planned two-foot hull."""
    direction = np.asarray(direction, dtype=float).copy()
    direction /= max(np.linalg.norm(direction), 1e-12)
    def geometry(advance):
        points = np.vstack([stance, moving]).copy()
        points[len(stance):, :2] += advance * direction
        return points
    def residual(advance):
        return inset_geometry(point, geometry(advance), margin)[3]
    if max_advance <= 1e-8 or np.linalg.norm(direction) < 1e-9:
        return np.zeros(2), dict(advance=0., reason='no_search_interval', planned_inset_feasible=False)
    samples = np.linspace(0., max_advance, 33)
    feasible = [float(a) for a in samples if residual(a).max() <= tolerance]
    advance = min(feasible) if feasible else float(min(samples, key=lambda a: residual(a).max()))
    best = min(feasible) if feasible else None
    records = []
    for iteration in range(10):
        points = geometry(advance)
        jpoints = np.zeros((len(points), 3, 1))
        jpoints[len(stance):, :2, 0] = direction
        g, jac = inset_linearization(point, points, np.zeros((3, 1)), jpoints, margin)
        delta = cp.Variable()
        problem = cp.Problem(cp.Minimize(cp.square(advance + delta)), [
            g + jac[:, 0] * delta <= 0, advance + delta >= 0,
            advance + delta <= max_advance, cp.norm(cp.hstack([delta])) <= max_advance])
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            break
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or delta.value is None:
            break
        trial = float(advance + delta.value)
        if not -tolerance <= trial <= max_advance + tolerance:
            break
        trial = float(np.clip(trial, 0, max_advance))
        excess = float(residual(trial).max())
        records.append(dict(iteration=iteration+1, status=str(problem.status), advance=trial, max_edge_residual=excess))
        if excess <= tolerance:
            best = trial if best is None else min(best, trial)
        if abs(trial - advance) < 1e-8:
            break
        advance = trial
    if best is None:
        return np.zeros(2), dict(advance=0., reason='no_feasible_inset_plan_on_ray', planned_inset_feasible=False, iterations=records)
    return best * direction, dict(advance=best, planned_inset_feasible=True,
        planned_signed_edge_distance=margin-float(residual(best).max()), iterations=records)


class CoMInsetRetargeter(OmniHeight10mmMultiSeedRetargeter):
    """Apply margin in DS foot planning only; final IK is inherited unchanged."""
    def __init__(self, *args, com_inset=None, **kwargs):
        self.com_inset = com_inset or CoMInsetConfig()
        self._planning_containment_tolerance = self.com_inset.tolerance
        super().__init__(*args, **kwargs)

    def _planning_metrics(self, com, feet, cfg):
        metrics = center_metrics(com, feet, cfg)
        signed = -float(inset_geometry(com, feet, 0.)[3].max())
        excess = max(0., self.com_inset.margin - signed)
        metrics.update(distance=excess, signed_edge_distance=signed,
                       merit=cfg.outside_weight * excess**2 + cfg.center_weight * metrics['center_error']**2)
        return metrics

    def _planning_shift(self, point, stance, moving, direction, maximum, cfg, trust_radius, fd_step):
        return find_inset_shift(point, stance, moving, direction, maximum, cfg,
            self.com_inset.margin, self.com_inset.tolerance, trust_radius, fd_step)

    def _planning_area_proposal_allowed(self):
        return False  # Area-only fallback must not bypass hard geometric constraints.

    def _smooth_leg_pass(self, *args, **kwargs):
        output, metadata = super()._smooth_leg_pass(*args, **kwargs)
        com, feet = self._balance_kinematics.trajectory(output)
        contacts = self._current_support_contacts(feet, self._rate_source_contacts[:len(output)])
        applied = contacts.all(axis=1)
        distances = np.full(len(output), np.nan)
        for frame in np.flatnonzero(applied):
            distances[frame] = -float(inset_geometry(com[frame], feet[frame], 0.)[3].max())
        metadata.update(balance_com_inset_margin=self.com_inset.margin,
            balance_com_inset_scope='double_support_foot_planner_only',
            balance_com_inset_enforced_in_final_ik=False,
            balance_com_inset_signed_edge_distance=distances, balance_com_inset_applied=applied,
            balance_com_inset_failed_frames=np.flatnonzero(applied & (distances < self.com_inset.margin-self.com_inset.tolerance)),
            balance_com_inset_passed=bool(np.all(distances[applied] >= self.com_inset.margin-self.com_inset.tolerance)))
        # Report actual post-IK distances; never reject final IK for this margin.
        return output, metadata
