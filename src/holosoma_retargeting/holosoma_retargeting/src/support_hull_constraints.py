"""Minimum longitudinal extent of the actual XY contact hull, with no padding."""

import numpy as np


def contact_sides(foot_sticking):
    sides = np.zeros(2, dtype=bool)
    for name, enabled in foot_sticking.items():
        side = 0 if name.lower().startswith("l") else 1 if name.lower().startswith("r") else None
        if side is None:
            raise ValueError(f"Unknown contact side: {name}")
        sides[side] = bool(enabled)
    return sides


def hull_length(points):
    """Longest extent of a convex hull: distance between its farthest vertices.

    The direction rotates with the actual hull; world X/Y widths are not constrained.
    Farthest-pair distance is identical for the input points and their convex hull.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite support points (N, 2)")
    differences = points[:, None] - points[None, :]
    squared = np.sum(differences**2, axis=-1)
    first, second = np.unravel_index(np.argmax(squared), squared.shape)
    length = float(np.sqrt(squared[first, second]))
    direction = differences[first, second] / length if length > 1e-12 else np.zeros(2)
    return length, direction, (first, second)


def hull_length_constraints(points, jacobians, increment, minimum_length):
    """Affine SQP constraints, rechecked on nonlinear FK before acceptance."""
    if minimum_length <= 0:
        return []
    length, direction, (first, second) = hull_length(points)
    jacobian = direction @ (jacobians[first] - jacobians[second])
    return [length + jacobian @ increment >= minimum_length]


def hull_length_violation(points, minimum_length):
    return max(0.0, minimum_length - hull_length(points)[0])
