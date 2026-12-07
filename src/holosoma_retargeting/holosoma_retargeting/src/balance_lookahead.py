"""Method A: touchdown XCoM evaluated on the current robot IK trajectory."""

import numpy as np


def predict_touchdown(com, velocity, touchdown, ground_height=0.0):
    """An offline lookahead estimate, not a variable-height capture certificate."""
    height = float(com[touchdown, 2] - ground_height)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Lookahead requires positive touchdown CoM height")
    result = com[touchdown, :2] + velocity[touchdown, :2] / np.sqrt(9.81 / height)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite lookahead touchdown XCoM")
    return result.copy()
