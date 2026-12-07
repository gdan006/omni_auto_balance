"""Method B: measured-height VHIP ZMP and finite-horizon DCM prediction.

No height, initial velocity, contacts or angular momentum are optimized.
The terminal frequency assumes constant lambda beyond the supplied horizon.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter


def vhip_inputs(com, dt, ground_height=0.0):
    """Infer lambda and required ZMP with zero angular-momentum rate."""
    if dt <= 0 or len(com) < 5 or not np.isfinite(com).all():
        raise ValueError("VHIP needs five finite CoM samples and positive dt")
    height = com[:, 2] - ground_height
    acceleration = savgol_filter(com, 5, 3, deriv=2, delta=dt, axis=0)
    vertical_acceleration = 9.81 + acceleration[:, 2]
    invalid = np.flatnonzero((height <= 0) | (vertical_acceleration <= 0))
    if len(invalid):
        raise ValueError(
            f"VHIP invalid support at frames {invalid.tolist()}: h and g+ddot(c_z) must be positive; "
            "input trajectory and derivatives were not clamped"
        )
    stiffness = vertical_acceleration / height
    zmp = com[:, :2] - acceleration[:, :2] / stiffness[:, None]
    return stiffness, zmp


def predict_touchdown(com, velocity, frame, touchdown, dt, ground_height=0.0):  # noqa: PLR0917
    """Backward Riccati frequency followed by forward variable-ZMP DCM."""
    if not 0 <= frame <= touchdown < len(com):
        raise ValueError("Invalid VHIP prediction interval")
    # Include derivative samples, but validate support only on the used horizon.
    # vhip_inputs deliberately validates its supplied trajectory in full.
    stiffness, zmp = vhip_inputs(com, dt, ground_height)
    times = np.arange(frame, touchdown + 1) * dt
    lam = stiffness[frame:touchdown + 1]
    inputs = zmp[frame:touchdown + 1]
    terminal = np.sqrt(lam[-1])
    if frame == touchdown:
        return com[frame, :2] + velocity[frame, :2] / terminal
    backward = solve_ivp(
        lambda t, w: w**2 - np.interp(t, times, lam),
        (times[-1], times[0]), [terminal], dense_output=True,
        rtol=1e-8, atol=1e-10, max_step=dt,
    )
    if not backward.success or np.any(backward.sol(times)[0] <= 0):
        raise RuntimeError("VHIP Riccati frequency failed; no fallback predictor was used")
    initial = com[frame, :2] + velocity[frame, :2] / backward.sol(times[0])[0]

    def divergent_dynamics(t, xi):
        omega = float(backward.sol(t)[0])
        u = np.array([np.interp(t, times, inputs[:, axis]) for axis in range(2)])
        return np.interp(t, times, lam) / omega * (xi - u)

    forward = solve_ivp(
        divergent_dynamics, (times[0], times[-1]), initial,
        rtol=1e-8, atol=1e-10, max_step=dt,
    )
    result = forward.y[:, -1]
    if not forward.success or not np.isfinite(result).all():
        raise RuntimeError("VHIP DCM prediction failed; no fallback predictor was used")
    return result.copy()
