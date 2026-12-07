"""Independent mathematical checks for both touchdown predictors."""

import numpy as np
import pytest
from holosoma_retargeting.src.balance import capture_point_at_touchdown, motion_states
from holosoma_retargeting.src.balance_lookahead import predict_touchdown as lookahead
from holosoma_retargeting.src.balance_vhip import predict_touchdown as vhip
from holosoma_retargeting.src.balance_vhip import vhip_inputs


def test_lookahead_reads_future_state_and_does_not_modify_trajectory():
    com = np.tile([0.0, 0.0, 0.7], (9, 1))
    com[-1, :2] = [.4, -.1]
    velocity = np.tile([.2, -.05, 0], (9, 1))
    original = com.copy()
    expected = com[-1, :2] + velocity[-1, :2] / np.sqrt(9.81 / .7)
    np.testing.assert_allclose(lookahead(com, velocity, 8), expected)
    np.testing.assert_array_equal(com, original)


def test_vhip_reduces_to_constant_height_capture_dynamics():
    dt = 1 / 30
    time = np.arange(16) * dt
    omega = np.sqrt(9.81 / .7)
    # An exact constant-ZMP LIP solution. Supply its analytical velocity.
    com = np.column_stack([.02 * np.cosh(omega * time), np.zeros(16), np.full(16, .7)])
    velocity = np.column_stack([.02 * omega * np.sinh(omega * time), np.zeros((16, 2))])
    result = vhip(com, velocity, 0, 15, dt)
    expected = capture_point_at_touchdown(np.array([.02, 0]), np.zeros(2), time[-1], .7)
    # Five-point polynomial derivative approximation is not the exact cosh derivative.
    np.testing.assert_allclose(result, expected, atol=6e-4)


def test_vhip_zmp_accounts_for_vertical_acceleration():
    dt = 1 / 30
    time = np.arange(12) * dt
    com = np.column_stack([.1 + .2 * time**2, -.1 * time**2, .7 + .3 * time**2])
    stiffness, zmp = vhip_inputs(com, dt)
    np.testing.assert_allclose(stiffness, (9.81 + .6) / com[:, 2])
    np.testing.assert_allclose(zmp, com[:, :2] - np.array([.4, -.2]) / stiffness[:, None])
    _, _, checked_zmp = motion_states(com, dt, com[:, 2], model="vhip")
    np.testing.assert_allclose(checked_zmp, zmp)


def test_vhip_rejects_loss_of_positive_support_instead_of_clamping():
    dt = 1 / 30
    time = np.arange(6) * dt
    com = np.column_stack([np.zeros((6, 2)), 1 - 6 * time**2])
    with pytest.raises(ValueError, match="invalid support"):
        vhip_inputs(com, dt)


def test_vhip_stationary_variable_height_has_no_horizontal_drift():
    dt = 1 / 30
    time = np.arange(12) * dt
    com = np.column_stack([np.full(12, .3), np.full(12, -.2), .7 + .2 * time**2])
    velocity = np.column_stack([np.zeros((12, 2)), .4 * time])
    np.testing.assert_allclose(vhip(com, velocity, 0, 11, dt), [.3, -.2], atol=1e-9)
