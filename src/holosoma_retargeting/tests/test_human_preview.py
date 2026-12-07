"""Human-only preview uses limb motion and never treats future robot seeds as truth."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_human_preview, balance_ipop, balance_leg_chain10, balance_socp
from holosoma_retargeting.src.balance_vhip import predict_touchdown


def model_and_source():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="environment"><geom type="sphere" size=".1" mass="100"/></body>
      <body name="pelvis"><freejoint/><geom type="sphere" size=".1" mass="2"/>
        <body name="arm" pos="0 .3 .2"><joint/><geom type="sphere" size=".1" mass="1"/>
          <body name="forearm" pos="0 .2 0"><geom type="sphere" size=".1" mass="1"/></body>
        </body>
      </body></worldbody></mujoco>""")
    t = np.arange(20) * 0.1
    points = np.zeros((20, 2, 3))
    points[:, 0, 2] = 1
    points[:, 1] = np.c_[0.2 * t, 0.1 * t, 1 + 0.05 * t]
    return model, points


def test_robot_mass_proxy_tracks_limbs_xyz_with_stationary_root():
    model, points = model_and_source()
    preview = balance_human_preview.HumanMotionPreview.from_motion(points, model, ["pelvis", "arm"], 0.1)
    np.testing.assert_allclose(preview.weights, [0.5, 0.5])
    np.testing.assert_allclose(preview.proxy, points.mean(axis=1))
    assert np.all(preview.proxy[-1] > preview.proxy[0])
    np.testing.assert_array_equal(points[:, 0], np.tile(points[0, 0], (20, 1)))


def test_preview_matches_current_robot_position_and_velocity():
    model, points = model_and_source()
    preview = balance_human_preview.HumanMotionPreview.from_motion(points, model, ["pelvis", "arm"], 0.1)
    current = np.array([0.3, -0.2, 0.8])
    velocity = np.array([0.4, -0.3, 0.1])
    epsilon = 1e-7
    prediction = preview.forecast(5, current, velocity, [0, epsilon, 0.2])
    np.testing.assert_allclose(prediction[0], current)
    np.testing.assert_allclose((prediction[1] - prediction[0]) / epsilon, velocity, atol=1e-6)
    assert prediction[2, 2] != current[2]


def test_preview_cannot_read_future_robot_states_and_keeps_input_immutable():
    model, points = model_and_source()
    preview = balance_human_preview.HumanMotionPreview.from_motion(points, model, ["pelvis", "arm"], 0.1)
    robot = np.tile([0.0, 0.0, 0.8], (20, 1))
    robot[:, 0] = 0.1 * np.arange(20)
    changed = robot.copy()
    changed[6:] = -100  # Deliberately impossible unprocessed robot seeds.
    a = preview.trajectory(robot, 5, 9)
    b = preview.trajectory(changed, 5, 9)
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1])
    assert np.isfinite(predict_touchdown(a[0], a[1], a[2], a[3], 0.1)).all()
    np.testing.assert_array_equal(changed[6:], np.full((14, 3), -100))


def test_causal_velocity_does_not_depend_on_future_samples():
    t = np.arange(10) * 0.1
    com = np.c_[t**2, 2 * t, np.ones(10)]
    com[5:] = -100
    np.testing.assert_allclose(balance_human_preview.causal_velocity(com, 4, 0.1), [0.8, 2, 0], atol=1e-12)


def test_human_preview_does_not_clamp_invalid_vhip_height():
    model, points = model_and_source()
    points[:, :, 2] -= 10 * np.arange(20)[:, None]
    preview = balance_human_preview.HumanMotionPreview.from_motion(points, model, ["pelvis", "arm"], 0.1)
    history = np.tile([0, 0, 0.8], (20, 1))
    trajectory, velocity, current, terminal = preview.trajectory(history, 3, 8)
    assert trajectory[:, 2].min() < 0
    with pytest.raises(ValueError, match="VHIP invalid support"):
        predict_touchdown(trajectory, velocity, current, terminal, 0.1)


def test_leg10_human_preview_keeps_flow_without_a_robot_reference(monkeypatch):
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    poses = feet.reshape(20, -1)
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    calls = []

    class Kinematics:
        marker_heights = np.zeros(8)

        def trajectory(self, q):
            com = np.tile([0.0, 0.0, -100.0], (len(q), 1))
            com[0, 2] = 0.7
            return com, feet.copy()

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

    preview = balance_human_preview.HumanMotionPreview(
        np.tile([0, 0, 0.7], (20, 1)), np.zeros((20, 3)), np.ones(1), 1 / 30, 0.2
    )
    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True,
            placement_optimizer="socp",
            touchdown_predictor="vhip",
            touchdown_ik_timing="leg_chain_10",
            preview_source="human",
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
    )

    def prediction(com, velocity, frame, touchdown, dt, ground):  # noqa: PLR0917
        assert len(com) < 20
        assert np.all(com[:, 2] > 0)  # No unprocessed seed enters VHIP.
        calls.append(frame)
        return np.array([0.02, -0.09])

    def search(evaluate, initial, cfg, **kwargs):
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    def execute(retargeter, frame, motion, targets, sides, schedule, shifts, tracking, **kwargs):  # noqa: PLR0917
        pose = targets[frame].reshape(-1).copy()
        return pose, *retargeter._balance_kinematics.forward(pose), 0.0

    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: 0.1)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", prediction)
    monkeypatch.setattr(balance_socp, "search_socp", search)
    monkeypatch.setattr(balance_leg_chain10, "execute", execute)
    result, meta = balance_ipop.refine_ipop(
        r,
        poses,
        [None] * 20,
        contacts,
        poses,
        None,
        True,
        nominal_frame=lambda t, _: poses[t].copy(),
        human_preview=preview,
    )
    assert calls
    np.testing.assert_array_equal(result[:6], poses[:6])
    assert meta["balance_velocity_source"] == "causal_robot_history"
    assert meta["balance_leg_ik_solver"] == "coupled_two_legs"
