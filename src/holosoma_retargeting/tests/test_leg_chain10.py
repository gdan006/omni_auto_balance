"""Ten-frame onset, graded stance targets, and fixed-foot stance IK."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_leg_chain, balance_leg_chain10, balance_socp
from holosoma_retargeting.src.balance import BalanceSchedule


def clip():
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    return feet, contacts, np.array([0] * 4 + [1] * 4)


def test_swing_profile_largest_at_foot_stance_profile_small_and_zero_at_foot():
    u = np.array([0, 0.2, 0.5, 0.9, 1])
    chain = balance_leg_chain.LegChain(np.arange(5), np.array([]), np.array([]), u**2)
    delta = np.array([0.02, -0.01])
    swing = balance_leg_chain10.point_offsets(chain, [4], delta, stance=False, stance_ratio=0.15)
    stance = balance_leg_chain10.point_offsets(chain, [4], delta, stance=True, stance_ratio=0.15)
    np.testing.assert_allclose(swing[:, :2], (u**2)[:, None] * delta)
    np.testing.assert_array_equal(stance[[0, 4]], np.zeros((2, 3)))
    assert np.linalg.norm(stance, axis=1).max() <= 0.15 * np.linalg.norm(delta) + 1e-12
    assert np.linalg.norm(stance[2]) > 0
    np.testing.assert_array_equal(swing[:, 2], np.zeros(5))
    np.testing.assert_array_equal(stance[:, 2], np.zeros(5))


def test_ten_frame_policy_also_enables_stance_while_swing_is_corrected():
    feet, contacts, sides = clip()
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig())
    planned = np.zeros(len(schedule.phases), dtype=bool)
    index = schedule.phase_ids[16, 1]
    planned[index] = True
    assert not balance_leg_chain10.execution_sides(schedule, planned, 5).any()
    np.testing.assert_array_equal(balance_leg_chain10.execution_sides(schedule, planned, 6), [True, True])
    np.testing.assert_array_equal(balance_leg_chain10.execution_sides(schedule, planned, 16), [False, True])
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    zero, coefficient = balance_leg_chain10.candidate_template(schedule, 6, index, targets, feet, feet[6])
    candidate = zero.copy()
    candidate[:, sides == 1, :2] += coefficient[:, None, None] * np.array([0.05, 0])
    np.testing.assert_array_equal(candidate[:, sides == 0], feet[:, sides == 0])
    np.testing.assert_allclose(
        candidate[6:16, sides == 1, 0] - feet[6:16, sides == 1, 0],
        np.repeat((np.arange(1, 11) * 0.005)[:, None], 4, axis=1),
    )


def test_real_redundant_stance_ik_moves_interior_without_moving_sole_or_base():
    foot_xml = "".join(
        f'<body name="foot_{i}" pos="{x} {y} 0"/>'
        for i, (x, y) in enumerate(((-0.04, -0.02), (-0.04, 0.02), (0.04, -0.02), (0.04, 0.02)))
    )
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
      <body name="pelvis" pos="0 0 0.72"><freejoint/><geom type="sphere" size="0.04" mass="1"/>
        <body name="hip" pos="0 0.09 0">
          <body name="thigh" pos="0 0 -0.15"><joint type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.02" mass="0.1"/>
            <body name="knee" pos="0 0 -0.3"><joint type="slide" axis="1 0 0"/>
              <geom type="sphere" size="0.02" mass="0.1"/>
              <body name="ankle" pos="0 0 -0.27"><joint type="slide" axis="1 0 0"/>
                <geom type="sphere" size="0.02" mass="0.1"/>{foot_xml}
              </body>
            </body>
          </body>
        </body>
        <body name="other_leg" pos="0 -0.09 -0.5"><joint/><geom type="sphere" size="0.03" mass="0.1"/></body>
      </body></worldbody></mujoco>""")
    q = model.qpos0.copy()
    q[-1] = 0.17
    ids = np.array([model.body(f"foot_{i}").id for i in range(4)])
    chain = balance_leg_chain.identify_leg(model, ids, q)
    offsets = balance_leg_chain10.point_offsets(chain, ids, [0.02, 0], stance=True, stance_ratio=0.15)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    initial = data.xpos.copy()
    r = SimpleNamespace(
        robot_model=model,
        q_a_indices=np.arange(model.nq),
        activate_joint_limits=False,
        balance=BalanceConfig(),
        step_size=0.2,
        penetration_tolerance=1e-3,
        _update_jacobians_and_phis_from_q=lambda _: ({}, {}),
        _compute_self_collision_constraints=lambda _: ({}, {}),
    )
    result, _ = balance_leg_chain.solve_leg(r, q, ids, initial[ids], True, 6, point_offsets=offsets)
    data.qpos[:] = result
    mujoco.mj_forward(model, data)
    assert np.abs(data.xpos[ids] - initial[ids]).max() <= r.balance.contact_tolerance * 1.1
    assert np.linalg.norm(data.xpos[model.body("knee").id] - initial[model.body("knee").id]) > 1e-4
    frozen = np.ones(model.nq, dtype=bool)
    frozen[chain.qpos_indices] = False
    np.testing.assert_array_equal(result[frozen], q[frozen])


def test_engine_starts_at_td_minus_ten_and_dispatches_new_policy(monkeypatch):
    feet, contacts, sides = clip()
    preview = feet.reshape(20, -1).copy()
    calls = []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def execute(r, frame, motion, targets, side_labels, schedule, shifts, tracking, **kwargs):  # noqa: PLR0917
        calls.append((frame, tracking.copy()))
        pose = targets[frame].reshape(-1).copy()
        return pose, *r._balance_kinematics.forward(pose), 0.0

    def search(evaluate, initial, cfg, **kwargs):
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    def ordinary_omni(frame, _previous):
        trial = preview[frame].reshape(8, 3).copy()
        if frame >= 6:
            trial[:4, 0] += (frame - 5) * 0.001
        return trial.reshape(-1)

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_predictor="vhip", touchdown_ik_timing="leg_chain_10"
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: 0.1)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    monkeypatch.setattr(balance_leg_chain10, "execute", execute)
    result, meta = balance_ipop.refine_ipop(
        r,
        preview,
        [None] * 20,
        contacts,
        preview,
        None,
        True,
        nominal_frame=ordinary_omni,
    )
    assert [t for t, _ in calls] == list(range(6, 20))
    for _frame, tracking in calls:
        np.testing.assert_array_equal(tracking, [True, True])
    np.testing.assert_array_equal(result[:6], preview[:6])
    np.testing.assert_array_equal(result.reshape(20, 8, 3)[:, sides == 0], feet[:, sides == 0])
    assert meta["balance_ik_lead_frames"] == 10
    assert meta["balance_stance_point_shift_ratio"] == 0.15
    assert meta["balance_correction_dofs"] == "both_leg_chains_only"
    assert meta["balance_fixed_stance_phases"].sum() == 1
    assert meta["balance_leg_ik_solver"] == "coupled_two_legs"
    assert meta["balance_stance_point_weight"] == 0.1


@pytest.mark.parametrize("gain", [-0.1, 1.1, float("nan")])
def test_invalid_stance_shift_ratio(gain):
    with pytest.raises(ValueError, match="leg_stance_shift_ratio"):
        BalanceConfig(leg_stance_shift_ratio=gain)
