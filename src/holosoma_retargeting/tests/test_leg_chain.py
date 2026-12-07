"""Five-frame graded point targets and truly restricted joint IK."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from holosoma_retargeting.config_types.retargeter import BalanceConfig
from holosoma_retargeting.src import balance_ipop, balance_leg_chain, balance_socp
from holosoma_retargeting.src.balance import BalanceSchedule


def clip():
    points = np.array([[-0.04, -0.02, 0], [-0.04, 0.02, 0], [0.04, -0.02, 0], [0.04, 0.02, 0]])
    feet = np.tile(np.vstack([points + [0, 0.09, 0], points + [0, -0.09, 0]]), (20, 1, 1))
    contacts = np.ones((20, 2), dtype=bool)
    contacts[:16, 1] = False
    return feet, contacts, np.array([0] * 4 + [1] * 4)


def test_five_frame_template_reaches_goal_without_changing_current_stance():
    feet, contacts, sides = clip()
    schedule = BalanceSchedule(feet, contacts, sides, BalanceConfig(touchdown_ik_timing="leg_chain_5"))
    planned = np.ones(len(schedule.phases), dtype=bool)
    assert not balance_leg_chain.execution_sides(schedule, planned, 10)[1]
    assert balance_leg_chain.execution_sides(schedule, planned, 11)[1]
    index = schedule.phase_ids[16, 1]
    targets = schedule.foot_targets(np.zeros((len(schedule.phases), 2)))
    zero, coef = balance_leg_chain.candidate_template(schedule, 6, index, targets, feet, feet[6])
    candidate = zero.copy()
    candidate[:, sides == 1, :2] += coef[:, None, None] * np.array([0.05, 0])
    np.testing.assert_array_equal(candidate[6:11], feet[6:11])
    np.testing.assert_allclose(
        candidate[11:16, sides == 1, 0] - feet[11:16, sides == 1, 0],
        np.repeat(np.arange(1, 6)[:, None] * 0.01, 4, axis=1),
    )
    np.testing.assert_array_equal(candidate[:, sides == 0], feet[:, sides == 0])
    np.testing.assert_allclose(candidate[16:, sides == 1, 0], feet[16:, sides == 1, 0] + 0.05)


@pytest.mark.parametrize("stance", [False, True])
def test_real_leg_only_ik_freezes_base_other_leg_and_arm(stance):
    markers_xml = "".join(
        f'<body name="foot_{i}" pos="{x} {y} 0"/>'
        for i, (x, y) in enumerate(((-0.04, -0.02), (-0.04, 0.02), (0.04, -0.02), (0.04, 0.02)))
    )
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
      <body name="pelvis" pos="0 0 0.72"><freejoint/><geom type="sphere" size="0.05" mass="1"/>
        <body name="hip" pos="0 0.09 0">
          <body name="thigh" pos="0 0 -0.1"><joint type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.02" mass="0.1"/>
            <body name="knee" pos="0 0 -0.3"><joint type="slide" axis="0 1 0"/>
              <geom type="sphere" size="0.02" mass="0.1"/>
              <body name="ankle" pos="0 0 -0.32"><joint type="slide" axis="0 0 1"/>
                <geom type="sphere" size="0.02" mass="0.1"/>{markers_xml}
              </body>
            </body>
          </body>
        </body>
        <body name="other_leg" pos="0 -0.09 -0.5"><joint type="hinge"/>
          <geom type="sphere" size="0.03" mass="0.1"/>
        </body>
        <body name="arm" pos="0 0.2 0.1"><joint type="hinge"/>
          <geom type="sphere" size="0.03" mass="0.1"/>
        </body>
      </body></worldbody></mujoco>""")
    q = model.qpos0.copy()
    q[-2:] = [0.17, -0.23]
    marker_ids = np.array([model.body(f"foot_{i}").id for i in range(4)])
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    original_points = data.xpos.copy()
    goal = data.xpos[marker_ids].copy()
    goal[:, :2] += [0.02, -0.01]
    r = SimpleNamespace(
        robot_model=model,
        q_a_indices=np.arange(model.nq),
        activate_joint_limits=False,
        balance=BalanceConfig(ik_iterations=10),
        step_size=0.2,
        penetration_tolerance=1e-3,
        _update_jacobians_and_phis_from_q=lambda _: ({}, {}),
        _compute_self_collision_constraints=lambda _: ({}, {}),
    )
    pose, chain = balance_leg_chain.solve_leg(r, q, marker_ids, goal, stance, 11)
    frozen = np.ones(model.nq, dtype=bool)
    frozen[chain.qpos_indices] = False
    np.testing.assert_array_equal(pose[frozen], q[frozen])
    np.testing.assert_array_equal(chain.qpos_indices, [7, 8, 9])
    assert chain.weights[0] == 0
    assert np.all(np.diff(chain.weights[:4]) >= 0)
    np.testing.assert_array_equal(chain.weights[-4:], np.ones(4))
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    dim = 3 if stance else 2
    assert np.abs(data.xpos[marker_ids, :dim] - goal[:, :dim]).max() <= r.balance.contact_tolerance * 1.1
    for name in ("pelvis", "hip", "other_leg", "arm"):
        np.testing.assert_array_equal(data.xpos[model.body(name).id], original_points[model.body(name).id])


def test_new_mode_executes_only_from_fifth_frame_and_keeps_old_search(monkeypatch):
    feet, contacts, sides = clip()
    preview = feet.reshape(20, -1).copy()
    calls, searches, committed = [], [], []

    class Kinematics:
        marker_heights = np.zeros(8)

        def forward(self, q):
            return np.array([0, 0, 0.7]), q.reshape(8, 3).copy()

        def trajectory(self, q):
            return np.tile([0, 0, 0.7], (len(q), 1)), q.reshape(-1, 8, 3).copy()

    def execute(r, frame, motion, targets, side_labels, schedule, shifts, tracking):  # noqa: PLR0917
        assert frame >= 11
        calls.append(frame)
        # Use the planned step of this frame; the actual restricted solver is
        # exercised separately above.
        pose = targets[frame].reshape(-1).copy()
        return pose, *r._balance_kinematics.forward(pose), 0.0

    def search(evaluate, initial, cfg, **kwargs):
        searches.append(kwargs["frame"])
        candidate = evaluate(np.array([0.02, 0]))
        assert candidate is not None
        return candidate, [(0, 1, 0, 1, candidate.distance, candidate.score)]

    r = SimpleNamespace(
        balance=BalanceConfig(
            enable=True, placement_optimizer="socp", touchdown_predictor="vhip", touchdown_ik_timing="leg_chain_5"
        ),
        _balance_kinematics=Kinematics(),
        foot_links=[f"left_{i}" for i in range(4)] + [f"right_{i}" for i in range(4)],
        _human_reference_feet=lambda *_: feet.copy(),
    )
    monkeypatch.setattr(balance_ipop, "xcom_distance", lambda *_: 0.1)
    monkeypatch.setattr(balance_ipop, "predict_touchdown", lambda *_: np.array([0.02, -0.09]))
    monkeypatch.setattr(balance_socp, "search_socp", search)
    monkeypatch.setattr(balance_leg_chain, "execute", execute)
    result, meta = balance_ipop.refine_ipop(
        r,
        preview,
        [None] * 20,
        contacts,
        preview,
        None,
        True,
        nominal_frame=lambda t, _: preview[t].copy(),
        on_commit=lambda _, q: committed.append(q.copy()),
    )
    assert searches == list(range(6, 16))
    assert calls == list(range(11, 20))
    np.testing.assert_array_equal(result[:11], preview[:11])
    np.testing.assert_array_equal(result.reshape(20, 8, 3)[:, sides == 0], feet[:, sides == 0])
    assert meta["balance_ik_lead_frames"] == 5
    assert meta["balance_correction_dofs"] == "leg_chain_only"
