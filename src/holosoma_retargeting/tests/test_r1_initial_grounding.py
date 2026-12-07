"""Initial grounding is source-gated and cannot bypass the ground geometry."""

from types import SimpleNamespace

import mujoco
import numpy as np
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter
from holosoma_retargeting.src.r1_initial_grounding import (
    align_initial_pose,
    initial_support,
    translate_body_height_reference,
    target_height_translation,
)
from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext


def test_initial_support_recovers_first_flag_but_rejects_flight():
    contacts = np.array([[False, False], [True, True]])
    toes = np.zeros((2, 2, 3))
    np.testing.assert_array_equal(initial_support(contacts, toes, 30., .05, .4, 0.), [True, True])
    toes[..., 2] = .2
    assert not initial_support(contacts, toes, 30., .05, .4, 0.).any()
    toes[0, :, 2] = 0.
    assert not initial_support(contacts, toes, 30., .05, .4, 0.).any()
    assert not initial_support(np.zeros_like(contacts), np.zeros_like(toes), 30., .05, .4, 0.).any()


def grounding_robot():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="ground" type="plane" size="10 10 .1"/>
      <body><freejoint/><geom type="sphere" size=".005" mass="1"/>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)

    def forward(q):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        return q[:3].copy(), np.repeat(q[None, :3], 2, axis=0)

    return SimpleNamespace(
        robot_model=model, _balance_kinematics=SimpleNamespace(forward=forward, data=data,
                                                              marker_heights=np.full(2, .005)),
        _rate_sides=np.array([0, 1]), balance=SimpleNamespace(fps=30., ground_height=0.),
        contact_velocity=SimpleNamespace(source_height=.05, vertical_speed=.4, touch_tolerance=.003),
        penetration_tolerance=.001, _configuration_kinematic_violation=lambda *_: 0.,
    )


def test_initial_alignment_preserves_configuration_and_places_real_geometry_on_ground():
    r = grounding_robot()
    q = np.array([[.2, -.3, .08, 1., 0., 0., 0.]])
    original = q.copy()
    pose, info = align_initial_pose(r, q, np.ones((1, 2), bool), np.zeros((1, 2, 3)))
    assert info['applied']
    np.testing.assert_allclose(pose[2], .005, atol=1e-12)
    np.testing.assert_array_equal(pose[[0, 1, 3, 4, 5, 6]], q[0, [0, 1, 3, 4, 5, 6]])
    np.testing.assert_array_equal(q, original)
    assert abs(mujoco.mj_geomDistance(r.robot_model, r._balance_kinematics.data, 1, 0, 100., None)) < 1e-12
    assert align_initial_pose(r, pose[None], np.ones((1, 2), bool), np.zeros((1, 2, 3)))[0] is None


def test_initial_alignment_rejects_invalid_configuration():
    r = grounding_robot()
    r._configuration_kinematic_violation = lambda *_: .01
    pose, info = align_initial_pose(r, np.array([[0., 0., .08, 1., 0., 0., 0.]]),
                                    np.ones((1, 2), bool), np.zeros((1, 2, 3)))
    assert pose is None and not info['applied']


def test_target_translation_matches_nominal_without_editing_robot_or_extra_ik(monkeypatch):
    r = R1MultiSeedRetargeter.__new__(R1MultiSeedRetargeter)
    r.__dict__.update(vars(grounding_robot()))
    raw = np.tile([0., 0., .08, 1., 0., 0., 0.], (5, 1))
    feet = np.repeat(raw[:, None, :3], 2, axis=1)
    r._balance_kinematics.trajectory = lambda _: (None, feet.copy())
    r._rate_source_contacts = np.ones((5, 2), bool)
    r._r1_source_toes = np.zeros((5, 2, 3))
    r._source_target_translation_xyz = np.array([0., 0., -.075])
    body = np.array([[0., 0., .7], [.1, 0., .8], [-.1, 0., .4]])
    floor = np.array([[-1., -1., 0.], [1., 1., 0.]])
    context = SourceBalanceContext(np.vstack([body, floor]), np.array([-1, 0, 1]), floor.copy())
    contexts = [context] * len(raw)

    def assert_body_lowered(current):
        np.testing.assert_allclose(current[0].vertices[:3], body - [0., 0., .075])
        np.testing.assert_array_equal(current[0].vertices[3:], floor)

    def contact_pass(*_):
        raise AssertionError('R1 height adjustment must not run a grounding IK pass')

    calls = []
    def planner(_, motion, current_contexts, *_args, **_kwargs):
        calls.append(motion.copy())
        np.testing.assert_array_equal(motion, raw)
        assert_body_lowered(current_contexts)
        return motion.copy(), {}

    r._smooth_leg_pass = contact_pass
    monkeypatch.setattr(OmniHeight10mmMultiSeedRetargeter, '_refine_balance', planner)
    result, metadata = r._refine_balance(raw, contexts, [], [], [], None)
    np.testing.assert_array_equal(result, raw)
    np.testing.assert_array_equal(metadata['qpos_before_balance'], raw)
    np.testing.assert_allclose(metadata['balance_source_body_translation_xyz'], [0., 0., -.075])
    np.testing.assert_array_equal(context.vertices[:3], body)
    assert len(calls) == 1
    assert metadata['balance_grounding_prepass_enabled'] is False
    assert metadata['balance_pipeline_stages'] == 'target_Z_translation_nominal_Omni_SOCP_final_IK'
    np.testing.assert_array_equal(result[:, 3:], raw[:, 3:])


def test_all_body_points_shift_rigidly_while_ground_objects_and_input_remain_fixed():
    body = np.array([[0., 0., .8], [.2, .1, .5], [.3, .1, .2], [-.2, 0., .7]])
    floor = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
    context = SourceBalanceContext(np.vstack([body, floor]), np.array([-1, 0, 1, -1]), floor.copy())
    motion = np.tile([0., 0., .9, 1., 0., 0., 0., .2], (3, 1))
    motion[:, 2] += [.0, .02, .1]
    original = motion.copy()
    aligned, shifted = translate_body_height_reference(motion, [context], -.06)
    np.testing.assert_allclose(aligned[:, 2], motion[:, 2] - .06)
    np.testing.assert_array_equal(aligned[:, [0, 1, 3, 4, 5, 6, 7]], motion[:, [0, 1, 3, 4, 5, 6, 7]])
    np.testing.assert_allclose(np.diff(aligned[:, 2]), np.diff(motion[:, 2]))
    np.testing.assert_allclose(shifted[0].vertices[:4], body - [0., 0., .06])
    np.testing.assert_array_equal(shifted[0].vertices[4:], floor)
    np.testing.assert_array_equal(shifted[0].object_points, floor)
    np.testing.assert_array_equal(motion, original)
    np.testing.assert_array_equal(context.vertices[:4], body)
    assert shifted[0].cached_target is None


def test_target_offset_uses_read_only_seed_fk_and_keeps_flight_unchanged():
    r = grounding_robot()
    r.demo_joints = ['left', 'right']
    r.task_constants = SimpleNamespace(TOE_NAMES=['left', 'right'])
    r.q_a_indices = np.arange(7)
    seed = np.array([.2, -.3, .08, 1., 0., 0., 0.])
    before = seed.copy()
    human = np.zeros((2, 2, 3))
    sequence = [{'L_Toe': False, 'R_Toe': False}, {'L_Toe': True, 'R_Toe': True}]
    np.testing.assert_allclose(target_height_translation(r, human, sequence, seed), [0., 0., -.075])
    np.testing.assert_array_equal(seed, before)
    np.testing.assert_array_equal(human, np.zeros_like(human))
    human[:, :, 2] = .3
    np.testing.assert_array_equal(target_height_translation(r, human, sequence, seed), np.zeros(3))
