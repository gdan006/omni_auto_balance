"""Hard metric inset, moving hull derivatives and fallback validation."""
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from holosoma_retargeting.src.balance_com_inset import (inset_geometry, inset_linearization,
    CoMInsetConfig, CoMInsetRetargeter, find_inset_shift)
from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.balance import BalanceRefinementError


def test_signed_inset_is_five_cm_inside_every_edge():
    square = np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]])
    assert inset_geometry([0, 0, 1], square, .05)[3].max() < 0
    assert abs(inset_geometry([.05, 0, 1], square, .05)[3].max()) < 1e-12
    assert inset_geometry([.06, 0, 1], square, .05)[3].max() > 0
    assert inset_geometry([.2, 0, 1], square, .05)[3].max() > 0


def test_moving_hull_derivative_matches_finite_difference():
    rng = np.random.default_rng(42)
    feet = np.array([[-.2, -.1, 0], [.2, -.1, 0], [.2, .1, 0], [-.2, .1, 0]])
    com = np.array([.01, .02, .8])
    jc = rng.normal(size=(3, 6)); jf = rng.normal(size=(4, 3, 6))
    r, jac = inset_linearization(com, feet, jc, jf, .05)
    order = np.argsort(inset_geometry(com, feet, .05)[0])
    for k in range(6):
        eps = 1e-7
        a = inset_geometry(com + eps*jc[:, k], feet + eps*jf[:, :, k], .05)
        b = inset_geometry(com - eps*jc[:, k], feet - eps*jf[:, :, k], .05)
        numerical = (a[3][np.argsort(a[0])] - b[3][np.argsort(b[0])]) / (2*eps)
        np.testing.assert_allclose(jac[order, k], numerical, atol=1e-8)



def test_planner_socp_satisfies_five_cm_and_does_not_move_stance():
    from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterConfig
    stance = np.array([[-.15,-.07,0],[-.05,-.07,0],[-.05,.07,0],[-.15,.07,0]])
    moving = stance + [.2,0,0]
    before = stance.copy()
    point = np.array([.22,0,.8])
    shift, record = find_inset_shift(point, stance, moving, [1,0], .4, ForwardCenterConfig())
    assert record['planned_inset_feasible'] and record['iterations']
    np.testing.assert_array_equal(stance, before)
    assert .1199 <= shift[0] <= .121 and abs(shift[1]) < 1e-9
    assert inset_geometry(point, np.vstack([stance,moving+np.r_[shift,0]]), .05)[3].max() <= 1e-6


def test_planner_reports_infeasible_without_area_only_bypass():
    from holosoma_retargeting.src.balance_com_hull_forward_center import ForwardCenterConfig
    stance = np.array([[-.15,-.02,0],[-.05,-.02,0],[-.05,.02,0],[-.15,.02,0]])
    shift, record = find_inset_shift([0,0,.8],stance,stance+[.2,0,0],[1,0],.4,ForwardCenterConfig())
    assert not record['planned_inset_feasible']
    np.testing.assert_array_equal(shift,[0,0])


def test_final_ik_methods_are_inherited_without_inset():
    for name in ('solve_single_iteration','_rate_constraints','_additional_pose_violation'):
        assert getattr(CoMInsetRetargeter,name) is getattr(OmniHeight10mmMultiSeedRetargeter,name)


def test_post_ik_margin_is_diagnostic_only():
    stage = CoMInsetRetargeter.__new__(CoMInsetRetargeter)
    stage.com_inset = CoMInsetConfig()
    feet = np.array([[[-.1,-.1,0],[.1,-.1,0],[.1,.1,0],[-.1,.1,0]]])
    stage._balance_kinematics = SimpleNamespace(trajectory=lambda q: (np.array([[1.,0,.8]]), feet))
    stage._rate_source_contacts = np.array([[True,True]])
    stage._current_support_contacts = lambda feet, requested: requested.copy()
    with patch.object(OmniHeight10mmMultiSeedRetargeter,'_smooth_leg_pass',return_value=(np.zeros((1,36)),{})):
        _, metadata = stage._smooth_leg_pass()
    assert not metadata['balance_com_inset_passed']
    assert not metadata['balance_com_inset_enforced_in_final_ik']
    np.testing.assert_array_equal(metadata['balance_com_inset_failed_frames'],[0])
