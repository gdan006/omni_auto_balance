"""A single fixed similarity transform must preserve every source displacement up to scale."""
import numpy as np
from holosoma_retargeting.examples.robot_retarget_r1_nominal_live import fit_uniform_source_scale


def test_uniform_transform_preserves_all_motion_and_angles():
    source = np.random.default_rng(8).normal(size=(12, 22, 3))
    original = source.copy()
    robot = .7 * source[0] + [.1, -.2, .3]
    scale, shift, error = fit_uniform_source_scale(source[0], robot)
    assert np.isclose(scale, .7) and error < 1e-12
    target = scale * source + shift
    np.testing.assert_allclose(target[0], robot, atol=1e-12)
    np.testing.assert_allclose(np.diff(target, axis=0), scale * np.diff(source, axis=0), atol=1e-12)
    np.testing.assert_allclose(target[:, 1:] - target[:, :1], scale * (source[:, 1:] - source[:, :1]), atol=1e-12)
    np.testing.assert_array_equal(source, original)


def test_different_proportions_report_residual_without_per_point_corrections():
    source = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    robot = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]])
    scale, shift, error = fit_uniform_source_scale(source, robot)
    assert error > .1
    np.testing.assert_allclose((source * scale + shift).mean(axis=0), robot.mean(axis=0))


def test_degenerate_source_rejected():
    try:
        fit_uniform_source_scale(np.zeros((3, 3)), np.ones((3, 3)))
    except ValueError:
        return
    raise AssertionError('Coincident points must be rejected')
