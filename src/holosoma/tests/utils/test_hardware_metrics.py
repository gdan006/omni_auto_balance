"""Synthetic tests only: do not run a simulator or trained policy."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from holosoma.utils.hardware_metrics import analyze_hardware, derivative, save_hardware


def example():
    # Two episodes, two controls each, four physics samples per control.
    dq = np.full((4, 4, 2), .5)
    dq[2:] = 10.
    tau = np.tile([6., 9.5], (4, 4, 1))
    tau[2:] *= -1
    target = np.zeros((4, 2))
    target[2:] = 100.
    return dict(q_substep=np.zeros_like(dq), dq_substep=dq, tau_substep=tau,
                target_q=target, physics_dt=.005, control_dt=.02,
                effort_limits=np.full(2, 10.), velocity_limits=np.full(2, 20.),
                joint_names=np.array(['joint_a', 'joint_b']),
                episode_start=np.array([True, False, True, False]))


class HardwareMetricsTests(unittest.TestCase):
    def test_reset_jumps_do_not_inflate_derivatives(self):
        overall, joints, series = analyze_hardware(example())
        self.assertEqual(overall['acceleration_rms_rad_s2'], 0.)
        self.assertEqual(overall['jerk_rms_rad_s3'], 0.)
        self.assertEqual(overall['torque_rate_rms_Nm_s'], 0.)
        self.assertEqual(overall['jerk_abs_p99_rad_s3'], 0.)
        self.assertEqual(overall['torque_rate_abs_p99_Nm_s'], 0.)
        self.assertEqual(overall['pd_target_rate_rms_rad_s'], 0.)
        self.assertTrue(np.isnan(series['acceleration'][8]).all())
        self.assertTrue(np.isnan(series['jerk'][9]).all())
        self.assertEqual(joints[0]['torque_rms_Nm'], 6.)
        self.assertEqual(joints[1]['torque_peak_abs_Nm'], 9.5)
        self.assertEqual(overall['torque_near_limit_fraction'], .5)

    def test_power_units_and_physics_rate(self):
        overall, _, _ = analyze_hardware(example())
        expected = (6 + 9.5) * (.5 + 10) / 2
        self.assertAlmostEqual(overall['absolute_mechanical_power_mean_W'], expected)
        self.assertAlmostEqual(overall['absolute_mechanical_energy_J'], expected * .08)
        self.assertEqual(overall['physics_hz'], 200.)
        self.assertEqual(overall['control_hz'], 50.)

    def test_known_derivatives(self):
        t = np.arange(10) * .005
        starts = np.r_[True, np.zeros(9, bool)]
        accel = derivative(t[:, None] ** 2, starts, .005)
        jerk = derivative(accel, starts, .005)
        np.testing.assert_allclose(accel[1:, 0], 2 * t[1:] - .005)
        np.testing.assert_allclose(jerk[2:, 0], 2.)

    def test_save_roundtrip_and_invalid_limits(self):
        raw = example()
        with tempfile.TemporaryDirectory() as folder:
            save_hardware(folder, raw)
            p = Path(folder)
            report = json.loads((p / 'hardware_summary.json').read_text())
            self.assertEqual(len(report['per_joint']), 2)
            self.assertIn('not electrical', report['definitions']['power'])
            saved = np.load(p / 'hardware_raw.npz', allow_pickle=False)
            np.testing.assert_array_equal(saved['tau_substep'], raw['tau_substep'])
            self.assertEqual(len((p / 'hardware_timeseries.csv').read_text().splitlines()), 17)
        raw['effort_limits'][0] = 0
        with self.assertRaises(ValueError):
            analyze_hardware(raw)


if __name__ == '__main__':
    unittest.main()
