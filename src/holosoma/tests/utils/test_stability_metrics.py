"""Synthetic geometry, events and reporting only; no policy evaluation."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from holosoma.utils.stability_metrics import SupportConfig, SupportRecorder, hull_margin, recovery_events, touchdown_events
from holosoma.utils.hardware_metrics import save_hardware

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location('balance_plot_test', ROOT / 'scripts/plot_balance_evaluation.py')
plotter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plotter)


def fake_campaign(output):
    """Small complete recording fixture for the CSV/PDF reporting pipeline."""
    for method in ('omni', 'current_pipeline'):
        for seed in (1, 2):
            folder = Path(output) / 'runs' / f'seed_{seed:02d}' / method
            folder.mkdir(parents=True)
            n, j = 16, 2
            report = dict(dt=.02, reference_frames=20)
            (folder / 'summary.json').write_text(json.dumps(report))
            reset = np.zeros(n, bool)
            if method == 'omni':
                reset[9] = True
            frames = np.arange(n) + 1
            if reset.any():
                frames[10:] = np.arange(6) + 1
            np.savez(folder / 'metrics.npz', reference_frame=frames, reset=reset,
                     aligned_body_error_m=np.ones(n) * .05 * seed, root_xy_error_m=np.ones(n) * .1,
                     reward=np.ones(n) * .03)
            slip = np.ones((n, 2)) * .02
            slip[4] = np.nan
            margin = np.ones(n) * .01
            margin[4] = np.nan
            np.savez(folder / 'stability_raw.npz', com_margin_m=margin, contact_slip_speed_m_s=slip)
            overall = dict(unplanned_touchdown_candidates=1, unplanned_touchdown_candidates_per_min=2.,
                           stance_contact_slip_mean_m_s=.02, stance_contact_slip_p95_m_s=.02,
                           com_outside_support_fraction=0., com_outside_distance_mean_m=0.,
                           com_outside_distance_p95_m=0., no_foot_support_fraction=1 / n,
                           degenerate_support_fraction=0., root_xy_error_mean_m=.1)
            (folder / 'stability_summary.json').write_text(json.dumps(dict(
                overall=overall, config={}, reference_contacts_source='synthetic')))
            save_hardware(folder, dict(q_substep=np.zeros((n, 4, j)), dq_substep=np.ones((n, 4, j)),
                                       tau_substep=np.ones((n, 4, j)) * seed,
                                       target_q=np.zeros((n, j)), physics_dt=.005, control_dt=.02,
                                       effort_limits=np.ones(j) * 10, velocity_limits=np.ones(j) * 20,
                                       joint_names=['a', 'b'], episode_start=np.r_[True, reset[:-1]]))


class SupportGeometryTests(unittest.TestCase):
    def test_signed_margin_and_degenerate_hulls(self):
        box = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
        self.assertEqual(hull_margin([.5, .5], box), (.5, 2))
        self.assertAlmostEqual(hull_margin([2, 2], box)[0], -np.sqrt(2))
        self.assertEqual(hull_margin([.5, .2], [[0, 0], [1, 0], [.2, 0]]), (-.2, 1))
        self.assertEqual(hull_margin([0, 1], [[0, 0]]), (-1., 0))
        self.assertTrue(np.isnan(hull_margin([0, 0], [])[0]))

    def test_touchdown_matching_resets_and_bounces(self):
        cfg = SupportConfig(min_swing_s=.02, min_stance_s=.02, touchdown_match_s=.011)
        contact = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1], bool)
        self.assertEqual(touchdown_events(contact, 2, 2), [4, 10])
        actual = np.tile(contact[:, None], (1, 2))
        reference = actual.copy()
        reference[10:] = False
        resets = np.zeros(len(contact), bool)
        events = recovery_events(actual, reference, np.arange(len(contact)), resets, .01, 100., cfg)
        self.assertEqual(sum(not e['matched_reference'] for e in events), 2)
        # Reset before the second rise: initial contact after reset is excluded.
        resets[9] = True
        events = recovery_events(actual, reference, np.arange(len(contact)), resets, .01, 100., cfg)
        self.assertEqual(sum(not e['matched_reference'] for e in events), 0)

    def test_first_episode_mask_does_not_fill_missing_phases(self):
        values = plotter.first_episode_frame_map([1, 2, 1, 2, 3], [False, True, False, False, False],
                                                [4, 5, 40, 50, 60], 5)
        np.testing.assert_allclose(values[1:3], [4, 5])
        self.assertTrue(np.isnan(values[[0, 3, 4]]).all())
        mean, sd, count = plotter.nan_mean_sd(np.array([[1., np.nan], [3., np.nan]]))
        self.assertEqual(mean[0], 2)
        self.assertEqual(count.tolist(), [2, 0])
        self.assertTrue(np.isnan(sd[1]))

    def test_full_synthetic_report_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_campaign(directory)
            plotter.aggregate_balance(directory, [1, 2], hardware=True)
            output = Path(directory)
            summary = json.loads((output / 'balance_summary.json').read_text())
            self.assertEqual(summary['policies']['omni']['horizon_completion_fraction']['mean'], 0.)
            self.assertEqual(summary['policies']['current_pipeline']['horizon_completion_fraction']['mean'], 1.)
            self.assertEqual(summary['paired_difference_current_minus_omni']['horizon_completion_fraction']['mean'], 1.)
            for name in ('balance_comparison', 'smoothness_load_comparison', 'matched_reference_comparison'):
                self.assertGreater((output / f'{name}.png').stat().st_size, 1000)
                self.assertTrue((output / f'{name}.pdf').read_bytes().startswith(b'%PDF'))

    def test_independent_reference_fk_preserves_live_state(self):
        import mujoco
        import torch

        # Tiny synthetic model; FK only, no mj_step, controller or checkpoint.
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="pelvis"><freejoint/><geom type="sphere" pos="0 0 .5" size=".05" mass="1"/>
           <body name="left_ankle_roll_link" pos="0 .1 0"><joint name="left" axis="0 1 0"/>
            <geom type="box" size=".1 .04 .02" mass="1"/></body>
           <body name="right_ankle_roll_link" pos="0 -.1 0"><joint name="right" axis="0 1 0"/>
            <geom type="box" size=".1 .04 .02" mass="1"/></body>
          </body></worldbody></mujoco>''')
        data = mujoco.MjData(model)
        data.qpos[2] = 1.
        mujoco.mj_forward(model, data)
        before = data.qpos.copy(), data.xipos.copy(), data.qvel.copy()
        env = SimpleNamespace(num_envs=1, dt=.02, simulator=SimpleNamespace(
            root_model=model, root_data=data, body_ids=[1, 2, 3],
            body_names=['pelvis', 'left_ankle_roll_link', 'right_ankle_roll_link'],
            dof_names=['left', 'right'], dof_qpos_addrs=[7, 8],
            scene=SimpleNamespace(env_origins=torch.zeros(1, 3))))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            pose = np.zeros((5, 9))
            pose[:, 2], pose[:, 3] = .02, 1.
            np.savez(p / 'reference.npz', joint_pos=pose, joint_names=['left', 'right'], fps=50.)
            recorder = SupportRecorder(env, p / 'reference.npz')
            self.assertTrue(recorder.reference_contacts.all())
            for got, expected in zip((data.qpos, data.xipos, data.qvel), before):
                np.testing.assert_array_equal(got, expected)
            record = recorder.sample(0, True)
            self.assertEqual(record['contacts'].tolist(), [False, False])
            self.assertTrue(np.isnan(record['com_margin_m']))
            recorder.save(p, [record], dict(reference_frame=np.array([0]), reset=np.array([False]),
                                             root_xy_error_m=np.zeros(1)))
            report = json.loads((p / 'stability_summary.json').read_text())
            self.assertIsNone(report['overall']['com_outside_support_fraction'])
            self.assertEqual(report['overall']['no_foot_support_fraction'], 1.)
            # Analytical contact solve only; verify foot/ground filtering and Jacobian path.
            data.qpos[2] = .019
            mujoco.mj_forward(model, data)
            record = recorder.sample(1, True)
            self.assertEqual(record['contacts'].tolist(), [True, True])
            self.assertEqual(record['support_dimension'], 2)
            self.assertGreater(record['com_margin_m'], 0.)
            np.testing.assert_allclose(record['contact_slip_speed_m_s'], 0.)


if __name__ == '__main__':
    unittest.main()
