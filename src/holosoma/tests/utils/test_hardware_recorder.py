"""Fake tensors only: verify recording across an auto-reset without simulation."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from holosoma.agents.callbacks.dance_metrics import DanceMetricsCallback, DanceMetricsConfig


class RecorderTests(unittest.TestCase):
    def test_records_substeps_and_executed_target_despite_reset(self):
        command = SimpleNamespace(
            motion_cfg=SimpleNamespace(body_names_to_track=['left_ankle_roll_link', 'right_ankle_roll_link']),
            robot_body_pos_w=torch.zeros(1, 2, 3), body_pos_w=torch.zeros(1, 2, 3),
            body_pos_relative_w=torch.zeros(1, 2, 3), robot_joint_pos=torch.zeros(1, 2),
            joint_pos=torch.zeros(1, 2), time_steps=torch.tensor([0]))
        term = SimpleNamespace(torques_substep=torch.full((1, 4, 2), 6.),
                               dof_pos_substep=torch.ones(1, 4, 2), dof_vel_substep=torch.full((1, 4, 2), .5),
                               _actions_after_delay=torch.full((1, 2), .1), action_scales=torch.ones(2),
                               torques=torch.zeros(1, 2))
        env = SimpleNamespace(command_manager=SimpleNamespace(get_state=lambda _: command),
                              action_manager=SimpleNamespace(iter_terms=lambda: [('joints', term)]),
                              robot_config=SimpleNamespace(control=SimpleNamespace(control_type='P')),
                              default_dof_pos=torch.full((1, 2), .5),
                              simulator=SimpleNamespace(dof_names=['a', 'b']), torque_limits=torch.full((2,), 10.),
                              dof_vel_limits=torch.full((2,), 20.), episode_length_buf=torch.tensor([0]),
                              time_out_buf=torch.tensor([False]), dt=.02, sim_dt=.005)
        loop = SimpleNamespace(device='cpu', _unwrap_env=lambda: env)
        with tempfile.TemporaryDirectory() as directory:
            callback = DanceMetricsCallback(DanceMetricsConfig(directory, hardware=True), loop)
            callback.on_pre_evaluate_policy()
            callback.on_pre_eval_env_step({})
            self.assertIsNone(callback.pending)
            callback.on_pre_eval_env_step({'step': 0})
            # Simulate reset-time buffer changes; substep histories are preserved.
            env.default_dof_pos[:] = 200
            term.torques[:] = 0
            callback.on_post_eval_env_step(dict(rewards=torch.tensor([-.25]), dones=torch.tensor([True]),
                                               actions=torch.zeros(1, 2)))
            callback.on_post_evaluate_policy()
            saved = np.load(Path(directory) / 'hardware_raw.npz', allow_pickle=False)
            np.testing.assert_allclose(saved['tau_substep'], 6.)
            np.testing.assert_allclose(saved['target_q'], .6)
            self.assertTrue(saved['reset_after'][0])
            self.assertEqual(saved['tau_substep'].shape, (1, 4, 2))
            self.assertEqual(np.load(Path(directory) / 'metrics.npz')['reward'][0], -.25)


if __name__ == '__main__':
    unittest.main()
