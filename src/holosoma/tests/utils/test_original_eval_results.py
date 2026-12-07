"""No simulator: check original CLI extension, read-only recording and plots."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import tyro

from holosoma.agents.callbacks.eval_results import EvalResultsCallback
from holosoma.config_types.eval_callback import EvalCallbacksConfig, EvalResultsConfig
from holosoma.utils.eval_results_report import episode_rows, report_method


class OriginalEvalResultsTests(unittest.TestCase):
    def test_optional_callback_cli(self):
        self.assertEqual(EvalCallbacksConfig().collect_active_callbacks(), {})
        cfg, unknown = tyro.cli(EvalCallbacksConfig, return_unknown_args=True, add_help=False,
                               args=['--results.config.enabled', '--results.config.output-dir', '/tmp/example',
                                     '--training.headless', 'True'])
        self.assertEqual(list(cfg.collect_active_callbacks()), ['results'])
        self.assertEqual(unknown, ['--training.headless', 'True'])

    def test_episode_boundaries_and_tail(self):
        rows = dict(reward=np.array([1., 2., -1., 4.]), reset=np.array([False, True, False, False]),
                    timeout=np.array([False, True, False, False]))
        eps = episode_rows(rows, .02)
        self.assertEqual(len(eps), 2)
        self.assertEqual(eps[0]['episode_return'], 3.)
        self.assertEqual(eps[0]['duration_s'], .04)
        self.assertTrue(eps[0]['timeout'])
        self.assertTrue(eps[1]['censored'])
        self.assertEqual(sum(e['episode_return'] for e in eps), rows['reward'].sum())

    def test_read_only_callback_and_individual_report(self):
        command = SimpleNamespace(
            motion_cfg=SimpleNamespace(body_names_to_track=['left_ankle_roll_link', 'right_ankle_roll_link']),
            robot_body_pos_w=torch.zeros(1, 2, 3), body_pos_w=torch.zeros(1, 2, 3),
            body_pos_relative_w=torch.zeros(1, 2, 3), robot_joint_pos=torch.zeros(1, 2),
            joint_pos=torch.zeros(1, 2), time_steps=torch.tensor([0]))
        env = SimpleNamespace(command_manager=SimpleNamespace(get_state=lambda _: command),
                              simulator=SimpleNamespace(simulator_config=SimpleNamespace(name='isaacsim')),
                              episode_length_buf=torch.tensor([0]), num_envs=1, dt=.02,
                              time_out_buf=torch.tensor([False]))
        loop = SimpleNamespace(device='cpu', log_dir='/tmp/original_log', _unwrap_env=lambda: env)
        with tempfile.TemporaryDirectory() as directory:
            method = Path(directory) / 'omni'
            folder = method / 'seed_01'
            callback = EvalResultsCallback(EvalResultsConfig(enabled=True, output_dir=str(folder)), loop)
            callback.on_pre_evaluate_policy()
            callback.on_pre_eval_env_step({'actions': torch.zeros(1, 2)})
            self.assertEqual(len(callback.records), 0)
            for i in range(4):
                state = dict(step=i, actions=torch.ones(1, 2), rewards=torch.tensor([float(i)]),
                             dones=torch.tensor([i == 1]))
                before = {k: v.clone() for k, v in state.items() if torch.is_tensor(v)}
                callback.on_pre_eval_env_step(state)
                callback.on_post_eval_env_step(state)
                for k, v in before.items():
                    self.assertTrue(torch.equal(state[k], v))
            callback.on_post_evaluate_policy()
            summary = json.loads((folder / 'summary.json').read_text())
            self.assertEqual(summary['total_reward'], 6.)
            self.assertEqual(summary['ended_episodes'], 1)
            self.assertEqual(summary['mean_ended_episode_duration_s'], .04)
            self.assertEqual(summary['mean_ended_episode_return'], 1.)
            self.assertTrue((folder / 'reward_episodes.pdf').read_bytes().startswith(b'%PDF'))
            report_method(method, [1])
            self.assertTrue((method / 'summary_bars.pdf').read_bytes().startswith(b'%PDF'))
            self.assertEqual(json.loads((folder / 'metadata.json').read_text())['original_eval_log_dir'], loop.log_dir)


if __name__ == '__main__':
    unittest.main()
