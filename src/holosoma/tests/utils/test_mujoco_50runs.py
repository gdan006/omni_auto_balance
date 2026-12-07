"""Statistics, resume and plotting fixtures only; no policy/simulator execution."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[4]


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


statistics = module('campaign_ci', 'evaluate_mujoco_50runs.py')
trials = module('campaign_trials', 'evaluate_dance_trials.py')


class MuJoCoCampaignTests(unittest.TestCase):
    def test_checkpoint_override_reaches_each_trial_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(output_dir=folder, resume=False, steps=None,
                                   hardware=False, stability=False, stability_config=None,
                                   motion_root=None, omni_checkpoint=folder / 'model_19999.pt',
                                   current_pipeline_checkpoint=None)

            def fake_process(command, **kwargs):
                self.assertIn('--omni-checkpoint', command)
                self.assertEqual(command[command.index('--omni-checkpoint') + 1],
                                 str(args.omni_checkpoint))
                result = folder / 'runs/seed_01/omni'
                result.mkdir()
                (result / 'summary.json').write_text('{}')

            with patch.object(trials.subprocess, 'run', side_effect=fake_process):
                trials.trial('omni', 1, args)
            self.assertEqual(trials.checkpoint_for('current_pipeline', args),
                             ROOT / 'src/holosoma/holosoma/current_pipeline/model_16000.pt')

    def test_campaign_forwards_both_checkpoints_without_running_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            omni, current = output / 'model_19999.pt', output / 'model_16000.pt'
            argv = ['evaluate_mujoco_50runs.py', '--omni-checkpoint', str(omni),
                    '--current-pipeline-checkpoint', str(current), '--output-dir', str(output)]
            with patch.object(statistics.sys, 'argv', argv), \
                    patch.object(statistics.subprocess, 'run') as run, \
                    patch.object(statistics, 'confidence_report') as report:
                statistics.main()
            command = run.call_args.args[0]
            for flag, path in (('--omni-checkpoint', omni), ('--current-pipeline-checkpoint', current)):
                self.assertEqual(command[command.index(flag) + 1], str(path))
            self.assertIn('--resume', command)
            report.assert_called_once_with(output, 1, 50)

    def test_wilson_does_not_claim_certainty_at_extremes(self):
        yes = statistics.wilson(np.ones(50))
        no = statistics.wilson(np.zeros(50))
        self.assertLess(yes['ci95_low'], 1.)
        self.assertGreater(no['ci95_high'], 0.)
        self.assertEqual(yes['mean'], 1.)
        self.assertEqual(no['mean'], 0.)

    def test_paired_constant_difference(self):
        a, b = np.array([1., 100., 10.]), np.array([3., 102., 12.])
        result = statistics.mean_ci(b - a, np.random.default_rng(1), 100)
        self.assertEqual(result['mean'], 2.)
        self.assertEqual(result['ci95_low'], 2.)
        self.assertEqual(result['ci95_high'], 2.)

    def test_resume_returns_record_without_launching_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'runs/seed_01/omni'
            folder.mkdir(parents=True)
            report = dict(seed=1, steps=3, full_reference_horizon_requested=True)
            (folder / 'summary.json').write_text(json.dumps(report))
            np.savez(folder / 'metrics.npz', reward=[1., 2., 3.])
            args = SimpleNamespace(output_dir=Path(tmp), resume=True, hardware=False, stability=False, steps=None)
            method, seed, got, duration = trials.trial('omni', 1, args)
            self.assertEqual((method, seed, duration), ('omni', 1, 0.))
            self.assertEqual(got, report)
            args.steps = 4
            with self.assertRaises(ValueError):
                trials.trial('omni', 1, args)

    def test_full_ci_report_and_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'summary.json').write_text(json.dumps(dict(same_reward_config=True)))
            rows = []
            for method in statistics.METHODS:
                for seed in (1, 2):
                    rows.append(dict(variant=method, seed=seed, first_episode_censored=seed == 1,
                                     first_episode_length_capped_s=2. * seed, mean_reward=.02 * seed,
                                     aligned_body_error_m=.1, joint_rmse_rad=.2, non_timeout_resets=2 - seed))
                    p = folder / 'runs' / f'seed_{seed:02d}' / method
                    p.mkdir(parents=True)
                    (p / 'summary.json').write_text(json.dumps(dict(duration_s=4., full_reference_horizon_requested=True)))
            with (folder / 'trials.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            statistics.confidence_report(folder, 1, 2)
            result = json.loads((folder / 'confidence_intervals.json').read_text())
            self.assertEqual(result['policies']['omni']['completion_rate']['mean'], .5)
            self.assertEqual(result['paired_difference_current_minus_omni']['mean_reward']['mean'], 0.)
            self.assertTrue((folder / 'comparison_ci95.pdf').read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
