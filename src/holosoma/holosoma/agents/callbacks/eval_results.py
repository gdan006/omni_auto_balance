"""Results callback for the unmodified eval_agent / PPO evaluation loop."""

import json
from pathlib import Path

from holosoma.agents.callbacks.dance_metrics import DanceMetricsCallback


class EvalResultsCallback(DanceMetricsCallback):
    def on_pre_evaluate_policy(self):
        super().on_pre_evaluate_policy()
        if self.env.num_envs != 1:
            raise ValueError('Results callback currently records a single evaluation environment')

    def on_post_evaluate_policy(self):
        super().on_post_evaluate_policy()
        if not self.records:
            return
        from holosoma.utils.eval_results_report import report_run

        folder = Path(self.config.output_dir)
        report_run(folder, float(self.env.dt))
        metadata = dict(original_eval_log_dir=str(self.training_loop.log_dir),
                        simulator=str(self.env.simulator.simulator_config.name),
                        num_envs=int(self.env.num_envs),
                        note='Read-only callback attached through EvalCallbacksConfig; original inference, actions, resets and evaluation loop unchanged')
        (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2))
