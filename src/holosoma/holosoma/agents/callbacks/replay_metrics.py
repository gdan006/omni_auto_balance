"""Read-only replay recorder: show reset markers in the terminal."""
from dataclasses import dataclass

from holosoma.agents.callbacks.dance_metrics import DanceMetricsCallback, DanceMetricsConfig


@dataclass(frozen=True)
class ReplayMetricsConfig:
    config: DanceMetricsConfig
    _target_: str = 'holosoma.agents.callbacks.replay_metrics.ReplayMetricsCallback'


class ReplayMetricsCallback(DanceMetricsCallback):
    def on_post_eval_env_step(self, actor_state):
        state = super().on_post_eval_env_step(actor_state)
        record = self.records[-1]
        if record['reset']:
            print(f'RESET: step={len(self.records)}, time={len(self.records) * self.env.dt:.2f}s, '
                  f'reference_frame_before_step={record["reference_frame"]}, '
                  f'timeout={record["timeout"]}. Reset is not necessarily a physical fall.', flush=True)
        return state
