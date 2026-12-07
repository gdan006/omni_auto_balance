"""Nominal-live pose and uniform source scale, then existing R1 multiseed balance."""
import sys
import tempfile
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco
import numpy as np
import tyro
from holosoma_retargeting.examples import robot_retarget as rr
from holosoma_retargeting.examples.robot_retarget_r1_nominal_live import LiveNominalR1, initial_heel_points, lower_initial_pose
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import OmniHeight10mmMultiSeedRetargetingConfig
from holosoma_retargeting.examples.robot_retarget_smooth_legs import run as run_pair
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter

class HeadlessUniformNominal(LiveNominalR1):
    def __init__(self, *args, **kwargs):
        OriginalOmniStage.__init__(self, *args, **kwargs)
        self._live_delay, self._heel_ground_weight = 0., 10.
        self._live_frame, self._live_iteration = -1, 0
        self._live_pause = SimpleNamespace(value=False)
        self._live_status = SimpleNamespace(content='')
        self._live_marker_data = mujoco.MjData(self.robot_model)
        self._live_marker_ids = [self.robot_model.body(n).id for n in self.laplacian_match_links.values()]
        self._heel_points = initial_heel_points(self.robot_model)
    def draw_q(self, *args, **kwargs):
        pass
    def draw_keypoints(self, *args, **kwargs):
        pass
    def retarget_motion(self, *args, **kwargs):
        self._live_original_source = kwargs['human_joint_motions'].copy()
        self._live_new_targets = self._live_original_source.copy()
        self._live_initializing = True
        kwargs['human_joint_motions'] = self._live_new_targets
        kwargs['q_a_init'] = lower_initial_pose(self, kwargs['q_a_init'])
        return super().retarget_motion(*args, **kwargs)

@dataclass
class UniformBalanceConfig(OmniHeight10mmMultiSeedRetargetingConfig):
    frames: int = 500
    task_name: str = 'dance1_subject1'
    task_type: str = 'robot_only'
    robot: str = 'r1'
    data_format: str = 'lafan'
    data_path: Path = Path('demo_data/lafan')

def run(cfg):
    if (cfg.robot, cfg.task_type, cfg.data_format) != ('r1', 'robot_only', 'lafan') or cfg.resume_retargeted:
        raise ValueError('Use fresh R1 robot_only LAFAN nominal + balance')
    source = np.load(cfg.data_path / f'{cfg.task_name}.npy', allow_pickle=False)
    if not 5 <= cfg.frames <= len(source) or not np.isfinite(source[:cfg.frames]).all():
        raise ValueError('Invalid frame count or source')
    output = cfg.save_dir or Path('demo_results/r1/nominal_uniform_balance') / f'{cfg.task_name}_f0_n{cfg.frames}'
    cfg = replace(cfg, save_dir=output,
                  motion_data_config=replace(cfg.motion_data_config, robot_type='r1', data_format='lafan'),
                  retargeter=replace(cfg.retargeter, visualize=False, debug=False))
    checkpoint = output / 'omni_original' / f'{cfg.task_name}.npz'
    preprocess = rr.preprocess_motion_data
    def stage_preprocess(*args, **kwargs):
        human = preprocess(*args, **kwargs)
        if isinstance(args[1], R1MultiSeedRetargeter):
            with np.load(checkpoint, allow_pickle=False) as saved:
                human = human * float(saved['source_uniform_scale']) + saved['source_uniform_translation']
                np.testing.assert_allclose(human, saved['human_joints'], atol=1e-10)
        return human
    try:
        rr.preprocess_motion_data = stage_preprocess
        with tempfile.TemporaryDirectory(prefix='r1-uniform-balance-') as temporary:
            np.save(Path(temporary) / f'{cfg.task_name}.npy', source[:cfg.frames])
            run_pair(replace(cfg, data_path=Path(temporary)),
                     nominal_retargeter_class=HeadlessUniformNominal,
                     balance_retargeter_class=partial(R1MultiSeedRetargeter, anchor_config=cfg.anchor,
                         contact_velocity=cfg.contact_velocity, adaptive_contact=cfg.adaptive_contact,
                         omni_height=cfg.omni_height))
    finally:
        rr.preprocess_motion_data = preprocess
    destination = output / f'{cfg.task_name}.npz'
    with np.load(checkpoint, allow_pickle=False) as saved:
        alignment = {k: saved[k].copy() for k in saved.files if k.startswith('source_')}
        initial = saved['qpos'][0].copy()
    with np.load(destination, allow_pickle=False) as saved:
        values = {k: saved[k].copy() for k in saved.files}
    values.update(alignment, nominal_initial_qpos=initial)
    np.savez(destination, **values)

if __name__ == '__main__':
    run(tyro.cli(UniformBalanceConfig))
