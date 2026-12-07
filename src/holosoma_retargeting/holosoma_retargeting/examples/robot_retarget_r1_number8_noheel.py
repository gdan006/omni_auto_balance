"""Ablation of saved menu item 8: remove only the two nominal heel correspondences."""

import os
import sys
import tempfile
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_r1_nominal_live import LiveNominalR1, NominalLiveConfig
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage

REFERENCE = Path('demo_results/r1/lafan_target_height_before_omni/'
                 'dance1_subject1_r1_10mm_multiseed_f0_n500/omni_original/'
                 'dance1_subject1_r1_10mm_multiseed_f0_n500.npz')


@dataclass
class Number8Config(NominalLiveConfig):
    reference_nominal: Path = REFERENCE


def number8_mapping(cfg):
    """Restore menu item 8's pre-SMPLH mapping, scoped to this R1 experiment."""
    if cfg.robot != 'r1' or cfg.data_format != 'lafan':
        raise ValueError('This comparison is specifically R1/LAFAN menu item 8')
    motion = replace(cfg.motion_data_config, data_format='lafan', robot_type='r1')
    mapping = dict(motion.resolved_joints_mapping)
    mapping.update(Spine1='pelvis_link', LeftArm='left_shoulder_roll_link',
                   RightArm='right_shoulder_roll_link', LeftHand='left_wrist_roll_link',
                   RightHand='right_wrist_roll_link', LeftToeBase='left_toe_target',
                   RightToeBase='right_toe_target')
    return replace(cfg, motion_data_config=replace(motion, joints_mapping=mapping))


class Number8NoHeelStage(OriginalOmniStage):
    def __init__(self, *args, reference_nominal=REFERENCE, **kwargs):
        self._number8_reference = Path(reference_nominal)
        with np.load(self._number8_reference, allow_pickle=False) as reference:
            self._number8_translation = reference['nominal_target_translation_xyz'].copy()
            self._number8_source = reference['human_joints'].copy()
        if (self._number8_translation.shape != (3,) or not np.isfinite(self._number8_translation).all()
                or np.any(self._number8_translation[:2] != 0)):
            raise ValueError('Reference must contain the original finite Z-only target translation')
        constants = kwargs.get('task_constants', args[0] if args else None)
        if constants is None or constants.ROBOT_TYPE != 'r1':
            raise ValueError('Menu item 8 is R1 only')
        super().__init__(*args, **kwargs)
        if any('heel' in name.lower() for name in self.laplacian_match_links.values()):
            raise ValueError('No-heel comparison cannot use heel correspondence bodies')

    def retarget_motion(self, *args, **kwargs):
        human = np.asarray(kwargs.get('human_joint_motions', args[0] if args else None))
        if human.shape != self._number8_source.shape or not np.allclose(human, self._number8_source, rtol=0, atol=1e-8):
            raise ValueError('Use the same 500 source frames as menu item 8 for this comparison')
        original = human.copy()
        targets = original + self._number8_translation
        if args:
            args = (targets, *args[1:])
        else:
            kwargs['human_joint_motions'] = targets
        result = super().retarget_motion(*args, **kwargs)
        destination = Path(kwargs.get('dest_res_path', args[9] if len(args) > 9 else None))
        with np.load(destination, allow_pickle=False) as saved:
            values = {key: saved[key].copy() for key in saved.files}
        values.update(human_joints=original, nominal_extra_heel_points=False,
                      nominal_target_translation_xyz=self._number8_translation,
                      nominal_comparison_reference=str(self._number8_reference),
                      nominal_comparison_change='remove_two_heel_correspondences_only')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz', delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, **values)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return result


class LiveNumber8NoHeel(Number8NoHeelStage, LiveNominalR1):
    pass


def run(cfg):
    if cfg.resume_retargeted is not None:
        raise ValueError('Recompute the nominal IK: omit --resume-retargeted')
    cfg = number8_mapping(cfg)
    cfg = replace(cfg, retargeter=replace(cfg.retargeter, visualize=True, debug=True,
                                         balance=replace(cfg.retargeter.balance, enable=False)))
    factory = robot_retarget.InteractionMeshRetargeter
    try:
        robot_retarget.InteractionMeshRetargeter = partial(
            LiveNumber8NoHeel, live_delay=cfg.live_delay, reference_nominal=cfg.reference_nominal)
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory


if __name__ == '__main__':
    run(tyro.cli(Number8Config))
