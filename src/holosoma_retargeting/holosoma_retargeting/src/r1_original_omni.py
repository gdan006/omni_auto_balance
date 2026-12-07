"""Compatibility adapter around the unmodified R1 Omni source snapshot."""

import mujoco
import numpy as np

from holosoma_retargeting.src.omni_g1_frozen import InteractionMeshRetargeter as FrozenOmni


class R1OriginalOmniStage(FrozenOmni):
    """Only adapt the newer runner API; all retarget math stays in the snapshot."""

    def __init__(self, *args, **kwargs):
        constants = kwargs.get('task_constants', args[0] if args else None)
        if constants is None or constants.ROBOT_TYPE != 'r1':
            raise ValueError('Frozen R1 baseline requires R1 task constants')
        balance = kwargs.pop('balance', None)
        if balance is not None and balance.enable:
            raise ValueError('Frozen R1 Omni stage cannot enable balance')
        smooth_weight = kwargs.pop('smooth_weight', .2)
        if smooth_weight != .2:
            raise ValueError('Frozen R1 Omni uses the original smooth_weight=0.2')
        super().__init__(*args, **kwargs)

    def _build_transform_qdot_to_qvel_fast(self, use_world_omega=True):
        # Preserve the snapshot's root/quaternion formulas. MuJoCo 3.14 enum
        # tuple membership with numpy.int32 can be false even for a hinge:
        # restore the intended v_joint = qdot_joint identity using plain ints.
        transform = super()._build_transform_qdot_to_qvel_fast(use_world_omega)
        for joint in range(1, self.robot_model.njnt):
            kind = int(self.robot_model.jnt_type[joint])
            if kind in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                transform[int(self.robot_model.jnt_dofadr[joint]),
                          int(self.robot_model.jnt_qposadr[joint])] = 1.0
        return transform

    def retarget_motion(self, *args, initial_motion=None, initial_cost=np.nan, **kwargs):
        if initial_motion is not None:
            raise ValueError('Frozen R1 Omni must solve nominal IK, not resume balance input')
        return super().retarget_motion(*args, **kwargs)
