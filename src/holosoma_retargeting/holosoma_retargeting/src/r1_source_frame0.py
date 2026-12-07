"""R1-only registration: fit frame zero to raw human source, then freeze point offsets."""

import logging
import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage


class R1SourceFrame0Stage(OriginalOmniStage):
    """Unchanged Omni solver, original R1 landmarks; no added heel or Z grounding."""

    def __init__(self, *args, **kwargs):
        constants = kwargs.get('task_constants', args[0] if args else None)
        if constants is None or constants.ROBOT_TYPE != 'r1':
            raise ValueError('Frame-zero source alignment is R1-only')
        super().__init__(*args, **kwargs)

    def align_source(self, human, initial_pose):
        human = np.asarray(human)
        if human.ndim != 3 or human.shape[1:] != (len(self.demo_joints), 3) or not len(human):
            raise ValueError('Expected nonempty source positions with the original R1 source skeleton')
        if not np.isfinite(human).all() or initial_pose.shape != (self.nq,) or not np.isfinite(initial_pose).all():
            raise ValueError('Source and initial robot pose must be finite')
        data = mujoco.MjData(self.robot_model)
        data.qpos[:] = initial_pose
        mujoco.mj_forward(self.robot_model, data)
        offsets = np.zeros_like(human[0], dtype=float)
        robot_points = []
        for name, link in self.laplacian_match_links.items():
            point = data.xpos[self.robot_model.body(link).id].copy()
            offsets[self.demo_joints.index(name)] = point - human[0, self.demo_joints.index(name)]
            robot_points.append(point)
        # Each offset is measured ONCE. Preserve each landmark's full displacement
        # over time, rather than freezing the source or fitting it again per frame.
        return human + offsets[None], offsets, np.asarray(robot_points)

    def iterate(self, *args, **kwargs):
        # Frame 0 receives the untouched human interaction mesh. Use the SAME
        # original Omni solve as before; no extra frame-0/grounding IK pass.
        result = super().iterate(*args, **kwargs)
        if (getattr(self, '_frame0_registration_active', False)
                and kwargs.get('frame_idx', args[11] if len(args) > 11 else 0) == 0
                and self._frame0_registration is None):
            fitted = result[0].copy()
            aligned, offsets, robot_points = self.align_source(self._frame0_working_source, fitted)
            self._frame0_registration = (fitted, offsets, robot_points, aligned[0].copy())
            # The shared frame loop reads this array again for frames 1..T-1.
            # Keep its frame-0 solution unchanged; only subsequent source targets
            # use the offsets measured AFTER frame-0 IK has completed.
            self._frame0_working_source[:] = aligned
            if self.visualize and self.debug:
                self.draw_keypoints(aligned[0, self.smplh_mapped_joint_indices], name='human_kpts')
            logging.getLogger(__name__).info(
                'R1: frame-0 Omni fit complete; fixed offsets from fitted pose, max=%.6f m; no added heels',
                np.linalg.norm(offsets, axis=1).max())
        return result

    @staticmethod
    def balance_checkpoint_options(path):
        with np.load(path, allow_pickle=False) as saved:
            if 'nominal_source_alignment' not in saved or saved['nominal_source_alignment'].item() != 'fixed_frame0_fitted_robot_fk_offsets':
                raise ValueError('R1 checkpoint predates fitted frame-0 alignment; rerun without --resume-retargeted')
            names = saved['nominal_source_point_names']
            offsets = saved['nominal_source_point_offsets_xyz']
            if offsets.shape != (len(names), 3) or not np.isfinite(offsets).all():
                raise ValueError('Invalid R1 source point calibration in checkpoint')
        return dict(source_point_offsets={str(name): offset.copy() for name, offset in zip(names, offsets, strict=True)})

    def retarget_motion(self, *args, **kwargs):
        human = kwargs.get('human_joint_motions', args[0] if args else None)
        if human is None or kwargs.get('initial_motion') is not None:
            raise ValueError('Run nominal R1 frame-0 alignment freshly from human source')
        original_human = np.asarray(human).copy()
        working = original_human.astype(float, copy=True)
        self._frame0_working_source = working
        self._frame0_registration = None
        self._frame0_registration_active = True
        if args:
            args = (working, *args[1:])
        else:
            kwargs['human_joint_motions'] = working
        try:
            result = super().retarget_motion(*args, **kwargs)
        finally:
            self._frame0_registration_active = False
        if self._frame0_registration is None:
            raise RuntimeError('R1 source calibration requires a completed nominal frame-0 IK solve')
        fitted, offsets, robot_points, aligned_frame0 = self._frame0_registration
        destination = kwargs.get('dest_res_path', args[9] if len(args) > 9 else None)
        if destination is not None:
            destination = Path(destination)
            with np.load(destination, allow_pickle=False) as saved:
                values = {key: saved[key].copy() for key in saved.files}
            values.update(
                human_joints=original_human,
                nominal_source_alignment='fixed_frame0_fitted_robot_fk_offsets',
                nominal_source_point_names=np.array(self.demo_joints),
                nominal_source_point_offsets_xyz=offsets,
                nominal_source_frame0_original=original_human[0],
                nominal_source_frame0_aligned=aligned_frame0,
                nominal_robot_frame0_reference_qpos=fitted,
                nominal_robot_frame0_reference_points=robot_points,
                nominal_robot_frame0_reference_source_names=np.array(list(self.laplacian_match_links)),
                nominal_extra_heel_points=False,
                nominal_frame0_ik_source='unmodified_human_source',
                nominal_frame0_ik_repeated=False,
            )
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
