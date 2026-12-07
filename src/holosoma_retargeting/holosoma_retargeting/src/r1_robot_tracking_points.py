"""R1 tracking points calibrated directly from the initial FK pose, without fitting IK."""

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.balance_r1_multiseed import R1MultiSeedRetargeter


class RobotTrackingPointMixin:
    def __init__(self, *args, robot_tracking_offsets=None, robot_tracking_parent_links=None, **kwargs):
        self._robot_tracking_offsets = {}
        super().__init__(*args, **kwargs)
        if self.task_constants.ROBOT_TYPE != 'r1' or self.object_name != 'ground':
            raise ValueError('Initial tracking point calibration supports R1 robot_only only')
        self._robot_tracking_offsets = {}
        for name, offset in (robot_tracking_offsets or {}).items():
            value = np.asarray(offset, dtype=float)
            if name not in self.laplacian_match_links or value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('Invalid R1 robot tracking offset or correspondence name')
            self._robot_tracking_offsets[name] = value.copy()
        if self._robot_tracking_offsets and set(self._robot_tracking_offsets) != set(self.laplacian_match_links):
            raise ValueError('R1 tracking calibration must cover all mapped points')
        if robot_tracking_parent_links is not None and dict(robot_tracking_parent_links) != self.laplacian_match_links:
            raise ValueError('R1 checkpoint tracking links do not match the current mapping')

    def calibrate_robot_points(self, source_frame0, pose):
        """Set r_i = R_i(q0)^T (source_i(0) - body_i(q0)), using FK only."""
        source_frame0 = np.asarray(source_frame0)
        if source_frame0.shape != (len(self.demo_joints), 3) or not np.isfinite(source_frame0).all():
            raise ValueError('Expected the finite, original source skeleton at frame 0')
        if pose.shape != (self.nq,) or not np.isfinite(pose).all():
            raise ValueError('Invalid initial robot configuration')
        data = mujoco.MjData(self.robot_model)
        data.qpos[:] = pose
        mujoco.mj_forward(self.robot_model, data)
        self._robot_tracking_offsets = {
            name: data.xmat[self.robot_model.body(link).id].reshape(3, 3).T @ (
                source_frame0[self.demo_joints.index(name)] - data.xpos[self.robot_model.body(link).id])
            for name, link in self.laplacian_match_links.items()
        }

    def robot_tracking_points(self, pose):
        data = mujoco.MjData(self.robot_model)
        data.qpos[:] = pose
        mujoco.mj_forward(self.robot_model, data)
        return np.array([
            data.xpos[self.robot_model.body(link).id]
            + data.xmat[self.robot_model.body(link).id].reshape(3, 3)
            @ self._robot_tracking_offsets.get(name, np.zeros(3))
            for name, link in self.laplacian_match_links.items()
        ])

    def _calc_manipulator_jacobians(self, q, links, obj_frame=False, point_offsets=None):
        jacobians, positions, transform = super()._calc_manipulator_jacobians(
            q, links, obj_frame=obj_frame, point_offsets=point_offsets)
        if not self._robot_tracking_offsets or dict(links) != self.laplacian_match_links:
            return jacobians, positions, transform
        if obj_frame or point_offsets is not None:
            raise ValueError('Calibrated R1 tracking uses robot_only world positions')
        for name, link in links.items():
            body = self.robot_model.body(link).id
            local = self._robot_tracking_offsets[name]
            positions[name] = (self.robot_data.xpos[body]
                               + self.robot_data.xmat[body].reshape(3, 3) @ local).copy()
            jacobians[name] = self._calc_contact_jacobian_from_point(body, local)[:, self.q_a_indices].copy()
        return jacobians, positions, transform

    def _get_robot_link_positions(self, q, link_names):
        link_names = list(link_names)
        if self._robot_tracking_offsets and link_names == list(self.laplacian_match_links.values()):
            return self.robot_tracking_points(q)
        return super()._get_robot_link_positions(q, link_names)

    def tracking_metadata(self):
        return dict(
            robot_tracking_source_names=np.array(list(self.laplacian_match_links)),
            robot_tracking_parent_links=np.array(list(self.laplacian_match_links.values())),
            robot_tracking_local_offsets=np.array([self._robot_tracking_offsets[name]
                                                  for name in self.laplacian_match_links]),
            robot_tracking_calibration='initial_FK_no_IK',
        )


class R1RobotPointNominalStage(RobotTrackingPointMixin, OriginalOmniStage):
    @staticmethod
    def balance_checkpoint_options(path):
        with np.load(path, allow_pickle=False) as saved:
            if ('robot_tracking_calibration' not in saved
                    or saved['robot_tracking_calibration'].item() != 'initial_FK_no_IK'):
                raise ValueError('R1 checkpoint lacks initial robot point calibration; run fresh without --resume-retargeted')
            names = saved['robot_tracking_source_names']
            offsets = saved['robot_tracking_local_offsets']
            links = saved['robot_tracking_parent_links']
            if offsets.shape != (len(names), 3) or len(links) != len(names):
                raise ValueError('Invalid saved robot tracking calibration')
        return dict(robot_tracking_offsets=dict(zip(names.tolist(), offsets, strict=True)),
                    robot_tracking_parent_links=dict(zip(names.tolist(), links.tolist(), strict=True)))

    def retarget_motion(self, *args, **kwargs):
        human = kwargs.get('human_joint_motions', args[0] if args else None)
        nominal = kwargs.get('q_nominal_list', args[7] if len(args) > 7 else None)
        seed = kwargs.get('q_a_init', args[6] if len(args) > 6 else None)
        if human is None or (nominal is None and seed is None):
            raise ValueError('Original human source and initial robot configuration are required')
        if kwargs.get('initial_motion', args[10] if len(args) > 10 else None) is not None:
            raise ValueError('Nominal robot point calibration must run fresh')
        if nominal is not None:
            pose = np.asarray(nominal[0]).copy()
        else:
            pose = np.zeros(self.nq)
            pose[self.q_a_indices] = seed
        self.calibrate_robot_points(np.asarray(human)[0], pose)
        reference_points = self.robot_tracking_points(pose)
        if self.visualize:
            self.draw_q(pose)
            self.draw_keypoints(reference_points, name='robot_kpts', rgba=(0, 1, 0, 1))
        # No source edit, frame-zero fitting solve, model/mesh edit, or extra IK pass.
        result = super().retarget_motion(*args, **kwargs)
        destination = kwargs.get('dest_res_path', args[9] if len(args) > 9 else None)
        if destination is not None:
            destination = Path(destination)
            with np.load(destination, allow_pickle=False) as saved:
                values = {key: saved[key].copy() for key in saved.files}
            values.update(self.tracking_metadata(), robot_tracking_reference_qpos=pose,
                          robot_tracking_reference_points=reference_points,
                          robot_tracking_reference_source_points=np.asarray(human)[0].copy())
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


class R1RobotPointBalanceRetargeter(RobotTrackingPointMixin, R1MultiSeedRetargeter):
    def _refine_balance(self, *args, **kwargs):
        output, metadata = super()._refine_balance(*args, **kwargs)
        metadata.update(self.tracking_metadata())
        return output, metadata
