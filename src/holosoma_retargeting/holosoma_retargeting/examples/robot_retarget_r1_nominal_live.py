"""Observe R1 nominal Omni with the default R1 tracking-point mapping."""

import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import mujoco
import cvxpy as cp
import tyro

from holosoma_retargeting.examples import robot_retarget
from holosoma_retargeting.examples.robot_retarget_r1_multiseed import (
    OmniHeight10mmMultiSeedRetargetingConfig,
)
from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.support_hull_constraints import contact_sides


@dataclass
class NominalLiveConfig(OmniHeight10mmMultiSeedRetargetingConfig):
    live_delay: float = .05
    """Seconds to display each IK iterate; observation only."""
    heel_ground_weight: float = 10.
    """Soft heel-height tracking weight while the source foot is in stance."""


class LiveNominalR1(OriginalOmniStage):
    def __init__(self, *args, live_delay=.05, heel_ground_weight=10., **kwargs):
        if not np.isfinite(live_delay) or live_delay < 0:
            raise ValueError('live_delay must be finite and nonnegative')
        self._live_delay = live_delay
        if not np.isfinite(heel_ground_weight) or heel_ground_weight < 0:
            raise ValueError('heel_ground_weight must be finite and nonnegative')
        self._heel_ground_weight = heel_ground_weight
        super().__init__(*args, **kwargs)
        self._live_frame = -1
        self._live_iteration = 0
        # Isolate display FK from the solver's mutable MuJoCo data.
        self._live_marker_data = mujoco.MjData(self.robot_model)
        self._live_marker_ids = [self.robot_model.body(name).id for name in self.laplacian_match_links.values()]
        self._heel_points = initial_heel_points(self.robot_model)
        with self.server.gui.add_folder('Nominal Omni live IK'):
            self._live_pause = self.server.gui.add_checkbox('Pause IK', False)
            self._live_status = self.server.gui.add_markdown('Starting nominal Omni automatically. Balance disabled.')
            self.server.gui.add_markdown(
                '**Blue:** original source. **Yellow:** one fixed global scale and translation. '
                '**Green:** robot FK points.')
        print('Nominal Omni starts automatically. Open the Viser URL to observe; tick "Pause IK" to pause.', flush=True)

    def retarget_motion(self, *args, **kwargs):
        result = super().retarget_motion(*args, **kwargs)
        path = kwargs.get('dest_res_path')
        if path and hasattr(self, '_live_uniform_scale'):
            with np.load(path, allow_pickle=False) as saved:
                values = {key: saved[key].copy() for key in saved.files}
            values.update(source_alignment_method='uniform_scale_translation',
                          source_uniform_scale=self._live_uniform_scale,
                          source_uniform_translation=self._live_uniform_translation,
                          source_initial_alignment_error_m=self._live_initial_alignment_error,
                          source_alignment_original=self._live_original_source,
                          source_alignment_targets=self._live_new_targets)
            np.savez(path, **values)
        return result

    def _live_fk_points(self, pose):
        self._live_marker_data.qpos[:] = pose
        mujoco.mj_forward(self.robot_model, self._live_marker_data)
        heels = [self._live_marker_data.xpos[body]
                 + self._live_marker_data.xmat[body].reshape(3, 3) @ offset
                 for body, offset in self._heel_points]
        self.draw_keypoints(np.asarray(heels), name='robot_heel_kpts', rgba=(1, 0, 1, 1))
        return self._live_marker_data.xpos[self._live_marker_ids].copy()

    def _additional_cartesian_point_costs(self, q, increment, sticking, frame):
        contacts = contact_sides(sticking)
        self.robot_data.qpos[:] = q
        mujoco.mj_forward(self.robot_model, self.robot_data)
        ground_z = self.robot_data.geom_xpos[self.robot_model.geom('ground').id, 2]
        costs = []
        for side, (body, offset) in enumerate(self._heel_points):
            if not contacts[side]:
                continue
            point = (self.robot_data.xpos[body]
                     + self.robot_data.xmat[body].reshape(3, 3) @ offset)
            jacobian = self._calc_contact_jacobian_from_point(body, offset)
            height = point[2] - ground_z + jacobian[2, self.q_a_indices] @ increment
            costs.append(self._heel_ground_weight * cp.square(height))
        return costs

    def _current_cartesian_point_targets(self, frame):
        source = self._live_original_source if self._live_initializing else self._live_new_targets
        return source[frame, self.smplh_mapped_joint_indices]

    def iterate(self, *args, **kwargs):
        if not self._live_initializing:
            return super().iterate(*args, **kwargs)
        # Complete the first source pose before exposing live IK or its pause control.
        result = super().iterate(*args, **kwargs)
        pose = fit_initial_source_pose(self, self._live_original_source[0], result[0])
        # The initial fit can lift the root again. Ground its final pose before
        # fitting one source scale used by every subsequent frame.
        pose = ground_initial_heels(self, pose)
        result = pose, result[1]
        targets = align_source_points_to_grounded_robot(
            self, self._live_original_source, pose[self.q_a_indices])
        self._live_new_targets[:] = targets
        self._live_initializing = False
        self.draw_q(pose)
        indices = self.smplh_mapped_joint_indices
        self.draw_keypoints(self._live_original_source[0, indices],
                            name='original_source_kpts', rgba=(0, 0, 1, 1))
        self.draw_keypoints(targets[0, indices], name='human_kpts', rgba=(1, .8, 0, 1))
        self.draw_keypoints(self._live_fk_points(pose), name='robot_kpts', rgba=(0, 1, 0, 1))
        self._live_status.content = (f'Initial pose preserved. Global scale **{self._live_uniform_scale:.6f}** · '
                                     f'mean initial point error **{self._live_initial_alignment_error * 100:.2f} cm**. '
                                     'Retargeting automatically; tick Pause IK to pause.')
        while self._live_pause.value:
            time.sleep(.05)
        return result

    def solve_single_iteration(self, *args, **kwargs):
        if self._live_initializing:
            return super().solve_single_iteration(*args, **kwargs)
        frame = kwargs.get('frame_idx', 0)
        indices = self.smplh_mapped_joint_indices
        self.draw_keypoints(self._live_original_source[frame, indices],
                            name='original_source_kpts', rgba=(0, 0, 1, 1))
        self.draw_keypoints(self._live_new_targets[frame, indices],
                            name='human_kpts', rgba=(1, .8, 0, 1))
        while self._live_pause.value:
            time.sleep(.05)
        if frame != self._live_frame:
            self._live_frame, self._live_iteration = frame, 0
        # Delegate unchanged to the same solver used by the nominal R1 stage.
        result = super().solve_single_iteration(*args, **kwargs)
        self._live_iteration += 1
        self.draw_q(result[0])
        # The shared frame loop updates robot_kpts only AFTER iterate() returns.
        # Refresh that same node here so pausing within IK never shows last frame's points.
        self.draw_keypoints(self._live_fk_points(result[0]), name='robot_kpts', rgba=(0, 1, 0, 1))
        self._live_status.content = (
            f'Frame **{frame}** · IK iteration **{self._live_iteration}** · '
            f'cost **{result[1]:.6g}**\n\nNominal Omni only; balance disabled.'
        )
        if self._live_delay:
            time.sleep(self._live_delay)
        return result


def initial_heel_points(model):
    """Find one rear sole landmark per foot in body-local mesh coordinates."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = []
    for side in ('left', 'right'):
        body = model.body(f'{side}_ankle_roll_link').id
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                    and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                    and (model.geom_contype[g] or model.geom_conaffinity[g]))
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = model.mesh_vert[start:start + count] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        bottom = local[local[:, 2] <= local[:, 2].min() + 1e-6]
        points.append((body, bottom[np.argmin(bottom[:, 0])].copy()))
    return points


def lower_initial_pose(retargeter, q_init):
    """Translate only the initial root Z until the lowest physical foot touches ground."""
    model = retargeter.robot_model
    data = mujoco.MjData(model)
    data.qpos[retargeter.q_a_indices] = q_init
    mujoco.mj_forward(model, data)
    ground = model.geom('ground').id
    feet = {model.body(f'{side}_ankle_roll_link').id for side in ('left', 'right')}
    distances = [float(mujoco.mj_geomDistance(model, data, geom, ground, 100., None))
                 for geom in range(model.ngeom)
                 if model.geom_bodyid[geom] in feet
                 and (model.geom_contype[geom] or model.geom_conaffinity[geom])]
    if not distances or not np.isfinite(distances).all():
        raise ValueError('Cannot determine physical R1 initial foot clearance')
    lowered = q_init.copy()
    delta = max(0., min(distances))
    lowered[2] -= delta
    print(f'R1 initial pose: lowered root Z by {delta:.6f} m to ground the lowest foot.', flush=True)
    return lowered


def ground_initial_heels(retargeter, pose):
    """Level the initial soles with ankle joints, then lower the root to heel contact."""
    from scipy.optimize import least_squares

    model = retargeter.robot_model
    data = mujoco.MjData(model)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    bodies, soles, indices, lower, upper = [], [], [], [], []
    for side in ('left', 'right'):
        body = model.body(f'{side}_ankle_roll_link').id
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                    and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                    and (model.geom_contype[g] or model.geom_conaffinity[g]))
        mesh = model.geom_dataid[geom]
        begin, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = model.mesh_vert[begin:begin + count] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        bottom = local[local[:, 2] <= local[:, 2].min() + 1e-6]
        bodies.append(body)
        soles.append(bottom)
        for axis in ('pitch', 'roll'):
            joint = model.joint(f'{side}_ankle_{axis}_joint').id
            indices.append(model.jnt_qposadr[joint])
            lower.append(model.jnt_range[joint, 0])
            upper.append(model.jnt_range[joint, 1])
    indices = np.asarray(indices)

    def residual(values):
        data.qpos[:] = pose
        data.qpos[indices] = values
        mujoco.mj_forward(model, data)
        return np.concatenate([data.xmat[b].reshape(3, 3)[2, :2] for b in bodies])

    solution = least_squares(residual, np.clip(pose[indices], lower, upper),
                             bounds=(lower, upper), max_nfev=100,
                             ftol=1e-12, xtol=1e-12, gtol=1e-12)
    result = pose.copy()
    result[indices] = solution.x
    data.qpos[:] = result
    mujoco.mj_forward(model, data)
    heel_heights = []
    for body, bottom in zip(bodies, soles):
        heel = bottom[np.argmin(bottom[:, 0])]
        heel_heights.append(float((data.xmat[body].reshape(3, 3) @ heel + data.xpos[body])[2]))
    ground_z = float(data.geom_xpos[model.geom('ground').id, 2])
    result[2] -= min(heel_heights) - ground_z
    print(f'R1 initial heels: clearance L/R={np.asarray(heel_heights) - min(heel_heights)} m', flush=True)
    return result


def fit_initial_source_pose(retargeter, source, seed):
    """Fit physical robot landmark positions before recording source-to-target rods."""
    from scipy.optimize import least_squares

    model = retargeter.robot_model
    data = mujoco.MjData(model)
    links = list(retargeter.laplacian_match_links.values())
    body_ids = [model.body(link).id for link in links]
    targets = source[[retargeter.demo_joints.index(name)
                      for name in retargeter.laplacian_match_links]]
    indices = list(retargeter.q_a_indices[:3])
    lower, upper = [-np.inf] * 3, [np.inf] * 3
    for joint in range(model.njnt):
        address = int(model.jnt_qposadr[joint])
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE and address in retargeter.q_a_indices:
            indices.append(address)
            limits = model.jnt_range[joint] if model.jnt_limited[joint] else (-np.inf, np.inf)
            lower.append(limits[0])
            upper.append(limits[1])
    indices = np.asarray(indices)
    ground = model.geom('ground').id
    feet = {model.body(f'{side}_ankle_roll_link').id for side in ('left', 'right')}
    foot_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] in feet
                  and (model.geom_contype[i] or model.geom_conaffinity[i])]
    initial = np.clip(seed[indices], lower, upper)

    def residual(values):
        data.qpos[:] = seed
        data.qpos[indices] = values
        mujoco.mj_forward(model, data)
        errors = (data.xpos[body_ids] - targets).ravel()
        penetration = [min(0., mujoco.mj_geomDistance(model, data, geom, ground, 100., None))
                       for geom in foot_geoms]
        return np.r_[errors, .005 * (values - initial), 20. * np.asarray(penetration)]

    before = residual(initial)[:3 * len(links)].reshape(-1, 3)
    solution = least_squares(residual, initial, bounds=(lower, upper), max_nfev=200,
                             ftol=1e-9, xtol=1e-9, gtol=1e-9)
    fitted = seed.copy()
    fitted[indices] = solution.x
    after = residual(solution.x)[:3 * len(links)].reshape(-1, 3)
    print(f'R1 initial landmark fit: mean error '
          f'{np.linalg.norm(before, axis=1).mean():.4f} -> '
          f'{np.linalg.norm(after, axis=1).mean():.4f} m', flush=True)
    return fitted


def source_point_frames(human, names, point):
    """Build a local frame from the source bone and a torso orientation reference."""
    bones = {'Spine1': ('Hips', 'Spine1')}
    for side in ('Left', 'Right'):
        bones.update({
            side + 'UpLeg': (side + 'UpLeg', side + 'Leg'),
            side + 'Leg': (side + 'Leg', side + 'Foot'),
            side + 'Foot': (side + 'Foot', side + 'ToeBase'),
            side + 'ToeBase': (side + 'Foot', side + 'ToeBase'),
            side + 'Arm': (side + 'Arm', side + 'ForeArm'),
            side + 'ForeArm': (side + 'ForeArm', side + 'Hand'),
            side + 'Hand': (side + 'ForeArm', side + 'Hand'),
        })
    start, end = bones[point]
    axis = human[:, names.index(end)] - human[:, names.index(start)]
    lengths = np.linalg.norm(axis, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError(f'Degenerate source bone at {point}')
    axis = axis / lengths[:, None]
    lateral = human[:, names.index('LeftArm')] - human[:, names.index('RightArm')]
    up = human[:, names.index('Spine1')] - human[:, names.index('Hips')]
    references = np.stack([lateral, up, np.cross(lateral, up)], axis=1)
    reference_lengths = np.linalg.norm(references, axis=2, keepdims=True)
    references = references / np.maximum(reference_lengths, 1e-12)
    # Choose once per bone to avoid switching axes as the motion evolves.
    choice = np.argmax(np.linalg.norm(np.cross(axis[0], references[0]), axis=1))
    frames = np.empty((len(human), 3, 3))
    for t in range(len(human)):
        normal = np.cross(axis[t], references[t, choice])
        if np.linalg.norm(normal) < 1e-8:
            if t == 0:
                raise ValueError(f'Cannot determine initial source frame at {point}')
            # Transport the previous transverse axis through a singular alignment.
            normal = frames[t - 1, :, 2] - axis[t] * np.dot(axis[t], frames[t - 1, :, 2])
            if np.linalg.norm(normal) < 1e-8:
                normal = np.cross(axis[t], frames[t - 1, :, 1])
        normal /= np.linalg.norm(normal)
        if t and np.dot(normal, frames[t - 1, :, 2]) < 0:
            normal = -normal
        frames[t] = np.column_stack((axis[t], np.cross(normal, axis[t]), normal))
    return frames


def fit_uniform_source_scale(source_frame, robot_points):
    """Least-squares positive scalar + translation; no rotation or per-point offsets."""
    source = np.asarray(source_frame, dtype=float)
    robot = np.asarray(robot_points, dtype=float)
    if source.shape != robot.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError('Expected matching source/robot points with shape (N,3)')
    if not np.isfinite(source).all() or not np.isfinite(robot).all():
        raise ValueError('Initial source and robot points must be finite')
    center_source, center_robot = source.mean(axis=0), robot.mean(axis=0)
    x, y = source - center_source, robot - center_robot
    denominator = float(np.sum(x * x))
    if denominator <= 1e-12:
        raise ValueError('Cannot scale coincident source landmarks')
    scale = float(np.sum(x * y) / denominator)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError('Initial poses cannot be aligned by a positive scale without rotation')
    translation = center_robot - scale * center_source
    residual = scale * source + translation - robot
    return scale, translation, float(np.linalg.norm(residual, axis=1).mean())


def align_source_points_to_grounded_robot(retargeter, human, q_init):
    """One uniform scale for all source joints/frames; preserve the initial robot pose."""
    data = mujoco.MjData(retargeter.robot_model)
    data.qpos[retargeter.q_a_indices] = q_init
    mujoco.mj_forward(retargeter.robot_model, data)
    names = list(retargeter.laplacian_match_links)
    source_indices = [retargeter.demo_joints.index(name) for name in names]
    robot_points = np.array([data.xpos[retargeter.robot_model.body(
        retargeter.laplacian_match_links[name]).id] for name in names])
    scale, translation, error = fit_uniform_source_scale(human[0, source_indices], robot_points)
    retargeter._live_uniform_scale = scale
    retargeter._live_uniform_translation = translation
    retargeter._live_initial_alignment_error = error
    print(f'Uniform source scale={scale:.6f}; initial mean landmark error={error:.6f} m', flush=True)
    return np.asarray(human, dtype=float) * scale + translation


def run(cfg):
    if cfg.resume_retargeted is not None:
        raise ValueError('Live nominal IK must run fresh: omit --resume-retargeted')
    if cfg.robot != 'r1':
        raise ValueError('Use --robot r1 for the R1 live runner')
    cfg = replace(cfg, motion_data_config=replace(
        cfg.motion_data_config, data_format=cfg.data_format, robot_type='r1'))
    cfg = replace(cfg, retargeter=replace(
        cfg.retargeter, visualize=True, debug=True,
        balance=replace(cfg.retargeter.balance, enable=False),
    ))
    factory = robot_retarget.InteractionMeshRetargeter
    initialize = robot_retarget.initialize_robot_pose

    def initialize_grounded(*args, **kwargs):
        result = initialize(*args, **kwargs)
        retargeter = args[5] if len(args) > 5 else kwargs['retargeter']
        q_init = lower_initial_pose(retargeter, result[0])
        human = result[3].copy()
        retargeter._live_original_source = result[3].copy()
        retargeter._live_new_targets = human
        retargeter._live_initializing = True
        return q_init, result[1], result[2], human, result[4]

    try:
        robot_retarget.InteractionMeshRetargeter = partial(
            LiveNominalR1, live_delay=cfg.live_delay, heel_ground_weight=cfg.heel_ground_weight)
        robot_retarget.initialize_robot_pose = initialize_grounded
        robot_retarget.main(cfg)
    finally:
        robot_retarget.InteractionMeshRetargeter = factory
        robot_retarget.initialize_robot_pose = initialize


if __name__ == '__main__':
    run(tyro.cli(NominalLiveConfig))
