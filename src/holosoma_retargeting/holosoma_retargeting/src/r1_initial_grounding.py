"""Source-gated alignment of the initial R1 pose with the real ground geometry."""

import mujoco
import numpy as np


def target_height_translation(r, human, sequences, q_a_init):
    """Read-only initial FK selects a constant downward TARGET translation, not a pose edit."""
    from holosoma_retargeting.src.balance import contact_mask

    if sequences is None or q_a_init is None:
        raise ValueError('R1 target alignment requires the source schedule and initial configuration')
    toes = human[:, [r.demo_joints.index(name) for name in r.task_constants.TOE_NAMES]]
    selected = initial_support(contact_mask(sequences), toes, r.balance.fps, .05, .4,
                               r.balance.ground_height)
    if not selected.any():
        return np.zeros(3)
    model = r.robot_model
    data = mujoco.MjData(model)
    data.qpos[r.q_a_indices] = q_a_init
    mujoco.mj_forward(model, data)
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    if ground < 0:
        raise ValueError('R1 target alignment requires the real ground geometry')
    distances = [float(mujoco.mj_geomDistance(model, data, geom, ground, 100., None))
                 for geom in range(model.ngeom) if model.geom_bodyid[geom] != 0
                 and (model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0)]
    if not distances or not np.isfinite(distances).all():
        raise ValueError('Cannot determine R1 initial physical ground clearance')
    return np.array([0., 0., -max(0., min(distances))])


def translate_target_contexts(contexts, translation):
    """Move the body target prefix only; discard mesh caches and keep the ground fixed."""
    from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext

    shifted = []
    for context in contexts:
        vertices = context.vertices.copy()
        vertices[:len(context.point_sides)] += translation
        shifted.append(SourceBalanceContext(vertices, context.point_sides.copy(), context.object_points.copy()))
    return shifted


def translate_body_height_reference(motion, contexts, delta_z):
    """Shift every robot/source body point equally; leave floor/object points fixed."""
    from holosoma_retargeting.src.interaction_mesh_retargeter import SourceBalanceContext

    if not np.isfinite(delta_z):
        raise ValueError('Nonfinite R1 body height translation')
    aligned = np.asarray(motion).copy()
    aligned[:, 2] += delta_z  # A rigid base translation, never an articulation edit.
    shifted_contexts = []
    for context in contexts:
        vertices = context.vertices.copy()
        # Only the prefix corresponds to robot/human body points. Translating
        # floor samples too would cancel the intended body-to-ground correction.
        vertices[:len(context.point_sides), 2] += delta_z
        shifted_contexts.append(SourceBalanceContext(vertices, context.point_sides.copy(),
                                                     context.object_points.copy()))
    return aligned, shifted_contexts


def initial_support(source_contacts, toes, fps, source_height, vertical_speed, ground):
    """Recover frame-0 support from frame 1 only when the source is low and slow vertically."""
    contacts = np.asarray(source_contacts, dtype=bool)
    requested = contacts[0].copy()
    if not requested.any() and len(contacts) > 1:
        requested = contacts[1].copy()  # Omni's first flag is false because diff is undefined.
    low = np.isfinite(toes[0, :, 2]) & (toes[0, :, 2] <= ground + source_height)
    slow = np.ones(2, dtype=bool)
    if len(toes) > 1:
        slow = np.abs(toes[1, :, 2] - toes[0, :, 2]) * fps <= vertical_speed
    return requested & low & slow


def align_initial_pose(r, motion, source_contacts, toes):
    """Translate the floating base only; limit the drop by all enabled ground collision geometry."""
    selected = initial_support(source_contacts, toes, r.balance.fps, r.contact_velocity.source_height,
                               r.contact_velocity.vertical_speed, r.balance.ground_height)
    info = dict(support_sides=selected, applied=False, delta_z=0., reason='no_initial_source_support')
    if not selected.any():
        return None, info
    model = r.robot_model
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    if ground < 0:
        raise ValueError('Initial R1 grounding requires the configured ground geom')
    pose = motion[0].copy()
    _, initial_feet = r._balance_kinematics.forward(pose)
    initial_clearance = np.array([np.min(initial_feet[r._rate_sides == side, 2]
                                         - r._balance_kinematics.marker_heights[r._rate_sides == side]
                                         - r.balance.ground_height) for side in (0, 1)])
    if (selected & (initial_clearance >= -r.penetration_tolerance)
            & (initial_clearance <= r.contact_velocity.touch_tolerance)).any():
        info.update(reason='initial_support_already_grounded')
        return None, info
    data = r._balance_kinematics.data
    distances = []
    for geom in range(model.ngeom):
        if (model.geom_bodyid[geom] == 0
                or (model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0)):
            continue
        distance = float(mujoco.mj_geomDistance(model, data, geom, ground, 100., None))
        if np.isfinite(distance):
            distances.append(distance)
    if not distances:
        raise ValueError('No robot collision geometry available for initial ground alignment')
    # Put the lowest physical collision geometry on the plane. Sole markers
    # can sit slightly above the curved foot mesh, so using a positive mesh
    # clearance here can unnecessarily miss the existing 3 mm witness gate.
    # This is an initial condition, not a
    # per-frame root jump or an offset applied blindly to the entire clip.
    offset = -min(distances)
    pose[2] += offset
    _, feet = r._balance_kinematics.forward(pose)
    physical = r._configuration_kinematic_violation(pose, 0)
    clearance = np.array([np.min(feet[r._rate_sides == side, 2]
                                 - r._balance_kinematics.marker_heights[r._rate_sides == side]
                                 - r.balance.ground_height) for side in (0, 1)])
    witness = selected & (clearance >= -r.penetration_tolerance) & (clearance <= r.contact_velocity.touch_tolerance)
    if physical > 1e-6 or not witness.any():
        info.update(reason='rigid_alignment_requires_articulated_repair', candidate_delta_z=float(offset))
        return None, info
    info.update(applied=True, delta_z=float(offset), reason='source_supported_initial_ground_alignment',
                foot_clearances=clearance, actual_support_sides=witness)
    return pose, info
