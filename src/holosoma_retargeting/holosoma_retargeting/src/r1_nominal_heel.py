"""Paired source/robot heel landmarks for nominal Omni, without extra heel constraints."""

import copy
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from holosoma_retargeting.src.omni_original_stage import OriginalOmniStage
from holosoma_retargeting.src.r1_initial_grounding import target_height_translation


def foot_basis(ankle, toe, knee):
    """Foot frame from ankle-to-toe and shin direction; no ground plane assumption."""
    forward = np.asarray(toe) - ankle
    length = np.linalg.norm(forward, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 1e-8):
        raise ValueError('Cannot estimate source heel from coincident/nonfinite ankle and toe')
    forward = forward / length[:, None]
    lateral = np.cross(forward, np.asarray(knee) - ankle)
    singular = np.linalg.norm(lateral, axis=1) <= 1e-8
    if singular.any():
        axis = np.eye(3)[np.argmin(np.abs(forward[singular]), axis=1)]
        lateral[singular] = np.cross(forward[singular], axis)
    lateral /= np.linalg.norm(lateral, axis=1)[:, None]
    normal = np.cross(forward, lateral)
    return np.stack([forward, lateral, normal], axis=2), length


def estimate_source_heel(ankle, toe, knee, template):
    """Transfer a robot heel template into the source foot frame at source scale."""
    robot_basis, robot_length = foot_basis(template['ankle'][None], template['toe'][None], template['knee'][None])
    coordinates = robot_basis[0].T @ (template['heel'] - template['ankle'])
    source_basis, source_length = foot_basis(ankle, toe, knee)
    return ankle + (source_basis @ coordinates) * (source_length / robot_length[0])[:, None]


def prepare_nominal_heel_model(urdf_path):
    """Add two non-colliding, massless landmark bodies; preserve all physical geometry."""
    urdf = Path(urdf_path)
    xml = urdf.with_suffix('.xml')
    output = urdf.with_name(urdf.stem + '_nominal_heel_points.urdf')
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tree = ET.parse(xml)
    heels, templates = [], []
    for side in ('left', 'right'):
        name = f'{side}_ankle_roll_link'
        body = model.body(name).id
        geoms = [g for g in range(model.ngeom)
                 if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and model.mesh(int(model.geom_dataid[g])).name == name]
        if not geoms:
            raise ValueError(f'No R1 foot mesh for heel landmark: {name}')
        geom = geoms[0]
        mesh = int(model.geom_dataid[geom])
        begin, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        world = model.mesh_vert[begin:begin + count] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        bottom = local[local[:, 2] <= local[:, 2].min() + .003]
        target = np.array([bottom[:, 0].min(), .5 * (bottom[:, 1].min() + bottom[:, 1].max())])
        scale = np.maximum(np.ptp(bottom[:, :2], axis=0), 1e-9)
        point = bottom[np.argmin(np.sum(((bottom[:, :2] - target) / scale) ** 2, axis=1))].copy()
        heel = f'{side}_nominal_heel_point'
        parent = tree.find(f".//body[@name='{name}']")
        if parent is None or tree.find(f".//body[@name='{heel}']") is not None:
            raise ValueError(f'Missing foot body or duplicate heel: {heel}')
        # A Cartesian correspondence point only: no sphere, collision or height pin.
        ET.SubElement(parent, 'body', name=heel, pos=' '.join(f'{v:.12g}' for v in point))
        heels.append(heel)
        templates.append(dict(
            ankle=data.xpos[model.body(f'{side}_ankle_pitch_link').id].copy(),
            toe=data.xpos[model.body(f'{side}_toe_target').id].copy(),
            knee=data.xpos[model.body(f'{side}_knee_link').id].copy(),
            heel=data.xpos[body] + data.xmat[body].reshape(3, 3) @ point,
        ))
    ET.indent(tree, space='  ')
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(dir=urdf.parent, suffix='.xml', delete=False) as stream:
            temporary.append(Path(stream.name))
            tree.write(stream, encoding='utf-8')
        with tempfile.NamedTemporaryFile(dir=urdf.parent, suffix='.urdf', delete=False) as stream:
            temporary.append(Path(stream.name))
            stream.write(urdf.read_bytes())
        os.replace(temporary[0], output.with_suffix('.xml'))
        os.replace(temporary[1], output)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    return output, heels, templates


class R1NominalHeelPointStage(OriginalOmniStage):
    """Ordinary Omni objective/constraints with two additional mapped landmarks."""

    def __init__(self, *args, **kwargs):
        constants = kwargs.get('task_constants', args[0] if args else None)
        if constants is None or constants.ROBOT_TYPE != 'r1':
            raise ValueError('Nominal heel-point stage requires R1 constants')
        constants = copy.copy(constants)
        self._base_source_names = list(constants.DEMO_JOINTS)
        self._source_heel_names = ['L_Heel', 'R_Heel']
        if any(name in self._base_source_names for name in self._source_heel_names):
            raise ValueError('Virtual heel names conflict with existing source landmarks')
        path, self._robot_heel_names, self._heel_templates = prepare_nominal_heel_model(constants.ROBOT_URDF_FILE)
        self._source_foot_indices = []
        for side, toe in zip(('left', 'right'), constants.TOE_NAMES, strict=True):
            def source_for_body(body):
                matches = [name for name, link in constants.JOINTS_MAPPING.items() if link == body]
                if len(matches) != 1:
                    raise ValueError(f'Heel estimation requires exactly one source mapping for {body}')
                return self._base_source_names.index(matches[0])
            self._source_foot_indices.append((source_for_body(f'{side}_ankle_pitch_link'),
                                              self._base_source_names.index(toe),
                                              source_for_body(f'{side}_knee_link')))
        constants.DEMO_JOINTS = self._base_source_names + self._source_heel_names
        constants.JOINTS_MAPPING = dict(constants.JOINTS_MAPPING)
        constants.JOINTS_MAPPING.update(zip(self._source_heel_names, self._robot_heel_names, strict=True))
        constants.ROBOT_URDF_FILE = str(path)
        if args:
            args = (constants, *args[1:])
        else:
            kwargs['task_constants'] = constants
        super().__init__(*args, **kwargs)

    def augment_source(self, human):
        if human.ndim != 3 or human.shape[1:] != (len(self._base_source_names), 3) or not np.isfinite(human).all():
            raise ValueError('Expected finite, unaugmented source joint positions for heel estimation')
        heels = [estimate_source_heel(human[:, ankle], human[:, toe], human[:, knee], template)
                 for (ankle, toe, knee), template in zip(self._source_foot_indices, self._heel_templates, strict=True)]
        return np.concatenate([human, np.stack(heels, axis=1)], axis=1)

    @staticmethod
    def balance_checkpoint_options(path):
        with np.load(path, allow_pickle=False) as saved:
            if 'nominal_target_translation_xyz' not in saved:
                raise ValueError('R1 checkpoint predates target-before-Omni alignment; rerun without --resume-retargeted')
            translation = saved['nominal_target_translation_xyz'].copy()
        return dict(source_target_translation_xyz=translation)

    def retarget_motion(self, *args, **kwargs):
        human = kwargs.get('human_joint_motions', args[0] if args else None)
        if human is None:
            raise ValueError('Source motion is required')
        original_human = np.asarray(human).copy()
        augmented = self.augment_source(original_human)
        translation = target_height_translation(
            self, original_human,
            kwargs.get('foot_sticking_sequences', args[5] if len(args) > 5 else None),
            kwargs.get('q_a_init', args[6] if len(args) > 6 else None),
        )
        augmented += translation  # Before interaction mesh construction and the ONLY nominal IK pass.
        logging.getLogger(__name__).info('R1 target translation before nominal Omni: Z=%.6f m; seed and constraints unchanged',
                                         translation[2])
        if args:
            args = (augmented, *args[1:])
        else:
            kwargs['human_joint_motions'] = augmented
        result = super().retarget_motion(*args, **kwargs)
        destination = kwargs.get('dest_res_path', args[9] if len(args) > 9 else None)
        if destination is not None:
            destination = Path(destination)
            with np.load(destination, allow_pickle=False) as saved:
                values = {name: saved[name].copy() for name in saved.files}
            # Stage 2 still takes the original source skeleton. Save the virtual
            # points separately, so source/checkpoint compatibility remains exact.
            values.update(human_joints=original_human, nominal_heel_source_points=augmented[:, -2:],
                          nominal_heel_source_names=np.array(self._source_heel_names),
                          nominal_heel_robot_links=np.array(self._robot_heel_names),
                          nominal_heel_source_method='robot_template_from_ankle_toe_knee',
                          nominal_heel_height_penalty=False, nominal_heel_extra_constraints=False,
                          nominal_target_translation_xyz=translation,
                          nominal_target_translation_rule='initial_seed_physical_clearance_source_supported',
                          nominal_target_translation_stage='before_nominal_Omni_IK')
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
