"""R1 adapter: original baseline unchanged, physical sole markers for balance only."""

import copy
import logging
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from holosoma_retargeting.src.balance_omni_height_10mm_multiseed import OmniHeight10mmMultiSeedRetargeter
from holosoma_retargeting.src.r1_initial_grounding import translate_target_contexts

LOGGER = logging.getLogger(__name__)


def prepare_r1_balance_model(urdf_path):
    """G1-style four 5 mm sole spheres per R1 foot; no new joints or mass."""
    urdf = Path(urdf_path)
    xml = urdf.with_suffix(".xml")
    output_urdf = urdf.with_name(urdf.stem + "_balance.urdf")
    output_xml = output_urdf.with_suffix(".xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tree = ET.parse(xml)
    links = []
    for side in ("left", "right"):
        foot_name = f"{side}_ankle_roll_link"
        body = model.body(foot_name).id
        geoms = [g for g in range(model.ngeom)
                 if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and model.mesh(int(model.geom_dataid[g])).name == foot_name]
        if not geoms:
            raise ValueError(f"No physical foot mesh found for R1 {foot_name}")
        geom = geoms[0]
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[start:start + count]
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        bottom = local[local[:, 2] <= local[:, 2].min() + .003]
        # Select real mesh vertices toward the four sole corners. Do not
        # substitute the ankle origin or synthesize a floor below the mesh.
        scale = np.maximum(np.ptp(bottom[:, :2], axis=0), 1e-9)
        directions = np.array([[-1., 1.], [-1., -1.], [1., 1.], [1., -1.]])
        indices = np.argmax((bottom[:, :2] / scale) @ directions.T, axis=0)
        if len(set(indices.tolist())) != 4 or ConvexHull(bottom[indices, :2]).volume <= 1e-6:
            raise ValueError(f"Could not derive four non-collinear sole points for {foot_name}")
        element = tree.find(f".//body[@name='{foot_name}']")
        if element is None:
            raise ValueError(f"Missing R1 XML body {foot_name}")
        for index, point in enumerate(bottom[indices], 1):
            name = f"{side}_balance_sole_{index}"
            if tree.find(f".//body[@name='{name}']") is not None:
                raise ValueError(f"Source model already contains generated marker {name}")
            radius = .005
            centre = point + np.array([0., 0., radius])
            marker = ET.SubElement(element, "body", name=name, pos=" ".join(f"{v:.12g}" for v in centre))
            # Match G1's visual/contact sphere convention. Keep zero density
            # so the adapter does not alter the original R1 inertial model.
            ET.SubElement(marker, "geom", type="sphere", size=str(radius), rgba="0.2 0.2 0.2 1",
                          contype="0", conaffinity="0", density="0", group="1")
            ET.SubElement(marker, "geom", name=name, type="sphere", size=str(radius),
                          density="0", contype="1", conaffinity="1")
            links.append(name)
    # Keep the new files beside the originals so all relative mesh paths work.
    ET.indent(tree, space="  ")
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(dir=xml.parent, suffix=".xml", delete=False) as stream:
            temporary.append(Path(stream.name))
            tree.write(stream, encoding="utf-8")
        with tempfile.NamedTemporaryFile(dir=urdf.parent, suffix=".urdf", delete=False) as stream:
            temporary.append(Path(stream.name))
            with urdf.open("rb") as source:
                shutil.copyfileobj(source, stream)
        os.replace(temporary[0], output_xml)
        os.replace(temporary[1], output_urdf)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    return output_urdf, links


class R1MultiSeedRetargeter(OmniHeight10mmMultiSeedRetargeter):
    def __init__(self, *args, source_target_translation_xyz=None, source_point_offsets=None, **kwargs):
        self._source_point_offsets = {}
        for name, value in (source_point_offsets or {}).items():
            offset = np.asarray(value, dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError('Invalid fixed R1 source point offset')
            self._source_point_offsets[name] = offset.copy()
        translation = np.zeros(3) if source_target_translation_xyz is None else np.asarray(source_target_translation_xyz, dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all() or np.any(translation[:2] != 0):
            raise ValueError('R1 target height translation must be a finite Z-only vector')
        self._source_target_translation_xyz = translation.copy()
        constants = kwargs.get("task_constants", args[0] if args else None)
        if constants is None or constants.ROBOT_TYPE != "r1":
            raise ValueError("R1 balance adapter requires the configured R1 baseline")
        constants = copy.copy(constants)
        path, links = prepare_r1_balance_model(constants.ROBOT_URDF_FILE)
        constants.ROBOT_URDF_FILE = str(path)
        constants.FOOT_STICKING_LINKS = links
        if args:
            args = (constants, *args[1:])
        else:
            kwargs["task_constants"] = constants
        super().__init__(*args, **kwargs)

    def _estimate_contacts(self, source, toes, feet, sides, fps, ground, cfg):
        self._r1_source_toes = toes.copy()
        self._rate_velocity_reference_feet = None
        _, info = super()._estimate_contacts(source, toes, feet, sides, fps, ground, cfg)
        # A requested source contact must be allowed to approach the ground
        # before it qualifies for a hull/anchor. Otherwise a hovering nominal
        # foot loses the request and the executor just reuses that hover pose.
        # Hull admission still uses _current_support_contacts (10 mm); anchors
        # still require the existing actual 3 mm ground witness.
        return np.asarray(source, dtype=bool).copy(), info

    def _foot_step_limits(self, frame):
        reference = getattr(self, '_rate_velocity_reference_feet', None)
        if reference is None:
            return super()._foot_step_limits(frame)
        return (np.linalg.norm(reference[frame] - reference[max(0, frame - 1)], axis=1)
                + self.adaptive_contact.foot_velocity_margin / self.balance.fps)

    def _refine_balance(self, motion, contexts, sequences, locked, nominal, original, **kwargs):
        # The checkpoint already contains the nominal IK result for the shifted
        # targets. Never translate that solved robot trajectory a second time.
        translation = self._source_target_translation_xyz
        point_offsets = getattr(self, '_source_point_offsets', {})
        displacement = translation
        if point_offsets:
            displacement = np.array([point_offsets[name] for name in self.laplacian_match_links])
        shifted_contexts = translate_target_contexts(contexts, displacement)
        output, metadata = super()._refine_balance(
            motion, shifted_contexts, sequences, locked, nominal, original, **kwargs)
        metadata.update(
            qpos_before_balance=motion.copy(),
            balance_source_body_translation_xyz=translation.copy(),
            balance_source_body_height_alignment=('none' if not np.any(translation)
                                                   else 'target_points_before_nominal_Omni_ground_fixed'),
            balance_grounding_prepass_enabled=False,
            balance_actual_corrections_xyz_reference='nominal_Omni_checkpoint',
            balance_pipeline_stages=('nominal_Omni_SOCP_final_IK' if not np.any(translation)
                                     else 'target_Z_translation_nominal_Omni_SOCP_final_IK'),
        )
        if point_offsets:
            metadata.update(
                balance_source_body_height_alignment='fixed_frame0_fitted_robot_fk_offsets',
                balance_source_point_names=np.array(list(self.laplacian_match_links)),
                balance_source_point_offsets_xyz=displacement.copy(),
                balance_pipeline_stages='frame0_source_alignment_nominal_Omni_SOCP_final_IK',
            )
        return output, metadata

    def _save_hull(self, metadata):
        super()._save_hull(metadata)
        metadata.update(balance_contact_request_source="Omni schedule; pending landings approach ground",
                        balance_r1_grounding_fix=True)
