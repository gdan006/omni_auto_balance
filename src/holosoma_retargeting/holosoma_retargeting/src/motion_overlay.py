"""Current-frame corrected/original CoM and algorithm support hull, without trails."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.src.balance import RobotBalanceKinematics, foot_side, sole_polygon
from holosoma_retargeting.src.balance_contact_transition import confirmed_contacts
from holosoma_retargeting.src.balance_omni_height import height_limited_contacts
from holosoma_retargeting.src.motion_analysis import analyze_motion
from holosoma_retargeting.src.original_xcom_overlay import load_original_com


def omni_hull_contacts(saved, config):
    """Select an explicit source schedule, without interpreting it as physical contact."""
    if getattr(config, "support_contact_mode", "recorded") == "omni":
        if "balance_contacts_source" not in saved:
            raise ValueError("Omni hull replay requires saved balance_contacts_source")
        return saved["balance_contacts_source"].astype(bool)
    if ("balance_hull_contact_mode" in saved
            and saved["balance_hull_contact_mode"].item() in ("omni_source_schedule", "omni_source_height")):
        return saved["balance_hull_contacts"].astype(bool)
    return None


def load_support_overlay(config, qpos, robot_dof, fps):
    """Prefer actual recorded balance geometry/contact timing; estimate only for legacy files."""
    with np.load(config.qpos_npz, allow_pickle=False) as saved:
        ground = float(saved["balance_ground_height"]) if "balance_ground_height" in saved else 0.0
        margin = float(saved["balance_support_margin"]) if "balance_support_margin" in saved else 0.005
        padding = float(saved["balance_xcom_support_padding"]) if "balance_xcom_support_padding" in saved else 0.02
        threshold = (
            float(saved["balance_xcom_trigger_threshold"]) if "balance_xcom_trigger_threshold" in saved else 0.01
        )
        if all(key in saved for key in ("balance_com", "balance_feet_after", "balance_foot_sides", "balance_contacts")):
            com, feet, sides, contacts = (
                saved[key].copy()
                for key in ("balance_com", "balance_feet_after", "balance_foot_sides", "balance_contacts")
            )
            omni_contacts = omni_hull_contacts(saved, config)
            source_label = "Omni source schedule (XY displacement <= 0.01 m/frame; projected footprint)"
            if (getattr(config, "support_contact_mode", "recorded") != "omni"
                    and "balance_hull_contact_mode" in saved
                    and saved["balance_hull_contact_mode"].item() == "omni_source_height"):
                source_label += f"; sole clearance <= {float(saved['balance_hull_maximum_clearance']) * 1000:g} mm"
            if omni_contacts is not None:
                contacts = omni_contacts
            if (
                com.shape != (len(qpos), 3)
                or feet.shape != (len(qpos), len(sides), 3)
                or contacts.shape != (len(qpos), 2)
            ):
                raise ValueError("Inconsistent CoM/support overlay metadata")
            if not np.isfinite(com).all() or not np.isfinite(feet).all():
                raise ValueError("Nonfinite recorded CoM/feet")
            return (
                com,
                feet,
                sides,
                contacts.astype(bool),
                ground,
                margin,
                padding + threshold,
                source_label
                if omni_contacts is not None else str(saved["balance_contact_source"].item()) if "balance_contact_source" in saved
                else "recorded algorithm contacts",
            )

    xml = config.robot_xml or str(Path(config.robot_urdf).with_suffix(".xml"))
    model = mujoco.MjModel.from_xml_path(xml)
    links = None
    for robot_type in ("g1", "t1", "r1"):
        candidate = RobotConfig(robot_type=robot_type).FOOT_STICKING_LINKS
        if all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0 for name in candidate):
            links = candidate
            break
    if links is None:
        raise ValueError("No supported sole marker layout for CoM/support overlay")
    kin = RobotBalanceKinematics(model, links)
    com, feet = kin.trajectory(qpos[:, : model.nq])
    sides = np.array([foot_side(name) for name in links])
    with np.load(config.qpos_npz, allow_pickle=False) as saved:
        if "balance_contacts" in saved:
            contacts = saved["balance_contacts"].astype(bool)
            source = "recorded algorithm contacts"
        else:
            annotations = analyze_motion(
                qpos,
                xml,
                robot_dof,
                fps,
                max_stance_speed=config.stance_speed_threshold,
                min_stance_frames=config.min_stance_frames,
            )
            contacts = annotations.stance
            source = "estimated contacts (no saved schedule)"
    return com, feet, sides, contacts, ground, margin, padding + threshold, source


def _buffer(polygon, radius):
    """Outline the same Euclidean-distance gate, with sampled round corners."""
    if radius <= 0:
        return polygon
    angle = np.arange(64) * (2 * np.pi / 64)
    offsets = radius * np.column_stack([np.cos(angle), np.sin(angle)])
    points = (polygon[:, None] + offsets).reshape(-1, 2)
    return points[ConvexHull(points).vertices]


def _segments(polygon, z):
    points = np.column_stack([polygon, np.full(len(polygon), z)]).astype(np.float32)
    return np.stack([points, np.roll(points, -1, axis=0)], axis=1)


def create_motion_overlay(server, config, qpos, robot_dof, fps):
    """Replace one red dot and the current support region on each playback tick."""
    com, feet, sides, contacts, ground, margin, gate_radius, contact_source = load_support_overlay(
        config, qpos, robot_dof, fps
    )
    marker_mask = None
    contact_height = None
    ground_admission = False
    hull_height_limit = None
    marker_heights = np.zeros(len(sides))
    penetration = .001
    if getattr(config, "qpos_npz", None) is not None:
        with np.load(config.qpos_npz, allow_pickle=False) as saved:
            if omni_hull_contacts(saved, config) is not None:
                # Same schedule as load_support_overlay; do not silently apply
                # the old 3 mm FK filter again on every playback tick.
                if (getattr(config, "support_contact_mode", "recorded") != "omni"
                        and "balance_hull_contact_mode" in saved
                        and saved["balance_hull_contact_mode"].item() == "omni_source_height"):
                    hull_height_limit = float(saved["balance_hull_maximum_clearance"])
                    marker_heights = saved["balance_marker_heights"].copy()
            elif "balance_support_marker_mask" in saved:
                marker_mask = saved["balance_support_marker_mask"].astype(bool)
                if marker_mask.shape != feet.shape[:2]:
                    raise ValueError("Invalid support marker mask shape")
                contact_height = float(saved["balance_contact_ground_tolerance"].item())
                ground_admission = ("balance_contact_admission" in saved
                                    and saved["balance_contact_admission"].item() == "one_ground_point_per_foot")
                if ground_admission:
                    marker_heights = saved["balance_marker_heights"].copy()
                    penetration = float(saved["balance_contact_penetration_tolerance"].item())
    dot = server.scene.add_point_cloud(
        "/motion/current_com_xy",
        points=np.zeros((1, 3), dtype=np.float32),
        colors=np.array([[255, 20, 20]], dtype=np.uint8),
        point_size=0.025,
        precision="float32",
        point_shape="circle",
    )
    old_com, reference_label = load_original_com(config, qpos, robot_dof, fps)
    old_dot = None
    if old_com is not None:
        old_dot = server.scene.add_point_cloud(
            "/motion/original_omni_com_xy",
            points=np.zeros((1, 3), dtype=np.float32),
            colors=np.array([[185, 35, 255]], dtype=np.uint8),
            point_size=0.023,
            precision="float32",
            point_shape="circle",
            visible=False,
        )
    placeholder = np.zeros((1, 2, 3), dtype=np.float32)
    hull_line = server.scene.add_line_segments(
        "/motion/current_support_hull",
        points=placeholder,
        colors=(30, 210, 80),
        thickness=3.0,
        thickness_units="screen",
        visible=False,
    )
    gate_line = server.scene.add_line_segments(
        "/motion/current_xcom_gate",
        points=placeholder.copy(),
        colors=(255, 200, 30),
        thickness=2.0,
        thickness_units="screen",
        visible=False,
    )
    fill = server.scene.add_mesh_simple(
        "/motion/current_support_fill",
        vertices=np.zeros((3, 3), dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        color=(30, 210, 80),
        opacity=0.18,
        side="double",
        cast_shadow=False,
        visible=False,
    )
    with server.gui.add_folder("Current CoM and support"):
        show = server.gui.add_checkbox("Show CoM and current support", initial_value=True)
        show_original = server.gui.add_checkbox("Show original Omni CoM", initial_value=True)
        show_gate = server.gui.add_checkbox("Show XCoM trigger boundary", initial_value=True)
        server.gui.add_markdown(
            "**Red:** actual CoM of the corrected motion, projected onto the ground.  \n"
            "**Purple:** actual CoM of the original Omni motion before foot correction.  \n"
            "**Green:** current support hull with the recorded inward margin.  \n"
            "**Yellow:** XCoM trigger boundary (buffer + trigger threshold); both dots show CoM.  \n"
            f"Contact source: {contact_source}. No history or future regions.  \nOriginal CoM: {reference_label}."
        )
        info = server.gui.add_markdown("")
    current_valid = [False]
    old_com_valid = [False]
    new_com_valid = [False]

    def refresh_visibility(_event=None):
        dot.visible = bool(show.value) and new_com_valid[0]
        if old_dot is not None:
            old_dot.visible = bool(show.value) and bool(show_original.value) and old_com_valid[0]
        hull_line.visible = fill.visible = bool(show.value) and current_valid[0]
        gate_line.visible = bool(show.value) and bool(show_gate.value) and current_valid[0]

    show.on_update(refresh_visibility)
    show_gate.on_update(refresh_visibility)
    show_original.on_update(refresh_visibility)

    def on_frame(frame, interp_u):
        next_frame = (frame + 1) % len(com) if config.loop else min(frame + 1, len(com) - 1)
        position = (1 - interp_u) * com[frame] + interp_u * com[next_frame]
        foot_points = (1 - interp_u) * feet[frame] + interp_u * feet[next_frame]
        new_com_valid[0] = bool(np.isfinite(position).all())
        if new_com_valid[0]:
            dot.points = np.array([[*position[:2], ground + 0.045]], dtype=np.float32)
        if old_dot is not None:
            old_position = (
                old_com[frame] if interp_u == 0 else ((1 - interp_u) * old_com[frame] + interp_u * old_com[next_frame])
            )
            old_com_valid[0] = bool(np.isfinite(old_position).all())
            if old_com_valid[0]:
                old_dot.points = np.array([[*old_position[:2], ground + 0.05]], dtype=np.float32)
        current_valid[0] = False
        status = "No contact: no support hull"
        if contacts[frame].any():
            try:
                selected = contacts[frame, sides].copy()
                if hull_height_limit is not None:
                    selected = height_limited_contacts(foot_points, contacts[frame], sides, marker_heights,
                                                       ground, hull_height_limit)[sides]
                elif ground_admission:
                    confirmed, _ = confirmed_contacts(foot_points, contacts[frame], sides, ground,
                                                       marker_heights, contact_height, penetration)
                    selected = confirmed[sides]
                elif marker_mask is not None:
                    selected &= marker_mask[frame]
                    selected &= np.abs(foot_points[:, 2] - ground) <= contact_height
                polygon = sole_polygon(foot_points[selected], margin)
                hull_line.points = _segments(polygon, ground + 0.02)
                gate_line.points = _segments(_buffer(polygon, gate_radius), ground + 0.025)
                vertices = np.column_stack([polygon, np.full(len(polygon), ground + 0.012)]).astype(np.float32)
                faces = np.array([[0, i, i + 1] for i in range(1, len(polygon) - 1)], dtype=np.uint32)
                fill.vertices = vertices
                fill.faces = faces
                current_valid[0] = True
                status = "Current contact hull"
            except ValueError as exc:
                status = f"No valid support hull: {exc}"
        refresh_visibility()
        original_xy = np.round(old_position[:2], 3).tolist() if old_dot is not None else "unavailable"
        info.content = (
            f"Frame **{frame}** | contacts L/R: {contacts[frame].tolist()}  \n"
            f"CoM XY (m): {np.round(position[:2], 3).tolist()}  \n"
            f"Original CoM XY (m): {original_xy}  \n"
            f"{status}"
        )

    on_frame(0, 0.0)
    return on_frame
