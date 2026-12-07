from __future__ import annotations

import logging
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import cvxpy as cp  # type: ignore[import-not-found]
import mujoco  # type: ignore[import-not-found]
import numpy as np
import trimesh
import viser  # type: ignore[import-not-found]
import yourdfpy  # type: ignore[import-untyped]
from scipy import sparse as sp  # type: ignore[import-untyped]
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]
from tqdm import tqdm
from viser.extras import ViserUrdf  # type: ignore[import-not-found]

from holosoma_retargeting.config_types.retargeter import BalanceConfig, FootLockConfig, SelfCollisionConfig
from holosoma_retargeting.src.balance import (
    BalancePlanner,
    BalanceRefinementError,
    BalanceSchedule,
    BalanceTarget,
    RobotBalanceKinematics,
    balance_converged,
    balance_errors,
    balance_window_diagnostics,
    contact_mask,
    foot_side,
    motion_states,
    outside_support,
    project_support,
    shifted_source_vertices,
    sole_polygon,
    source_foot_sides,
)
from holosoma_retargeting.src.support_hull_constraints import (
    contact_sides,
    hull_length_constraints,
    hull_length_violation,
)

# Add src to path for direct execution
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

# Import with type ignore for mypy compatibility
from mujoco_utils import (  # type: ignore[import-not-found,no-redef]  # noqa: E402
    _world_mesh_from_geom,
)
from utils import (  # type: ignore[import-not-found,no-redef]  # noqa: E402
    calculate_laplacian_coordinates,
    calculate_laplacian_matrix,
    create_interaction_mesh,
    get_adjacency_list,
    transform_points_local_to_world,
    transform_points_world_to_local,
)
from viser_utils import create_motion_control_sliders  # type: ignore[import-not-found,no-redef]  # noqa: E402


@dataclass
class SourceBalanceContext:
    vertices: np.ndarray
    point_sides: np.ndarray
    object_points: np.ndarray
    cached_offset: np.ndarray | None = None
    cached_target: tuple | None = None

    def target(self, offsets):
        if self.cached_offset is None or not np.array_equal(offsets, self.cached_offset):
            edited = shifted_source_vertices(self.vertices, self.point_sides, offsets)
            vertices, tetrahedra = create_interaction_mesh(edited)
            adjacency = get_adjacency_list(tetrahedra, len(vertices))
            self.cached_target = (calculate_laplacian_coordinates(vertices, adjacency), adjacency, self.object_points)
            self.cached_offset = offsets.copy()
        return self.cached_target

    def target_point_offsets(self, offsets):
        edited = self.vertices.copy()
        if offsets.shape != (len(self.point_sides), 3):
            raise ValueError("Invalid source point displacement shape")
        edited[: len(offsets)] += offsets
        vertices, tetrahedra = create_interaction_mesh(edited)
        adjacency = get_adjacency_list(tetrahedra, len(vertices))
        return calculate_laplacian_coordinates(vertices, adjacency), adjacency, self.object_points


class InteractionMeshRetargeter:
    """
    A class to perform kinematic retargeting from human motion to a robot,
    preserving spatial relationships using an interaction mesh.
    """

    def __init__(
        self,
        task_constants: ModuleType,
        object_urdf_path: str,
        q_a_init_idx: int = -7,
        activate_foot_sticking: bool = True,
        activate_obj_non_penetration: bool = True,
        activate_joint_limits: bool = True,
        step_size: float = 0.2,
        collision_detection_threshold: float = 0.1,
        penetration_tolerance: float = 1e-3,
        foot_sticking_tolerance: float = 1e-3,
        foot_lock: FootLockConfig | None = None,
        self_collision: SelfCollisionConfig | None = None,
        visualize: bool = False,
        debug: bool = False,
        w_nominal_tracking_init: float = 5.0,
        nominal_tracking_tau: float = 10.0,
        smooth_weight: float = 0.2,
        balance: BalanceConfig | None = None,
    ):
        """This kinematic retargeter solves the diffIK problem with hard constraints in SQP style.
        During each SQP iteration, the problem is solved with the following constraints and costs:
            1. [Cost] Minimize the Laplacian deformation in the object frame.
            2. [Constraint] Enforce the non-penetration constraints w/ the ground and (if activated) the object.
            3. [Constraint] Enforce the foot sticking constraints if activated.
            4. [Constraint] Enforce the joint limits if activated.
            5. [Constraint] Enforce trust region of dq.
        The constraints are linearized and the costs are quadratic with a trust region.

        Args:
            q_a_init_idx: the index in robot's configuration where the optimization variables start. -7: starts from the
            floating base, -3: starts from the translation of the floating base, 0: starts from the actuated DOF,
            12: starts from waist, 15: starts from left shoulder
            step_size: trust region for each SQP iteration.
            collision_detection_threshold: only start to detect collision
            when the distance is smaller than this threshold.
            penetration_tolerance: tolerance for penetration when enforcing non-penetration constraints.
            foot_sticking_tolerance: tolerance for foot sticking constraints in x, y.
            foot_lock: configuration for explicit frame-range based foot locking constraints.
            nominal_tracking_tau: the time constant for the nominal tracking cost.
        """

        self.robot_model_path = task_constants.ROBOT_URDF_FILE
        self.object_model_path = object_urdf_path
        self.object_name = task_constants.OBJECT_NAME
        self.collision_detection_threshold = collision_detection_threshold
        self.activate_foot_sticking = activate_foot_sticking
        self.activate_obj_non_penetration = activate_obj_non_penetration
        self.activate_joint_limits = activate_joint_limits
        self.foot_links = dict(zip(task_constants.FOOT_STICKING_LINKS, task_constants.FOOT_STICKING_LINKS))
        self.penetration_tolerance = penetration_tolerance
        self.step_size = step_size
        self.visualize = visualize
        self.debug = debug
        self.demo_joints = task_constants.DEMO_JOINTS
        self.laplacian_match_links = task_constants.JOINTS_MAPPING
        self.task_constants = task_constants
        self.balance = balance or BalanceConfig()
        if self.balance.enable and (self.object_name != "ground" or q_a_init_idx != -7):
            raise ValueError("Balance preview currently requires robot_only/ground and q_a_init_idx=-7")
        if self.balance.enable and not activate_foot_sticking:
            raise ValueError("Balance preview requires activate_foot_sticking=True")

        self.smplh_mapped_joint_indices = [self.demo_joints.index(name) for name in self.laplacian_match_links]

        # Setup weights and parameters
        self.laplacian_weights = 10
        self.smooth_weight = smooth_weight
        # Tolerance for foot sticking constraints in x, y.
        self.foot_sticking_tolerance = foot_sticking_tolerance
        self._init_foot_lock(foot_lock)
        self._self_collision_config = self_collision

        # Setup visualization if requested
        if self.visualize:
            self._setup_visualization()

        # Load Mujoco model
        if self.object_name == "ground":
            robot_xml_path = self.robot_model_path.replace(".urdf", ".xml")
        elif self.object_name == "multi_boxes":
            robot_xml_path = self.task_constants.SCENE_XML_FILE
        else:
            robot_xml_path = self.robot_model_path.replace(".urdf", "_w_" + self.object_name + ".xml")

        self.robot_model = mujoco.MjModel.from_xml_path(robot_xml_path)
        print("Loading robot model from: ", robot_xml_path)

        self.robot_data = mujoco.MjData(self.robot_model)
        self._init_self_collision(self._self_collision_config)

        if self.robot_data.qpos.shape[0] > 7 + self.task_constants.ROBOT_DOF:
            self.has_dynamic_object = True
        else:
            self.has_dynamic_object = False
        self.nq = self.robot_model.nq
        if self.balance.enable:
            if self.has_dynamic_object:
                raise ValueError("Balance preview does not yet model independently moving objects")
            self._balance_kinematics = RobotBalanceKinematics(self.robot_model, list(self.foot_links))

        self.q_a_init_idx = q_a_init_idx
        self.q_a_indices = np.arange(7 + self.q_a_init_idx, 7 + self.task_constants.ROBOT_DOF)

        self.nq_a = len(self.q_a_indices)

        # Create complete limits with floating base (-inf, inf) and actuated joint limits
        n_floating_base = 7
        joint_names = [self.robot_model.joint(i).name for i in range(self.robot_model.njnt)]
        actuated_joints = [(i, name) for i, name in enumerate(joint_names) if name]  # Filter out None names

        large_number = 1e6
        complete_lower_limits = np.concatenate(
            [-large_number * np.ones(n_floating_base), self.robot_model.jnt_range[[i for i, _ in actuated_joints], 0]]
        )
        complete_upper_limits = np.concatenate(
            [large_number * np.ones(n_floating_base), self.robot_model.jnt_range[[i for i, _ in actuated_joints], 1]]
        )

        self.q_a_lb = complete_lower_limits[self.q_a_indices]
        self.q_a_ub = complete_upper_limits[self.q_a_indices]

        self.q_a_lb[np.array(list(self.task_constants.MANUAL_LB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_LB.values()
        )
        self.q_a_ub[np.array(list(self.task_constants.MANUAL_UB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_UB.values()
        )

        # Prevent too much waist twist
        self.Q_diag = np.zeros(self.nq_a) * 1e-3
        self.Q_diag[np.array(list(self.task_constants.MANUAL_COST.keys())).astype(int)] = list(
            self.task_constants.MANUAL_COST.values()
        )

        self.w_nominal_tracking_init = w_nominal_tracking_init
        self.nominal_tracking_tau = nominal_tracking_tau
        self.track_nominal_indices = task_constants.NOMINAL_TRACKING_INDICES

    def _init_foot_lock(self, foot_lock: FootLockConfig | None) -> None:
        """Initialize foot lock configuration and normalize window mappings."""
        self.foot_lock = foot_lock or FootLockConfig()
        self._foot_lock_windows: dict[str, tuple[tuple[int, int], ...]] = {"left": (), "right": ()}
        self._foot_lock_z_floors: dict[str, tuple[float, ...]] = {"left": (), "right": ()}
        if self.foot_lock.windows is None:
            return
        for key, windows in self.foot_lock.windows.items():
            key_lower = key.lower()
            side = None
            if key_lower.startswith("l") or ("left" in key_lower):
                side = "left"
            elif key_lower.startswith("r") or ("right" in key_lower):
                side = "right"
            if side is None:
                continue

            normalized_windows: list[tuple[int, int]] = []
            z_floors: list[float] = []
            for window in windows:
                if len(window) == 3:
                    start, end, z = int(window[0]), int(window[1]), float(window[2])
                elif len(window) == 2:
                    start, end = int(window[0]), int(window[1])
                    z = self.foot_lock.z_floor
                else:
                    raise ValueError(f"Invalid foot lock window for {key}: {window}")
                if end < start:
                    raise ValueError(f"Invalid foot lock window with end < start for {key}: {window}")
                normalized_windows.append((start, end))
                z_floors.append(z)
            self._foot_lock_windows[side] = tuple(normalized_windows)
            self._foot_lock_z_floors[side] = tuple(z_floors)

    def _init_self_collision(self, self_collision: SelfCollisionConfig | None) -> None:
        """Initialize self-collision configuration and precompute geom pairs."""
        sc = self_collision or SelfCollisionConfig()
        self._self_collision_enabled = sc.enable and len(sc.pairs) > 0
        self._self_collision_tolerance = sc.tolerance
        self._self_collision_windows: list[tuple[int, int]] | None = sc.windows
        self._self_collision_geom_pairs: list[tuple[int, int]] = []

        self._sc_last_vis_frame = -1

        if not self._self_collision_enabled:
            return

        m = self.robot_model

        # Build body_name → [geom_ids] mapping (only geoms with collision enabled)
        body_to_geoms: dict[str, list[int]] = {}
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            body_id = m.geom_bodyid[g]
            body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            body_to_geoms.setdefault(body_name, []).append(g)

        # Build geom pairs from body name pairs
        for body_a, body_b in sc.pairs:
            geoms_a = body_to_geoms.get(body_a, [])
            geoms_b = body_to_geoms.get(body_b, [])
            if not geoms_a:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_a}'")
            if not geoms_b:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_b}'")
            for ga in geoms_a:
                for gb in geoms_b:
                    self._self_collision_geom_pairs.append((ga, gb))

        print(
            f"[SelfCollision] Initialized with {len(self._self_collision_geom_pairs)} geom pairs "
            f"from {len(sc.pairs)} body pairs, tolerance={sc.tolerance}m"
        )

    def _setup_visualization(self):
        """Setup Viser visualization components."""
        self.server = viser.ViserServer()

        # 1) Ensure a world frame exists (absolute path!)
        try:
            self.server.scene.add_frame("/world", show_axes=False)
        except Exception:
            print("Starting viser")

        # Create parent frames for robot and object
        self.robot_base = self.server.scene.add_frame("/world/robot", show_axes=False)

        print("robot_model_path: ", self.robot_model_path)

        # Load robot URDF
        self.robot_urdf = yourdfpy.URDF.load(
            self.robot_model_path,
            load_meshes=True,
            build_scene_graph=True,
        )

        print("Viser using robot URDF: ", self.robot_model_path)

        # Create ViserUrdf instance for robot, attaching it to the robot_base frame
        self.viser_robot = ViserUrdf(
            self.server,
            urdf_or_path=self.robot_urdf,
            root_node_name="/world/robot",  # This links to the robot_base frame we created
        )

        # Similarly for object
        if self.object_model_path:
            self.object_base = self.server.scene.add_frame("/world/object", show_axes=False)

            self.object_urdf = yourdfpy.URDF.load(
                self.object_model_path,
                load_meshes=True,
                build_scene_graph=True,
            )

            # Create ViserUrdf instance for object, attaching it to the object_base frame
            self.viser_object = ViserUrdf(
                self.server,
                urdf_or_path=self.object_urdf,
                root_node_name="/world/object",  # This links to the object_base frame we created
            )
            print("Viser using object URDF: ", self.object_model_path)

        else:
            self.viser_object = None

        # Check the number of actuated joints and their names
        robot_joint_limits = self.viser_robot.get_actuated_joint_limits()
        print("\nRobot joints:")
        print("Number of actuated joints:", len(robot_joint_limits))
        print("Joint names:", list(robot_joint_limits.keys()))

        # Initialize robot with this configuration
        robot_initial_config = np.zeros(len(robot_joint_limits))
        self.viser_robot.update_cfg(robot_initial_config)

        # Add grid
        self.server.scene.add_grid(
            "/world/grid",
            width=8,
            height=8,
            position=(0.0, 0.0, 0.0),
        )

    def draw_mesh_from_geom(self, model, data, geom_id, geom_name, name="/mesh", color=(50, 150, 255), opacity=0.5):
        """
        Draw a single MuJoCo mesh geom (already baked to world coords) in viser.
        color is [0, 255] RGB ints; opacity is [0,1].
        """
        if not hasattr(self, "server"):
            return
        V, F = _world_mesh_from_geom(model, data, geom_id, geom_name)
        self.server.scene.add_mesh_simple(
            name,
            vertices=V.astype(np.float32),
            faces=F.astype(np.int32),
            position=(0.0, 0.0, 0.0),  # already world-frame
            color=tuple(int(c) for c in color),
            opacity=float(opacity),
        )

    def draw_mesh_pair_with_contact(
        self,
        model,
        data,
        geom_id1,
        geom_id2,
        geom1_name,
        geom2_name,
        fromto=None,
        group_name="pair",
        color1=(50, 150, 255),
        color2=(255, 120, 60),
        opacity=0.45,
        show_segment=True,
    ):
        """
        Draw two meshes and (optionally) a contact/query segment.
        Uses the existing self.draw_keypoints(...) to visualize points.
        """
        # Note: sometime geom does not have mesh, mesh_id will be -1
        if int(model.geom_dataid[geom_id1]) == -1 or int(model.geom_dataid[geom_id2]) == -1:
            return

        base = f"/{group_name}"
        # meshes
        self.draw_mesh_from_geom(model, data, geom_id1, geom1_name, name=f"{base}/mesh1", color=color1, opacity=opacity)
        self.draw_mesh_from_geom(model, data, geom_id2, geom2_name, name=f"{base}/mesh2", color=color2, opacity=opacity)

        # contact points (q: green, c: red) via your draw_keypoints
        if fromto is not None:
            q = np.asarray(fromto[:3], dtype=float)
            c = np.asarray(fromto[3:], dtype=float)

            # your existing helper (rgba expects floats 0..1)
            self.draw_keypoints(q, name=f"{group_name}_q", rgba=(0.0, 1.0, 0.0, 1.0))
            self.draw_keypoints(c, name=f"{group_name}_c", rgba=(1.0, 0.0, 0.0, 1.0))

    def retarget_motion(
        self,
        human_joint_motions,
        object_poses,
        object_poses_augmented,
        object_points_local_demo,
        object_points_local,
        foot_sticking_sequences,
        q_a_init=None,
        q_nominal_list=None,
        original=True,
        dest_res_path=None,
        initial_motion: np.ndarray | None = None,
        initial_cost: float = np.nan,
    ):
        """
        The main function to retarget an entire motion sequence frame by frame.

        Args:
            human_joint_motions (np.ndarray): (num_frames, num_joints, 3) array.
            object_poses (np.ndarray): (num_frames, 7) array of demo object poses (quat, trans).
            object_poses_augmented (np.ndarray): (num_frames, 7) array of augmented object poses (quat, trans).
            object_points_local_demo (np.ndarray | list[np.ndarray]): Demo object points in local frame.
                Single array for static points, or list of num_frames arrays for per-frame points.
            object_points_local (np.ndarray | list[np.ndarray]): Current object points in local frame.
                Single array for static points, or list of num_frames arrays for per-frame points.
            foot_sticking_sequences (list): List of foot sticking sequences for each frame.
            q_a_init (np.ndarray, optional): Initial robot configuration.
            q_a_nominal (np.ndarray, optional): Nominal robot configuration.

        Returns:
            tuple: (retargeted_motions, obj_pts_demo_list, obj_pts_list, tetrahedra)
        """
        num_frames = human_joint_motions.shape[0]
        if initial_motion is not None:
            if not self.balance.enable:
                raise ValueError("Reusing a nominal motion requires balance refinement to be enabled")
            if initial_motion.shape != (num_frames, self.nq) or not np.isfinite(initial_motion).all():
                raise ValueError(f"initial_motion must be finite with shape {(num_frames, self.nq)}")
        if isinstance(object_points_local_demo, list):
            assert len(object_points_local_demo) == num_frames, (
                f"object_points_local_demo length {len(object_points_local_demo)} != num_frames {num_frames}"
            )
        if isinstance(object_points_local, list):
            assert len(object_points_local) == num_frames, (
                f"object_points_local length {len(object_points_local)} != num_frames {num_frames}"
            )
        if q_nominal_list is not None:
            q_locked_list = q_nominal_list
        else:
            q_locked_list = np.zeros((num_frames, self.nq))
            q_locked_list[0, self.q_a_indices] = q_a_init
        q = np.copy(q_locked_list[0])
        if initial_motion is not None:
            q = initial_motion[0].copy()
        sequential_balance = self.balance.enable and self.balance.placement_optimizer in ("ipop", "socp")
        use_human_preview = sequential_balance and (
            self.balance.preview_source == "human"
            or (self.balance.preview_source == "auto" and initial_motion is None and q_nominal_list is None)
        )
        if use_human_preview and initial_motion is not None:
            raise ValueError("Human-only preview must not use --resume-retargeted")
        if (
            sequential_balance
            and self.balance.preview_source == "saved"
            and initial_motion is None
            and q_nominal_list is None
        ):
            raise ValueError("Saved preview requires --resume-retargeted or q_nominal_list")
        human_preview = None
        if use_human_preview:
            from holosoma_retargeting.src.balance_human_preview import HumanMotionPreview

            human_preview = HumanMotionPreview.from_motion(
                human_joint_motions[:, self.smplh_mapped_joint_indices],
                self.robot_model,
                list(self.laplacian_match_links.values()),
                1 / self.balance.fps,
                self.balance.human_preview_velocity_time,
            )
        # These seed poses are geometry/initialization data, never committed output.
        # In human mode their future FK CoM is NOT used by the predictor.
        preview = initial_motion.copy() if initial_motion is not None else np.tile(q, (num_frames, 1))
        if sequential_balance and initial_motion is None:
            if q_nominal_list is not None:
                preview = q_nominal_list.copy()
            else:
                # No future robot IK: translate the seed along the human root
                # trajectory solely to initialize read-only lookahead poses.
                root_name = mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, self._balance_kinematics.root)
                links = list(self.laplacian_match_links.values())
                root_index = links.index(root_name) if root_name in links else 0
                source_root = human_joint_motions[:, self.smplh_mapped_joint_indices[root_index]]
                preview[:, :2] += source_root[:, :2] - source_root[0, :2]
        retargeted_motions = [q.copy()]
        cost = initial_cost
        robot_kpts_handle_list = []

        tetrahedra = []
        balance_contexts = []
        obj_pts_demo_list = []  # scaled object pts
        obj_pts_list = []  # original size object pts

        stage = (
            "Starting motion retargeting"
            if initial_motion is None
            else "Preparing IK interaction-mesh targets (nominal IK skipped)"
        )
        if sequential_balance:
            stage = "Preparing source interaction meshes and read-only lookahead (no IK)"
        print(f"\n{stage} for {num_frames} frames...")

        with tqdm(range(num_frames)) as pbar:
            for i in pbar:
                # Get object poses and transform points
                object_quat_demo = object_poses[i, 3:]
                object_trans_demo = object_poses[i, :3]

                # Get human joint positions and create interaction mesh in object frame
                human_mapped_joints = human_joint_motions[i, self.smplh_mapped_joint_indices]

                if self.object_name == "ground":
                    human_mapped_joints_in_object = human_mapped_joints
                else:
                    human_mapped_joints_in_object = transform_points_world_to_local(
                        object_quat_demo, object_trans_demo, human_mapped_joints
                    )

                # Per-frame or static object points
                obj_pts_demo_i = (
                    object_points_local_demo[i]
                    if isinstance(object_points_local_demo, list)
                    else object_points_local_demo
                )
                obj_pts_i = object_points_local[i] if isinstance(object_points_local, list) else object_points_local

                source_vertices, source_tetrahedra = create_interaction_mesh(
                    np.vstack([human_mapped_joints_in_object, obj_pts_demo_i])
                )
                tetrahedra.append(source_tetrahedra)

                if self.debug:
                    # Only for visualization
                    object_quat = object_poses_augmented[i, 3:]
                    object_trans = object_poses_augmented[i, :3]
                    obj_pts_demo = transform_points_local_to_world(object_quat_demo, object_trans_demo, obj_pts_demo_i)
                    obj_pts = transform_points_local_to_world(object_quat, object_trans, obj_pts_i)

                    obj_pts_demo_list.append(obj_pts_demo)
                    obj_pts_list.append(obj_pts)
                    human_kpts_handle_list = self.draw_keypoints(human_mapped_joints, name="human_kpts")  # 15 X 3
                    obj_kpts_demo_handle_list = self.draw_keypoints(
                        obj_pts_demo, name="object_demo_kpts", rgba=(1, 0, 0, 1)
                    )  # 100 X 3
                    obj_kpts_handle_list = self.draw_keypoints(
                        obj_pts, name="object_kpts", rgba=(0, 1, 1, 1)
                    )  # 100 X 3

                # Create adjacency list and calculate target Laplacian coordinates
                adj_list = get_adjacency_list(source_tetrahedra, len(source_vertices))
                target_laplacian = calculate_laplacian_coordinates(source_vertices, adj_list)
                if self.balance.enable:
                    if self.balance.ik_target_mode == "source_mesh":
                        immutable_source = source_vertices.copy()
                        immutable_source.setflags(write=False)
                        balance_contexts.append(
                            SourceBalanceContext(
                                immutable_source,
                                source_foot_sides(list(self.laplacian_match_links)),
                                obj_pts_i,
                            )
                        )
                    else:
                        balance_contexts.append((target_laplacian, adj_list, obj_pts_i))

                # Run optimization
                if original:
                    w_nominal_tracking = self.w_nominal_tracking_init
                else:
                    w_nominal_tracking = self.w_nominal_tracking_init * np.exp(-i / self.nominal_tracking_tau)

                if sequential_balance:
                    q = preview[i].copy()
                elif initial_motion is None:
                    q, cost = self.iterate(
                        q_locked=q_locked_list[i],
                        q_n=q,
                        q_t_last=retargeted_motions[-1],
                        target_laplacian=target_laplacian,
                        adj_list=adj_list,
                        obj_pts_local=obj_pts_i,
                        foot_sticking=foot_sticking_sequences[i],
                        w_nominal_tracking=w_nominal_tracking,
                        q_a_nominal=(q_nominal_list[i, self.q_a_indices] if q_nominal_list is not None else None),
                        init_t=i == 0,
                        n_iter=50 if i == 0 else 10,
                        frame_idx=i,
                    )
                else:
                    q = initial_motion[i].copy()
                if self.debug and not sequential_balance:
                    robot_link_positions = self._get_robot_link_positions(
                        q, self.laplacian_match_links.values()
                    )  # 15 X 3
                    robot_kpts_handle_list = self.draw_keypoints(
                        robot_link_positions, name="robot_kpts", rgba=(0, 1, 0, 1)
                    )

                if not sequential_balance:
                    retargeted_motions.append(q.copy())
                if self.visualize and self.debug and not sequential_balance:
                    self.draw_q(q)

                pbar.set_postfix(cost=cost)

        # Remove previous debug visualization
        if self.debug:
            for handle in human_kpts_handle_list:
                handle.remove()
            human_kpts_handle_list.clear()

            for handle in obj_kpts_demo_handle_list:
                handle.remove()
            obj_kpts_demo_handle_list.clear()

            for handle in obj_kpts_handle_list:
                handle.remove()
            obj_kpts_handle_list.clear()

            for handle in robot_kpts_handle_list:
                handle.remove()
            robot_kpts_handle_list.clear()

        motion = preview.copy() if sequential_balance else np.array(retargeted_motions)[1:]
        nominal_costs = np.full(num_frames, initial_cost)

        def nominal_frame(frame, previous, stance_target=None, point_offsets=None, *, retain_best_feasible=False):
            # Ordinary Omni solve into a private trial; only commit_frame below
            # appends a pose to the robot output or publishes it to the viewer.
            lap, adj, points = (
                balance_contexts[frame].target(np.zeros((2, 2)))
                if point_offsets is None
                else balance_contexts[frame].target_point_offsets(point_offsets)
            )
            pose, value = self.iterate(
                q_locked=q_locked_list[frame],
                q_n=previous.copy(),
                q_t_last=previous.copy(),
                target_laplacian=lap,
                adj_list=adj,
                obj_pts_local=points,
                foot_sticking=foot_sticking_sequences[frame],
                w_nominal_tracking=self.w_nominal_tracking_init
                if original
                else self.w_nominal_tracking_init * np.exp(-frame / self.nominal_tracking_tau),
                q_a_nominal=None if q_nominal_list is None else q_nominal_list[frame, self.q_a_indices],
                init_t=frame == 0,
                n_iter=50 if frame == 0 else 10,
                frame_idx=frame,
                balance_target=stance_target,
                retain_best_feasible=retain_best_feasible,
            )
            nominal_costs[frame] = value
            return pose

        def source_frame(frame, previous, offsets, target):
            return nominal_frame(frame, previous, target, offsets, retain_best_feasible=target is not None)

        def commit_frame(frame, pose):
            if len(retargeted_motions) != frame + 1:
                raise RuntimeError("Robot frames must be committed exactly once in order")
            retargeted_motions.append(pose.copy())
            if self.visualize and self.debug:
                self.draw_q(pose)

        balance_metadata = {}
        if self.balance.enable:
            if dest_res_path is not None and not sequential_balance:
                destination = Path(dest_res_path)
                checkpoint = destination.with_name(f"{destination.stem}_before_balance.npz")
                np.savez(
                    checkpoint,
                    qpos=motion,
                    human_joints=human_joint_motions,
                    fps=self.balance.fps,
                    cost=cost,
                    foot_contacts=contact_mask(foot_sticking_sequences),
                    balance_checkpoint=True,
                )
                print("Saved nominal checkpoint before balance:", checkpoint)
            try:
                motion, balance_metadata = self._refine_balance(
                    motion,
                    balance_contexts,
                    foot_sticking_sequences,
                    q_locked_list,
                    q_nominal_list,
                    original,
                    **(
                        {
                            "nominal_frame": nominal_frame,
                            "on_commit": commit_frame,
                            "human_preview": human_preview,
                            "nominal_stance_frame": nominal_frame,
                            "source_frame": source_frame
                            if self.balance.touchdown_ik_timing == "leg_chain_10"
                            else None,
                        }
                        if sequential_balance
                        else {}
                    ),
                )
                if sequential_balance:
                    if "balance_joint_solver_costs" in balance_metadata:
                        nominal_costs[:] = balance_metadata["balance_joint_solver_costs"]
                    cost = nominal_costs[-1]
                    balance_metadata["balance_nominal_costs"] = nominal_costs
                    balance_metadata["balance_preview_source"] = (
                        "human_motion_robot_mass_proxy"
                        if use_human_preview
                        else "saved_motion"
                        if initial_motion is not None
                        else "q_nominal"
                        if q_nominal_list is not None
                        else "human_root_translated_seed"
                    )
                    if dest_res_path is not None:
                        destination = Path(dest_res_path)
                        checkpoint = destination.with_name(f"{destination.stem}_before_balance.npz")
                        np.savez(
                            checkpoint,
                            qpos=balance_metadata["qpos_before_balance"],
                            human_joints=human_joint_motions,
                            fps=self.balance.fps,
                            cost=cost,
                            foot_contacts=contact_mask(foot_sticking_sequences),
                            balance_checkpoint=True,
                            checkpoint_kind=balance_metadata.get("qpos_before_balance_kind", "omni_trial"),
                        )
                        print("Saved pre-IK state metadata:", checkpoint)
            except BalanceRefinementError as exc:
                if dest_res_path is not None:
                    destination = Path(dest_res_path)
                    failed_path = destination.with_name(f"{destination.stem}_balance_failed.npz")
                    np.savez(
                        failed_path,
                        **exc.diagnostics,
                        human_joints=human_joint_motions,
                        balance_failure_reason=str(exc),
                    )
                    raise RuntimeError(f"{exc} Rejected candidate saved to {failed_path}") from exc
                raise

        # Save results
        np.savez(
            dest_res_path,
            qpos=motion,
            human_joints=human_joint_motions,
            fps=self.balance.fps if self.balance.enable else 30,
            cost=cost,
            **balance_metadata,
        )
        print("Saving results to path:", dest_res_path)

        if self.visualize:
            robot_dof = len(self.viser_robot.get_actuated_joint_limits())

            create_motion_control_sliders(
                server=self.server,
                viser_robot=self.viser_robot,
                robot_base_frame=self.robot_base,
                motion_sequence=motion,
                robot_dof=robot_dof,
                viser_object=self.viser_object,
                object_base_frame=getattr(self, "object_base", None) if self.viser_object else None,
                contains_object_in_qpos=bool(self.viser_object) and bool(self.has_dynamic_object),
                initial_fps=self.balance.fps if self.balance.enable else 30,
                initial_interp_mult=2,
                loop=False,
            )

            # 4) optional: visibility toggle
            with self.server.gui.add_folder("Visibility"):
                show_meshes_cb = self.server.gui.add_checkbox("Show meshes", self.viser_robot.show_visual)

                @show_meshes_cb.on_update
                def _(_):
                    self.viser_robot.show_visual = show_meshes_cb.value
                    if self.viser_object is not None:
                        self.viser_object.show_visual = show_meshes_cb.value

        return (
            motion,
            obj_pts_demo_list,
            obj_pts_list,
            tetrahedra,
        )

    def _refine_balance(
        self,
        motion,
        contexts,
        foot_sticking_sequences,
        q_locked_list,
        q_nominal_list,
        original,
        *,
        nominal_frame=None,
        on_commit=None,
        human_preview=None,
        nominal_stance_frame=None,
        source_frame=None,
    ):
        """At each frame: XCoM trigger -> next-foot placement -> IK -> recheck."""
        cfg = self.balance
        if cfg.placement_optimizer in ("ipop", "socp"):
            from holosoma_retargeting.src.balance_ipop import refine_ipop  # noqa: PLC0415

            if cfg.ik_target_mode != "source_mesh" or cfg.touchdown_predictor != "vhip":
                raise ValueError("Foot search requires source_mesh targets and the vhip predictor")
            return refine_ipop(
                self,
                motion,
                contexts,
                contact_mask(foot_sticking_sequences),
                q_locked_list,
                q_nominal_list,
                original,
                nominal_frame=nominal_frame,
                on_commit=on_commit,
                human_preview=human_preview,
                nominal_stance_frame=nominal_stance_frame,
                source_frame=source_frame,
            )
        nominal_motion = motion.copy()
        reference_com, nominal_feet = self._balance_kinematics.trajectory(nominal_motion)
        sides = np.array([foot_side(name) for name in self.foot_links])
        reference_feet = nominal_feet.copy()
        schedule_feet = nominal_feet.copy()
        source_mode = cfg.ik_target_mode == "source_mesh"
        if source_mode:
            reference_feet = self._human_reference_feet(nominal_motion, nominal_feet, contexts, sides)
            schedule_feet = reference_feet.copy()
            # Already planted feet retain the actual robot's initial anchors.
            # Future touchdown XY comes from human source + robot sole geometry.
            schedule_feet[0] = nominal_feet[0]
        schedule = BalanceSchedule(
            schedule_feet,
            contact_mask(foot_sticking_sequences),
            sides,
            cfg,
            marker_heights=self._balance_kinematics.marker_heights,
        )
        planner = BalancePlanner(schedule, cfg)
        adjusted_phases = set()
        shifts = np.zeros((len(schedule.phases), 2))
        targets = schedule.foot_targets(shifts)
        frame_iterations = np.zeros(len(motion), dtype=int)
        trigger_distances = np.full(len(motion), np.nan)
        triggered_frames = np.zeros(len(motion), dtype=bool)
        error_names = ("capture_error", "zmp_violation", "contact_error", "swing_speed_violation")
        failed_frames = []
        history = []
        history_frames = []
        events = []
        com, feet = reference_com.copy(), nominal_feet.copy()
        with tqdm(range(len(motion)), desc="Frame-wise XCoM touchdown refinement") as progress:
            for frame in progress:
                # Only current-frame XCoM opens the correction loop. A future
                # ZMP violation or nominal anchor drift must not open it.
                _, current_xcom, _ = motion_states(com, 1 / cfg.fps, com[:, 2] - cfg.ground_height)
                distance = outside_support(current_xcom[frame], schedule.actual_support(frame, feet[frame]))
                trigger_distances[frame] = distance
                if distance <= cfg.xcom_trigger_threshold:
                    progress.set_postfix(trigger="idle", xcom=distance, iteration=0)
                    continue
                triggered_frames[frame] = True
                accepted = False
                phase_index = None
                end = min(len(motion) - 1, frame + cfg.horizon_frames - 1)
                for attempt in range(cfg.max_iterations):
                    velocity, _, zmp = motion_states(
                        com,
                        1 / cfg.fps,
                        com[:, 2] - cfg.ground_height,
                        model=cfg.touchdown_predictor,
                    )
                    update = planner.propose(
                        frame, com, velocity, zmp, feet[frame], shifts, targets, pending_phase=phase_index
                    )
                    if update is not None:
                        shifts[update.phase_index] = update.shift
                        targets = update.targets
                        touchdown = update.touchdown
                        phase_index = update.phase_index
                        adjusted_phases.add(phase_index)
                        end = min(len(motion) - 1, max(frame + cfg.horizon_frames - 1, touchdown + 2))
                        events.append(
                            (
                                frame,
                                attempt,
                                update.phase_index,
                                touchdown,
                                *update.predicted_xcom,
                                *update.ideal_position,
                                *update.position,
                                *update.current_error,
                                *update.touchdown_projection,
                                *update.ideal_shift,
                                *update.shift,
                            )
                        )
                    before_ik = balance_errors(
                        com,
                        feet,
                        targets,
                        schedule,
                        cfg,
                        frame,
                        end,
                        phase_index=phase_index,
                    )
                    if update is not None or phase_index is not None or not balance_converged(before_ik, cfg):
                        candidate = motion.copy()
                        # The 5-sample derivative stencil at checked frame `end`
                        # also reads end+1/end+2. Reconstruct those samples too;
                        # mixing corrected and nominal CoM creates false ZMP at
                        # the computational window boundary. The checked range,
                        # contact schedule and acceptance thresholds stay fixed.
                        ik_end = min(len(motion) - 1, end + 2)
                        for k in range(frame, ik_end + 1):
                            if source_mode:
                                offsets = np.array(
                                    [
                                        (targets[k, sides == side, :2] - reference_feet[k, sides == side, :2]).mean(
                                            axis=0
                                        )
                                        for side in (0, 1)
                                    ]
                                )
                                target_laplacian, adj_list, obj_pts_local = contexts[k].target(offsets)
                            else:
                                target_laplacian, adj_list, obj_pts_local = contexts[k]
                            # Continue a previously reconstructed frame when it
                            # is already near its fixed stance anchors. Always
                            # resetting to k-1 discards same-frame SQP progress
                            # on later balance passes. Only a distant nominal
                            # stance needs the sequential initialization that
                            # avoids inconsistent rigid-sole linearizations.
                            stance = schedule.contacts[k, sides]
                            seed_error = np.max(np.abs(feet[k, stance] - targets[k, stance]), initial=0)
                            seed = motion[k]
                            if k and seed_error > cfg.contact_tolerance * 1.1:
                                seed = candidate[k - 1]
                            weight = self.w_nominal_tracking_init
                            if not original:
                                weight *= np.exp(-k / self.nominal_tracking_tau)
                            try:
                                candidate[k], _ = self.iterate(
                                    q_locked=q_locked_list[k],
                                    q_n=seed,
                                    q_t_last=candidate[k - 1] if k else nominal_motion[0],
                                    target_laplacian=target_laplacian,
                                    adj_list=adj_list,
                                    obj_pts_local=obj_pts_local,
                                    foot_sticking=foot_sticking_sequences[k],
                                    w_nominal_tracking=weight,
                                    q_a_nominal=(
                                        q_nominal_list[k, self.q_a_indices] if q_nominal_list is not None else None
                                    ),
                                    n_iter=cfg.ik_iterations,
                                    frame_idx=k,
                                    balance_target=BalanceTarget(
                                        None,
                                        targets[k],
                                        schedule.contacts[k],
                                        track_swing=not source_mode,
                                    ),
                                )
                            except RuntimeError as exc:
                                raise RuntimeError(
                                    f"Balance frame {frame}, iteration {attempt + 1}, IK frame {k}, "
                                    f"touchdown phase {phase_index}: {exc}. "
                                    "Foot targets, contact timing and constraints were not relaxed."
                                ) from exc
                        motion = candidate
                        com, feet = self._balance_kinematics.trajectory(motion)
                    errors = balance_errors(
                        com,
                        feet,
                        targets,
                        schedule,
                        cfg,
                        frame,
                        end,
                        phase_index=phase_index,
                    )
                    history.append(errors)
                    history_frames.append(frame)
                    frame_iterations[frame] = attempt + 1
                    accepted = balance_converged(errors, cfg)
                    progress.set_postfix(
                        iteration=f"{attempt + 1}/{cfg.max_iterations}",
                        capture=errors["capture_error"],
                        zmp=errors["zmp_violation"],
                    )
                    if accepted:
                        break
                if not accepted:
                    failed_frames.append(frame)
                    if cfg.fail_on_nonconvergence:
                        diagnostics = balance_window_diagnostics(com, feet, schedule, cfg, frame=frame, end=end)
                        diagnostics.update(
                            {
                                "qpos": motion.copy(),
                                "qpos_before_balance": nominal_motion,
                                "fps": cfg.fps,
                                "balance_converged": False,
                                "balance_failed_frame": frame,
                                "balance_frame_iterations": frame_iterations,
                                "balance_trigger_distances": trigger_distances,
                                "balance_triggered_frames": triggered_frames,
                                "balance_xcom_trigger_threshold": cfg.xcom_trigger_threshold,
                                "balance_foot_targets": targets,
                                "balance_foot_links": np.array(list(self.foot_links)),
                                "balance_contacts": schedule.contacts,
                                "balance_phase_shifts": shifts,
                                "balance_phases": np.array([(p.side, p.start, p.end) for p in schedule.phases]),
                                "balance_planning_mode": "frame_xcom_safe_region",
                                "balance_ik_target_mode": cfg.ik_target_mode,
                                "balance_touchdown_predictor": cfg.touchdown_predictor,
                                "balance_reference_feet": reference_feet,
                                "balance_phase_index": -1 if phase_index is None else phase_index,
                                "balance_touchdown": -1 if phase_index is None else schedule.phases[phase_index].start,
                                "balance_support_margin": cfg.support_margin,
                                "balance_xcom_tolerance": cfg.xcom_tolerance,
                                "balance_zmp_tolerance": cfg.zmp_tolerance,
                                "balance_events": np.asarray(events, dtype=float).reshape(-1, 18),
                                "balance_error_names": np.array(list(errors)),
                                "balance_error_history": np.array([list(item.values()) for item in history]),
                                "balance_error_frames": np.array(history_frames),
                            }
                        )
                        raise BalanceRefinementError(
                            f"Balance frame {frame} did not converge after {cfg.max_iterations} iterations: {errors}. "
                            f"Worst ZMP frame={diagnostics['balance_worst_zmp_frame']}; "
                            f"current ZMP violation={diagnostics['balance_current_zmp_violation']:.6f} m; "
                            f"next adjusted touchdown={diagnostics['balance_touchdown']}. "
                            "Initial state, contact timing, nominal CoM height and swing shape were not changed.",
                            diagnostics,
                        )
        kinematic_violation = self._balance_kinematic_violation(motion)
        _, xcom, zmp = motion_states(
            com,
            1 / cfg.fps,
            com[:, 2] - cfg.ground_height,
            model=cfg.touchdown_predictor,
        )
        touchdown_errors = np.zeros(len(schedule.phases))
        for index in adjusted_phases:
            phase = schedule.phases[index]
            polygon = sole_polygon(feet[phase.start, sides == phase.side], cfg.support_margin)
            touchdown_errors[index] = outside_support(xcom[phase.start], polygon)
        # Later IK windows can alter derivative stencils of earlier frames.
        # Recheck the actual entire result; never infer success from event logs.
        final_errors = balance_errors(com, feet, targets, schedule, cfg, 0, len(motion) - 1)
        final_errors["capture_error"] = float(np.max(touchdown_errors, initial=0))
        final_errors["kinematic_violation"] = kinematic_violation
        converged = not failed_frames and balance_converged(final_errors, cfg)
        safe_error = np.array(
            [xcom[k] - project_support(xcom[k], schedule.actual_support(k, feet[k])) for k in range(len(motion))]
        )
        zmp_safe_error = np.array(
            [zmp[k] - project_support(zmp[k], schedule.actual_support(k, feet[k])) for k in range(len(motion))]
        )
        if not converged:
            message = (
                f"Frame-wise balance did not converge; frames={failed_frames}, "
                f"final_errors={final_errors}, touchdown_errors={touchdown_errors}"
            )
            if cfg.fail_on_nonconvergence:
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return motion, {
            "qpos_before_balance": nominal_motion,
            "balance_converged": converged,
            "balance_iterations": int(frame_iterations.max()),
            "balance_frame_iterations": frame_iterations,
            "balance_total_iterations": int(frame_iterations.sum()),
            "balance_trigger_distances": trigger_distances,
            "balance_triggered_frames": triggered_frames,
            "balance_xcom_trigger_threshold": cfg.xcom_trigger_threshold,
            "balance_com": com,
            "balance_feet": feet,
            "balance_xcom": xcom,
            "balance_zmp": zmp,
            "balance_xcom_safe_error": safe_error,
            "balance_zmp_safe_error": zmp_safe_error,
            "balance_foot_targets": targets,
            "balance_contacts": schedule.contacts,
            "balance_foot_links": np.array(list(self.foot_links)),
            "balance_phase_shifts": shifts,
            "balance_phases": np.array([(p.side, p.start, p.end) for p in schedule.phases]),
            "balance_support_margin": cfg.support_margin,
            "balance_xcom_tolerance": cfg.xcom_tolerance,
            "balance_zmp_tolerance": cfg.zmp_tolerance,
            "balance_adjusted_phases": np.array(sorted(adjusted_phases), dtype=int),
            "balance_touchdown_safe_region_error": touchdown_errors,
            "balance_final_error_names": np.array(list(final_errors)),
            "balance_final_errors": np.array(list(final_errors.values())),
            "balance_model": "vhip_zero_angular_momentum" if cfg.touchdown_predictor == "vhip" else "local_lipm_xcom",
            "balance_touchdown_predictor": cfg.touchdown_predictor,
            "balance_planning_mode": "frame_xcom_safe_region",
            "balance_ik_target_mode": cfg.ik_target_mode,
            "balance_reference_feet": reference_feet,
            "balance_event_columns": np.array(
                [
                    "frame",
                    "iteration",
                    "phase",
                    "touchdown",
                    "predicted_x",
                    "predicted_y",
                    "ideal_x",
                    "ideal_y",
                    "placed_x",
                    "placed_y",
                    "current_error_x",
                    "current_error_y",
                    "projection_x",
                    "projection_y",
                    "ideal_shift_x",
                    "ideal_shift_y",
                    "shift_x",
                    "shift_y",
                ]
            ),
            "balance_events": np.asarray(events, dtype=float).reshape(-1, 18),
            "balance_error_names": np.array(error_names),
            "balance_error_history": np.array(
                [[item[name] for name in error_names] for item in history], dtype=float
            ).reshape(-1, len(error_names)),
            "balance_error_frames": np.array(history_frames),
            "balance_failed_frames": np.array(failed_frames, dtype=int),
            "balance_kinematic_violation": kinematic_violation,
        }

    def _human_reference_feet(self, motion, nominal_feet, contexts, sides):
        """Place robot sole geometry relative to the mapped human foot landmark."""
        names = list(self.laplacian_match_links)
        labels = source_foot_sides(names)
        references = nominal_feet.copy()
        for side in (0, 1):
            candidates = np.flatnonzero(labels == side)
            # Prefer a toe/foot landmark over the ankle. Its robot counterpart
            # supplies the landmark-to-sole offset, so a toe is never silently
            # interpreted as the center of the sole.
            index = min(candidates, key=lambda i: ("toe" not in names[i].lower(), "foot" not in names[i].lower()))
            link = self.laplacian_match_links[names[index]]
            for k, q in enumerate(motion):
                robot_anchor = self._get_robot_link_positions(q, [link])[0]
                translation = contexts[k].vertices[index, :2] - robot_anchor[:2]
                references[k, sides == side, :2] += translation
        return references

    def _balance_kinematic_violation(self, motion):
        """Recheck nonlinear collision distances and joint bounds after IK."""
        return max((self._configuration_kinematic_violation(q, frame) for frame, q in enumerate(motion)), default=0.0)

    def _configuration_kinematic_violation(self, q, frame_idx, foot_sticking=None):
        """Check a normalized FK pose against the same enabled Omni inequalities."""
        residuals = dict(joint_limits=0.0, non_penetration=0.0, self_collision=0.0, support_hull=0.0)
        self._last_kinematic_residuals = residuals
        self._last_kinematic_constraint_keys = {}
        if not np.isfinite(q).all():
            return np.inf
        if self.activate_joint_limits:
            values = q[self.q_a_indices]
            residuals["joint_limits"] = max(0.0, float(np.max(self.q_a_lb - values)), float(np.max(values - self.q_a_ub)))
        _, distances = self._update_jacobians_and_phis_from_q(q)
        for key, distance in distances.items():
            error = -float(distance) - self.penetration_tolerance
            if error > residuals["non_penetration"]:
                residuals["non_penetration"] = error
                self._last_kinematic_constraint_keys["non_penetration"] = key
        _, self_distances = self._compute_self_collision_constraints(frame_idx)
        for key, distance in self_distances.items():
            error = self._self_collision_tolerance - float(distance)
            if error > residuals["self_collision"]:
                residuals["self_collision"] = error
                self._last_kinematic_constraint_keys["self_collision"] = key
        minimum_length = getattr(self, "_support_hull_minimum_length", 0.0)
        if foot_sticking is not None and minimum_length > 0:
            contacts = contact_sides(foot_sticking)
            if contacts.any():
                _, feet = self._balance_kinematics.forward(q)
                selected = np.array([contacts[foot_side(name)] for name in self.foot_links])
                residuals["support_hull"] = hull_length_violation(feet[selected, :2], minimum_length)
        return max(residuals.values())

    def solve_single_iteration(
        self,
        q_locked: np.ndarray,
        q_a_n_last: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        verbose=False,
        init_t=False,
        frame_idx: int = 0,
        balance_target: BalanceTarget | None = None,
        coupled_step=None,
        leg_motion_target=None,
        constraint_margins: dict[str | tuple, float] | None = None,
        feasibility_reference: np.ndarray | None = None,
    ):
        """The main function to solve a single iteration of the DiffIK problem.
        Args:
            q_locked: the locked robot and object configuration.
            q_a_n_last: the last optimized robot configuration at current time step.
            q_t_last: the robot and object configuration at the last time step.
            foot_sticking: a sequence of booleans indicating whether the foot [left, right] is sticking to the ground.
            smpl_joints: the (possibly scaled) SMPL joint positions to match for IK.
            q_ref: the reference robot configuration.
            smpl_joints_original: the original SMPL joint positions (used for contact matching).
            obj_original: the original object pose (used for contact matching).
            init_t: the current time step is the first time step.
            frame_idx: frame index used by explicit foot lock window constraints.
        """
        assert len(q_a_n_last) == self.nq_a
        # Restoration projects onto the ORIGINAL constraints, not onto an
        # accumulated clearance buffer from the failed source-tracking phase.
        margins = {} if feasibility_reference is not None else constraint_margins or {}
        if feasibility_reference is not None:
            if feasibility_reference.shape != (self.nq,) or not np.isfinite(feasibility_reference).all():
                raise ValueError("Feasibility reference must be a finite full current-frame pose")
            if coupled_step is not None:
                raise ValueError("Feasibility restoration requires a fixed foot plan")

        # Lock the object pose and set the current robot slice to last accepted solution
        q = np.copy(q_locked)
        q[self.q_a_indices] = q_a_n_last

        # Compute Laplacian pieces
        J_OC_dict, p_OC_dict, _ = self._calc_manipulator_jacobians(
            q, links=self.laplacian_match_links, obj_frame=(self.object_name != "ground")
        )
        robot_link_keys = list(self.laplacian_match_links.keys())
        V_r = len(robot_link_keys)
        V_o = len(obj_pts_local)
        V = V_r + V_o

        # Stack Jacobians for robot points
        J_V = np.zeros((3 * V, self.nq_a))
        for i, key in enumerate(robot_link_keys):
            J_V[3 * i : 3 * (i + 1), :] = J_OC_dict[key]

        robot_pts_local = np.array([p_OC_dict[k] for k in robot_link_keys])
        vertices = np.vstack([robot_pts_local, obj_pts_local])  # (V x 3)

        L = calculate_laplacian_matrix(vertices, adj_list)  # (V x V), EXPECT SPARSE OR SMALL
        if not sp.issparse(L):
            L = sp.csr_matrix(L)

        Kron = sp.kron(L, sp.eye(3, format="csr"), format="csr")
        J_L = Kron @ J_V

        lap0 = L @ vertices
        lap0_vec = lap0.reshape(-1)  # (3V,)
        target_lap_vec = target_laplacian.reshape(-1)  # (3V,)

        w_v = (self.laplacian_weights * np.ones(V)).astype(float)  # (V,)
        sqrt_w3 = np.sqrt(np.repeat(w_v, 3))

        # Decision variables
        dqa = cp.Variable(len(self.q_a_indices), name="dqa")
        lap_var = cp.Variable(3 * V, name="laplacian")
        foot_increment = cp.Variable(2, name="foot_increment") if coupled_step is not None else None
        if coupled_step is not None:
            target_lap_vec = target_lap_vec + coupled_step.source_jacobian @ foot_increment

        # Constraints list
        constraints = []

        # Linear equality
        constraints += [cp.Constant(J_L[:, self.q_a_indices]) @ dqa - lap_var == -lap0_vec]

        # Foot constraints (sticking + foot lock window Z pinning)
        apply_foot_sticking = (self.q_a_init_idx < 12) and self.activate_foot_sticking
        apply_foot_lock = (self.q_a_init_idx < 12) and self.foot_lock.enable
        if apply_foot_sticking or apply_foot_lock or balance_target is not None:
            J_WF_dict, p_WF_dict, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)
            minimum_length = getattr(self, "_support_hull_minimum_length", 0.0)
            if minimum_length > 0:
                contacts = contact_sides(foot_sticking)
                selected = [name for name in J_WF_dict if contacts[foot_side(name)]]
                if selected:
                    points = np.array([p_WF_dict[name][:2] for name in selected])
                    jacobians = np.array([J_WF_dict[name][:2, self.q_a_indices] for name in selected])
                    constraints.extend(
                        hull_length_constraints(points, jacobians, dqa, minimum_length + margins.get("support_hull", 0.0))
                    )

            # Foot sticking: constrain XY to stay near previous frame position
            if apply_foot_sticking and balance_target is None:
                _, p_WF_t_last_dict, _ = self._calc_manipulator_jacobians(
                    q_t_last, links=self.foot_links, obj_frame=False
                )
                left_key = right_key = None
                for key in foot_sticking:
                    if key.lower().startswith("l"):
                        left_key = key
                    elif key.lower().startswith("r"):
                        right_key = key
                if left_key is None or right_key is None:
                    raise ValueError("foot_sticking must include one left* and one right* key")

                for key, J_WF in J_WF_dict.items():
                    apply_left = ("left" in key) and foot_sticking[left_key]
                    apply_right = ("right" in key) and foot_sticking[right_key]
                    if apply_left or apply_right:
                        p_lb = p_WF_t_last_dict[key] - p_WF_dict[key] - self.foot_sticking_tolerance
                        p_ub = p_lb + 2 * self.foot_sticking_tolerance  # symmetric window

                        Jxy = J_WF[:2, self.q_a_indices]  # (2 x nq_act)
                        constraints += [
                            Jxy @ dqa >= p_lb[:2],
                            Jxy @ dqa <= p_ub[:2],
                        ]

            if balance_target is not None:
                if balance_target.fixed_stance_center:
                    for side in (0, 1):
                        if not balance_target.contacts[side]:
                            continue
                        indices = [i for i, key in enumerate(J_WF_dict) if foot_side(key) == side]
                        keys = list(J_WF_dict)
                        predictions = [p_WF_dict[keys[i]] + J_WF_dict[keys[i]] @ dqa for i in indices]
                        centre = sum(predictions) / len(predictions)
                        anchor_dims = slice(0, 2) if balance_target.stance_center_xy_only else slice(0, 3)
                        anchor_centre = balance_target.feet[indices].mean(axis=0)
                        exact_sides = getattr(balance_target, "exact_stance_center_sides", None)
                        if (getattr(balance_target, "exact_stance_center_xy", False)
                                and (exact_sides is None or exact_sides[side])):
                            constraints.append(centre[:2] == anchor_centre[:2])
                            if not balance_target.stance_center_xy_only:
                                constraints.append(cp.abs(centre[2] - anchor_centre[2]) <= self.balance.contact_tolerance)
                        else:
                            constraints.append(
                                cp.abs(centre[anchor_dims] - anchor_centre[anchor_dims]) <= self.balance.contact_tolerance
                            )
                        # Keep the contact plane, without fixing marker XY/yaw.
                        for i, prediction in zip(indices, predictions, strict=True):
                            if balance_target.stance_center_xy_only:
                                continue
                            constraints.append(
                                cp.abs(prediction[2] - balance_target.feet[i, 2]) <= self.balance.contact_tolerance
                            )
                if balance_target.relative_stance and apply_foot_sticking and not balance_target.stance_center_xy_only:
                    # Reuse Omni's original per-marker XY window relative to
                    # the previous frame. No additional angular constraint/cost.
                    _, previous_points, _ = self._calc_manipulator_jacobians(
                        q_t_last, links=self.foot_links, obj_frame=False
                    )
                    for key, jac in J_WF_dict.items():
                        if balance_target.contacts[foot_side(key)]:
                            lower = previous_points[key][:2] - p_WF_dict[key][:2] - self.foot_sticking_tolerance
                            upper = lower + 2 * self.foot_sticking_tolerance
                            constraints += [(jac @ dqa)[:2] >= lower, (jac @ dqa)[:2] <= upper]
                for marker, (key, jac) in enumerate(J_WF_dict.items()):
                    if (balance_target.contacts[foot_side(key)] and not balance_target.relative_stance
                            and not balance_target.stance_center_xy_only):
                        # Absolute XYZ anchors shared across the complete stance;
                        # multiple sole markers also prevent rotation/foot rolling.
                        residual = p_WF_dict[key] + jac @ dqa - balance_target.feet[marker]
                        constraints.append(cp.abs(residual) <= self.balance.contact_tolerance)
                    elif balance_target.track_xy_sides is not None and balance_target.track_xy_sides[foot_side(key)]:
                        # Execute an accepted future-foot plan when this frame
                        # arrives. No new objective term and no future IK.
                        residual = p_WF_dict[key][:2] + (jac @ dqa)[:2] - balance_target.feet[marker, :2]
                        constraints.append(cp.abs(residual) <= self.balance.contact_tolerance)
                    if balance_target.landing_z_sides is not None and balance_target.landing_z_sides[foot_side(key)]:
                        constraints.append(
                            cp.abs(p_WF_dict[key][2] + (jac @ dqa)[2] - balance_target.feet[marker, 2])
                            <= self.balance.contact_tolerance
                        )

            # Foot lock windows: pin Z to floor within configured frame ranges
            if apply_foot_lock:
                for key, J_WF in J_WF_dict.items():
                    z_anchor = self._is_foot_locked_in_window(key, frame_idx)
                    if z_anchor is None:
                        continue

                    z_delta = z_anchor - p_WF_dict[key][2]
                    Jz = J_WF[2, self.q_a_indices]
                    constraints += [
                        Jz @ dqa >= z_delta - self.foot_lock.tolerance,
                        Jz @ dqa <= z_delta + self.foot_lock.tolerance,
                    ]

        # Non-penetration constraints
        Js, phis = self._update_jacobians_and_phis_from_q(q)
        # mj_geomDistance returns distmax when a pair is outside its query
        # range; that sentinel is not an effective contact linearization.
        effective_threshold = float(self.collision_detection_threshold) - 1e-9
        self._linearized_constraint_keys = {
            "non_penetration": {key for key, phi in phis.items() if phi < effective_threshold}
        }
        for key, phi in phis.items():
            Ja_n_full = Js[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            rhs = -phi - self.penetration_tolerance + margins.get(
                ("non_penetration", key), margins.get("non_penetration", 0.0)
            )
            constraints += [Ja_n @ dqa >= rhs]

        # Self-collision constraints
        Js_sc, phis_sc = self._compute_self_collision_constraints(frame_idx)
        self._linearized_constraint_keys["self_collision"] = {
            key for key, phi in phis_sc.items() if phi < effective_threshold
        }
        for key, phi in phis_sc.items():
            Ja_n_full = Js_sc[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            # Enforce: new_distance >= tolerance  =>  phi + J @ dqa >= tol
            rhs = self._self_collision_tolerance - phi + margins.get(
                ("self_collision", key), margins.get("self_collision", 0.0)
            )
            constraints += [Ja_n @ dqa >= rhs]

        # Joint limits constraints (actuated)
        if self.activate_joint_limits:
            constraints += [
                dqa >= (self.q_a_lb - q_a_n_last + margins.get("joint_limits", 0.0)),
                dqa <= (self.q_a_ub - q_a_n_last - margins.get("joint_limits", 0.0)),
            ]

        # Step size constraints (Lorentz cone)
        constraints += [cp.SOC(self.step_size, dqa)]

        # Objective
        obj_terms = []

        point_target_provider = getattr(self, '_current_cartesian_point_targets', None)
        if point_target_provider is None:
            obj_terms.append(cp.sum_squares(cp.multiply(sqrt_w3, lap_var - target_lap_vec)))
        else:
            point_targets = np.asarray(point_target_provider(frame_idx), dtype=float)
            if point_targets.shape != robot_pts_local.shape or not np.isfinite(point_targets).all():
                raise ValueError('Cartesian point targets must match the mapped robot points')
            point_residual = (robot_pts_local - point_targets).reshape(-1)
            point_residual = point_residual + J_V[:3 * V_r, self.q_a_indices] @ dqa
            obj_terms.append(cp.sum_squares(cp.multiply(sqrt_w3[:3 * V_r], point_residual)))

        if balance_target is not None:
            if balance_target.com is not None:
                raise ValueError("Frame-wise foot placement does not accept an independently optimized CoM target")
            for marker, (key, jac) in enumerate(J_WF_dict.items()):
                if balance_target.soft_xy_sides is not None and balance_target.soft_xy_sides[foot_side(key)]:
                    residual = p_WF_dict[key][:2] + (jac @ dqa)[:2] - balance_target.feet[marker, :2]
                    if coupled_step is not None:
                        residual -= coupled_step.foot_jacobians[marker] @ foot_increment
                    obj_terms.append(self.balance.ik_swing_weight * cp.sum_squares(residual))
                if balance_target.soft_z_sides is not None and balance_target.soft_z_sides[foot_side(key)]:
                    residual_z = p_WF_dict[key][2] + (jac @ dqa)[2] - balance_target.feet[marker, 2]
                    obj_terms.append(self.balance.ik_swing_weight * cp.square(residual_z))
                if balance_target.track_swing and not balance_target.contacts[foot_side(key)]:
                    residual = p_WF_dict[key] + jac @ dqa - balance_target.feet[marker]
                    obj_terms.append(self.balance.ik_swing_weight * cp.sum_squares(residual))

        additional_point_costs = getattr(self, '_additional_cartesian_point_costs', None)
        if additional_point_costs is not None:
            obj_terms.extend(additional_point_costs(q, dqa, foot_sticking, frame_idx))

        # nominal tracking for selected indices
        if (w_nominal_tracking > 0) and (q_a_nominal is not None):
            idx = np.array(self.track_nominal_indices, dtype=int)
            if idx.size > 0:
                z = dqa[idx] - (q_a_nominal[idx] - q_a_n_last[idx])
                obj_terms.append(w_nominal_tracking * cp.sum_squares(z))

        # Q_diag cost
        Qd = np.asarray(self.Q_diag, dtype=float).reshape(-1)
        obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Qd), dqa + q_a_n_last)))

        # Smoothness cost
        dqa_smooth = q_t_last[self.q_a_indices] - q_a_n_last
        if np.isscalar(self.smooth_weight):
            obj_terms.append(self.smooth_weight * cp.sum_squares(dqa - dqa_smooth))
        else:
            Wsmooth = np.asarray(self.smooth_weight, dtype=float)
            if Wsmooth.ndim == 1:
                obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Wsmooth), dqa - dqa_smooth)))
            else:
                # if a full matrix was supplied, fall back to quad_form
                obj_terms.append(cp.quad_form(dqa - dqa_smooth, Wsmooth))

        if leg_motion_target is not None:
            obj_terms.extend(leg_motion_target.costs(q_a_n_last + dqa))
            if hasattr(leg_motion_target, "constraints"):
                constraints.extend(leg_motion_target.constraints(q, dqa))
        if coupled_step is not None:
            extra_costs, extra_constraints = coupled_step.formulate(dqa, foot_increment)
            obj_terms.extend(extra_costs)
            constraints.extend(extra_constraints)
        omni_objective = cp.sum(obj_terms)
        objective = omni_objective
        if feasibility_reference is not None:
            # Uniform scaling preserves the nearest-pose minimizer while
            # keeping micrometre-sized repairs above the solver's absolute
            # objective tolerance (otherwise their squared cost is ~1e-10).
            objective = cp.sum_squares(1000.0 * (q_a_n_last + dqa - feasibility_reference[self.q_a_indices]))
        problem = cp.Problem(cp.Minimize(objective), constraints)

        # -------- Solve with Clarabel --------
        solver_kwargs = {"verbose": verbose}
        problem.solve(solver=cp.CLARABEL, **solver_kwargs)
        if (problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)) and init_t:
            constraints = [c for c in constraints if not isinstance(c, cp.constraints.second_order.SOC)]
            problem = cp.Problem(cp.Minimize(objective), constraints)
            problem.solve(solver=cp.CLARABEL, **solver_kwargs)

        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"CVXPY solve failed: {problem.status}")

        if coupled_step is not None:
            coupled_step.solution = np.asarray(foot_increment.value, dtype=float).copy()
        dqa_star = dqa.value
        # Keep cost reporting comparable to ordinary Omni even when the
        # optimization objective of this particular solve is pose proximity.
        cost = float(omni_objective.value)

        q_star = np.copy(q)
        q_star[self.q_a_indices] = dqa_star + q_a_n_last
        q_star[3:7] /= np.linalg.norm(q_star[3:7]) + 1e-12

        return q_star, cost

    def _is_foot_locked_in_window(self, foot_link_key: str, frame_idx: int) -> float | None:
        """Return z_floor if foot is locked at this frame, else None."""
        key_lower = foot_link_key.lower()
        side = None
        if "left" in key_lower:
            side = "left"
        elif "right" in key_lower:
            side = "right"
        if side is None:
            return None

        for i, (start, end) in enumerate(self._foot_lock_windows.get(side, ())):
            if start <= frame_idx <= end:
                return self._foot_lock_z_floors[side][i]
        return None

    def _compute_self_collision_constraints(self, frame_idx: int):
        """Compute Jacobians and distances for self-collision body pairs.

        Assumes ``mj_forward`` has already been called with the current q
        (done by ``_update_jacobians_and_phis_from_q`` which runs first).

        Returns:
            Js: dict mapping (geom_a, geom_b) -> relative Jacobian (1 x nq)
            phis: dict mapping (geom_a, geom_b) -> signed distance
        """
        if not self._self_collision_enabled:
            return {}, {}

        # Check frame windows
        if self._self_collision_windows is not None:
            if not any(start <= frame_idx <= end for start, end in self._self_collision_windows):
                return {}, {}

        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        if not hasattr(self, "_geom_names"):
            raise RuntimeError(
                "[SelfCollision] _geom_names not initialized. Please run _prefilter_pairs_with_mj_collision first."
            )

        _first_iter = self._sc_last_vis_frame != frame_idx
        if _first_iter:
            self._sc_last_vis_frame = frame_idx

        for geom_a, geom_b in self._self_collision_geom_pairs:
            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, geom_a, geom_b, threshold, fromto)
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(geom_a),
                    m.geom(geom_b),
                    self._geom_names[geom_a],
                    self._geom_names[geom_b],
                    fromto,
                    dist,
                )
                key = ("self", geom_a, geom_b)
                Js[key] = J_rel
                phis[key] = float(dist)

        if _first_iter and self.visualize:
            self._draw_self_collision_geoms()

        return Js, phis

    def iterate(
        self,
        q_locked: np.ndarray,
        q_n: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        init_t: bool = False,
        n_iter: int = 10,
        frame_idx: int = 0,
        balance_target: BalanceTarget | None = None,
        retain_best_feasible: bool = False,
        leg_motion_target=None,
        candidate_violation=None,
    ):
        """Iterate the solver; optional candidate_violation returns zero only for acceptable FK poses."""
        from holosoma_retargeting.src.balance_source_offsets import source_anchor_error

        if retain_best_feasible and (balance_target is None or not balance_target.fixed_stance_center):
            raise ValueError("Best-feasible source IK requires a fixed-centre balance target")
        best_pose, best_cost, best_iteration = None, np.inf, 0
        best_anchor_error = np.inf
        check_physical = getattr(self, "_self_collision_enabled", False)
        check_hull = getattr(self, "_support_hull_minimum_length", 0.0) > 0
        check_physical = check_physical or check_hull
        keep_feasible = retain_best_feasible or check_physical
        if candidate_violation is not None and not keep_feasible:
            raise ValueError("Additional FK validation requires best-feasible IK selection")
        best_candidate_violation = np.inf
        restore_enabled = bool(getattr(self, "_ik_feasibility_restoration", False) and keep_feasible)
        source_budget = max(1, n_iter // 2)
        least_pose, least_score = None, (np.inf, np.inf)
        restore_reference = None
        best_restore_distance = np.inf
        best_physical_violation = np.inf
        best_physical_residuals = {}
        constraint_margins = {}
        sides = np.array([foot_side(name) for name in self.foot_links]) if retain_best_feasible else None
        last_cost = np.inf
        stopped_reason = "iteration budget or convergence"
        for iteration in range(n_iter):
            if restore_enabled and restore_reference is None and best_pose is None and iteration >= source_budget:
                restore_reference = (least_pose if least_pose is not None else q_n).copy()
                q_n = restore_reference.copy()
                constraint_margins.clear()
                last_cost = np.inf
                logging.getLogger(__name__).info(
                    "Frame %d: restoring nearest feasible pose, iteration %d/%d; original constraints, margins reset",
                    frame_idx, iteration + 1, n_iter,
                )
            q_a_n_last = q_n[self.q_a_indices]
            try:
                q_n, cost = self.solve_single_iteration(
                    q_locked=q_locked,
                    q_a_n_last=q_a_n_last,
                    q_t_last=q_t_last,
                    target_laplacian=target_laplacian,
                    adj_list=adj_list,
                    obj_pts_local=obj_pts_local,
                    foot_sticking=foot_sticking,
                    q_a_nominal=q_a_nominal,
                    w_nominal_tracking=w_nominal_tracking,
                    init_t=init_t,
                    frame_idx=frame_idx,
                    balance_target=balance_target,
                    **({"leg_motion_target": leg_motion_target} if leg_motion_target is not None else {}),
                    **({"constraint_margins": constraint_margins.copy()} if constraint_margins else {}),
                    **({"feasibility_reference": restore_reference} if restore_reference is not None else {}),
                )
                if keep_feasible and (not np.isfinite(q_n).all() or not np.isfinite(cost)):
                    raise ValueError("Nonfinite current-frame IK iterate")
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                if restore_enabled and best_pose is None and iteration + 1 < n_iter:
                    if restore_reference is None:
                        restore_reference = (least_pose if least_pose is not None else q_n).copy()
                    q_n = (least_pose if least_pose is not None else restore_reference).copy()
                    constraint_margins.clear()
                    last_cost = np.inf
                    stopped_reason = str(exc)
                    logging.getLogger(__name__).info(
                        "Frame %d: IK solve failed (%s); using remaining iterations for nearest-feasible repair",
                        frame_idx, exc,
                    )
                    continue
                if not keep_feasible or best_pose is None:
                    raise
                stopped_reason = str(exc)
                break
            feasible = True
            violation_score = 0.0
            if retain_best_feasible:
                _, feet = self._balance_kinematics.forward(q_n)
                anchor_error = source_anchor_error(feet, sides, balance_target)
                best_anchor_error = min(best_anchor_error, anchor_error)
                feasible = np.isfinite(feet).all() and anchor_error <= self.balance.contact_tolerance * 1.1
                violation_score = max(0.0, anchor_error / (self.balance.contact_tolerance * 1.1) - 1)
            if check_physical:
                physical_violation = self._configuration_kinematic_violation(
                    q_n, frame_idx, **({"foot_sticking": foot_sticking} if check_hull else {})
                )
                details = getattr(self, "_last_kinematic_residuals", {})
                if physical_violation < best_physical_violation:
                    best_physical_violation = physical_violation
                    best_physical_residuals = dict(details)
                feasible = feasible and physical_violation <= 1e-6
                violation_score = max(violation_score, max(0.0, physical_violation / 1e-6 - 1))
                if physical_violation > 1e-6 and restore_reference is None:
                    # Linearized contact constraints can satisfy the SOCP while
                    # normalized nonlinear FK misses the boundary slightly.
                    # Compensate that error in the NEXT iteration of this same
                    # frame. Acceptance still uses the original exact limits.
                    for name, residual in details.items():
                        if residual > 1e-6:
                            key = getattr(self, "_last_kinematic_constraint_keys", {}).get(name)
                            active = getattr(self, "_linearized_constraint_keys", {})
                            if key is not None and name in active and key not in active[name]:
                                # This contact was outside the detection range
                                # before the step. Its full violation is not a
                                # Taylor error: first linearize the new contact
                                # on the next iteration, without inflating it.
                                continue
                            # A fixed 1-mm ceiling can leave the same FK
                            # residual on every remaining iteration (e.g. at
                            # a different closest-feature pair). Let the
                            # current-frame correction grow with measured
                            # error; the iteration budget and original FK
                            # acceptance limits still apply.
                            margin_key = (name, key) if key is not None else name
                            constraint_margins[margin_key] = constraint_margins.get(margin_key, 0.0) + max(1e-5, 2 * residual)
            if candidate_violation is not None:
                extra = float(candidate_violation(q_n))
                if not np.isfinite(extra) or extra < 0:
                    extra = np.inf
                best_candidate_violation = min(best_candidate_violation, extra)
                feasible = feasible and extra == 0.0
                violation_score = max(violation_score, extra)
            if restore_enabled and (violation_score, float(cost)) < least_score:
                least_pose, least_score = q_n.copy(), (violation_score, float(cost))
            restore_distance = (
                float(np.sum((q_n[self.q_a_indices] - restore_reference[self.q_a_indices]) ** 2))
                if restore_reference is not None else np.inf
            )
            if keep_feasible:
                better = cost < best_cost if restore_reference is None else restore_distance < best_restore_distance
                if feasible and better:
                    best_pose, best_cost, best_iteration = q_n.copy(), float(cost), iteration + 1
                    best_restore_distance = restore_distance
            convergence_cost = cost if restore_reference is None else restore_distance
            if np.isclose(convergence_cost, last_cost) and (not keep_feasible or feasible):
                break
            last_cost = convergence_cost
        if keep_feasible:
            if best_pose is None:
                anchor_diagnostic = f"{best_anchor_error:.6f} m" if retain_best_feasible else "not applicable (nominal IK)"
                raise RuntimeError(
                    f"No accepted current-frame IK iterate at frame {frame_idx}; best anchor error={anchor_diagnostic}; "
                    f"best collision/joint/hull violation={best_physical_violation:.6f} m/rad; "
                    f"residuals={best_physical_residuals}; linearization_margins={constraint_margins}; "
                    f"nearest_feasible_repair={restore_reference is not None}"
                    + (f"; best additional FK violation={best_candidate_violation:.6g}" if candidate_violation is not None else "")
                )
            if best_iteration != iteration + 1 or stopped_reason != "iteration budget or convergence":
                logging.getLogger(__name__).info(
                    "Frame %d: retaining best feasible IK iteration %d/%d, objective=%.6g; %s",
                    frame_idx,
                    best_iteration,
                    iteration + 1,
                    best_cost,
                    stopped_reason,
                )
            if constraint_margins:
                logging.getLogger(__name__).info(
                    "Frame %d: accepted FK-validated IK; linearization_margins=%s (original limits unchanged)",
                    frame_idx, constraint_margins,
                )
            if restore_reference is not None:
                logging.getLogger(__name__).info(
                    "Frame %d: nearest-feasible IK accepted at iteration %d/%d, pose_distance=%.6g; FK constraints passed",
                    frame_idx, best_iteration, iteration + 1, np.sqrt(best_restore_distance),
                )
            return best_pose, best_cost
        return q_n, cost

    def _draw_self_collision_geoms(self):
        """Draw collision cylinders for self-collision geom pairs in viser."""
        if not hasattr(self, "server") or not self._self_collision_enabled:
            return
        m, d = self.robot_model, self.robot_data
        seen_geoms: set[int] = set()
        colors = [(255, 80, 80), (80, 80, 255)]  # red for first body, blue for second
        for geom_a, geom_b in self._self_collision_geom_pairs:
            for idx, gid in enumerate([geom_a, geom_b]):
                if gid in seen_geoms:
                    continue
                seen_geoms.add(gid)
                gtype = int(m.geom_type[gid])
                if gtype not in (3, 5):  # 3 = capsule, 5 = cylinder
                    continue
                radius = float(m.geom_size[gid][0])
                half_len = float(m.geom_size[gid][1])
                cyl = trimesh.creation.capsule(radius=radius, height=2 * half_len, count=[16, 16])
                # World transform from MuJoCo data
                pos = d.geom_xpos[gid]
                rot_mat = d.geom_xmat[gid].reshape(3, 3)
                transform = np.eye(4)
                transform[:3, :3] = rot_mat
                transform[:3, 3] = pos
                cyl.apply_transform(transform)
                body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ""
                self.server.scene.add_mesh_simple(
                    f"/world/sc_geom/{body_name}_g{gid}",
                    vertices=cyl.vertices.astype(np.float32),
                    faces=cyl.faces.astype(np.int32),
                    color=colors[idx % 2],
                    opacity=0.35,
                )

    def draw_q(self, q: np.ndarray):
        """Draw a single robot configuration."""
        # Update robot joint configurations
        robot_joint_positions = q[7 : 7 + self.task_constants.ROBOT_DOF]
        self.viser_robot.update_cfg(robot_joint_positions)

        # Update robot base pose using set_transform
        robot_quat = q[3:7]  # Base orientation
        robot_pos = q[:3]  # Base position

        # Update robot base frame
        self.robot_base.position = robot_pos
        self.robot_base.wxyz = robot_quat  # Assuming quaternion is in wxyz order

        # Update object pose if it exists
        if hasattr(self, "viser_object") and self.viser_object is not None:
            if self.has_dynamic_object:
                object_quat = q[-4:]
                object_pos = q[-7:-4]
            else:
                object_quat = np.asarray([1, 0, 0, 0])
                object_pos = np.zeros(3)

            # Update object base frame
            self.object_base.position = object_pos
            self.object_base.wxyz = object_quat  # Assuming quaternion is in wxyz order

    def draw_keypoints(self, p, name="keypoint", rgba=(0, 0, 1, 1)):
        """Draw keypoints in visualization."""
        if not hasattr(self, "server"):
            return None

        # Create a sphere mesh using trimesh
        sphere = trimesh.primitives.Sphere(radius=0.02)
        vertices = sphere.vertices
        faces = sphere.faces

        color = tuple(int(c * 255) for c in rgba[:3])
        opacity = float(rgba[3])

        kpts_handle_list = []

        # Draw keypoints
        if len(p.shape) == 1:
            # Single point
            kpts_handle = self.server.scene.add_mesh_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                position=p,
                color=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)
        elif len(p.shape) == 2:
            # Multiple points
            kpts_handle = self.server.scene.add_batched_meshes_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                batched_positions=p,
                batched_wxyzs=np.tile(np.array([1, 0, 0, 0]), (p.shape[0], 1)),
                batched_colors=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)

        return kpts_handle_list

    def visualize_motion(
        self,
        human_joint_motions,
        obj_pts_demo,
        obj_pts,
        retargeted_motions,
        tetrahedra,
        dt=1 / 30,
        visualize_tetrahedra=False,
    ):
        for i in range(len(human_joint_motions)):
            object_pts_demo = obj_pts_demo[i]
            object_pts = obj_pts[i]
            self.draw_keypoints(human_joint_motions[i, self.smplh_mapped_joint_indices], name="human")
            self.draw_keypoints(object_pts_demo, name="object_demo", rgba=(1, 0, 0, 1))
            self.draw_keypoints(object_pts, name="object", rgba=(0, 1, 0, 1))
            self.draw_q(retargeted_motions[i])
            robot_link_positions = self._get_robot_link_positions(
                retargeted_motions[i], self.laplacian_match_links.values()
            )
            self.draw_keypoints(robot_link_positions, name="robot", rgba=(0, 1, 0, 1))
            input()
            if visualize_tetrahedra:
                self.visualize_tetrahedra(
                    np.vstack(
                        [
                            human_joint_motions[i, self.smplh_mapped_joint_indices],
                            object_pts_demo,
                        ]
                    ),
                    tetrahedra[i],
                    name="human_tetrahedra",
                )
                self.visualize_tetrahedra(
                    np.vstack([robot_link_positions, object_pts]),
                    tetrahedra[i],
                    name="robot_tetrahedra",
                    rgba=(0, 1, 1, 1),
                )
            else:
                time.sleep(dt)

    def visualize_tetrahedra(self, vertices, tetrahedra, name="tetrahedra", color=(0, 0, 0, 1)):
        # Convert color to 0-255 range
        color_255 = np.array(color[:3]) * 255

        # Prepare points and colors for all edges
        points = []
        colors = []

        for tet in tetrahedra:
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = tet[i], tet[j]
                    points.extend([vertices[u], vertices[v]])
                    colors.extend([color_255, color_255])

        # Convert to numpy arrays
        points = np.array(points)
        colors = np.array(colors)

        # Add line segments for all edges at once
        self.server.scene.add_line_segments(
            f"/{name}",
            points=points,
            colors=colors,
            line_width=0.01,
        )

    def _compute_jacobian_for_contact_relative(self, geom1, geom2, geom1_name, geom2_name, fromto, dist):
        # Get closest points from fromto buffer
        pos1 = fromto[:3]  # closest point on geom1
        pos2 = fromto[3:]  # closest point on geom2

        v = pos1 - pos2
        norm_v = np.linalg.norm(v)

        if norm_v > 1e-12:
            nhat_BA_W = np.sign(dist) * (v / norm_v)
        # Degenerate: points coincide. Heuristics fallback.
        # If one side is a plane/ground, use its known normal.
        elif "ground" in geom2_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, 1.0]) * (1.0 if dist >= 0 else -1.0)
        elif "ground" in geom1_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, -1.0]) * (1.0 if dist >= 0 else -1.0)
        else:
            nhat_BA_W = np.array([0.0, 0.0, 0.0])

        J_bodyA = self._calc_contact_jacobian_from_point(geom1.bodyid, pos1, input_world=True)
        J_bodyB = self._calc_contact_jacobian_from_point(geom2.bodyid, pos2, input_world=True)

        # Compute relative Jacobian
        Jc = J_bodyA - J_bodyB

        return nhat_BA_W @ Jc

    def _prefilter_pairs_with_mj_collision(self, threshold: float):
        m, d = self.robot_model, self.robot_data
        ngeom = m.ngeom

        self._geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(ngeom)]

        if not hasattr(self, "_saved_margins"):
            self._saved_margins = np.empty_like(m.geom_margin)
        self._saved_margins[:] = m.geom_margin

        m.geom_margin[:] = threshold

        # Run collision. This runs broad→narrow and fills d.contact.
        mujoco.mj_collision(m, d)

        # Collect unique candidate pairs that involve at least one masked geom
        candidates = set()
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            candidates.add((min(g1, g2), max(g1, g2)))

        # Restore margins to keep physics untouched
        m.geom_margin[:] = self._saved_margins

        return candidates

    def _update_jacobians_and_phis_from_q(self, q: np.ndarray):
        self.robot_data.qpos[:] = q

        mujoco.mj_forward(self.robot_model, self.robot_data)  # kinematics & AABBs valid

        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)

        # 1) Fast prefilter via mj_collision with temporary margins
        candidates = self._prefilter_pairs_with_mj_collision(threshold)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        # 2) Precise distance only on candidates (early-exit at threshold)
        contype, conaff = m.geom_contype, m.geom_conaffinity

        def masks_ok(g1, g2):
            if contype[g1] == 0 and conaff[g1] == 0:
                return False
            if contype[g2] == 0 and conaff[g2] == 0:
                return False
            if self.object_name in self._geom_names[g1] and "ground" in self._geom_names[g2]:
                return False
            if "ground" in self._geom_names[g1] and self.object_name in self._geom_names[g2]:
                return False
            return (
                self.object_name in self._geom_names[g1]
                or self.object_name in self._geom_names[g2]
                or "ground" in self._geom_names[g1]
                or "ground" in self._geom_names[g2]
            )

        for g1, g2 in candidates:
            # Optional: keep your own filters here (e.g., skip object-ground, only keep interaction with object/ground)
            if not masks_ok(g1, g2):
                continue

            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, g1, g2, threshold, fromto)
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(g1), m.geom(g2), self._geom_names[g1], self._geom_names[g2], fromto, dist
                )
                Js[(g1, g2)] = J_rel
                phis[(g1, g2)] = float(dist)

                # For debug
                # self.draw_mesh_pair_with_contact(self.robot_model, self.robot_data, g1, g2,   \
                #     self._geom_names[g1], self._geom_names[g2], fromto=fromto)

        return Js, phis

    def _world_to_body_frame(self, p_w: np.ndarray, body_idx: int) -> np.ndarray:
        """Transform point from world frame to body frame."""
        p_w = np.asarray(p_w).reshape(3)
        body_pos = self.robot_data.xpos[body_idx].reshape(3)
        body_mat = self.robot_data.xmat[body_idx].reshape(3, 3)
        return body_mat.T @ (p_w - body_pos)

    def _get_geometry_name(self, geom_id: int) -> str:
        """Get geometry name from ID."""
        return mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)

    def _build_transform_qdot_to_qvel_fast(self, use_world_omega=True):
        """
        Return T(q) (nv x nq) such that v = T(q) @ qdot.
        - Free root: qpos=[x,y,z, qw,qx,qy,qz], qvel=[vx,vy,vz, ωx,ωy,ωz]
        where ω and v are WORLD-expressed in MuJoCo.
        - 23 hinge joints: v = qdot.

        If use_world_omega=False, uses BODY-omega mapping (for debugging).
        """
        nq, nv = self.robot_model.nq, self.robot_model.nv
        T = np.zeros((nv, nq), dtype=float)

        # ---- root free joint (assumed joint 0) ----
        j0 = 0
        assert self.robot_model.jnt_type[j0] == mujoco.mjtJoint.mjJNT_FREE
        qadr = self.robot_model.jnt_qposadr[j0]  # 0
        dadr = self.robot_model.jnt_dofadr[j0]  # 0

        # Linear block: v_lin = xyz_dot
        T[dadr : dadr + 3, qadr : qadr + 3] = np.eye(3)

        # Angular block: ω_* = 2 * E_*(q) * quat_dot
        w, x, y, z = self.robot_data.qpos[qadr + 3 : qadr + 7]

        def get_e_world(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, qz, -qy],
                    [-qy, -qz, qw, qx],
                    [-qz, qy, -qx, qw],
                ]
            )

        def get_e_body(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, -qz, qy],
                    [-qy, qz, qw, -qx],
                    [-qz, -qy, qx, qw],
                ]
            )

        E_fn = get_e_world if use_world_omega else get_e_body

        # ---- FREE joint #1 (human/root): use model addresses, but this should be the first joint ----
        j_free1 = 0
        assert self.robot_model.jnt_type[j_free1] == mujoco.mjtJoint.mjJNT_FREE
        qadr1 = int(self.robot_model.jnt_qposadr[j_free1])  # expect 0
        dadr1 = int(self.robot_model.jnt_dofadr[j_free1])  # start of its 6 qvel dofs

        qw, qx, qy, qz = self.robot_data.qpos[qadr1 + 3 : qadr1 + 7]
        E1 = 2.0 * E_fn(qw, qx, qy, qz)
        # linear-first: v_W = rdot, ω_W = 2E(q) * quat_dot
        T[dadr1 + 0 : dadr1 + 3, qadr1 + 0 : qadr1 + 3] = np.eye(3)  # v block
        T[dadr1 + 3 : dadr1 + 6, qadr1 + 3 : qadr1 + 7] = E1  # ω block

        if self.has_dynamic_object:
            # ---- FREE joint #2 (object): assume it's the last FREE joint; fill its 6x7 block ----
            # Find it by type (safer than hardcoding tail indices)
            free_joints = [
                j for j in range(self.robot_model.njnt) if self.robot_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            ]
            assert len(free_joints) >= 2, "Expected two FREE joints (human + object)."
            j_free2 = free_joints[1]  # second FREE joint
            qadr2 = int(self.robot_model.jnt_qposadr[j_free2])  # expect nq-7
            dadr2 = int(self.robot_model.jnt_dofadr[j_free2])  # its 6 qvel dofs (often at nv-6)

            qw, qx, qy, qz = self.robot_data.qpos[qadr2 + 3 : qadr2 + 7]
            E2 = 2.0 * E_fn(qw, qx, qy, qz)
            T[dadr2 + 0 : dadr2 + 3, qadr2 + 0 : qadr2 + 3] = np.eye(3)  # v block
            T[dadr2 + 3 : dadr2 + 6, qadr2 + 3 : qadr2 + 7] = E2  # ω block

        # ---- remaining hinge/slide joints: v = qdot ----
        for j in range(1, self.robot_model.njnt):
            jt = self.robot_model.jnt_type[j]
            if int(jt) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                qa = self.robot_model.jnt_qposadr[j]
                da = self.robot_model.jnt_dofadr[j]
                T[da, qa] = 1.0
            elif jt == mujoco.mjtJoint.mjJNT_BALL:
                raise NotImplementedError("BALL joint block not implemented.")

        return T

    def _calc_contact_jacobian_from_point(self, body_idx: int, p_body: np.ndarray, input_world=False):
        """
        Translational Jacobian J(q) (3 x nq) such that
        v_point_world = J(q) @ qdot.

        Fast analytic version: J_qdot = J_v @ T(q)
        """

        p_body = np.asarray(p_body, dtype=float).reshape(3)

        # 1) Make sure kinematics are current once
        mujoco.mj_forward(self.robot_model, self.robot_data)

        # 2) World point (3,1) for mj_jac
        R_WB = self.robot_data.xmat[body_idx].reshape(3, 3)
        p_WB = self.robot_data.xpos[body_idx]

        if input_world:
            p_W = p_body.astype(np.float64).reshape(3, 1)
        else:
            p_W = (p_WB + R_WB @ p_body).astype(np.float64).reshape(3, 1)

        # 3) J_v: translational Jacobian wrt generalized velocities (3 x nv)
        Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p_W, int(body_idx))  # Jp = J_v

        T = self._build_transform_qdot_to_qvel_fast()

        return Jp @ T

    def _calc_manipulator_jacobians(
        self,
        q: np.ndarray,
        links: dict[str, str],
        obj_frame: bool = False,
        point_offsets: np.ndarray | None = None,
    ):
        """Compute position-based Jacobians using MuJoCo."""
        J_XC_dict = {}
        p_XC_dict = {}

        if obj_frame:
            if self.has_dynamic_object:
                obj_quat = q[-4:]
                obj_pos = q[-7:-4]
                obj_rot = Rotation.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]).as_matrix()
                obj_rot_inv = obj_rot.T
            else:
                obj_rot = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                obj_rot_inv = obj_rot.T
                obj_pos = np.zeros(3)

        q_mujoco = q.copy()
        self.robot_data.qpos[:] = q_mujoco

        mujoco.mj_forward(self.robot_model, self.robot_data)

        for name, link_name in links.items():
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)

            if point_offsets is not None:
                pC_B = point_offsets
            else:
                pC_B = np.zeros(3)

            J = self._calc_contact_jacobian_from_point(body_id, pC_B)
            pos_world = self.robot_data.xpos[body_id]

            if obj_frame:
                p_XC = obj_rot_inv @ (pos_world - obj_pos)
                J_XC = obj_rot_inv @ J
            else:
                p_XC = pos_world
                J_XC = J

            # Store reduced Jacobian and position with hard copies to avoid aliasing
            J_XC_dict[name] = np.array(J_XC[:, self.q_a_indices], dtype=float, copy=True)  # FIX (copy)
            p_XC_dict[name] = np.array(p_XC, dtype=float, copy=True)

        P_WO = {"position": obj_pos, "rotation": obj_rot} if obj_frame else None

        return J_XC_dict, p_XC_dict, P_WO

    def _get_robot_link_positions(self, q, link_names):
        """Get robot link positions for given configuration using Mujoco."""
        mujoco_q = q.copy()

        # Set the configuration
        if mujoco_q.shape != self.robot_data.qpos.shape:
            self.robot_data.qpos = mujoco_q[:-7]  # Exclude object information from q
        else:
            self.robot_data.qpos = mujoco_q
        # Forward kinematics to update all positions
        mujoco.mj_forward(self.robot_model, self.robot_data)

        robot_link_positions = []

        for link_name in link_names:
            # Get body ID from name
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
            if body_id == -1:
                raise ValueError(f"Body {link_name} not found in Mujoco model")

            # Get position in world frame
            # xpos gives us the position of the body's center of mass in world coordinates
            pos = self.robot_data.xpos[body_id].copy()
            robot_link_positions.append(pos)

        return np.array(robot_link_positions)
