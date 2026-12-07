"""Isolated nominal stage using the original repository Omni iteration loop."""

import numpy as np

from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


class OriginalOmniStage(InteractionMeshRetargeter):
    def __new__(cls, *args, **kwargs):
        constants = kwargs.get('task_constants', args[0] if args else None)
        if cls is OriginalOmniStage and getattr(constants, 'ROBOT_TYPE', None) == 'g1':
            # Return a completely independent original implementation, including
            # its initialization and helper methods. R1 subclasses retain their
            # existing implementation and never enter this branch.
            from holosoma_retargeting.src.g1_original_omni import G1OriginalOmniStage

            return G1OriginalOmniStage(*args, **kwargs)
        return super().__new__(cls)

    # This iterate method is verbatim from the repository HEAD, before the
    # best-feasible, FK acceptance and feasibility-restoration additions.
    # The stage has balance disabled and receives the caller's original config.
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
    ):
        """Iterate the solver for multiple iterations."""
        last_cost = np.inf
        for _ in range(n_iter):
            q_a_n_last = q_n[self.q_a_indices]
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
            )
            if np.isclose(cost, last_cost):
                break
            last_cost = cost
        return q_n, cost
