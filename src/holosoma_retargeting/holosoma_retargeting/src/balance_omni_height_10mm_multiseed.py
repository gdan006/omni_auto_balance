"""10 mm hull variant with an independent current-frame IK budget per seed."""

import logging

import cvxpy as cp
import numpy as np

from holosoma_retargeting.src.balance import BalanceRefinementError
from holosoma_retargeting.src.balance_adaptive_contact import blend_seed
from holosoma_retargeting.src.balance_omni_height_10mm import OmniHeight10mmRetargeter
from holosoma_retargeting.src.balance_persistent_anchors import PersistentAnchorRetargeter

LOGGER = logging.getLogger(__name__)


class OmniHeight10mmMultiSeedRetargeter(OmniHeight10mmRetargeter):
    def __init__(self, *args, **kwargs):
        self._seed_trial_records = []
        super().__init__(*args, **kwargs)

    def iterate(self, *args, **kwargs):
        if not self._rate_active:
            return super().iterate(*args, **kwargs)
        if args:
            raise ValueError("Multi-seed current-frame IK requires keyword arguments")
        previous = kwargs["q_t_last"]
        self._rate_previous = previous
        frame = kwargs.get("frame_idx", 0)
        reference = self._rate_reference(previous, frame)
        if previous[3:7] @ reference[3:7] < 0:
            reference[3:7] *= -1
        budget = kwargs.get("n_iter", 10)
        if budget < 1:
            raise ValueError("Per-seed IK budget must be positive")
        last_error = "all seeds outside joint limits/speed"
        for index, alpha in enumerate(self.adaptive_contact.seed_alphas, 1):
            seed = blend_seed(previous, reference, alpha)
            joint = self._rate_joint_indices
            scalar_ok = (np.all(seed[joint] >= self.q_a_lb[joint] - 1e-9)
                         and np.all(seed[joint] <= self.q_a_ub[joint] + 1e-9)
                         and np.all(np.abs(seed[joint] - previous[joint])
                                    <= self._rate_joint_limits / self.balance.fps + 1e-9))
            if not scalar_ok:
                self._adaptive_seed_log.append((frame, alpha, "outside_joint_limits_or_speed"))
                self._seed_trial_records.append((frame, alpha, "skipped", 0))
                continue
            # Reset the solve counter and invoke the existing current-frame
            # solver directly: the old adaptive wrapper shares its budget.
            self._adaptive_solve_count = 0
            LOGGER.info("Multi-seed IK frame=%d seed=%d/%d alpha=%g budget=%d",
                        frame, index, len(self.adaptive_contact.seed_alphas), alpha, budget)
            try:
                result = PersistentAnchorRetargeter.iterate(
                    self, **dict(kwargs, q_n=seed, n_iter=budget))
            except (RuntimeError, ValueError, cp.error.SolverError) as exc:
                last_error = str(exc)
                self._adaptive_seed_log.append((frame, alpha, "IK_rejected"))
                self._seed_trial_records.append((frame, alpha, "rejected", self._adaptive_solve_count))
                LOGGER.info("Multi-seed IK frame=%d alpha=%g failed after %d solves; trying next seed: %s",
                            frame, alpha, self._adaptive_solve_count, exc)
                continue
            self._adaptive_seed_log.append((frame, alpha, "accepted"))
            self._seed_trial_records.append((frame, alpha, "accepted", self._adaptive_solve_count))
            LOGGER.info("Multi-seed IK frame=%d alpha=%g accepted after %d solves; stop seed search",
                        frame, alpha, self._adaptive_solve_count)
            return result
        raise RuntimeError(f"All seeds failed at frame {frame} ({budget} IK iterations per seed): {last_error}")

    def _seed_metadata(self):
        return dict(
            balance_seed_budget_mode="independent_per_seed_stop_on_first_accepted",
            balance_seed_ik_budget=int(self.balance.ik_iterations),
            balance_seed_trials=np.asarray(self._seed_trial_records, dtype=str).reshape(-1, 4),
            balance_seed_trial_columns=np.array(["frame", "alpha", "status", "solver_calls"]),
        )

    def _smooth_leg_pass(self, *args, **kwargs):
        self._seed_trial_records.clear()
        try:
            output, metadata = super()._smooth_leg_pass(*args, **kwargs)
        except BalanceRefinementError as exc:
            exc.diagnostics.update(self._seed_metadata())
            raise
        metadata.update(self._seed_metadata())
        return output, metadata
