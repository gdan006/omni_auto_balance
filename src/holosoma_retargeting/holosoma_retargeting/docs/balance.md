# Frame-wise XCoM safe-region foot placement with ZMP acceptance

The balance stage adjusts only the next scheduled touchdown in XY. It uses the
predicted XCoM's distance and direction from the next foot's safe region, then
reconstructs the motion using the existing retargeter's IK. ZMP is checked on the
reconstructed motion before accepting a frame. No nominal b_des offset or cost
for preserving the original step location is used.

## Source-mesh experiment and rollback

The default `ik_target_mode=source_mesh` now edits the preprocessed HUMAN source
foot/ankle/toe points rather than adding a separate swing-foot objective. Source
is already scaled and expressed in the robot/world coordinate frame by the
existing preprocessing. Pelvis, knees, upper body, environment points and Z are
not directly overwritten. They can adapt through the original Omni IK objective.

For each future touchdown, the nominal XY footprint is placed using the mapped
human foot landmark plus the robot landmark-to-sole geometric offset. A human
toe is not interpreted as the sole centroid. The robot nominal IK supplies sole
shape/orientation/Z geometry, but not the future human landmark XY. The initial
stance anchors remain the robot's actual initial foot poses. CoM/XCoM/ZMP are
always computed from the robot, never from human masses.

The existing placement formula, feasible shift limits, contact schedule,
quintic correction interpolation, iteration budget and post-IK checks remain in
place. Before each IK frame, translate all mapped ankle/foot/toe source points
on the relevant side by the same XY correction, relative to an immutable source
snapshot. The correction aligns the source-derived sole reference with the
planned foot targets, including fixed stance anchors. Rebuild tetrahedra,
adjacency and target Laplacian when this correction changes; cache only identical
corrections. This prevents stale targets or cumulative source deformation.
The original interaction-mesh objective, regularizers and numerical IK seed
selection are retained. Absolute stance anchors remain hard constraints. There
is NO separate swing-foot tracking cost in this mode. Every reconstructed result
still has to satisfy the same XCoM/ZMP checks; source editing does not guarantee
convergence.

Run the new mode with:

```bash
--retargeter.balance.ik-target-mode source_mesh
```

For a direct comparison, restore the previous computation path (robot-nominal
foot reference and separate swing-foot objective) without editing any file:

```bash
--retargeter.balance.ik-target-mode foot_cost
```

The exact files before this experiment are also saved, with SHA-256 hashes, at:
`/home/dangdz/holosoma/.codex/backups/balance-before-source-mesh-20261116-144422`.
To restore those files, including pre-existing uncommitted edits:

```bash
python /home/dangdz/holosoma/.codex/backups/balance-before-source-mesh-20261116-144422/restore.py
```

This file restore overwrites later edits to the six snapshotted files; it does
not touch datasets, checkpoints or the rest of the repository. Prefer the mode
flag for comparing methods. `balance_ik_target_mode` and `balance_reference_feet`
are saved in both successful and rejected NPZ outputs.

## Running

From `src/holosoma_retargeting/holosoma_retargeting`:

```bash
python examples/robot_retarget.py \
  --task-type robot_only --robot g1 --data-format smplh \
  --data-path demo_data/OMOMO_new --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_balanced \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.enable
```

Omit `--resume-retargeted ...` to run the normal retargeting stage first. Resume
still loads the raw source to rebuild the original interaction-mesh objectives.
The preparation message refers to tetrahedra, adjacency and target Laplacian
coordinates needed by later IK, not a second nominal retargeting pass. Saved
qpos alone does not contain these source-motion objectives.
It checks frame count, robot dimension, FPS and saved human keypoints. Before
balance refinement, `*_before_balance.npz` is saved so a failed attempt does not
require rerunning nominal IK. Batch mode does not accept single-file resume.

## Exact flow

1. Snapshot the robot motion for rollback/state evaluation, immutable human source
   and contact timing. In source_mesh mode derive future foot XY references from
   human landmarks as described above; foot_cost retains the previous reference.
2. At each frame, form the convex hull of all currently contacting foot markers,
   then inset its edges by `support_margin` (default 0.005 m). This is a true
   distance offset of each edge, not scaling around the polygon's center. The
   5 mm margin is a starting parameter, not a safety guarantee.
3. Compute robot subtree CoM, filtered derivatives, XCoM and implied ZMP:
   `omega = sqrt(g/h)`, `xi = c_xy + velocity_xy/omega`,
   `u = c_xy - acceleration_xy/omega**2`. Independent objects are excluded.
4. Compute the vector `e_now = xi - project(xi, current_safe_hull)` using the
   Euclidean closest point. Trigger a placement update when its norm exceeds
   `xcom_trigger_threshold`. Current XCoM outside support alone is not proof of falling.
5. Find only the next scheduled touchdown and remaining time tau. Predict:
   `xi_td = u_t + exp(omega_t * tau) * (xi_t - u_t)`.
   This implementation uses the agreed local constant-height/constant-ZMP
   prediction, not a whole-trajectory dynamics optimizer. A physically invalid
   input ZMP is not clamped into the hull or treated as a valid support force.
6. Let `S_next_0_safe` be the NEXT FOOT'S safe footprint at its original touchdown
   pose, without previously accumulated XY shifts. Compute:
   `projection = project(xi_td, S_next_0_safe)`,
   `ideal_shift = xi_td - projection`,
   `p_ideal = p_nominal + ideal_shift`.
   This is the smallest translation of that sole's safe region which contains
   the predicted XCoM. It is a conservative capture target, not nominal walking
   offset preservation. The current support hull and this next-sole region are
   deliberately different geometric sets.
7. Minimize `||shift - ideal_shift||**2`, subject to maximum displacement, XY
   reach and remaining-swing marker-speed constraints. There is no extra penalty
   pulling the solution back toward the nominal foot. A saturated constraint can
   leave residual capture error; it is not a successful balance correction.
8. Apply only XY endpoint corrections. Use a quintic blend from the current
   swing correction to the new touchdown. Preserve nominal Z, sole orientation
   and shape. Keep previous frames and current stance anchors fixed. After
   touchdown, keep the new foot anchor fixed throughout its stance phase.
9. Reconstruct the existing IK window, extending it through touchdown plus two
   following derivative samples. Keep the interaction-mesh objective and the
   existing joint/collision constraints, hard stance anchors (within numerical
   contact tolerance) and swing tracking. No independent CoM target is introduced.
    Continue from that frame's existing reconstructed pose when it is already
    within numerical stance-anchor tolerance. If the pose is distant from its
    anchors, initialize from the preceding reconstructed frame, as in the
    nominal sequential retargeter, to avoid an inconsistent rigid-sole
    linearization. Always restarting from the preceding frame would discard
    the current frame's SQP progress on later balance passes. Seed selection
    changes neither foot targets nor any hard constraint or acceptance threshold.
    In addition, reconstruct the two samples AFTER the checked window so its
    last checked acceleration uses corrected CoM samples throughout the five-
    sample stencil. The checked interval and its thresholds are not shortened
    or relaxed to hide a violation at a computational boundary.
10. Recompute actual CoM/XCoM/ZMP from the reconstructed motion. Check achieved
    touchdown XCoM distance to the actual new sole's safe region, ZMP distance to
    the currently active safe support hull, stance anchor error and swing speed.
    Before touchdown, the future foot never contributes to the ZMP support hull.
    In double support, use the combined hull; in single support, use that sole.
    ZMP need not equal the foot's center.
11. If checks fail, recompute the next-foot proposal and IK at the SAME frame,
    at most `max_iterations` (default 10). Once an update is pending, recheck it
    even if current XCoM moves inside the current support hull. Every new shift
    is relative to the original touchdown, never added repeatedly to itself.
    Before entering this loop, evaluate ONLY the current frame's XCoM distance.
    If it does not exceed xcom_trigger_threshold, record monitoring data and
    proceed without correction IK or per-window convergence checks. Future ZMP
    violations and nominal anchor drift never trigger this loop. Once triggered,
    continue the full correction/check loop until all checks pass or the budget
    is exhausted, even if current XCoM subsequently returns inside the threshold.
12. Finally recheck the entire motion's ZMP, anchors and swing speed, nonlinear
    collision/joint limits, and every adjusted touchdown's safe-region error.
    Later IK can affect earlier acceleration stencils, so per-frame success alone
    is insufficient for the final `balance_converged` flag.

## Fixed assumptions and failure behavior

The XCoM/ZMP equations use measured local height and neglect angular-momentum
variation. The touchdown prediction freezes that local height and ZMP. They are
LIPM approximations, not a variable-height force/torque feasibility model. This
stage does not certify friction, actuator torque or balance in physics simulation.

There is no initial-state/velocity reset, foot grounding projection, change of
contact times, independent swing-path optimization or whole-clip dynamics solve.
The original swing's shape/orientation are retained while its XY endpoint moves.
An impossible input may remain impossible under these fixed assumptions.

The legacy contact detector leaves frame 0 undefined. Only that missing flag can
be initialized from the next frame when a sole marker is near the ground,
accounting for marker sphere radii. Interior missing contacts are rejected. A
supplied tilted sole retains its pose; its XY marker hull approximates support,
so the supplied contact schedule and footprint must be physically meaningful.

An infeasible placement or IK solve raises with frame/phase context. Exceeding
the configured iteration limit raises with the measured errors. Constraints, gains, timing,
height, initial velocity and safety margin are never relaxed automatically.
On per-frame nonconvergence, save `*_balance_failed.npz` separately from the
accepted output, with `balance_converged=False`, the rejected qpos, nominal
reference, contacts, foot targets/shifts, error history, checked frame indices,
per-frame ZMP error vectors, current ZMP distance and worst-ZMP frame. This is a
diagnostic candidate, not a balanced motion. The exception still propagates.

Checking ZMP after IK does not itself provide a ZMP correction variable or
guarantee that the frame-wise iteration converges. A future foot shift cannot
directly correct support violations before its touchdown. If those errors remain
after the allowed iterations, rejection is the specified outcome, rather than
evidence that numerical tolerances should be enlarged or the check removed.
`fail_on_nonconvergence=False` can save a nonconverged diagnostic result; it does
not make that motion accepted or bypass placement/IK infeasibility.

`xcom_trigger_threshold` (default 0.01 m) controls only entry to the correction
loop. `xcom_tolerance` (default 0.01 m) controls only allowed post-IK touchdown
error. These independent parameters currently retain the previous numerical
values; neither acceptance threshold nor safety margin is relaxed. `zmp_tolerance` defaults to 0.005 m and
`contact_tolerance` to 0.001 m. These explicit numerical allowances are saved in
the output; zero-error membership must not be inferred from `balance_converged`.
The pre-existing defaults are not automatically tuned to make a clip pass.

## Saved diagnostics

Alongside qpos, fps and source data:

- `qpos_before_balance`; `balance_planning_mode = frame_xcom_safe_region`.
- Actual `balance_com`, `balance_xcom`, `balance_zmp`, `balance_feet`.
- `balance_xcom_safe_error` and `balance_zmp_safe_error`: final per-frame XY
  vectors to the nearest point in the active safe support hull.
- `balance_support_margin`, `balance_xcom_tolerance`, `balance_zmp_tolerance`.
- `balance_xcom_trigger_threshold`, `balance_trigger_distances` and
  `balance_triggered_frames`: current-frame distance and trigger status on entry.
  Frames skipped before triggering have zero correction iterations. If none
  trigger, balance_error_history has shape (0, 4). Monitoring does not certify
  global ZMP/contact feasibility: final whole-clip verification is still required.
- `balance_foot_targets`, `balance_phase_shifts` (absolute corrections relative
  to nominal), `balance_contacts`, `balance_phases`, `balance_adjusted_phases`.
- `balance_events` and `balance_event_columns`: frame, iteration, phase,
  touchdown, predicted XCoM, ideal and chosen foot XY, current error XY,
  touchdown projection XY, ideal and chosen shifts XY.
- `balance_frame_iterations`, `balance_total_iterations`, `balance_iterations`
  (maximum attempts used at a frame), `balance_failed_frames`.
- `balance_error_history`, `balance_error_frames`, `balance_error_names`.
- `balance_touchdown_safe_region_error`, `balance_final_errors` with
  `balance_final_error_names`, `balance_kinematic_violation`, `balance_converged`.

`balance_b_des` and the previous offset-error diagnostic are no longer produced.

## Verification

From the repository root with retargeting dependencies installed:

```bash
PYTHONPATH=src/holosoma_retargeting python -m pytest \
  --confcutdir=src/holosoma_retargeting src/holosoma_retargeting/tests -q
```

`examples/balance_demo.py --case stepping` displays one candidate calculation;
it does not perform IK or ZMP acceptance. `--case g1-standing` exercises the
static retarget/refine/save path. Neither is a rigid-body dynamics simulation.

The placement/IK/check loop now defaults to 10 attempts per frame, as explicitly
requested. Override with `--retargeter.balance.max-iterations N`. This budget
increase does not guarantee convergence when the fixed constraints and the
post-IK checks remain unsatisfied. Formulas, timing and tolerances are unchanged.

## Snapshot before adding the current-frame XCoM gate

The files immediately before this gate change are saved at
`/home/dangdz/holosoma/.codex/backups/balance-before-xcom-gate-20261116-151938`.
Restore with its `restore.py` (overwrites later edits to the six saved files).
The earlier pre-source-mesh snapshot remains separate and unchanged.

Set `--retargeter.balance.xcom-trigger-threshold 0.01` explicitly to use the
10 mm trigger. A 1 mm trigger would be `0.001`; changing it does not alter the
post-IK XCoM or ZMP acceptance thresholds. The gate can change when refinement
starts; it does not guarantee that a triggered placement is feasible or converges.
