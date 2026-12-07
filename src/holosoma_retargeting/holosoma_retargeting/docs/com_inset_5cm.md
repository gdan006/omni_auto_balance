# 5 cm inset in double-support foot planning only

```bash
cd /home/dangdz/holosoma
bash scripts/retarget_90_08_balance_com_inset_5cm.sh
```

Use hsretargeting. The original pipeline defaults remain unchanged. This variant
uses the existing double-support forward/angled foot search with hard metric
inset halfspaces in its sequential scalar SOCP. Both source contact and the
existing 10 mm sole-height gate must admit both feet. Single support and flight
are unchanged.

The search keeps stance-foot points fixed and translates the selected foot.
Each linearization imposes `n dot (CoM_xy - edge_start) + 0.05 <= 0` for every
planned hull edge, with its derivative with respect to the foot advance. Returned
geometric candidates are rechecked against the actual planned hull to 1 micrometre.
Infeasible rays report `planned_inset_feasible=False`; area-only proposals cannot
bypass this bound. Existing alternating direction and physical IK checks remain.
Failure to find a feasible plan is recorded in the existing planner events.

The new constraint is NOT added to final IK, pose acceptance, or fallback checks.
The resulting robot motion may differ from the geometric plan. Post-IK distances
are recorded as diagnostics only: `balance_com_inset_signed_edge_distance`,
`balance_com_inset_failed_frames`, and `balance_com_inset_passed`.
`balance_com_inset_scope` is `double_support_foot_planner_only` and
`balance_com_inset_enforced_in_final_ik` is False. Exempt frames have NaN distance.
The planner's event geometry records `planned_signed_edge_distance` and the SOCP
iteration residuals. These are distinct from measured post-IK distances.

Output: `demo_results/g1/chunwan_balance_com_inset_5cm/90_08_stageii/`.
The command retains its name; outputs from earlier versions should be distinguished
using the scope metadata above. No full retarget run is automatically started.
