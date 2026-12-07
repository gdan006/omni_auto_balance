# Balance extension: method overview

Human motion -> original nominal Omni -> robot FK and contact admission -> touchdown placement search -> double-support placement search -> quintic corrections -> contact-aware multi-seed IK -> FK validation -> output.

## Added method

1. Compute robot subtree CoM and sole-marker FK from the nominal.
2. Select planning contacts using the source schedule and a 10 mm lowest-sphere clearance threshold. This is geometric admission, not measured force.
3. At qualifying touchdowns, optimize landing-foot XY shifts to reduce CoM distance outside the old-stance/landing hull. Use sequential convex trust-region updates and IK/FK checks.
4. During double support, alternate feet and search forward/angled rays. Center weight is zero: seek containment, not centering. Phase displacement radii are 0.60 m for the preferred foot and normally 0.30 m for the other foot.
5. Construct smooth quintic correction paths, modify source leg targets, and add soft foot tracking, temporal-correction and adaptive-reference terms to the shared IK solver.
6. Confirm ground witnesses by FK before creating stance anchors. Keep stance-center XY and a ground witness; release corrections continuously after liftoff.
7. Try seed fractions 1, 0.5, 0.25 and 0 with ten solver calls per eligible seed. Check normalized-quaternion FK, anchors and rate limits; use nearest-feasible repair when needed.
8. Fallback poses must pass executor checks; otherwise save a failed prefix and report the failure.

## Boundary with OmniRetarget

Omni supplies nominal motion and shared interaction-mesh IK. Balance adds placement plans, modified targets, costs/constraints and acceptance logic. Reusing a nominal file skips that original solve; corrected targets still need IK.

## Limitations

- Offline planner uses future nominal/contact information.
- No full inverse-dynamics, contact-force/friction, torque or jerk feasibility certificate.
- Geometric CoM containment does not guarantee dynamic balance.
- The optional 5 cm inset is planning-only and is disabled in the default launcher.
- OmniHeight retains linearized non-penetration in the solve but omits the additional nonlinear penetration residual from FK rejection; ground-witness checks remain separate.
- Saving successfully does not mean every event attained containment. Inspect flags, fallback and contact diagnostics.
- R1 nominal has separate uniform scale/translation fitting and initial grounding; do not treat it as identical to the frozen G1 baseline.
\n## Included observations\n\nThe paired examples are actual saved outputs, not claims of universal convergence. Consult samples/catalog.json for the recorded convergence flag and historical variant of each case.\n