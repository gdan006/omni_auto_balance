# R1 with the frozen Omni solver

Run from `src/holosoma_retargeting/holosoma_retargeting` in `hsretargeting`:

```bash
bash scripts/test_lafan_r1_original.sh dance1_subject1 500
bash scripts/play_lafan_r1_original.sh dance1_subject1 500
```

Open http://localhost:8080 for replay. Retargeting itself is headless by default.
For the full motion, replace `500` by `3945` in both commands.

Results: `demo_results/r1/omni_original_fixed/<motion>_f0_n<count>/<motion>.npz`.
A separate `r1_omni_audit.json` records source/solver SHA256, mapping and joint order.
`--check-only` after the retarget command checks the model and input without solving.

## Robot compatibility

`models/r1/r1_26dof_omni.xml` preserves the existing R1 balance XML model, including
its physical joints, collision geometry and fixed landmark coordinates. The matching
URDF adds the seven missing massless fixed links already defined in that XML:
pelvis, left/right shoulders, wrists and toes. No mesh, joint limit or mass is tuned.
The runner validates all mapped landmarks in both files, their zero-pose positions,
the free root, 26 actuated joints and identical joint order before solving.

`R1OriginalOmniStage` calls `omni_g1_frozen.InteractionMeshRetargeter` directly.
The frozen file is not edited. The adapter only accepts the newer runner API and
converts MuJoCo joint enums to Python integers when constructing the hinge/slide
velocity identity block (MuJoCo 3.14 compatibility, also used by the G1 adapter).
Objective, constraints and iteration methods are inherited from the snapshot.

Standard shared source preprocessing and initialization remain active. There is
no motion-dependent landmark calibration, rotating source offset, extra initial
least-squares fit, root/ankle grounding, heel-height loss or balance stage.
Smoothing remains 0.2. `nominal_live` and existing outputs are untouched.

Replay disables the optional CoM overlay because its legacy analysis assumes G1
body names. This does not alter qpos. Kinematic replay does not test dynamic stability.
