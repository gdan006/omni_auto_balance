# Dance1 subject1 quality evaluation

Run in `/home/dangdz/holosoma`:

```bash
bash scripts/evaluate_dance1_subject1_quality.sh --check-only
bash scripts/evaluate_dance1_subject1_quality.sh
```

Default: existing G1 16k Omni/current_pipeline pair, 50 paired seeds, original
checkpoint eval settings and termination, full reference duration. No new reset,
noise, reward, initial settling or gantry protocol is introduced. Instrumented
BadTrackingZOnly returns the original mask and stores exact terminal-state reasons.
Use `--trials 5 --output-dir /absolute/new/folder` for a smaller campaign.
Use `--steps 150` only for diagnostic smoke tests; this is not full-motion success.
Raw state and torque recording increases disk use. Full campaigns are not started
by installation of these scripts.

For a future old/new pair, provide all four paths explicitly:

```bash
HOLOSOMA_PAIR_OMNI_CHECKPOINT=/path/old/model.pt \
HOLOSOMA_PAIR_BALANCE_CHECKPOINT=/path/new/model.pt \
HOLOSOMA_PAIR_OMNI_MOTION=/path/old/training_motion.npz \
HOLOSOMA_PAIR_BALANCE_MOTION=/path/new/training_motion.npz \
HOLOSOMA_PAIR_OMNI_LABEL='Old method' \
HOLOSOMA_PAIR_BALANCE_LABEL='New method' \
bash scripts/evaluate_dance1_subject1_quality.sh --output-dir /path/new_comparison
```

## Reference motion (once per method)

`<method>/reference_quality/reference_quality.json` and `.npz` include:

- hard joint-limit violating-frame fraction and maximum violation;
- joint speed, acceleration and jerk RMS plus speed P95;
- sole-marker speed in estimated stance, mean/P95;
- maximum sole-sphere penetration, flight and double-support fractions;
- CoM outside estimated hull fraction, outside distance P95;
- double-support signed CoM margin and fraction below 5 cm;
- LIPM XCoM outside estimated hull fraction.

Contacts here are kinematic estimates (clearance <=2 cm and vertical speed
<=0.2 m/s), NOT force measurements or an authoritative human schedule. Sole
penetration covers configured sole spheres, not every robot collision mesh.
XCoM assumes a level plane and uses instantaneous CoM height; it is diagnostic,
not proof of dynamic feasibility. Raw unfiltered finite differences are sensitive
to FPS, interpolation, noise and impact. Both references should use identical FPS.
No total arbitrary quality score is generated.

## Policy evaluation (per seed)

Existing tracking and rollout files are preserved. New files:

- `quality_tracking.npz`, `quality_per_body.json`: joint position/velocity error,
  body aligned position and quaternion angular errors, pelvis Z, torso tilt and
  force-bearing non-foot ground contact indicator. Joint means/P95 are absolute
  errors. Non-foot contact is not automatically a fall (hands may touch by design).
- `reset_events.json`: exact reference-height/orientation and tracked-body height
  triggers, individual violating bodies, reference frame, rollout time and timeout.
- `stability_raw.npz`, `stability_summary.json`, `touchdown_events.csv`: actual
  force-bearing contact hull, signed CoM margin, force-weighted contact-point
  slip speed, support loss/degeneracy and unmatched sustained touchdowns.
  Contact force hysteresis is 10 N on / 5 N off. Touchdowns are matched to each
  reference's FK schedule; unmatched touchdowns are recovery *candidates*.
- `hardware_raw.npz`, `hardware_summary.json`, `hardware_per_joint.csv`:
  physical-substep joint/torque traces, torque RMS/utilization/near-limit fraction,
  acceleration, jerk, torque rate, PD-target rate/acceleration and mechanical
  joint power/energy. Commanded torque is not measured motor torque, and
  mechanical power is not electrical or battery power. Derivatives never cross
  reset boundaries. Default G1 sampling is physics 200 Hz / control 50 Hz.
- `quality_summary.json`: full-run and first-episode metrics are separate.
  No-reset means completion of the requested evaluation horizon, not validated
  absence of falls. `full_reference_horizon_requested` distinguishes smoke runs.

## Comparison

`quality_trials.csv` and `quality_comparison.json` aggregate per-seed metrics
(mean/SD/count), avoiding treating time samples as independent trials.
`quality_matched_prefix.csv` compares existing tracking errors over the SAME
pre-reset duration in each paired seed. It uses own reference per policy; it is
not a common-reference motion-fidelity measure. Existing tracking bar plots use
the configured method labels. Full-run metrics include restarted episodes and
must not be read as one uninterrupted dance. Missing/unsupported indicators
are not assigned invented zero values.

Older campaigns lack exact termination and physical-substep traces; those
signals cannot be reconstructed faithfully from their aggregate CSVs. Rerun
using the quality wrapper to collect the extended suite.
