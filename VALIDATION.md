# Validation of the isolated source snapshot

Date: 2026-12-07.

Executed using Python 3.11 and the versions in environment-tested.json, with PYTHONPATH pointing to this snapshot. Tests imported the bundled modules, not the original workspace package. Pytest 8.4.2 was supplied in a temporary validation directory; no dependency installation was made into the user's retarget environment.

## Passed checks

- Parsed all Python files and validated launcher shell syntax.
- Imported G1 multiseed implementation, G1 entry point and R1 uniform-scale entry point from this directory.
- G1 and R1 CLI help successfully parsed.
- Loaded bundled G1 29-DoF and R1 26-DoF Balance MuJoCo models, including relative mesh assets (nq 36 and 33).
- Focused tests: **51 passed**, across multiseed IK, original-stage isolation, angled foot search, height admission, contact velocity and nearest-feasible IK.
- Built holosoma-retargeting as a wheel using pip wheel --no-deps.
- Initial source-only audit excluded motion/weights/results; no individual file exceeded 100 MiB. Curated examples were added in the supplement below.

## Packaging-only adaptations

- Added portable launchers, English overview, setup/push instructions and ignore rules.
- Replaced broad upstream package data globs with model/documentation-only includes.
- Replaced machine-specific example paths in the copied full documentation.
- Updated the SimpleNamespace fixture in test_angled_foot_search.py to provide the current planner hooks. Without this fixture update, five tests failed before reaching their assertions.
- Solver/algorithm Python files are copied unchanged from the workspace.

## Not validated

No fresh-environment dependency resolution test, full-motion retarget run, live Viser GUI session, policy training, physical-robot execution or dynamic-feasibility certification was performed. Other included tests were not claimed as passing. The initial source-only package did not distribute datasets/outputs. Curated paired examples were subsequently added as described below; this update has not been pushed.

## Curated examples supplement

Added 10 saved-result pairs (9 G1, 1 R1), using 9 unique input files, and a sample CLI. Included nominal checkpoints exactly match qpos_before_balance in the corresponding Balance file. Source/result frame counts and qpos finiteness were checked. All NPZ members were losslessly recompressed and verified against the original member bytes. No file in the curated set reaches 100 MiB; trained policy/body-model weights remain excluded.

The sample CLI supports list, replay, retarget, nominal reuse for G1 and dry-run command inspection. Source compatibility and replay-loader checks are performed separately from full retarget execution; no new full-motion solve is implied.

Example validation passed: all 10 saved Balance files load through the foot-comparison replay loader; all 9 G1 source/nominal pairs pass the real runner preprocessing and checkpoint loader, intercepted before solving new motion. CLI list and dry-run paths were checked. The R1 rerun entry requires fresh nominal initialization and does not support --reuse-nominal.


## Full implementation expansion

The initial focused package has been expanded to include all existing upstream-tracked files from both local source checkouts, together with current local source/configuration additions and runtime assets. BUNDLE_INVENTORY.json records 3,901 copied files. Existing experiment artifacts/virtual environments are outside this inventory.

Checks after expansion:
- Parsed 1,490 copied Python files; all copied shell scripts passed bash syntax checking.
- All existing tracked paths from the main source checkout and new_holosoma/holosoma are present.
- No inventory file remains hidden by the nested Git ignore rules.
- Required USD scenes, Dockerfiles, CMake templates, ROS resource markers and py.typed files are included.
- Focused Balance suite: 51 passed again with the retarget test directory used as confcutdir.
- Every inventory file is below 100 MiB.

The full training/simulator/ROS/SDK/C++ runtime matrix was not executed or built. Environment requirements remain those of each upstream component. This update is prepared locally and has not been committed/pushed by the packaging assistant.
