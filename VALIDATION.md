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
- Audited artifact extensions and per-file sizes: no motion/weights/results files; no individual file exceeds 100 MiB.

## Packaging-only adaptations

- Added portable launchers, English overview, setup/push instructions and ignore rules.
- Replaced broad upstream package data globs with model/documentation-only includes.
- Replaced machine-specific example paths in the copied full documentation.
- Updated the SimpleNamespace fixture in test_angled_foot_search.py to provide the current planner hooks. Without this fixture update, five tests failed before reaching their assertions.
- Solver/algorithm Python files are copied unchanged from the workspace.

## Not validated

No fresh-environment dependency resolution test, full-motion retarget run, live Viser GUI session, policy training, physical-robot execution or dynamic-feasibility certification was performed. Other included tests were not claimed as passing. No datasets or outputs are distributed, and no GitHub repository was created/pushed.
