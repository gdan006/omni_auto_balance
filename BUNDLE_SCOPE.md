# Full implementation coverage

This update replaces the previous intentionally narrow retarget-only snapshot with the implementation modules present in the local workspace.

## Included

- All eligible source/configuration files under src/, scripts/, tests/, demo_scripts/, docker/, docs/ and .github/.
- Training, PPO, simulator backends, bridge code, managers, callbacks, inference/SDK/ROS modules, all local retarget variants/adapters/visualizers and tests.
- The local new_holosoma/holosoma source tree because the paired evaluator imports it, including C++ sources/build configuration.
- Robot, object/terrain descriptions and mesh/texture assets; all retarget models, including G1/R1/T1/H1.
- Conversion and evaluation utilities, local setup scripts and upstream package metadata.
- Upstream-versioned example motions, the height dictionary used by SMPL-H loading and shipped baseline ONNX policies.
- The previously selected paired samples and portable sample launchers.

BUNDLE_INVENTORY.json lists copied paths, sizes and SHA-256 hashes. One pre-existing packaging test-fixture update is retained; implementation source is copied from the current workspace.

## Deliberately external

- Git object databases and nested Git histories.
- Virtual environments, Python caches, downloaded dependencies and compiled runtime libraries.
- Generated logs, plots and complete experimental result directories; selected paired examples remain in samples/.
- User-trained experiment checkpoints/exports (including the dance/90_08 tracker checkpoints), and independently downloaded dataset archives.
- SMPL/SMPL-X body-model weights and external simulator/robot SDK installations.

These exclusions are data/runtime artifacts, not deleted implementation modules. Installation and input/checkpoint provisioning are still required for the corresponding workflows. Source dataset licenses and upstream notices remain separate from the implementation license.

## Not a reproduction claim

The source/configuration snapshot makes all included implementations reviewable. It does not assert that all simulator backends, ROS services, robot hardware interfaces or the complete cross-backend test suite were executed during packaging.
