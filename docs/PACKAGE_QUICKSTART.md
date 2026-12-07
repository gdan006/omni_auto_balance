# omni_auto_balance

Research code snapshot of a balance-aware extension to [Amazon FAR Holosoma](https://github.com/amazon-far/holosoma) / [OmniRetarget](https://omniretarget.github.io/).

**Primary method:** G1, 10 mm sole-clearance admission, independent IK budget per seed. The current R1 uniform-source-scale adapter is included separately. Optional/legacy implementations remain as shared support code; their presence does not mean they are enabled by the main launcher.

## Attribution and scope

The original OmniRetarget solver is upstream work, not claimed as a new contribution. The G1 baseline is isolated in omni_g1_frozen.py. Balance planning, additional terms and execution checks are described in [METHOD.md](../METHOD.md). Upstream LICENSE, NOTICE, THIRD_PARTY_LICENSES and citation are retained, including the existing terms for robot assets.

Included: code, G1/R1 descriptions/meshes, tests and method documentation.

Curated source motions and paired nominal/Balance results are now included under samples/; see [the example catalog](../samples/README.md). Other motion data, trained checkpoints/ONNX policies, SMPL-X body-model weights, logs, evaluation plots and local environments remain excluded. This package does not train/deploy an RL policy and does not certify dynamic feasibility.

## Installation

Use Python 3.10 or 3.11 in a fresh environment, from the repository root:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./src/holosoma_retargeting[dev]"
~~~

PyTorch is an upstream import dependency; CUDA is not needed for the retarget solver. environment-tested.json records versions in the environment used to validate this snapshot; it is not a cross-platform lockfile. Actual checks are reported in VALIDATION.md.

## Try the included paired examples

After installation, run from the repository root:

~~~bash
python scripts/sample.py list
python scripts/sample.py replay g1_90_08_stageii
python scripts/sample.py replay g1_90_08_stageii --variant nominal
python scripts/sample.py retarget g1_90_08_stageii
~~~

To skip nominal recomputation for G1:

~~~bash
python scripts/sample.py retarget g1_90_08_stageii --reuse-nominal
~~~

Saved examples remain unchanged; reruns write to ignored outputs/. The catalog distinguishes historical variants from fresh current-pipeline runs and reports convergence flags. No policy weights or SMPL-X model assets are needed to replay or retarget the prepared included inputs.

## Supply your own motion

- LAFAN: converted global joint positions NPY, shape (T,22,3), with joint order/coordinate convention expected by the LAFAN loader.
- SMPL-X: prepared NPZ containing global_joint_positions and height. Raw SMPL-X pose parameters must be converted first; data_utils/prep_single_smplx.py is included.
- Obtain SMPL-X assets separately under their own license. Body-model weights are not distributed here; included motion samples are listed separately.

Use absolute data paths below. Relative output paths are resolved from src/holosoma_retargeting/holosoma_retargeting.

## Retarget G1

Choose one input format. The folder contains NAME.npy or NAME.npz respectively.

~~~bash
bash scripts/retarget_g1_balance.sh lafan /absolute/path/to/lafan dance1_subject1
bash scripts/retarget_g1_balance.sh smplx /absolute/path/to/prepared_smplx 90_08_stageii
~~~

The launcher solves original nominal Omni once, saves it, then reuses it for Balance. Results go to outputs/g1/NAME in the runtime directory and are ignored by Git.

To reuse a compatible nominal file and skip its original solve:

~~~bash
bash scripts/retarget_g1_balance.sh lafan /absolute/path/to/lafan dance1_subject1 \
  --resume-retargeted /absolute/path/to/nominal/dance1_subject1.npz
~~~

Nominal reuse requires matching source, preprocessing, frame count, FPS and robot model/pose layout.

## Replay

~~~bash
bash scripts/replay_balance.sh g1 /absolute/path/to/output/dance1_subject1.npz
~~~

CoM/hull and saved feet are displayed. Orange: before Balance; pink: recorded execution target; cyan: actual FK after IK. Saved execution targets are not necessarily raw planner proposals.

## Optional R1 uniform-scale path

R1 uses a distinct nominal initialization and Cartesian point-tracking formulation; it is not the unchanged G1 frozen baseline.

~~~bash
bash scripts/retarget_r1_balance.sh /absolute/path/to/lafan dance1_subject1 3945
bash scripts/replay_balance.sh r1 /absolute/path/to/output/dance1_subject1.npz
~~~

## Documentation and provenance

- [METHOD.md](../METHOD.md): English method flow and extension boundary.
- [Balance formulas and notation, Vietnamese](../src/holosoma_retargeting/holosoma_retargeting/docs/CURRENT_PIPELINE_METHOD_VI.md).
- [Full source audit](../src/holosoma_retargeting/holosoma_retargeting/docs/CURRENT_PIPELINE_METHOD_VI_FULL.md).
- SOURCE_MANIFEST.json identifies copied source/assets by SHA-256. The workspace has local extensions; the upstream HEAD alone does not identify this snapshot.
- VALIDATION.md reports executed checks and limitations.

## Focused regression checks

After installation, run from the root:

~~~bash
python -m pytest --rootdir=. --confcutdir=src/holosoma_retargeting/tests \
  src/holosoma_retargeting/tests/test_multiseed_ik.py \
  src/holosoma_retargeting/tests/test_original_omni_stage_split.py \
  src/holosoma_retargeting/tests/test_angled_foot_search.py \
  src/holosoma_retargeting/tests/test_omni_height.py \
  src/holosoma_retargeting/tests/test_contact_velocity.py \
  src/holosoma_retargeting/tests/test_nearest_feasible_ik.py
~~~

These checks do not replace full-motion evaluation.

## GitHub

See [PUSH_TO_GITHUB.md](../PUSH_TO_GITHUB.md). Publish to your own repository, not the Amazon upstream remote.
