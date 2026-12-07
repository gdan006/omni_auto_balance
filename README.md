# omni_auto_balance

Complete implementation snapshot of the local Holosoma workspace, including the current balance-aware retargeting extensions, training, simulation, inference and evaluation code.

Built on [Amazon FAR Holosoma](https://github.com/amazon-far/holosoma) and [OmniRetarget](https://omniretarget.github.io/). Upstream licenses/notices/citation are retained. Balance extensions are described in [METHOD.md](METHOD.md); original OmniRetarget is not claimed as a new contribution.

## Modules included

| Path | Functions |
|---|---|
| src/holosoma_retargeting | All local retarget modules/variants, configs, examples, source adapters, conversion utilities, visualizers, evaluation code and tests |
| src/holosoma | Training/PPO, environments, managers, rewards/termination, simulators, bridges, robot/scene assets, callbacks and quality/hardware/stability metrics |
| src/holosoma_inference | Policy inference, SDK/robot interfaces, input controls, configs, ROS services, deployment docs and shipped baseline policies |
| new_holosoma/holosoma | The second local source checkout used by the paired evaluator, including its C++ inference implementation |
| scripts | All local setup/source scripts, retarget, replay, training/resume, evaluation, plotting and automation helpers |
| tests, demo_scripts, docker, docs, .github | Original test infrastructure, demos, container files, documentation and workflow definitions |
| samples | Curated source inputs plus nominal/Balance outputs for ten cases |

G1, R1, T1, H1 and object/terrain model assets present in the relevant source trees are included. Upstream-shipped demo data and default policy files are retained for their default workflows. Private/local virtual environments, downloaded model weights, experiment checkpoints and generated result collections are not implementation modules; see the explicit boundary in [BUNDLE_SCOPE.md](BUNDLE_SCOPE.md).

## Start with the included retarget examples

Install the retarget environment from this repository root:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./src/holosoma_retargeting[dev]"

python scripts/sample.py list
python scripts/sample.py replay g1_90_08_stageii
python scripts/sample.py retarget g1_90_08_stageii
python scripts/sample.py retarget g1_90_08_stageii --reuse-nominal
~~~

Saved samples are not overwritten; reruns write to ignored outputs/. See [samples/README.md](samples/README.md) for actual convergence flags and historical variants, including the separate R1 adapter.

## Training, simulation and inference

These components retain their original package dependencies and backend-specific environments. Including their source does not install Isaac/MuJoCo Warp, robot SDKs, ROS2 or GPU drivers automatically.

- [Upstream workspace guide](README_UPSTREAM.md)
- [Training/simulation guide](src/holosoma/README.md)
- [Inference/deployment guide](src/holosoma_inference/README.md)
- [Full retargeting guide](src/holosoma_retargeting/README.md)
- The original environment setup scripts are under scripts/ and new_holosoma/holosoma/scripts/.

The paired evaluator defaults to the bundled new_holosoma/holosoma tree. It still needs its evaluation environment and explicitly supplied matching checkpoints/reference files. User experiment policy weights are not the same as the upstream baseline ONNX files shipped here.

## Method and provenance

- [Balance overview](METHOD.md)
- [Balance equations, Vietnamese](src/holosoma_retargeting/holosoma_retargeting/docs/CURRENT_PIPELINE_METHOD_VI.md)
- [Full formula/source audit](src/holosoma_retargeting/holosoma_retargeting/docs/CURRENT_PIPELINE_METHOD_VI_FULL.md)
- [Implementation coverage and exclusions](BUNDLE_SCOPE.md)
- BUNDLE_INVENTORY.json: per-file hashes for source/config/asset coverage.
- SOURCE_MANIFEST.json: earlier focused-package provenance; samples/catalog.json: data/result hashes.
- [Validation performed](VALIDATION.md)

## Focused Balance tests

Run in the installed retarget environment:

~~~bash
python -m pytest --rootdir=. \
  --confcutdir=src/holosoma_retargeting/tests \
  src/holosoma_retargeting/tests/test_multiseed_ik.py \
  src/holosoma_retargeting/tests/test_original_omni_stage_split.py \
  src/holosoma_retargeting/tests/test_angled_foot_search.py \
  src/holosoma_retargeting/tests/test_omni_height.py \
  src/holosoma_retargeting/tests/test_contact_velocity.py \
  src/holosoma_retargeting/tests/test_nearest_feasible_ik.py
~~~

The full multi-backend test suite needs the environments described in the upstream guides; it has not been claimed as passing in a single retarget environment.

## Publish

See [PUSH_TO_GITHUB.md](PUSH_TO_GITHUB.md). New implementation files are explicitly checked against ignore rules so that git add . includes them. Additional user checkpoints/results remain external unless separately selected.
