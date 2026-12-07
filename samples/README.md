# Paired input motions and saved retarget results

These are actual saved nominal and Balance outputs paired with their input motions. NPZ containers were losslessly recompressed; every contained NPY member was checked byte-identical to the original result.

## Quick start

Activate the installed retarget environment first, then run from the repository root:

~~~bash
python scripts/sample.py list
python scripts/sample.py replay g1_90_08_stageii
python scripts/sample.py replay g1_90_08_stageii --variant nominal
python scripts/sample.py retarget g1_90_08_stageii
python scripts/sample.py retarget g1_90_08_stageii --reuse-nominal
~~~

Reruns use the current bundled implementation, write to ignored outputs/, and do not modify saved samples. Results labeled 10mm were produced by an older shared-budget executor; current reruns use independent-per-seed multiseed. Do not interpret fresh reruns as a bitwise reproduction of every historical variant.

Prepared SMPL-X inputs already contain global joint positions. Replaying and retargeting these inputs does not require distributing or loading SMPL-X body-model weights.

## Cases

| Case | Frames | FPS | Historical variant | Recorded convergence |
|---|---:|---:|---|---|
| g1_dance1_subject1 | 3945 | 30 | omni_height_10mm_multiseed | False |
| g1_dance1_subject2 | 3945 | 30 | omni_height_10mm | False |
| g1_dance1_subject3 | 3945 | 30 | omni_height_10mm_multiseed | False |
| g1_dance2_subject1 | 6771 | 30 | omni_height_10mm | False |
| g1_dance2_subject2 | 6771 | 30 | omni_height_10mm_multiseed | False |
| g1_dance2_subject3 | 6771 | 30 | omni_height_10mm_multiseed | False |
| g1_90_08_stageii | 169 | 30 | chunwan_balance_no_5cm | False |
| g1_90_15_stageii | 298 | 30 | chunwan_balance_no_5cm | False |
| g1_85_07_stageii | 240 | 30 | chunwan_balance_no_5cm | False |
| r1_dance1_subject1 | 3945 | 30 | r1_nominal_uniform_balance | False |

Each case has its input path, nominal path, Balance path and SHA-256 hashes in [catalog.json](catalog.json). Nominal files are the saved pre-Balance checkpoints; some runs no longer had a separate omni_original file, so their matching before_balance checkpoint is used.

All included saved outputs report balance_converged=False. They are retained for inspection of the actual behavior, not presented as successful dynamic-balance certificates. In particular, a full-length qpos file may still contain uncontained events, deferred contacts or fallback frames.

Excluded: r1_dance1_subject2, because its Balance output is zero bytes. Failed prefixes and other historical variants are not mixed into this curated set.

## Input provenance and terms

- LAFAN1 inputs are the existing converted global-position sequences from the local LAFAN1 dataset. The source license is retained in [licenses/LAFAN1-license.txt](licenses/LAFAN1-license.txt); source project: https://github.com/ubisoft/ubisoft-laforge-animation-dataset.
- The three stageii inputs are the existing prepared Chunwan/SMPL-X sequences. Local source-relative paths are recorded in the catalog/result metadata. No SMPL-X model parameters or weights are added.
- The Apache license for implementation code does not relicense the motion samples. Source dataset terms and provenance remain separate.

