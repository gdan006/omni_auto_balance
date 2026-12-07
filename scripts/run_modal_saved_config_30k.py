"""Detached paired 24k-to-30k resume using each checkpoint's saved config."""
import importlib.util
from pathlib import Path
import modal

app = modal.App('holosoma-dance1-resume-saved-30k')
motion_volume = modal.Volume.from_name('holosoma-wbt-data')
runs_volume = modal.Volume.from_name('holosoma-wbt-runs', create_if_missing=True)
wandb_secret = modal.Secret.from_name('wandb')

registry_secret = None
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        'existing_modal_runner', ROOT / 'src/holosoma/holosoma/run_modal.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    registry_secret = runner.registry_secret

image = modal.Image.from_registry(
    'ghcr.io/gdan006/holosoma-wbt:isaacsim-5.1.0',
    secret=registry_secret, add_python='3.11')
if modal.is_local():
    image = (image.add_local_dir(str(ROOT / 'new_holosoma/holosoma/src/holosoma'),
                        remote_path='/workspace/holosoma/src/holosoma',
                        ignore=['**/__pycache__/**', '**/*.pyc'])
         .add_local_file(str(ROOT / 'scripts/resume_saved_config_30k.py'),
                         remote_path='/workspace/holosoma/resume_saved_config_30k.py'))


@app.function(image=image, gpu='L40S', cpu=8, memory=32768, timeout=86400,
              volumes={'/vol/holosoma-wbt-data': motion_volume,
                       '/vol/holosoma-wbt-runs': runs_volume},
              secrets=[wandb_secret])
def train(method: str):
    import subprocess
    import shlex
    if method not in ('omni_original', 'current_pipeline'):
        raise ValueError(method)
    base = f'/vol/holosoma-wbt-data/resume_dance1_24k_to30k/{method}'
    command = [
        'python', '-u', 'resume_saved_config_30k.py',
        '--checkpoint', f'{base}/checkpoint.pt',
        '--motion', f'{base}/dance1_subject1.npz',
        '--name', f'g1-dance1-subject1-{method}-saved-config-24k-to30k',
    ]
    # Install the new repo's package entry points into the disposable container.
    shell = ('set -e; source scripts/source_isaacsim_setup.sh; '
             'python -m pip install --no-deps --no-build-isolation -e src/holosoma; '
             'exec ' + shlex.join(command))
    try:
        subprocess.run(['bash', '-c', shell], cwd='/workspace/holosoma', check=True)
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main(method: str):
    if method not in ('omni_original', 'current_pipeline'):
        raise ValueError(method)
    call = train.spawn(method)
    print(f'Training submitted. Function call ID: {call.object_id}', flush=True)
    try:
        for entry in call.logs.stream():
            print(entry.message, end='', flush=True)
    except KeyboardInterrupt:
        print(f'Detached. Training continues: {call.object_id}', flush=True)
