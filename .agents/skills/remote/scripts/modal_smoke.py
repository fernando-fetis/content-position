'''Remote checks. Only the data and GPU pilots need HF_TOKEN.'''
import subprocess
import sys
from pathlib import Path

import modal

SCRIPTS = '.agents/skills/remote/scripts'
root = Path(__file__).resolve().parents[4] if modal.is_local() else Path('/repo')
app = modal.App('content-position-rope-smoke')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install_from_requirements(str(root / 'requirements.txt'))
         .add_local_dir(root / 'src', '/repo/src', ignore=['**/__pycache__/**'])
         .add_local_dir(root / SCRIPTS, f'/repo/{SCRIPTS}', ignore=['**/__pycache__/**'])
         .add_local_dir(root / 'experiments', '/repo/experiments', ignore=['**/results/**', '**/figures/**', '**/__pycache__/**']))


@app.function(image=image, cpu=2, memory=8192, timeout=1800)
def smoke() -> None:
    subprocess.run([sys.executable, f'{SCRIPTS}/smoke.py'], cwd='/repo', check=True)


@app.function(image=image, gpu='L40S', cpu=4, memory=32768, timeout=2400,
              volumes={'/hf': modal.Volume.from_name('content-position-rope-hf', create_if_missing=True)})
def pilot() -> None:
    '''Exercise production checkpoints and a real optimizer update on a 48 GB GPU.'''
    import os
    os.environ.update(HF_HOME='/hf', HF_HUB_DISABLE_PROGRESS_BARS='1', PYTORCH_ALLOC_CONF='expandable_segments:True', OMP_NUM_THREADS='4')
    subprocess.run([sys.executable, '-u', f'{SCRIPTS}/pilot.py'], cwd='/repo', check=True)


@app.function(image=image, cpu=6, memory=24576, timeout=1800)
def check_data() -> None:
    import os
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, '-u', 'src/core/check_tasks.py', '--workers', '4'], cwd='/repo', check=True)


def hf_secret() -> modal.Secret:
    from dotenv import dotenv_values
    token = dotenv_values(root / '.env')['HF_TOKEN']
    return modal.Secret.from_dict({'HF_TOKEN': token})


@app.local_entrypoint()
def gpu() -> None:
    pilot.with_options(secrets=[hf_secret()]).remote()


@app.local_entrypoint()
def data() -> None:
    check_data.with_options(secrets=[hf_secret()]).remote()


@app.function(image=image, gpu='L40S', cpu=4, memory=49152, timeout=1800)
def peak_shapes() -> None:
    import os
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS='1', PYTORCH_ALLOC_CONF='expandable_segments:True', OMP_NUM_THREADS='4')
    subprocess.run([sys.executable, '-u', f'{SCRIPTS}/capacity.py'], cwd='/repo', check=True)


@app.local_entrypoint()
def capacity() -> None:
    peak_shapes.with_options(secrets=[hf_secret()]).remote()
