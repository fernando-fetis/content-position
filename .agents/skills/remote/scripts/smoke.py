'''Run the numerical smoke stages in dependency order on a remote CPU.'''
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    failed = []
    for exp in sorted((root / 'experiments').glob('[0-9][0-9]_*/run.py')):
        name = exp.parent.name
        for stage in ('compute', 'summarize', 'check'):
            print(f'smoke: {name} {stage}', flush=True)
            args = ['--force'] if stage == 'compute' else []
            result = subprocess.run([sys.executable, 'src/run.py', name, stage, '--smoke', *args], cwd=root)
            if result.returncode:
                failed.append((name, stage))
        if not any(e == name for e, _ in failed):
            print(f'{name}: passed', flush=True)
    if failed:
        raise RuntimeError(f'Failed smoke stages: {failed}')
    print('All smoke checks passed', flush=True)


if __name__ == '__main__':
    main()
