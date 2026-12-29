'''Summarizes raw results kept in any folder and draws their figures without touching the experiment: writes .temp/preview/<NN_name>/results/summary.json and .temp/preview/<NN_name>/figures/. The results of the other experiments are read from their folders.

Usage: .venv/bin/python .agents/skills/update-results/scripts/preview.py <NN_name> <folder with the raw files> [--force]'''
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src import run
from src.utils import results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('experiment')
    p.add_argument('raw', type=Path)
    p.add_argument('--force', action='store_true', help='accept raw files of different configurations')
    a = p.parse_args()
    raw = [f.resolve() for f in sorted(a.raw.glob('*')) if f.suffix in ('.json', '.npz') and f.stem != 'summary']
    if not raw:
        raise SystemExit(f'no raw results in {a.raw}')
    root = ROOT / '.temp' / 'preview'
    shutil.rmtree(root / a.experiment, ignore_errors=True)
    for exp in sorted(results.EXPERIMENTS.glob('[0-9][0-9]_*')):  # links, so that nothing is copied or written outside the preview
        folder = root / a.experiment / 'inputs' / exp.name
        folder.mkdir(parents=True)
        if exp.name != a.experiment:
            (folder / 'results').symlink_to(exp / 'results')
    target = root / a.experiment / 'inputs' / a.experiment / 'results'
    target.mkdir()
    for f in raw:
        (target / f.name).symlink_to(f)
    results.OUTPUT_ROOT = root / a.experiment / 'inputs'
    for stage in ('summarize', 'figures'):
        sys.argv = ['run.py', a.experiment, stage, *(['--force'] if a.force and stage == 'summarize' else [])]
        run.main()
    out = root / a.experiment
    (out / 'results').mkdir()
    for f in target.glob('summary.*'):
        shutil.move(f, out / 'results' / f.name)
    if (target.parent / 'figures').exists():
        shutil.move(target.parent / 'figures', out / 'figures')
    shutil.rmtree(out / 'inputs')
    print(f'{len(raw)} raw files, preview in {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
