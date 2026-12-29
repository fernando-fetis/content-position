'''Compares two summaries of an experiment: the configuration, the keys only one of them has and, for each quantity (a key path with * for the model and <case> for a task and its length), over its numbers: how many, the median and the largest absolute change, where the largest is, and how many values change sign.

Usage: .venv/bin/python .agents/skills/update-results/scripts/compare.py <NN_name> [--old <git revision or summary.json>] [--new <summary.json>] [--depth 4] [--match REGEX]
By default, the summary in the working tree against the one of HEAD.'''
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
TASKS = ('index', 'category', 'last_category', 'fixed_point', 'successor', 'text')
sys.path.insert(0, str(ROOT))
from src import registry
from src.utils.results import load


def leaves(x: object, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], object]:
    '''Every value by its key path; an array or a list of numbers is one value.'''
    if isinstance(x, dict):
        return {p: v for k, y in x.items() for p, v in leaves(y, (*path, str(k))).items()}
    if isinstance(x, list) and not all(isinstance(y, (int, float)) for y in x):
        return {p: v for i, y in enumerate(x) for p, v in leaves(y, (*path, str(i))).items()}
    return {path: x}


def numeric(x: object) -> np.ndarray | None:
    a = np.asarray(x)
    return a.astype(float) if a.dtype.kind in 'iufb' else None


def summary(source: str, name: str) -> dict:
    '''A summary from a file or from a git revision, with its arrays.'''
    if source.endswith('.json'):
        return load(Path(source))
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in ('.json', '.npz'):
            r = subprocess.run(['git', 'show', f'{source}:experiments/{name}/results/summary{suffix}'], cwd=ROOT, capture_output=True)
            if r.returncode == 0:
                (Path(tmp) / f'summary{suffix}').write_bytes(r.stdout)
            elif suffix == '.json':
                raise SystemExit(r.stderr.decode())
        return load(Path(tmp) / 'summary.json')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('experiment')
    p.add_argument('--old', default='HEAD')
    p.add_argument('--new', default='')
    p.add_argument('--depth', type=int, default=4, help='keys of the path that name a quantity')
    p.add_argument('--match', default='', help='print every changed value whose path matches')
    a = p.parse_args()
    old, new = summary(a.old, a.experiment), summary(a.new or str(ROOT / 'experiments' / a.experiment / 'results' / 'summary.json'), a.experiment)
    configs = [leaves(s.pop('meta', {}).get('config', {})) for s in (old, new)]
    for path in sorted(set(configs[0]) | set(configs[1])):
        u, v = (c.get(path, '(absent)') for c in configs)
        if u != v:
            print(f'config {"/".join(path)}: {u} -> {v}')
    A, B = leaves(old), leaves(new)
    show = lambda path: '/'.join(path)
    group = lambda path: show(tuple('*' if k in registry() else re.sub(rf'^({"|".join(sorted(TASKS, key=len, reverse=True))})_\d+$', '<case>', k) for k in path)[:a.depth])
    for label, only in (('only in the old', set(A) - set(B)), ('only in the new', set(B) - set(A))):
        for g in sorted({group(q) for q in only}):
            print(f'{label}: {g} ({sum(group(q) == g for q in only)} values)')
    rows: dict[str, list[tuple[float, str, int, int]]] = {}
    replaced: dict[str, list[str]] = {}  # text that differs, or arrays of another shape
    for path in (q for q in A if q in B):
        x, y = (None if v is None else np.atleast_1d(v) for v in (numeric(A[path]), numeric(B[path])))
        if x is None or y is None or x.shape != y.shape:
            if x is None and y is None and A[path] == B[path]:
                continue
            replaced.setdefault(group(path), []).append(f'{show(path)}: ' + (f'{A[path]} -> {B[path]}' if x is None or y is None else f'shape {x.shape} -> {y.shape}'))
            continue
        d = np.abs(y - x)
        d[np.isnan(x) & np.isnan(y)] = 0
        d[np.isnan(d)] = np.inf  # a value that became, or stopped being, NaN
        if x.size:
            rows.setdefault(group(path), []).append((float(d.max()), show(path), int(((x * y) < 0).sum()), x.size))
            if a.match and re.search(a.match, show(path)) and d.max() > 0:
                print(f'{show(path)}: {np.array2string(x, precision=4, threshold=8)} -> {np.array2string(y, precision=4, threshold=8)}')
    for g, r in sorted(replaced.items()):
        print(f'not comparable: {g} ({len(r)} values), e.g. {r[0]}')
    changed = {g: r for g, r in rows.items() if max(r)[0] > 0}
    print(f'\n{len(changed)} of {len(rows)} quantities change')
    for g, r in sorted(changed.items()):
        worst = max(r)
        print(f'{g}: {sum(n for *_, n in r)} values, largest change per entry: median {np.median([d for d, *_ in r]):.3g}, maximum {worst[0]:.3g} at {worst[1]}; {sum(s for _, _, s, _ in r)} sign changes')


if __name__ == '__main__':
    main()
