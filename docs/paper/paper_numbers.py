'''The numbers of the paper that aggregate the summaries of the experiments: python docs/paper/paper_numbers.py prints them.'''
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def summary(name: str) -> dict:
    return json.loads((ROOT / 'experiments' / name / 'results' / 'summary.json').read_text())


def ratio(a: np.ndarray, b: np.ndarray) -> str:
    '''The geometric mean and the range of a / b over the settings (model, corpus and length), and in how many a > b.'''
    q = a / b
    return f'{np.exp(np.log(q).mean()):.2f} ({q.min():.2f} to {q.max():.2f}), above 1 in {(q > 1).sum()} of {q.size}'


def spearman(a: list[float], b: list[float]) -> float:
    rank = lambda x: np.array([np.mean(np.flatnonzero(np.sort(x) == v)) for v in x])
    return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])


def main() -> None:
    planes = summary('04_planes')
    models = planes['models']
    keys = list(next(iter(models.values()))['loss_increase'])
    for fraction in next(iter(models.values()))['loss_increase'][keys[0]]:
        loss = lambda rule: np.array([[m['loss_increase'][k][fraction][rule] for k in keys] for m in models.values()])
        print(f'planes, {fraction} rotated')
        for rule in ('norm', 'mkl', 'high', 'elitekv', 'variance', 'per_layer', 'global'):
            print(f'  {rule}: median loss {np.median(loss(rule)):.3f}; over variance {ratio(loss(rule), loss("variance"))}; over elitekv {ratio(loss(rule), loss("elitekv"))}')
    layers = lambda rule: np.array([[m['rotation']['layers']['loss_increase'][k][rule] for k in keys] for m in models.values()])
    print('layers, one quarter without rotation')
    for rule in ('variance', 'interleaved', 'first', 'last'):
        print(f'  {rule}: median loss {np.median(layers(rule)):.3f}; over variance {ratio(layers(rule), layers("variance"))}')
    for pair, count in planes['comparison']['layers'].items():
        print(f'  {pair}: {count}')
    for pair in ('per_layer - elitekv', 'global - elitekv'):
        print(f'  {pair}: {planes["comparison"]["planes"][pair]}')
    for k in keys:
        rho = [m['predicted_cost'][k]['variance'] for m in models.values()]
        print(f'predicted cost, {k}: Spearman {min(rho):.2f} to {max(rho):.2f}')
    reported = ('high', 'norm', 'mkl', 'elitekv', 'bound', 'variance', 'cost', 'variance_4096', 'variance_16000', 'global', 'per_layer')
    within = [spearman([m['removed_variance'][f][r] for r in reported if r in m['removed_variance'][f]], [m['loss_increase']['wiki_1024'][f][r] for r in reported if r in m['removed_variance'][f]]) for m in models.values() for f in m['removed_variance']]
    print(f'predicted cost, wiki_1024, within each fraction, allocations included: Spearman {min(within):.2f} to {max(within):.2f}')
    published = ('norm', 'mkl', 'high', 'elitekv', 'variance')
    plotted = [spearman([m['removed_variance'][f][r] for f in m['removed_variance'] for r in published], [m['loss_increase']['wiki_1024'][f][r] for f in m['removed_variance'] for r in published]) for m in models.values()]
    print(f'predicted cost, wiki_1024, the five rules and three fractions of the first figure: Spearman {min(plotted):.2f} to {max(plotted):.2f}')
    for name, m in summary('05_finetune')['models'].items():
        for k, gap in m['gap'].items():
            print(f'fine-tuning, {name}, {k}: ' + ', '.join(f'{rule} {g[0]:.3f} to {g[-1]:.3f}' for rule, g in gap.items()))


if __name__ == '__main__':
    main()
