'''Figures of 05_finetune, drawn from results/summary.json only.'''
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.utils.plots import LW, METHOD_COLORS, METHOD_LABELS, MS, figure, model_label, plain, save_figure

CORPORA = {'wiki': 'WikiText-2', 'code': 'code'}
ORDER = ('variance', 'variance_4096', 'variance_16000', 'norm', 'mkl', 'high')  # order of the rules in the legend


def draw(cfg: dict, s: dict, out: Path) -> None:
    '''One row per model, one column (a, b, c) per corpus and length of figures.keys, all on one vertical axis: the gap of each rule to the intact model fine-tuned on the same tokens (nats, log scale) against the fine-tuning tokens.'''
    models, keys = list(s['models']), cfg['figures']['keys']
    fig = figure(1.75 * len(models) + 0.9)
    axes = np.atleast_2d(fig.subplots(len(models), len(keys), sharex=True, sharey=True))
    handles: dict[str, object] = {}
    for i, n in enumerate(models):
        d = s['models'][n]
        x = np.asarray(d['tokens'], float) / 1e6
        for j, key in enumerate(keys):
            ax = axes[i, j]
            for r, y in d['gap'].get(key, {}).items():
                handles[r], = ax.plot(x, y, color=METHOD_COLORS[r], marker='o', ms=MS, lw=LW)
            ax.set_yscale('log')
            if i == 0:
                corpus, tokens = key.split('_')
                ax.set_title(f'({"abcdefghijkl"[j]}) {CORPORA.get(corpus, corpus)}, {tokens} tokens')
            if i == len(models) - 1:
                ax.set_xlabel('fine-tuning tokens (M)')
        axes[i, 0].set_ylabel(f'{model_label(n)}\ngap (nats)')
    axes[0, 0].set_xticks(np.asarray(cfg['eval_tokens'], float) / 1e6)
    axes[0, 0].xaxis.set_major_formatter(plain)
    rules = [r for r in ORDER if r in handles] + [r for r in handles if r not in ORDER]
    fig.legend([handles[r] for r in rules], [METHOD_LABELS[r] for r in rules], loc='outside lower center', ncol=2)
    fig.align_titles()
    save_figure(fig, out / 'finetune.pdf')
