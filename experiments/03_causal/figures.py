'''Figures of 03_causal, drawn from results/summary.json only: the damage of each edit by group, case and group size, with the controls matched on the removed variance, for the document (causal_suite) and for one column of the paper (paper_causal).'''
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.core.tasks import cases
from src.utils.plots import BACKGROUND, FS, FS_SMALL, FS_TINY, GUIDE, INK, LW, LW_HAIR, LW_THIN, MS, MS_LARGE, NEUTRAL, PART_COLORS, SOFT, case_label, figure, paper_text, save_figure

GROUPS = {'positional': (r'$G_{\mathrm{pos}}^\psi$', PART_COLORS['positional']), 'symbolic': (r'$G_{\mathrm{sym}}^\psi$', PART_COLORS['symbolic']), 'interacting': (r'$G_{\mathrm{int}}^\psi$', PART_COLORS['interaction']), 'random': (r'$G_{\mathrm{rand}}^\psi$', SOFT)}  # the groups of `sec:causal` drawn per edit, and their colours
EDITS = {'no_position': r'$p, \epsilon$', 'no_symbolic': r'$s, \epsilon$', 'no_interaction': r'$\epsilon$'}  # the parts each edit removes
TARGETS = {'no_position': 'positional', 'no_symbolic': 'symbolic', 'no_interaction': 'interacting'}  # the group each edit is aimed at
PAIR = 0.04  # half the distance between a targeted group and its control
WIDTH = 0.8  # width of the slot of one edit, shared by its groups
PER_ROW = 5  # most columns side by side; with more, the columns are split into two blocks
PAPER_CASES = 2  # columns of paper_causal besides the text
PAPER_PARTS = {'positional': ('no_position', 'positional'), 'symbolic': ('no_symbolic', 'symbolic')}  # the edits of paper_causal and the group each one is aimed at
DASHED = (0, (3, 1.5))


def evaluated_by(s: dict, case: str) -> int:
    '''The number of models in whose evaluated cases a case is.'''
    return sum(case in d['evaluated'] for d in s['models'].values())


def title(cfg: dict, column: str) -> str:
    '''The case_label of a column.'''
    return case_label(f'text_{cfg["text_tokens"]}' if column == 'text' else column)


def panel(ax: plt.Axes, s: dict, column: str, pct: int, ms: float = MS) -> None:
    '''One case (or the text) and group size. Per edit: for each group, the range over the models that evaluate the case of Delta ell (bar) and its mean over them (dot); beside the group the edit targets (TARGETS), the range and mean of its matched control (thin bar, hollow dot), and the mean when every non-sink head is edited (G_all, dashed line). Symmetric log scale, higher is more damage.'''
    def values(edit: str, name: str) -> list[float]:
        rows = (d['edits'].get(edit, {}).get(name, {}) for d in s['models'].values())
        return [r[column] for r in rows if column in r]

    offsets = np.linspace(-WIDTH / 2, WIDTH / 2, 2 * len(GROUPS) + 1)[1::2]
    for e, edit in enumerate(EDITS):
        for x, (group, (_, color)) in zip(e + offsets, GROUPS.items()):
            target = group == TARGETS[edit]
            at = x - PAIR if target else x
            if ys := values(edit, f'{group}_{pct}'):
                ax.plot([at] * 2, [min(ys), max(ys)], color=color, lw=LW, solid_capstyle='butt', zorder=2)
                ax.plot(at, np.mean(ys), 'o', ms=ms, color=color, mec=BACKGROUND, mew=LW_HAIR, zorder=3)
            if target and (cs := values(edit, f'control_{group}_{pct}')):
                ax.plot([x + PAIR] * 2, [min(cs), max(cs)], color=color, lw=LW_THIN, solid_capstyle='butt', zorder=2)
                ax.plot(x + PAIR, np.mean(cs), 'o', ms=MS, mfc=BACKGROUND, mec=color, mew=LW_THIN, zorder=3)
        if ys := values(edit, 'all'):
            ax.plot([e - WIDTH / 2, e + WIDTH / 2], [np.mean(ys)] * 2, color=INK, lw=LW, ls=DASHED, zorder=1)
        if e:
            ax.axvline(e - 0.5, color=GUIDE, lw=LW_HAIR, zorder=0)
    ax.set_yscale('symlog', linthresh=0.1, linscale=0.6)
    ax.set_xticks(range(len(EDITS)), list(EDITS.values()))
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(EDITS) - 0.5)


def fit(axs: list[plt.Axes], pad: float = 0.06) -> None:
    '''The same vertical limits for axs: the range of their data widened by pad of it on each side in the scale's coordinates, so that no mark touches a frame.'''
    ys = np.concatenate([np.asarray(l.get_ydata(), float) for ax in axs for l in ax.lines])
    t = axs[0].yaxis.get_transform()
    lo, hi = t.transform(np.array([[ys.min()], [ys.max()]]))[:, 0]
    lims = t.inverted().transform(np.array([[lo - pad * (hi - lo)], [hi + pad * (hi - lo)]]))[:, 0]
    for ax in axs:
        ax.set_ylim(*lims)


def legend(fig: plt.Figure, ncols: int, **kw: object) -> None:
    '''The groups, G_all, the control and the encoding of the models, below the panels and read by rows.'''
    marker = lambda color, **k: plt.Line2D([], [], **{'lw': LW, 'marker': 'o', 'ms': MS, 'color': color, 'mec': BACKGROUND, 'mew': LW_HAIR} | k)
    entries = [(marker(color), label) for label, color in GROUPS.values()]
    entries += [(plt.Line2D([], [], color=INK, lw=LW, ls=DASHED), r'$G_{\mathrm{all}}$')]
    entries += [(marker(NEUTRAL, lw=LW_THIN, mfc=BACKGROUND, mec=NEUTRAL, mew=LW_THIN), r'control, $C_{\mathcal{K}}(G)$')]
    entries += [(marker(NEUTRAL, ls='none'), 'mean over models'), (plt.Line2D([], [], color=NEUTRAL, lw=LW), 'range over models')]
    rows = [entries[k:k + ncols] for k in range(0, len(entries), ncols)]
    entries = [r[c] for c in range(ncols) for r in rows if c < len(r)]  # matplotlib fills a legend by columns
    fig.legend([h for h, _ in entries], [l for _, l in entries], loc='outside lower center', ncols=ncols, **kw)


def causal_suite(cfg: dict, s: dict, out: Path) -> None:
    '''One column per case that some model evaluates, then the text, and one row per group size psi; with more than PER_ROW columns, two blocks of rows. The cases share their vertical scale, and the text has its own.'''
    pcts = [round(100 * q) for q in cfg['fractions']]
    columns = [c for c in cases(cfg['tasks']) if evaluated_by(s, c)] + ['text']
    blocks = 1 if len(columns) <= PER_ROW else 2
    ncols = -(-len(columns) // blocks)
    wide = ncols <= PER_ROW
    fig = figure((2.0 if blocks == 1 else 1.75) * blocks * len(pcts) + 0.75)
    grid = fig.add_gridspec(blocks * len(pcts), ncols)
    first: dict[bool, plt.Axes] = {}  # the axes whose vertical scale the cases, and the text, share
    shared: dict[bool, list[plt.Axes]] = {False: [], True: []}
    for k, column in enumerate(columns):
        (b, c), text = divmod(k, ncols), column == 'text'
        for r, pct in enumerate(pcts):
            ax = fig.add_subplot(grid[b * len(pcts) + r, c], sharey=first.get(text))
            first.setdefault(text, ax)
            shared[text].append(ax)
            panel(ax, s, column, pct, ms=MS_LARGE if wide else MS)
            if not r:
                ax.set_title(title(cfg, column) if wide else title(cfg, column).replace('(', '\n('), fontsize=FS if ncols < PER_ROW else FS_SMALL if wide else FS_TINY)
            if r == len(pcts) - 1:
                ax.set_xlabel('removed')
            else:
                ax.tick_params(labelbottom=False)
            if text or not c:
                ax.set_ylabel(r'$\Delta\ell$ (nats per token)' if text else r'$\Delta\ell$ (nats)', fontsize=FS if blocks == 1 else FS_SMALL)
            else:
                ax.tick_params(labelleft=False)
            if c == ncols - 1 or text:
                ax.annotate(rf'$\psi = {pct / 100:g}$', xy=(1, 0.5), xycoords='axes fraction', xytext=(0.9, 0), textcoords='offset fontsize', rotation=-90, ha='center', va='center')
    for axs in shared.values():
        fit(axs)
    legend(fig, 4, handlelength=1.6)
    save_figure(fig, out / 'causal_suite.pdf')


def paper_causal(cfg: dict, s: dict, out: Path) -> None:
    '''causal_suite for the paper: the edits that remove the positional and the symbolic component, on the most positional and most symbolic heads (range and mean over the models) and their matched controls (mean), at the smallest group size, on the text and on the PAPER_CASES tasks that most models evaluate, each at the length that most models evaluate (the longest one in a tie).'''
    names = list(cases(cfg['tasks']))
    best = [max((f'{task}_{n}' for n in ns), key=lambda c: (evaluated_by(s, c), int(c.rsplit('_', 1)[1]))) for task, ns in cfg['tasks'].items()]
    top = sorted((c for c in best if evaluated_by(s, c)), key=lambda c: -evaluated_by(s, c))[:PAPER_CASES]
    columns = sorted(top, key=names.index) + ['text']
    fig = figure(1.6, 0.59)
    axs = fig.subplots(1, len(columns), squeeze=False)[0]
    pct = round(100 * min(cfg['fractions']))
    for ax, column in zip(axs, columns):
        for e, (edit, _) in enumerate(PAPER_PARTS.values()):
            for x, (_, group) in zip((e - 0.2, e + 0.2), PAPER_PARTS.values()):
                values = lambda name: [r[column] for d in s['models'].values() if column in (r := d['edits'].get(edit, {}).get(name, {}))]
                color, ys, cs = GROUPS[group][1], values(f'{group}_{pct}'), values(f'control_{group}_{pct}')
                ax.plot([x - 0.05] * 2, [min(ys), max(ys)], color=color, lw=LW, solid_capstyle='butt', zorder=2)
                ax.plot(x - 0.05, np.mean(ys), 'o', ms=MS_LARGE, color=color, mec=BACKGROUND, mew=LW_HAIR, zorder=3)
                ax.plot(x + 0.08, np.mean(cs), 'o', ms=MS_LARGE, mfc=BACKGROUND, mec=color, mew=LW_THIN, zorder=3)
        ax.axvline(0.5, color=GUIDE, lw=LW_HAIR, zorder=0)
        ax.set_yscale('symlog', linthresh=0.1, linscale=0.6)
        ax.set_xlim(-0.5, 1.5)
        ax.tick_params(axis='x', length=0)
        fit([ax])
        ax.set_title(title(cfg, column))
        ax.set_xticks(range(len(PAPER_PARTS)), list(PAPER_PARTS))
    axs[0].set_ylabel(r'damage $\Delta\ell$ (nats)')
    axs[len(axs) // 2].set_xlabel('component removed from the logits')
    marks = [plt.Line2D([], [], color=GROUPS[g][1], lw=LW, marker='o', ms=MS_LARGE, mec=BACKGROUND, mew=LW_HAIR) for g in PAPER_PARTS] + [plt.Line2D([], [], ls='none', marker='o', ms=MS_LARGE, mfc=BACKGROUND, mec=NEUTRAL, mew=LW_THIN)]
    fig.legend(marks, ['most positional heads', 'most symbolic heads', 'matched control'], loc='outside lower center', ncols=3, handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
    save_figure(fig, out / 'paper_causal.pdf')


def draw(cfg: dict, s: dict, out: Path) -> None:
    causal_suite(cfg, s, out)
    with paper_text():
        paper_causal(cfg, s, out)
