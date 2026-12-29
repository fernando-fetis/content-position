'''Figures of 04_planes, drawn from results/summary.json only, in the order the document includes them: the rules of `tab:rules` (models, tasks, sigma_zeta2_planes), the transport of the score (transport), the predicted cost (cost_loss), the allocations (allocation) and the heads and layers without rotation (nope); paper_prediction and paper_removal are for the paper.'''
from __future__ import annotations

import textwrap
from fractions import Fraction
from pathlib import Path
from string import ascii_lowercase

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from src.core.tasks import cases
from src.utils.plots import ARROW_SCALE, BACKGROUND, CMAP, FS_SMALL, FS_TINY, GUIDE, INK, LW, LW_HAIR, LW_THIN, MARK, MESH_LW, METHOD_COLORS, METHOD_LABELS, MID, MS, MS_SMALL, OURS, figure, model_color, model_label, paper_text, plain, save_figure

CALIBRATED = ('variance_4096', 'variance_16000')  # drawn hollow
ROTATION = 45  # degrees of the model names under the panels
CORPORA = {'wiki': 'WikiText-2', 'code': 'code'}  # labels of the corpora of the config's text


def _title(key: str) -> str:
    corpus, n = key.rsplit('_', 1)
    return f'{CORPORA[corpus]}, {n} tokens'


def _model_ticks(ax: plt.Axes, names: list[str], fontsize: float | None = None) -> None:
    ax.set_xticks(np.arange(len(names)), [model_label(n) for n in names], rotation=ROTATION, ha='right', rotation_mode='anchor', fontsize=fontsize)


def _wrap(label: str) -> str:
    '''A long rule name on two lines, broken before its calibration length when it has one.'''
    return label if len(label) <= 36 else label.replace(' at ', '\nat ', 1) if ' at ' in label else textwrap.fill(label, 36)


def _rule_handle(r: str, marker: str = 'o') -> Line2D:
    c = METHOD_COLORS[r]
    return Line2D([], [], ls='', marker=marker, ms=MS, color=c, mfc=BACKGROUND if r in CALIBRATED else c, mew=LW_THIN, label=METHOD_LABELS[r])


def _grid(rows: list[list[Line2D]]) -> tuple[list[Line2D], int]:
    '''Legend handles laid out one row per list (blanks fill short rows), in the column-major order of fig.legend, and the number of columns.'''
    ncol = max(len(r) for r in rows)
    padded = [r + [Line2D([], [], ls='', label='')] * (ncol - len(r)) for r in rows]
    return [padded[i][j] for j in range(ncol) for i in range(len(rows))], ncol


def _model_rows(names: list[str], **kw: object) -> list[list[Line2D]]:
    '''One legend row of model markers per family.'''
    rows: dict[str, list[Line2D]] = {}
    for n in names:
        rows.setdefault(model_label(n).split('-')[0], []).append(Line2D([], [], color=model_color(n), label=model_label(n), **kw))
    return list(rows.values())


def models(s: dict, keys: list[str], fraction: str, rules: list[str], out: Path) -> None:
    '''Increase of the loss of each rule at one fraction (nats per token, log scale), one column of points per model, one panel per corpus and length; the calibrated variants hollow.'''
    names = list(s['models'])
    fig = figure(3.3)
    axes = fig.subplots(1, len(keys), sharey=True)
    w = 0.8 / len(rules)
    for i, (ax, key) in enumerate(zip(axes, keys)):
        for j, r in enumerate(rules):
            y = [s['models'][n]['loss_increase'][key][fraction][r] for n in names]
            c = METHOD_COLORS[r]
            ax.plot(np.arange(len(names)) + (j - (len(rules) - 1) / 2) * w, y, 'o', ms=MS, color=c, mfc=BACKGROUND if r in CALIBRATED else c, mew=LW_THIN)
        for x in np.arange(len(names) - 1) + 0.5:
            ax.axvline(x, color=GUIDE, lw=LW_HAIR)
        ax.set_yscale('log'), ax.set_xlim(-0.5, len(names) - 0.5), ax.set_title(f'({"ab"[i]}) {_title(key)}')
        ax.yaxis.set_major_formatter(plain)
        _model_ticks(ax, names)
    axes[0].set_ylabel('loss increase (nats per token)')
    fig.legend(handles=[_rule_handle(r) for r in rules], ncol=2, loc='outside lower center')
    fig.align_titles()
    save_figure(fig, out / 'models.pdf')


SYMLOG_LINEAR = 0.1  # nats: the linear range of the colour scale of tasks


def _nats(x: float) -> str:
    '''A change in nats in at most four characters, with a true minus sign: integers from 10 on, one decimal below, 0 when it rounds to zero.'''
    return (f'{x:.0f}' if abs(x) >= 9.95 else '0' if round(x, 1) == 0 else f'{x:.1f}').replace('-', '−')


def tasks(cfg: dict, s: dict, rules: list[str], out: Path) -> None:
    '''Mean change of the answer log-likelihood (edited minus intact, nats) of every rule at the fraction of the tasks, one heatmap per case that some model evaluates (`sec:accuracy`) (two per row, in the order of the config), rules by rows and models by columns, blank where the case is not evaluated for the model, colours on a symmetric logarithmic scale shared by the panels (linear within SYMLOG_LINEAR nats); the top row gives the accuracy of the intact model (percent), grey when the case is not evaluated.'''
    names = [n for n in s['models'] if 'logprob_change' in s['models'][n]]
    shown = [c for c in cases(cfg['tasks']) if any(c in s['models'][n]['evaluated'] for n in names)]
    if not shown:
        print('tasks.pdf: no case evaluated by a model with its task scores, not drawn', flush=True)
        return
    change = lambda n, r, c: s['models'][n]['logprob_change'].get(r, {}).get(c, np.nan)
    M = {c: np.array([[change(n, r, c) for n in names] for r in rules]) for c in shown}
    vmax = max((np.nanmax(np.abs(x)) for x in M.values() if np.isfinite(x).any()), default=1.0)
    norm = SymLogNorm(SYMLOG_LINEAR, vmin=-vmax, vmax=vmax)
    ncol = min(2, len(shown))
    rows = -(-len(shown) // ncol)
    fig = figure(2.8 * rows + 1.4)
    axes = np.atleast_1d(fig.subplots(rows, ncol, sharex=True, sharey=True)).ravel()
    for ax in axes[len(shown):]:
        ax.axis('off')
    for ax in axes[max(0, len(shown) - ncol):len(shown)]:  # the lowest panel of each column carries the model names
        ax.xaxis.set_tick_params(labelbottom=True)
    for k, (ax, c) in enumerate(zip(axes, shown)):
        ax.pcolormesh(np.arange(len(names) + 1), np.arange(1, len(rules) + 2), np.ma.masked_invalid(M[c]), norm=norm, cmap=CMAP, edgecolors='face', linewidth=MESH_LW, antialiased=False)
        for b, n in enumerate(names):
            ok = c in s['models'][n]['evaluated']
            ax.text(b + 0.5, 0.5, f"{round(100 * s['models'][n]['accuracy'][c])}", ha='center', va='center', fontsize=FS_TINY, color=INK if ok else MID)
            for a in range(len(rules)):
                if np.isfinite(x := M[c][a, b]):
                    ax.text(b + 0.5, a + 1.5, _nats(x), ha='center', va='center', fontsize=FS_TINY, color=BACKGROUND if abs(norm(x) - 0.5) > 0.3 else INK)
        ax.axhline(1, color=INK, lw=LW_THIN)
        task, N = c.rsplit('_', 1)
        ax.set_ylim(len(rules) + 1, 0), ax.set_xlim(0, len(names)), ax.set_title(f'({ascii_lowercase[k]}) {task.replace("_", " ")}({N})')
        ax.set_xticks(np.arange(len(names)) + 0.5, [model_label(n) for n in names], rotation=90)
        ax.tick_params(length=0)
    axes[0].set_yticks(np.arange(len(rules) + 1) + 0.5, ['intact accuracy (%)', *(_wrap(METHOD_LABELS[r]) for r in rules)])
    fig.align_titles()
    save_figure(fig, out / 'tasks.pdf')


def sigma_zeta2_planes(s: dict, rules: list[str], lengths: list[str], threshold: float, out: Path) -> None:
    '''(a) Per rule, the share of the planes it keeps at the task fraction whose sigma_zeta^2 at the shortest length is below threshold, one point per model. (b, c) Per corpus, the increase of the loss of the norm rule over that of the position-dependent variance (log scale) against the share of the norm rule, one arrow per model from the shortest length (dot) to the longest (tip).'''
    names = list(s['models'])
    short, long = lengths[0], lengths[-1]
    below = rf'$\sigma_{{\zeta,f}}^2 < {Fraction(threshold)}$'
    fig = figure(4.1)
    ax = fig.subplot_mosaic([['a', 'b'], ['a', 'c']], sharex=False)
    a, axes = ax['a'], [ax['b'], ax['c']]
    axes[1].sharex(axes[0]), axes[1].sharey(axes[0])
    for k, r in enumerate(rules):
        for n in names:
            a.plot(s['models'][n]['share_below'][short][r], k, 'o', ms=MS, color=model_color(n), alpha=MARK)
    a.set_yticks(range(len(rules)), [_wrap(METHOD_LABELS[r]) for r in rules]), a.set_ylim(len(rules) - 0.5, -0.5), a.set_xlim(-0.03, 1)
    a.xaxis.set_major_formatter(plain), a.set_xlabel(f'kept planes with {below}'), a.set_title(f'(a) {short} tokens')
    for i, (ax, corpus) in enumerate(zip(axes, s['norm_to_variance'])):
        for n, r in s['norm_to_variance'][corpus]['ratio'].items():
            x0, x1 = (s['models'][n]['share_below'][T]['norm'] for T in (short, long))
            ax.plot(x0, r[short], 'o', ms=MS, color=model_color(n), mew=0)
            ax.update_datalim([(x1, r[long])])
            ax.annotate('', xy=(x1, r[long]), xytext=(x0, r[short]), arrowprops={'arrowstyle': '-|>', 'color': model_color(n), 'lw': LW, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': ARROW_SCALE})
        ax.set_yscale('log'), ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0))), ax.yaxis.set_major_formatter(plain), ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(plain), ax.set_title(f'({"bc"[i]}) {CORPORA[corpus]}'), ax.set_ylabel('increase, norm / ours')
    axes[0].tick_params(labelbottom=False), axes[1].set_xlabel(f'kept planes with {below}, norm')
    handles, ncol = _grid(_model_rows(names, ls='', marker='o', ms=MS))
    fig.legend(handles=handles, ncol=ncol, loc='outside lower center')
    fig.align_titles()
    save_figure(fig, out / 'sigma_zeta2_planes.pdf')


FRACTION_MARKERS = ('v', 's', 'o')  # one per fraction of the config, smallest first


def cost_loss(s: dict, key: str, fractions: list[str], rules: list[str], out: Path) -> None:
    '''Increase of the loss against the predicted cost (the variance score summed over the removed planes) of every rule and fraction, one panel per model, both axes logarithmic; marker by fraction, colour by rule; the Spearman correlation of the two in the upper left corner of each panel.'''
    names = list(s['models'])
    markers = dict(zip(fractions, FRACTION_MARKERS))
    fig = figure(4.6)
    axes = fig.subplots(2, 4).ravel()
    for i, (ax, n) in enumerate(zip(axes, names)):
        m = s['models'][n]
        for f, marker in markers.items():
            for r in rules:
                if r in m['removed_variance'].get(f, {}) and r in m['loss_increase'][key][f]:
                    ax.plot(m['removed_variance'][f][r], m['loss_increase'][key][f][r], marker, ms=MS, color=METHOD_COLORS[r], mfc=BACKGROUND if r in CALIBRATED else METHOD_COLORS[r], mew=LW_THIN)
        ax.set_xscale('log'), ax.set_yscale('log'), ax.set_title(f'({ascii_lowercase[i]}) {model_label(n)}')
        ax.text(0.04, 0.96, rf"$\rho_{{\mathrm{{S}}}} = {m['predicted_cost'][key]['variance']:.2f}$", transform=ax.transAxes, ha='left', va='top', fontsize=FS_SMALL)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1.0, 3.0))), axis.set_major_formatter(plain), axis.set_minor_formatter(NullFormatter())
    for ax in axes[4:7]:
        ax.set_xlabel('predicted cost')
    fig.supylabel('loss increase (nats per token)', fontsize=plt.rcParams['axes.labelsize'])
    axes[7].axis('off')
    axes[7].legend(handles=[Line2D([], [], ls='', marker=mk, ms=MS, color=MID, label=f'{Fraction(f).limit_denominator()} of the planes') for f, mk in markers.items()], loc='center')
    fig.legend(handles=[_rule_handle(r) for r in rules], ncol=2, loc='outside lower center')
    fig.align_titles()
    save_figure(fig, out / 'cost_loss.pdf')


def transport(s: dict, out: Path) -> None:
    '''Share of the planes the long calibration keeps at the task fraction that the score at the calibration length also keeps, untransported (hollow) and transported to the long length (filled), one column per model, one panel per long length.'''
    names = list(s['models'])
    lengths = list(s['models'][names[0]]['transport'])
    fig = figure(2.3)
    axes = fig.subplots(1, len(lengths), sharey=True)
    low = 1.0
    for i, (ax, T) in enumerate(zip(axes, lengths)):
        x = np.arange(len(names))
        a = [s['models'][n]['transport'][T]['common_calibration'] for n in names]
        b = [s['models'][n]['transport'][T]['common_transported'] for n in names]
        ax.vlines(x, a, b, color=GUIDE, lw=LW_HAIR)
        ax.plot(x, a, 'o', ms=MS, color=OURS, mfc=BACKGROUND, mew=LW_THIN, label='untransported')
        ax.plot(x, b, 'o', ms=MS, color=OURS, label='transported')
        ax.set_title(f'({"ab"[i]}) {T} tokens'), ax.set_xlim(-0.5, len(names) - 0.5)
        _model_ticks(ax, names)
        low = min(low, *a, *b)
    axes[0].set_ylim(min(0.5, np.floor(10 * low) / 10), 1.0)  # shared by the panels; 0.5 unless a point lies below
    axes[0].yaxis.set_major_formatter(plain)
    axes[0].set_ylabel('fraction in common')
    axes[0].legend(loc='lower left')
    fig.align_titles()
    save_figure(fig, out / 'transport.pdf')


def allocation(s: dict, out: Path) -> None:
    '''Predicted cost of the per_layer (a) and global (b) allocations of the same number of rotated planes, over that of the variance rule (the same fraction in each KV head), against the fraction, one line per model; the reference 1.'''
    names = list(s['models'])
    fractions = list(s['models'][names[0]]['allocation'])
    fig = figure(2.5, 0.85)
    axes = fig.subplots(1, 2, sharey=True)
    x = np.arange(len(fractions))
    for i, (ax, k, title) in enumerate(zip(axes, ('per_layer', 'global'), ('per layer', 'global'))):
        for n in names:
            ax.plot(x, [s['models'][n]['allocation'][f][k] for f in fractions], 'o-', ms=MS, lw=LW, color=model_color(n))
        ax.axhline(1, color=GUIDE, lw=LW_HAIR, ls='--')
        ax.set_title(f'({"ab"[i]}) {title}'), ax.set_ylim(0, 1.1), ax.set_xlim(-0.25, len(fractions) - 0.75)
        ax.set_xticks(x, [str(Fraction(f).limit_denominator()) for f in fractions])
    for ax in axes:
        ax.set_xlabel('fraction of planes with rotation')
    axes[0].set_ylabel('cost / variance rule'), axes[0].yaxis.set_major_formatter(plain)
    handles, ncol = _grid(_model_rows(names, marker='o', ms=MS, lw=LW))
    fig.legend(handles=handles, ncol=ncol, loc='outside lower center')
    fig.align_titles()
    save_figure(fig, out / 'allocation.pdf')


def _share(f: float) -> str:
    return {0.25: 'a quarter', 0.5: 'half'}.get(f, str(Fraction(f).limit_denominator()))


def nope(cfg: dict, s: dict, key: str, out: Path) -> None:
    '''Heads and layers without rotation: the increase of the loss (nats per token, log scale) when the rotation is removed from the KV heads at each head fraction, then from the layers at the layer fraction, chosen by each rule, one column of points per model; the random draws as a range.'''
    names = list(s['models'])
    fixed = lambda rules: [r for r in rules if not r.startswith('random')]
    draws = lambda rules: [r for r in rules if r.startswith('random')]
    panels = [*(('heads', str(f), cfg['head_rules'], f'{_share(f)} of the KV heads') for f in cfg['head_fractions']), ('layers', None, cfg['layer_rules'], f'{_share(cfg["layer_fraction"])} of the layers')]
    fig = figure(3.5)
    axes = fig.subplots(1, len(panels), sharey=True)
    seen = {}
    for i, (ax, (kind, fraction, rules, title)) in enumerate(zip(axes, panels)):
        present = s['models'][names[0]]['rotation'][kind]['loss_increase'][key]
        rules = [r for r in rules if r in (present[fraction] if fraction else present)]
        cols = [*fixed(rules), *(['random'] if draws(rules) else [])]
        w = 0.8 / len(cols)
        for j, r in enumerate(cols):
            x = np.arange(len(names)) + (j - (len(cols) - 1) / 2) * w
            for k, n in enumerate(names):
                d = s['models'][n]['rotation'][kind]['loss_increase'][key]
                d = d[fraction] if fraction else d
                if r == 'random':
                    ys = [d[q] for q in draws(rules)]
                    ax.plot([x[k]] * 2, [min(ys), max(ys)], color=METHOD_COLORS[r], lw=LW, solid_capstyle='butt')
                    ax.plot([x[k]] * len(ys), ys, 'o', ms=MS_SMALL, color=METHOD_COLORS[r], mew=0)
                    h = (Line2D([], [], ls='', marker='|', ms=2 * MS, mew=LW, color=METHOD_COLORS[r]), Line2D([], [], ls='', marker='o', ms=MS_SMALL, mew=0, color=METHOD_COLORS[r]))  # the range with its draws
                else:
                    h, = ax.plot(x[k], d[r], 'o', ms=MS, color=METHOD_COLORS[r], mew=0)
                seen.setdefault(r, h)
        for b in np.arange(len(names) - 1) + 0.5:
            ax.axvline(b, color=GUIDE, lw=LW_HAIR)
        ax.set_yscale('log'), ax.set_xlim(-0.5, len(names) - 0.5), ax.set_title(f'({ascii_lowercase[i]}) {title}')
        ax.yaxis.set_major_formatter(plain)
        _model_ticks(ax, names, FS_SMALL)  # three panels of seven models: the names at FS would touch
    axes[0].set_ylabel('loss increase (nats per token)')
    order = [r for r in dict.fromkeys([*fixed(cfg['head_rules']), *fixed(cfg['layer_rules']), *(['random'] if 'random' in seen else [])]) if r in seen]
    blank = Line2D([], [], ls='')
    pad = -len(order) % 3
    fig.legend([*(seen[r] for r in order), *[blank] * pad], [*(METHOD_LABELS[r] for r in order), *[''] * pad], ncol=3, loc='outside lower center')
    fig.align_titles()
    save_figure(fig, out / 'nope.pdf')


PAPER_RULES = {'norm': 'norms (MHA2MLA)', 'mkl': 'KL (MHA2MLA-VLM)', 'high': 'fastest (p-RoPE)', 'elitekv': 'EliteKV', 'variance': 'PSI (ours)'}  # the rules of the figures of the paper, the published ones first, with their names in it
PAPER_FRACTION = '0.125'  # the share of planes that rotate in paper_removal


def _paper_handles(rules: list[str]) -> list[Line2D]:
    return [Line2D([], [], ls='', marker='o', ms=MS, color=METHOD_COLORS[r], label=PAPER_RULES[r]) for r in rules]


def _paper_model_ticks(ax: plt.Axes, names: list[str]) -> None:
    '''One tick per model with its size in billions of parameters, and the family centered below its models.'''
    split = [model_label(n).rsplit('-', 1) for n in names]
    ax.set_xticks(np.arange(len(names)), [size.removesuffix('B') for _, size in split])
    families = [family.split('-')[0] for family, _ in split]
    for family in dict.fromkeys(families):
        at = [k for k, f in enumerate(families) if f == family]
        ax.annotate({'Llama': 'Llama 3'}.get(family, family), (np.mean(at), 0), xycoords=('data', 'axes fraction'), xytext=(0, -13), textcoords='offset points', ha='center', va='top')


def paper_prediction(s: dict, key: str, fractions: list[str], out: Path) -> None:
    '''For the paper: the increase of the loss against the predicted cost of the selections of PAPER_RULES at every fraction, in the seven models at once; the cost of each model is relative to that of removing every rotation (removed_variance over its total, from removed_share).'''
    fig = figure(1.55, 0.31)
    ax = fig.subplots()
    for m in s['models'].values():
        for f in fractions:
            total = m['removed_variance'][f]['variance'] / m['removed_share'][f]
            for r in PAPER_RULES:
                ax.plot(m['removed_variance'][f][r] / total, m['loss_increase'][key][f][r], 'vso'[fractions.index(f)], ms=MS_SMALL * 1.3, color=METHOD_COLORS[r], mew=0, alpha=MARK)
    ax.set_xscale('log'), ax.set_yscale('log')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain), axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('predicted cost (share of the total)'), ax.set_ylabel(r'$\Delta$ loss (nats per token)')
    ax.legend(handles=_paper_handles(list(PAPER_RULES)), labels=[l.split(' (')[0] if r != 'variance' else l for r, l in PAPER_RULES.items()], loc='upper left', handletextpad=0.0, labelspacing=0.15, borderaxespad=0.0)
    save_figure(fig, out / 'paper_prediction.pdf')


def paper_removal(cfg: dict, s: dict, key: str, fraction: str, out: Path) -> None:
    '''For the paper, across its two columns, one column of points per model: (a) the increase of the loss of PAPER_RULES and of the per_layer allocation at one fraction of the planes, (b) transport at the longest calibration, (c) the layer rules, with the random draws as a range.'''
    names, x = list(s['models']), np.arange(len(s['models']))
    fig = figure(2.2)
    a, b, c = fig.subplots(1, 3, width_ratios=[1.2, 0.95, 1.1])
    rules = [*PAPER_RULES, 'per_layer']
    for j, r in enumerate(rules):
        at = x + (j - (len(rules) - 1) / 2) * 0.8 / len(rules)
        a.plot(at, [s['models'][n]['loss_increase'][key][fraction][r] for n in names], 'D' if r == 'per_layer' else 'o', ms=MS, mew=0, color=METHOD_COLORS['variance' if r == 'per_layer' else r])
    length = list(s['models'][names[0]]['transport'])[-1]
    shares = {k: [s['models'][n]['transport'][length][k] for n in names] for k in ('common_calibration', 'common_transported')}
    b.vlines(x, *shares.values(), color=GUIDE, lw=LW_HAIR)
    b.plot(x, shares['common_calibration'], 'o', ms=MS, color=OURS, mfc=BACKGROUND, mew=LW_THIN), b.plot(x, shares['common_transported'], 'o', ms=MS, color=OURS, mew=0)
    layers = {n: s['models'][n]['rotation']['layers']['loss_increase'][key] for n in names}
    draws = [r for r in cfg['layer_rules'] if r.startswith('random')]
    shown = {'interleaved': 'one in four', 'first': 'first', 'last': 'last', 'variance': 'PSI (ours)'}
    for j, r in enumerate(['random', *shown]):
        at = x + (j - 2) * 0.16
        if r == 'random':
            c.vlines(at, [min(layers[n][d] for d in draws) for n in names], [max(layers[n][d] for d in draws) for n in names], color=METHOD_COLORS[r], lw=LW)
        else:
            c.plot(at, [layers[n][r] for n in names], 'o', ms=MS, mew=0, color=METHOD_COLORS[r])
    for ax, title in ((a, '(a) planes: an eighth keep rotating'), (b, '(b) length transfer'), (c, '(c) layers: a quarter stop rotating')):
        ax.set_title(title), ax.set_xlim(-0.5, len(names) - 0.5), _paper_model_ticks(ax, names)
        for edge in x[:-1] + 0.5:
            ax.axvline(edge, color=GUIDE, lw=LW_HAIR, zorder=0)
    for ax in (a, c):
        ax.set_yscale('log'), ax.yaxis.set_major_formatter(plain), ax.yaxis.set_minor_formatter(NullFormatter())
    a.set_yticks([0.2, 0.5, 1, 2, 5])
    a.set_ylabel(r'$\Delta$ loss (nats per token)'), b.set_ylabel('planes in common'), b.set_ylim(0.5, 1), b.yaxis.set_major_formatter(plain)
    below = {'loc': 'upper center', 'bbox_to_anchor': (0.5, -0.24), 'handletextpad': 0.1, 'columnspacing': 0.7, 'labelspacing': 0.2}
    a.legend(handles=[*_paper_handles(list(PAPER_RULES)), Line2D([], [], ls='', marker='D', ms=MS, mew=0, color=OURS, label='PSI, per layer (ours)')], ncols=2, **below)
    b.legend(handles=[Line2D([], [], ls='', marker='o', ms=MS, color=OURS, mfc=BACKGROUND, mew=LW_THIN, label='1024-token score'), Line2D([], [], ls='', marker='o', ms=MS, color=OURS, mew=0, label='transferred')], ncols=1, **below)
    c.legend(handles=[*(Line2D([], [], ls='', marker='o', ms=MS, mew=0, color=METHOD_COLORS[r], label=l) for r, l in shown.items()), Line2D([], [], color=METHOD_COLORS['random'], lw=LW, label='random')], ncols=2, **(below | {'handlelength': 1, 'handletextpad': 0.4}))
    save_figure(fig, out / 'paper_removal.pdf')


def draw(cfg: dict, s: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    f, fraction, fractions = cfg['figures'], str(cfg['fraction']), [str(x) for x in cfg['fractions']]
    first = next(iter(s['models'].values()))
    f = {**f, 'rules': [r for r in f['rules'] if r in first['loss_increase'][f['keys'][0]][fraction]]}  # rules missing from an older summary are left out
    models(s, f['keys'], fraction, f['rules'], out)
    tasks(cfg, s, f['rules'], out)
    sigma_zeta2_planes(s, cfg['norm_slow']['rules'], [str(t) for t in cfg['text_tokens']], cfg['norm_slow']['threshold'], out)
    transport(s, out)
    cost_loss(s, f['keys'][0], fractions, f['rules'], out)
    with paper_text():
        paper_prediction(s, f['keys'][0], fractions, out)
        paper_removal(cfg, s, f['keys'][0], PAPER_FRACTION, out)
    allocation(s, out)
    nope(cfg, s, f['keys'][0], out)
