'''Figures of 01_measure, drawn from results/summary.json only, in the order the document uses them: the behavior of the heads (simplex, Urrutia et al., stability), single planes (phase moments, bounds, behavior, budget), and from planes to heads (phase covariance and aggregation, long contexts).'''
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from src.analysis import phases
from src.utils.plots import BACKGROUND, CLOUD, CORR_CMAP, FILL, FS_SMALL, FS_TINY, GUIDE, INK, LIGHT, LW, LW_BOLD, LW_HAIR, LW_THIN, MARK, MESH_LW, MID, MS, MS_SMALL, NEUTRAL, OURS, PART_COLORS, SCATTER_SMALL, SEQ_CMAP, SOFT, TINT, ZONE_COLORS, case_label, figure, model_color, model_label, ordered, paper_text, plain, save_figure

VERTICES = np.array([[1.0, 0.0], [0.0, 0.0], [0.5, np.sqrt(3) / 2]])  # the corners of the simplex of b_h, in its order: positional, symbolic, interaction
PARTS = ('positional', 'symbolic', 'interaction')  # the rows of the plane summaries, in the order of b_h
DRAWN = ('symbolic', 'positional', 'interaction')  # the order in which the parts are drawn over one another
STRUT = r'$\phantom{^{f}_{j}}$'  # appended to the labels of a legend with several columns, so that all its rows have the same height


def _depth(shape: tuple[int, ...]) -> np.ndarray:
    return np.broadcast_to(np.linspace(0, 1, shape[0])[:, None], shape)


def curves(theta: np.ndarray, n: int) -> dict[str, np.ndarray]:
    '''`prop:phase-moments` on n positions: |zeta~| = |delta_n(theta)|, sigma_zeta^2 = 1 - delta_n(theta)^2 and |gamma_zeta| = |delta_n(2 theta) - delta_n(theta)^2|.'''
    return {'center': phases.center(theta, n), 'variance': phases.variance(theta, n), 'pseudo': phases.pseudo(theta, n)}


def zones(ax: plt.Axes, slow: tuple[float, float], fast: tuple[float, float]) -> None:
    '''Shades the slow and fast ranges of the x axis with the pale zone colours.'''
    ax.axvspan(*slow, color=ZONE_COLORS['slow'], lw=0, zorder=0)
    ax.axvspan(*fast, color=ZONE_COLORS['fast'], lw=0, zorder=0)


def zone_handles() -> list:
    return [plt.Rectangle((0, 0), 1, 1, color=ZONE_COLORS['slow'], lw=0), plt.Rectangle((0, 0), 1, 1, color=ZONE_COLORS['fast'], lw=0)]


def zone_labels(sf: tuple[float, float]) -> list[str]:
    return [rf'slow planes, $\sigma_{{\zeta,f}}^2 < {sf[0]:g}$', rf'fast planes, $\sigma_{{\zeta,f}}^2 > {sf[1]:g}$']


def turns_label(t: float) -> str:
    return f'{t:.0f}' if t >= 10 else f'{t:.2g}'


def crossings(x: np.ndarray, sz: np.ndarray, sf: tuple[float, float]) -> tuple[float, float]:
    '''The first x, increasing with the frequency, where sigma_zeta^2 crosses the slow and the fast thresholds sf.'''
    return x[np.argmax(sz > sf[0])], x[np.argmax(sz > sf[1])]


def _density(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    '''Gaussian kernel density of x on grid (Silverman bandwidth), normalized to a peak of one.'''
    bw = 0.9 * min(x.std(), np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.34) * x.size ** -0.2
    d = np.zeros_like(grid)
    for chunk in np.array_split(x, max(1, x.size // 4000)):
        d += np.exp(-0.5 * ((grid[:, None] - chunk[None, :]) / bw) ** 2).sum(1)
    return d / d.max()


class _Cell(Patch):
    '''Legend handle drawn by _CellHandler.'''


class _CellHandler(HandlerBase):
    '''Legend key of a mosaic cell: the pale area (the bound) with its lower half solid (the measured variance).'''

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x, y = -xdescent, -ydescent
        return [plt.Rectangle((x, y), width, height, fc=(*to_rgb(NEUTRAL), TINT), lw=0, transform=trans), plt.Rectangle((x, y), width, height / 2, fc=NEUTRAL, lw=0, transform=trans)]


def phase_moments_real(e: dict, models: list[str], sf: tuple[float, float], out: Path) -> None:
    '''`prop:phase-moments` at two context lengths of the measurements: one row per context, labelled on the left (figures.phase_cases, with T - 1 the mean over models) and one column per statement, against theta_f from below the slowest frequency of the models up to pi (log axis): the closed forms |zeta~^f|, sigma_zeta,f^2 and |gamma_zeta^f| at that T - 1, one turn, v_{T-1}(theta_f) = 1 (dashed), and the slow and fast zones (thresholds sf on sigma_zeta^2).'''
    cases = list(e['zones'][models[0]])
    fig = figure(3.6)
    axs = fig.subplots(len(cases), 3, sharex=True, sharey=True)
    lo = min(e['theta'][m].min() for m in models)
    grid = np.union1d(np.logspace(np.log10(lo / 3), np.log10(np.pi), 1500, endpoint=False), np.pi - np.logspace(-1, -6, 500))  # dense near pi, where delta_n(2 theta_f) peaks again
    for r, c in enumerate(cases):
        n, relation = e['zone_context'][c]['positions'], '=' if e['zone_context'][c]['same'] else r'\approx'
        cv = curves(grid, n)
        slow, fast = crossings(grid, cv['variance'], sf)
        for col, (key, title) in enumerate((('center', r'$|\tilde\zeta^f|$'), ('variance', r'$\sigma_{\zeta,f}^2$'), ('pseudo', r'$|\gamma_\zeta^f|$'))):
            ax = axs[r, col]
            zones(ax, (grid[0], slow), (fast, np.pi))
            ax.semilogx(grid, cv[key], color=INK, lw=LW, zorder=2)
            ax.axvline(2 * np.pi / n, color=GUIDE, lw=LW_THIN, ls='--', zorder=1)
            if r == 0:
                ax.set_title(title)
            if r == len(cases) - 1:
                ax.set_xlabel(r'$\theta_f$')
        axs[r, 0].set_ylabel(f'{case_label(c)}\n$T - 1 {relation} {n}$')
    axs[0, 0].set_xlim(grid[0], np.pi), axs[0, 0].set_ylim(-0.03, 1.08)
    axs[0, 0].set_xticks([1e-6, 1e-4, 1e-2, np.pi], ['$10^{-6}$', '$10^{-4}$', '$10^{-2}$', r'$\pi$']), axs[0, 0].xaxis.set_minor_formatter(plt.NullFormatter()), axs[0, 0].set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
    handles = [Line2D([], [], color=GUIDE, lw=LW_THIN, ls='--')] + zone_handles()
    labels = [r'one turn, $v_{T-1}(\theta_f) = 1$', *zone_labels(sf)]
    fig.legend(handles, labels, loc='outside lower center', ncols=3, handlelength=1.2)
    save_figure(fig, out / 'phase_moments_real.pdf')


def _mosaics(sub, b: dict) -> list:
    '''The three mosaics of plane_bounds_real in one row of sub, with the legend of the parts and of a cell below them; returns the axes.'''
    kinds = ('slow plane', 'transition plane', 'fast plane')
    gs = sub.add_gridspec(2, len(b['planes']), height_ratios=[1, 0.01])
    axs = [sub.add_subplot(gs[0, i]) for i in range(len(b['planes']))]
    key = sub.add_subplot(gs[1, :])
    key.axis('off')
    cells = []
    for i, ax in enumerate(axs):
        sz, wt2 = b['sigma_zeta2'][i], b['w2_share'][i]
        sw2 = 1 - wt2
        ax.add_patch(plt.Rectangle((0, 0), wt2, 1 - sz, fc=LIGHT, ec=BACKGROUND, lw=LW))
        for x, y, w, h, part, k in ((wt2, 0, sw2, 1 - sz, 'symbolic', 's'), (0, 1 - sz, wt2, sz, 'positional', 'p'), (wt2, 1 - sz, sw2, sz, 'interaction', 'e')):
            color, r = PART_COLORS[part], b[f'ratio_{k}'][i]
            ax.add_patch(plt.Rectangle((x, y), w, h, fc=(*to_rgb(color), TINT), ec=BACKGROUND, lw=LW))
            ax.add_patch(plt.Rectangle((x, y + h * (1 - r)), w, h * r, fc=color, ec='none', lw=0))
            ax.add_patch(plt.Rectangle((x, y), w, h, fc='none', ec=BACKGROUND, lw=LW))
            cells.append((ax, x, y, w, h, r, color))
        ax.set_xlim(0, 1), ax.set_ylim(1, 0), ax.set_aspect('equal')
        ax.set_xticks([wt2 / 2, wt2 + sw2 / 2], [r'$|\tilde w^f|^2$', r'$\sigma_{w,f}^2$'])
        ax.set_yticks([(1 - sz) / 2, 1 - sz / 2], [r'$|\tilde\zeta^f|^2$', r'$\sigma_{\zeta,f}^2$'])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f'({"abc"[i]}) {kinds[i]}, ' + rf'$\sigma_{{\zeta,f}}^2 = {sz:.2f}$')
    parts = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (LIGHT, PART_COLORS['positional'], PART_COLORS['symbolic'], PART_COLORS['interaction'])]
    labels = [r'constant $\mu$', r'positional $p_j$', r'symbolic $s_i$', r'interaction $\epsilon_{ij}$', 'bound (cell), measured variance (solid)']
    key.legend([*parts, _Cell()], labels, ncols=3, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.5, handler_map={_Cell: _CellHandler()})
    sub.figure.canvas.draw()
    side = axs[0].get_window_extent().width / sub.figure.dpi
    long, short = 0.24, 0.14  # the sides of a ratio printed at FS_TINY, in inches, with a margin
    outside: dict = {}
    for ax, x, y, w, h, r, color in cells:
        across, up = w * side, h * r * side
        if across >= long and up >= short:
            ax.text(x + w / 2, y + h - h * r / 2, f'{r:.2f}', ha='center', va='center', fontsize=FS_TINY, color=BACKGROUND)
        elif across >= short and up >= long:
            ax.text(x + w / 2, y + h - h * r / 2, f'{r:.2f}', ha='center', va='center', rotation=90, fontsize=FS_TINY, color=BACKGROUND)
        else:
            outside.setdefault(ax, []).append((y + h / 2, x, r, color))
    for ax, rows in outside.items():
        rows.sort(key=lambda row: row[:2])
        ys = [rows[0][0]]
        for y, *_ in rows[1:]:
            ys.append(max(y, ys[-1] + short / side))
        shift = np.mean([row[0] for row in rows]) - np.mean(ys)
        for yt, (_, _, r, color) in zip(ys, rows):
            ax.text(1.03, yt + shift, f'{r:.2f}', ha='left', va='center', fontsize=FS_TINY, color=color, clip_on=False)
    return axs


def _theta_axis(fr: dict, sf: tuple[float, float]) -> tuple[np.ndarray, dict, float, float]:
    '''The x axis of the frequency panels on the plane case (every prompt has T - 1 positions): a dense grid of theta_f (from 10^-4.5 to 10^2.5 turns), the closed forms of `prop:phase-moments` on it and the theta_f where sigma_zeta^2 crosses the thresholds sf.'''
    n = int(round(fr['length_mean'])) - 2
    grid = np.logspace(-4.5, 2.5, 800) * 2 * np.pi / n
    cv = curves(grid, n)
    slow, fast = crossings(grid, cv['variance'], sf)
    return grid, cv, slow, fast


def _frequency_panel(ax: plt.Axes, grid: np.ndarray, slow: float, fast: float, title: str, ylabel: str, ticks: tuple[int, ...] = (-6, -4, -2, 0), shade: bool = True) -> None:
    if shade:
        zones(ax, (grid[0], slow), (fast, grid[-1]))
    ax.set_xscale('log'), ax.set_xlim(grid[0], grid[-1]), ax.set_ylim(0, 1)
    ax.set_xticks([10.0 ** t for t in ticks], [f'$10^{{{t}}}$' if t else '$1$' for t in ticks]), ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel(r'frequency $\theta_f$'), ax.set_ylabel(ylabel), ax.set_title(title)


def _quartiles(ax: plt.Axes, x: np.ndarray, pool: dict, key: str, row: int | None, color: str) -> None:
    '''The interquartile band and the median (bold) of pool[key_q*] (one row of it when row is not None) against x.'''
    q = {l: pool[f'{key}_q{l}'] if row is None else pool[f'{key}_q{l}'][row] for l in (25, 50, 75)}
    ax.fill_between(x, q[25], q[75], color=color, alpha=TINT, lw=0, zorder=1)
    ax.plot(x, q[50], color=color, lw=LW_BOLD, zorder=3)


def _frequency_legend(key: plt.Axes, extra: list[tuple], ncols: int, sf: tuple[float, float]) -> None:
    '''The legend shared by the frequency panels, below them (filled column by column): extra entries, then the median and interquartile range over (h, f) and the zones.'''
    entries = [*extra, (Line2D([], [], color=NEUTRAL, lw=LW_BOLD), r'median over $(h, f)$'), (Patch(color=NEUTRAL, alpha=TINT, lw=0), 'interquartile range'), *zip(zone_handles(), zone_labels(sf))]
    key.legend([h for h, _ in entries], [l + STRUT for _, l in entries], ncols=ncols, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)


def plane_bounds_real(e: dict, models: list[str], sf: tuple[float, float], out: Path) -> None:
    '''`cor:plane-bounds` on the plane case. Top, on three measured planes of the main model (head means over non-sink heads), the closest to sigma_zeta^2 = figures.bound_planes (slow, transition and fast): a mosaic with columns |w~^f|^2 and sigma_w,f^2 and rows |zeta~^f|^2 and sigma_zeta,f^2, all over the budget E_i |w_i^f|^2, so that each cell's area is the bound of one component (the constant's, of mu^2, in grey); inside each tinted cell, the measured variance of that component as a solid area from the bottom and, printed, its ratio to the bound (beside the square, in the colour of its part and stacked without overlap, when the cell is too small for it). Bottom, against theta_f, over the non-sink (head, plane) pairs of the models pooled in bins of turns: (d) each part's variance over the budget, interquartile range (band), median (bold) and the median over heads of each model (thin); (e) each part's variance over its bound, interquartile range and median, with the interval (1 -+ |gamma_zeta^f| / sigma_zeta,f^2) / 2 of item 2 for the positional and interaction parts, from `prop:phase-moments` at the mean length (two dashed lines; the symbolic interval needs |gamma_w^f|, which the raw results do not hold).'''
    fr = e['fractions']
    pool = fr['pooled']
    grid, cv, slow, fast = _theta_axis(fr, sf)
    x = pool['theta']
    fig = figure(5.7)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    _mosaics(top, e['bounds'])
    gs = bottom.add_gridspec(2, 2, height_ratios=[1, 0.01])
    d, r = bottom.add_subplot(gs[0, 0]), bottom.add_subplot(gs[0, 1])
    key = bottom.add_subplot(gs[1, :])
    key.axis('off')
    half = np.clip(cv['pseudo'] / np.maximum(cv['variance'], 1e-12), 0, 1) / 2
    for sign in (-1, 1):
        r.plot(grid, 0.5 + sign * half, color=INK, lw=LW_THIN, ls='--', zorder=4)
    for part in DRAWN:
        k, color = PARTS.index(part), PART_COLORS[part]
        for m in models:
            dm = fr['models'][m]
            d.plot(dm['theta'], dm['var_q50'][k], color=color, lw=LW_HAIR, alpha=CLOUD, zorder=2)
        _quartiles(d, x, pool, 'var', k, color)
        _quartiles(r, x, pool, 'ratio', k, color)
    _frequency_panel(d, grid, slow, fast, '(d) variances over the budget', 'variance / budget')
    _frequency_panel(r, grid, slow, fast, '(e) variances over their bounds', 'variance / bound')
    _frequency_legend(key, [(Line2D([], [], color=NEUTRAL, lw=LW_HAIR), 'median of each model, (d)'), (Line2D([], [], color=INK, lw=LW_THIN, ls='--'), r'$\frac{1}{2}(1 \pm |\gamma_\zeta^f| / \sigma_{\zeta,f}^2)$, (e)')], 3, sf)
    bottom.align_titles()
    top.align_titles()
    save_figure(fig, out / 'plane_bounds_real.pdf')


def _composition(ax: plt.Axes, fr: dict, models: list[str], slow: float, fast: float) -> None:
    '''b_h^f against theta_f as three stacked areas (positional from the bottom, interaction, symbolic from the top), from the pooled medians per bin of each coordinate renormalized to sum 1, the symbolic part named in the middle of the slow zone and the others in the middle of the fast zone; the same boundaries per model, the medians over its heads per plane (thin), and the boundaries of the slow and fast zones (dotted).'''
    pool = fr['pooled']
    b = pool['fraction_q50'] / pool['fraction_q50'].sum(0)
    x = pool['theta']
    if not x.size:
        return
    p, e = b[PARTS.index('positional')], b[PARTS.index('interaction')]
    layers = (('positional', 0 * p, p), ('interaction', p, p + e), ('symbolic', p + e, 1 + 0 * p))
    middle = {'symbolic': np.sqrt(x[0] * slow), 'positional': np.sqrt(fast * x[-1]), 'interaction': np.sqrt(fast * x[-1])}
    for part, lo, hi in layers:
        ax.fill_between(x, lo, hi, color=PART_COLORS[part], alpha=FILL, lw=0, zorder=1)
        k = np.argmin(abs(np.log(x / middle[part])))
        ax.text(x[k], (lo[k] + hi[k]) / 2, part, ha='center', va='center', fontsize=FS_SMALL, color=INK, zorder=4)
    for m in models:
        dm = fr['models'][m]
        bm = dm['fraction_q50'] / dm['fraction_q50'].sum(0)
        pm, em = bm[PARTS.index('positional')], bm[PARTS.index('interaction')]
        for y in (pm, pm + em):
            ax.plot(dm['theta'], y, color=NEUTRAL, lw=LW_HAIR, alpha=CLOUD, zorder=2)
    for t in (slow, fast):
        ax.axvline(t, color=INK, lw=LW_THIN, ls=':', zorder=3)


def plane_behavior(e: dict, models: list[str], sf: tuple[float, float], out: Path) -> None:
    '''`prop:behavior-bounds` on the plane case, over the non-sink (head, plane) pairs of the models pooled in bins of turns (planes.fractions), three panels against theta_f. (a) The distances d(A^f, S)^2, d(A^f, P)^2 and d(A^f, P + S)^2 over the budget E_i |w_i^f|^2 (positional, symbolic and interaction colours): interquartile range (band) and median (bold), with the medians of the ends of their intervals of item 1 (thin dashed; the ends that need |gamma_w^f| take its largest value sigma_w,f^2, so the lower end of d(A^f, P)^2 is 0 and is not drawn). (b) The plane positional ratio P_h^f: interquartile range and median, the median of the lower end of its interval of item 2 (thin dashed; with |gamma_w^f| = sigma_w,f^2 the upper end is 1) and of its central approximation sigma_zeta^2 / (sigma_zeta^2 + sigma_w^2 / E_i |w_i^f|^2) (dotted). (c) The behavior b_h^f as stacked areas (_composition): per bin the median of each coordinate over the pooled pairs, renormalized to sum 1; per model the same over its heads per plane.'''
    fr = e['fractions']
    pool = fr['pooled']
    grid, _, slow, fast = _theta_axis(fr, sf)
    x = pool['theta']
    fig = figure(3.4)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.01])
    a, b, c = (fig.add_subplot(gs[0, k]) for k in range(3))
    key = fig.add_subplot(gs[1, :])
    key.axis('off')
    dists = ((1, 'positional', r'$d(A^f, \mathcal{S})^2$'), (0, 'symbolic', r'$d(A^f, \mathcal{P})^2$'), (2, 'interaction', r'$d(A^f, \mathcal{P} + \mathcal{S})^2$'))
    for row, part, _ in dists:
        color = PART_COLORS[part]
        _quartiles(a, x, pool, 'dist', row, color)
        for end in ('lo', 'hi'):
            if not (row == 0 and end == 'lo'):
                a.plot(x, pool[f'dist_{end}_q50'][row], color=color, lw=LW_THIN, ls='--', zorder=4)
    _quartiles(b, x, pool, 'ph', None, OURS)
    b.plot(x, pool['ph_lo_q50'], color=OURS, lw=LW_THIN, ls='--', zorder=4)
    b.plot(x, pool['ph_approx_q50'], color=INK, lw=LW, ls=':', zorder=5)
    _frequency_panel(a, grid, slow, fast, '(a) distances', 'distance / budget')
    _frequency_panel(b, grid, slow, fast, '(b) positional ratio', r'$P_h^f$')
    _frequency_panel(c, grid, slow, fast, r'(c) behavior $b_h^f$', 'share of the variance', shade=False)
    _composition(c, fr, models, slow, fast)
    extra = [(Line2D([], [], color=PART_COLORS[part], lw=LW_BOLD), lab) for _, part, lab in dists] + [(Line2D([], [], color=NEUTRAL, lw=LW_THIN, ls='--'), 'interval endpoints'), (Line2D([], [], color=OURS, lw=LW_BOLD), r'$P_h^f$'), (Line2D([], [], color=INK, lw=LW, ls=':'), r'approximation of $P_h^f$'), (Line2D([], [], color=NEUTRAL, lw=LW_HAIR), 'median of each model, (c)')]
    _frequency_legend(key, extra, 3, sf)
    fig.align_titles()
    save_figure(fig, out / 'plane_behavior.pdf')


def budget_bars(ax: plt.Axes, e: dict, title: str) -> tuple[list, list]:
    '''`cor:context-length` in a short and a long context on measured planes of one model (head means over non-sink heads) on figures.budget_task: per plane, from slow to fast, the budget E_i |w_i^f|^2 split into positional, symbolic, interaction and the rest (squared mean and what the real part loses) at the shortest and longest length, with the interval (sigma_zeta^2 -+ |gamma_zeta^f|) / 2 of the corollary under each bar and Phi^f printed; returns the legend handles and labels.'''
    b = e['budget']
    lengths = [str(L) for L in b['lengths']]
    planes = b['planes']
    bar, gap = 0.34, 0.5
    colors = (PART_COLORS['positional'], PART_COLORS['interaction'], PART_COLORS['symbolic'], LIGHT)
    yticks, ylabels, centers = [], [], []
    for k, f in enumerate(planes):
        for i, L in enumerate(lengths):
            d = b['by_length'][L]
            y = k * (2 * bar + gap + 0.2) + i * (bar + 0.2)
            left = 0.0
            for share, color in zip((d['share_p'][k], d['share_e'][k], d['share_s'][k], d['share_rest'][k]), colors):
                ax.barh(y, share, left=left, height=bar, color=color, lw=0)
                left += share
            lo, hi = d['lo'][k], d['hi'][k]
            yb = y + bar / 2 + 0.07
            ax.plot([lo, hi], [yb, yb], color=INK, lw=LW, solid_capstyle='butt')
            for x in (lo, hi):
                ax.plot([x, x], [yb - 0.05, yb + 0.05], color=INK, lw=LW_THIN)
            ax.text(1.03, y, f'{d["phi"][k]:.3f}', ha='left', va='center', fontsize=FS_TINY)
            yticks.append(y)
            ylabels.append(f'{int(L) // 1000}k: {turns_label(d["turns"][k])} turns')
        centers.append((k * (2 * bar + gap + 0.2) + (bar + 0.2) / 2, f'$f = {f + 1}$'))
    ax.set_yticks(yticks, ylabels, fontsize=FS_SMALL)
    ax.tick_params(axis='y', length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1), ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.axvline(0.5, color=GUIDE, lw=LW_HAIR, ls=':', zorder=0)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.set_xlabel(r'fraction of the budget $\mathbb{E}_i |w_i^f|^2$')
    ax.set_ylim(yticks[-1] + bar, -0.95)
    ax.text(1.03, -0.6, r'$\Phi^f$', ha='left', va='center')
    ax.set_title(title)
    fig = ax.figure
    fig.canvas.draw()
    widest = max(ax.get_yticklabels(), key=lambda t: t.get_window_extent().width)
    for y, name in centers:
        ax.annotate(name, xy=(0, y), xycoords=(widest, 'data'), xytext=(-6, 0), textcoords='offset points', ha='right', va='center')
    box = lambda c: plt.Rectangle((0, 0), 1, 1, fc=c)
    return [box(colors[0]), box(colors[2]), box(colors[1]), box(colors[3]), Line2D([], [], color=INK, lw=LW)], [r'positional $p_j^f$', r'symbolic $s_i^f$', r'interaction $\epsilon_{ij}^f$', 'rest: constant and real part', r'interval $\frac{1}{2}(\sigma_{\zeta,f}^2 \pm |\gamma_\zeta^f|)$']


def _decades(x: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    '''The limits of a log axis: [lo, hi] widened to the decades that hold every positive value of x.'''
    x = x[x > 0]
    return min(lo, 10.0 ** np.floor(np.log10(x.min()))), max(hi, 10.0 ** np.ceil(np.log10(x.max())))


def _budget_turns(c: plt.Axes, s: dict, models: list[str], n: int, long: list[int]) -> float:
    '''Phi^f(D) of every plane of every model on every case of the lengths long against the turns of the plane over the context, with the interval of `cor:context-length` (shaded), its short-context bound (pi^2 / 3) v^2 (dashed) and the limit 1/2 (dotted); n is the context length of the interval. The turns axis spans at least 10^-3 to 10^3 and every plane, the Phi axis 0 to 1. Returns the largest value drawn (of Phi^f and of the interval).'''
    planes = [(m, s['cases'][m][k]['plane']) for m in models for k in s['cases'][m] if s['tasks'][k]['n'] in long]
    lo, hi = _decades(np.concatenate([np.asarray(pl['turns'], float) for _, pl in planes]), 1e-3, 1e3)
    turns = np.logspace(np.log10(lo), np.log10(hi), 600)
    sz, ps = phases.variance(2 * np.pi * turns / n, n), phases.pseudo(2 * np.pi * turns / n, n)
    short = (2 * np.pi * turns) ** 2 / 12
    c.fill_between(turns, (sz - ps) / 2, (sz + ps) / 2, color=LIGHT, lw=0, zorder=0)
    c.plot(turns[short < 0.6], short[short < 0.6], color=GUIDE, lw=LW_THIN, ls='--', zorder=1)
    c.axhline(0.5, color=GUIDE, lw=LW_THIN, ls=':', zorder=1)
    c.set_xscale('log'), c.set_xlim(lo, hi), c.set_ylim(-0.02, 1.0), c.yaxis.set_major_formatter(plain)
    ticks = [t for t in range(int(np.log10(lo)), int(np.log10(hi)) + 1) if t % 2 == 0]
    c.set_xticks([10.0 ** t for t in ticks], [f'$10^{{{t}}}$' if t else '$1$' for t in ticks]), c.xaxis.set_minor_formatter(plt.NullFormatter())
    c.set_ylabel(r'$\Phi^f$')
    c.set_xlabel(r'turns $v_{T-1}(\theta_f)$')
    for m, pl in planes:
        c.plot(pl['turns'], pl['phi'], 'o', ms=MS_SMALL, mew=0, color=model_color(m), alpha=CLOUD, zorder=3)
    return max(float(np.max((sz + ps) / 2)), *(float(np.max(pl['phi'])) for _, pl in planes))


def _budget_handles(models: list[str]) -> tuple[list, list, list]:
    '''The legend entries of _budget_turns: one marker per model, and the interval, the bound and the limit.'''
    handles = [Line2D([], [], ls='', marker='o', ms=MS, mew=0, color=model_color(m)) for m in models]
    guides = [plt.Rectangle((0, 0), 1, 1, fc=LIGHT, lw=0), Line2D([], [], color=GUIDE, lw=LW_THIN, ls='--'), Line2D([], [], color=GUIDE, lw=LW_THIN, ls=':')]
    return handles, guides, ['interval of the corollary', 'short-context bound', r'limit $\frac{1}{2}$']


def paper_planes(s: dict, models: list[str], sf: tuple[float, float], long: list[int], out: Path) -> None:
    '''For the paper, across its two columns: (a) panel (c) of plane_behavior and (b) panel (b) of budget_share, with one legend.'''
    fr = s['planes']['fractions']
    grid, _, slow, fast = _theta_axis(fr, sf)
    fig = figure(1.75)
    a, b = fig.subplots(1, 2, width_ratios=[1, 1.15])
    _frequency_panel(a, grid, slow, fast, '(a) what each plane carries', 'share of the variance', shade=False)
    _composition(a, fr, models, slow, fast)
    _budget_turns(b, s, models, s['planes']['budget']['lengths'][0], long)
    if len(fr['pooled']['theta']):
        a.set_xlim(fr['pooled']['theta'][0], fr['pooled']['theta'][-1])  # the areas reach both edges
    b.set_title('(b) budget that depends on the position')
    b.set_ylim(0, 1)
    a.tick_params(which='minor', length=0)
    handles, guides, glabels = _budget_handles(models)
    fig.legend([*guides, *handles], ['predicted interval', *glabels[1:], *(model_label(m) for m in models)], loc='outside right center', handletextpad=0.3, labelspacing=0.3)
    save_figure(fig, out / 'paper_planes.pdf')


def paper_simplex(s: dict, model: str, names: list[str], out: Path) -> None:
    '''For the paper: the panels of simplex for the inputs names, in one row.'''
    fig = figure(1.6, 0.39)
    for ax, c in zip(fig.subplots(1, len(names)), names):
        h = s['cases'][model][c]
        b, keep = np.asarray(h['heads']['behavior'], float), np.asarray(h['non_sink'], bool)
        xy = b[keep] @ VERTICES
        points = ax.scatter(xy[:, 0], xy[:, 1], c=_depth(keep.shape)[keep], cmap=SEQ_CMAP, vmin=0, vmax=1, s=SCATTER_SMALL, lw=0)
        ax.plot(*np.vstack([VERTICES, VERTICES[:1]]).T, color=INK, lw=LW_THIN)
        for v, name, dy in zip(VERTICES, PARTS, (-0.05, -0.05, 0.03)):
            ax.text(v[0], v[1] + dy, name, ha='center', va='top' if dy < 0 else 'bottom')
        ax.set_xlim(-0.22, 1.22), ax.set_ylim(-0.2, 1.0), ax.set_aspect('equal'), ax.axis('off')
        ax.set_title(case_label(c))
    bar = fig.colorbar(points, ax=fig.axes, orientation='horizontal', aspect=30, shrink=0.6, pad=0.02, format=FuncFormatter(plain), ticks=[0, 0.5, 1])
    bar.set_label('relative depth of the layer'), bar.solids.set_edgecolor('face')
    save_figure(fig, out / 'paper_simplex.pdf')


def budget_share(s: dict, models: list[str], long: list[int], out: Path) -> None:
    '''`cor:context-length` on measured planes. (a) The budget of six planes of one model split into its components on figures.budget_task at two lengths (budget_bars). (b) The share Phi^f of E_i |w_i^f|^2 that is position-dependent variance (axis up to the largest value drawn, rounded up to a tenth, plus 0.05), (Var(p^f) + Var(eps^f)) / (|w~^f|^2 + sigma_w^2), averaged over prompts and non-sink heads, of every model on every case of the long lengths, against the turns of the plane over the context, (T - 1) theta_f / 2 pi; the interval (sigma_zeta^2 -+ |gamma_zeta^f|) / 2 of the corollary at T - 1 = the shortest long N (shaded), its short-context bound ((T - 1) theta_f)^2 / 12 (dashed) and the long-context limit 1/2 (dotted).'''
    fig = figure(3.7)
    bars, c = fig.subplots(1, 2, width_ratios=[0.78, 1])
    e = s['planes']
    below = {'loc': 'upper center', 'bbox_to_anchor': (0.5, -0.2), 'handlelength': 1.4, 'columnspacing': 1.2}
    if 'budget' in e:
        handles, labels = budget_bars(bars, e, f'(a) {model_label(e["budget"]["model"])}, {e["budget"]["task"].replace("_", " ")}')
        bars.legend(handles, [l + STRUT for l in labels], ncols=2, **below)
    top = _budget_turns(c, s, models, e['budget']['lengths'][0], long)
    c.set_ylim(-0.02, np.ceil(10 * top) / 10 + 0.05), c.set_yticks([0, 0.25, 0.5])
    c.set_title('(b) every model and task')
    handles, guides, glabels = _budget_handles(models)
    c.add_artist(c.legend(guides, [l + STRUT for l in glabels], ncols=1, **below))
    c.legend(handles, [model_label(m) for m in models], fontsize=FS_SMALL, loc='lower right', handlelength=0.6, handletextpad=0.3, labelspacing=0.3, borderaxespad=0)
    fig.align_titles()
    save_figure(fig, out / 'budget_share.pdf')


def _phase_covariance(fig: plt.Figure, axs: list, e: dict, cases: list[str], labels: list[str], sf: tuple[float, float]) -> None:
    '''`prop:plane-aggregation` with the real frequencies of the main model, into the given axes: the modulus of the covariance of the phases of two planes, |E_j[zr_j^f conj(zr_j^g)]| (planes.covariance), planes from fast to slow; one panel per case. The diagonal is sigma_zeta,f^2; dashed, the boundaries of the fast and slow planes (thresholds sf).'''
    for k, (ax, c, lab) in enumerate(zip(axs, cases, labels)):
        G = np.asarray(e['covariance'][c], float)
        F = G.shape[0]
        sz = np.diag(G)
        im = ax.pcolormesh(np.arange(F + 1) - 0.5, np.arange(F + 1) - 0.5, G, cmap=SEQ_CMAP, vmin=0, vmax=1, edgecolors='face', linewidth=MESH_LW, antialiased=False, rasterized=False)
        ax.set_xlim(-0.5, F - 0.5), ax.set_ylim(F - 0.5, -0.5), ax.set_aspect('equal'), ax.grid(False)
        ax.spines[:].set_visible(True)
        nf, ns = int((sz > sf[1]).sum()), int((sz >= sf[0]).sum())
        for b in (nf, ns):
            ax.axvline(b - 0.5, color=BACKGROUND, lw=LW_HAIR, ls=(0, (3, 2)))
            ax.axhline(b - 0.5, color=BACKGROUND, lw=LW_HAIR, ls=(0, (3, 2)))
        for x0, x1, name in ((-0.5, nf - 0.5, 'fast'), (ns - 0.5, F - 0.5, 'slow')):
            if x1 - x0 >= 12:
                ax.text((x0 + x1) / 2, F - 2, name, fontsize=FS_SMALL, color=BACKGROUND, ha='center', va='bottom')
        ax.set_xticks([0, F - 1], ['1', f'{F}']), ax.set_yticks([0, F - 1], ['1', f'{F}'] if k == 0 else [])
        ax.set_title(f'({"ab"[k]}) {lab}')
        ax.set_xlabel('plane $g$')
        if k == 0:
            ax.set_ylabel('plane $f$')
    cb = fig.colorbar(im, ax=list(axs), location='bottom', shrink=0.7, aspect=25, pad=0.02)
    cb.solids.set_edgecolor('face')
    cb.set_label(r'$|\mathbb{E}_j[\mathring{\zeta}_j^f\, \overline{\mathring{\zeta}_j^g}]|$', labelpad=2)
    cb.ax.xaxis.set_major_formatter(plain)


def _aggregation(c: plt.Axes, s: dict) -> None:
    '''`prop:plane-aggregation` on every non-sink head of every model and case into the given axes: the distributions of Theta_S (left halves) and Theta_P (right halves), the two distances of the head over the sums of those of its planes, by length N (summary aggregation), on a log2 scale, with their quartiles (bar) and medians (dot); one means no cross terms.'''
    pos, sym = PART_COLORS['positional'], PART_COLORS['symbolic']
    grid = np.linspace(-3, 3, 600)
    groups = s['aggregation']
    for k, v in enumerate(groups.values()):
        for key, side, color in (('theta_S', -1, pos), ('theta_P', 1, sym)):
            r = np.log2(np.asarray(v[key], float))
            if r.size < 2:
                continue
            lo_r, hi_r = np.quantile(r, [0.005, 0.99])
            gg = grid[(grid >= lo_r) & (grid <= hi_r)]
            if gg.size < 2:
                continue
            dens = 0.42 * _density(r, gg)
            c.fill_betweenx(gg, k, k + side * dens, color=color, alpha=TINT, lw=0, zorder=2)
            c.plot(k + side * dens, gg, color=color, lw=LW_THIN, zorder=3)
            q25, q50, q75 = np.log2(np.asarray(v['quartiles'][key], float))
            c.plot([k + side * 0.06] * 2, [q25, q75], color=color, lw=LW, solid_capstyle='butt', zorder=4)
            c.plot(k + side * 0.06, q50, 'o', ms=MS_SMALL, mfc=BACKGROUND, mec=color, mew=LW_THIN, zorder=5)
        c.plot([k, k], [grid[0], grid[-1]], color=LIGHT, lw=LW_HAIR, zorder=1)
    c.axhline(0, color=INK, lw=LW_THIN, ls='--', zorder=1)
    c.set_xticks(range(len(groups)), [f'{v["length"]:.0f}' for v in groups.values()])
    c.tick_params(axis='x', length=0)
    c.set_xlim(-0.55, len(groups) - 0.45), c.set_ylim(-1.45, 3.5)
    c.set_yticks(np.log2([0.5, 1, 2, 4]), ['1/2', '1', '2', '4'])
    c.set_ylabel('head / sum over planes')
    c.set_xlabel('mean prompt length (tokens)')
    c.legend([Patch(fc=pos, alpha=TINT, lw=0), Patch(fc=sym, alpha=TINT, lw=0)], [r'$\Theta_S$', r'$\Theta_P$'], loc='upper center', ncols=2, handlelength=1.2)
    c.set_title(r'(c) $\Theta_S$ and $\Theta_P$, all models')


def aggregation_real(s: dict, cases: list[str], labels: list[str], sf: tuple[float, float], out: Path) -> None:
    '''One figure: (a, b) the covariance of the phases of two planes of the main model in two cases (`_phase_covariance`) and (c) Theta_S and Theta_P over the heads of every model (`_aggregation`).'''
    fig = figure(2.55)
    gs = fig.add_gridspec(1, len(cases) + 1, width_ratios=(1,) * len(cases) + (1.15,))
    _phase_covariance(fig, [fig.add_subplot(gs[0, k]) for k in range(len(cases))], s['planes'], cases, labels, sf)
    _aggregation(fig.add_subplot(gs[0, -1]), s)
    fig.align_titles()
    save_figure(fig, out / 'aggregation_real.pdf')


def simplex(s: dict, model: str, names: list[str], labels: list[str], out: Path, rows: int = 2) -> None:
    '''The behavior of the non-sink heads of one model on a few inputs, one simplex per input with its vertices named and the input as title, coloured by relative depth (a colorbar from the base of the last row to the top of the first), with the line P_h = 1/2 (Var(p_j) = Var(s_i)).'''
    cs = s['cases'][model]
    fig = figure(2.0 * rows)
    if rows > 1:
        fig.get_layout_engine().set(hspace=0.12)
    axs = fig.subplots(rows, len(names) // rows, squeeze=False)
    for ax, c, lab in zip(axs.flat, names, labels):
        b, keep = np.asarray(cs[c]['heads']['behavior'], float), np.asarray(cs[c]['non_sink'], bool)
        xy = b[keep] @ VERTICES
        ax.scatter(xy[:, 0], xy[:, 1], c=_depth(keep.shape)[keep], cmap=SEQ_CMAP, vmin=0, vmax=1, s=SCATTER_SMALL, lw=0)
        ax.plot(*np.vstack([VERTICES, VERTICES[:1]]).T, color=INK, lw=LW_THIN)
        ax.plot([0.5, 0.5], [0.0, np.sqrt(3) / 2], color=GUIDE, lw=LW_THIN, ls='--')
        for v, name, ha, dy in zip(VERTICES, PARTS, ('right', 'left', 'center'), (-0.07, -0.07, 0.04)):
            ax.text(v[0], v[1] + dy, name, ha=ha, va='top' if dy < 0 else 'bottom', fontsize=FS_TINY if len(names) // rows > 4 else None)
        ax.set_xlim(-0.05, 1.05), ax.set_ylim(-0.14, 1.0), ax.set_aspect('equal'), ax.axis('off')
        ax.set_title(lab, pad=(2 if len(names) <= 4 else 8) if rows == 1 else 10)
    last = axs[-1, -1]
    cax = last.inset_axes([1.1, 0.0, 0.05, np.sqrt(3) / 2], transform=last.transData)
    bar = lambda cax: fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=plt.Normalize(0, 1)), cax=cax, format=FuncFormatter(plain))
    cb = bar(cax)
    cb.set_label('relative depth')
    fig.align_titles()
    if rows > 1:
        fig.canvas.draw()  # the layout places the rows; it is then frozen and the colorbar redrawn over all of them
        fig.set_layout_engine('none')
        to_fig = lambda ax, x, y: fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        (x0, y0), (x1, _), (_, y1) = to_fig(last, 1.1, 0), to_fig(last, 1.15, 0), to_fig(axs[0, -1], 0, np.sqrt(3) / 2)
        cax.remove()
        cb = bar(fig.add_axes([x0, y0, x1 - x0, y1 - y0]))
        cb.set_label('relative depth')
    cb.solids.set_edgecolor('face')
    save_figure(fig, out / 'simplex_suite.pdf')


def long_contexts(s: dict, models: list[str], lengths: list[int], sf: tuple[float, float], out: Path) -> None:
    '''`cor:long-contexts`, item 1, on measured planes (each non-sink head, variances averaged over prompts) of every case of the long lengths: |P^f - lim| of every plane, its median over the heads (planes.limit), against its turns, one colour per model, with the median over every head and plane in bins of turns at each length (planes.limit_stats, one line style per length), and the slow and fast zones (thresholds sf on sigma_zeta^2 of `prop:phase-moments` at T - 1 = the shortest length). The axes span at least 10^-3 to 10^4 turns and 10^-7 to 1, and every plane.'''
    lim, stats = s['planes']['limit'], s['planes']['limit_stats']
    rows = [d for m in models for c, d in lim.get(m, {}).items() if int(c.rsplit('_', 1)[1]) in lengths]
    xlim = _decades(np.concatenate([np.asarray(d['turns'], float) for d in rows]), 1e-3, 1e4) if rows else (1e-3, 1e4)
    ylim = _decades(np.concatenate([np.asarray(d['error'], float) for d in rows]), 1e-7, 2) if rows else (1e-7, 2)
    turns = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 2000)
    slow, fast = crossings(turns, phases.variance(2 * np.pi * turns / lengths[0], lengths[0]), sf)
    fig = figure(3.0, 0.8)
    a = fig.add_subplot()
    zones(a, (xlim[0], slow), (fast, xlim[1]))
    for L, ls in zip(lengths, ('-', '--', ':')):
        for m in models:
            for c, d in lim.get(m, {}).items():
                if c.endswith(f'_{L}'):
                    a.scatter(d['turns'], d['error'], s=SCATTER_SMALL, color=model_color(m), lw=0, alpha=CLOUD, zorder=2)
        if str(L) in stats and len(stats[str(L)]['turns']):
            a.plot(stats[str(L)]['turns'], stats[str(L)]['median'], color=INK, lw=LW, ls=ls, zorder=3, label=f'median, $N = {L}$')
    a.set_xscale('log'), a.set_yscale('log'), a.set_xlim(*xlim), a.set_ylim(*ylim)
    a.set_xlabel(r'turns $v_{T-1}(\theta_f)$'), a.set_ylabel(r'distance of $P_h^f$ to the limit')
    lines = a.get_legend_handles_labels()
    fig.legend([*lines[0], *zone_handles()], [l + STRUT for l in (*lines[1], *zone_labels(sf))], loc='outside lower center', ncols=2)
    a.legend([Line2D([], [], ls='', marker='o', ms=MS, mew=0, color=model_color(m)) for m in models], [model_label(m) for m in models], loc='center left', bbox_to_anchor=(1.02, 0.5), handletextpad=0.2)
    save_figure(fig, out / 'long_contexts.pdf')


def measure_suite(s: dict, model: str, names: list[str], labels: list[str], out: Path) -> None:
    '''The normalized behavior of Urrutia et al., Dsym / (Dpos + Dsym), minus P_h over the non-sink heads of one model, against P_h, one panel per case, coloured by the interaction fraction (b_h)_3 (values above the scale take its last colour; the largest are drawn on top): zero where the two agree, with the two wedges where they place a head on opposite sides of 1/2 shaded. The vertical axis is symmetric and holds every head of the cases shown.'''
    rows = [(np.asarray(s['cases'][model][c]['heads']['ph']), np.asarray(s['urrutia'][model][c]['measure']), np.asarray(s['cases'][model][c]['heads']['behavior'], float)[..., 2], np.asarray(s['cases'][model][c]['non_sink'], bool)) for c in names]
    top = np.ceil(max(abs(y - x)[k].max() for x, y, _, k in rows) / 0.02) * 0.02
    fig = figure(3.3)
    axs = fig.subplots(2, len(names) // 2, sharex=True, sharey=True)
    for ax, (x, y, b3, keep), lab in zip(axs.flat, rows, labels):
        x, d, b3 = x[keep], (y - x)[keep], b3[keep]
        ax.fill([0.5 - top, 0.5, 0.5], [top, top, 0], color=LIGHT, lw=0, zorder=0)
        ax.fill([0.5, 0.5, 0.5 + top], [0, -top, -top], color=LIGHT, lw=0, zorder=0)
        ax.axhline(0, color=INK, lw=LW_THIN, ls='--', zorder=2)
        ax.axvline(0.5, color=GUIDE, lw=LW_HAIR, zorder=1)
        o = np.argsort(b3)
        dots = ax.scatter(x[o], d[o], c=b3[o], cmap=SEQ_CMAP, vmin=0, vmax=0.15, s=SCATTER_SMALL, lw=0, zorder=3)
        ax.set_xlim(0, 1), ax.set_ylim(-top, top), ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1']), ax.yaxis.set_major_formatter(plain), ax.set_title(lab)
    for ax in axs[-1]:
        ax.set_xlabel('$P_h$')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$\frac{D_{\mathrm{sym}}}{D_{\mathrm{pos}} + D_{\mathrm{sym}}} - P_h$')
    cb = fig.colorbar(dots, ax=axs, extend='max', aspect=30, pad=0.02, ticks=[0, 0.05, 0.1, 0.15], format=FuncFormatter(plain), label=r'interaction fraction, $b_h(D)_3$')
    cb.solids.set_edgecolor('face')
    fig.legend([Patch(color=LIGHT, lw=0)], [r'opposite sides of $\frac{1}{2}$'], loc='outside lower center')
    save_figure(fig, out / 'measure_suite.pdf')


def stability_suite(s: dict, models: list[str], threshold: float, out: Path) -> None:
    '''The stability and consistency of P_h over cal(H)^* (heads non-sink in every case). Top, one row per model and one colour per N (the groups with at least two cases, except in (a)): (a) rho_intra(D) of every case, logit axis; (b) rho-bar_inter(cal(D)_N); (c) eta^2(cal(D)_N); (d) sigma_task(cal(D)_N); (e) c_class(cal(D)_N). Below, one column per model: (f) rho_inter(D_1, D_2) between every pair of cases, by N; (g) for every head, sorted by its mean, the range of P_h over the cases of the smallest N, coloured by the class it keeps over them (light if it changes), with its mean and the class thresholds, 1 - threshold and threshold.'''
    u = s['consistency']
    names = u[models[0]]['cases']
    groups = {g: kept for g, members in s['groups'].items() if (kept := [c for c in members if c in names])}
    span = lambda x, lo, hi: (min(lo, np.floor(20 * min(x)) / 20), max(hi, np.ceil(20 * max(x)) / 20))  # the usual limits of an axis, widened to hold every value
    values = lambda key: [v[key] for m in models for v in u[m]['groups'].values()]
    colors = dict(zip(groups, ordered(len(groups))))
    rows = np.arange(len(models))
    fig = figure(5.6, 0.99)
    top, low = fig.subfigures(2, 1, height_ratios=[1, 1.55])
    axs = top.subplots(1, 5, sharey=True, width_ratios=[1.25, 1, 1, 1, 1], gridspec_kw={'wspace': 0.1})  # room between the last tick of a panel and the first of the next
    panels = {'spearman_mean': (axs[1], r'(b) $\bar\rho_{\mathrm{inter}}(\mathcal{D}_N)$', (0.75, 1), (0.8, 0.9, 1)), 'eta2': (axs[2], r'(c) $\eta^2(\mathcal{D}_N)$', (0.75, 1), (0.8, 0.9, 1)), 'sd_median': (axs[3], r'(d) $\sigma_{\mathrm{task}}(\mathcal{D}_N)$', (0, 0.11), (0, 0.05, 0.1)), 'same_class': (axs[4], r'(e) $c_{\mathrm{class}}(\mathcal{D}_N)$', (0.35, 1), (0.5, 0.75, 1))}
    dot = lambda c: {'marker': 'o', 'ms': MS, 'mew': LW_HAIR, 'mfc': (*to_rgb(c), MARK), 'mec': c, 'ls': 'none', 'clip_on': False, 'zorder': 3}
    for g, members in groups.items():
        idx = [names.index(c) for c in members]
        for k, m in enumerate(models):
            v = u[m]
            axs[0].plot(np.asarray(v['split_half'], float)[idx], np.full(len(idx), k), **dot(colors[g]))
            for key, (ax, *_) in panels.items():
                if g in v['groups']:
                    ax.plot(v['groups'][g][key], k, **dot(colors[g]))
    for key, (ax, title, lim, ticks) in panels.items():
        ax.set_title(title), ax.set_xlim(*span(values(key), *lim)), ax.set_xticks(ticks, [f'{x:g}' for x in ticks])
    axs[0].set_title(r'(a) $\rho_{\mathrm{intra}}(D)$'), axs[0].set_xscale('logit'), axs[0].set_xlim(min(0.985, 1 - 1.3 * (1 - min(u[m]['split_half'].min() for m in models))), 0.99996)
    axs[0].set_xticks([0.99, 0.999, 0.9999], ['0.99', '0.999', '0.9999']), axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
    for ax in axs:
        ax.hlines(rows, 0, 1, transform=ax.get_yaxis_transform(), color=LIGHT, lw=LW_THIN, zorder=0)
        ax.tick_params(axis='y', length=0), ax.spines['left'].set_visible(False)
    axs[0].set_yticks(rows, [model_label(m) for m in models]), axs[0].set_ylim(len(models) - 0.5, -0.5)
    top.legend([Line2D([], [], **dot(c)) for c in colors.values()], [f'$N = {g}$' for g in groups], loc='outside lower center', ncols=len(groups), handletextpad=0.2)

    order, edges = [names.index(c) for g in groups for c in groups[g]], np.cumsum([0, *(len(m) for m in groups.values())])
    short, n = next(iter(groups)), len(names)
    idx = [names.index(c) for c in groups[short]]
    kinds = {0: PART_COLORS['symbolic'], 1: MID, 2: PART_COLORS['positional'], -1: SOFT}
    gs = low.add_gridspec(2, len(models) + 1, width_ratios=[1] * len(models) + [0.07], height_ratios=[1, 1.45])
    first = None
    for k, m in enumerate(models):
        v = u[m]
        t = low.add_subplot(gs[0, k])
        mesh = t.pcolormesh(np.arange(n + 1), np.arange(n + 1), np.asarray(v['spearman'], float)[np.ix_(order, order)], cmap=CORR_CMAP, vmin=0.5, vmax=1, edgecolors='face', linewidth=MESH_LW, rasterized=False)
        for x in edges[1:-1]:
            t.axvline(x, color=BACKGROUND, lw=LW), t.axhline(x, color=BACKGROUND, lw=LW)
        t.set_xlim(0, n), t.set_ylim(n, 0), t.set_aspect('equal'), t.set_xticks([]), t.tick_params(length=0), t.spines[:].set_visible(False)
        t.set_yticks((edges[:-1] + edges[1:]) / 2, [f'$N = {g}$' for g in groups] if k == 0 else [''] * len(groups), fontsize=FS_TINY)
        t.set_title(model_label(m), fontsize=FS_SMALL)
        b = low.add_subplot(gs[1, k], sharey=first)
        R = np.asarray(v['ph'], float)[idx]
        R = R[:, np.argsort(R.mean(0))]
        cls = np.where(R > threshold, 2, np.where(R < 1 - threshold, 0, 1))
        kept = np.where((cls == cls[:1]).all(0), cls[0], -1)
        x = np.arange(kept.size)
        for kind, color in kinds.items():
            b.bar(x[kept == kind], np.ptp(R, 0)[kept == kind], bottom=R.min(0)[kept == kind], width=1, color=color, lw=0)
        b.plot(x, R.mean(0), color=INK, lw=LW, zorder=3)
        for yv in (1 - threshold, threshold):
            b.axhline(yv, color=INK, lw=LW_HAIR, ls='--')
        b.set_xlim(-0.5, kept.size - 0.5), b.set_ylim(0, 1), b.set_yticks([0, 1 - threshold, threshold, 1], ['0', f'{1 - threshold:g}', f'{threshold:g}', '1']), b.set_xticks([])
        if k == len(models) // 2:
            b.set_xlabel(r'heads of $\mathcal{H}^*$, sorted by their mean $P_h$')  # one label for the row, centred
        if k:
            b.tick_params(axis='y', labelleft=False)
        else:
            first, corner = b, t
    corner.set_ylabel(r'(f) $\rho_{\mathrm{inter}}(D_1, D_2)$'), first.set_ylabel(rf'(g) $P_h(D)$, $D \in \mathcal{{D}}_{{{short}}}$')
    low.align_ylabels([corner, first])
    cb = low.colorbar(mesh, cax=low.add_subplot(gs[0, -1]))
    cb.set_ticks([0.5, 0.75, 1], labels=['0.5', '0.75', '1'])
    cb.solids.set_edgecolor('face')
    low.legend([Patch(color=kinds[i], lw=0) for i in (0, 1, 2, -1)] + [Line2D([], [], color=INK, lw=LW)], ['symbolic', 'mixed', 'positional', 'changes class', 'mean'], loc='outside lower center', ncols=5)
    save_figure(fig, out / 'stability_suite.pdf')


def draw(cfg: dict, s: dict, out: Path) -> None:
    '''Every figure of 01 that the texts use, in their order.'''
    out.mkdir(parents=True, exist_ok=True)
    f, e, sf = cfg['figures'], s['planes'], tuple(cfg['slow_fast'])
    main, long = f['main_model'], f['long']
    models = [m for m in cfg['models'] if m in s['cases']]
    whole = [m for m in models if m in s['consistency']]
    shown = [c for c in f['cases'] if c in s['cases'].get(main, {})]
    if shown:
        simplex(s, main, shown, [case_label(c) for c in shown], out)
        measure_suite(s, main, shown, [case_label(c) for c in shown], out)
        with paper_text():
            paper_simplex(s, main, [c for c in shown if c.startswith(('last_category', 'text'))], out)
    if whole:
        stability_suite(s, whole, cfg['ratio_threshold'], out)
    if e['theta']:
        phase_moments_real(e, list(e['theta']), sf, out)
        if 'bounds' in e:
            plane_bounds_real(e, list(e['theta']), sf, out)
        plane_behavior(e, list(e['theta']), sf, out)
    if 'budget' in e:
        budget_share(s, models, long, out)
        with paper_text():
            paper_planes(s, list(e['theta']), sf, long, out)
    if e['covariance']:
        phase_cases = [c for c in f['phase_cases'] if c in e['covariance']]
        aggregation_real(s, phase_cases, [case_label(c) for c in phase_cases], sf, out)
    if e['theta']:
        long_contexts(s, models, long, sf, out)
