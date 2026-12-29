'''The synthetic figures of the documents of docs/: python docs/figures/figures.py draws them into this folder.'''
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.plots import ARROW_SCALE, BACKGROUND, CLOUD, COLUMN, FILL, FS, GUIDE, INK, LIGHT, LW, LW_BOLD, LW_HAIR, LW_THIN, MID, MS, MS_LARGE, MS_SMALL, NEUTRAL, OPERATOR, OURS, PART_COLORS, SOFT, TEXT_WIDTH, arrow, diagonal, figure, matrix, ordered, paper_text, phasors, plain, save_figure

HERE = Path(__file__).resolve().parent


W, H = 6.3, 1.62


def axes(fig: plt.Figure, x: float, y: float, size: float) -> plt.Axes:
    return fig.add_axes((x / W, y / H, size / W, size / H))


def overview_parts() -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    '''The size, the constant and the positional, symbolic and interaction parts of the synthetic matrix of overview.'''
    rng = np.random.default_rng(3)
    n = 10
    c0 = rng.normal(0, 1.0, n)
    c = (c0 - c0.mean())[:, None] * np.ones((1, n))
    p = np.cos(2 * np.pi * np.arange(n) / 5)[None, :] * np.ones((n, 1)) * 1.2
    e = rng.normal(0, 0.45, (n, n))
    e = e - e.mean(0, keepdims=True) - e.mean(1, keepdims=True) + e.mean()
    mu = 0.9
    return n, mu, p, c, e


def overview() -> None:
    n, mu, p, c, e = overview_parts()
    A = mu + p + c + e
    fig = plt.figure(figsize=(W, H))
    big, small, y0 = 1.18, 0.82, 0.2
    ax = axes(fig, 0.2, y0, big)
    matrix(ax, A, 4)
    diagonal(ax, n)
    ax.set_xlabel('position $j$')
    ax.set_ylabel('symbol $i$')
    top = (y0 + big + 0.12) / H
    fig.text((0.2 + big / 2) / W, top, '(a) matrix $A_{ij}$', ha='center', va='baseline')
    mid = y0 + big / 2
    fig.text(1.62 / W, mid / H, '$=$', fontsize=OPERATOR, ha='center', va='center')
    x0, step = 1.85, small + 0.27
    for k, (M, name) in enumerate(((mu * np.ones((n, n)), r'constant $\mu$'), (p, 'positional $p_j$'), (c, 'symbolic $s_i$'), (e, r'interaction $\epsilon_{ij}$'))):
        a = axes(fig, x0 + k * step, mid - small / 2, small)
        matrix(a, M, 4)
        a.set_title(name)
        if k < 3:
            fig.text((x0 + k * step + small + 0.135) / W, mid / H, '$+$', fontsize=OPERATOR, ha='center', va='center')
    fig.text((x0 + (4 * small + 3 * 0.27) / 2) / W, top, '(b) its four components', ha='center', va='baseline')
    save_figure(fig, HERE / 'overview.pdf')


def paper_overview() -> None:
    '''The decomposition of overview for the paper, each component with its reading in plain words below.'''
    n, mu, p, c, e = overview_parts()
    big, small, gap, height = 0.95, 0.68, 0.17, 1.4
    mid, x0 = 0.2 + big / 2, 0.2 + big + gap
    width = x0 + 4 * small + 3 * gap
    fig = plt.figure(figsize=(width, height))
    place = lambda x, size: fig.add_axes((x / width, (mid - size / 2) / height, size / width, size / height))
    sign = lambda x, text: fig.text(x / width, mid / height, text, fontsize=OPERATOR, ha='center', va='center')
    ax = place(0.2, big)
    matrix(ax, mu + p + c + e, 4)
    diagonal(ax, n)
    ax.set_xlabel('placed at position $j$'), ax.set_ylabel('token $i$'), ax.set_title('logit $A_{ij}$')
    sign(x0 - gap / 2, '$=$')
    parts = ((mu * np.ones((n, n)), r'constant $\mu$', ''), (p, 'positional $p_j$', 'prefers\nplaces'), (c, 'symbolic $s_i$', 'prefers\ntokens'), (e, r'interaction $\epsilon_{ij}$', 'prefers this token\nat this place'))
    for k, (M, name, reading) in enumerate(parts):
        a = place(x0 + k * (small + gap), small)
        matrix(a, M, 4)
        a.set_title(name), a.set_xlabel(reading, color=NEUTRAL)
        if k:
            sign(x0 + k * (small + gap) - gap / 2, '$+$')
    save_figure(fig, HERE / 'paper_overview.pdf')


def paper_three_heads() -> None:
    '''Three heads on two tokens and two positions, with the same preferences on average in the first two: one adds them, in one the preference for a token depends on the place, and one matches tokens with places; under each, its behavior b_h.'''
    token, place = np.array([0.5, -0.5]), np.array([1.0, -1.0])
    heads = {'adds': 1 + token[:, None] + place[None, :], 'depends': (1 + token)[:, None] * (1 + place)[None, :], 'matches': 2 * token[:, None] * place[None, :]}
    fig = figure(1.35, COLUMN)
    for k, (ax, (name, A)) in enumerate(zip(fig.subplots(1, 3), heads.items())):
        p, s = A.mean(0) - A.mean(), A.mean(1) - A.mean()
        e = A - A.mean() - p[None, :] - s[:, None]
        b = np.array([(p ** 2).mean(), (s ** 2).mean(), (e ** 2).mean()]) / A.var()
        matrix(ax, A, 6)
        for (i, j), v in np.ndenumerate(A):
            ax.text(j + 0.5, i + 0.5, f'${v:g}$', ha='center', va='center')
        ax.set_title(f'({"abc"[k]}) {name}'), ax.set_xticks([0.5, 1.5], ['near', 'far']), ax.tick_params(length=0)
        ax.set_yticks([0.5, 1.5], ['Ana', 'the'] if not k else ['', ''])
        ax.set_xlabel('$b_h = (' + ', '.join(plain(round(x, 2)) for x in b) + ')$')
    save_figure(fig, HERE / 'paper_three_heads.pdf')


def statistic_panel(ax: plt.Axes, x: np.ndarray, color: str, lim: float, circle: bool, title: str, names: tuple[str, str, str]) -> None:
    '''Points x, their center of mass (arrow from the origin), their deviations (segments from the center), the circle of radius sigma around the center (variance) and the covariance ellipse of the real and imaginary parts of the deviations, of semi-axes sqrt((sigma^2 +- |s|) / 2) with the major one at angle arg(s) / 2 (pseudo-variance), with the values of the three statistics.'''
    phasors(ax, lim, circle)
    m = x.mean()
    d = x - m
    var, pseudo = np.mean(abs(d) ** 2), np.mean(d ** 2)
    for p in x:
        ax.plot([m.real, p.real], [m.imag, p.imag], color=LIGHT, lw=LW_HAIR, zorder=1)
    ax.plot(x.real, x.imag, 'o', ms=MS, mew=0, color=color, zorder=2)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(m.real + np.sqrt(var) * np.cos(t), m.imag + np.sqrt(var) * np.sin(t), color=GUIDE, lw=LW_THIN, ls='--', zorder=3)
    a, b, phi = np.sqrt((var + abs(pseudo)) / 2), np.sqrt(max(var - abs(pseudo), 0) / 2), np.angle(pseudo) / 2
    e = m + (a * np.cos(t) + 1j * b * np.sin(t)) * np.exp(1j * phi)
    ax.plot(e.real, e.imag, color=OURS, lw=LW, zorder=4)
    ax.annotate('', xy=(m.real, m.imag), xytext=(0, 0), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': LW, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': ARROW_SCALE}, zorder=5)
    ax.set_title(title)
    ax.axis('on'), ax.set_xticks([]), ax.set_yticks([]), ax.spines[:].set_visible(False)
    ax.set_xlabel(f'${names[0]} = {abs(m) ** 2:.2f}$,  ${names[1]} = {var:.2f}$\n${names[2]} = {abs(pseudo):.2f}$', linespacing=1.8)


def statistics(n: int = 30, N: int = 32) -> None:
    '''`tab:statistics` with one graphic language: points, center of mass (arrow), deviations (grey segments), circle of radius sigma (dashed) and covariance ellipse (blue, its shape set by the pseudo-variance). Top: symbolic factors of equal variance, on a line, elongated and isotropic. Bottom: the phases of a slow, a transition and a fast plane over a context of N positions.'''
    rng = np.random.default_rng(5)
    unit = lambda z: (z - z.mean()) / np.sqrt(np.mean(abs(z - z.mean()) ** 2))
    g = rng.normal(0, 1, n // 2) + 1j * rng.normal(0, 1, n // 2)
    g = unit(np.concatenate([g - g.mean(), 1j * (g - g.mean())]))
    line = unit(rng.normal(0, 1, n) + 0j)
    center = 0.7 * np.exp(0.6j)
    elongated = unit(g.real + 0.45j * g.imag)
    spread = 0.6
    symbolic = ((center + spread * line * np.exp(1.0j), r'(a) on a line: $|\gamma_w^f| = \sigma_{w,f}^2$'), (center + spread * elongated * np.exp(1.0j), '(b) elongated'), (center + spread * g, r'(c) isotropic: $\gamma_w^f = 0$'))
    j = np.arange(1, N + 1)
    phases = ((0.12, '(d) slow plane'), (0.6, '(e) transition plane'), (2.3, '(f) fast plane'))
    fig = figure(4.35)
    fig.get_layout_engine().set(hspace=0.05)
    axs = fig.subplots(2, 3)
    for ax, (x, title) in zip(axs[0], symbolic):
        statistic_panel(ax, x, PART_COLORS['symbolic'], 1.75, False, title, (r'|\tilde w^f|^2', r'\sigma_{w,f}^2', r'|\gamma_w^f|'))
        ax.set_xlim(-0.75, 1.85), ax.set_ylim(-0.75, 1.85)
    for ax, (turns, title) in zip(axs[1], phases):
        statistic_panel(ax, np.exp(2j * np.pi * turns * j / N), PART_COLORS['positional'], 1.18, True, f'{title}: {turns} turns', (r'|\tilde\zeta^f|^2', r'\sigma_{\zeta,f}^2', r'|\gamma_\zeta^f|'))
    save_figure(fig, HERE / 'statistics.pdf')


def phasor_panel(ax: plt.Axes, points: np.ndarray, color: str, centered: bool, lim: float, title: str, circle: bool) -> None:
    phasors(ax, lim, circle)
    mean = points.mean()
    if centered:
        ax.plot(points.real, points.imag, 'o', ms=MS, mew=0, color=GUIDE, alpha=CLOUD)
        ax.plot((points - mean).real, (points - mean).imag, 'o', ms=MS, mew=0, color=color)
        arrow(ax, 0, mean, dashed=True)
    else:
        ax.plot(points.real, points.imag, 'o', ms=MS, mew=0, color=color)
        arrow(ax, mean)
    ax.set_title(title)


def plane_parts(n: int = 12, theta: float = 0.2) -> None:
    rng = np.random.default_rng(5)
    keys = 1.3 * np.exp(-0.5j) + 0.55 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    w = np.conj(keys)
    w_dev = w - w.mean()
    zeta = np.exp(1j * (n - np.arange(n)) * theta)
    zeta_dev = zeta - zeta.mean()
    cells = {(0, 0): (np.real(w.mean() * zeta.mean()) * np.ones((n, n)), 'constant\n' + r'$\mu^f = \mathrm{Re}[\tilde w^f\,\tilde\zeta^f]$'), (0, 1): (np.real(w.mean() * zeta_dev)[None, :] * np.ones((n, 1)), 'positional\n' + r'$p_j^f = \mathrm{Re}[\tilde w^f\,\mathring\zeta_j^f]$'), (1, 0): (np.real(w_dev * zeta.mean())[:, None] * np.ones((1, n)), 'symbolic\n' + r'$s_i^f = \mathrm{Re}[\mathring w_i^f\,\tilde\zeta^f]$'), (1, 1): (np.real(w_dev[:, None] * zeta_dev[None, :]), 'interaction\n' + r'$\epsilon_{ij}^f = \mathrm{Re}[\mathring w_i^f\,\mathring\zeta_j^f]$')}
    A = np.real(w[:, None] * zeta[None, :])
    assert np.allclose(sum(M for M, _ in cells.values()), A)
    vmax = np.abs(A).max()
    fig = figure(5.6, 0.86)
    grid = fig.subplots(3, 3)
    matrix(grid[0, 0], A, vmax)
    grid[0, 0].set_title('plane matrix\n' + r'$A_{ij}^f = \mathrm{Re}[w_i^f\,\zeta_j^f]$')
    phasor_panel(grid[0, 1], zeta, PART_COLORS['positional'], False, 1.3, 'common phase\n' + r'center of mass $\tilde\zeta^f$', True)
    phasor_panel(grid[0, 2], zeta, PART_COLORS['positional'], True, 1.3, 'own phase\n' + r'$\mathring\zeta_j^f = \zeta_j^f - \tilde\zeta^f$', True)
    lim = np.abs(w).max() * 1.1
    phasor_panel(grid[1, 0], w, PART_COLORS['symbolic'], False, lim, 'common symbolic factor\n' + r'center of mass $\tilde w^f$', False)
    phasor_panel(grid[2, 0], w, PART_COLORS['symbolic'], True, lim, 'own symbolic factor\n' + r'$\mathring w_i^f = w_i^f - \tilde w^f$', False)
    for (r, c), (M, title) in cells.items():
        matrix(grid[r + 1, c + 1], M, vmax)
        grid[r + 1, c + 1].set_title(title)
    save_figure(fig, HERE / 'plane_parts.pdf')


def distances() -> None:
    '''`prop:distance-to-pure`, schematically: modulo constants, the positional, symbolic and interaction components are orthogonal axes, the positional and symbolic matrices span the additive plane, and A's nearest positional, symbolic and additive matrices are its orthogonal projections, at squared distances that are sums of variances of the components.'''
    c0, p0, e0 = 1.5, 1.0, 1.3
    pr = lambda c, p, e: np.array([c + 0.55 * p, e + 0.35 * p])
    arrowstyle = lambda color: {'arrowstyle': '-|>', 'color': color, 'lw': LW, 'mutation_scale': ARROW_SCALE, 'shrinkA': 0, 'shrinkB': 0}
    fig = figure(2.5)
    ax = fig.add_subplot()
    plane = np.array([pr(-0.1, -0.1, 0), pr(3.2, -0.1, 0), pr(3.2, 1.55, 0), pr(-0.1, 1.55, 0), pr(-0.1, -0.1, 0)])
    ax.fill(plane[:, 0], plane[:, 1], color=LIGHT, alpha=FILL, lw=0)
    ax.plot(*plane.T, color=GUIDE, lw=LW_HAIR)
    ax.text(*(pr(3.2, 1.55, 0) + [0.06, 0]), 'additive matrices', ha='left', va='center', color=NEUTRAL)
    for tip, color, name, off, ha, va in ((pr(3.6, 0, 0), PART_COLORS['symbolic'], r'symbolic $\mathcal{S}$', (0.06, 0), 'left', 'center'), (pr(0, 1.95, 0), PART_COLORS['positional'], r'positional $\mathcal{P}$', (0.08, -0.03), 'left', 'top'), (pr(0, 0, 1.6), PART_COLORS['interaction'], r'interaction $\mathcal{E}$', (0, 0.05), 'center', 'bottom')):
        ax.annotate('', xy=tip, xytext=pr(0, 0, 0), arrowprops=arrowstyle(color))
        ax.text(tip[0] + off[0], tip[1] + off[1], name, color=color, ha=ha, va=va)
    A, add, cS, pP = pr(c0, p0, e0), pr(c0, p0, 0), pr(c0, 0, 0), pr(0, p0, 0)
    ax.plot(*np.array([cS, add, pP]).T, color=GUIDE, lw=LW_HAIR, ls=':')
    unit = lambda v: np.array(v, float) / np.linalg.norm(v)
    for foot, u, v in ((add, unit((-1, 0, 0)), unit((0, 0, 1))), (pP, unit((0, 1, 0)), unit((c0, 0, e0))), (cS, unit((1, 0, 0)), unit((0, p0, e0)))):  # each segment to A meets its set at a right angle
        corner = [foot + pr(*(0.14 * w)) for w in (u, u + v, v)]
        ax.plot(*np.array(corner).T, color=NEUTRAL, lw=LW_HAIR)
    lines = ((pP, PART_COLORS['positional'], r'$d(A,\mathcal{P})^2 = \mathbb{V}_i(s_i) + \mathbb{V}_{i,j}(\epsilon_{ij})$'), (cS, PART_COLORS['symbolic'], r'$d(A,\mathcal{S})^2 = \mathbb{V}_j(p_j) + \mathbb{V}_{i,j}(\epsilon_{ij})$'), (add, PART_COLORS['interaction'], r'$d(A,\mathcal{P}+\mathcal{S})^2 = \mathbb{V}_{i,j}(\epsilon_{ij})$'))
    for end, color, label in lines:
        ax.plot(*np.array([A, end]).T, color=color, lw=LW, ls='--', label=label)
    for pt, name, off, ha, va in ((A, '$A$', (0.05, 0.03), 'left', 'bottom'), (add, r'$\mu + p_j + s_i$', (0.06, -0.02), 'left', 'top'), (cS, r'$\mu + s_i$', (0.0, -0.08), 'center', 'top'), (pP, r'$\mu + p_j$', (0.02, -0.07), 'left', 'top')):
        ax.plot(*pt, 'o', color=INK, ms=MS)
        ax.text(pt[0] + off[0], pt[1] + off[1], name, ha=ha, va=va)
    ax.legend(loc='upper left', bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    ax.set_aspect('equal'), ax.axis('off')
    ax.set_xlim(-0.3, 5.2), ax.set_ylim(-0.25, 1.75)
    save_figure(fig, HERE / 'distances.pdf')


def gap(ax: plt.Axes, a: tuple[float, float], b: tuple[float, float], label: tuple[float, float], offset: tuple[float, float], align: tuple[str, str]) -> None:
    '''Double-headed arrow from a to b in the interaction colour, labelled epsilon_ij at label shifted by offset points.'''
    ax.annotate('', xy=b, xytext=a, arrowprops={'arrowstyle': '<->', 'color': PART_COLORS['interaction'], 'lw': LW, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': ARROW_SCALE})
    ax.annotate(r'$\epsilon_{ij}$', xy=label, xytext=offset, textcoords='offset points', color=PART_COLORS['interaction'], fontsize=FS, ha=align[0], va=align[1])


def interaction_example(n: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''Synthetic head whose symbols prefer shifted copies of one positional profile: symbol offsets, amplitudes, shifts and positions.'''
    rng = np.random.default_rng(4)
    return rng.normal(0, 0.5, n), rng.uniform(0.8, 1.2, n), rng.uniform(-1.6, 1.6, n), np.arange(n)


def interaction_matrices(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    '''The additive and the interacting matrix of the synthetic head.'''
    c, amp, shift, j = interaction_example(n)
    return c[:, None] + np.cos(2 * np.pi * j / n)[None, :], c[:, None] + amp[:, None] * np.cos(2 * np.pi * (j[None, :] - shift[:, None]) / n)


def profiles(n: int = 6) -> None:
    '''`prop:interaction-readings`: (a, b) an additive matrix and one with interaction, each with its positional profiles p^(i)_j (centered rows, above, aligned with the columns) and its symbolic profiles s^(j)_i (centered columns, to the right, aligned with the rows) as dots, their means p_j and s_i as lines, and epsilon_ij the deviation of either profile from its mean at the marked cell; (c) the four-cell contrast from j_1 to j_2, xi = (A_ij' - A_ij) - (A_i'j' - A_i'j), in the matrix with interaction (it vanishes in the additive one).'''
    additive, with_e = interaction_matrices(n)
    e = np.abs(with_e - with_e.mean(1, keepdims=True) - with_e.mean(0) + with_e.mean())[1:-1, 1:-1]
    i0, k = np.array(np.unravel_index(np.argmax(e), e.shape)) + 1
    x = np.arange(n) + 0.5
    fig = plt.figure(figsize=(TEXT_WIDTH, 3.25))
    heading = lambda ax, text: fig.text(ax.get_position().x0 + ax.get_position().width / 2, 0.945, text, ha='center', va='baseline')  # the titles of the three panels share a baseline
    gs = fig.add_gridspec(2, 8, width_ratios=(1, 0.5, 0.22, 1, 0.5, 0.3, 1, 0.05), height_ratios=(0.5, 1), left=0.055, right=0.99, top=0.93, bottom=0.3, wspace=0.05, hspace=0.05)
    for col, (title, A) in enumerate((('additive', additive), ('with interaction', with_e))):
        rows, cols = A - A.mean(1, keepdims=True), A - A.mean(0)
        mat = fig.add_subplot(gs[1, 3 * col])
        top = fig.add_subplot(gs[0, 3 * col], sharex=mat)
        side = fig.add_subplot(gs[1, 3 * col + 1], sharey=mat)
        matrix(mat, A, 2.5)
        mat.set_aspect('auto')
        mat.add_patch(plt.Rectangle((0, i0), n, 1, fill=False, ec=INK, lw=LW_THIN))
        mat.add_patch(plt.Rectangle((k, 0), 1, n, fill=False, ec=INK, lw=LW_THIN))
        mat.add_patch(plt.Rectangle((k, i0), 1, 1, fill=False, ec=PART_COLORS['interaction'], lw=LW_BOLD))
        mat.set_xticks([k + 0.5], ['$j$']), mat.set_yticks([i0 + 0.5], ['$i$'])
        mat.set_xlabel('position'), mat.set_ylabel('symbol')
        top.hlines(rows.mean(0), x - 0.42, x + 0.42, color=PART_COLORS['positional'], lw=LW_BOLD, zorder=1)
        side.vlines(cols.mean(1), x - 0.42, x + 0.42, color=PART_COLORS['symbolic'], lw=LW_BOLD, zorder=1)
        top.plot(np.tile(x, n), rows.ravel(), 'o', color=SOFT, ms=MS, mew=0)
        top.plot(x, rows[i0], 'o', color=INK, ms=MS, mew=0)
        side.plot(cols.ravel(), np.repeat(x, n), 'o', color=SOFT, ms=MS, mew=0)
        side.plot(cols[:, k], x, 'o', color=INK, ms=MS, mew=0)
        if col == 1:
            lo, hi = sorted((rows.mean(0)[k], rows[i0, k]))
            gap(top, (k + 0.5, rows.mean(0)[k]), (k + 0.5, rows[i0, k]), (k + 0.5, lo), (0, -4), ('center', 'top'))
            gap(side, (cols.mean(1)[i0], i0 + 0.5), (cols[i0, k], i0 + 0.5), (min(cols.mean(1)[i0], cols[i0, k]), i0 + 0.5), (-4, 0), ('right', 'center'))
        top.set_ylim(-1.7, 1.7), side.set_xlim(-1.7, 1.7)
        top.axhline(0, color=LIGHT, lw=LW_HAIR, zorder=0), side.axvline(0, color=LIGHT, lw=LW_HAIR, zorder=0)
        for ax in (top, side):
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            ax.spines[:].set_visible(False)
        heading(mat, f'({"ab"[col]}) {title}')
    pairs = [(r, r2, q, q2) for r in range(1, n - 1) for r2 in range(r + 2, n - 1) for q in range(1, n - 1) for q2 in range(q + 2, n - 1)]
    r, r2, q, q2 = max(pairs, key=lambda c: abs(with_e[c[0], c[2]] - with_e[c[0], c[3]] - with_e[c[1], c[2]] + with_e[c[1], c[3]]))
    ax = fig.add_subplot(gs[1, 6])
    matrix(ax, with_e, 2.5)
    ax.set_aspect('auto')
    for (y, xx), sgn in zip(((r, q), (r, q2), (r2, q), (r2, q2)), ('$-$', '$+$', '$+$', '$-$')):
        ax.add_patch(plt.Rectangle((xx, y), 1, 1, fill=False, ec=INK, lw=LW))
        ax.text(xx + 0.5, y + 0.5, sgn, ha='center', va='center', fontsize=FS, color=BACKGROUND if abs(with_e[y, xx]) > 1.6 else INK)
    xi = with_e[r, q2] - with_e[r, q] - with_e[r2, q2] + with_e[r2, q]
    heading(ax, f'(c) contrast, $\\xi = {xi:.2f}$'.replace('-', '−'))
    ax.set_xticks([q + 0.5, q2 + 0.5], ['$j_1$', '$j_2$']), ax.set_yticks([r + 0.5, r2 + 0.5], ['$i_1$', '$i_2$'])
    ax.set_xlabel('position'), ax.set_ylabel('symbol')
    means = [plt.Line2D([], [], color=PART_COLORS[part], lw=LW_BOLD) for part in ('positional', 'symbolic')]
    handles = [plt.Line2D([], [], ls='', color=SOFT, marker='o', ms=MS, mew=0), plt.Line2D([], [], ls='', color=INK, marker='o', ms=MS, mew=0), *means]
    fig.legend(handles, ['profiles $p^{(i)}$ (top) and $s^{(j)}$ (right)', 'profiles of the marked row $i$ and column $j$', 'their means $p_j$', 'their means $s_i$'], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncols=2, columnspacing=1.0, handlelength=1.6)
    save_figure(fig, HERE / 'profiles.pdf')


def harmonic_rope(n: int = 6, N: int = 10) -> None:
    '''`prop:harmonic-rope` on a random logit L_0 of n symbols and N = T - 1 positions: (a) L_0, (b) the matrices of its F = M + 1 harmonic planes, f = 1, ..., F, which sum to it, and (c) one row of L_0 (points) with the term of each plane as a function of the position (thin) and their sum (bold).'''
    rng = np.random.default_rng(4)
    T, M = N + 1, N // 2
    L0 = rng.normal(0, 1, (n, N))
    j = np.arange(1, N + 1)
    theta = 2 * np.pi * np.arange(M + 1) / N
    g = np.array([[np.mean(L0[x] * np.exp(-1j * th * (T - j))) for th in theta] for x in range(n)])
    a = np.where((np.arange(M + 1) == 0) | (np.arange(M + 1) == N / 2), g, 2 * g)
    planes = [np.real(a[:, m, None] * np.exp(1j * theta[m] * (T - j))[None, :]) for m in range(M + 1)]
    assert np.allclose(sum(planes), L0)
    Wf, Hf = TEXT_WIDTH, 3.2
    fig = plt.figure(figsize=(Wf, Hf))
    vmax = np.abs(L0).max()
    big, small, y0 = 1.05, 0.64, 1.92
    ax = fig.add_axes((0.3 / Wf, y0 / Hf, big / Wf, 0.6 * big / Hf))
    matrix(ax, L0, vmax)
    ax.add_patch(plt.Rectangle((0, 0), N, 1, fill=False, ec=INK, lw=LW))
    ax.set_xlabel('position $j$'), ax.set_ylabel('symbol')
    mid, top = y0 + 0.3 * big, 2.72
    fig.text((0.3 + big / 2) / Wf, top / Hf, r'(a) a logit $L_0(x, j)$', ha='center', va='baseline')
    fig.text(1.53 / Wf, mid / Hf, '$=$', fontsize=OPERATOR, ha='center', va='center')
    x0, step = 1.72, small + 0.22
    colors = ordered(M + 1)
    for m in range(M + 1):
        b = fig.add_axes(((x0 + m * step) / Wf, (mid - 0.3 * small) / Hf, small / Wf, 0.6 * small / Hf))
        matrix(b, planes[m], vmax)
        b.add_patch(plt.Rectangle((0, 0), N, 1, fill=False, ec=INK, lw=LW_THIN))
        for side in b.spines.values():
            side.set_edgecolor(colors[m]), side.set_linewidth(LW)
        b.set_title(f'$f = {m + 1}$')
        if m < M:
            fig.text((x0 + m * step + small + 0.11) / Wf, mid / Hf, '$+$', fontsize=OPERATOR, ha='center', va='center')
    fig.text((x0 + (M * step + small) / 2) / Wf, top / Hf, r'(b) its harmonic planes, $\theta_f = 2\pi (f - 1) / (T - 1)$', ha='center', va='baseline')
    c = fig.add_axes((0.55 / Wf, 0.38 / Hf, 6.1 / Wf, 1.0 / Hf))
    jj = np.linspace(1, N, 400)
    terms = [np.real(a[0, m] * np.exp(1j * theta[m] * (T - jj))) for m in range(M + 1)]
    for m in range(M + 1):
        c.plot(jj, terms[m], color=colors[m], lw=LW_THIN)
    c.plot(jj, sum(terms), color=INK, lw=LW_BOLD)
    c.plot(j, L0[0], 'o', ms=MS_LARGE, color=INK, mec=BACKGROUND, mew=LW_THIN, zorder=3)
    c.axhline(0, color=GUIDE, lw=LW_HAIR, zorder=0)
    c.set_xticks(j), c.set_xlim(0.5, N + 0.5)
    c.set_xlabel('position $j$'), c.set_ylabel('logit')
    c.set_title('(c) the marked row: the term of each plane and their sum')
    save_figure(fig, HERE / 'harmonic_rope.pdf')


def angle_arc(ax: plt.Axes, r: float, end: float, color: str, label: str, at: float, offset: complex, ls: str = '-') -> None:
    '''An arc of radius r from the real axis to the angle end, with an arrow head and its label at the fraction at of the arc, shifted by offset.'''
    t = np.linspace(0, end, 100)
    ax.plot(r * np.cos(t), r * np.sin(t), color=color, lw=LW_THIN, ls=ls)
    ax.annotate('', xy=(r * np.cos(end), r * np.sin(end)), xytext=(r * np.cos(end - 0.06), r * np.sin(end - 0.06)), arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': LW_THIN, 'mutation_scale': ARROW_SCALE})
    p = r * np.exp(1j * at * end) + offset
    ax.text(p.real, p.imag, label, color=color, ha='center', va='center', bbox={'boxstyle': 'square,pad=0.1', 'fc': BACKGROUND, 'ec': 'none'})


def pseudo_variance_pca(n: int = 400, phi: float = np.deg2rad(35)) -> None:
    '''`prop:pseudovariance-pca` on samples of a zero-mean complex z: the principal-axes ellipse at one and two standard deviations, its semi-axes (arrows) and the principal directions at arg(gamma) / 2 and arg(gamma) / 2 + pi / 2, gamma the pseudo-variance.'''
    rng = np.random.default_rng(0)
    z = np.exp(1j * phi) * (rng.normal(size=n) + 0.38j * rng.normal(size=n))
    z = z - z.mean()
    var, s = np.mean(abs(z) ** 2), np.mean(z ** 2)
    a = np.angle(s) / 2
    major, minor = np.sqrt((var + abs(s)) / 2), np.sqrt((var - abs(s)) / 2)
    lim = 3.0
    fig = figure(2.7, 0.5)
    ax = fig.add_subplot()
    ax.axhline(0, color=GUIDE, lw=LW_THIN), ax.axvline(0, color=GUIDE, lw=LW_THIN)
    ax.plot(z.real, z.imag, 'o', ms=MS_SMALL, mew=0, color=MID, alpha=CLOUD)
    t = np.linspace(0, 2 * np.pi, 300)
    for k in (1, 2):
        e = np.exp(1j * a) * k * (major * np.cos(t) + 1j * minor * np.sin(t))
        ax.plot(e.real, e.imag, color=OURS, lw=LW_BOLD if k == 1 else LW_THIN, ls='-' if k == 1 else '--')
    for d in (a, a + np.pi / 2):
        ax.plot([-2 * lim * np.cos(d), 2 * lim * np.cos(d)], [-2 * lim * np.sin(d), 2 * lim * np.sin(d)], color=OURS, lw=LW_HAIR, ls=':')
    arrow(ax, major * np.exp(1j * a)), arrow(ax, minor * np.exp(1j * (a + np.pi / 2)))
    angle_arc(ax, 2.45, a, OURS, r'$\arg(\gamma) / 2$', 0.5, 0.75)
    m = 2.45 * np.exp(1j * (a + np.pi / 2)) + 0.22 * np.exp(1j * (a + np.pi))
    ax.text(m.real, m.imag, r'$\arg(\gamma) / 2 + \pi / 2$', color=OURS, ha='right', va='center')
    ax.text(lim, -0.08, r'$\mathrm{Re}\,z$', ha='right', va='top')
    ax.text(0.08, lim, r'$\mathrm{Im}\,z$', ha='left', va='top')
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_aspect('equal'), ax.axis('off')
    save_figure(fig, HERE / 'pseudo_variance_pca.pdf')


def t5_bucket(u: np.ndarray, B: int = 32, u_max: int = 128) -> np.ndarray:
    '''The interval I(u) in [B] of the offsets u of a causal T5 head.'''
    half = B // 2
    log = half + 1 + np.floor(half * np.log(2 * np.maximum(u, 1) / B) / np.log(2 * u_max / B))
    return np.where(u < half, u + 1, np.minimum(B, log)).astype(int)


def t5_buckets(B: int = 32, u_max: int = 128) -> None:
    u = np.arange(1, 257)
    fig = figure(1.9, 0.5)
    ax = fig.add_subplot()
    ax.step(u, t5_bucket(u, B, u_max), where='post', color=INK, lw=LW)
    for x, label in ((B // 2, '$B/2$'), (u_max, r'$u_{\mathrm{max}}$')):
        ax.axvline(x, color=GUIDE, lw=LW_HAIR, ls='--')
        ax.text(x * 1.08, 2, label, color=NEUTRAL, va='bottom')
    ax.set_xscale('log', base=2)
    ax.set_xlim(1, 256)
    ax.set_ylim(0, B + 1)
    ax.set_xlabel('relative distance $u$')
    ax.set_ylabel('$I(u)$')
    save_figure(fig, HERE / 't5_buckets.pdf')


def dirichlet(theta: np.ndarray, N: int) -> np.ndarray:
    '''The normalized Dirichlet kernel delta_N(theta) = sin(N theta / 2) / (N sin(theta / 2)), 1 at 0.'''
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.sin(N * theta / 2) / (N * np.sin(theta / 2))
    return np.where(np.isclose(theta, 0), 1.0, out)


def dirichlet_kernel(Ns: tuple[int, ...] = (4, 8, 32), N0: int = 8) -> None:
    '''`def:dirichlet-kernel` and `prop:dirichlet`: (a) delta_N over (-2 pi, 2 pi) for several N (even, bounded by one, one only at 0); (b) delta_N0 with its envelope 1 / (N0 |sin(theta / 2)|) and its zeros 2 pi m / N0; (c) delta_N over (-2 pi, 2 pi) for the two smallest N, each with its approximation sin(pi v_N(theta)) / (pi v_N(theta)) in the turns v_N(theta) = N theta / (2 pi) (dashed, same colour), which differs from it by the factor (theta / 2) / sin(theta / 2).'''
    theta = np.linspace(-2 * np.pi + 1e-4, 2 * np.pi - 1e-4, 4001)
    colors = ordered(len(Ns))
    fig = figure(2.45)
    a, b, c = fig.subplots(1, 3, sharey=True, gridspec_kw={'wspace': 0.14})  # room between the titles of (b) and (c)
    ticks = ([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi], [r'$-2\pi$', r'$-\pi$', '0', r'$\pi$', r'$2\pi$'])
    for z, (N, color) in enumerate(zip(Ns, colors)):
        a.plot(theta, dirichlet(theta, N), color=color, lw=LW, label=f'$N = {N}$', zorder=len(Ns) - z)
    a.axhline(1, color=GUIDE, lw=LW_HAIR, ls=':')
    a.set_xticks(*ticks), a.set_xlabel(r'$\theta$'), a.set_title(r'(a) $\delta_N(\theta)$')
    with np.errstate(divide='ignore'):
        env = 1 / (N0 * np.abs(np.sin(theta / 2)))
    b.fill_between(theta, -np.minimum(env, 1), np.minimum(env, 1), color=LIGHT, lw=0, zorder=0)
    b.plot(theta, dirichlet(theta, N0), color=colors[1], lw=LW, zorder=2)
    m = np.array([k for k in range(-2 * N0 + 1, 2 * N0) if k != 0 and abs(k) < N0])
    b.plot(2 * np.pi * m / N0, np.zeros_like(m, dtype=float), 'o', ms=MS, color=INK, zorder=3)
    b.set_xticks(*ticks), b.set_xlabel(r'$\theta$')
    b.set_title(f'(b) $\\delta_{{{N0}}}(\\theta)$: zeros and bound')
    for N, color in zip(Ns[:2], colors[:2]):
        c.plot(theta, dirichlet(theta, N), color=color, lw=LW)
        c.plot(theta, np.sinc(N * theta / (2 * np.pi)), color=color, lw=LW, ls=(0, (2, 1.5)))
    c.set_xticks(*ticks), c.set_xlabel(r'$\theta$'), c.set_title(r'(c) approximation by the turns')
    c.legend([plt.Line2D([], [], color=NEUTRAL, lw=LW), plt.Line2D([], [], color=NEUTRAL, lw=LW, ls=(0, (2, 1.5)))], [r'$\delta_N(\theta)$', r'$\sin(\pi v_N(\theta)) / (\pi v_N(\theta))$'], loc='upper center', bbox_to_anchor=(0.5, -0.3), ncols=1)
    for ax in (a, b, c):
        ax.axhline(0, color=GUIDE, lw=LW_HAIR, zorder=0)
        ax.set_ylim(-1.05, 1.12)
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncols=3)
    fig.align_xlabels()
    save_figure(fig, HERE / 'dirichlet_kernel.pdf')


if __name__ == '__main__':
    for draw in (overview, distances, statistics, pseudo_variance_pca, plane_parts, profiles, harmonic_rope, t5_buckets, dirichlet_kernel):
        draw()
    with paper_text():
        paper_overview()
        paper_three_heads()
