'''The style of every figure (palette, fonts, sizes) and drawing helpers; figures are drawn at their printed size.'''
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEXT_WIDTH = 6.77  # text width of the document (US letter, 2.2 cm margins), in inches
COLUMN = 3.25 / TEXT_WIDTH  # one column of the two-column paper (docs/paper), as a fraction of TEXT_WIDTH
# Text: figures are drawn at their printed size and included at it, so these are the sizes on the page.
FS = 10.5  # the body text of the document: axis labels, titles, tick labels, legends
FS_SMALL = 9  # only where FS does not fit: annotations, crowded panels
FS_TINY = 8  # only numbers inside panels
OPERATOR = 13  # the = and + between panels
# Lines and markers: four line weights and three marker sizes, nothing in between.
LW_BOLD = 1.6  # emphasis: the shared profile, the curve a panel is about
LW = 1.0  # data
LW_THIN = 0.6  # secondary data, many overlaid lines, axes
LW_HAIR = 0.4  # guides, leader lines, deviations
MS_LARGE = 4.5  # highlighted points
MS = 3.0
MS_SMALL = 1.6
SCATTER_SMALL = 2  # marker area (points squared) of dense scatter plots
# Opacities: the same four levels in every figure.
TINT = 0.25  # a spread or a room (quartiles, ranges, bounds, densities)
FILL = 0.5  # a region that holds other marks (planes, zones)
CLOUD = 0.4  # many overlapping points or lines
MARK = 0.9  # markers that may overlap a few others
ARROW_SCALE = 7  # size of arrow heads
MESH_LW = 0.3  # edges of matrix cells, drawn in the cell colour so that no seams show
# Greys, from ink to the lightest fill.
INK = '#1a1a1a'
NEUTRAL = '#4a4a4a'
MID = '#7a7a7a'
GUIDE = '#9a9a9a'
SOFT = '#bdbdbd'
LIGHT = '#d9d9d9'
BACKGROUND = 'white'  # fill of hollow markers
# The three parts of the decomposition, and the rules of the experiments (ours in blue, methods estimating the same quantity in teal, published methods warm, trivial baselines grey, part-defined controls in the colour of their part).
PART_COLORS = {'symbolic': '#2a8a5a', 'positional': '#8e5bb5', 'interaction': '#d28500'}
ZONE_COLORS = {'slow': '#dce7f1', 'transition': '#e6e6e6', 'fast': '#f1e9d8'}  # pale fills of the slow, transition and fast planes, distinct from the part colours
OURS = '#1b4f8a'  # the main rule of the decomposition (position-dependent variance, positional ratio); also the principal-axes ellipse of the document
OURS_LIGHT = '#6f9fd6'  # the second rule of the decomposition (its bound)
PROGRESSION_COLORS = {'geometric': OURS, 'arithmetic': '#b5574a'}  # the two kinds of RoPE frequencies of the trained heads: the geometric progression of the models and the arithmetic one of `prop:harmonic-rope`
METHOD_COLORS = {
    'variance': OURS, 'bound': OURS_LIGHT, 'cost': '#123a68',
    'variance_4096': '#167a74', 'variance_16000': '#62b8ae',  # the same score calibrated on longer windows
    'elitekv': '#b8467a', 'norm': '#b5574a', 'mkl': '#d9893b',
    'high': GUIDE,
    'intact': INK,
    'ph': '#4f86c6', 'high_variance': NEUTRAL, 'random': MID,  # heads without rotation: ours by P_h, the opposite choice and random draws
    'interleaved': '#c98a3a', 'first': '#8c6d5a', 'last': '#8fa3bd',  # layers without rotation: the hybrid pattern and the first or last layers
}
METHOD_LABELS = {'variance': 'position-dependent variance (ours)', 'cost': 'exact cost (ours)', 'variance_4096': 'position-dependent variance at 4096 tokens (ours)', 'variance_16000': 'position-dependent variance at 16000 tokens (ours)', 'bound': 'bound (ours)', 'elitekv': 'EliteKV (RoPElite)', 'norm': 'norm (MHA2MLA)', 'mkl': 'KL (MHA2MLA-VLM)', 'high': 'fastest planes', 'intact': 'intact', 'ph': 'lowest $P_h$', 'high_variance': 'highest variance', 'random': 'random (three draws)', 'interleaved': 'one in four', 'first': 'first layers', 'last': 'last layers'}
# Models: one name and one colour per model, the same in every figure (the seven base models of the benchmark ordered by family and size along the sequential map).
MODEL_LABELS = {'qwen2.5-0.5b': 'Qwen2.5-0.5B', 'qwen2.5-1.5b': 'Qwen2.5-1.5B', 'qwen2.5-3b': 'Qwen2.5-3B', 'qwen2.5-7b': 'Qwen2.5-7B', 'llama-3.2-1b-base': 'Llama-3.2-1B', 'llama-3.2-3b-base': 'Llama-3.2-3B', 'llama-3.1-8b-base': 'Llama-3.1-8B'}
_map = matplotlib.colors.LinearSegmentedColormap.from_list
CMAP = _map('signed', ['#123a68', OURS, OURS_LIGHT, '#c5d9ef', '#f8f8f8', '#f0cfc6', '#d58f80', '#b5574a', '#7d2f27'])  # diverging: signed matrices and correlations, centered at zero, from the blue of ours to the terracotta of the norm rule
SEQ_CMAP = _map('seq', ['#17233f', OURS, '#2f7f9c', '#5fb0a0', '#b3cf95', '#f3dd9b'])  # sequential, of increasing lightness: models by size, depth, fractions (0 to 1), from navy through blue and teal to sand
CORR_CMAP = _map('corr', [BACKGROUND, OURS_LIGHT, OURS])  # sequential: correlations between 0 and 1 (agreement matrices), from white to the blue of ours
matplotlib.colorbar.Colorbar.n_rasterize = 10**9  # colorbar solids stay vector
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['NewComputerModern10', 'cmr10'],  # the document's font when installed (it has the accented letters cmr10 lacks), else Computer Modern
    'mathtext.fontset': 'cm',
    'axes.formatter.use_mathtext': True,
    'font.size': FS,
    'axes.titlesize': FS,
    'axes.labelsize': FS,
    'xtick.labelsize': FS,
    'ytick.labelsize': FS,
    'legend.fontsize': FS,
    'figure.titlesize': FS,
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.edgecolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.linewidth': LW_THIN,
    'xtick.major.width': LW_THIN,
    'ytick.major.width': LW_THIN,
    'xtick.minor.width': LW_HAIR,
    'ytick.minor.width': LW_HAIR,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
    'xtick.major.pad': 2,
    'ytick.major.pad': 2,
    'axes.titlepad': 4,
    'axes.labelpad': 2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': LW,
    'lines.markersize': MS,
    'patch.linewidth': LW_THIN,
    'hatch.linewidth': LW_HAIR,
    'grid.linewidth': LW_HAIR,
    'grid.color': LIGHT,
    'scatter.edgecolors': 'none',
    'legend.frameon': False,
    'legend.handlelength': 1.8,
    'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.5,
    'legend.borderaxespad': 0.2,
    'errorbar.capsize': 1.5,
    'figure.constrained_layout.h_pad': 0.02,
    'figure.constrained_layout.w_pad': 0.02,
    'pdf.fonttype': 3,  # New Computer Modern is an OpenType (CFF) font, which Type 42 embedding labels wrongly
})


def matrix(ax: plt.Axes, M: np.ndarray, vmax: float) -> None:
    ax.pcolormesh(np.arange(M.shape[1] + 1), np.arange(M.shape[0] + 1), M, vmin=-vmax, vmax=vmax, cmap=CMAP, edgecolors='face', linewidth=MESH_LW, antialiased=False, rasterized=False)
    ax.set_xlim(0, M.shape[1])
    ax.set_ylim(M.shape[0], 0)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(True)


def diagonal(ax: plt.Axes, n: int) -> None:
    ax.plot(np.arange(n) + 0.5, np.arange(n) + 0.5, 's', ms=MS, mfc='none', mec=INK, mew=LW_THIN)


def phasors(ax: plt.Axes, lim: float, circle: bool) -> None:
    if circle:
        t = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(t), np.sin(t), color=GUIDE, lw=LW_THIN)
    else:
        ax.axhline(0, color=GUIDE, lw=LW_THIN)
        ax.axvline(0, color=GUIDE, lw=LW_THIN)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.axis('off')


def arrow(ax: plt.Axes, tip: complex, tail: complex = 0, dashed: bool = False) -> None:
    ax.annotate('', xy=(tip.real, tip.imag), xytext=(tail.real, tail.imag), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': LW, 'ls': '--' if dashed else '-', 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': ARROW_SCALE})


def ordered(n: int) -> list:
    '''n colours for an ordered series (models by size), from the sequential map without its lightest end.'''
    return [plt.get_cmap(SEQ_CMAP)(x) for x in np.linspace(0.0, 0.8, n)]


def model_label(name: str) -> str:
    '''The printed name of a model.'''
    return MODEL_LABELS.get(name, name)


def model_color(name: str) -> tuple:
    '''The colour of a model: the seven base models along the sequential map; any other model in grey.'''
    base = list(MODEL_LABELS)
    return ordered(len(base))[base.index(name)] if name in base else NEUTRAL


def paper_text():
    '''Text of the figures of the two-column paper (docs/paper), drawn at their printed size: FS_TINY for every label, title, tick and legend, in a TrueType font embedded as such (the conference does not admit Type 3 fonts).'''
    keys = ('font.size', 'axes.titlesize', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize', 'figure.titlesize')
    return plt.rc_context({k: FS_TINY for k in keys} | {'pdf.fonttype': 42, 'font.serif': ['cmr10'], 'axes.unicode_minus': False})


def figure(height: float, width: float = 1.0, **kw: object) -> plt.Figure:
    '''A figure of the given height (inches) and width, a fraction of the text width; include it in Typst at its natural size, without `width`.'''
    return plt.figure(figsize=(width * TEXT_WIDTH, height), layout='constrained', **kw)


def save_figure(fig: plt.Figure, path: Path) -> None:
    '''Saves fig as a vector PDF cropped to its content with a minimal margin; refuses a figure with any raster image (imshow, rasterized artists).'''
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={'CreationDate': None}, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    if re.search(rb'/Subtype\s*/Image', path.read_bytes()):
        raise ValueError(f'{path}: the figure contains a raster image; every figure must be vector')


def plain(v: float, _: object = None) -> str:
    '''A tick as a plain number, without trailing zeros (0, 0.5, 1, 300); pass it to set_major_formatter.'''
    return f'{v:g}'.replace('-', '−')


def case_label(case: str) -> str:
    '''The name of a case <task>_<N> as the document writes it, task(N).'''
    task, n = case.rsplit('_', 1)
    return f"{task.replace('_', ' ')}({n})"
