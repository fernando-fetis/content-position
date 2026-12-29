'''Figures of 02_toy_heads, drawn from results/summary.json only: pure_tasks, the single heads of the three tasks of `prop:pure-tasks` in the simplex, the coordinate of their vertex during training and the edits.'''
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils.plots import BACKGROUND, FS_SMALL, GUIDE, INK, LW, LW_HAIR, LW_THIN, MARK, MS, MS_SMALL, NEUTRAL, PART_COLORS, PROGRESSION_COLORS, TINT, figure, save_figure

PARTS = ('positional', 'symbolic', 'interaction')  # the order of b_h (p, s, epsilon) and the keys of PART_COLORS
VERTICES = np.array([[1.0, 0.0], [0.0, 0.0], [0.5, np.sqrt(3) / 2]])  # the vertex of each part in the plane
VERTEX_TASKS = ((0, 'shift', 'shift'), (1, 'search', 'search'), (2, 'fixed_point', 'fixed point'))  # the tasks of `prop:pure-tasks`: index of their vertex in PARTS, summary key, name
KINDS = ('geometric', 'arithmetic')  # the frequencies of the summary and the keys of PROGRESSION_COLORS
CONDITIONS = (('fraction', 'intact'), ('only_vertex', '$\\mu + K_t$'), ('without_vertex', '$\\lambda_t - K_t$'))  # K the vertex component of the task (`sec:pure-tasks`)
YTICKS = (0, 0.5, 1)


def dot(kind: str, color: str) -> dict:
    '''The final point of a head: filled with the geometric frequencies, hollow with the arithmetic ones.'''
    return {'marker': 'o', 'ms': MS, 'ls': 'none', 'mec': color, 'mew': LW_THIN, 'mfc': color if kind == 'geometric' else BACKGROUND}


def triangle(ax: plt.Axes, title: str) -> None:
    '''The simplex with its vertices named.'''
    ax.plot(*np.vstack([VERTICES, VERTICES[:1]]).T, color=INK, lw=LW_THIN)
    for v, name, ha, dy in zip(VERTICES, PARTS, ('right', 'left', 'center'), (-0.05, -0.05, 0.035)):
        ax.text(v[0], v[1] + dy, name, ha=ha, va='top' if dy < 0 else 'bottom')
    ax.set_title(title)
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.15, 1.02), ax.set_aspect('equal'), ax.axis('off')


def simplex(ax: plt.Axes, d: dict) -> None:
    '''Per frequencies (its colour) and seed, the trajectory of b_h during training (thin), its start (small, grey) and its end.'''
    for kind in KINDS:
        if kind not in d:
            continue
        for traj in np.asarray(d[kind]['trajectory'], float):
            xy = traj @ VERTICES
            ax.plot(*xy.T, color=PROGRESSION_COLORS[kind], lw=LW_THIN)
            ax.plot(*xy[0], 'o', ms=MS_SMALL, color=GUIDE, mew=0, zorder=2)
        xy = np.asarray(d[kind]['behavior'], float) @ VERTICES
        ax.plot(xy[:, 0], xy[:, 1], zorder=3, **dot(kind, PROGRESSION_COLORS[kind]))


def training(ax: plt.Axes, cfg: dict, s: dict, kind: str, letter: str) -> None:
    '''The component of each task's vertex in b_h against the training step with one kind of frequencies, the median over the seeds (line) and their range (band).'''
    steps = np.array(cfg['train']['track'])
    for k, task, _ in VERTEX_TASKS:
        if task in s['tasks'] and kind in s['tasks'][task]:
            y = np.asarray(s['tasks'][task][kind]['trajectory'], float)[:, :, k]
            x = steps[:y.shape[1]]
            color = PART_COLORS[PARTS[k]]
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=TINT, lw=0)
            ax.plot(x, np.median(y, 0), color=color, lw=LW)
    ax.axhline(1, color=GUIDE, lw=LW_HAIR, ls=':', zorder=0)
    ax.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax.set_xticks([0, 10, 100, 1000])
    ax.set_ylim(-0.03, 1.05), ax.set_xlim(0, steps[-1]), ax.set_yticks(YTICKS, [f'{t:g}' for t in YTICKS])
    ax.set_xlabel('training step')
    ax.set_title(f'({letter}) {kind} progression')


def solved(ax: plt.Axes, cfg: dict, s: dict) -> None:
    '''The fraction of test contexts solved per condition (intact, only mu and the vertex component, without it), task (colour of its vertex) and frequencies (side by side, filled geometric and hollow arithmetic), one point per seed, with chance 1/(T - 1).'''
    tasks = [(t, k) for k, t, _ in VERTEX_TASKS if t in s['tasks']]
    width = 0.8 / len(tasks)
    for g, (key, _) in enumerate(CONDITIONS):
        for i, (task, k) in enumerate(tasks):
            for q, kind in enumerate(KINDS):
                if kind not in s['tasks'][task]:
                    continue
                y = np.asarray(s['tasks'][task][kind][key], float)
                x = g - 0.4 + width * (i + 0.5) + (q - 0.5) * 0.11 + np.zeros_like(y)
                ax.plot(x, y, alpha=MARK, **dot(kind, PART_COLORS[PARTS[k]]))
    ax.axhline(1 / cfg['N'], color=NEUTRAL, lw=LW_HAIR, ls=':', zorder=0)
    ax.text(-0.45, 1 / cfg['N'] + 0.02, 'chance', fontsize=FS_SMALL, color=NEUTRAL, ha='left', va='bottom')
    ax.set_xticks(range(len(CONDITIONS)), [label for _, label in CONDITIONS])
    ax.set_xlim(-0.5, len(CONDITIONS) - 0.5), ax.set_ylim(-0.03, 1.05), ax.set_yticks(YTICKS, [f'{t:g}' for t in YTICKS])
    ax.set_ylabel('fraction of test\ncontexts solved')
    ax.legend([plt.Line2D([], [], **dot(kind, NEUTRAL)) for kind in KINDS], KINDS, loc='center left', fontsize=FS_SMALL, handlelength=0.8)


def pure_tasks(cfg: dict, s: dict, out: Path) -> None:
    '''(a, b, c) The heads of each of the three tasks in its own simplex with their trajectories, (d, e) the component of the task's vertex during training with each kind of frequencies and (f) the fraction of test contexts solved intact, with only the vertex component and without it; in the simplices each kind of frequencies has its colour, elsewhere each task has the colour of its vertex.'''
    fig = figure(5.0)
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.1, 1))
    for ax, letter, (k, task, name) in zip(top.subplots(1, len(VERTEX_TASKS)), 'abc', VERTEX_TASKS):
        triangle(ax, f'({letter}) {name}')
        if task in s['tasks']:
            simplex(ax, s['tasks'][task])
    handles = [plt.Line2D([], [], color=PROGRESSION_COLORS[kind], lw=LW_THIN, **{**dot(kind, PROGRESSION_COLORS[kind]), 'ls': '-'}) for kind in KINDS] + [plt.Line2D([], [], ls='none', marker='o', ms=MS_SMALL, color=GUIDE, mew=0)]
    top.legend(handles, [f'{kind} progression' for kind in KINDS] + ['start of training'], loc='outside upper center', ncols=3)
    d, e, f = bottom.subplots(1, 3)
    for ax, letter, kind in zip((d, e), 'de', KINDS):
        training(ax, cfg, s, kind, letter)
    handles = [plt.Line2D([], [], color=PART_COLORS[PARTS[k]], lw=LW) for k, _, _ in VERTEX_TASKS]
    bottom.legend(handles, [f'{name} ({PARTS[k]})' for k, _, name in VERTEX_TASKS], loc='outside lower center', ncols=3, handlelength=1.4)
    d.set_ylabel('coordinate of the\ntask vertex in $b_h$')
    e.tick_params(labelleft=False)
    solved(f, cfg, s)
    f.set_title('(f) edits')
    top.align_titles(), bottom.align_titles()
    save_figure(fig, out / 'pure_tasks.pdf')


def draw(cfg: dict, s: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pure_tasks(cfg, s, out)
