'''02_toy_heads: a single RoPE head trained on each task of `prop:pure-tasks` (the shift, the search with one symbol and the fixed point), with the geometric frequencies of a model and the arithmetic ones of `prop:harmonic-rope`: whether it solves the task (`def:idealized-task`), its behavior b_h, and the edits that keep only, or remove, the component of the task's vertex (`sec:pure-tasks`). Results: head__<task>_<frequencies>_<seed>.'''
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.utils.results import figures_dir, read, result_path, save, write_summary

from heads import TASKS, VERTEX, Head, behavior, components, contexts, edited, frequencies, harmonic_keys, matrices, solved, train


def test_set(cfg: dict, task: str, n: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    '''A fixed set of n contexts of a task (seed offset + the task's index), shared by every head.'''
    return contexts(task, n, cfg['N'], cfg['V'], cfg['shift'], np.random.default_rng(offset + TASKS.index(task)))


def run(cfg: dict, task: str, kind: str, seed: int) -> dict:
    '''Trains one head and measures it on the test contexts: per context, whether it is solved intact (solved), with mu + K_t (only_vertex) and with lambda_t - K_t (without_vertex); b_h on the test contexts (behavior) and on the tracking contexts during training (trajectory).'''
    torch.manual_seed(seed)
    head = Head(cfg['V'], cfg['N'], frequencies(kind, cfg['N'], cfg['d_h'], cfg['base']), cfg['init'])
    trajectory = train(head, task, cfg, seed, test_set(cfg, task, cfg['n_track'], 20_000)[0])
    x, ans = test_set(cfg, task, cfg['n_test'], 10_000)
    with torch.no_grad():
        A = matrices(head.table().numpy(), x)
    t = np.arange(cfg['N'])
    return {'solved': solved(A[:, t, t], ans), 'behavior': behavior(A), 'only_vertex': solved(edited(A, VERTEX[task], True), ans), 'without_vertex': solved(edited(A, VERTEX[task], False), ans), 'trajectory': trajectory}


def compute(cfg: dict, exp: Path) -> None:
    '''One raw result per task, frequencies and seed.'''
    for task in cfg['tasks']:
        for kind in cfg['frequencies']:
            for seed in cfg['seeds']:
                save(result_path(exp, 'head', f'{task}_{kind}_{seed}'), lambda task=task, kind=kind, seed=seed: run(cfg, task, kind, seed))


def summarize(cfg: dict, exp: Path) -> None:
    '''Per task and frequencies (tasks.<task>.<frequencies>), one entry per seed: fraction, only_vertex and without_vertex (the fractions of test contexts solved intact, with mu + K_t and with lambda_t - K_t), behavior (b_h on the test contexts, seeds x 3) and trajectory (b_h on the tracking contexts at the steps of track, seeds x tracked steps x 3).'''
    out: dict = {'tasks': {}}
    for task in cfg['tasks']:
        for kind in cfg['frequencies']:
            rows = [d for s in cfg['seeds'] if (d := read(exp, 'head', f'{task}_{kind}_{s}')) is not None]
            if rows:
                out['tasks'].setdefault(task, {})[kind] = {
                    'fraction': np.array([np.mean(d['solved']) for d in rows]),
                    'behavior': np.array([d['behavior'] for d in rows]),
                    'only_vertex': np.array([np.mean(d['only_vertex']) for d in rows]),
                    'without_vertex': np.array([np.mean(d['without_vertex']) for d in rows]),
                    'trajectory': np.array([d['trajectory'] for d in rows]),
                }
    write_summary(exp, out)


def figures(cfg: dict, exp: Path) -> None:
    from figures import draw
    draw(cfg, read(exp, 'summary'), figures_dir(exp))


def check(cfg: dict, exp: Path) -> None:
    '''On the test contexts: the components of a random head rebuild its counterfactual matrices; the logits of the proof of `prop:pure-tasks` (1[j = T - u_0], 1[x in B], 1[x = v_j]) solve every context with the behavior of the task's vertex; and the head of `prop:harmonic-rope` reproduces each of them. Fails above check_tolerance.'''
    N, V, tol = cfg['N'], cfg['V'], cfg['check_tolerance']
    j = np.arange(1, N + 1)
    explicit = {'shift': np.ones((V, 1)) * (j[None, :] == N + 1 - cfg['shift']), 'search': (np.arange(V)[:, None] == 0) * np.ones((1, N)), 'fixed_point': (np.arange(V)[:, None] == j[None, :] - 1).astype(float)}
    head = Head(V, N, frequencies('geometric', N, cfg['d_h'], cfg['base']), 1.0)
    with torch.no_grad():
        L = head.table().numpy()
    d_h = 2 * (N // 2 + 1)
    for task in cfg['tasks']:
        x, ans = test_set(cfg, task, cfg['n_test'], 10_000)
        A = matrices(L, x)
        mu, p, s, e = components(A)
        dev = float(np.abs(mu[:, None, None] + p[:, None, :] + s[:, :, None] + e - A).max())
        A0 = matrices(explicit[task], x)
        t = np.arange(N)
        frac = float(solved(A0[:, t, t], ans).mean())
        b = behavior(A0)
        hq, hk = harmonic_keys(explicit[task], d_h)
        h = Head(V, N, frequencies('arithmetic', N, d_h, cfg['base']), 1.0)
        with torch.no_grad():
            h.q.copy_(torch.as_tensor(hq)), h.k.copy_(torch.as_tensor(hk))
            harm = float(np.abs(h.table().numpy() - explicit[task]).max())
        print(f'{task}: components rebuild A {dev:.1e}; explicit logits solve {frac:.3f} with behavior {np.round(b, 6)}; harmonic head against them {harm:.1e}', flush=True)
        if dev > tol or frac < 1 or np.abs(b - np.eye(3)[VERTEX[task]]).max() > tol or harm > tol:
            raise SystemExit(f'{task}: check failed')
