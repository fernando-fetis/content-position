'''The summaries of single RoPE planes (`sec:plane`, `sec:head-aggregation`), from the raw results of 01_measure. Per (head, plane) the variances are averaged over prompts; head means are over the heads of cal(H)(D), and are taken before any ratio.'''
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from src.core.tasks import cases
from src.utils.results import read

from analyses import pseudo, turns
from measure import head_table

KEYS = ('var_s', 'var_p', 'var_e', 'w2', 'sigma_w2')


def planes(d: dict) -> dict:
    '''Per head of cal(H)(D) (rows) and plane (columns), averaged over prompts: KEYS (squared logits); per plane, sigma_zeta2 averaged over prompts, theta and the turns; and the mean prompt length.'''
    keep = head_table(d)['non_sink']
    length, theta = float(np.mean(d['length'])), np.asarray(d['theta'], float)
    return {**{k: np.asarray(d['plane'][f'plane_{k}'], float).mean(0)[keep] for k in KEYS}, 'sigma_zeta2': np.asarray(d['sigma_zeta2'], float).mean(0), 'theta': theta, 'turns': turns(theta, length), 'length': length}


def head_mean(p: dict) -> dict[str, np.ndarray]:
    return {k: p[k].mean(0) for k in KEYS}


def bounds(p: dict) -> np.ndarray:
    '''The bounds of `cor:plane-bounds`, item 1, of the positional, symbolic and interaction variances: |w~^f|^2 sigma_zeta,f^2, sigma_w,f^2 (1 - sigma_zeta,f^2) and sigma_w,f^2 sigma_zeta,f^2.'''
    sz = p['sigma_zeta2']
    return np.stack([p['w2'] * sz, p['sigma_w2'] * (1 - sz), p['sigma_w2'] * sz])


def phase_covariance(theta: np.ndarray, length: float) -> np.ndarray:
    '''|E_j[zr_j^f conj(zr_j^g)]| (F, F) of `prop:plane-aggregation`, with zr_j^f the centered phases e^(i (T - j) theta_f) over the n = T - 1 positions j = 1, ..., T - 1 of a prompt of this length (rounded); its diagonal is sigma_zeta,f^2.'''
    n = int(round(length)) - 2
    z = np.exp(1j * np.arange(1, n + 1)[:, None] * np.asarray(theta, float)[None, :])  # e^(i j theta): conjugate to the phases up to a factor of modulus one per plane, which the modulus removes
    zr = z - z.mean(0)
    return abs(zr.T @ zr.conj() / n)


def fast_covariance_median(theta: np.ndarray, length: float, fast: float) -> float:
    '''The median over the pairs f != g of fast planes (sigma_zeta,f^2 > fast) of phase_covariance.'''
    G = phase_covariance(theta, length)
    keep = np.diag(G) > fast
    off = G[np.ix_(keep, keep)][~np.eye(int(keep.sum()), dtype=bool)]
    return float(np.median(off)) if off.size else float('nan')


def bound_mosaic(p: dict, targets: list[float]) -> dict:
    '''Three planes of one model and case (planes: 0-based indices), the closest to sigma_zeta,f^2 = targets (distinct), from the head means: sigma_zeta2, |w~^f|^2 / (|w~^f|^2 + sigma_w,f^2) (w2_share), and each variance over its bound of `cor:plane-bounds` (ratio_p, ratio_s, ratio_e).'''
    h, sz = head_mean(p), p['sigma_zeta2']
    idx = sorted({int(np.argmin(abs(sz - t))) for t in targets}, key=lambda i: sz[i])
    b = bounds(h | {'sigma_zeta2': sz})
    return {'planes': np.array(idx), 'sigma_zeta2': sz[idx], 'w2_share': (h['w2'] / (h['w2'] + h['sigma_w2']))[idx], **{f'ratio_{k}': h[f'var_{k}'][idx] / b[i][idx] for i, k in enumerate('pse')}}


def fractions(per_model: dict[str, dict], bins: list[float]) -> dict:
    '''The behavior of every (head of cal(H)(D), plane) pair of one case, from its variances averaged over prompts, with B = E_i |w_i^f|^2 = |w~^f|^2 + sigma_w,f^2 its budget and V = Var(p^f) + Var(s^f) + Var(eps^f); rows of the parts in the order positional, symbolic, interaction. Per model (models): theta and the medians over heads of each part's fraction of V (fraction_q50, the coordinates of b_h^f) and of its variance over B (var_q50). Pooled over models in bins of log10 of the turns (bins: lowest and highest edge, number of bins, fewest pairs in a kept bin), at the bin centres (theta, at the mean length): the quartiles (q25, q50, q75) of each part's variance over B (var_q*) and over its bound of `cor:plane-bounds` (ratio_q*); the quartiles of the three distances of `prop:behavior-bounds` over B (dist_q*; rows d(A^f, P)^2 = Var s + Var eps, d(A^f, S)^2 = Var p + Var eps, d(A^f, P + S)^2 = Var eps) and the medians of the ends of their intervals of item 1 over B (dist_lo_q50, dist_hi_q50); the quartiles of P_h^f = d(A^f, S)^2 / (d(A^f, S)^2 + d(A^f, P)^2) (ph_q*), the median of the lower end of its interval of item 2 (ph_lo_q50) and of sigma_zeta,f^2 / (sigma_zeta,f^2 + sigma_w,f^2 / B) (ph_approx_q50); the median of each part's fraction of V (fraction_q50). The raw results do not hold |gamma_w^f|, so the ends that use it take its largest value, sigma_w,f^2: d(A^f, P)^2 in [0, sigma_w,f^2], d(A^f, P + S)^2 in sigma_w,f^2 (sigma_zeta,f^2 -+ |gamma_zeta^f|) / 2, P_h^f at least B (sigma_zeta,f^2 - |gamma_zeta^f|) / (B (sigma_zeta,f^2 - |gamma_zeta^f|) + 2 sigma_w,f^2) and at most 1; |gamma_zeta^f| from `prop:phase-moments` at the mean length.'''
    lo, hi, count, fewest = bins
    edges = np.linspace(lo, hi, int(count) + 1)
    levels = {'var': (25, 50, 75), 'ratio': (25, 50, 75), 'dist': (25, 50, 75), 'ph': (25, 50, 75), 'dist_lo': (50,), 'dist_hi': (50,), 'ph_lo': (50,), 'ph_approx': (50,), 'fraction': (50,)}
    out: dict = {'models': {}}
    pool: dict = {k: [] for k in ('x', *levels)}
    positive = lambda a: np.where(a > 0, a, np.nan)
    for m, p in per_model.items():
        v = np.stack([p['var_p'], p['var_s'], p['var_e']])
        B = positive(p['w2'] + p['sigma_w2'])
        sz = np.broadcast_to(p['sigma_zeta2'], B.shape)
        gz = np.broadcast_to(pseudo(p['theta'], p['length']), B.shape)
        sw = p['sigma_w2'] / B
        dist = np.stack([v[1] + v[2], v[0] + v[2], v[2]])
        q = {'fraction': v / positive(v.sum(0)), 'ratio': v / positive(bounds(p)), 'var': v / B, 'dist': dist / B, 'ph': dist[1] / positive(dist[0] + dist[1])}
        q['dist_lo'] = np.stack([np.zeros_like(sw), (sz - gz) / 2, sw * (sz - gz) / 2])
        q['dist_hi'] = np.stack([sw, (sz + gz) / 2, sw * (sz + gz) / 2])
        q['ph_lo'] = (sz - gz) / positive(sz - gz + 2 * sw)
        q['ph_approx'] = sz / positive(sz + sw)
        out['models'][m] = {'theta': p['theta'], 'fraction_q50': np.nanquantile(q['fraction'], 0.5, axis=1), 'var_q50': np.nanquantile(q['var'], 0.5, axis=1)}
        pool['x'].append(np.broadcast_to(np.log10(p['turns']), B.shape).ravel())
        for k in levels:
            pool[k].append(q[k].reshape(-1, B.size) if q[k].ndim == 3 else q[k].reshape(1, -1))
    which = np.digitize(np.concatenate(pool['x']), edges) - 1
    kept = [k for k in range(edges.size - 1) if (which == k).sum() >= fewest]
    length = next(iter(per_model.values()))['length']
    out['pooled'] = {'theta': np.array([2 * np.pi * 10 ** ((edges[k] + edges[k + 1]) / 2) / (length - 2) for k in kept])}
    for key, ls in levels.items():
        a = np.concatenate(pool[key], 1)
        qs = np.stack([np.nanquantile(a[:, which == k], [l / 100 for l in ls], axis=1) for k in kept], -1) if kept else np.empty((len(ls), a.shape[0], 0))
        for i, l in enumerate(ls):
            out['pooled'][f'{key}_q{l}'] = qs[i] if a.shape[0] > 1 else qs[i][0]
    return out


def budget(by_length: dict[int, dict], targets: list[float]) -> dict:
    '''One model and task at several lengths (lengths), the planes (0-based indices) whose turns at the shortest length are the closest, in log scale, to targets (planes): per length the turns, the shares of the head-mean budget |w~^f|^2 + sigma_w,f^2 of Var(s^f), Var(p^f), Var(eps^f) and the rest (share_s, share_p, share_e, share_rest; the rest is (mu^f)^2 plus what the real part loses), Phi^f = share_p + share_e (phi) and the interval (sigma_zeta,f^2 -+ |gamma_zeta^f|) / 2 of `cor:context-length` (lo, hi), with sigma_zeta,f^2 averaged over prompts and |gamma_zeta^f| at the mean length.'''
    lengths = sorted(by_length)
    turns0 = by_length[lengths[0]]['turns']
    idx = sorted({int(np.argmin(abs(np.log(turns0 / t)))) for t in targets}, key=lambda i: turns0[i])
    out: dict = {'planes': np.array(idx), 'lengths': np.array(lengths), 'by_length': {}}
    for L in lengths:
        p = by_length[L]
        h = head_mean(p)
        B = h['w2'] + h['sigma_w2']
        sz, gz = p['sigma_zeta2'][idx], pseudo(p['theta'], p['length'])[idx]
        sh = {k: (h[f'var_{k}'] / B)[idx] for k in 'spe'}
        out['by_length'][str(L)] = {'turns': p['turns'][idx], **{f'share_{k}': v for k, v in sh.items()}, 'share_rest': 1 - sh['s'] - sh['p'] - sh['e'], 'phi': sh['p'] + sh['e'], 'lo': (sz - gz) / 2, 'hi': (sz + gz) / 2}
    return out


def limit(p: dict) -> dict:
    '''`cor:long-contexts`, item 1, on one case of one model, per non-sink head and plane the turns, sigma_zeta2 and the distance |P^f - lim| between the plane positional ratio P^f = (Var p + Var eps) / (Var p + Var s + 2 Var eps) and its limit lim = (|w~^f|^2 + sigma_w,f^2) / (|w~^f|^2 + 2 sigma_w,f^2) (error).'''
    pe, se = p['var_p'] + p['var_e'], p['var_s'] + p['var_e']
    limit_ratio = (p['w2'] + p['sigma_w2']) / (p['w2'] + 2 * p['sigma_w2'])
    error = abs(pe / (pe + se) - limit_ratio)
    return {**{k: np.broadcast_to(p[k], error.shape).ravel() for k in ('turns', 'sigma_zeta2')}, 'error': error.ravel()}


def limit_medians(d: dict, F: int) -> dict:
    '''The rows of limit reduced to one value per plane: its turns and the median of the error over the non-sink heads.'''
    return {'turns': d['turns'][:F], 'error': np.median(d['error'].reshape(-1, F), axis=0)}


def limit_stats(limits: dict[str, dict], lengths: list[int], fast: float, bins: list[float]) -> dict:
    '''Per length N, pooled over the models and the cases of that length (rows of limit): over the fast planes (sigma_zeta,f^2 > fast), their number (n) and the median of the error (median_error); over every plane, in bins of log10 of the turns (bins: lowest and highest edge, number of bins, fewest planes in a kept bin), the geometric centre of each kept bin (turns) and the median of the error in it (median).'''
    lo, hi, count, fewest = bins
    edges = np.logspace(lo, hi, int(count) + 1)
    out = {}
    for L in lengths:
        rows = [d for m in limits.values() for c, d in m.items() if c.endswith(f'_{L}')]
        if not rows:
            continue
        t, err, sz = (np.concatenate([d[k] for d in rows]) for k in ('turns', 'error', 'sigma_zeta2'))
        which = np.digitize(t, edges)
        kept = [i for i in range(1, edges.size) if (which == i).sum() >= fewest]
        out[str(L)] = {'n': int((sz > fast).sum()), 'median_error': float(np.median(err[sz > fast])) if (sz > fast).any() else float('nan'), 'turns': np.array([np.sqrt(edges[i - 1] * edges[i]) for i in kept]), 'median': np.array([np.median(err[which == i]) for i in kept])}
    return out


def plane_summary(cfg: dict, exp: Path) -> dict:
    '''The plane summaries: theta (per model); zones (per model and phase case, the mean prompt length and fast_covariance_median) and zone_context (per phase case, the mean over models of the context positions T - 1, rounded, and whether every model has the same); covariance (per phase case, phase_covariance of the main model at its mean length); bounds (bound_mosaic of the main model on the plane case); fractions (on the plane case, with its mean length); budget (budget of the main model on budget_task at the long lengths); limit (limit_medians of every model on every case of the long lengths) and limit_stats (over every head and plane of limit).'''
    f, fast = cfg['figures'], cfg['slow_fast'][1]
    main, names = f['main_model'], cases(cfg['tasks'])
    load = lambda m, c: planes(d) if (d := read(exp, m, c)) is not None else None
    out: dict = {'theta': {}, 'zones': {}, 'zone_context': {}, 'covariance': {}, 'limit': {}}
    text = {m: p for m in cfg['models'] if (p := load(m, f['plane_case'])) is not None}
    for m, p in text.items():
        out['theta'][m] = p['theta']
        out['zones'][m] = {c: {'length_mean': q['length'], 'fast_covariance_median': fast_covariance_median(q['theta'], q['length'], fast)} for c in f['phase_cases'] if (q := load(m, c)) is not None}
        out['limit'][m] = {c: limit(q) for c, (_, n) in names.items() if n in f['long'] and (q := load(m, c)) is not None}
    for c in f['phase_cases']:
        if ns := [int(round(z[c]['length_mean'])) - 2 for z in out['zones'].values() if c in z]:
            out['zone_context'][c] = {'positions': int(round(np.mean(ns))), 'same': len(set(ns)) == 1}
        if c in out['zones'].get(main, {}):
            out['covariance'][c] = phase_covariance(out['theta'][main], out['zones'][main][c]['length_mean'])
    if main in text:
        out['bounds'] = bound_mosaic(text[main], f['bound_planes'])
        by_length = {n: p for n in f['long'] if (p := load(main, f"{f['budget_task']}_{n}")) is not None}
        if len(by_length) >= 2:
            out['budget'] = {'model': main, 'task': f['budget_task'], **budget(by_length, f['budget_turns'])}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out['fractions'] = {'length_mean': next(iter(text.values()))['length'], **fractions(text, f['turn_bins']['fractions'])} if text else {}
    out['limit_stats'] = limit_stats(out['limit'], f['long'], fast, f['turn_bins']['long'])
    out['limit'] = {m: {c: limit_medians(d, out['theta'][m].size) for c, d in by_case.items()} for m, by_case in out['limit'].items()}
    return out
