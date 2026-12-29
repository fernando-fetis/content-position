'''The summaries of 01_measure about whole heads, from the raw results (measure.stack) and head tables (measure.head_table) of the cases of one model, and the aggregation over planes pooled over models. Variances are averaged over prompts before any ratio.'''
from __future__ import annotations

import numpy as np

from src.analysis import counterfactual as cf
from src.analysis import phases
from src.utils.stats import spearman

from measure import split_half


def length_groups(cases: dict[str, tuple[str, int]]) -> dict[str, list[str]]:
    '''The cases of each length N, cal(D)_N, by increasing N.'''
    return {str(n): [c for c, (_, k) in cases.items() if k == n] for n in sorted({n for _, n in cases.values()})}


def pseudo(theta: np.ndarray, length: float) -> np.ndarray:
    '''|gamma_zeta^f| = |delta_n(2 theta_f) - delta_n(theta_f)^2| (`prop:phase-moments`) on the n = T - 1 context positions of a prompt of this length (T + 1 tokens, rounded).'''
    return phases.pseudo(np.asarray(theta, float), int(round(length)) - 2)


def turns(theta: np.ndarray, length: float) -> np.ndarray:
    '''v_(T-1)(theta_f) = (T - 1) theta_f / 2 pi, with T - 1 = length - 2.'''
    return (length - 2) * np.asarray(theta, float) / (2 * np.pi)


def case_summary(d: dict, h: dict, threshold: float) -> dict:
    '''One case of one model: per head P_h(D) and b_h(D) (`def:behavior`) and whether it is in cal(H)(D); the mean prompt length; over cal(H)(D), the median of b_h(D)_3 and the fraction of heads with b_h(D)_3 above threshold (interaction); per plane (plane) the turns and Phi^f(D) = (Var(p^f) + Var(eps^f)) / (|w~^f|^2 + sigma_w,f^2) of `sec:context-length`, each averaged over the prompts and the heads of cal(H)(D), and phi_excess, the largest excess over the planes of Phi^f(D) over the interval (sigma_zeta,f^2 -+ |gamma_zeta^f|) / 2 of `cor:context-length`, with both endpoints weighted by each prompt’s mean budget (nonpositive when every plane is inside it).'''
    keep = h['non_sink']
    mean = lambda k: np.asarray(d['plane'][f'plane_{k}'], float)[:, keep].mean((0, 1))
    length, theta = float(np.mean(d['length'])), np.asarray(d['theta'], float)
    phi = (mean('var_p') + mean('var_e')) / (mean('w2') + mean('sigma_w2'))
    weights = sum(np.asarray(d['plane'][k], float)[:, keep].mean(1) for k in ('plane_w2', 'plane_sigma_w2'))
    sz = np.average(d['sigma_zeta2'], axis=0, weights=weights)
    gz = np.average([pseudo(theta, t) for t in d['length']], axis=0, weights=weights)
    b3 = h['behavior'][..., 2][keep]
    return {'heads': {'ph': h['ratio'], 'behavior': h['behavior']}, 'non_sink': keep, 'length_mean': length, 'interaction': {'median': float(np.median(b3)), 'above': float((b3 > threshold).mean())} if b3.size else {'median': float('nan'), 'above': float('nan')}, 'plane': {'turns': turns(theta, length), 'phi': phi, 'phi_excess': float(np.maximum((sz - gz) / 2 - phi, phi - (sz + gz) / 2).max())}}


def deviation_summary(d: dict, h: dict) -> dict:
    '''The deviations of Urrutia et al. (`def:deviations`), averaged over prompts before any ratio: per head the normalized behavior D_sym(D) / (D_pos(D) + D_sym(D)) (measure); over cal(H)(D), its Spearman correlation with P_h(D), the fraction of heads that the two place on opposite sides of 1/2, and the largest distance of P_h(D) to 1/2 among those.'''
    pos, sym = (np.asarray(d['head'][k], float).mean(0) for k in ('d_pos', 'd_sym'))
    keep, ratio, normalized = h['non_sink'], h['ratio'], sym / (pos + sym)
    opposite = ((ratio > 0.5) != (normalized > 0.5)) & keep
    return {'measure': normalized, 'spearman': spearman(ratio[keep], normalized[keep]), 'opposite_sides': float(opposite[keep].mean()), 'opposite_distance': float(abs(ratio[opposite] - 0.5).max()) if opposite.any() else 0.0}


def ends(d: dict, h: dict) -> float:
    '''The Spearman correlation, over cal(H)(D), between P_h(D) over the context positions 1, ..., T - 1 and P_h(D) with the matrix over the positions 0, ..., T, variances averaged over prompts first.'''
    s, p, e = (np.asarray(d['head'][f'ends_{k}'], float).mean(0) for k in ('var_s', 'var_p', 'var_e'))
    keep = h['non_sink']
    return spearman(h['ratio'][keep], cf.positional_ratio(s, p, e)[keep])


def length_indicators(R: np.ndarray, S: np.ndarray, names: list[str], groups: dict[str, list[str]], thr: float) -> dict:
    '''The indicators of `sec:consistency` per length N with at least two cases, from the ratios R (cases, heads) and their Spearman correlations S (cases, cases), rows in the order of names: spearman_mean, the mean of rho_inter over the pairs of distinct cases of cal(D)_N; eta2, Var_h(E_D[P_h(D)]) / Var_(h,D)(P_h(D)); sd_median, sigma_task, the median over the heads of the standard deviation of P_h(D) over cal(D)_N; same_class, c_class, the fraction of the heads whose class (positional above thr, symbolic below 1 - thr, mixed otherwise) is the same in every case of cal(D)_N. Variances and standard deviations are population ones, under the uniform laws of h and D.'''
    out = {}
    for g, members in groups.items():
        idx = [names.index(c) for c in members]
        if len(idx) < 2:
            continue
        r = R[idx]
        cls = np.where(r > thr, 2, np.where(r < 1 - thr, 0, 1))
        out[g] = {'spearman_mean': float(S[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()), 'eta2': float(r.mean(0).var() / r.var()), 'sd_median': float(np.median(r.std(0))), 'same_class': float((cls == cls[:1]).all(0).mean())}
    return out


def format_correlations(S: np.ndarray, names: list[str], groups: dict[str, list[str]]) -> dict:
    '''Per length N with text and at least two list tasks, the mean of rho_inter over the pairs of distinct list tasks of cal(D)_N (lists) and over the pairs of a list task and text (lists_text), from S as in length_indicators.'''
    out = {}
    for g, members in groups.items():
        text = [names.index(c) for c in members if c.startswith('text_')]
        lists = [names.index(c) for c in members if not c.startswith('text_')]
        if text and len(lists) > 1:
            out[g] = {'lists': float(S[np.ix_(lists, lists)][np.triu_indices(len(lists), 1)].mean()), 'lists_text': float(S[np.ix_(lists, text)].mean())}
    return out


def consistency(raw: dict[str, dict], tables: dict[str, dict], groups: dict[str, list[str]], cfg: dict) -> dict:
    '''The stability and consistency of P_h for one model (`sec:consistency`) over cal(H)^*, the heads of cal(H)(D) for every case D: common, the fraction of the heads in it, and non_sink, the fraction in cal(H)(D) per case; ph, P_h(D) of the heads of cal(H)^* (cases, heads) in the order of cases, and its mean per case (ph_mean); split_half, rho_intra(D) per case; spearman, rho_inter(D_1, D_2) between every pair of cases; per length N, length_indicators (groups) and format_correlations (formats). sink_thresholds repeats common, the fraction of sink heads per case (sink), split_half and groups with each of the other sink thresholds of the config.'''
    names, thr = list(raw), cfg['ratio_threshold']

    def stability(non_sink: dict[str, np.ndarray]) -> dict:
        keep = np.logical_and.reduce(list(non_sink.values()))
        R = np.stack([tables[c]['ratio'][keep] for c in names])
        S = np.array([[spearman(a, b) for b in R] for a in R])
        return {'common': float(keep.mean()), 'ph': R, 'split_half': np.array([split_half(raw[c], keep, cfg['n_split'], cfg['seed']) for c in names]), 'spearman': S, 'groups': length_indicators(R, S, names, groups, thr)}

    base = stability({c: tables[c]['non_sink'] for c in names})
    others = {}
    for t in cfg['sink_thresholds']:
        non_sink = {c: tables[c]['sink'] <= t for c in names}
        r = stability(non_sink)
        others[str(t)] = {'common': r['common'], 'sink': {c: float(1 - k.mean()) for c, k in non_sink.items()}, 'split_half': r['split_half'], 'groups': r['groups']}
    return {'cases': names, **base, 'non_sink': {c: float(h['non_sink'].mean()) for c, h in tables.items()}, 'ph_mean': dict(zip(names, base['ph'].mean(1).tolist())), 'formats': format_correlations(base['spearman'], names, groups), 'sink_thresholds': others}


def cross_terms(d: dict, keep: np.ndarray) -> dict:
    '''`prop:plane-aggregation` on one case, over the heads in keep, from variances averaged over prompts: Theta_S = d(A, S)^2 / (d_h^-1 sum_f d(A^f, S)^2) and Theta_P = d(A, P)^2 / (d_h^-1 sum_f d(A^f, P)^2), with d(., S)^2 = Var p + Var eps and d(., P)^2 = Var s + Var eps; and the mean prompt length.'''
    head = lambda k: np.asarray(d['head'][k], float).mean(0)
    plane = lambda k: np.asarray(d['plane'][f'plane_{k}'], float).sum(-1).mean(0)
    theta_S = (head('var_p') + head('var_e')) / (plane('var_p') + plane('var_e'))
    theta_P = (head('var_s') + head('var_e')) / (plane('var_s') + plane('var_e'))
    return {'theta_S': theta_S[keep], 'theta_P': theta_P[keep], 'length': float(np.mean(d['length']))}


def aggregation(rows: dict[str, list[dict]]) -> dict:
    '''Per length N, pooled over the models and the cases of cal(D)_N (rows of cross_terms): the mean prompt length over those cases, Theta_S and Theta_P of every head and their quartiles (25, 50 and 75%).'''
    out = {}
    for g, r in rows.items():
        if r:
            x = {k: np.concatenate([v[k] for v in r]) for k in ('theta_S', 'theta_P')}
            out[g] = {'length': float(np.mean([v['length'] for v in r])), **x, 'quartiles': {k: np.quantile(v, [0.25, 0.5, 0.75]) for k, v in x.items()}}
    return out
