'''The calibration pass on texts that later experiments read: per query, layer and head, the parts of the counterfactual matrix and the attention on the first token; per KV head and plane, the plane scores and EliteKV's greedy order; and the helpers that read it.'''
from __future__ import annotations

import time
import warnings
from collections.abc import Iterator

import numpy as np
import torch

from src.analysis import counterfactual as cf
from src.analysis import plane_scores as ps
from src.core.models import Model, stream_qk


def query_positions(T: int, queries: int) -> np.ndarray:
    '''queries positions evenly spaced from min(64, T) to T, rounded and deduplicated; the last one, T, when queries is 1.'''
    return np.array([T]) if queries == 1 else np.unique(np.linspace(min(64, T), T, queries).round().astype(int))


def _clock(m: Model) -> float:
    '''Wall-clock seconds after the model's device has finished its queued work.'''
    if m.device.type == 'cuda':
        torch.cuda.synchronize(m.device)
    return time.perf_counter()


class _Stop(Exception):
    pass


@torch.no_grad()
def layer_qk(m: Model, ids: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    '''Unrotated queries and keys (positions, H, F, 2) of one layer, from a forward pass aborted once that layer's keys are computed.'''
    got: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def on_layer(l: int, Q: torch.Tensor, K: torch.Tensor) -> None:
        if l == layer:
            got['qk'] = (Q, K)
            raise _Stop

    with stream_qk(m, on_layer):
        try:
            m.model(ids[None].to(m.device), logits_to_keep=1)
        except _Stop:
            pass
    return got['qk']


@torch.no_grad()
def elitekv_orders(m: Model, windows: list[torch.Tensor], start: int, block: int = 256) -> tuple[np.ndarray, float, float]:
    '''EliteKV's greedy order of the planes of every KV head, shape (L, KV, F): the L1 distance summed over the query heads of the KV head and all causal pairs (r >= start, s <= r) of every window. The removal matrices are rebuilt per row block at every greedy step, so at most (G, F, block, T) floats are in memory. Returns the order, extraction seconds and scoring seconds.'''
    g = m.geometry
    L, KV, G, F = g.n_layers, g.n_kv_heads, g.groups, g.n_freqs
    order = np.zeros((L, KV, F), int)
    extraction = scoring = 0.0
    for layer in range(L):
        t0 = _clock(m)
        qk = [layer_qk(m, ids, layer) for ids in windows]
        t1 = _clock(m)
        extraction += t1 - t0
        for h in range(KV):
            heads = slice(h * G, (h + 1) * G)

            def pieces() -> Iterator[torch.Tensor]:
                for Q, K in qk:
                    T = Q.shape[0]
                    for a in range(start, T, block):
                        b = min(T, a + block)
                        yield ps.removal_matrices(m, Q[:b, heads], K[:b, heads], a)

            order[layer, h] = ps.elitekv_order(pieces, F).numpy()
        scoring += _clock(m) - t1
        qk.clear()
    return order, extraction, scoring


@torch.no_grad()
def calibrate(m: Model, windows: list[torch.Tensor], queries: int, elitekv_from: int | None = None) -> dict[str, np.ndarray]:
    '''Per query (query_positions of each window), layer and head, arrays (n queries, L, H): var_s, var_p, var_e; sink (attention on position 0); r (query positions). scores: the plane scores (L, KV, F), averaged over windows and queries (norm, already a mean over the tokens of a window, over windows only) and summed over the query heads of each KV head, cost being the diagonal of gamma; gamma: the matrix Gamma (L, KV, F, F) of `prop:removal-cost`, item 3, averaged and summed the same way, so that sum_(f, g in U) gamma[l, kv, f, g] is the exact cost of removing the planes U of that KV head; elitekv_order when elitekv_from is given (cost quadratic in the window length). seconds: wall-clock cost of parts (which give variance and bound), observed (mkl), norm, cost (gamma) and elitekv; all exclude forward passes. elitekv_extraction times the extra forward passes separately. Also theta, n_kv, tokens and queries.'''
    g = m.geometry
    F, G = g.n_freqs, g.groups
    per_query = ('var_s', 'var_p', 'var_e', 'sink')
    rows: dict[str, list] = {k: [] for k in (*per_query, 'r')}
    acc = {k: np.zeros((g.n_layers, g.n_heads, F)) for k in ('norm', 'cost', *ps.QUERY_SCORES)}
    gamma = np.zeros((g.n_layers, g.n_heads, F, F))
    seconds = {'parts': 0.0, 'observed': 0.0, 'norm': 0.0, 'cost': 0.0}
    for ids in windows:
        T = len(ids) - 1
        qs = query_positions(T, queries)
        cur = {k: np.zeros((len(qs), g.n_layers, g.n_heads)) for k in per_query}

        def on_layer(layer: int, Q: torch.Tensor, K: torch.Tensor) -> None:
            t0 = _clock(m)
            acc['norm'][layer] += ps.norm_score(Q, K).cpu().numpy()
            seconds['norm'] += _clock(m) - t0
            for i, r in enumerate(qs):
                r = int(r)
                t0 = _clock(m)
                f = cf.factors(m, Q[r], K, r)
                P = cf.parts(f)
                seconds['parts'] += _clock(m) - t0
                t0 = _clock(m)
                Gm = cf.removal_gram(f).cpu().numpy() / len(qs)
                gamma[layer] += Gm
                acc['cost'][layer] += Gm.diagonal(0, -2, -1)
                seconds['cost'] += _clock(m) - t0
                for k in ('var_s', 'var_p', 'var_e'):
                    cur[k][i, layer] = P[k].cpu().numpy()
                cur['sink'][i, layer] = torch.softmax(cf.row_logits(m, Q[r], K, r).double(), -1)[:, 0].cpu().numpy()
                t0 = _clock(m)
                for k, v in ps.scores_at_query(m, Q, K, r, P).items():
                    acc[k][layer] += v.cpu().numpy() / len(qs)
                seconds['observed'] += _clock(m) - t0

        with stream_qk(m, on_layer):
            m.model(ids[None].to(m.device), logits_to_keep=1)
        for k in cur:
            rows[k].append(cur[k])
        rows['r'].append(qs)
    out: dict = {k: np.concatenate(v) for k, v in rows.items()}
    out['scores'] = {k: (v / len(windows)).reshape(g.n_layers, g.n_kv_heads, G, F).sum(2) for k, v in acc.items()}
    out['gamma'] = (gamma / len(windows)).reshape(g.n_layers, g.n_kv_heads, G, F, F).sum(2)
    if elitekv_from is not None:
        out['elitekv_order'], seconds['elitekv_extraction'], seconds['elitekv'] = elitekv_orders(m, windows, elitekv_from)
    out.update(seconds=seconds, theta=g.theta().numpy(), n_kv=g.n_kv_heads, tokens=len(windows[0]), queries=queries)
    return out


def head_table(cal: dict) -> dict[str, np.ndarray]:
    '''Per layer and query head (L, H): positional ratio and interaction share (variances averaged over queries first) and mean attention on the first token.'''
    s, p, e = (np.asarray(cal[k], float).mean(0) for k in ('var_s', 'var_p', 'var_e'))
    return {'ratio': cf.positional_ratio(s, p, e), 'interaction': e / (s + p + e), 'sink': np.asarray(cal['sink'], float).mean(0)}


def kv(x: np.ndarray, n_kv: int, skip: np.ndarray, empty: float) -> np.ndarray:
    '''Per-KV-head maximum (flat, layer * n_kv + head) of an (L, H) array over the query heads of each group, ignoring those in skip (empty when all are skipped).'''
    L, H = x.shape
    g = np.where(skip, np.nan, x).reshape(L, n_kv, H // n_kv)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        r = np.nanmax(g, -1)
    return np.where(np.isnan(r), empty, r).ravel()
