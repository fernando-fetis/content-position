'''The measurement of one prompt: one forward pass gives, at its last token and per layer and head, the variances of the parts of the counterfactual matrix (`def:components`, `prop:plane-closed-forms`), the deviations of Urrutia et al. (`def:deviations`) and the attention on the first token; and the per-head tables of a stack of measurements.'''
from __future__ import annotations

import numpy as np
import torch

from src.analysis import counterfactual as cf
from src.core.models import Model, stream_qk
from src.utils.stats import spearman

HEAD = ('var_s', 'var_p', 'var_e', 'd_pos', 'd_sym')
ENDS = ('ends_var_s', 'ends_var_p', 'ends_var_e')  # the head variances over the positions 0, ..., T
PLANE = ('plane_var_s', 'plane_var_p', 'plane_var_e', 'plane_w2', 'plane_sigma_w2')


@torch.no_grad()
def measure(m: Model, ids: torch.Tensor) -> dict:
    '''One forward pass; the query is the last token, T = len(ids) - 1, and the context the positions 1, ..., T - 1. Per layer and head (L, H): the HEAD keys in squared logits, the ENDS keys (var_s, var_p, var_e with the matrix over the positions 0, ..., T) and sink, the attention on the first token; per layer, head and plane (L, H, F): the PLANE keys (squared logits, d_h^-1 times those of the planes of `prop:plane-closed-forms`); sigma_zeta2 (F,); length, T + 1.'''
    g, T = m.geometry, len(ids) - 1
    head = {k: np.zeros((g.n_layers, g.n_heads)) for k in (*HEAD, *ENDS, 'sink')}
    plane = {k: np.zeros((g.n_layers, g.n_heads, g.n_freqs)) for k in PLANE}
    out: dict = {}

    def on_layer(layer: int, Q: torch.Tensor, K: torch.Tensor) -> None:
        P = cf.parts(cf.factors(m, Q[T], K, T))
        for k in HEAD:
            head[k][layer] = P[k].cpu().numpy()
        E = cf.parts(cf.factors(m, Q[T], K, T, ends=True))
        for k in ENDS:
            head[k][layer] = E[k.removeprefix('ends_')].cpu().numpy()
        head['sink'][layer] = cf.attention(m, Q[T], K, T)[:, 0].cpu().numpy()
        for k in PLANE:
            plane[k][layer] = P[k].cpu().numpy()
        out['sigma_zeta2'] = P['sigma_zeta2'].cpu().numpy()

    with stream_qk(m, on_layer):
        m.model(ids[None].to(m.device), logits_to_keep=1)
    return {**head, **plane, **out, 'length': T + 1}


def stack(rows: list[dict]) -> dict:
    '''The measurements of one case stacked over prompts: head.<key> (prompts, L, H) and plane.<key> (prompts, L, H, F) in float32, sigma_zeta2 (prompts, F) and length (prompts,).'''
    st = lambda k: np.stack([r[k] for r in rows])
    return {'head': {k: st(k).astype(np.float32) for k in (*HEAD, *ENDS, 'sink')}, 'plane': {k: st(k).astype(np.float32) for k in PLANE}, 'sigma_zeta2': st('sigma_zeta2'), 'length': st('length')}


def head_table(d: dict) -> dict[str, np.ndarray]:
    '''Per layer and head of a stacked case, from the variances averaged over prompts: P_h(D) (ratio) and b_h(D) (behavior, coordinates Var p, Var s, Var eps; `def:behavior`); the mean attention on the first token (sink) and whether it is at most SINK (non_sink, the heads of cal(H)(D)).'''
    mean = lambda k: np.asarray(d['head'][k], float).mean(0)
    s, p, e = mean('var_s'), mean('var_p'), mean('var_e')
    return {'ratio': cf.positional_ratio(s, p, e), 'behavior': np.stack([p, s, e], -1) / (s + p + e)[..., None], 'sink': mean('sink'), 'non_sink': mean('sink') <= cf.SINK}


def split_half(d: dict, keep: np.ndarray, n_split: int, seed: int) -> float:
    '''rho_intra(D) of `sec:consistency`, estimated as the mean over n_split uniform random halves of the prompts of the Spearman correlation, over the heads in keep, between the positional ratios of the two halves.'''
    rng, E = np.random.default_rng(seed), d['head']['var_s'].shape[0]
    ratio = lambda idx: cf.positional_ratio(*(np.asarray(d['head'][k], float)[idx].mean(0) for k in ('var_s', 'var_p', 'var_e')))
    vals = []
    for _ in range(n_split):
        perm = rng.permutation(E)
        vals.append(spearman(ratio(perm[:E // 2])[keep], ratio(perm[E // 2:])[keep]))
    return float(np.nanmean(vals))
