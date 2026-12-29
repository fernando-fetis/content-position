'''The plans of 04_planes, from 01_measure's calibration: the planes each rule of `tab:rules` keeps in every KV head (partial RoPE), their global and per-layer allocations (`sec:allocation`), and the KV heads and layers each rule of `sec:heads-layers` derotates entirely.'''
from __future__ import annotations

import numpy as np

from src.analysis import counterfactual as cf
from src.analysis import phases
from src.analysis.calibration import head_table, kv, query_positions
from src.analysis.plane_scores import kept, order_score, per_layer_mask
from src.core.models import Model
from src.utils.results import EXPERIMENTS, read

SCORED = ('norm', 'mkl', 'bound', 'variance', 'cost')  # rules with a per-plane score in the calibration; EliteKV's comes from its order
ALLOCATIONS = ('global', 'per_layer')  # rules that allocate the rotated planes unevenly over the KV heads with the variance score


def derived(rule: str) -> bool:
    '''Whether a rule's masks are rebuilt from the stored scores (plane_masks) instead of stored in the selection: the allocations global and per_layer, and global_<s>, per_layer_<s> (the same allocations with score s) and quota_<s> (the per_layer quotas of the variance score, with the planes of each KV head chosen by s).'''
    return rule in ALLOCATIONS or rule.startswith(('global_', 'per_layer_', 'quota_'))


def calibration(cfg: dict, name: str, tokens: int) -> dict:
    '''01_measure's calibration pass of a model at tokens.'''
    cal = read(EXPERIMENTS / cfg['calibration_experiment'], name, f'calibration_{tokens}')
    if cal is None:
        raise SystemExit(f'{name}: no calibration_{tokens} in {cfg["calibration_experiment"]}; run it first')
    return cal


def count_at(f: float, n: int) -> int:
    '''max(1, round(f n)): the planes a KV head keeps at fraction f (n = F), or the KV heads or layers a plan derotates.'''
    return max(1, round(f * n))


def mean_sigma_zeta2(theta: np.ndarray, r: np.ndarray) -> np.ndarray:
    '''Per plane, the mean over the query positions r of sigma_zeta,f^2 on the r - 1 context positions of each.'''
    return np.mean([phases.variance(theta, int(x) - 1) for x in np.asarray(r)], 0)


def transported_scores(theta: np.ndarray, bound: np.ndarray, short: dict, targets: set[int]) -> dict[int, np.ndarray]:
    '''The short calibration transported to windows of T tokens, for T in targets, with only the query grid and the frequencies: half the budget (the bound score over the mean sigma_zeta,f^2 of the short calibration) times the mean sigma_zeta,f^2 over the query grid of a window of T tokens (`cor:context-length`).'''
    budget = np.asarray(bound, float) / mean_sigma_zeta2(theta, short['r'])
    return {T: 0.5 * budget * mean_sigma_zeta2(theta, query_positions(T - 1, int(short['queries']))) for T in targets}


def quadratic_order(gamma: np.ndarray) -> np.ndarray:
    '''Per KV head, a greedy order of the planes for the full quadratic cost of `prop:removal-cost`, item 3, as a score (F minus the step): starting with every plane removed, each step keeps the removed plane whose return lowers the exact cost C(U) = sum_(f, g in U) Gamma_fg the most, 2 sum_(g in U) Gamma_fg - Gamma_ff. Greedy, not the minimum of the quadratic problem; nested across fractions.'''
    gamma = np.asarray(gamma, float)
    L, KV, F, _ = gamma.shape
    score = np.zeros((L, KV, F))
    for l in range(L):
        for h in range(KV):
            G, out = gamma[l, h], np.ones(F, bool)
            for step in range(F):
                gain = np.where(out, 2 * G[:, out].sum(1) - np.diag(G), -np.inf)
                f = int(np.argmax(gain))
                out[f], score[l, h, f] = False, F - step
    return score


def selection(cfg: dict, m: Model) -> dict:
    '''kept.<rule>_<f>: the mask (layers, KV heads, F) of the planes each rule but the derived ones keeps at every fraction; scores: the per-plane scores of every scored rule (variance_<T>: the variance score calibrated at T tokens; transported_<T>: the short calibration transported to T tokens; quadratic: the greedy order of the full quadratic cost) and EliteKV's order as a score; theta; gamma, the matrix Gamma of the calibration (exact costs); seconds: the cost of the scores in each calibration pass.'''
    cals = {t: calibration(cfg, m.name, t) for t in [cfg['calibration_tokens'], *cfg['long_calibration_tokens']]}
    cal, F = cals[cfg['calibration_tokens']], m.geometry.n_freqs
    theta = m.geometry.theta().numpy()
    scores = {**{k: cal['scores'][k] for k in SCORED}, **{f'variance_{t}': cals[t]['scores']['variance'] for t in cfg['long_calibration_tokens']}}
    scores |= {f'transported_{T}': s for T, s in transported_scores(theta, scores['bound'], cal, set(cfg['long_calibration_tokens'])).items()}
    scores['quadratic'] = quadratic_order(cal['gamma'])
    masks = {f'{r}_{f}': kept({**scores, 'elitekv_order': cal['elitekv_order']}, r, count_at(f, F), F) for r in cfg['rules'] if not derived(r) for f in cfg['fractions']}
    return {'kept': masks, 'theta': theta, 'scores': {**scores, 'elitekv': order_score(cal['elitekv_order'])}, 'gamma': cal['gamma'], 'seconds': {str(t): c['seconds'] for t, c in cals.items()}}


def plane_masks(cfg: dict, sel: dict) -> dict[str, np.ndarray]:
    '''Every plane mask (layers, KV heads, F) by <rule>_<f>: the stored ones of the selection; for the derived rules of cfg['rules'] (derived), global_<f>, the planes of largest variance score over the whole model, as many as the other rules keep in all; per_layer_<f>, as many allocated by layer (per_layer_mask); global_<s>_<f> and per_layer_<s>_<f>, the same with score s; quota_<s>_<f>, the per-layer quotas of per_layer_<f>, filled in each KV head with the planes of largest s (high: the fastest; elitekv: its order).'''
    masks = {k: np.asarray(v, bool) for k, v in sel['kept'].items()}
    variance = np.asarray(sel['scores']['variance'], float)
    L, KV, F = variance.shape
    fastest = np.broadcast_to(F - np.arange(F, dtype=float), variance.shape)
    score = lambda s: fastest if s == 'high' else np.asarray(sel['scores'][s], float)
    for r in (r for r in cfg['rules'] if derived(r)):
        for f in cfg['fractions']:
            k = count_at(f, F)
            if r.startswith('quota_'):
                masks[f'{r}_{f}'] = per_layer_mask(variance, k, score(r.removeprefix('quota_')))
            elif r.startswith('per_layer'):
                masks[f'{r}_{f}'] = per_layer_mask(score(r.removeprefix('per_layer').lstrip('_') or 'variance'), k)
            else:
                x = score(r.removeprefix('global').lstrip('_') or 'variance')
                masks[f'{r}_{f}'] = np.isin(np.arange(x.size), np.argsort(-x.ravel(), kind='stable')[:k * L * KV]).reshape(x.shape)
    return masks


def chosen_heads(scores: dict[str, np.ndarray], rule: str, f: float, seed: int) -> np.ndarray:
    '''The flat KV heads (layer * n_kv + head) a rule derotates at fraction f: the lowest scores, or for random_<i> a draw fixed by (seed, i, f).'''
    n = next(iter(scores.values())).size
    k = count_at(f, n)
    if rule.startswith('random'):
        return np.sort(np.random.default_rng([seed, int(rule.split('_')[1]), int(f * 100)]).choice(n, k, replace=False))
    return np.sort(np.argsort(scores[rule], kind='stable')[:k])


def chosen_layers(layer_scores: dict[str, np.ndarray], rule: str, f: float, seed: int) -> np.ndarray:
    '''The layers a rule derotates at fraction f: variance and cost, the lowest summed position-dependent variance or exact cost (layer_scores); interleaved, every round(1 / f)-th layer; first, last; random_<i>, a draw fixed by (seed, i).'''
    L = next(iter(layer_scores.values())).size
    k = count_at(f, L)
    if rule in layer_scores:
        return np.sort(np.argsort(layer_scores[rule], kind='stable')[:k])
    if rule == 'interleaved':
        step = max(1, round(1 / f))
        return np.array([l for l in range(L) if (l + 1) % step == 0][:k], int)
    if rule == 'first':
        return np.arange(k)
    if rule == 'last':
        return np.arange(L - k, L)
    return np.sort(np.random.default_rng([seed, int(rule.split('_')[1]), 1000]).choice(L, k, replace=False))


def groups(cfg: dict, name: str) -> dict:
    '''From the calibration at calibration_tokens: head_variance, per KV head the position-dependent variance Var(p_j) + Var(eps_ij) of its query heads (averaged over the calibration queries, then summed; `prop:removal-cost`, item 1 with every plane); head_cost, per KV head the exact cost of removing every plane (`prop:removal-cost`, item 1 with every plane, chi included; the sum of its gamma); head_ph, the largest positional ratio over its non-sink query heads (a KV head loses its rotation in all of them) (inf when all are sinks, so that the ph rule derotates them last); layer_variance and layer_cost, the variance and the exact cost summed over the KV heads of each layer; heads.<rule>_<f> (flat KV heads) and layers.<rule>, what each rule derotates.'''
    cal = calibration(cfg, name, cfg['calibration_tokens'])
    n_kv = int(cal['n_kv'])
    var = (np.asarray(cal['var_p'], float) + np.asarray(cal['var_e'], float)).mean(0)  # (L, H)
    L, H = var.shape
    h = head_table(cal)
    head_variance = var.reshape(L, n_kv, H // n_kv).sum(-1).ravel()
    head_ph = kv(h['ratio'], n_kv, h['sink'] > cf.SINK, empty=np.inf)
    cost = np.asarray(cal['gamma'], float).sum((-2, -1))  # (L, KV)
    head_cost = cost.ravel()
    layer_variance, layer_cost = var.sum(-1), cost.sum(-1)
    scores = {'variance': head_variance, 'cost': head_cost, 'ph': head_ph, 'high_variance': -head_variance}
    heads = {f'{r}_{f}': chosen_heads(scores, r, f, cfg['seed']) for r in cfg['head_rules'] for f in cfg['head_fractions']}
    layers = {r: chosen_layers({'variance': layer_variance, 'cost': layer_cost}, r, cfg['layer_fraction'], cfg['seed']) for r in cfg['layer_rules']}
    return {'heads': heads, 'layers': layers, 'head_variance': head_variance, 'head_cost': head_cost, 'head_ph': head_ph, 'layer_variance': layer_variance, 'layer_cost': layer_cost, 'n_layers': L, 'n_kv': n_kv, 'n_freqs': len(cal['theta'])}


def group_mask(grp: dict, heads: np.ndarray | None = None, layers: np.ndarray | None = None) -> np.ndarray:
    '''Kept planes (layers, KV heads, F): every plane rotates except all those of the given flat KV heads or of every KV head of the given layers.'''
    out = np.ones((int(grp['n_layers']), int(grp['n_kv']), int(grp['n_freqs'])), bool)
    if heads is not None:
        out.reshape(-1, out.shape[-1])[np.asarray(heads, int)] = False
    if layers is not None:
        out[np.asarray(layers, int)] = False
    return out


def task_plans(cfg: dict) -> list[str]:
    '''The plans scored on the tasks: every plane rule of task_rules at fraction, heads_<rule> at fraction and layers_<rule> at layer_fraction.'''
    return [*cfg['task_rules'], *(f'heads_{r}' for r in cfg['head_rules']), *(f'layers_{r}' for r in cfg['layer_rules'])]


def plan_mask(cfg: dict, masks: dict[str, np.ndarray], grp: dict, plan: str) -> np.ndarray:
    '''The mask of kept planes of a plan of task_plans.'''
    if plan.startswith('heads_'):
        return group_mask(grp, heads=grp['heads'][f'{plan.removeprefix("heads_")}_{cfg["fraction"]}'])
    if plan.startswith('layers_'):
        return group_mask(grp, layers=grp['layers'][plan.removeprefix('layers_')])
    return masks[f'{plan}_{cfg["fraction"]}']
