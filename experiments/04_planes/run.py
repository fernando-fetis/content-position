'''04_planes: removing the rotation without training (`sec:removal`). The planes each rule keeps (partial RoPE) and the KV heads and layers each rule derotates entirely come from 01_measure's calibration (plans.py); the exact edit is applied, and the plans are scored by the increase of the loss on held-out text and code and, at one fraction, by the change of the answer log-likelihood on the answered prompts of the evaluated cases (`sec:accuracy`, `sec:edit-evaluation`). Results per model: selection (planes; read by 05_finetune), groups (KV heads and layers), intact, <rule> (planes), heads_<rule>, layers_<rule>, layer_<l> (the NLL of every text window), layers_measured (the same, with its layers), long_intact and long_rules (the NLL of the long_text windows, intact and per rule at fraction), answers_<plan> (per case, the answer log-likelihood and whether the answer is the most likely next token: intact on every case, every plan of task_plans on the evaluated prompts of the evaluated cases).'''
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from src.analysis import phases
from src.analysis.plane_scores import removed, removed_exact, top
from src.core.evaluation import evaluate, evaluate_answers, evaluated, task_prompts, text_windows
from src.core.models import Model, for_each_model
from src.core.partial_rope import check_partial_rope, partial_rope
from src.core.tasks import Prompt, cases, windows
from src.utils import results
from src.utils.results import figures_dir, load, per_model, read, result_path, save, write_summary
from src.utils.stats import mean_ci, spearman

from plans import ALLOCATIONS, calibration, count_at, derived, group_mask, groups, plan_mask, plane_masks, selection, task_plans, transported_scores


def answers(m: Model, path: Path, prompts: dict[str, list[Prompt]], kept: np.ndarray | None, chunk: int) -> None:
    '''evaluate_answers of the cases of prompts with the plan kept in force (None: the intact model), added to the cases path already holds; only the missing cases are computed (every case under FORCE).'''
    old = {} if results.FORCE or not path.exists() else {c: d for c, d in load(path).items() if c != 'meta'}
    new = {c: ps for c, ps in prompts.items() if c not in old}
    if path.exists() and not new:
        print(f'{path.name} holds every case, skipped', flush=True)
        return
    with nullcontext() if kept is None else partial_rope(m, kept, chunk):
        save(path, {**old, **evaluate_answers(m, new)})


def compute(cfg: dict, exp: Path) -> None:
    '''Per model: the plans, the text NLL of the intact model, of every plan and of each layer alone (at the shortest length); the answers of the intact model on every case of tasks and, on the evaluated prompts of the evaluated cases (`sec:accuracy`), of every plan of task_plans.'''
    for n in cfg['models']:
        save(result_path(exp, n, 'groups'), lambda n=n: groups(cfg, n))

    def run(m: Model) -> None:
        chunk = per_model(cfg, 'chunk', m.name)
        save(result_path(exp, m.name, 'selection'), lambda: selection(cfg, m))
        masks = plane_masks(cfg, read(exp, m.name, 'selection'))
        grp = read(exp, m.name, 'groups')
        if int(grp['n_freqs']) != m.geometry.n_freqs or int(grp['n_kv']) != m.geometry.n_kv_heads:
            raise SystemExit(f'{m.name}: the KV heads and layers of 01 do not match the model geometry')
        texts = text_windows(m, cfg)

        def edited(kept: np.ndarray, ins: dict = texts) -> dict:
            with partial_rope(m, kept, chunk):
                return evaluate(m, ins)

        save(result_path(exp, m.name, 'intact'), lambda: evaluate(m, texts))
        for r in cfg['rules']:
            save(result_path(exp, m.name, r), lambda r=r: {str(f): edited(masks[f'{r}_{f}']) for f in cfg['fractions']})
        for r in cfg['head_rules']:
            save(result_path(exp, m.name, f'heads_{r}'), lambda r=r: {str(f): edited(group_mask(grp, heads=grp['heads'][f'{r}_{f}'])) for f in cfg['head_fractions']})
        for r in cfg['layer_rules']:
            save(result_path(exp, m.name, f'layers_{r}'), lambda r=r: edited(group_mask(grp, layers=grp['layers'][r])))
        if cfg['single_layers']:
            short = {k: v for k, v in texts.items() if k[1] == min(cfg['text_tokens'])}
            for l in range(int(grp['n_layers'])):
                save(result_path(exp, m.name, f'layer_{l}'), lambda l=l: edited(group_mask(grp, layers=np.array([l])), short))
            save(result_path(exp, m.name, 'layers_measured'), lambda: (lambda idx: {'layers': idx, **edited(group_mask(grp, layers=idx))})(measured_layers(cfg, exp, m.name, int(grp['n_layers']))))
        if lt := cfg.get('long_text'):
            longs = text_windows(m, {**cfg, 'text_n': lt['n'], 'text_tokens': [lt['tokens']]})
            save(result_path(exp, m.name, 'long_intact'), lambda: evaluate(m, longs))
            save(result_path(exp, m.name, 'long_rules'), lambda: {r: edited(masks[f'{r}_{cfg["fraction"]}'], longs) for r in lt['rules']})

        prompts = task_prompts(m, cfg)
        answers(m, result_path(exp, m.name, 'answers_intact'), prompts, None, chunk)
        intact = read(exp, m.name, 'answers_intact')
        done = {c: [prompts[c][i] for i in idx] for c, idx in evaluated({c: intact[c] for c in prompts}, cfg['chance_factor'], cfg['answered_only']).items()}
        for plan in task_plans(cfg):
            answers(m, result_path(exp, m.name, f'answers_{plan}'), done, plan_mask(cfg, masks, grp, plan), chunk)

    for_each_model(cfg, cfg['models'], run)


def measured_layers(cfg: dict, exp: Path, n: str, L: int) -> np.ndarray:
    '''The layer_fraction of the layers whose derotation alone increases the loss least on measured_key (the evaluation windows themselves: an oracle baseline, not a rule from the calibration).'''
    intact = read(exp, n, 'intact')
    alone = np.array([float(increase(read(exp, n, f'layer_{l}')['text'], intact)[cfg['measured_key']].mean()) for l in range(L)])
    return np.sort(np.argsort(alone, kind='stable')[:count_at(cfg['layer_fraction'], L)])


def increase(text: dict, intact: dict) -> dict[str, np.ndarray]:
    '''Per <corpus>_<tokens>, the increase of the loss of each window, edited minus intact NLL (nats per token).'''
    return {k: np.asarray(x, float) - np.asarray(intact['text'][k], float) for k, x in text.items()}


def matching(cfg: dict, N: int) -> list[str]:
    '''The long calibration of the variance score that matches a context of N tokens: none when N is at most calibration_tokens, else variance_<T> with T the shortest long calibration of at least N tokens, or the longest one.'''
    if N <= cfg['calibration_tokens']:
        return []
    long = cfg['long_calibration_tokens']
    return [f'variance_{min([T for T in long if T >= N] or [max(long)])}']


def model_summary(cfg: dict, exp: Path, n: str) -> dict | None:
    '''Per model (None until every plane rule is done): loss_increase.<corpus>_<tokens>.<f>.<rule>, the mean increase of the loss over windows; intervals.<corpus>_<tokens>.<f>.<a - b>, for each pair of compared, the mean paired difference of the increases and its 95% BCa interval over windows; accuracy, evaluated, prompts, logprob_change, logprob_change_ci (task_summary); score_correlation.<rule>, the Spearman correlation over the planes of the model between the variance score and that of each other scored rule; share_below (share_below); seconds.elitekv_over_parts, the wall-clock cost of EliteKV's order over that of the closed-form parts in the calibration at calibration_tokens; removed_variance.<f>.<rule>, the predicted cost of each selection, the variance score summed over the planes it removes (`sec:predicted-cost`); removed_cost.<f>.<rule>, its exact cost (`prop:removal-cost`, item 3); removed_share.<f>, that of the variance rule over the variance score summed over every plane; planes, F; predicted_cost, transport, allocation, task_cost, rotation (their functions).'''
    sel, intact = read(exp, n, 'selection'), read(exp, n, 'intact')
    res = {r: d for r in cfg['rules'] if (d := read(exp, n, r)) is not None}
    if sel is None or intact is None or len(res) < len(cfg['rules']):
        return None
    masks = plane_masks(cfg, sel)
    fractions = [str(f) for f in cfg['fractions']]
    inc = {r: {f: increase(d[f]['text'], intact) for f in fractions} for r, d in res.items()}
    keys = list(intact['text'])
    loss_increase = {k: {f: {r: float(inc[r][f][k].mean()) for r in res} for f in fractions} for k in keys}
    intervals = {k: {f: {f'{a} - {b}': mean_ci(inc[a][f][k] - inc[b][f][k], cfg['n_boot'], cfg['seed']) for a, b in cfg['compared']} for f in fractions} for k in keys}
    score = np.asarray(sel['scores']['variance'], float)
    sec = sel['seconds'][str(cfg['calibration_tokens'])]
    short = calibration(cfg, n, cfg['calibration_tokens'])
    targets = set(cfg['long_calibration_tokens']) | {N for ns in cfg['tasks'].values() for N in ns if N > cfg['calibration_tokens']}
    transported = transported_scores(np.asarray(sel['theta'], float), sel['scores']['bound'], short, targets)
    out = {
        'loss_increase': loss_increase,
        'intervals': intervals,
        **task_summary(cfg, exp, n),
        'score_correlation': {r: spearman(score, np.asarray(s, float)) for r, s in sel['scores'].items() if r != 'variance'},
        'share_below': share_below(cfg, sel, masks),
        'seconds': {'elitekv_over_parts': float(sec['elitekv'] / sec['parts'])},
        'removed_variance': {str(f): {r: removed(score, masks[f'{r}_{f}']) for r in cfg['rules']} for f in cfg['fractions']},
        'removed_cost': {str(f): {r: removed_exact(sel['gamma'], masks[f'{r}_{f}']) for r in cfg['rules']} for f in cfg['fractions']},
        'removed_share': {str(f): removed(score, masks[f'variance_{f}']) / float(score.sum()) for f in cfg['fractions']},
        'planes': int(score.shape[-1]),
        'predicted_cost': predicted_cost(cfg, sel, masks, loss_increase),
        'transport': transport(cfg, masks, transported),
        'allocation': allocation(cfg, score, sel['gamma'], masks),
    }
    if 'logprob_change' in out:
        out['task_cost'] = task_cost(cfg, sel, masks, out['logprob_change'], transported)
    if rot := rotation_summary(cfg, exp, n, intact):
        out['rotation'] = rot
    if (lt := cfg.get('long_text')) and (li := read(exp, n, 'long_intact')) is not None and (lr := read(exp, n, 'long_rules')) is not None:
        linc = {r: increase(lr[r]['text'], li) for r in lt['rules']}
        out['long_text'] = {k: {'loss_increase': {r: float(linc[r][k].mean()) for r in linc}, 'intervals': {f'{a} - {b}': mean_ci(linc[a][k] - linc[b][k], cfg['n_boot'], cfg['seed']) for a, b in lt['compared']}} for k in li['text']}
    return out


def share_below(cfg: dict, sel: dict, masks: dict[str, np.ndarray]) -> dict:
    '''share_below.<T>.<rule>: the share of the planes a rule keeps at fraction whose sigma_zeta,f^2 (`prop:phase-moments`) on the T - 2 context positions of a window of T tokens is below norm_slow.threshold; every rule of norm_slow at the shortest length of text_tokens, norm alone at the others (norm_to_variance).'''
    theta, f, threshold = np.asarray(sel['theta'], float), cfg['fraction'], cfg['norm_slow']['threshold']
    out = {}
    for T in cfg['text_tokens']:
        sz = phases.variance(theta, T - 2)
        rules = cfg['norm_slow']['rules'] if T == cfg['text_tokens'][0] else ['norm']
        out[str(T)] = {r: float(np.mean(np.broadcast_to(sz, masks[f'{r}_{f}'].shape)[masks[f'{r}_{f}']] < threshold)) for r in rules}
    return out


def predicted_cost(cfg: dict, sel: dict, masks: dict[str, np.ndarray], loss_increase: dict) -> dict:
    '''predicted_cost.<corpus>_<tokens>.<score>: the Spearman correlation, over the selections of every fraction and every rule of cost_rules, between the predicted cost (the score summed over the removed planes; `prop:removal-cost` without cross terms or chi) and the increase of the loss; score is variance and, at a length above calibration_tokens, the variance score calibrated at that length (matching); exact, the same with the exact cost of the calibration (`prop:removal-cost`, item 3).'''
    points = [(str(f), r) for f in cfg['fractions'] for r in cfg['cost_rules']]
    out = {}
    for k, by_f in loss_increase.items():
        loss = np.array([by_f[f][r] for f, r in points])
        out[k] = {s: spearman(np.array([removed(np.asarray(sel['scores'][s], float), masks[f'{r}_{f}']) for f, r in points]), loss) for s in ['variance', *matching(cfg, int(k.rsplit('_', 1)[1]))]}
        out[k]['exact'] = spearman(np.array([removed_exact(sel['gamma'], masks[f'{r}_{f}']) for f, r in points]), loss)
    return out


def transport(cfg: dict, masks: dict[str, np.ndarray], scores: dict[int, np.ndarray]) -> dict:
    '''Overlap with each long calibration at the configured fraction.'''
    f = cfg['fraction']
    out = {}
    for T in cfg['long_calibration_tokens']:
        transported = scores[T]
        keep = masks[f'variance_{T}_{f}']
        common = lambda x: float((x & keep).sum() / keep.sum())
        out[str(T)] = {'common_calibration': common(masks[f'variance_{f}']), 'common_transported': common(top(transported, count_at(f, transported.shape[-1])))}
    return out


def allocation(cfg: dict, score: np.ndarray, gamma: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    '''allocation.<f>.<rule>: the predicted cost (variance score summed over the removed planes) of the per_layer and global allocations over that of the variance rule, with the same number of rotated planes (`sec:allocation`), and removed_cost of every derived rule over that of the cost rule (cost_ratio).'''
    out = {}
    for f in cfg['fractions']:
        base = removed(score, masks[f'variance_{f}'])
        out[str(f)] = {r: removed(score, masks[f'{r}_{f}']) / base if base > 0 else float('nan') for r in ALLOCATIONS}
        if 'cost' not in cfg['rules']:
            continue
        exact = removed_exact(gamma, masks[f'cost_{f}'])
        out[str(f)]['cost_ratio'] = {r: removed_exact(gamma, masks[f'{r}_{f}']) / exact if exact > 0 else float('nan') for r in cfg['rules'] if derived(r)}
    return out


def task_summary(cfg: dict, exp: Path, n: str) -> dict:
    '''accuracy.<case>, the fraction of prompts the intact model answers (the answer is the most likely next token, `sec:accuracy`); evaluated, the cases with accuracy at least chance_factor times their chance level, and prompts, the number of their prompts evaluated (the answered ones with answered_only); logprob_change.<plan>.<case>, per plan of task_plans and evaluated case, the mean over those prompts of the change of the answer log-likelihood, edited minus intact (nats), and logprob_change_ci, its 95% BCa interval. Over the cases of tasks that answers_intact holds (empty until it exists); logprob_change waits for every plan on every evaluated case.'''
    intact = read(exp, n, 'answers_intact')
    if intact is None:
        return {}
    scores = {c: intact[c] for c in cases(cfg['tasks']) if c in intact}
    chosen = evaluated(scores, cfg['chance_factor'], cfg['answered_only'])
    done = [c for c in scores if c in chosen]
    out: dict = {'accuracy': {c: float(np.mean(d['correct'])) for c, d in scores.items()}, 'evaluated': done, 'prompts': {c: int(chosen[c].size) for c in done}}
    found = {plan: read(exp, n, f'answers_{plan}') for plan in task_plans(cfg)}
    if any(d is None or any(c not in d for c in done) for d in found.values()):
        return out
    change = {plan: {c: np.asarray(d[c]['logprob'], float) - np.asarray(scores[c]['logprob'], float)[chosen[c]] for c in done} for plan, d in found.items()}
    out['logprob_change'] = {plan: {c: float(np.mean(x)) for c, x in by_case.items()} for plan, by_case in change.items()}
    out['logprob_change_ci'] = {plan: {c: mean_ci(x, cfg['n_boot'], cfg['seed'])['ci'] for c, x in by_case.items()} for plan, by_case in change.items()}
    return out


def task_cost(cfg: dict, sel: dict, masks: dict[str, np.ndarray], logprob_change: dict, transported: dict[int, np.ndarray]) -> dict:
    '''task_cost.<case>.<score>: per evaluated case, the Spearman correlation over the plane rules of cost_rules at fraction between the predicted cost (as in predicted_cost) and logprob_change; score is variance and, for a case whose list is longer than calibration_tokens (N words), the long calibration that matches N (matching) and the short score transported to N tokens; exact, the exact cost of the calibration.'''
    f = cfg['fraction']
    rules = cfg['cost_rules']
    out = {}
    for c in next(iter(logprob_change.values())):
        change = np.array([logprob_change[r][c] for r in rules])
        N = int(c.rsplit('_', 1)[1])
        scores = {s: np.asarray(sel['scores'][s], float) for s in ['variance', *matching(cfg, N)]}
        if N > cfg['calibration_tokens']:
            scores[f'transported_{N}'] = transported[N]
        out[c] = {s: spearman(np.array([removed(score, masks[f'{r}_{f}']) for r in rules]), change) for s, score in scores.items()}
        out[c]['exact'] = spearman(np.array([removed_exact(sel['gamma'], masks[f'{r}_{f}']) for r in rules]), change)
    return out


def rotation_summary(cfg: dict, exp: Path, n: str, intact: dict) -> dict | None:
    '''Heads and layers without rotation (`sec:heads-layers`; None until every head rule, layer rule and single layer is done; measured_layers once the measured baseline is): heads.loss_increase.<corpus>_<tokens>.<f>.<rule> and layers.loss_increase.<corpus>_<tokens>.<rule>, the mean increase of the loss over windows; heads.intervals and layers.intervals, the same paired intervals for variance minus each other rule; single_layers.<corpus>_<tokens>.spearman_variance and spearman_cost, the Spearman correlation over layers between the increase of the loss of each layer alone and its summed variance or exact cost; predicted_cost.<heads | layers>.<corpus>_<tokens>.<variance | exact>, the Spearman correlation over the plans (of every fraction, for heads) between the summed variance or the exact cost of what a plan derotates and the increase of its loss; all_sink, the KV heads whose query heads are all sinks, out of all; measured_layers, the layers of the measured baseline (measured_layers), the mean increase of its loss and the paired interval of the variance layer rule minus it.'''
    grp = read(exp, n, 'groups')
    if grp is None:
        return None
    heads = {r: d for r in cfg['head_rules'] if (d := read(exp, n, f'heads_{r}')) is not None}
    layers = {r: d for r in cfg['layer_rules'] if (d := read(exp, n, f'layers_{r}')) is not None}
    singles = [read(exp, n, f'layer_{l}') for l in range(int(grp['n_layers']))] if cfg['single_layers'] else []
    meas = read(exp, n, 'layers_measured') if cfg['single_layers'] else None
    if len(heads) < len(cfg['head_rules']) or len(layers) < len(cfg['layer_rules']) or any(s is None for s in singles):
        return None

    def compare(texts: dict[str, dict]) -> tuple[dict, dict]:
        inc = {r: increase(t, intact) for r, t in texts.items()}
        keys = list(next(iter(inc.values())))
        loss = {k: {r: float(x[k].mean()) for r, x in inc.items()} for k in keys}
        ci = {k: {f'variance - {r}': mean_ci(inc['variance'][k] - x[k], cfg['n_boot'], cfg['seed']) for r, x in inc.items() if r != 'variance'} for k in keys} if 'variance' in inc else {}
        return loss, ci

    head_out: dict = {'loss_increase': {}, 'intervals': {}}
    for f in cfg['head_fractions']:
        loss, ci = compare({r: d[str(f)]['text'] for r, d in heads.items()})
        for k in loss:
            head_out['loss_increase'].setdefault(k, {})[str(f)] = loss[k]
            head_out['intervals'].setdefault(k, {})[str(f)] = ci.get(k, {})
    layer_loss, layer_ci = compare({r: d['text'] for r, d in layers.items()})
    hv, lv = np.asarray(grp['head_variance'], float), np.asarray(grp['layer_variance'], float)
    hc, lc = np.asarray(grp['head_cost'], float), np.asarray(grp['layer_cost'], float)
    alone = {k: np.array([float(increase(s['text'], intact)[k].mean()) for s in singles]) for k in singles[0]['text']} if singles else {}
    single = {k: {'spearman_variance': spearman(lv, y), 'spearman_cost': spearman(lc, y)} for k, y in alone.items()}
    predicted: dict = {'heads': {}, 'layers': {}}
    for k, by_f in head_out['loss_increase'].items():
        plans = [(np.asarray(grp['heads'][f'{r}_{f}'], int), v) for f, by_rule in by_f.items() for r, v in by_rule.items()]
        y = np.array([v for _, v in plans])
        predicted['heads'][k] = {s: spearman(np.array([float(x[i].sum()) for i, _ in plans]), y) for s, x in (('variance', hv), ('exact', hc))}
    for k, by_rule in layer_loss.items():
        y = np.array(list(by_rule.values()))
        predicted['layers'][k] = {s: spearman(np.array([float(x[np.asarray(grp['layers'][r], int)].sum()) for r in by_rule]), y) for s, x in (('variance', lv), ('exact', lc))}
    sink = ~np.isfinite(np.asarray(grp['head_ph'], float))
    out = {'heads': head_out, 'layers': {'loss_increase': layer_loss, 'intervals': layer_ci}, 'single_layers': single, 'predicted_cost': predicted, 'all_sink': {'kv_heads': int(sink.sum()), 'of': int(sink.size)}}
    if meas is not None:
        mi, vi = increase(meas['text'], intact), increase(layers['variance']['text'], intact)
        out['measured_layers'] = {'layers': [int(l) for l in meas['layers']], 'loss_increase': {k: float(x.mean()) for k, x in mi.items()}, 'variance - measured': {k: mean_ci(vi[k] - mi[k], cfg['n_boot'], cfg['seed']) for k in mi}}
    return out


def counts(cis: list[list[float]]) -> dict[str, int]:
    '''Of the 95% intervals cis, how many lie below 0, contain it and lie above it.'''
    lo, hi = np.asarray(cis, float).reshape(-1, 2).T
    return {'below': int((hi < 0).sum()), 'zero': int(((lo <= 0) & (hi >= 0)).sum()), 'above': int((lo > 0).sum())}


def comparison(models: dict) -> dict:
    '''Sign counts (counts) of the paired intervals over models, corpora and lengths: planes.<a - b>.<f> (intervals), heads.<variance - rule>.<f> and layers.<variance - rule> (rotation).'''
    planes: dict = {}
    heads: dict = {}
    layers: dict = {}
    for s in models.values():
        for by_f in s['intervals'].values():
            for f, by_pair in by_f.items():
                for pair, d in by_pair.items():
                    planes.setdefault(pair, {}).setdefault(f, []).append(d['ci'])
        if rot := s.get('rotation'):
            for by_f in rot['heads']['intervals'].values():
                for f, by_pair in by_f.items():
                    for pair, d in by_pair.items():
                        heads.setdefault(pair, {}).setdefault(f, []).append(d['ci'])
            for by_pair in rot['layers']['intervals'].values():
                for pair, d in by_pair.items():
                    layers.setdefault(pair, []).append(d['ci'])
    return {'planes': {p: {f: counts(c) for f, c in d.items()} for p, d in planes.items()}, 'heads': {p: {f: counts(c) for f, c in d.items()} for p, d in heads.items()}, 'layers': {p: counts(c) for p, c in layers.items()}}


def norm_to_variance(cfg: dict, models: dict) -> dict:
    '''norm_to_variance.<corpus>: ratio.<model>.<T>, the increase of the loss of norm over that of variance at fraction; spearman_share_below_vs_log_ratio.<T>, the Spearman correlation over models between norm's share_below at T and the log of that ratio; shrinks, the models whose ratio is smaller at the longest length of text_tokens than at the shortest; models, the models counted.'''
    f, lengths = str(cfg['fraction']), [str(T) for T in cfg['text_tokens']]
    out = {}
    for c in cfg['text']:
        ratio = {}
        for n, s in models.items():
            ratio[n] = {}
            for T in lengths:
                losses = s['loss_increase'][f'{c}_{T}'][f]
                ratio[n][T] = losses['norm'] / losses['variance'] if losses['variance'] else float('nan')
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = {T: spearman(np.array([s['share_below'][T]['norm'] for s in models.values()]), np.log([r[T] for r in ratio.values()])) for T in lengths}
        paired = [r for r in ratio.values() if np.isfinite([r[lengths[0]], r[lengths[-1]]]).all()]
        out[c] = {'ratio': ratio, 'spearman_share_below_vs_log_ratio': corr, 'shrinks': sum(r[lengths[-1]] < r[lengths[0]] for r in paired), 'models': len(paired)}
    return out


def summarize(cfg: dict, exp: Path) -> None:
    models = {n: s for n in cfg['models'] if (s := model_summary(cfg, exp, n)) is not None}
    write_summary(exp, {'models': models, 'comparison': comparison(models), 'norm_to_variance': norm_to_variance(cfg, models)})


def figures(cfg: dict, exp: Path) -> None:
    from figures import draw
    draw(cfg, read(exp, 'summary'), figures_dir(exp))


def check(cfg: dict, exp: Path) -> None:
    '''With every plane kept, both partial RoPEs give the intact logits within check.tolerance; when the selection exists, every mask keeps count_at(f, F) planes per KV head (as many in all for the derived rules, the same number in every KV head of a layer for the per_layer and quota ones) and each rule's masks are nested across fractions; when the KV heads and layers exist, every head plan derotates count_at(f, n) distinct KV heads, every layer plan at most count_at(f, L) distinct layers, and the masks remove exactly those.'''
    def run(m: Model) -> None:
        g = m.geometry
        ids = windows(m.tokenizer, next(iter(cfg['text'].values())), 1, cfg['check']['tokens'], cfg['seed'] + 2)[0]
        dev = check_partial_rope(m, ids)
        print(f'{m.name}: partial RoPE with every plane kept deviates from the intact model by {dev:.2e} ({len(ids)} tokens)', flush=True)
        if dev > cfg['check']['tolerance']:
            raise SystemExit(f'{m.name}: check failed, deviation {dev:.2e} above {cfg["check"]["tolerance"]:g}')
        if (sel := read(exp, m.name, 'selection')) is None:
            print(f'{m.name}: no selection yet, masks not checked', flush=True)
            return
        masks = plane_masks(cfg, sel)
        for rule in cfg['rules']:
            previous = np.zeros((g.n_layers, g.n_kv_heads, g.n_freqs), bool)
            for f in cfg['fractions']:
                mask, k = masks[f'{rule}_{f}'], count_at(f, g.n_freqs)
                per_head = mask.sum(-1)
                counted = mask.sum() == k * g.n_layers * g.n_kv_heads and (rule.startswith('global') or (per_head == per_head[:, :1]).all()) if derived(rule) else (per_head == k).all()
                if not counted or (previous & ~mask).any():
                    raise SystemExit(f'{m.name}: {rule}_{f} does not keep round(f F) planes per KV head (in all for the allocations, the same number in every KV head of a layer for per_layer), or drops planes kept at a smaller fraction')
                previous = mask
        print(f'{m.name}: {len(masks)} masks consistent', flush=True)
        if (grp := read(exp, m.name, 'groups')) is None:
            print(f'{m.name}: no KV heads and layers yet, plans not checked', flush=True)
            return
        n, L = g.n_layers * g.n_kv_heads, g.n_layers
        for key, idx in grp['heads'].items():
            idx = np.asarray(idx, int)
            k = count_at(float(key.rsplit('_', 1)[1]), n)
            if idx.size != k or np.unique(idx).size != k or not (group_mask(grp, heads=idx).reshape(n, -1).any(-1) == ~np.isin(np.arange(n), idx)).all():
                raise SystemExit(f'{m.name}: head plan {key} does not derotate {k} distinct KV heads')
        for key, idx in grp['layers'].items():
            idx = np.asarray(idx, int)
            if idx.size == 0 or idx.size > count_at(cfg['layer_fraction'], L) or np.unique(idx).size != idx.size or not (group_mask(grp, layers=idx).any((1, 2)) == ~np.isin(np.arange(L), idx)).all():
                raise SystemExit(f'{m.name}: layer plan {key} is not a set of at most round(f L) layers')
        print(f'{m.name}: {len(grp["heads"]) + len(grp["layers"])} head and layer plans consistent', flush=True)

    for_each_model(cfg, cfg['models'], run)
