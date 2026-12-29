'''03_causal: part edits in groups of heads of pretrained models (`sec:causal`). In the chosen query heads every context logit is replaced by the diagonal of the counterfactual matrix at its query with some parts removed; the groups, and for each edit the controls matched on the variance it removes, come from 01_measure's calibration; the model is evaluated on the answered prompts of the evaluated cases (`sec:accuracy`) and on text. Results: <model>__intact (every case and text), <model>__<edit>__<group>[_<percent>] and <model>__<edit>__control_<group>_<percent> (the evaluated prompts of the evaluated cases, and text).'''
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis import counterfactual as cf
from src.analysis.calibration import head_table
from src.core.models import Model, for_each_model
from src.core.evaluation import evaluate_answers, evaluated, nll, task_prompts
from src.core.tasks import cases, prompts
from src.utils.stats import mean_ci
from src.utils.results import EXPERIMENTS, figures_dir, read, result_path, save, write_summary

from parts import check_edited_logits, check_identity, part_edit

TOLERANCE = {'edited': 1e-9, 'identity': 1e-6}  # edited: float64 closed form against the explicit matrix; identity: float32 logits with matched float64 attention

MATCHED = ('positional', 'symbolic', 'interacting')  # the groups with a control matched on the removed variance


def table(cfg: dict, name: str) -> dict[str, np.ndarray]:
    '''Per query head, flat (layer * heads + head), from 01's calibration D_cal: P_h (ph), the interaction fraction b_{h,3} (b3), the mean attention on the first token (sink) and the variances of the parts averaged over prompts (var_s, var_p, var_e). Refuses a calibration not measured at the last token of its prompts.'''
    cal = read(EXPERIMENTS / cfg['calibration_experiment'], name, cfg['calibration'])
    if cal is None:
        raise SystemExit(f'{name}: no {cfg["calibration"]} in {cfg["calibration_experiment"]}; run it first')
    if (np.asarray(cal['r']) != cal['tokens'] - 1).any():
        raise SystemExit(f'{name}: {cfg["calibration"]} is measured at positions {np.unique(cal["r"])}, not only at the last one, {cal["tokens"] - 1}')
    h = head_table(cal)
    return {'ph': h['ratio'].ravel(), 'b3': h['interaction'].ravel(), 'sink': h['sink'].ravel(), **{k: np.asarray(cal[k], float).mean(0).ravel() for k in ('var_s', 'var_p', 'var_e')}}


def groups(tab: dict, fractions: list[float], seed: int) -> dict[str, np.ndarray]:
    '''Sorted flat indices of the edited heads (`sec:causal`), among the non-sink heads H: all of them (all) and, for each fraction psi, with k = round(psi |H|): the k with the largest P_h (positional_<percent>), the k with the smallest (symbolic_<percent>), the k with the largest b_{h,3} among the others (interacting_<percent>) and a uniform draw of k (random_<percent>).'''
    H = np.flatnonzero(tab['sink'] <= cf.SINK)
    out = {'all': H}
    for psi in fractions:
        k, pct = max(1, round(psi * H.size)), round(100 * psi)
        top = lambda score, among=H: among[np.argsort(-score[among], kind='stable')][:k]
        pos, sym = top(tab['ph']), top(-tab['ph'])
        out |= {f'positional_{pct}': pos, f'symbolic_{pct}': sym, f'interacting_{pct}': top(tab['b3'], np.setdiff1d(H, np.union1d(pos, sym))), f'random_{pct}': np.random.default_rng([seed, pct]).choice(H, k, replace=False)}
    return {name: np.sort(v) for name, v in out.items()}


def removed(tab: dict, keep: str) -> np.ndarray:
    '''Per head, the variance the edit keeping the parts in keep (besides mu) removes from its counterfactual matrix: the variances of the parts it drops, interaction always.'''
    return tab['var_e'] + (0 if 's' in keep else tab['var_s']) + (0 if 'p' in keep else tab['var_p'])


def controls(tab: dict, grp: dict[str, np.ndarray], keep: str) -> dict[str, np.ndarray]:
    '''For one edit and each group of MATCHED (control_<group>_<percent>): as many non-sink heads outside the group, matched one to one on the logarithm of the variance the edit removes (removed), nearest neighbour without replacement, the group's heads taken from the largest removed variance down.'''
    r = np.log(np.maximum(removed(tab, keep), 1e-30))
    out = {}
    for name, idx in grp.items():
        if name.rsplit('_', 1)[0] not in MATCHED:
            continue
        free, chosen = list(np.setdiff1d(grp['all'], idx)), []
        for h in idx[np.argsort(-r[idx], kind='stable')]:
            j = int(np.argmin(np.abs(r[free] - r[h])))
            chosen.append(free.pop(j))
        out[f'control_{name}'] = np.sort(np.array(chosen, int))
    return out


def edited_groups(cfg: dict, tab: dict) -> dict[str, dict[str, np.ndarray]]:
    '''Per edit, every group it is applied to: the groups (groups) and its matched controls (controls).'''
    grp = groups(tab, cfg['fractions'], cfg['seed'])
    return {edit: grp | controls(tab, grp, keep) for edit, keep in cfg['edits'].items()}


def compute(cfg: dict, exp: Path) -> None:
    def run(m: Model) -> None:
        g = m.geometry
        tasks = task_prompts(m, cfg)
        text = [p.ids for p in prompts('text', cfg['text_tokens'], m.tokenizer, cfg['text_n'], cfg['seed'])]
        by_edit = edited_groups(cfg, table(cfg, m.name))

        def evaluate(chosen: dict[str, np.ndarray]) -> dict:
            '''With whatever attention is in force: answer_scores of the chosen prompts (indices) of each case and the NLL of each prompt of text.'''
            return evaluate_answers(m, {c: [tasks[c][i] for i in idx] for c, idx in chosen.items()}) | {'text': np.array([nll(m, ids) for ids in text])}

        save(result_path(exp, m.name, 'intact'), lambda: evaluate({c: np.arange(len(ps)) for c, ps in tasks.items()}))
        done = evaluated(read(exp, m.name, 'intact'), cfg['chance_factor'], cfg['answered_only'])
        for edit, by_group in by_edit.items():
            for name, idx in by_group.items():
                heads = {l: idx[idx // g.n_heads == l] % g.n_heads for l in range(g.n_layers)}

                def body(heads: dict = heads, keep: str = cfg['edits'][edit]) -> dict:
                    with part_edit(m, heads, keep, cfg['chunk']):
                        return evaluate(done)
                save(result_path(exp, m.name, f'{edit}__{name}'), body)

    for_each_model(cfg, cfg['models'], run)


def summarize(cfg: dict, exp: Path) -> None:
    '''Per model: accuracy of the intact model on every case its result holds; evaluated, the cases whose accuracy is at least chance_factor times their chance level, the only ones evaluated under the edits, and prompts, the number of their prompts evaluated (the answered ones with answered_only); edits.<edit>.<group>.<case>, controls included, Delta ell (nats): the mean over those prompts of the intact minus the edited answer log-likelihood; under text, the same for the mean log-likelihood per token (the edited minus the intact NLL); intervals.<edit>.<group>.<case>, its 95% BCa interval over the prompts. Then comparisons, the counts and ranges across models.'''
    summary: dict = {'models': {}}
    for n in cfg['models']:
        if (base := read(exp, n, 'intact')) is None:
            continue
        chosen = evaluated(base, cfg['chance_factor'], cfg['answered_only'])
        done = [c for c in cases(cfg['tasks']) if c in chosen]
        out: dict = {'evaluated': done, 'prompts': {c: int(chosen[c].size) for c in done}, 'accuracy': {c: float(np.mean(base[c]['correct'])) for c in cases(cfg['tasks']) if c in base}, 'edits': {}, 'intervals': {}}
        for edit, by_group in edited_groups(cfg, table(cfg, n)).items():
            for name in by_group:
                if (d := read(exp, n, f'{edit}__{name}')) is not None:
                    delta = {c: np.asarray(base[c]['logprob'], float)[chosen[c]] - d[c]['logprob'] for c in done} | {'text': d['text'] - base['text']}
                    out['edits'].setdefault(edit, {})[name] = {c: float(np.mean(x)) for c, x in delta.items()}
                    out['intervals'].setdefault(edit, {})[name] = {c: mean_ci(x, cfg['n_boot'], cfg['seed'])['ci'] for c, x in delta.items()}
        summary['models'][n] = out
    summary['comparisons'] = comparisons(cfg, summary['models'])
    write_summary(exp, summary)


def comparisons(cfg: dict, models: dict) -> dict:
    '''The numbers of the results of `sec:causal`, per edit, from the summary of each model. A combination is a (model, psi, evaluation) triple, the evaluation an evaluated case or the text, counted when the edit has every group of MATCHED and its control: combinations, how many of them have Delta ell(G_pos) > Delta ell(G_sym) (pos_over_sym) and the reverse (sym_over_pos), and per group of MATCHED how many have the group above its control (over_control). text_range: per group, [min, max] over the models of Delta ell on the text at the smallest psi (psi_min). all_longest: [min, max] of Delta ell of G_all over the models and the evaluated cases of the longest N (longest_n); None when empty.'''
    pcts = [round(100 * psi) for psi in cfg['fractions']]
    longest = max(n for ns in cfg['tasks'].values() for n in ns)
    at_longest = [c for c, (_, n) in cases(cfg['tasks']).items() if n == longest]
    span = lambda x: [min(x), max(x)] if x else None
    out = {'psi_min': min(cfg['fractions']), 'longest_n': longest, 'edits': {}}
    for edit in cfg['edits']:
        runs = [d['edits'].get(edit, {}) for d in models.values()]
        c = {'combinations': 0, 'pos_over_sym': 0, 'sym_over_pos': 0, 'over_control': dict.fromkeys(MATCHED, 0)}
        for e in runs:
            for pct in pcts:
                if not all(f'{g}_{pct}' in e and f'control_{g}_{pct}' in e for g in MATCHED):
                    continue
                for ev in e[f'positional_{pct}']:
                    pos, sym = e[f'positional_{pct}'][ev], e[f'symbolic_{pct}'][ev]
                    c['combinations'] += 1
                    c['pos_over_sym'] += pos > sym
                    c['sym_over_pos'] += sym > pos
                    for g in MATCHED:
                        c['over_control'][g] += e[f'{g}_{pct}'][ev] > e[f'control_{g}_{pct}'][ev]
        c['text_range'] = {g: span([e[f'{g}_{min(pcts)}']['text'] for e in runs if f'{g}_{min(pcts)}' in e]) for g in (*MATCHED, 'random')}
        c['all_longest'] = span([e['all'][k] for e in runs if 'all' in e for k in at_longest if k in e['all']])
        out['edits'][edit] = c
    return out


def figures(cfg: dict, exp: Path) -> None:
    from figures import draw
    draw(cfg, read(exp, 'summary'), figures_dir(exp))


def check(cfg: dict, exp: Path) -> None:
    '''Identity checks of the part edit on one prompt of text per model: check_edited_logits (for every edit) and check_identity; fails above TOLERANCE. Before them, the groups: every group of a fraction psi has round(psi |H|) non-sink heads, interacting is disjoint from positional and symbolic, and every control has its group's size, non-sink heads outside it and no repeated head.'''
    for n in cfg['models']:
        for edit, by_group in edited_groups(cfg, table(cfg, n)).items():
            H = by_group['all']
            for name, idx in by_group.items():
                base = name.removeprefix('control_')
                bad = (idx.size != np.unique(idx).size) or not np.isin(idx, H).all() or (name != 'all' and idx.size != max(1, round(int(base.rsplit('_', 1)[1]) / 100 * H.size)))
                if name.startswith('control_'):
                    bad |= idx.size != by_group[base].size or np.isin(idx, by_group[base]).any()
                if name.startswith('interacting_'):
                    pct = name.rsplit('_', 1)[1]
                    bad |= np.isin(idx, np.union1d(by_group[f'positional_{pct}'], by_group[f'symbolic_{pct}'])).any()
                if bad:
                    raise SystemExit(f'{n}: group {name} of {edit} is malformed')
        print(f'{n}: groups and controls ok', flush=True)

    def run(m: Model) -> None:
        ids = prompts('text', cfg['check_tokens'], m.tokenizer, 1, cfg['seed'])[0].ids
        dev = {'edited': max(check_edited_logits(m, ids, keep) for keep in cfg['edits'].values()), 'identity': check_identity(m, ids)}
        for k, v in dev.items():
            print(f'{m.name}: {k} deviation {v:.2e} (tolerance {TOLERANCE[k]:.0e})', flush=True)
        if bad := [k for k, v in dev.items() if not v <= TOLERANCE[k]]:
            raise SystemExit(f'{m.name}: check failed for {", ".join(bad)}')

    for_each_model(cfg, cfg['models'], run)
