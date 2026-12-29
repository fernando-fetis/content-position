'''05_finetune: partial RoPE (a quarter of the planes of each KV head, chosen by the rules of 04_planes, `tab:rules`) followed by fine-tuning on FineWeb-Edu (`sec:finetune`), evaluated along the way as 04 evaluates its edits (`sec:edit-evaluation`), against the intact model fine-tuned on the same tokens.'''
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from src.core.models import Model, for_each_model
from src.core.tasks import windows
from src.core.partial_rope import check_partial_rope, check_partial_rope_agreement, partial_rope, partial_rope_train
from src.core.evaluation import evaluate, nll, text_windows
from src.utils import results
from src.utils.results import EXPERIMENTS, figures_dir, per_model, read, result_path, results_dir, save, write_summary
from src.utils.stats import mean_ci

from train import corpus, evaluation_steps, finetune


def kept_planes(cfg: dict, m: Model, rule: str) -> np.ndarray:
    '''The mask (layers, KV heads, planes) a rule of `tab:rules` keeps at the config's fraction, from 04_planes' selection.'''
    sel = read(EXPERIMENTS / cfg['selection_experiment'], m.name, 'selection')
    if sel is None:
        raise SystemExit(f'{m.name}: no selection result in {cfg["selection_experiment"]}; run its compute first')
    return np.asarray(sel['kept'][f'{rule}_{cfg["fraction"]}'], bool)


def compute(cfg: dict, exp: Path) -> None:
    '''One result per model and run (rule or intact), `sec:finetune`: the NLL of every evaluation window (`sec:edit-evaluation`) at each step of evaluation_steps (step_<s>), those steps, and the training loss per step.'''
    for name in cfg['models']:
        for rule in per_model(cfg, 'runs', name):
            if cfg['rule'] not in ('all', rule) or (result_path(exp, name, rule).exists() and not results.FORCE):  # skip a finished run before loading its model
                continue

            def run(m: Model, rule: str = rule) -> None:
                def body() -> dict:
                    texts = text_windows(m, cfg)
                    tokens = corpus(m, cfg['data'], cfg['tokens'], results_dir(exp) / f'tokens__{m.tokenizer.name_or_path.replace("/", "_")}.npy')
                    with nullcontext() if rule == 'intact' else partial_rope_train(m, kept_planes(cfg, m, rule)):
                        evals, train_loss = finetune(m, tokens, cfg['seq'], cfg['batch'], per_model(cfg, 'micro', m.name), cfg['optimizer'], cfg['train_dtype'], cfg['eval_tokens'], lambda: evaluate(m, texts))
                    return {'steps': np.array(sorted(evals)), 'loss': train_loss, **{f'step_{s}': e for s, e in evals.items()}}

                save(result_path(exp, m.name, rule), body)

            for_each_model(cfg, [name], run)


def summarize(cfg: dict, exp: Path) -> None:
    '''Per model, `sec:finetune`: tokens, the training tokens seen at each evaluation step; per corpus and length, rule and step: gap, the mean over windows of the NLL minus that of the intact model fine-tuned on the same tokens (nats per token), and versus_variance, the rule's NLL minus that of the variance rule paired by window, its mean and 95% BCa interval over windows; exact_agreement (its function).'''
    summary: dict = {'models': {}}
    for n in cfg['models']:
        runs = {r: d for r in per_model(cfg, 'runs', n) if (d := read(exp, n, r)) is not None}
        if not runs:
            continue
        if 'intact' not in runs:
            raise ValueError(f'{n}: missing intact fine-tuning run')
        agreement = exact_agreement(cfg, n, runs)
        steps = [int(s) for s in runs['intact']['steps']]
        out: dict = {'tokens': [s * cfg['seq'] * cfg['batch'] for s in steps], 'gap': {}, 'versus_variance': {}}
        for r, d in runs.items():
            if r == 'intact':
                continue
            for s in steps:
                ref, ours = runs['intact'][f'step_{s}']['text'], runs['variance'][f'step_{s}']['text'] if 'variance' in runs else None
                for key, x in d[f'step_{s}']['text'].items():
                    x = np.asarray(x, float)
                    out['gap'].setdefault(key, {}).setdefault(r, []).append(float((x - ref[key]).mean()))
                    if r != 'variance' and ours is not None:
                        out['versus_variance'].setdefault(key, {}).setdefault(r, []).append(mean_ci(x - np.asarray(ours[key], float), cfg['n_boot'], cfg['seed']))
        out['exact_agreement'] = agreement
        summary['models'][n] = out
    write_summary(exp, summary)


def exact_agreement(cfg: dict, n: str, runs: dict) -> float:
    '''Maximum step-zero NLL error across every expected rule, corpus, length and window.'''
    worst = 0.0
    for rule in per_model(cfg, 'runs', n):
        if rule == 'intact':
            continue
        trained = runs.get(rule, {}).get('step_0', {}).get('text', {})
        raw = read(EXPERIMENTS / cfg['selection_experiment'], n, rule) or {}
        exact = raw.get(str(cfg['fraction']), {}).get('text', {})
        for source in cfg['text']:
            for length in cfg['text_tokens']:
                key = f'{source}_{length}'
                a, b = (np.asarray(data.get(key, []), float) for data in (trained, exact))
                if a.shape != b.shape or a.shape != (cfg['text_n'],) or not np.isfinite([a, b]).all():
                    raise ValueError(f'{n}/{rule}/{key}: incomplete or invalid step-zero NLL comparison')
                worst = max(worst, float(np.max(np.abs(a - b))))
    if worst >= cfg['check']['nll_tolerance']:
        raise ValueError(f'{n}: step-zero NLL deviation {worst:g} exceeds the allowed tolerance')
    return worst


def figures(cfg: dict, exp: Path) -> None:
    from figures import draw
    draw(cfg, read(exp, 'summary'), figures_dir(exp))


def check(cfg: dict, exp: Path) -> None:
    '''On one text window per model: both partial RoPEs with every plane kept give the intact logits (check.tolerance); the maximum next-token KL is at most 1e-6 with every other plane removed, and give the same NLL with 04's mask of every rule of the model (check.agreement_tolerance); and evaluation_steps clips budgets past the last step.'''
    ck, failures = cfg['check'], []
    assert evaluation_steps([0, 10 * cfg['seq'] * cfg['batch'], 10 ** 12], cfg['seq'], cfg['batch'], 7) == [0, 7], 'evaluation_steps does not clip to the number of steps'
    assert evaluation_steps([0, 2 * cfg['seq'] * cfg['batch']], cfg['seq'], cfg['batch'], 7) == [0, 2]

    def body(m: Model) -> None:
        ids = windows(m.tokenizer, cfg['text']['wiki'], 1, ck['tokens'], cfg['seed'] + 1)[0]
        d_id, d_ag = check_partial_rope(m, ids), check_partial_rope_agreement(m, ids)
        print(f'{m.name}: identity with every plane kept {d_id:.2e} (tolerance {ck["tolerance"]:.0e}); maximum KL with alternate planes {d_ag:.2e} nats (tolerance 1e-6)', flush=True)
        if d_id > ck['tolerance']:
            failures.append(f'{m.name}: identity deviation {d_id:.2e}')
        if d_ag > 1e-6:
            failures.append(f'{m.name}: agreement deviation {d_ag:.2e}')
        rules = [r for r in per_model(cfg, 'runs', m.name) if r != 'intact']
        if read(EXPERIMENTS / cfg['selection_experiment'], m.name, 'selection') is None:
            print(f'{m.name}: no selection result in {cfg["selection_experiment"]}, the NLL agreement per rule is skipped', flush=True)
            return
        for rule in rules:
            kept = kept_planes(cfg, m, rule)
            with partial_rope(m, kept):
                exact = nll(m, ids)
            with partial_rope_train(m, kept):
                trainable = nll(m, ids)
            print(f'{m.name}, {rule}: NLL {exact:.6f} (exact edit of 04) against {trainable:.6f} (trainable edit), deviation {abs(exact - trainable):.2e}', flush=True)
            if abs(exact - trainable) > ck['agreement_tolerance']:
                failures.append(f'{m.name}, {rule}: NLL deviation {abs(exact - trainable):.2e}')

    for_each_model(cfg, cfg['models'], body)
    if failures:
        raise SystemExit('check failed:\n' + '\n'.join(failures))
    print('check passed', flush=True)
