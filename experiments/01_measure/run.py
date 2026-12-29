'''01_measure: the shared measurement. Per model, one forward pass per prompt of every case of the tasks gives the variances of the parts of every head and plane at the last query, the deviations of Urrutia et al. and the attention on the first token; plus the calibration passes that 03_causal (PG-19) and 04_planes (WikiText-2) read.'''
from __future__ import annotations

from pathlib import Path

from src.analysis.calibration import calibrate
from src.core.models import Model, for_each_model
from src.core.tasks import cases, prompts, windows
from src.utils.results import figures_dir, read, result_path, save, write_summary

from measure import head_table, measure, stack


def compute(cfg: dict, exp: Path) -> None:
    c, t = cfg['calibration'], cfg['calibration_text']

    def run(m: Model) -> None:
        def case(task: str, n: int) -> dict:
            return {**stack([measure(m, p.ids) for p in prompts(task, n, m.tokenizer, cfg['text_n'] if task == 'text' else cfg['n'][n], cfg['seed'])]), 'theta': m.geometry.theta().numpy()}

        def calibration(tokens: int) -> dict:
            texts = windows(m.tokenizer, {'source': c['source'], 'span': c['span']}, c['windows'][tokens], tokens, cfg['seed'])
            return calibrate(m, texts, c['queries'], c['elitekv_from'] if tokens in c['elitekv_tokens'] else None)

        save(result_path(exp, m.name, 'calibration_text'), lambda: calibrate(m, [p.ids for p in prompts('text', t['tokens'], m.tokenizer, t['n'], cfg['seed'], split='validation')], queries=1))
        for tokens in c['tokens']:
            save(result_path(exp, m.name, f'calibration_{tokens}'), lambda tokens=tokens: calibration(tokens))
        for name, (task, n) in cases(cfg['tasks']).items():
            save(result_path(exp, m.name, name), lambda task=task, n=n: case(task, n))

    for_each_model(cfg, cfg['models'], run)


def summarize(cfg: dict, exp: Path) -> None:
    from analyses import aggregation, case_summary, consistency, cross_terms, deviation_summary, ends, length_groups
    from planes import plane_summary
    names = cases(cfg['tasks'])
    groups = length_groups(names)
    group = {c: g for g, members in groups.items() for c in members}
    summary: dict = {'tasks': {c: {'task': t, 'n': n} for c, (t, n) in names.items()}, 'groups': groups, 'cases': {}, 'urrutia': {}, 'ends': {}, 'consistency': {}}
    rows: dict[str, list] = {g: [] for g in groups}
    for m in cfg['models']:
        raw = {c: d for c in names if (d := read(exp, m, c)) is not None}
        if not raw:
            continue
        tables = {c: head_table(d) for c, d in raw.items()}
        summary['cases'][m] = {c: case_summary(d, tables[c], cfg['interaction_threshold']) for c, d in raw.items()}
        summary['urrutia'][m] = {c: deviation_summary(d, tables[c]) for c, d in raw.items()}
        summary['ends'][m] = {c: ends(d, tables[c]) for c, d in raw.items() if 'ends_var_s' in d['head']}
        if len(raw) > 1:  # over the measured cases
            summary['consistency'][m] = consistency(raw, tables, {g: [c for c in members if c in raw] for g, members in groups.items()}, cfg)
        for c, d in raw.items():
            rows[group[c]].append(cross_terms(d, tables[c]['non_sink']))
    summary['aggregation'] = aggregation(rows)
    summary['planes'] = plane_summary(cfg, exp)
    write_summary(exp, summary)


def figures(cfg: dict, exp: Path) -> None:
    from figures import draw
    draw(cfg, read(exp, 'summary'), figures_dir(exp))


def check(cfg: dict, exp: Path) -> None:
    '''The identity checks of checks.py; fails on any deviation above its tolerance.'''
    from checks import run_checks
    for_each_model(cfg, cfg['models'], lambda m: run_checks(m, cfg))
