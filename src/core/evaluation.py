'''The shared evaluation of the edits, with whatever attention is in force, one forward pass per input: the next-token loss on text windows and, on the prompts of the tasks, the log-likelihood of the answer and whether it is the most likely next token (`sec:accuracy`).'''
from __future__ import annotations

import numpy as np
import torch

from src.core.models import Model, count
from src.core.tasks import Prompt, cases, chance, prompts, windows


@torch.no_grad()
def nll(m: Model, ids: torch.Tensor, chunk: int = 512) -> float:
    '''Mean next-token NLL (nats) over the positions 0, ..., T - 2 of ids; the unembedding runs on chunk positions at a time.'''
    hs = m.model.model(input_ids=ids[None].to(m.device), use_cache=False).last_hidden_state[0]
    count(m.name)
    tot, cnt = 0.0, 0
    for a in range(0, len(ids) - 1, chunk):
        b = min(len(ids) - 1, a + chunk)
        lp = torch.log_softmax(m.model.lm_head(hs[a:b]).float(), -1)
        tot += float(-lp.gather(1, ids[a + 1:b + 1, None].to(m.device)).sum())
        cnt += b - a
    return tot / cnt


@torch.no_grad()
def answer_scores(m: Model, pr: Prompt) -> tuple[float, bool]:
    '''The log-likelihood of the answer as the next token of the prompt (nats) and whether it is the most likely one.'''
    lp = torch.log_softmax(m.model(input_ids=pr.ids[None].to(m.device), logits_to_keep=1, use_cache=False).logits[0, -1].float(), -1)
    return float(lp[pr.answer]), int(lp.argmax()) == pr.answer


def evaluate(m: Model, texts: dict[tuple[str, int], list[torch.Tensor]]) -> dict:
    '''The NLL of each window per corpus and length (text.<name>_<tokens>).'''
    return {'text': {f'{name}_{L}': np.array([nll(m, w) for w in ws]) for (name, L), ws in texts.items()}}


def evaluate_answers(m: Model, tasks: dict[str, list[Prompt]]) -> dict:
    '''Per case, answer_scores of each prompt: logprob (nats) and correct (0 or 1).'''
    out = {}
    for case, ps in tasks.items():
        logprob, correct = zip(*(answer_scores(m, p) for p in ps))
        out[case] = {'logprob': np.array(logprob), 'correct': np.array(correct, float)}
    return out


def evaluated(scores: dict, factor: float, answered_only: bool) -> dict[str, np.ndarray]:
    '''The evaluated cases of evaluate_answers scores (`sec:accuracy`), those whose accuracy, the fraction of prompts answered, is at least factor times their chance level, each with the indices of the prompts the edits are evaluated on: the answered ones (every one without answered_only); cases with no such prompt are left out.'''
    out = {}
    for c, d in scores.items():
        if not (isinstance(d, dict) and 'correct' in d):
            continue
        task, n = c.rsplit('_', 1)
        correct = np.asarray(d['correct'], float)
        idx = np.flatnonzero(correct) if answered_only else np.arange(correct.size)
        if correct.mean() >= factor * chance(task, int(n)) and idx.size:
            out[c] = idx
    return out


def task_prompts(m: Model, cfg: dict) -> dict[str, list[Prompt]]:
    '''The first cfg['n'][N] prompts of every case of cfg['tasks'], by case.'''
    return {c: prompts(t, n, m.tokenizer, cfg['n'][n], cfg['seed']) for c, (t, n) in cases(cfg['tasks']).items()}


def text_windows(m: Model, cfg: dict) -> dict[tuple[str, int], list[torch.Tensor]]:
    '''cfg['text_n'] windows per corpus of cfg['text'] and length of cfg['text_tokens'], by (corpus, tokens).'''
    return {(name, L): windows(m.tokenizer, spec, cfg['text_n'], L, cfg['seed'] + 1) for name, spec in cfg['text'].items() for L in cfg['text_tokens']}
