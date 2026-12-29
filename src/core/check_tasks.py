'''Checks that every task is what sec:task-definitions says, for every model: python src/core/check_tasks.py [--count n]. Each prompt is read back from its text alone and its answer found again from the question by exhaustive search, without using what the generators know; the laws are compared with chi-square tests.'''
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, PreTrainedTokenizerBase

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import ROOT, registry
from src.core import tasks
from src.core.tasks import CATEGORIES, WORDS

LENGTHS = (12, 1024, 4096, 16384)
CONTEXT = 32768  # the shortest context of the models
BLOCK = re.compile(r'Context:((?: \S+)+)\nQuestion: (.+)\nAnswer:(?: (\S+))?')
CATEGORY = {w: c for c, words in CATEGORIES.items() for w in words}
NUMBERS = CATEGORIES['number']


def places(task: str, words: list[str], question: str) -> list[int]:
    '''The places (from 1) of the list that answer the question, from the definition of the task.'''
    n = len(words)
    if task == 'index':
        k = int(re.fullmatch(r'Which word is at position (\d+)\?', question)[1])
        return [k] if 1 <= k <= n else []
    if task == 'category':
        c = re.fullmatch(r'Which (\w+) is in the context\?', question)[1]
        return [i for i, w in enumerate(words, 1) if CATEGORY[w] == c]
    if task == 'last_category':
        c = re.fullmatch(r'Which is the last (\w+) in the context\?', question)[1]
        found = [i for i, w in enumerate(words, 1) if CATEGORY[w] == c]
        assert len(found) == 2 and words[found[0] - 1] != words[found[1] - 1]
        return found[1:]
    if task == 'fixed_point':
        assert question == 'Which number equals its position?' and sorted(words) == sorted(NUMBERS[:n])
        return [i for i, w in enumerate(words, 1) if NUMBERS.index(w) + 1 == i]
    e = re.fullmatch(r'Which word comes right after (\w+)\?', question)[1]
    assert words.count(e) == 1
    return [i + 1 for i, w in enumerate(words, 1) if w == e and i < n]


def check_text(task: str, n: int, text: str) -> tuple[list[str], int]:
    '''The list and the place of the answer of the measured block, after checking every block.'''
    parts = text.split('\n\n')
    assert len(parts) == 3
    for i, part in enumerate(parts):
        words, question, shown = BLOCK.fullmatch(part).groups()
        words = words.split(' ')[1:]
        assert len(words) == (n if i == 2 else min(n, 128)) and set(words) <= set(WORDS)
        (k,) = places(task, words, question)
        assert words.count(words[k - 1]) == 1
        assert shown == (None if i == 2 else words[k - 1])
    return words, k


def check_tokens(tokenizer: PreTrainedTokenizerBase, text: str, words: list[str], k: int, prompt: tasks.Prompt) -> int:
    '''Every word of the measured list is one token of the prompt, preceded by its space, and the answer is the token that follows the prompt; returns the number of tokens.'''
    enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    assert enc.input_ids == prompt.ids.tolist()
    start = a = text.rindex('Context:') + len('Context:')
    ends = {}
    for i, w in enumerate(words, 1):
        a += 1 + len(w)
        ends[a] = i
    spots = {ends[b]: t for t, (_, b) in enumerate(enc.offset_mapping) if b > start and b in ends}
    single = {w: tokenizer(' ' + w, add_special_tokens=False).input_ids for w in WORDS}
    assert all(len(v) == 1 for v in single.values())
    assert [enc.input_ids[spots[i]] for i in range(1, len(words) + 1)] == [single[w][0] for w in words]
    assert [spots[i] - spots[1] for i in range(1, len(words) + 1)] == list(range(len(words)))
    assert prompt.answer == single[words[k - 1]][0] == enc.input_ids[spots[k]]
    assert tokenizer(f'{text} {words[k - 1]}', add_special_tokens=True).input_ids == [*enc.input_ids, prompt.answer]
    assert len(enc.input_ids) < CONTEXT
    return len(enc.input_ids)


def chi_square(observed: list[int], expected: list[float]) -> float:
    '''The p-value of Pearson's chi-square test.'''
    x = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    return float(torch.special.gammaincc(torch.tensor((len(observed) - 1) / 2, dtype=torch.float64), torch.tensor(x / 2, dtype=torch.float64)))


def uniform(values: list, support: list) -> float:
    '''The p-value of the chi-square test of uniformity on the support.'''
    c = Counter(values)
    assert set(c) <= set(support), set(c) - set(support)
    return chi_square([c[v] for v in support], [len(values) / len(support)] * len(support))


def check_laws(task: str, n: int, count: int) -> dict[str, float]:
    '''p-values of the uniformity of the question, the place of the answer, the answer, and a word of the list that is neither the answer nor fixed by the question.'''
    last = [p[-1] for p in tasks.blocks(task, n, count, seed=1)]
    support: dict[str, Callable[[], list]] = {
        'index': lambda: [f'Which word is at position {k}?' for k in range(1, n + 1)],
        'category': lambda: [f'Which {c} is in the context?' for c in CATEGORIES],
        'last_category': lambda: [f'Which is the last {c} in the context?' for c in CATEGORIES],
        'successor': lambda: [f'Which word comes right after {w}?' for w in WORDS],
    }
    out = {}
    if task in support:
        out['question'] = uniform([b.question for b in last], support[task]())
    if task == 'last_category':  # the second of two uniform places: k with probability 2 (k - 1) / (n (n - 1))
        c = Counter(b.place for b in last)
        out['place'] = chi_square([c[k] for k in range(2, n + 1)], [count * 2 * (k - 1) / (n * (n - 1)) for k in range(2, n + 1)])
    else:
        out['place'] = uniform([b.place for b in last], list(range(2 if task == 'successor' else 1, n + 1)))
    if task in ('index', 'successor'):
        out['answer'] = uniform([b.answer for b in last], list(WORDS))
        out['others'] = uniform([b.words[b.place % n] for b in last if task == 'index' or b.place < n], list(WORDS))
    elif task == 'fixed_point':
        out['answer'] = uniform([b.answer for b in last], list(NUMBERS))
    else:
        by = {c: [b.answer for b in last if CATEGORY[b.answer] == c] for c in CATEGORIES}
        out['answer'] = min(1.0, len(by) * min(uniform(v, list(CATEGORIES[c])) for c, v in by.items()))
    return out


def check_fragments(n: int, count: int, split: str) -> str:
    '''The fragments of text(n) start at a paragraph, come from different books, leave n tokens in every tokenizer and are the same text for all.'''
    texts = [t for t, _ in zip(tasks.fragments(n, 0, split), range(count))]
    shelf = tasks.books(split)
    found = [next((i, a) for i, b in enumerate(shelf) if (a := b.find(t)) >= 0) for t in texts]
    assert len(found) == count
    assert any(a > 0 for _, a in found)
    assert len({i for i, _ in found}) == count
    assert all(not t[0].isspace() and re.search(r'(\A|\n[ \t]*\n)\s*\Z', shelf[i][max(0, a - 200):a]) for t, (i, a) in zip(texts, found))
    for name, tok in tokenizers().items():
        ids = [p.ids for p in tasks.prompts('text', n, tok, count, split=split)]
        assert all(len(x) == n for x in ids)
        assert all(x.tolist() == tok(t, add_special_tokens=True).input_ids[:n] for t, x in zip(texts, ids)), name
    return f'text({n}) {split}: {count} fragments of different books'


@cache
def tokenizers() -> dict[str, PreTrainedTokenizerBase]:
    '''One tokenizer per distinct tokenizer pipeline, including normalization and special-token processing.'''
    load_dotenv(ROOT / '.env')
    out: dict[str, PreTrainedTokenizerBase] = {}
    seen = set()
    for name, spec in registry().items():
        if name != 'tiny-llama':
            tok = AutoTokenizer.from_pretrained(spec['hf'], revision=spec['revision'], token=os.environ.get('HF_TOKEN'))
            key = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).digest()
            if key not in seen:
                seen.add(key)
                out[name] = tok
    return out


def check_case(task: str, n: int, count: int) -> str:
    '''The definition and the tokens of the first count prompts of a case, their fixed seed, and that fewer prompts are the first ones of more.'''
    texts = [tasks.prompt_text(p) for p in tasks.blocks(task, n, count)]
    assert len(set(texts)) == count and texts[:count // 2] == [tasks.prompt_text(p) for p in tasks.blocks(task, n, count // 2)]
    read = [check_text(task, n, t) for t in texts]
    sizes = {name: [check_tokens(tok, t, *r, p) for t, r, p in zip(texts, read, tasks.prompts(task, n, tok, count))] for name, tok in tokenizers().items()}
    return f'{task}({n}): {count} prompts, tokens ' + ', '.join(f'{min(v)} to {max(v)} ({k})' for k, v in sizes.items())


def check_law(task: str, n: int, count: int) -> str:
    laws = check_laws(task, n, count)
    assert min(laws.values()) > 1e-4, laws
    return f'{task}({n}): p-values of the laws ' + ', '.join(f'{k} {v:.3f}' for k, v in laws.items())


def main() -> None:
    parser = argparse.ArgumentParser(description='check the tasks against their definitions')
    parser.add_argument('--count', type=int, default=128, help='prompts checked per case at N = 12 (half at the other lengths)')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    assert len(WORDS) == len(set(WORDS)) == 60 and len(CATEGORIES) == 7
    assert not set(tasks.books('test')) & set(tasks.books('validation'))
    cases = [(t, n) for n in reversed(LENGTHS) for t in tasks.GENERATORS if t != 'fixed_point' or n == 12]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(check_case, t, n, args.count if n == 12 else args.count // 2) for t, n in cases]
        jobs += [pool.submit(check_fragments, n, args.count // 2, 'test') for n in LENGTHS] + [pool.submit(check_fragments, 4096, 16, 'validation')]
        jobs += [pool.submit(check_law, t, 12, 20000) for t in tasks.GENERATORS]
        for job in jobs:
            print(job.result(), flush=True)
    print(f'OK for the tokenizers of {len(registry()) - 1} models')


if __name__ == '__main__':
    main()
