'''The tasks (sec:task-definitions): their vocabulary, the law of their prompts and their tokens, and the text windows of the calibrations. A case is a task with a length N; its prompts depend only on the seed, so every experiment that asks for n prompts of a case gets the first n of the same sequence, with the same text for every model.'''
from __future__ import annotations

import lzma
import random
import re
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

from src import DATA, registry

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

CATEGORIES = {
    'animal': ('cat', 'dog', 'horse', 'cow', 'sheep', 'bear', 'mouse', 'bird'),
    'color': ('red', 'blue', 'green', 'yellow', 'black', 'white', 'brown', 'gray'),
    'country': ('France', 'Spain', 'Italy', 'Japan', 'Mexico', 'India', 'Brazil', 'Canada'),
    'food': ('bread', 'rice', 'meat', 'egg', 'soup', 'salt', 'sugar', 'corn'),
    'vehicle': ('car', 'bus', 'train', 'boat', 'ship', 'plane', 'van', 'tram'),
    'profession': ('doctor', 'teacher', 'lawyer', 'pilot', 'driver', 'engineer', 'artist', 'writer'),
    'number': ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'),
}
WORDS = tuple(w for words in CATEGORIES.values() for w in words)
QUESTIONS = {
    'index': 'Which word is at position {}?',
    'category': 'Which {} is in the context?',
    'last_category': 'Which is the last {} in the context?',
    'fixed_point': 'Which number equals its position?',
    'successor': 'Which word comes right after {}?',
}
SOLVED_EXAMPLES = 2  # solved examples before the measured block
EXAMPLE_LENGTH = 128  # most words in the list of a solved example


@dataclass
class Block:
    '''A list, its question and the place n in [N] of the answer.'''
    words: list[str]
    question: str
    place: int

    @property
    def answer(self) -> str:
        return self.words[self.place - 1]

    def __str__(self) -> str:
        return f'Context: {" ".join(self.words)}\nQuestion: {self.question}\nAnswer:'


@dataclass
class Prompt:
    '''The token ids X_0, ..., X_T (the query of every measurement is the last one) and, except in text, the token of the answer.'''
    ids: torch.Tensor
    answer: int | None = None


def _fill(rng: random.Random, n: int, fixed: dict[int, str], excluded: set[str]) -> list[str]:
    '''A list of n words with the given ones at their places and the others independent and uniform on the vocabulary without the excluded words.'''
    pool = [w for w in WORDS if w not in excluded]
    return [fixed.get(i) or rng.choice(pool) for i in range(1, n + 1)]


def index(rng: random.Random, n: int) -> Block:
    '''The word at a position; the answer appears once in the list.'''
    k, answer = rng.randint(1, n), rng.choice(WORDS)
    return Block(_fill(rng, n, {k: answer}, {answer}), QUESTIONS['index'].format(k), k)


def category(rng: random.Random, n: int) -> Block:
    '''The only word of a category.'''
    c, k = rng.choice(tuple(CATEGORIES)), rng.randint(1, n)
    return Block(_fill(rng, n, {k: rng.choice(CATEGORIES[c])}, set(CATEGORIES[c])), QUESTIONS['category'].format(c), k)


def last_category(rng: random.Random, n: int) -> Block:
    '''The second of the two words, distinct, of a category.'''
    c = rng.choice(tuple(CATEGORIES))
    j, k = sorted(rng.sample(range(1, n + 1), 2))
    return Block(_fill(rng, n, dict(zip((j, k), rng.sample(CATEGORIES[c], 2))), set(CATEGORIES[c])), QUESTIONS['last_category'].format(c), k)


def fixed_point(rng: random.Random, n: int) -> Block:
    '''The only number equal to its position, in a uniform permutation of the first n numbers with exactly one fixed point.'''
    if not 1 <= n <= len(CATEGORIES['number']) or n == 2:
        raise ValueError(f'fixed_point is not defined for N = {n}')
    while True:
        perm = rng.sample(range(1, n + 1), n)
        fixed = [k for k, v in enumerate(perm, 1) if k == v]
        if len(fixed) == 1:
            return Block([CATEGORIES['number'][v - 1] for v in perm], QUESTIONS['fixed_point'], fixed[0])


def successor(rng: random.Random, n: int) -> Block:
    '''The word right after a word that appears once and not in the last position; the answer appears once.'''
    named, answer = rng.sample(WORDS, 2)
    k = rng.randint(2, n)
    return Block(_fill(rng, n, {k - 1: named, k: answer}, {named, answer}), QUESTIONS['successor'].format(named), k)


def chance(task: str, n: int) -> float:
    '''The chance level of a case (`sec:accuracy`): the probability of answering a prompt by naming, uniformly, a word compatible with its question; a word of the named category (averaged over the uniform category) in category and last_category, a word of the vocabulary in index and successor, and a number of the list in fixed_point.'''
    if task in ('category', 'last_category'):
        return sum(1 / len(words) for words in CATEGORIES.values()) / len(CATEGORIES)
    if task == 'fixed_point':
        return 1 / n
    return 1 / len(WORDS)


GENERATORS: dict[str, Callable[[random.Random, int], Block]] = {'index': index, 'category': category, 'last_category': last_category, 'fixed_point': fixed_point, 'successor': successor}
TASKS = (*GENERATORS, 'text')


def _rng(task: str, n: int, seed: int) -> random.Random:
    '''The generator of a case: a fixed seed, different for each task and length.'''
    return random.Random(seed + zlib.crc32(f'{task}/{n}'.encode()))


def blocks(task: str, n: int, count: int, seed: int = 0) -> list[list[Block]]:
    '''The first count prompts of a case, each as its solved examples (lists of min(n, EXAMPLE_LENGTH) words) and its measured block, all independent.'''
    rng, make = _rng(task, n, seed), GENERATORS[task]
    return [[make(rng, m) for m in (*[min(n, EXAMPLE_LENGTH)] * SOLVED_EXAMPLES, n)] for _ in range(count)]


def prompt_text(prompt: list[Block]) -> str:
    '''The text of a prompt: the solved examples with their answers and the measured block, which ends in "Answer:", separated by blank lines.'''
    *solved, last = prompt
    return ''.join(f'{b} {b.answer}\n\n' for b in solved) + str(last)


@cache
def books(split: str) -> tuple[str, ...]:
    '''The books of a split of PG-19 (test or validation).'''
    return tuple(lzma.decompress((DATA / f'pg19_{split}.txt.xz').read_bytes()).decode().replace('\r\n', '\n').split('\0'))


@cache
def text_tokenizers() -> tuple[PreTrainedTokenizerBase, ...]:
    '''One tokenizer per vocabulary for the shared PG-19 sample.'''
    import os

    from transformers import AutoTokenizer

    specs = [registry()[name] for name in ('qwen2.5-0.5b', 'llama-3.2-1b-base')]
    return tuple(AutoTokenizer.from_pretrained(s['hf'], revision=s['revision'], token=os.getenv('HF_TOKEN')) for s in specs)


def fragments(n: int, seed: int = 0, split: str = 'test', *, tokenizers: tuple[PreTrainedTokenizerBase, ...] | None = None) -> Iterator[str]:
    '''Uniform books without replacement and a uniform eligible paragraph in each, by rejection in random order.'''
    rng = _rng('text' if split == 'test' else f'text/{split}', n, seed)
    shelf = books(split)
    tokenizers = tokenizers or text_tokenizers()
    for book in rng.sample(shelf, len(shelf)):
        starts = [m.end() for m in re.finditer(r'(?:\A|\n[ \t]*\n)\s*(?=\S)', book)]
        rng.shuffle(starts)
        for a in starts:
            # Try a short prefix first. Only the complete suffix can disqualify a paragraph.
            end = min(len(book), a + 6 * n + 1000)
            while not all(len(tok(book[a:end], add_special_tokens=True, verbose=False).input_ids) >= n + (8 if end < len(book) else 0) for tok in tokenizers):
                if end == len(book):
                    break
                end = min(len(book), end + 6 * n)
            else:
                yield book[a:end]
                break


def encode(text: str, tokenizer: PreTrainedTokenizerBase, tokens: int | None = None) -> torch.Tensor:
    '''The token ids of a text with the special tokens that the tokenizer adds; with tokens, exactly the first tokens of them.'''
    ids = tokenizer(text, add_special_tokens=True, return_tensors='pt').input_ids[0]
    if tokens and len(ids) < tokens:
        raise ValueError(f'text of {len(ids)} tokens, {tokens} needed')
    return ids[:tokens] if tokens else ids


def prompts(task: str, n: int, tokenizer: PreTrainedTokenizerBase, count: int, seed: int = 0, split: str = 'test') -> list[Prompt]:
    '''The first count prompts of a case for one tokenizer.'''
    if task == 'text':
        if count > len(books(split)):
            raise ValueError(f'text({n}) requires {count} distinct books, {split} has {len(books(split))}')
        tiny = tokenizer.name_or_path == registry()['tiny-llama']['hf']
        texts = fragments(n, seed, split, tokenizers=(tokenizer,) if tiny else None)
        out = [Prompt(encode(t, tokenizer, n)) for _, t in zip(range(count), texts)]
        if len(out) != count:
            raise ValueError(f'text({n}) requires {count} distinct {split} books, only {len(out)} eligible')
        return out
    out = []
    for prompt in blocks(task, n, count, seed):
        answer = tokenizer(' ' + prompt[-1].answer, add_special_tokens=False).input_ids
        if len(answer) != 1:
            raise ValueError(f'{prompt[-1].answer!r} is not a single token')
        out.append(Prompt(encode(prompt_text(prompt), tokenizer), answer[0]))
    return out


def cases(lengths: dict[str, list[int]]) -> dict[str, tuple[str, int]]:
    '''The cases of a config block that maps each task to its lengths, by name: <task>_<N>.'''
    return {f'{task}_{n}': (task, n) for task, ns in lengths.items() for n in ns}


def corpus(count: int, source: str, chars: int, seed: int = 0, span: tuple[float, float] = (0.0, 1.0)) -> list[str]:
    '''count windows of chars characters of src/data/<source>.txt, each starting at a uniform line start inside the fraction span of the file and ending inside it; disjoint spans give disjoint windows.'''
    rng, text = random.Random(seed), (DATA / f'{source}.txt').read_text()
    text = text[int(span[0] * len(text)):int(span[1] * len(text))]
    starts = [0] + [i + 1 for i, ch in enumerate(text[:-chars]) if ch == '\n']
    return [text[s:s + chars] for s in (rng.choice(starts) for _ in range(count))]


def windows(tokenizer: PreTrainedTokenizerBase, spec: dict, count: int, tokens: int, seed: int) -> list[torch.Tensor]:
    '''count text windows of exactly tokens tokens from a corpus span (spec: source and span).'''
    texts = corpus(4 * count, chars=8 * tokens + 4000, seed=seed, **spec)
    ids = (encode(t, tokenizer)[:tokens] for t in texts)
    return [w for w in ids if len(w) == tokens][:count]
