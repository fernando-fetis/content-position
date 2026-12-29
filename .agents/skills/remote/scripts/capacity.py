'''Check the peak shapes of production inference and the smaller model's larger microbatch on Modal.'''
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ['.', 'experiments/01_measure', 'experiments/03_causal', 'experiments/05_finetune']
from src.core.evaluation import answer_scores
from src.core.models import Model
from src.core.partial_rope import partial_rope, partial_rope_train
from src.core.tasks import prompts
from src.utils.results import experiment_config
from measure import measure
from parts import part_edit
from train import corpus, finetune


def report(name: str) -> None:
    torch.cuda.synchronize()
    print(f'{name}: peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB allocated, {torch.cuda.max_memory_reserved()/2**30:.2f} GiB reserved')
    torch.cuda.reset_peak_memory_stats()


def inference(name: str) -> None:
    m = Model(name, 'cuda', mlp_chunk=2048)
    g = m.geometry
    long = prompts('index', 16384, m.tokenizer, 1)[0]
    print(name, len(long.ids), 'tokens')
    stats = measure(m, long.ids)
    assert all(np.isfinite(v).all() for v in stats.values())
    report('01')
    with part_edit(m, {l: np.arange(g.n_heads) for l in range(g.n_layers)}, 'ps', chunk=64):
        assert np.isfinite(answer_scores(m, prompts('category', 4096, m.tokenizer, 1)[0])[0])
    report('03')
    mask = np.zeros((g.n_layers, g.n_kv_heads, g.n_freqs), bool)
    mask[..., ::4] = True
    with partial_rope(m, mask, chunk=32):
        assert np.isfinite(answer_scores(m, long)[0])
    report('04')


def training() -> None:
    m = Model('qwen2.5-0.5b', 'cuda')
    cfg = experiment_config('05_finetune')
    g = m.geometry
    mask = np.zeros((g.n_layers, g.n_kv_heads, g.n_freqs), bool)
    mask[..., ::4] = True
    tokens = corpus(m, cfg['data'], 65536, Path('/tmp/pilot.npy'))
    with partial_rope_train(m, mask):
        _, losses = finetune(m, tokens, cfg['seq'], cfg['batch'], cfg['micro']['default'], cfg['optimizer'], cfg['train_dtype'], [], dict)
    print('training loss', losses)
    assert np.isfinite(losses).all()
    report('05')


if __name__ == '__main__':
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    training()
    for name in ['llama-3.1-8b-base', 'qwen2.5-7b']:
        gc.collect()
        torch.cuda.empty_cache()
        inference(name)
