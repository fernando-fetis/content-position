'''The pure tasks of `prop:pure-tasks`, a single RoPE head identified with its logit L(x, j) (`eq:rope-logit`; a fixed query and keys that depend only on the symbol), its training on the attention, the components of its counterfactual matrix (`def:components`) and the component edits. Positions j in [N], N = T - 1; the query is at T.'''
from __future__ import annotations

import numpy as np
import torch

TASKS = ('search', 'shift', 'fixed_point')  # the order sets the seed of each task's test and tracking contexts
VERTEX = {'shift': 0, 'search': 1, 'fixed_point': 2}  # index of the task's component in (p, s, epsilon)


def frequencies(kind: str, N: int, d_h: int, base: float) -> np.ndarray:
    '''The F = d_h / 2 frequencies of the head, f = 1, ..., F: the geometric progression of the models, theta_f = base^(-(f-1)/F), or the arithmetic one of `prop:harmonic-rope`, theta_f = 2 pi (f - 1) / N (its F = floor(N / 2) + 1 planes when d_h = 2 (floor(N / 2) + 1)).'''
    F = d_h // 2
    if kind == 'geometric':
        return base ** (-np.arange(F) / F)
    return 2 * np.pi * np.arange(F) / N


def contexts(task: str, n: int, N: int, V: int, shift: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    '''n contexts (n, N) of symbols in {0, ..., V - 1} and their answers (0-based positions). search: symbol 0 (the searched one, B = {0}) at a uniform answer, the others uniform in {1, ..., V - 1}; shift: uniform symbols, answer at position T - u_0, u_0 = shift; fixed_point: V = N, symbol pi(t) - 1 at 0-based position t - 1 for a uniform permutation pi of [N] with exactly one fixed point, the answer.'''
    if task == 'search':
        x = rng.integers(1, V, (n, N))
        ans = rng.integers(0, N, n)
        x[np.arange(n), ans] = 0
    elif task == 'shift':
        x = rng.integers(0, V, (n, N))
        ans = np.full(n, N + 1 - shift - 1)
    else:
        if V != N:
            raise ValueError(f'fixed_point needs V = N, got V = {V}, N = {N}')
        x, ans = np.empty((n, N), int), rng.integers(0, N, n)
        for k in range(n):
            rest = np.delete(np.arange(N), ans[k])
            while True:
                perm = rng.permutation(rest)
                if not np.any(perm == rest):
                    break
            x[k, rest], x[k, ans[k]] = perm, ans[k]
    return x, ans


class Head(torch.nn.Module):
    '''One RoPE head: a fixed query q (d_h,) and one key per symbol (V, d_h), planes (2f, 2f + 1) as complex numbers; table() is L(x, j) for every symbol and position (V, N).'''

    def __init__(self, V: int, N: int, theta: np.ndarray, init: float) -> None:
        super().__init__()
        d_h = 2 * len(theta)
        self.q = torch.nn.Parameter(init * torch.randn(d_h, dtype=torch.float64))
        self.k = torch.nn.Parameter(init * torch.randn(V, d_h, dtype=torch.float64))
        self.register_buffer('zeta', torch.exp(1j * torch.as_tensor((N + 1 - np.arange(1, N + 1))[None, :] * theta[:, None])))  # (F, N), e^{i (T - j) theta_f}
        self.d_h = d_h

    def table(self) -> torch.Tensor:
        q = torch.complex(self.q[0::2], self.q[1::2])
        k = torch.complex(self.k[:, 0::2], self.k[:, 1::2])
        return torch.real((q[None, :] * k.conj()) @ self.zeta) / self.d_h ** 0.5


def matrices(L: np.ndarray, x: np.ndarray) -> np.ndarray:
    '''The counterfactual matrices A (n, N, N), A_ij = L(x_i, j) (`def:counterfactual-matrix`).'''
    return L[x]


def components(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''mu (n,), p (n, N), s (n, N), epsilon (n, N, N) of each matrix (`def:components`): p_j the column means and s_i the row means, centred.'''
    mu = A.mean((1, 2))
    p = A.mean(1) - mu[:, None]
    s = A.mean(2) - mu[:, None]
    return mu, p, s, A - mu[:, None, None] - p[:, None, :] - s[:, :, None]


def behavior(A: np.ndarray) -> np.ndarray:
    '''b_h over a set of contexts (`def:behavior`, `sec:models`): the variances of p, s and epsilon averaged over contexts, divided by their sum.'''
    _, p, s, e = components(A)
    v = np.array([(p ** 2).mean(), (s ** 2).mean(), (e ** 2).mean()])
    return v / v.sum()


def solved(lam: np.ndarray, ans: np.ndarray) -> np.ndarray:
    '''Per context, whether the largest logit is at the answer and only there (solving a task, `sec:pure-tasks`).'''
    a = lam[np.arange(len(ans)), ans]
    other = np.where(np.arange(lam.shape[1])[None, :] == ans[:, None], -np.inf, lam)
    return a > other.max(1)


def edited(A: np.ndarray, k: int, keep: bool) -> np.ndarray:
    '''The context logits mu + K_t (keep) or lambda_t - K_t, with K the component k = 0, 1, 2 of (p, s, epsilon) and K_t its diagonal value (p_t, s_t, epsilon_tt).'''
    mu, p, s, e = components(A)
    t = np.arange(A.shape[1])
    K = (p, s, e[:, t, t])[k]
    lam = A[:, t, t]
    return mu[:, None] + K if keep else lam - K


def train(head: Head, task: str, cfg: dict, seed: int, track: np.ndarray) -> np.ndarray:
    '''Adam with cosine decay to zero on the cross-entropy of the softmax of the context logits lambda_t against the answer, fresh contexts each step; returns b_h on the tracking contexts at the steps of track (tracked steps, 3).'''
    tc = cfg['train']
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(head.parameters(), lr=tc['lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc['steps'])
    trajectory = []
    for step in range(tc['steps'] + 1):
        if step in tc['track']:
            with torch.no_grad():
                trajectory.append(behavior(matrices(head.table().numpy(), track)))
        if step == tc['steps']:
            break
        x, ans = contexts(task, tc['batch'], cfg['N'], cfg['V'], cfg['shift'], rng)
        L = head.table()
        lam = L[torch.as_tensor(x), torch.arange(cfg['N'])[None, :]]
        out = torch.nn.functional.cross_entropy(lam, torch.as_tensor(ans))
        opt.zero_grad(), out.backward(), opt.step(), sched.step()
    return np.array(trajectory)


def harmonic_keys(L0: np.ndarray, d_h: int) -> tuple[np.ndarray, np.ndarray]:
    '''The head of `prop:harmonic-rope` for a logit table L0 (V, N): query sqrt(d_h) on the real axis of each plane and, per symbol, the key conj(a_x(m)) of the Fourier coefficients of u -> L0(x, T - u); requires d_h = 2 (floor(N / 2) + 1).'''
    V, N = L0.shape
    M = N // 2
    assert d_h == 2 * (M + 1)
    u = np.arange(1, N + 1)
    g = L0[:, N - u]  # g_x(u) = L0(x, T - u), 0-based position T - u - 1 = N - u
    m = np.arange(M + 1)
    ghat = (g[:, None, :] * np.exp(-2j * np.pi * m[:, None] * u[None, :] / N)[None]).mean(2)
    a = np.where((m == 0) | (2 * m == N), ghat, 2 * ghat)
    k = np.conj(a)
    q = np.zeros(d_h)
    q[0::2] = np.sqrt(d_h)
    K = np.zeros((V, d_h))
    K[:, 0::2], K[:, 1::2] = k.real, k.imag
    return q, K

