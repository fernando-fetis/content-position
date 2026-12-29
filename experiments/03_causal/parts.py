'''The part edit: in chosen query heads, at every query r, the logit of every context key t in [r-1] becomes mu_r plus some of the diagonal parts s_t, p_t, epsilon_tt of the counterfactual matrix at r (`def:components`); the first token and the query keep their logits. The parts come in closed form from running means (`prop:plane-closed-forms`): with w_t = q_r conj(k_t) per plane, its center of mass w~_r over the context (q_r times the conjugate of the running mean of the keys) and the center of the phases zeta~_r, mu = Re[w~ zeta~], s_t = Re[w_t zeta~] - mu, p_t = Re[w~ zeta_t] - mu, epsilon_tt = lambda_t - mu - s_t - p_t, summed over planes and scaled; float64.'''
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.analysis import counterfactual as cf
from src.analysis import phases
from src.core.models import Model, repeat_kv, rotate, stream_qk, use_attention
from src.core.partial_rope import prediction_drift, store_unrotated


class PartLogits:
    '''The parts of the logits of some heads at every query of one sequence, from unrotated qu, ku and rotated qr, kr, all (heads, T, head_dim); float64. Each inner product Re[x conj(y)] of planes is taken as the real one of (Re, Im).'''

    def __init__(self, qu: torch.Tensor, ku: torch.Tensor, qr: torch.Tensor, kr: torch.Tensor, theta: torch.Tensor, scaling: float) -> None:
        Fp, T = theta.shape[0], qu.shape[1]
        theta, self.scaling = theta.to(qu.device, torch.float64), scaling
        qu, self.ku, self.qr, self.kr = qu.double(), ku.double(), qr.double(), kr.double()
        qc, kc = torch.complex(qu[..., :Fp], qu[..., Fp:]), torch.complex(self.ku[..., :Fp], self.ku[..., Fp:])
        flat = lambda z: torch.cat([z.real, z.imag], -1)
        self.r = torch.arange(T, device=qu.device)
        zt = phases.center_of_queries(theta, T)
        kbar = (torch.cumsum(kc, 1)[:, (self.r - 1).clamp_min(0)] - kc[:, :1]) / (self.r - 1).clamp_min(1)[None, :, None]  # mean key over the context 1, ..., r - 1
        wbar = qc * kbar.conj()
        self.mu = (wbar * zt[None]).real.sum(-1) * scaling  # (heads, T)
        ang = self.r.double()[:, None] * theta[None]
        e_pos = torch.polar(torch.ones_like(ang), ang)  # e^(i s theta_f), (T, F)
        self.qz, self.wbar_r, self.e_pos = flat(qc * zt[None]), flat(wbar * e_pos[None]), flat(e_pos)

    def part(self, x: str, a: int, b: int) -> torch.Tensor:
        '''s, p or e = lambda - mu - s - p at the queries a, ..., b - 1 over the keys 0, ..., b - 1, (heads, b - a, b).'''
        mu = self.mu[:, a:b, None]
        if x == 's':
            return self.qz[:, a:b] @ self.ku[:, :b].transpose(-1, -2) * self.scaling - mu
        if x == 'p':
            return self.wbar_r[:, a:b] @ self.e_pos[:b].T * self.scaling - mu
        return self.qr[:, a:b] @ self.kr[:, :b].transpose(-1, -2) * self.scaling - mu - self.part('s', a, b) - self.part('p', a, b)

    def edited(self, a: int, b: int, keep: str) -> torch.Tensor:
        '''The logits of the queries a, ..., b - 1 after the edit keeping the parts named in keep (letters s, p, e), those of the first token and of the query intact, -inf beyond the causal mask.'''
        new = self.mu[:, a:b, None].repeat(1, 1, b)
        for x in keep:
            new += self.part(x, a, b)
        r = self.r[a:b]
        new[:, r - a, r] = (self.qr[:, a:b] * self.kr[:, a:b]).sum(-1) * self.scaling
        new[:, :, 0] = (self.qr[:, a:b] * self.kr[:, :1]).sum(-1) * self.scaling
        return new.masked_fill(self.r[None, :b] > r[:, None], float('-inf'))


@contextmanager
def part_edit(m: Model, heads: dict[int, np.ndarray], keep: str, chunk: int = 64) -> Iterator[None]:
    '''Inside the context every forward pass (one sequence at a time) edits the query heads heads[layer] of each layer, keeping mu and the parts named in keep (letters s, p, e); the edited heads attend in query chunks, in float64.'''
    g = m.geometry
    if any(x not in 'spe' for x in keep):
        raise ValueError(f'keep names the parts with the letters s, p, e, got {keep!r}')
    edited = {l: np.asarray(h, int) for l, h in heads.items() if len(h)}
    theta = g.theta()

    def attention(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor | None, dropout: float = 0.0, scaling: float | None = None, **kw: object) -> tuple[torch.Tensor, None]:
        layer = module.layer_idx
        B, H, T, D = query.shape
        scaling = scaling if scaling is not None else D ** -0.5
        G = H // key.shape[1]
        kr, v = repeat_kv(key, G), repeat_kv(value, G)
        out = F.scaled_dot_product_attention(query, kr, v, is_causal=True, scale=scaling)
        if layer not in edited:
            return out.transpose(1, 2).contiguous(), None
        if B != 1:
            raise ValueError('part_edit runs one sequence at a time')
        idx = torch.as_tensor(edited[layer], device=query.device)
        u = unrot.pop(layer)
        parts = PartLogits(u['q'][0, idx], repeat_kv(u['k'], G)[0, idx], query[0, idx], kr[0, idx], theta, scaling)
        vv = v[0, idx].double()
        o = torch.empty(len(idx), T, D, device=query.device, dtype=torch.float64)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            o[:, a:b] = torch.softmax(parts.edited(a, b, keep), -1) @ vv[:, :b]
        out[:, idx] = o.to(out.dtype)[None]
        return out.transpose(1, 2).contiguous(), None

    with store_unrotated(m, set(edited)) as unrot, use_attention(m, attention):
        yield


@torch.no_grad()
def check_edited_logits(m: Model, ids: torch.Tensor, keep: str) -> float:
    '''Largest absolute deviation, over layers, heads and keys, between the edited logits of the last query of ids (PartLogits.edited) and those built from the explicit matrix cf.matrix: the diagonal of its mean plus the parts in keep (row and column means), and the intact logits of the first token and the query; both in float64 (zero up to rounding, about 1e-12).'''
    theta, T = m.geometry.theta(), len(ids)
    r, worst = T - 1, 0.0
    ang = torch.arange(r - 1, 0, -1, dtype=torch.float64)[:, None] * theta[None]
    v = torch.stack([torch.cos(ang), -torch.sin(ang)], -1)
    pos = (torch.arange(T, dtype=torch.float64)[:, None] * theta[None])[:, None, :]
    flat = lambda x: torch.cat([x[..., 0], x[..., 1]], -1).transpose(0, 1)  # (heads, T, head_dim)

    def on_layer(layer: int, Q: torch.Tensor, K: torch.Tensor) -> None:
        nonlocal worst
        q, k = Q.double().cpu(), K.double().cpu()  # (T, heads, F, 2)
        qr, kr = rotate(q, pos), rotate(k, pos)
        A = cf.matrix(cf.Factors(cf.factors(m, q[r], k, r).u, v))  # (heads, N, N), N = r - 1 context positions
        mu = A.mean((1, 2))[:, None]
        parts = {'s': A.mean(2) - mu, 'p': A.mean(1) - mu}
        parts['e'] = A.diagonal(0, 1, 2) - mu - parts['s'] - parts['p']
        expected = (qr[r][None] * kr).sum((-2, -1)).T * m.scaling  # (heads, T)
        expected[:, 1:r] = mu + sum(parts[x] for x in keep)
        got = PartLogits(flat(q), flat(k), flat(qr), flat(kr), theta, m.scaling).edited(r, r + 1, keep)[:, 0]
        worst = max(worst, float((got - expected).abs().max()))

    with stream_qk(m, on_layer):
        m.model(ids[None].to(m.device), logits_to_keep=1, use_cache=False)
    return worst


@torch.no_grad()
def check_identity(m: Model, ids: torch.Tensor) -> float:
    '''Check against unedited float64 attention, and compare the output distribution to native SDPA.'''
    def reference(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor | None, scaling: float | None = None, **kw: object) -> tuple[torch.Tensor, None]:
        groups = query.shape[1] // key.shape[1]
        scores = (query.double() @ repeat_kv(key, groups).double().transpose(-1, -2)) * (scaling or m.scaling)
        mask = torch.ones_like(scores, dtype=torch.bool).tril()
        out = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ repeat_kv(value, groups).double()
        return out.to(query.dtype).transpose(1, 2).contiguous(), None

    g = m.geometry
    base = m.model(ids[None].to(m.device), use_cache=False).logits[0].double()
    with part_edit(m, {l: np.arange(g.n_heads) for l in range(g.n_layers)}, 'spe', chunk=5):
        edited = m.model(ids[None].to(m.device), use_cache=False).logits[0].double()
    if prediction_drift(base, edited) > 1e-6:
        raise ValueError('keeping all parts changes next-token probabilities')
    with use_attention(m, reference):
        expected = m.model(ids[None].to(m.device), use_cache=False).logits[0].double()
    return float((edited - expected).abs().max())
