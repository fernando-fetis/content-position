'''The moments of the phases e^(i (T - j) theta_f) of a RoPE plane in closed form (`prop:phase-moments`): the normalized Dirichlet kernel (`def:dirichlet-kernel`) and, on a context of n positions, the modulus of the center of mass, the variance and the modulus of the pseudo-variance of the phases; and the center of mass at every query of a sequence.'''
from __future__ import annotations

import numpy as np
import torch


def dirichlet(u: np.ndarray, n: float) -> np.ndarray:
    '''The normalized Dirichlet kernel delta_n(u) = sin(n u / 2) / (n sin(u / 2)), with delta_n(0) = 1.'''
    x = np.asarray(u, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(x != 0, np.sin(n * x / 2) / (n * np.sin(x / 2)), 1.0)


def center(theta: np.ndarray, n: float) -> np.ndarray:
    '''|zeta~^f| = |delta_n(theta_f)| on n context positions.'''
    return abs(dirichlet(theta, n))


def variance(theta: np.ndarray, n: float) -> np.ndarray:
    '''sigma_zeta,f^2 = 1 - delta_n(theta_f)^2 on n context positions.'''
    return 1 - dirichlet(theta, n) ** 2


def pseudo(theta: np.ndarray, n: float) -> np.ndarray:
    '''|s_zeta^f| = |delta_n(2 theta_f) - delta_n(theta_f)^2| on n context positions.'''
    return abs(dirichlet(2 * np.asarray(theta, float), n) - dirichlet(theta, n) ** 2)


def center_of_queries(theta: torch.Tensor, T: int) -> torch.Tensor:
    '''zt_r^f = mean over s = 1, ..., r - 1 of e^(i (r - s) theta_f) at every query r < T of a sequence, complex (T, F), float64 (one for r < 2, which has no context).'''
    r = torch.arange(T, dtype=torch.float64, device=theta.device)[:, None]
    n = (r - 1).clamp_min(1)
    # The sinc form avoids cancellation in 1 - exp(i theta) for slow planes.
    x = theta / (2 * torch.pi)
    amplitude = torch.sinc(n * x) / torch.sinc(x)
    center = amplitude * torch.exp(0.5j * r * theta)
    return torch.where(r >= 2, center, torch.ones_like(center))
