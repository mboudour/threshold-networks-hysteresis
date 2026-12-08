"""Order-interval (box) criterion for persistence of block states without equitability.

For a stable scalar equilibrium at stimulus u and feedback beta, the functions below
compute the largest interblock weight eta for which the forward-invariant boxes of
Theorem 4.5 exist. Low state: box [0, h]; high state: box [l, 1]. The admissible
fields must stay on the stable side of the scalar folds, where beta f < 1.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from model import ThresholdDistribution


def fold_fields(beta: float, dist: ThresholdDistribution, zmax: float = 12.0) -> list[float]:
    """Fields z with beta f(z) = 1 (scalar fold fields), sorted."""
    grid = np.linspace(1e-6, zmax, 20001)
    vals = beta * dist.pdf(grid) - 1.0
    roots = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa * fb < 0.0:
            roots.append(float(brentq(lambda z: beta * float(dist.pdf(z)) - 1.0, a, b, xtol=1e-14)))
    return sorted(roots)


def fold_stimuli(beta: float, dist: ThresholdDistribution) -> tuple[float, float]:
    """Lower and upper fold stimuli (u_-, u_+) of the scalar equation."""
    z = fold_fields(beta, dist)
    if len(z) != 2:
        raise ValueError("beta must exceed beta_c")
    us = sorted(zz - beta * float(dist.cdf(zz)) for zz in z)
    return us[0], us[1]


def eta_low(u: float, beta: float, dist: ThresholdDistribution, n: int = 4000) -> float:
    zm, _ = fold_fields(beta, dist)
    wmax = (zm - u) / beta
    if wmax <= 0:
        return 0.0
    w = np.linspace(0.0, wmax, n + 1)[1:-1]
    F = dist.cdf(u + beta * w)
    g = (w - F) / (1.0 - F)
    return float(max(0.0, g.max()))


def eta_high(u: float, beta: float, dist: ThresholdDistribution, n: int = 4000) -> float:
    _, zp = fold_fields(beta, dist)
    wmin = (zp - u) / beta
    if wmin >= 1:
        return 0.0
    w = np.linspace(max(wmin, 0.0), 1.0, n + 1)[1:]
    F = dist.cdf(u + beta * w)
    g = 1.0 - w / F
    return float(max(0.0, g.max()))


def eta_star(u: float, beta: float, dist: ThresholdDistribution) -> float:
    return min(eta_low(u, beta, dist), eta_high(u, beta, dist))


def interblock_weights(W: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """eta_i = total weight node i receives from outside its own block."""
    same = labels[:, None] == labels[None, :]
    return (W * (~same)).sum(axis=1)
