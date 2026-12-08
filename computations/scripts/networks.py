"""Synthetic and empirical nearly decomposable networks and full-network utilities."""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp

from model import ThresholdDistribution


def synthetic_sbm(sizes=(20, 25, 30), p_in=0.4, p_out=0.03, seed=7):
    """Stochastic block model with unequal blocks (not equitable)."""
    rng = np.random.default_rng(seed)
    while True:
        G = nx.stochastic_block_model(
            list(sizes),
            [[p_in if a == b else p_out for b in range(len(sizes))] for a in range(len(sizes))],
            seed=int(rng.integers(1_000_000_000)),
        )
        labels = np.asarray([G.nodes[i]["block"] for i in G])
        ok = nx.is_connected(G) and all(
            nx.is_connected(G.subgraph(np.flatnonzero(labels == a))) for a in range(len(sizes))
        )
        if ok:
            return nx.to_numpy_array(G), labels


def karate_network():
    """Zachary's karate club (interaction-count weights) with faction labels."""
    G = nx.karate_club_graph()
    labels = np.asarray([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in G])
    return nx.to_numpy_array(G, weight="weight"), labels, G


def scaled_matrix(A: np.ndarray, labels: np.ndarray, kappa: float) -> np.ndarray:
    """Row-normalize A_in + kappa*A_out. kappa=0 is block diagonal, kappa=1 the network."""
    same = labels[:, None] == labels[None, :]
    M = A * same + kappa * A * (~same)
    return M / M.sum(axis=1, keepdims=True)


def field(x, u, beta, W, theta=0.0):
    return u + theta + beta * W @ x


def relax(x0, u, beta, W, dist: ThresholdDistribution, theta=0.0, T=400.0):
    f = lambda t, x: -x + dist.cdf(field(x, u, beta, W, theta))
    sol = solve_ivp(f, (0.0, T), np.asarray(x0, float), method="LSODA", rtol=1e-9, atol=1e-11)
    y = sol.y[:, -1]
    if not np.all(np.isfinite(y)):
        sol = solve_ivp(f, (0.0, T), np.asarray(x0, float), method="RK45", rtol=1e-9, atol=1e-11)
        y = sol.y[:, -1]
    return np.clip(y, 0.0, 1.0)


def residual(x, u, beta, W, dist, theta=0.0):
    return float(np.max(np.abs(-x + dist.cdf(field(x, u, beta, W, theta)))))


def jacobian(x, u, beta, W, dist, theta=0.0):
    q = dist.pdf(field(x, u, beta, W, theta))
    return -np.eye(len(x)) + beta * q[:, None] * W


def spectral_abscissa(x, u, beta, W, dist, theta=0.0):
    return float(np.max(np.linalg.eigvals(jacobian(x, u, beta, W, dist, theta)).real))


def stable_equilibria(u, beta, W, dist, inits, theta=0.0, tol=1e-5):
    found = []
    for x0 in inits:
        x = relax(x0, u, beta, W, dist, theta)
        if residual(x, u, beta, W, dist, theta) > 1e-7:
            x = relax(x, u, beta, W, dist, theta, T=2000.0)
        if residual(x, u, beta, W, dist, theta) > 1e-7:
            continue
        if spectral_abscissa(x, u, beta, W, dist, theta) >= -1e-8:
            continue
        if not any(np.max(np.abs(x - y)) < tol for y in found):
            found.append(x)
    return found


def standard_inits(labels, n_random=200, n_bernoulli=100, seed=11):
    rng = np.random.default_rng(seed)
    m = int(labels.max()) + 1
    inits = []
    for bits in np.ndindex(*(2,) * m):
        inits.append(np.asarray(bits, float)[labels])
    inits += [rng.random(len(labels)) for _ in range(n_random)]
    inits += [(rng.random(len(labels)) < p).astype(float) for p in np.linspace(0.05, 0.95, n_bernoulli)]
    return inits
