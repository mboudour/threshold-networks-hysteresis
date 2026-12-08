#!/usr/bin/env python3
"""Multistart census of stable quotient equilibria for m = 2, 3, 4 symmetric blocks.

Complements the continuation in 04_multicommunity.py: for each epsilon, all initial
conditions on the grid {0, 0.1, ..., 1}^m (m <= 3) or {0, 0.2, ..., 1}^4 plus 2000
uniform random states are integrated simultaneously (classical RK4, dt = 0.05, until
max |dx/dt| < 1e-9 or t = 1000), polished by Newton's method and classified by the
eigenvalues of the exact Jacobian. Same beta = 4 and midpoint stimulus as Figure 6.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold, community_matrix, equilibrium_stability, vector_field  # noqa: E402
from box import fold_stimuli  # noqa: E402

BETA = 4.0


def census(m, eps, u, dist, starts):
    B = community_matrix(m, eps)
    X = starts.copy()
    dt = 0.05
    f = lambda Y: -Y + dist.cdf(u + BETA * Y @ B.T)
    for step in range(20000):
        k1 = f(X); k2 = f(X + 0.5 * dt * k1); k3 = f(X + 0.5 * dt * k2); k4 = f(X + dt * k3)
        X = X + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if step % 100 == 0 and np.max(np.abs(f(X))) < 1e-9:
            break
    found = []
    for x in np.unique(np.round(X, 3), axis=0):
        sol = root(lambda y: vector_field(y, u, BETA, B, dist), x, tol=1e-13)
        y = sol.x
        if np.max(np.abs(vector_field(y, u, BETA, B, dist))) > 1e-10:
            continue
        stable, _, _ = equilibrium_stability(y, u, BETA, B, dist)
        if stable and not any(np.max(np.abs(y - z)) < 1e-7 for z in found):
            found.append(y)
    return found


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    um, up = fold_stimuli(BETA, dist)
    u = 0.5 * (um + up)
    rng = np.random.default_rng(2026)
    rows = []
    eps_grid = np.round(np.linspace(0.0, 0.22, 56), 6)
    for m in (2, 3, 4):
        h = 0.1 if m <= 3 else 0.2
        grid = np.asarray(list(product(np.arange(0.0, 1.0 + 1e-9, h), repeat=m)))
        starts = np.vstack([grid, rng.random((2000, m))])
        for eps in eps_grid:
            found = census(m, float(eps), u, dist, starts)
            n_hom = sum(np.ptp(y) < 1e-6 for y in found)
            rows.append({"m": m, "epsilon": float(eps), "stable_total": len(found),
                         "stable_homogeneous": int(n_hom), "n_starts": len(starts)})
        print(m, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "multistart_stable_counts.csv", index=False)
    tracked = pd.read_csv(OUTPUT_DIR / "multicommunity_stable_counts.csv")
    tracked["epsilon"] = tracked["epsilon"].round(6)
    merged = out.merge(tracked, on=["m", "epsilon"], how="left")
    merged.to_csv(OUTPUT_DIR / "multistart_vs_tracked.csv", index=False)
    print(out.pivot(index="epsilon", columns="m", values="stable_total").to_string())


if __name__ == "__main__":
    main()
