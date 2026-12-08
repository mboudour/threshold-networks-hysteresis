#!/usr/bin/env python3
"""Verify the weak-coupling product branches and their first derivatives."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold, community_matrix, equilibrium_stability, vector_field  # noqa: E402


def scalar_equilibria(u: float, beta: float, dist: GammaThreshold) -> list[float]:
    grid = np.linspace(0.0, 1.0, 5001)
    g = lambda x: -x + float(dist.cdf(u + beta*x))
    values = np.asarray([g(x) for x in grid])
    roots: list[float] = []
    for left, right, fl, fr in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if fl*fr < 0.0:
            candidate = float(brentq(g, left, right, xtol=1e-14, rtol=1e-14))
            if not any(abs(candidate-old) < 1e-9 for old in roots):
                roots.append(candidate)
    return sorted(roots)


def scalar_fold_stimuli(beta: float, dist: GammaThreshold) -> list[float]:
    zgrid = np.linspace(1e-6, 9.0, 10000)
    h = lambda z: beta*float(dist.pdf(z)) - 1.0
    values = np.asarray([h(z) for z in zgrid])
    return sorted(
        float(z - beta*dist.cdf(z))
        for z in [brentq(h, l, r) for l, r, fl, fr in zip(zgrid[:-1], zgrid[1:], values[:-1], values[1:]) if fl*fr < 0.0]
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    beta = 4.0
    folds = scalar_fold_stimuli(beta, dist)
    u = 0.5*(folds[0] + folds[1])
    roots = scalar_equilibria(u, beta, dist)
    low, _, high = roots
    m = 3
    L = np.full((m, m), 1.0/(m-1))
    np.fill_diagonal(L, -1.0)
    epsilons = [1e-3, 5e-4, 2e-4, 1e-4]
    rows: list[dict[str, float | int | bool | str]] = []

    for labels in product((0, 1), repeat=m):
        y0 = np.asarray([low if label == 0 else high for label in labels], dtype=float)
        z = u + beta*y0
        slope_factor = beta*dist.pdf(z)/(1.0-beta*dist.pdf(z))
        predicted = slope_factor*(L @ y0)
        for epsilon in epsilons:
            B = community_matrix(m, epsilon)
            sol = root(lambda y: vector_field(y, u, beta, B, dist), y0 + epsilon*predicted, tol=1e-12)
            if not sol.success:
                raise RuntimeError(f"root failure for {labels}, epsilon={epsilon}")
            state = np.asarray(sol.x, dtype=float)
            stable, max_real, _ = equilibrium_stability(state, u, beta, B, dist)
            finite_difference = (state-y0)/epsilon
            derivative_error = float(np.linalg.norm(finite_difference-predicted, ord=np.inf))
            state_error = float(np.linalg.norm(state-y0-epsilon*predicted, ord=np.inf))
            rows.append({
                "word": "".join(str(label) for label in labels),
                "epsilon": epsilon,
                "stable": stable,
                "max_real_eigenvalue": max_real,
                "derivative_error_inf": derivative_error,
                "second_order_ratio": state_error/epsilon**2,
            })

    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_DIR / "weak_coupling_displacement_check.csv", index=False)
    summary = frame.groupby("epsilon").agg(
        branches=("word", "nunique"),
        stable_branches=("stable", "sum"),
        maximum_derivative_error=("derivative_error_inf", "max"),
        maximum_second_order_ratio=("second_order_ratio", "max"),
    ).reset_index()
    summary.to_csv(OUTPUT_DIR / "weak_coupling_displacement_summary.csv", index=False)
    print(summary.to_string(index=False))
    if not bool(frame["stable"].all()):
        raise RuntimeError("a product branch lost stability inside the audit interval")


if __name__ == "__main__":
    main()
