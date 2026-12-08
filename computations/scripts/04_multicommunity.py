#!/usr/bin/env python3
"""Count stable equilibria in weakly coupled systems with two to four communities."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    GammaThreshold,
    binary_product_seeds,
    community_matrix,
    equilibrium_stability,
    find_equilibria,
    unique_rows,
)


def scalar_equilibria(u: float, beta: float, dist: GammaThreshold) -> list[float]:
    def g(x: float) -> float:
        return -x + float(dist.cdf(u + beta * x))

    grid = np.linspace(0.0, 1.0, 5001)
    values = np.asarray([g(x) for x in grid])
    roots: list[float] = []
    for left, right, fl, fr in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if abs(fl) < 1e-12:
            candidate = float(left)
        elif fl * fr < 0.0:
            candidate = float(brentq(g, left, right, xtol=1e-13, rtol=1e-13))
        else:
            continue
        if not any(abs(candidate - old) < 1e-8 for old in roots):
            roots.append(candidate)
    return sorted(roots)


def scalar_fold_stimuli(beta: float, dist: GammaThreshold) -> list[float]:
    def h(z: float) -> float:
        return beta * float(dist.pdf(z)) - 1.0

    zgrid = np.linspace(1e-6, 9.0, 10000)
    vals = np.asarray([h(z) for z in zgrid])
    roots: list[float] = []
    for left, right, fl, fr in zip(zgrid[:-1], zgrid[1:], vals[:-1], vals[1:]):
        if fl * fr < 0.0:
            z = float(brentq(h, left, right))
            roots.append(z - beta * float(dist.cdf(z)))
    return sorted(roots)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    beta = 4.0
    folds = scalar_fold_stimuli(beta, dist)
    if len(folds) != 2:
        raise RuntimeError(f"expected two scalar folds, found {folds}")
    u = 0.5 * (folds[0] + folds[1])
    scalar_roots = scalar_equilibria(u, beta, dist)
    if len(scalar_roots) != 3:
        raise RuntimeError(f"expected three scalar equilibria, found {scalar_roots}")
    low, _, high = scalar_roots

    eps_grid = np.linspace(0.0, 0.22, 111)
    count_rows: list[dict[str, float | int]] = []
    state_rows: list[dict[str, float | int | bool]] = []

    for m in (2, 3, 4):
        previous: list[np.ndarray] = []
        binary = binary_product_seeds(m, low=low, high=high)
        for epsilon in eps_grid:
            B = community_matrix(m, float(epsilon))
            seeds = binary + previous + [np.full(m, scalar_roots[1])]
            equilibria = find_equilibria(u, beta, B, dist, seeds)
            stable_states: list[np.ndarray] = []
            for x in equilibria:
                stable, max_real, _ = equilibrium_stability(x, u, beta, B, dist)
                if stable:
                    stable_states.append(x)
                row: dict[str, float | int | bool] = {
                    "m": m,
                    "epsilon": float(epsilon),
                    "stable": stable,
                    "max_real_eigenvalue": max_real,
                    "mean": float(np.mean(x)),
                    "contrast": float(np.max(x) - np.min(x)),
                }
                for idx, value in enumerate(x, start=1):
                    row[f"x{idx}"] = float(value)
                state_rows.append(row)
            previous = unique_rows(stable_states)
            count_rows.append({"m": m, "epsilon": float(epsilon), "stable_count": len(previous)})

    counts = pd.DataFrame(count_rows)
    states = pd.DataFrame(state_rows)
    counts.to_csv(OUTPUT_DIR / "multicommunity_stable_counts.csv", index=False)
    states.to_csv(OUTPUT_DIR / "multicommunity_equilibria.csv", index=False)
    pd.DataFrame(
        [{"beta": beta, "u": u, "scalar_low": low, "scalar_middle": scalar_roots[1], "scalar_high": high}]
    ).to_csv(OUTPUT_DIR / "multicommunity_parameters.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(4.4, 3.15), constrained_layout=True)
    styles = {2: ("o", "#205493"), 3: ("s", "#b23a48"), 4: ("^", "#2a9d8f")}
    for m, part in counts.groupby("m"):
        marker, colour = styles[int(m)]
        ax.step(part["epsilon"], part["stable_count"], where="post", lw=1.4, color=colour, label=rf"$m={m}$")
        ax.scatter(part["epsilon"][::8], part["stable_count"][::8], marker=marker, s=16, color=colour)
    census_file = OUTPUT_DIR / "multistart_stable_counts.csv"
    if census_file.exists():
        census = pd.read_csv(census_file)
        for m, part in census.groupby("m"):
            marker, colour = styles[int(m)]
            sel = part.iloc[::2]
            ax.scatter(sel["epsilon"], sel["stable_total"], marker=marker, s=26, facecolors="none",
                       edgecolors=colour, linewidths=0.8, zorder=4)
    from box import eta_star  # local import keeps the original pipeline order
    ax.axvspan(0.0, eta_star(u, beta, dist), color="#2a9d8f", alpha=0.18, lw=0)
    ax.set(
        xlabel=r"interblock weight $\varepsilon$",
        ylabel="stable equilibria",
        title=r"Stable equilibria of the quotient ($\beta=4$)",
    )
    ax.legend(frameon=False)
    fig.savefig(FIGURE_DIR / "fig05_multicommunity_counts.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig05_multicommunity_counts.png", dpi=300, bbox_inches="tight")

    print(f"Scalar bistable midpoint u={u:.10f}; roots={scalar_roots}")
    print(counts.groupby("m").agg(initial=("stable_count", "first"), minimum=("stable_count", "min")).to_string())


if __name__ == "__main__":
    main()
