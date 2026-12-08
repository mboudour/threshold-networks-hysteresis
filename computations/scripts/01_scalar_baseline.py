#!/usr/bin/env python3
"""Reproduce the scalar threshold cusp and equilibrium branches."""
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

from model import GammaThreshold, scalar_cusp  # noqa: E402


def fold_fields(dist: GammaThreshold, beta: float, zmax: float = 10.0) -> list[float]:
    grid = np.linspace(1e-6, zmax, 10000)
    values = beta * dist.pdf(grid) - 1.0
    roots: list[float] = []
    for left, right, fl, fr in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if fl == 0.0:
            roots.append(float(left))
        elif fl * fr < 0.0:
            roots.append(float(brentq(lambda z: beta * float(dist.pdf(z)) - 1.0, left, right)))
    return roots


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    alpha = 1.0
    cusp = scalar_cusp(dist, alpha)
    pd.DataFrame([cusp]).to_csv(OUTPUT_DIR / "scalar_cusp.csv", index=False)

    betas = [3.0, cusp["beta_c"], 4.0, 5.0]
    rows: list[dict[str, float | bool]] = []
    fold_rows: list[dict[str, float]] = []
    z = np.linspace(1e-5, 9.0, 6000)
    for beta in betas:
        x = dist.cdf(z)
        u = (z - beta * x) / alpha
        stable = beta * dist.pdf(z) < 1.0
        for zi, xi, ui, si in zip(z, x, u, stable):
            rows.append({"beta": beta, "z": zi, "u": ui, "x": xi, "stable": bool(si)})
        for zf in fold_fields(dist, beta):
            fold_rows.append(
                {
                    "beta": beta,
                    "z": zf,
                    "u": (zf - beta * float(dist.cdf(zf))) / alpha,
                    "x": float(dist.cdf(zf)),
                }
            )
    branches = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    branches.to_csv(OUTPUT_DIR / "scalar_branches.csv", index=False)
    folds.to_csv(OUTPUT_DIR / "scalar_folds.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)

    zpdf = np.linspace(0.0, 7.5, 800)
    axes[0].plot(zpdf, dist.pdf(zpdf), color="#205493", lw=2.0)
    axes[0].axvline(cusp["z_c"], color="#b23a48", lw=1.2, ls="--")
    axes[0].scatter([cusp["z_c"]], [cusp["f_c"]], color="#b23a48", s=25, zorder=3)
    axes[0].set(xlabel=r"local field $z$", ylabel=r"threshold density $f(z)$")
    axes[0].set_title("(a) Threshold heterogeneity")

    colors = {3.0: "#7f8c8d", cusp["beta_c"]: "#7b2cbf", 4.0: "#205493", 5.0: "#b23a48"}
    labels = {3.0: r"$\beta=3$", cusp["beta_c"]: r"$\beta=\beta_c$", 4.0: r"$\beta=4$", 5.0: r"$\beta=5$"}
    for beta in betas:
        part = branches[np.isclose(branches["beta"], beta)]
        # Plot each contiguous stable/unstable run separately so that no line
        # segment joins the two stable branches across the unstable middle branch.
        flag = part["stable"].to_numpy()
        run_id = np.concatenate([[0], np.cumsum(flag[1:] != flag[:-1])])
        first = True
        for _, run in part.groupby(run_id):
            if run["stable"].iloc[0]:
                axes[1].plot(run["u"], run["x"], color=colors[beta], lw=1.6, label=labels[beta] if first else None)
                first = False
            else:
                axes[1].plot(run["u"], run["x"], color=colors[beta], lw=1.2, ls="--")
    axes[1].scatter([cusp["u_c"]], [cusp["x_c"]], color="#7b2cbf", s=28, zorder=4)
    axes[1].set(xlabel=r"external stimulus $u$", ylabel=r"equilibrium activity $x$")
    axes[1].set_xlim(-0.2, 3.4)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("(b) Scalar cusp and hysteresis")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")

    fig.savefig(FIGURE_DIR / "fig01_scalar_baseline.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig01_scalar_baseline.png", dpi=300, bbox_inches="tight")
    print(pd.DataFrame([cusp]).to_string(index=False))
    print(f"Wrote {len(branches)} branch samples and {len(folds)} fold points.")


if __name__ == "__main__":
    main()
