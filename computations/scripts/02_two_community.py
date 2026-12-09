#!/usr/bin/env python3
"""Two-community equilibria, fold curves, and heterogeneous cusp at beta=4."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    GammaThreshold,
    community_matrix,
    equilibrium_stability,
    scalar_cusp,
    two_community_field_quantities,
)


def M_D(a: float, s: float, dist: GammaThreshold) -> tuple[float, float]:
    fp = float(dist.cdf(a + s))
    fm = float(dist.cdf(a - s))
    return 0.5 * (fp + fm), 0.5 * (fp - fm)


def heterogeneous_roots_for_a(
    a: float,
    beta: float,
    epsilon: float,
    dist: GammaThreshold,
    smax: float = 3.0,
) -> list[float]:
    q = 1.0 - 2.0 * epsilon
    if q <= 0.0:
        return []

    def h(s: float) -> float:
        return s - beta * q * M_D(a, s, dist)[1]

    grid = np.linspace(1e-5, smax, 700)
    values = np.asarray([h(value) for value in grid])
    roots: list[float] = []
    for left, right, fl, fr in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if fl * fr < 0.0:
            candidate = float(brentq(h, left, right, xtol=1e-12, rtol=1e-12))
            if candidate > 1e-4 and not any(abs(candidate - old) < 1e-6 for old in roots):
                roots.append(candidate)
    return roots


def compute_branches(beta: float, epsilons: list[float], dist: GammaThreshold) -> pd.DataFrame:
    rows: list[dict[str, float | bool | str]] = []
    a_grid = np.linspace(0.05, 6.8, 1000)
    for epsilon in epsilons:
        B = community_matrix(2, epsilon)
        # Homogeneous branch, parameterized by its common local field.
        for a in a_grid:
            x = float(dist.cdf(a))
            u = a - beta * x
            stable, max_real, _ = equilibrium_stability([x, x], u, beta, B, dist)
            rows.append(
                {
                    "epsilon": epsilon,
                    "branch": "homogeneous",
                    "a": a,
                    "s": 0.0,
                    "u": u,
                    "x1": x,
                    "x2": x,
                    "mean": x,
                    "contrast": 0.0,
                    "stable": stable,
                    "max_real_eigenvalue": max_real,
                }
            )
        # Heterogeneous branches. One positive-s branch represents both exchanges.
        for a in a_grid:
            for s in heterogeneous_roots_for_a(a, beta, epsilon, dist):
                q = two_community_field_quantities(a, s, beta, dist)
                x = np.asarray([q["x1"], q["x2"]])
                stable, max_real, _ = equilibrium_stability(x, q["u"], beta, B, dist)
                rows.append(
                    {
                        "epsilon": epsilon,
                        "branch": "heterogeneous",
                        "a": a,
                        "s": s,
                        "u": q["u"],
                        "x1": q["x1"],
                        "x2": q["x2"],
                        "mean": q["mean"],
                        "contrast": 2.0 * abs(q["difference"]),
                        "stable": stable,
                        "max_real_eigenvalue": max_real,
                    }
                )
    return pd.DataFrame(rows)


def cusp_at_beta(beta: float, dist: GammaThreshold) -> dict[str, float]:
    scalar = scalar_cusp(dist)
    delta = beta - scalar["beta_c"]
    if delta <= 0:
        raise ValueError("beta must exceed the scalar critical value")
    S0 = np.sqrt(-2.0 / (scalar["beta_c"]**2 * scalar["f2_c"]))
    s0 = S0 * np.sqrt(delta)
    a0 = scalar["z_c"]

    def equations(v: np.ndarray) -> np.ndarray:
        q = two_community_field_quantities(float(v[0]), float(v[1]), beta, dist)
        return np.asarray([q["fold"], q["cusp"]])

    sol = root(equations, np.asarray([a0, s0]), method="hybr", tol=1e-12)
    if not sol.success or sol.x[1] <= 0:
        raise RuntimeError(f"cusp solve failed: {sol.message}; candidate={sol.x}")
    q = two_community_field_quantities(float(sol.x[0]), float(sol.x[1]), beta, dist)
    if not 0.0 < q["epsilon"] < 0.5:
        raise RuntimeError(f"nonphysical cusp epsilon={q['epsilon']}")
    return q


def compute_fold_curve(beta: float, dist: GammaThreshold) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    a_grid = np.linspace(0.25, 5.8, 1400)
    s_grid = np.linspace(5e-4, 2.5, 900)
    for a in a_grid:
        def fold_value(s: float) -> float:
            try:
                return two_community_field_quantities(a, s, beta, dist)["fold"]
            except FloatingPointError:
                return np.nan

        vals = np.asarray([fold_value(s) for s in s_grid])
        for left, right, fl, fr in zip(s_grid[:-1], s_grid[1:], vals[:-1], vals[1:]):
            if not (np.isfinite(fl) and np.isfinite(fr)) or fl * fr >= 0.0:
                continue
            s = float(brentq(fold_value, left, right, xtol=1e-11, rtol=1e-11))
            q = two_community_field_quantities(a, s, beta, dist)
            if 0.0 <= q["epsilon"] <= 0.5 and -3.0 <= q["u"] <= 4.0:
                row = {key: float(q[key]) for key in ("a", "s", "u", "epsilon", "x1", "x2", "mean", "difference")}
                if not rows or abs(row["a"] - rows[-1]["a"]) > 1e-8 or abs(row["s"] - rows[-1]["s"]) > 1e-5:
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    beta = 4.0
    cusp = cusp_at_beta(beta, dist)
    pd.DataFrame([cusp]).to_csv(OUTPUT_DIR / "two_community_cusp_beta4.csv", index=False)

    fold = compute_fold_curve(beta, dist)
    fold.to_csv(OUTPUT_DIR / "two_community_folds_beta4.csv", index=False)

    epsilons = [0.0, 0.02, 0.05]
    branches = compute_branches(beta, epsilons, dist)
    branches.to_csv(OUTPUT_DIR / "two_community_branches_beta4.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), sharex=True, sharey=True, constrained_layout=True)
    for ax, epsilon in zip(axes, epsilons):
        part = branches[np.isclose(branches["epsilon"], epsilon)]
        hom = part[part["branch"] == "homogeneous"]
        het = part[part["branch"] == "heterogeneous"]
        flag = hom["stable"].to_numpy()
        run_id = np.concatenate([[0], np.cumsum(flag[1:] != flag[:-1])])
        for _, run in hom.groupby(run_id):
            ax.plot(run["u"], run["mean"], "-" if run["stable"].iloc[0] else "--", color="0.45", lw=1.0, alpha=0.8)
        for stable, style, colour in [(True, "-", "#205493"), (False, "--", "#b23a48")]:
            q = het[het["stable"] == stable]
            if len(q):
                ax.scatter(q["u"], q["mean"], s=3.0, color=colour, alpha=0.9, linewidths=0)
        ax.set_title(rf"$\varepsilon={epsilon:.2f}$")
        ax.set_xlabel(r"stimulus $u$")
        ax.set_xlim(0.72, 1.20)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(r"mean activity $\mu$")
    axes[0].text(0.735, 0.93, "stable mixed", color="#205493", fontsize=8)
    axes[0].text(0.735, 0.84, "unstable mixed", color="#b23a48", fontsize=8)
    fig.savefig(FIGURE_DIR / "fig02_two_community_branches.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig02_two_community_branches.png", dpi=300, bbox_inches="tight")

    fig2, ax = plt.subplots(figsize=(4.0, 3.2), constrained_layout=True)
    if len(fold):
        from matplotlib.collections import LineCollection
        norm = plt.Normalize(float(2.0 * np.abs(fold["difference"]).min()), float(2.0 * np.abs(fold["difference"]).max()))
        u_cusp = float(cusp["u"]) if "u" in cusp else float(fold.loc[fold["epsilon"].idxmax(), "u"])
        sc = None
        for upper in (True, False):
            part = fold[(fold["u"] >= u_cusp) == upper].sort_values("epsilon")
            if len(part) < 2:
                continue
            pts = np.column_stack([part["epsilon"], part["u"]])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap="viridis", norm=norm, linewidths=2.2)
            lc.set_array(2.0 * np.abs(part["difference"].to_numpy()[:-1]))
            sc = ax.add_collection(lc)
        ax.autoscale()
        fig2.colorbar(sc, ax=ax, label=r"block contrast $|x_1-x_2|$")
    ax.scatter([cusp["epsilon"]], [cusp["u"]], marker="*", s=90, color="#b23a48", edgecolor="white", linewidth=0.5, zorder=5)
    ax.set(xlabel=r"interblock coupling $\varepsilon$", ylabel=r"stimulus $u$", title=r"Mixed-state fold set at $\beta=4$")
    fig2.savefig(FIGURE_DIR / "fig03_two_community_fold_set.pdf", bbox_inches="tight")
    fig2.savefig(FIGURE_DIR / "fig03_two_community_fold_set.png", dpi=300, bbox_inches="tight")

    print(pd.DataFrame([cusp]).to_string(index=False))
    print(f"Wrote {len(branches)} branch samples and {len(fold)} fold samples.")


if __name__ == "__main__":
    main()
