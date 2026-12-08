#!/usr/bin/env python3
"""Heterogeneous cusps for asymmetric two-block coupling.

B = [[1-eps, eps], [omega*eps, 1-omega*eps]] (omega is called kappa in the code). Writing z_a for the block fields and
x_a = F(z_a), the equilibrium equations give
    z_1 - z_2 = beta (1 - (1+kappa) eps) (x_1 - x_2),
so (z_1, z_2) parameterize heterogeneous equilibria through the map
    P(z_1, z_2) = (u, eps),
    eps = [1 - (z_1 - z_2) / (beta (x_1 - x_2))] / (1 + kappa),
    u   = z_1 - beta ((1 - eps) x_1 + eps x_2).
Folds are zeros of Phi = det DP; cusps also satisfy D_k Phi = 0 with k = (E_2, -E_1).
For kappa = 1 the two cusp points (z_1, z_2) and (z_2, z_1) map to the same (u, eps).
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"

BETA = 4.0
SHAPE, SCALE = 4, sp.Rational(4, 5)


def build():
    z1, z2, kap = sp.symbols("z1 z2 kappa", positive=True)
    def F(z):
        y = z / SCALE
        return 1 - sp.exp(-y) * (1 + y + y**2 / 2 + y**3 / 6)
    x1, x2 = F(z1), F(z2)
    eps = (1 - (z1 - z2) / (BETA * (x1 - x2))) / (1 + kap)
    u = z1 - BETA * ((1 - eps) * x1 + eps * x2)
    Phi = sp.diff(u, z1) * sp.diff(eps, z2) - sp.diff(u, z2) * sp.diff(eps, z1)
    k1, k2 = sp.diff(eps, z2), -sp.diff(eps, z1)
    Psi = k1 * sp.diff(Phi, z1) + k2 * sp.diff(Phi, z2)
    D2 = k1 * sp.diff(Psi, z1) + k2 * sp.diff(Psi, z2)
    args = (z1, z2, kap)
    fn = {name: sp.lambdify(args, expr, "numpy") for name, expr in
          {"u": u, "eps": eps, "Phi": Phi, "Psi": Psi, "D2": D2, "x1": x1, "x2": x2}.items()}
    return fn


def solve_cusp(fn, kappa, guess):
    sol = root(lambda v: [fn["Phi"](v[0], v[1], kappa), fn["Psi"](v[0], v[1], kappa)], guess, method="hybr", tol=1e-13)
    if not sol.success:
        raise RuntimeError(f"cusp solve failed at kappa={kappa}")
    z1, z2 = sol.x
    return {"kappa": kappa, "z1": z1, "z2": z2, "u": fn["u"](z1, z2, kappa), "eps": fn["eps"](z1, z2, kappa),
            "x1": fn["x1"](z1, z2, kappa), "x2": fn["x2"](z1, z2, kappa),
            "Phi": fn["Phi"](z1, z2, kappa), "Psi": fn["Psi"](z1, z2, kappa), "D2Phi": fn["D2"](z1, z2, kappa)}


def fold_set(fn, kappa):
    zz1, zz2 = np.meshgrid(np.linspace(0.6, 5.5, 700), np.linspace(0.6, 5.5, 700))
    mask = np.abs(zz1 - zz2) > 1e-3
    with np.errstate(all="ignore"):
        P = np.where(mask, fn["Phi"](zz1, zz2, kappa), np.nan)
    cs = plt.contour(zz1, zz2, P, levels=[0.0])
    pts = np.vstack([seg for seg in cs.allsegs[0] if len(seg)]) if cs.allsegs[0] else np.empty((0, 2))
    plt.close()
    with np.errstate(all="ignore"):
        u = fn["u"](pts[:, 0], pts[:, 1], kappa)
        e = fn["eps"](pts[:, 0], pts[:, 1], kappa)
    ok = np.isfinite(u) & np.isfinite(e) & (e >= 0) & ((1 + kappa) * e < 1) & (u > 0.85) & (u < 1.1)
    return pd.DataFrame({"kappa": kappa, "z1": pts[ok, 0], "z2": pts[ok, 1], "u": u[ok], "eps": e[ok]})


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fn = build()
    a, s = 2.444948, 0.65967          # symmetric cusp fields at beta = 4 (Table 1)
    kappas = np.round(np.linspace(1.0, 0.2, 81), 4)
    rows = []
    for label, guess in (("high-low", np.array([a + s, a - s])), ("low-high", np.array([a - s, a + s]))):
        g = guess
        for kappa in kappas:
            r = solve_cusp(fn, float(kappa), g)
            r["branch"] = label
            rows.append(r)
            g = np.array([r["z1"], r["z2"]])
    cusps = pd.DataFrame(rows)
    cusps.to_csv(OUTPUT_DIR / "asymmetric_cusps.csv", index=False)
    folds = pd.concat([fold_set(fn, k) for k in (1.0, 0.6, 0.3)], ignore_index=True)
    folds.to_csv(OUTPUT_DIR / "asymmetric_fold_sets.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    colours = {1.0: "#205493", 0.6: "#7b2cbf", 0.3: "#b23a48"}
    for kappa, part in folds.groupby("kappa"):
        axes[0].scatter(part["eps"], part["u"], s=1.0, color=colours[kappa], linewidths=0, label=rf"$\omega={kappa:g}$")
        for label, marker in (("high-low", "*"), ("low-high", "D")):
            c = cusps[(cusps["branch"] == label) & np.isclose(cusps["kappa"], kappa)].iloc[0]
            axes[0].scatter([c["eps"]], [c["u"]], marker=marker, s=45 if marker == "*" else 18,
                            color=colours[kappa], edgecolor="black", linewidth=0.4, zorder=5)
    axes[0].set(xlabel=r"coupling $\varepsilon$ received by block 1", ylabel=r"stimulus $u$",
                title="(a) Mixed-state fold sets")
    axes[0].legend(frameon=False, fontsize=7, markerscale=6, loc="upper right")
    for label, colour in (("high-low", "#205493"), ("low-high", "#b23a48")):
        c = cusps[cusps["branch"] == label]
        axes[1].plot(c["kappa"], c["u"], color=colour, lw=1.6, label=f"block 1 {label.split('-')[0]}")
    axes[1].set(xlabel=r"asymmetry ratio $\omega$", ylabel=r"cusp stimulus $u_c$",
                title="(b) Splitting of the cusp")
    axes[1].legend(frameon=False, fontsize=7)
    fig.savefig(FIGURE_DIR / "fig10_asymmetric_cusps.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig10_asymmetric_cusps.png", dpi=300, bbox_inches="tight")
    show = cusps[np.isin(cusps["kappa"], [1.0, 0.8, 0.6, 0.4, 0.2])]
    print(show[["branch", "kappa", "u", "eps", "x1", "x2", "Phi", "Psi", "D2Phi"]].to_string(index=False))


if __name__ == "__main__":
    main()
