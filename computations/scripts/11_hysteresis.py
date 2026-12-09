#!/usr/bin/env python3
"""Quasi-static stimulus sweeps on the synthetic and karate networks.

Each block a receives the stimulus u + theta_a (block-specific exposure offsets).
With theta = 0 the homogeneous set is invariant and the sweep reproduces Kaye's scalar
loop exactly; with theta != 0 and weak interblock coupling the loop becomes a staircase.
At each step the state is relaxed by integrating the full network ODE to t = 200 from
the state reached at the previous step (step size du = 0.005), extended to t = 2000 until the
equilibrium residual is below 1e-9 or stops decreasing.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold  # noqa: E402
from networks import karate_network, relax, residual, scaled_matrix, synthetic_sbm  # noqa: E402

BETA = 6.0
DU = 0.005
U_GRID = np.round(np.arange(-1.2, 1.6 + 1e-9, DU), 6)


def sweep(A, labels, kappa, theta_blocks, dist):
    W = scaled_matrix(A, labels, kappa)
    theta = np.asarray(theta_blocks, float)[labels]
    rows = []
    x = np.zeros(len(labels))
    for direction, grid in (("up", U_GRID), ("down", U_GRID[::-1])):
        for u in grid:
            x = relax(x, u, BETA, W, dist, theta, T=200.0)
            res = residual(x, u, BETA, W, dist, theta)
            while res > 1e-9:  # extend integration until equilibrated
                x = relax(x, u, BETA, W, dist, theta, T=2000.0)
                new = residual(x, u, BETA, W, dist, theta)
                if new >= 0.9 * res:
                    res = new
                    break
                res = new
            row = {"direction": direction, "u": float(u), "mean": float(x.mean()), "residual": float(res)}
            for a in range(int(labels.max()) + 1):
                row[f"block{a + 1}"] = float(x[labels == a].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def jumps(frame, threshold=0.05):
    out = []
    for direction, part in frame.groupby("direction", sort=False):
        part = part.sort_values("u", ascending=(direction == "up"))
        m = part["mean"].to_numpy()
        u = part["u"].to_numpy()
        for i in np.flatnonzero(np.abs(np.diff(m)) > threshold):
            out.append({"direction": direction, "u_before": u[i], "u_after": u[i + 1],
                        "mean_before": m[i], "mean_after": m[i + 1]})
    return pd.DataFrame(out)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    A_s, lab_s = synthetic_sbm()
    A_k, lab_k, _ = karate_network()
    configs = [
        ("synthetic", A_s, lab_s, 1.0, (0.0, 0.0, 0.0)),
        ("synthetic", A_s, lab_s, 0.1, (-0.2, 0.0, 0.2)),
        ("synthetic", A_s, lab_s, 1.0, (-0.2, 0.0, 0.2)),
        ("karate", A_k, lab_k, 1.0, (0.0, 0.0)),
        ("karate", A_k, lab_k, 0.1, (-0.2, 0.2)),
        ("karate", A_k, lab_k, 1.0, (-0.2, 0.2)),
    ]
    frames, jrows = [], []
    for name, A, lab, kappa, theta in configs:
        f = sweep(A, lab, kappa, theta, dist)
        f.insert(0, "theta", " ".join(f"{t:+.2f}" for t in theta))
        f.insert(0, "kappa", kappa)
        f.insert(0, "network", name)
        frames.append(f)
        j = jumps(f)
        j.insert(0, "theta", " ".join(f"{t:+.2f}" for t in theta))
        j.insert(0, "kappa", kappa)
        j.insert(0, "network", name)
        jrows.append(j)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUTPUT_DIR / "hysteresis_sweeps.csv", index=False)
    jt = pd.concat(jrows, ignore_index=True)
    jt.to_csv(OUTPUT_DIR / "hysteresis_jumps.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, constrained_layout=True)
    styles = [
        (1.0, True, "0.55", r"$\theta=0$ (scalar loop)", 1.0),
        (0.1, False, "#205493", r"$\theta\neq0,\ \kappa=0.1$", 1.5),
        (1.0, False, "#b23a48", r"$\theta\neq0,\ \kappa=1$", 1.2),
    ]
    for ax, name, title in zip(axes, ("synthetic", "karate"), ("(a) Synthetic block model", "(b) Karate club")):
        part = data[data["network"] == name]
        for kappa, zero, colour, label, lw in styles:
            sel = part[(part["kappa"] == kappa) & (part["theta"].str.contains(r"\+0\.20|-0\.20") != zero)]
            up = sel[sel["direction"] == "up"].sort_values("u")
            dn = sel[sel["direction"] == "down"].sort_values("u")
            ax.plot(up["u"], up["mean"], color=colour, lw=lw, drawstyle="steps-post", label=label)
            ax.plot(dn["u"], dn["mean"], color=colour, lw=lw, ls="--", drawstyle="steps-pre")
        ax.set(xlabel=r"stimulus $u$", title=title)
        ax.set_xlim(-0.8, 1.1)
    axes[0].set_ylabel("mean activity")
    axes[0].legend(frameon=False, fontsize=7, loc="center", bbox_to_anchor=(0.5, 0.5))
    fig.savefig(FIGURE_DIR / "fig09_network_hysteresis.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig09_network_hysteresis.png", dpi=300, bbox_inches="tight")
    print(jt.to_string(index=False))


if __name__ == "__main__":
    main()
