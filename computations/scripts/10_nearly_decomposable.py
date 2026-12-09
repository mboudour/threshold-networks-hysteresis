#!/usr/bin/env python3
"""Multistability on nearly decomposable (non-equitable) networks.

Synthetic: stochastic block model with blocks of sizes 20, 25, 30.
Empirical: Zachary's karate club (interaction-count weights), blocks = the two
factions recorded after the club split (node attribute 'club').
For W(kappa) = rownorm(A_in + kappa A_out), kappa in [0, 1], we count stable
equilibria by multistart integration and compare with the box criterion of
Theorem 4.5 (max_i eta_i < eta*(u, beta)).
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold  # noqa: E402
from box import eta_star, fold_stimuli, interblock_weights  # noqa: E402
from networks import (  # noqa: E402
    karate_network, scaled_matrix, spectral_abscissa, stable_equilibria,
    standard_inits, synthetic_sbm,
)

BETA = 6.0


def scan(name, A, labels, u, dist, kappas, inits):
    es = eta_star(u, BETA, dist)
    rows = []
    for k in kappas:
        W = scaled_matrix(A, labels, float(k))
        eta = interblock_weights(W, labels)
        states = stable_equilibria(u, BETA, W, dist, inits)
        rows.append({
            "network": name, "kappa": float(k), "max_eta": float(eta.max()),
            "mean_eta": float(eta.mean()), "eta_star": es,
            "certified": bool(eta.max() < es), "stable_count": len(states),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    um, up = fold_stimuli(BETA, dist)
    u = 0.5 * (um + up)
    kappas = np.linspace(0.0, 1.0, 41)

    A_s, lab_s = synthetic_sbm()
    A_k, lab_k, G = karate_network()
    syn = scan("synthetic", A_s, lab_s, u, dist, kappas, standard_inits(lab_s, 150, 100))
    kar = scan("karate", A_k, lab_k, u, dist, kappas, standard_inits(lab_k, 300, 200))
    data = pd.concat([syn, kar], ignore_index=True)
    data.to_csv(OUTPUT_DIR / "nearly_decomposable_counts.csv", index=False)

    # Stable equilibria of the observed karate network (kappa = 1).
    W1 = scaled_matrix(A_k, lab_k, 1.0)
    states = stable_equilibria(u, BETA, W1, dist, standard_inits(lab_k, 300, 200))
    srows = []
    for x in states:
        srows.append({
            "mean_MrHi": float(x[lab_k == 0].mean()), "mean_Officer": float(x[lab_k == 1].mean()),
            "n_high": int((x > 0.5).sum()),
            "MrHi_nodes_high": " ".join(str(i) for i in np.flatnonzero((x > 0.5) & (lab_k == 0))),
            "Officer_nodes_low": " ".join(str(i) for i in np.flatnonzero((x < 0.5) & (lab_k == 1))),
            "spectral_abscissa": spectral_abscissa(x, u, BETA, W1, dist),
        })
    pd.DataFrame(srows).to_csv(OUTPUT_DIR / "karate_stable_states.csv", index=False)
    eta1 = interblock_weights(W1, lab_k)
    pd.DataFrame([{
        "beta": BETA, "u": u, "u_minus": um, "u_plus": up, "eta_star": eta_star(u, BETA, dist),
        "synthetic_sizes": "20 25 30", "synthetic_N": len(lab_s),
        "synthetic_edges": int((A_s > 0).sum() // 2),
        "synthetic_max_eta_kappa1": float(interblock_weights(scaled_matrix(A_s, lab_s, 1.0), lab_s).max()),
        "karate_max_eta_kappa1": float(eta1.max()), "karate_mean_eta_kappa1": float(eta1.mean()),
        "synthetic_certified_kappa_max": float(syn.loc[syn["certified"], "kappa"].max()),
        "karate_certified_kappa_max": float(kar.loc[kar["certified"], "kappa"].max()),
    }]).to_csv(OUTPUT_DIR / "nearly_decomposable_parameters.csv", index=False)

    # Figure.
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(7.2, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    for col, (frame, title, top) in enumerate([
        (syn, "(a) Synthetic block model, $m=3$", 8),
        (kar, "(b) Karate club, $m=2$ factions", 4),
    ]):
        ax = fig.add_subplot(gs[0, col])
        cert = frame.loc[frame["certified"], "kappa"].max()
        ax.axvspan(0.0, cert, color="#2a9d8f", alpha=0.18, lw=0)
        ax.step(frame["kappa"], frame["stable_count"], where="mid", color="#205493", lw=1.6)
        ax.axhline(top, color="0.4", ls=":", lw=0.9)
        ax.set(xlabel=r"interblock scaling $\kappa$", ylabel="stable equilibria", title=title)
        ax.set_ylim(0, top + 1.5)
    pos = nx.nx_agraph.graphviz_layout(G, prog="neato")
    split = [x for x in states if abs(x[lab_k == 0].mean() - x[lab_k == 1].mean()) > 0.3]
    split.sort(key=lambda x: x[lab_k == 0].mean())
    shapes = {0: "o", 1: "s"}
    for col, x in enumerate(split[:2]):
        ax = fig.add_subplot(gs[1, col])
        nx.draw_networkx_edges(G, pos, ax=ax, width=0.5, edge_color="0.6")
        for f in (0, 1):
            nodes = [i for i in G if lab_k[i] == f]
            nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_shape=shapes[f], ax=ax, node_size=70,
                                   node_color=[x[i] for i in nodes], cmap="viridis", vmin=0, vmax=1,
                                   edgecolors="black", linewidths=0.4)
        node9 = 8  # Zachary's member 9 (NetworkX node 8)
        nx.draw_networkx_nodes(G, pos, nodelist=[node9], node_shape=shapes[int(lab_k[node9])], ax=ax, node_size=110,
                               node_color=[x[node9]], cmap="viridis", vmin=0, vmax=1,
                               edgecolors="#d62728", linewidths=1.8)
        ax.set_title(f"({'cd'[col]}) Stable split state {col + 1}")
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=fig.axes[-2:], shrink=0.7, label="node activity $x_i$")
    fig.savefig(FIGURE_DIR / "fig08_nearly_decomposable.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig08_nearly_decomposable.png", dpi=300, bbox_inches="tight")

    print(f"beta={BETA}, u={u:.6f}, eta*={eta_star(u, BETA, dist):.6f}")
    print(data.groupby("network").agg(first=("stable_count", "first"), last=("stable_count", "last")).to_string())
    print(pd.DataFrame(srows).to_string(index=False))


if __name__ == "__main__":
    main()
