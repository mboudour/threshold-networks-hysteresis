#!/usr/bin/env python3
"""Verify exact quotient dynamics on a finite network with an equitable partition."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold, vector_field  # noqa: E402


def equitable_network(sizes: list[int], B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = sum(sizes)
    m = len(sizes)
    H = np.zeros((n, m))
    blocks: list[np.ndarray] = []
    start = 0
    for a, size in enumerate(sizes):
        idx = np.arange(start, start + size)
        blocks.append(idx)
        H[idx, a] = 1.0
        start += size

    W = np.zeros((n, n))
    for a, source_nodes in enumerate(blocks):
        for i in source_nodes:
            for b, target_nodes in enumerate(blocks):
                if a == b:
                    recipients = target_nodes[target_nodes != i]
                else:
                    recipients = target_nodes
                W[i, recipients] = B[a, b] / len(recipients)
    return W, H


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    beta = 4.0
    u = 0.98536
    sizes = [4, 5, 6]
    B = np.asarray([[0.82, 0.12, 0.06], [0.10, 0.82, 0.08], [0.07, 0.13, 0.80]])
    W, H = equitable_network(sizes, B)
    quotient_error = float(np.linalg.norm(W.dot(H) - H.dot(B), ord=np.inf))
    row_sum_error = float(np.linalg.norm(W.sum(axis=1) - 1.0, ord=np.inf))

    y0 = np.asarray([0.08, 0.38, 0.72])
    x0 = H.dot(y0)
    times = np.linspace(0.0, 25.0, 501)
    full = solve_ivp(lambda t, x: vector_field(x, u, beta, W, dist), (times[0], times[-1]), x0, t_eval=times, rtol=1e-10, atol=1e-12)
    reduced = solve_ivp(lambda t, y: vector_field(y, u, beta, B, dist), (times[0], times[-1]), y0, t_eval=times, rtol=1e-10, atol=1e-12)
    if not (full.success and reduced.success):
        raise RuntimeError("time integration failed")
    lifted = H.dot(reduced.y)
    trajectory_error = float(np.max(np.abs(full.y - lifted)))

    rows: list[dict[str, float | int]] = []
    for k, time in enumerate(times):
        for a, size in enumerate(sizes):
            rows.append(
                {
                    "time": float(time),
                    "community": a + 1,
                    "size": size,
                    "full_state": float(full.y[np.where(H[:, a] == 1.0)[0][0], k]),
                    "quotient_state": float(reduced.y[a, k]),
                    "absolute_error": float(abs(full.y[np.where(H[:, a] == 1.0)[0][0], k] - reduced.y[a, k])),
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "equitable_reduction_trajectories.csv", index=False)
    pd.DataFrame(
        [{"quotient_identity_error": quotient_error, "row_sum_error": row_sum_error, "trajectory_error": trajectory_error}]
    ).to_csv(OUTPUT_DIR / "equitable_reduction_errors.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    colours = ["#205493", "#b23a48", "#2a9d8f"]
    for a, colour in enumerate(colours):
        ax.plot(times, reduced.y[a], color=colour, lw=2.0, label=rf"quotient $y_{a+1}$")
        node = np.where(H[:, a] == 1.0)[0][0]
        ax.plot(times[::20], full.y[node, ::20], "o", color=colour, ms=3.0, mfc="white", label=rf"full node in $C_{a+1}$")
    ax.set(xlabel="time", ylabel="activity", title="Exact equitable-partition reduction")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(FIGURE_DIR / "fig06_equitable_reduction.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig06_equitable_reduction.png", dpi=300, bbox_inches="tight")

    print(f"||WH-HB||_inf={quotient_error:.3e}")
    print(f"row-sum error={row_sum_error:.3e}")
    print(f"maximum trajectory error={trajectory_error:.3e}")


if __name__ == "__main__":
    main()
