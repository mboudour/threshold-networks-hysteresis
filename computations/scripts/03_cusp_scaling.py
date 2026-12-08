#!/usr/bin/env python3
"""Continue heterogeneous cusps from the scalar cusp and test asymptotic scaling."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
FIGURE_DIR = PROJECT_DIR / "manuscript" / "figures"
sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    GammaThreshold,
    LogisticThreshold,
    NormalThreshold,
    ThresholdDistribution,
    scalar_cusp,
    two_community_field_quantities,
)


def continue_cusps(dist: ThresholdDistribution, relative_deltas: np.ndarray) -> pd.DataFrame:
    scalar = scalar_cusp(dist)
    rows: list[dict[str, float | str]] = []
    previous: np.ndarray | None = None
    for rel in relative_deltas:
        delta = rel * scalar["beta_c"]
        beta = scalar["beta_c"] + delta
        if previous is None:
            S0 = np.sqrt(-2.0 / (scalar["beta_c"]**2 * scalar["f2_c"]))
            guess = np.asarray([scalar["z_c"], S0 * np.sqrt(delta)])
        else:
            guess = previous

        def equations(v: np.ndarray) -> np.ndarray:
            q = two_community_field_quantities(float(v[0]), float(v[1]), beta, dist)
            return np.asarray([q["fold"], q["cusp"]])

        sol = root(equations, guess, method="hybr", tol=1e-12)
        if not sol.success or sol.x[1] <= 0:
            # Reinitialize from the leading-order asymptotics.
            S0 = np.sqrt(-2.0 / (scalar["beta_c"]**2 * scalar["f2_c"]))
            sol = root(equations, np.asarray([scalar["z_c"], S0 * np.sqrt(delta)]), method="lm", tol=1e-12)
        if not sol.success or sol.x[1] <= 0:
            raise RuntimeError(f"cusp continuation failed for {dist.name}, rel_delta={rel}: {sol.message}")
        previous = np.asarray(sol.x, dtype=float)
        q = two_community_field_quantities(float(previous[0]), float(previous[1]), beta, dist)
        contrast = 2.0 * abs(q["difference"])
        eps_asym = delta / (3.0 * scalar["beta_c"])
        dcoef = np.sqrt(-2.0 / (scalar["f2_c"] * scalar["beta_c"]**4))
        contrast_asym = 2.0 * dcoef * np.sqrt(delta)
        ushift_asym = -scalar["x_c"] * delta
        rows.append(
            {
                "distribution": dist.name,
                "relative_delta": rel,
                "delta": delta,
                "beta": beta,
                "a": q["a"],
                "s": q["s"],
                "u": q["u"],
                "epsilon": q["epsilon"],
                "x1": q["x1"],
                "x2": q["x2"],
                "contrast": contrast,
                "u_shift": q["u"] - scalar["u_c"],
                "epsilon_asymptotic": eps_asym,
                "contrast_asymptotic": contrast_asym,
                "u_shift_asymptotic": ushift_asym,
                "epsilon_ratio": q["epsilon"] / eps_asym,
                "contrast_ratio": contrast / contrast_asym,
                "u_shift_ratio": (q["u"] - scalar["u_c"]) / ushift_asym,
            }
        )
    return pd.DataFrame(rows)


def fit_exponent(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(x), np.log(np.abs(y)), 1)
    return float(slope), float(np.exp(intercept))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    distributions: list[ThresholdDistribution] = [
        GammaThreshold(),
        LogisticThreshold(),
        NormalThreshold(),
    ]
    relative_deltas = np.geomspace(1e-5, 0.30, 75)
    frames = [continue_cusps(dist, relative_deltas) for dist in distributions]
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUTPUT_DIR / "heterogeneous_cusp_scaling.csv", index=False)

    fit_rows: list[dict[str, float | str]] = []
    for name, part in data.groupby("distribution"):
        near = part[part["relative_delta"] <= 0.02]
        for variable in ("epsilon", "contrast", "u_shift"):
            slope, prefactor = fit_exponent(near["delta"].to_numpy(), near[variable].to_numpy())
            fit_rows.append({"distribution": name, "variable": variable, "exponent": slope, "prefactor": prefactor})
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(OUTPUT_DIR / "heterogeneous_cusp_scaling_fits.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), constrained_layout=True)
    colors = {dist.name: colour for dist, colour in zip(distributions, ("#205493", "#b23a48", "#2a9d8f"))}
    display_names = {
        "Gamma(4,0.8)": r"Gamma$(4,0.8)$",
        "Logistic(2.4,0.9)": r"Logistic$(2.4,0.9)$",
        "Normal(2.4,1.0)": r"Normal$(2.4,1.0)$",
    }
    panels = [
        ("epsilon_ratio", r"$\varepsilon_c/[\delta/(3\beta_c)]$", "(a) Coupling"),
        ("contrast_ratio", r"$\Delta x_c/[C_x\delta^{1/2}]$", "(b) Block contrast"),
        ("u_shift_ratio", r"$(u_c(\beta)-u_c)/[-x_c\delta]$", "(c) Stimulus shift"),
    ]
    for ax, (column, ylabel, title) in zip(axes, panels):
        for name, part in data.groupby("distribution"):
            ax.plot(part["relative_delta"], part[column], color=colors[name], lw=1.5, label=display_names[name])
        ax.axhline(1.0, color="black", ls="--", lw=0.9)
        ax.set_xscale("log")
        ax.set_xlabel(r"$(\beta-\beta_c)/\beta_c$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.75, 1.25)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIGURE_DIR / "fig04_cusp_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig04_cusp_scaling.png", dpi=300, bbox_inches="tight")

    print(fits.to_string(index=False))


if __name__ == "__main__":
    main()
