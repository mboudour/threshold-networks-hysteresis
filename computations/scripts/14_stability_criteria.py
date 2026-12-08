#!/usr/bin/env python3
"""Compare the exact criterion rho(beta D W) < 1 with the row-sum bound beta max q < 1.

(i) Lifted two-block equilibria on an equitable network (block sizes 4 and 6, uniform
    weights without self-loops) at beta = 4, epsilon = 0.02, along the whole
    heterogeneous branch; (ii) the stable states of the synthetic and karate networks
    at beta = 6 (Section 4.4).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold, two_community_field_quantities  # noqa: E402
from box import fold_stimuli  # noqa: E402
from networks import (karate_network, scaled_matrix, stable_equilibria, standard_inits,  # noqa: E402
                      synthetic_sbm)


def equitable_two_block(sizes, eps):
    n = sum(sizes)
    lab = np.repeat(np.arange(2), sizes)
    W = np.zeros((n, n))
    B = np.array([[1 - eps, eps], [eps, 1 - eps]])
    for i in range(n):
        for b in range(2):
            rec = np.flatnonzero((lab == b) & (np.arange(n) != i))
            W[i, rec] = B[lab[i], b] / len(rec)
    return W, lab


def criteria(x, u, beta, W, dist):
    q = dist.pdf(u + beta * W @ x)
    M = beta * q[:, None] * W
    return float(np.max(np.abs(np.linalg.eigvals(M)))), float(beta * q.max())


def main() -> None:
    dist = GammaThreshold()
    rows = []
    beta, eps = 4.0, 0.02
    W, lab = equitable_two_block((4, 6), eps)
    branch = pd.read_csv(OUTPUT_DIR / "two_community_branches_beta4.csv")
    part = branch[(np.isclose(branch["epsilon"], eps)) & (branch["branch"] == "heterogeneous")]
    for _, r in part.iterrows():
        x = np.where(lab == 0, r["x1"], r["x2"])
        rho, bound = criteria(x, r["u"], beta, W, dist)
        rows.append({"case": "two-block lift", "u": r["u"], "rho": rho, "rowsum_bound": bound})
    for name, (A, labs) in {"synthetic": synthetic_sbm(), "karate": karate_network()[:2]}.items():
        um, up = fold_stimuli(6.0, dist)
        u = 0.5 * (um + up)
        W = scaled_matrix(A, labs, 1.0)
        for x in stable_equilibria(u, 6.0, W, dist, standard_inits(labs, 150, 100)):
            rho, bound = criteria(x, u, 6.0, W, dist)
            rows.append({"case": name, "u": u, "rho": rho, "rowsum_bound": bound})
    out = pd.DataFrame(rows)
    out["exact_stable"] = out["rho"] < 1
    out["bound_certifies"] = out["rowsum_bound"] < 1
    out.to_csv(OUTPUT_DIR / "stability_criteria_comparison.csv", index=False)
    summary = out.groupby("case").agg(
        n=("rho", "size"), exact_stable=("exact_stable", "sum"), bound_certifies=("bound_certifies", "sum"),
        max_rho_stable=("rho", lambda s: s[s < 1].max()), max_bound=("rowsum_bound", "max"))
    stab = out[(out["case"] == "two-block lift") & out["exact_stable"]]
    gap = stab[~stab["bound_certifies"]]
    extra = pd.DataFrame([{
        "stable_u_min": stab["u"].min(), "stable_u_max": stab["u"].max(),
        "uncertified_stable_points": len(gap), "stable_points": len(stab),
        "uncertified_u_min": gap["u"].min() if len(gap) else np.nan,
        "uncertified_u_max": gap["u"].max() if len(gap) else np.nan,
    }])
    summary.to_csv(OUTPUT_DIR / "stability_criteria_summary.csv")
    extra.to_csv(OUTPUT_DIR / "stability_criteria_twoblock_gap.csv", index=False)
    print(summary.to_string())
    print(extra.to_string(index=False))
    print(out[out["case"] != "two-block lift"].to_string(index=False))


if __name__ == "__main__":
    main()
