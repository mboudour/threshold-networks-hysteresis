#!/usr/bin/env python3
"""Off-diagonal acceptance of the continued heterogeneous cusps (Figure 8).

The raw fold and cusp numerators vanish identically on the diagonal xi = 0, so small raw
residuals do not by themselves certify a heterogeneous cusp. For every continued solution we
report (i) xi relative to its leading-order prediction Y_+ delta^{1/2} and (ii) relative
residuals |R(zeta,xi)| / max(|R(zeta,0.8 xi)|, |R(zeta,1.2 xi)|), and the same for K, i.e. the
residual compared with the size of the numerators at the same distance from the diagonal.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR.parents[0] / "outputs"
sys.path.insert(0, str(SCRIPT_DIR))
from model import GammaThreshold, LogisticThreshold, NormalThreshold, scalar_cusp, two_community_field_quantities  # noqa: E402

DISTS = {d.name: d for d in (GammaThreshold(),)}  # logistic/normal: see 18_cusp_highprecision.py


def main() -> None:
    data = pd.read_csv(OUT / "heterogeneous_cusp_scaling.csv")
    rows = []
    data = data[data["distribution"].isin(DISTS)]
    for _, r in data.iterrows():
        dist = DISTS[r["distribution"]]
        sc = scalar_cusp(dist)
        z, xi, beta = r["a"], r["s"], r["beta"]
        q = two_community_field_quantities(z, xi, beta, dist)
        qs = [two_community_field_quantities(z, f * xi, beta, dist) for f in (0.8, 1.2)]
        y_plus = np.sqrt(-2.0 / (sc["beta_c"] ** 2 * sc["f2_c"]))
        rows.append({
            "distribution": r["distribution"], "relative_delta": r["relative_delta"],
            "xi_ratio": xi / (y_plus * np.sqrt(r["delta"])),
            "rel_fold_residual": abs(q["fold"]) / max(max(abs(p["fold"]) for p in qs), 1e-300),
            "rel_cusp_residual": abs(q["cusp"]) / max(max(abs(p["cusp"]) for p in qs), 1e-300),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cusp_acceptance.csv", index=False)
    summ = out.groupby("distribution").agg(xi_ratio_min=("xi_ratio", "min"), xi_ratio_max=("xi_ratio", "max"),
                                            max_rel_fold=("rel_fold_residual", "max"), max_rel_cusp=("rel_cusp_residual", "max"))
    summ.to_csv(OUT / "cusp_acceptance_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
