#!/usr/bin/env python3
"""High-precision recomputation of the continued heterogeneous cusps (Figure 8).

In double precision the fold and cusp numerators R and K lose their significant digits close
to the scalar cusp, because both vanish on the diagonal xi = 0 and their leading terms are of
order t^5 and t^8. Here we solve the scaled system R/xi^3 = 0, K/xi^4 = 0, which removes the
diagonal root, with mpmath at 60 significant digits, and compare with the double-precision
continuation used for Figure 8.
"""
from pathlib import Path

import mpmath as mp
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
mp.mp.dps = 60


def gamma_law():
    k, th = 4, mp.mpf("0.8")
    F = lambda z: 1 - mp.e**(-z/th) * sum((z/th)**j / mp.factorial(j) for j in range(k))
    f = lambda z: z**(k-1) * mp.e**(-z/th) / (mp.factorial(k-1) * th**k)
    return F, f


def logistic_law():
    m, s = mp.mpf("2.4"), mp.mpf("0.9")
    F = lambda z: 1 / (1 + mp.e**(-(z-m)/s))
    f = lambda z: F(z) * (1 - F(z)) / s
    return F, f


def normal_law():
    m, s = mp.mpf("2.4"), mp.mpf("1.0")
    F = lambda z: mp.ncdf((z-m)/s)
    f = lambda z: mp.npdf((z-m)/s) / s
    return F, f


LAWS = {"Gamma(4,0.8)": gamma_law, "Logistic(2.4,0.9)": logistic_law, "Normal(2.4,1.0)": normal_law}


def numerators(F, f, z, xi, beta):
    fp = lambda x: mp.diff(f, x)
    M = (F(z+xi) + F(z-xi))/2; D = (F(z+xi) - F(z-xi))/2
    A = (f(z+xi) + f(z-xi))/2; C = (f(z+xi) - f(z-xi))/2
    P = (fp(z+xi) + fp(z-xi))/2; Q = (fp(z+xi) - fp(z-xi))/2
    N = D - xi*A; H = 1 - beta*A
    R = beta*xi*C**2 - H*N
    Ra = 2*beta*xi*C*Q + beta*P*N - H*(C - xi*P)
    Rs = beta*C**2 + 2*beta*xi*C*P + beta*Q*N + H*xi*Q
    K = N*Ra + xi*C*Rs
    return R, K, M, D


def main() -> None:
    data = pd.read_csv(OUT / "heterogeneous_cusp_scaling.csv")
    rows = []
    for name, law in LAWS.items():
        F, f = law()
        part = data[data["distribution"] == name]
        for _, r in part.iterrows():
            beta = mp.mpf(repr(r["beta"]))
            g = lambda z, xi: [numerators(F, f, z, xi, beta)[0] / xi**3, numerators(F, f, z, xi, beta)[1] / xi**4]
            z, xi = mp.findroot(g, (mp.mpf(repr(r["a"])), mp.mpf(repr(r["s"]))), tol=mp.mpf(10)**-40)
            R, K, M, D = numerators(F, f, z, xi, beta)
            eps = (1 - xi/(beta*D))/2
            u = z - beta*M
            rows.append({"distribution": name, "relative_delta": r["relative_delta"],
                         "epsilon_mp": float(eps), "u_mp": float(u), "contrast_mp": float(2*abs(D)),
                         "epsilon_double": r["epsilon"], "u_double": r["u"], "contrast_double": r["contrast"],
                         "scaled_fold_residual": float(abs(R/xi**3)), "scaled_cusp_residual": float(abs(K/xi**4))})
    out = pd.DataFrame(rows)
    for q in ("epsilon", "u", "contrast"):
        out[f"{q}_reldiff"] = (out[f"{q}_double"] - out[f"{q}_mp"]).abs() / out[f"{q}_mp"].abs()
    out.to_csv(OUT / "cusp_highprecision.csv", index=False)
    print(out.groupby("distribution")[["epsilon_reldiff", "u_reldiff", "contrast_reldiff",
                                        "scaled_fold_residual", "scaled_cusp_residual"]].max().to_string())


if __name__ == "__main__":
    main()
