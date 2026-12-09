#!/usr/bin/env python3
"""Formal Taylor audit of the heterogeneous-cusp blow-up calculation."""
from __future__ import annotations

from pathlib import Path

import sympy as sp

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"


def leading(expr: sp.Expr, t: sp.Symbol, order: int = 14) -> tuple[int, sp.Expr]:
    series = sp.series(expr, t, 0, order).removeO().expand()
    for power in range(order):
        coefficient = sp.simplify(series.coeff(t, power))
        if coefficient != 0:
            return power, sp.factor(coefficient)
    raise RuntimeError(f"no nonzero term below order {order}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    r, s, beta, bc, alpha = sp.symbols("r s beta beta_c alpha", nonzero=True)
    t, AA, SS = sp.symbols("t A S", real=True)
    x0, f2, f3, f4, f5, f6 = sp.symbols("x_c f_2 f_3 f_4 f_5 f_6", nonzero=True)
    h = sp.symbols("h")
    f0 = 1 / bc
    # f_1=f'(z_c)=0. Here f_j denotes the jth derivative of the density.
    Fh = x0 + f0*h + f2*h**3/sp.factorial(3) + f3*h**4/sp.factorial(4) \
        + f4*h**5/sp.factorial(5) + f5*h**6/sp.factorial(6) + f6*h**7/sp.factorial(7)
    fp = sp.diff(Fh, h)
    f1p = sp.diff(fp, h)

    Fplus, Fminus = Fh.subs(h, r+s), Fh.subs(h, r-s)
    pplus, pminus = fp.subs(h, r+s), fp.subs(h, r-s)
    p1plus, p1minus = f1p.subs(h, r+s), f1p.subs(h, r-s)

    M = (Fplus + Fminus) / 2
    D = (Fplus - Fminus) / 2
    Abar = (pplus + pminus) / 2
    C = (pplus - pminus) / 2
    P = (p1plus + p1minus) / 2
    Q = (p1plus - p1minus) / 2
    N = D - s*Abar
    H = 1 - beta*Abar
    R = sp.expand(beta*s*C**2 - H*N)
    Ra = sp.diff(R, r)
    Rs = sp.diff(R, s)
    K = sp.expand(N*Ra + s*C*Rs)

    blowup = {r: t**2*AA, s: t*SS, beta: bc+t**2}
    R_power, R_coefficient = leading(R.subs(blowup), t)
    K_power, K_coefficient = leading(K.subs(blowup), t)

    # Expand the parameter map in blow-up coordinates before differentiating.
    # For every fixed t>0, (A,S)->(r,s) is invertible, so cusp genericity is preserved.
    U = (r - beta*M) / alpha
    E = sp.Rational(1, 2) * (1 - s/(beta*D))
    Uscaled = sp.series(U.subs(blowup), t, 0, 7).removeO().expand()
    Escaled = sp.series(E.subs(blowup), t, 0, 7).removeO().expand()
    Phi_scaled = sp.det(sp.Matrix([
        [sp.diff(Uscaled, AA), sp.diff(Uscaled, SS)],
        [sp.diff(Escaled, AA), sp.diff(Escaled, SS)],
    ]))
    k_scaled = sp.Matrix([sp.diff(Escaled, SS), -sp.diff(Escaled, AA)])
    # Frozen-kernel Hessian k^T (D^2 Phi) k. This is NOT the Whitney test quantity used in the paper;
    # the iterated kernel-field derivative L_k^2 Phi (coefficient 1/27, eq. 34) is computed in
    # notebooks/cusp_asymptotics.ipynb.
    directional_second_scaled = (k_scaled.T * sp.hessian(Phi_scaled, (AA, SS)) * k_scaled)[0]
    D2_power, D2_coefficient = leading(directional_second_scaled, t, order=18)
    gradA_power, gradA_coefficient = leading(sp.diff(Phi_scaled, AA), t, order=18)
    gradS_power, gradS_coefficient = leading(sp.diff(Phi_scaled, SS), t, order=18)

    S2 = -2/(bc**2*f2)
    A_solution = -f3*S2/(8*f2)
    cusp_substitutions = {SS**2: S2, AA: A_solution}
    D2_on_cusp = sp.factor(D2_coefficient.subs(cusp_substitutions))
    gradA_on_cusp = sp.factor(gradA_coefficient.subs(cusp_substitutions))
    gradS_on_cusp = sp.factor(gradS_coefficient.subs(cusp_substitutions))

    expected_R = -f2*SS**3*(1/bc + bc*f2*SS**2/2)/3
    checks = {
        "fold_order": R_power,
        "fold_coefficient_matches": sp.simplify(R_coefficient - expected_R) == 0,
        "cusp_order": K_power,
        "genericity_order": D2_power,
        "fold_regular_gradient": (gradA_on_cusp != 0 or gradS_on_cusp != 0),
    }

    report = [
        "Formal heterogeneous-cusp asymptotics",
        f"R leading order: t^{R_power}",
        f"R coefficient: {sp.sstr(R_coefficient)}",
        f"K leading order: t^{K_power}",
        f"K coefficient: {sp.sstr(K_coefficient)}",
        f"Scaled-coordinate frozen-kernel Hessian k^T D^2Phi k leading order: t^{D2_power}",
        f"Frozen-kernel Hessian coefficient on leading cusp solution (not the Whitney test; see notebook): {sp.sstr(D2_on_cusp)}",
        f"Phi_A leading order t^{gradA_power}, cusp coefficient: {sp.sstr(gradA_on_cusp)}",
        f"Phi_S leading order t^{gradS_power}, cusp coefficient: {sp.sstr(gradS_on_cusp)}",
        f"Checks: {checks}",
    ]
    text = "\n".join(report) + "\n"
    (OUTPUT_DIR / "symbolic_asymptotics.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
