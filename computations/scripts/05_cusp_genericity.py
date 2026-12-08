#!/usr/bin/env python3
"""Verify the local genericity and two-parameter unfolding of the beta=4 cusp."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import root

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_DIR / "computations" / "outputs"
sys.path.insert(0, str(SCRIPT_DIR))

from model import GammaThreshold, community_matrix, scalar_cusp, two_community_field_quantities  # noqa: E402


def null_vectors(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    U, singular, Vh = np.linalg.svd(A)
    v = Vh[-1].copy()
    w = U[:, -1].copy()
    v /= np.linalg.norm(v)
    if v[0] < 0.0:
        v = -v
    pairing = float(w @ v)
    if abs(pairing) < 1e-11:
        raise RuntimeError("left and right null vectors are nearly orthogonal")
    w /= pairing
    return v, w, singular


def bordered_solve(A: np.ndarray, w: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    system = np.block([[A, w[:, None]], [w[None, :], np.zeros((1, 1))]])
    solution = np.linalg.solve(system, np.concatenate([rhs, [0.0]]))
    return solution[:2]


def cusp_candidate(beta: float, dist: GammaThreshold) -> dict[str, float]:
    scalar = scalar_cusp(dist)
    delta = beta - scalar["beta_c"]
    S0 = np.sqrt(-2.0 / (scalar["beta_c"]**2 * scalar["f2_c"]))

    def equations(v: np.ndarray) -> np.ndarray:
        q = two_community_field_quantities(float(v[0]), float(v[1]), beta, dist)
        return np.asarray([q["fold"], q["cusp"]])

    sol = root(equations, np.asarray([scalar["z_c"], S0 * np.sqrt(delta)]), tol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    return two_community_field_quantities(float(sol.x[0]), float(sol.x[1]), beta, dist)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dist = GammaThreshold()
    alpha = 1.0
    beta = 4.0
    candidate = cusp_candidate(beta, dist)
    u = candidate["u"]
    epsilon = candidate["epsilon"]
    x = np.asarray([candidate["x1"], candidate["x2"]])
    B = community_matrix(2, epsilon)
    Be = np.asarray([[-1.0, 1.0], [1.0, -1.0]])
    z = alpha * u + beta * B.dot(x)
    f = dist.pdf(z)
    f1 = dist.pdf1(z)
    f2 = dist.pdf2(z)
    A = -np.eye(2) + beta * np.diag(f).dot(B)

    def Bform(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return beta**2 * f1 * B.dot(p) * B.dot(q)

    def Cform(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return beta**3 * f2 * B.dot(p) * B.dot(q) * B.dot(r)

    v, w, singular = null_vectors(A)
    Bvv = Bform(v, v)
    quadratic = float(w @ Bvv)
    h20 = bordered_solve(A, w, -Bvv)
    cubic = float(w @ (Cform(v, v, v) + 3.0 * Bform(v, h20)))

    Q = np.eye(2) - np.outer(v, w)
    Gu = alpha * f
    Ge = beta * f * Be.dot(x)
    DyGu = alpha * beta * np.diag(f1).dot(B)
    DyGe = beta**2 * np.diag(f1 * Be.dot(x)).dot(B) + beta * np.diag(f).dot(Be)

    unfolding_columns: list[tuple[float, float]] = []
    for Gp, DyGp in ((Gu, DyGu), (Ge, DyGe)):
        hp = bordered_solve(A, w, -Q.dot(Gp))
        gp = float(w @ Gp)
        gsp = float(w @ (DyGp.dot(v) + Bform(v, hp)))
        unfolding_columns.append((gp, gsp))
    unfolding = np.asarray(
        [[unfolding_columns[0][0], unfolding_columns[1][0]],
         [unfolding_columns[0][1], unfolding_columns[1][1]]]
    )

    record = {
        **candidate,
        "equilibrium_residual": float(np.linalg.norm(-x + dist.cdf(z), ord=np.inf)),
        "determinant_jacobian": float(np.linalg.det(A)),
        "smallest_singular_value_jacobian": float(np.min(singular)),
        "left_right_pairing": float(w @ v),
        "quadratic_coefficient": quadratic,
        "cubic_coefficient": cubic,
        "unfolding_determinant": float(np.linalg.det(unfolding)),
        "unfolding_smallest_singular_value": float(np.min(np.linalg.svd(unfolding, compute_uv=False))),
        "h20_residual": float(np.linalg.norm(A.dot(h20) + Bvv, ord=np.inf)),
        "h20_gauge": float(w @ h20),
    }
    pd.DataFrame([record]).to_csv(OUTPUT_DIR / "cusp_genericity_beta4.csv", index=False)

    checks = {
        "equilibrium": record["equilibrium_residual"] < 1e-9,
        "simple_zero_eigenvalue": record["smallest_singular_value_jacobian"] < 1e-8,
        "quadratic_degeneracy": abs(quadratic) < 1e-8,
        "cubic_nondegeneracy": abs(cubic) > 1e-5,
        "unfolding_transversality": abs(record["unfolding_determinant"]) > 1e-6,
    }
    pd.DataFrame([checks]).to_csv(OUTPUT_DIR / "cusp_genericity_checks.csv", index=False)
    if not all(checks.values()):
        raise RuntimeError(f"genericity verification failed: {checks}")
    print(pd.DataFrame([record]).to_string(index=False))
    print(checks)


if __name__ == "__main__":
    main()
