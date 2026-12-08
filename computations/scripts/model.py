"""Core models and numerical utilities for community-structured threshold networks."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import root
from scipy.special import expit, gammainc, gamma, ndtr

FloatArray = NDArray[np.float64]


class ThresholdDistribution:
    """Interface for a smooth threshold CDF and density derivatives."""

    name: str

    def cdf(self, z: ArrayLike) -> FloatArray:
        raise NotImplementedError

    def pdf(self, z: ArrayLike) -> FloatArray:
        raise NotImplementedError

    def pdf1(self, z: ArrayLike) -> FloatArray:
        raise NotImplementedError

    def pdf2(self, z: ArrayLike) -> FloatArray:
        raise NotImplementedError

    def mode(self) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class GammaThreshold(ThresholdDistribution):
    shape: float = 4.0
    scale: float = 0.8
    name: str = "Gamma(4,0.8)"

    def cdf(self, z: ArrayLike) -> FloatArray:
        z = np.asarray(z, dtype=float)
        return np.where(z > 0.0, gammainc(self.shape, z / self.scale), 0.0)

    def pdf(self, z: ArrayLike) -> FloatArray:
        z = np.asarray(z, dtype=float)
        coef = 1.0 / (gamma(self.shape) * self.scale**self.shape)
        return np.where(z > 0.0, coef * z ** (self.shape - 1.0) * np.exp(-z / self.scale), 0.0)

    def _log_derivatives(self, z: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        z = np.asarray(z, dtype=float)
        safe = np.maximum(z, 1e-12)
        l1 = (self.shape - 1.0) / safe - 1.0 / self.scale
        l2 = -(self.shape - 1.0) / safe**2
        l3 = 2.0 * (self.shape - 1.0) / safe**3
        return l1, l2, l3

    def pdf1(self, z: ArrayLike) -> FloatArray:
        z = np.asarray(z, dtype=float)
        l1, _, _ = self._log_derivatives(z)
        return np.where(z > 0.0, self.pdf(z) * l1, 0.0)

    def pdf2(self, z: ArrayLike) -> FloatArray:
        z = np.asarray(z, dtype=float)
        l1, l2, _ = self._log_derivatives(z)
        return np.where(z > 0.0, self.pdf(z) * (l1**2 + l2), 0.0)

    def pdf3(self, z: ArrayLike) -> FloatArray:
        z = np.asarray(z, dtype=float)
        l1, l2, l3 = self._log_derivatives(z)
        return np.where(z > 0.0, self.pdf(z) * (l1**3 + 3.0*l1*l2 + l3), 0.0)

    def mode(self) -> float:
        return (self.shape - 1.0) * self.scale


@dataclass(frozen=True)
class LogisticThreshold(ThresholdDistribution):
    location: float = 2.4
    scale: float = 0.9
    name: str = "Logistic(2.4,0.9)"

    def cdf(self, z: ArrayLike) -> FloatArray:
        return expit((np.asarray(z, dtype=float) - self.location) / self.scale)

    def pdf(self, z: ArrayLike) -> FloatArray:
        F = self.cdf(z)
        return F * (1.0 - F) / self.scale

    def pdf1(self, z: ArrayLike) -> FloatArray:
        F = self.cdf(z)
        f = self.pdf(z)
        return f * (1.0 - 2.0 * F) / self.scale

    def pdf2(self, z: ArrayLike) -> FloatArray:
        F = self.cdf(z)
        f = self.pdf(z)
        return f * ((1.0 - 2.0 * F)**2 - 2.0 * F * (1.0 - F)) / self.scale**2

    def mode(self) -> float:
        return self.location


@dataclass(frozen=True)
class NormalThreshold(ThresholdDistribution):
    mean: float = 2.4
    sd: float = 1.0
    name: str = "Normal(2.4,1.0)"

    def cdf(self, z: ArrayLike) -> FloatArray:
        return ndtr((np.asarray(z, dtype=float) - self.mean) / self.sd)

    def pdf(self, z: ArrayLike) -> FloatArray:
        r = (np.asarray(z, dtype=float) - self.mean) / self.sd
        return np.exp(-0.5 * r**2) / (np.sqrt(2.0 * np.pi) * self.sd)

    def pdf1(self, z: ArrayLike) -> FloatArray:
        dz = np.asarray(z, dtype=float) - self.mean
        return -(dz / self.sd**2) * self.pdf(z)

    def pdf2(self, z: ArrayLike) -> FloatArray:
        dz = np.asarray(z, dtype=float) - self.mean
        return ((dz**2 / self.sd**4) - 1.0 / self.sd**2) * self.pdf(z)

    def mode(self) -> float:
        return self.mean


def scalar_cusp(dist: ThresholdDistribution, alpha: float = 1.0) -> dict[str, float]:
    zc = float(dist.mode())
    fc = float(dist.pdf(zc))
    xc = float(dist.cdf(zc))
    beta_c = 1.0 / fc
    u_c = (zc - beta_c * xc) / alpha
    return {
        "z_c": zc,
        "x_c": xc,
        "beta_c": beta_c,
        "u_c": u_c,
        "f_c": fc,
        "f2_c": float(dist.pdf2(zc)),
    }


def community_matrix(m: int, epsilon: float) -> FloatArray:
    """Symmetric row-stochastic mixing with total external weight epsilon."""
    if m < 2:
        return np.ones((1, 1), dtype=float)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must lie in [0,1]")
    B = np.full((m, m), epsilon / (m - 1), dtype=float)
    np.fill_diagonal(B, 1.0 - epsilon)
    return B


def vector_field(
    x: ArrayLike,
    u: float,
    beta: float,
    B: FloatArray,
    dist: ThresholdDistribution,
    alpha: float = 1.0,
) -> FloatArray:
    x = np.asarray(x, dtype=float)
    z = alpha * u + beta * B.dot(x)
    return -x + dist.cdf(z)


def jacobian(
    x: ArrayLike,
    u: float,
    beta: float,
    B: FloatArray,
    dist: ThresholdDistribution,
    alpha: float = 1.0,
) -> FloatArray:
    x = np.asarray(x, dtype=float)
    z = alpha * u + beta * B.dot(x)
    return -np.eye(len(x)) + beta * np.diag(dist.pdf(z)).dot(B)


def equilibrium_stability(
    x: ArrayLike,
    u: float,
    beta: float,
    B: FloatArray,
    dist: ThresholdDistribution,
    alpha: float = 1.0,
) -> tuple[bool, float, FloatArray]:
    eig = np.linalg.eigvals(jacobian(x, u, beta, B, dist, alpha))
    max_real = float(np.max(eig.real))
    return max_real < -1e-8, max_real, eig


def unique_rows(rows: Iterable[ArrayLike], tol: float = 1e-7) -> list[FloatArray]:
    unique: list[FloatArray] = []
    for row in rows:
        arr = np.asarray(row, dtype=float)
        if not any(np.linalg.norm(arr - old, ord=np.inf) <= tol for old in unique):
            unique.append(arr)
    return unique


def find_equilibria(
    u: float,
    beta: float,
    B: FloatArray,
    dist: ThresholdDistribution,
    seeds: Iterable[ArrayLike],
    alpha: float = 1.0,
    tol: float = 1e-10,
) -> list[FloatArray]:
    roots: list[FloatArray] = []
    for seed in seeds:
        sol = root(lambda x: vector_field(x, u, beta, B, dist, alpha), np.asarray(seed, dtype=float))
        if not sol.success:
            continue
        x = np.asarray(sol.x, dtype=float)
        if np.linalg.norm(vector_field(x, u, beta, B, dist, alpha), ord=np.inf) > tol:
            continue
        if np.any(x < -tol) or np.any(x > 1.0 + tol):
            continue
        roots.append(np.clip(x, 0.0, 1.0))
    return sorted(unique_rows(roots, tol=1e-7), key=lambda value: tuple(value))


def binary_product_seeds(m: int, low: float = 0.05, high: float = 0.95) -> list[FloatArray]:
    return [np.asarray(bits, dtype=float) for bits in product((low, high), repeat=m)]


def two_community_field_quantities(
    a: float,
    s: float,
    beta: float,
    dist: ThresholdDistribution,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Field parametrization and singularity equations for s != 0."""
    zp, zm = a + s, a - s
    Fp, Fm = float(dist.cdf(zp)), float(dist.cdf(zm))
    fp, fm = float(dist.pdf(zp)), float(dist.pdf(zm))
    f1p, f1m = float(dist.pdf1(zp)), float(dist.pdf1(zm))
    M = 0.5 * (Fp + Fm)
    D = 0.5 * (Fp - Fm)
    A = 0.5 * (fp + fm)
    C = 0.5 * (fp - fm)
    P = 0.5 * (f1p + f1m)
    Q = 0.5 * (f1p - f1m)
    if abs(D) < 1e-14:
        raise FloatingPointError("field difference is too small for heterogeneous parametrization")
    u = (a - beta * M) / alpha
    epsilon = 0.5 * (1.0 - s / (beta * D))
    N = D - s * A
    H = 1.0 - beta * A
    fold_numerator = beta * s * C**2 - H * N
    N_a = C - s * P
    N_s = -s * Q
    R_a = 2.0 * beta * s * C * Q + beta * P * N - H * N_a
    R_s = beta * C**2 + 2.0 * beta * s * C * P + beta * Q * N - H * N_s
    cusp_numerator = N * R_a + s * C * R_s
    return {
        "a": a,
        "s": s,
        "u": u,
        "epsilon": epsilon,
        "x1": Fp,
        "x2": Fm,
        "mean": M,
        "difference": D,
        "fold": fold_numerator,
        "cusp": cusp_numerator,
    }
