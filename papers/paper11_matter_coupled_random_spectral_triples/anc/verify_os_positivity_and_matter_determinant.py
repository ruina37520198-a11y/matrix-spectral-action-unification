#!/usr/bin/env python3
"""Deterministic single-threaded verification for Paper XI (Theorems 4.1 & 5.1, Prop. 4.2).

Verifies without Monte Carlo or HMC:
  1. Theorem 4.1: Universal commutator Laplacian Delta_D = sum_a [H_a, [H_a, .]],
     exact real Gaussian determinant vs. N^2 x N^2 real matrix determinant,
     strict non-rescalability (L' > 0, L'' < 0, L''' > 0) and spectral bounds,
     origin-curvature threshold (2 at g_2=-1, m^2=1) separating SM (4/96) and
     PS (68/96) from GUT 10_C+126bar_C+120+210 (602/96), exact traceless N=2
     covariance compression, and planar Fourier-Bochner / formal large-m_hat
     continued-contact-branch shift corollaries.
  2. Proposition 4.2: Exact Gaussian-integer equality between direct d_V*N^2
     Kronecker traces, ordered-subset formula, and O(d_V^3 N^3) block contraction
     for T_2 and T_4 across d_V=2 (both sign patterns) and d_V=4.
  3. Theorem 5.1: Exact quartic R=1 positive transfer matrix and T=2 centered
     degeneracy; exact rational LDL^T verification of the T=8, R=3 counterexample
     to T >= 2R+2 and failure at T=10 (T >= 3R); R=2, T=6 analytic minor -1/144^2
     and 3^6 deterministic Gauss-Hermite OS Gram minimum; exact rational certificates
     for T=4 sextic (traces 4, 258, 440, 680) and both signs of +/- f0 Tr exp(-D^2)
     via Newton sums + Taylor remainder plus 3^4 deterministic quadrature minima;
     higher-power k=3,4,5 quadratic range checks; and T=6 dynamical temporal
     link-lapse walk polynomial and symbolic e^{-c} - 1 < 0 minor on {0,1} and {1,2}.

Runs single-threaded (< 5 s), writes anc/os_positivity_and_matter_determinant_results.json
(unless --no-write is passed), and emits strict JSON to stdout.
"""
from __future__ import annotations

import os
import sys
import time


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

sys.dont_write_bytecode = True
_T0 = time.perf_counter()

_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np
from numpy.polynomial.hermite import hermgauss
import scipy
from scipy.integrate import quad
from scipy.linalg import expm
import sympy as sp


def round_sig(obj: object, sig: int = 12) -> object:
    """Recursively round floats to `sig` significant digits for deterministic JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if obj == 0.0:
            return 0.0
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, list):
        return [round_sig(x, sig) for x in obj]
    if isinstance(obj, tuple):
        return [round_sig(x, sig) for x in obj]
    if isinstance(obj, dict):
        return {k: round_sig(v, sig) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Exact Gaussian-rational (Q[i]) linear algebra helpers (zero floating error)
# ---------------------------------------------------------------------------

class GQ:
    """Exact element of Q(i) represented by two Fractions."""

    __slots__ = ("re", "im")

    def __init__(self, re: Fraction | int = 0, im: Fraction | int = 0) -> None:
        self.re = re if isinstance(re, Fraction) else Fraction(re)
        self.im = im if isinstance(im, Fraction) else Fraction(im)

    def __add__(self, other: "GQ") -> "GQ":
        return GQ(self.re + other.re, self.im + other.im)

    def __sub__(self, other: "GQ") -> "GQ":
        return GQ(self.re - other.re, self.im - other.im)

    def __neg__(self) -> "GQ":
        return GQ(-self.re, -self.im)

    def __mul__(self, other: "GQ") -> "GQ":
        return GQ(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def conj(self) -> "GQ":
        return GQ(self.re, -self.im)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GQ):
            return False
        return self.re == other.re and self.im == other.im

    def __repr__(self) -> str:
        return f"GQ({self.re}, {self.im})"


GQ0 = GQ(0, 0)
GQ1 = GQ(1, 0)
GQI = GQ(0, 1)


def gq_mat_zeros(rows: int, cols: int) -> list[list[GQ]]:
    return [[GQ0 for _ in range(cols)] for _ in range(rows)]


def gq_mat_eye(n: int) -> list[list[GQ]]:
    m = gq_mat_zeros(n, n)
    for i in range(n):
        m[i][i] = GQ1
    return m


def gq_mat_add(a: list[list[GQ]], b: list[list[GQ]]) -> list[list[GQ]]:
    r, c = len(a), len(a[0])
    return [[a[i][j] + b[i][j] for j in range(c)] for i in range(r)]


def gq_mat_scale(s: GQ, a: list[list[GQ]]) -> list[list[GQ]]:
    return [[s * x for x in row] for row in a]


def gq_mat_mul(a: list[list[GQ]], b: list[list[GQ]]) -> list[list[GQ]]:
    r, k, c = len(a), len(b), len(b[0])
    out = gq_mat_zeros(r, c)
    for i in range(r):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            ait = ai[t]
            if ait.re == 0 and ait.im == 0:
                continue
            bt = b[t]
            for j in range(c):
                btj = bt[j]
                if btj.re == 0 and btj.im == 0:
                    continue
                oi[j] = oi[j] + ait * btj
    return out


def gq_mat_transpose(a: list[list[GQ]]) -> list[list[GQ]]:
    r, c = len(a), len(a[0])
    return [[a[i][j] for i in range(r)] for j in range(c)]


def gq_mat_trace(a: list[list[GQ]]) -> GQ:
    acc = GQ0
    for i in range(len(a)):
        acc = acc + a[i][i]
    return acc


def gq_kron(a: list[list[GQ]], b: list[list[GQ]]) -> list[list[GQ]]:
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    out = gq_mat_zeros(ra * rb, ca * cb)
    for i in range(ra):
        for j in range(ca):
            aij = a[i][j]
            if aij.re == 0 and aij.im == 0:
                continue
            for p in range(rb):
                for q in range(cb):
                    out[i * rb + p][j * cb + q] = aij * b[p][q]
    return out


def rational_ldlt_pivots(mat: list[list[Fraction]]) -> tuple[list[Fraction], list[Fraction]]:
    """Exact rational LDL^T pivots and leading principal minors for symmetric Q-matrix."""
    n = len(mat)
    a = [[Fraction(x) for x in row] for row in mat]
    l_mat = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    pivots: list[Fraction] = []
    minors: list[Fraction] = []
    prod_p = Fraction(1)
    for j in range(n):
        s = a[j][j]
        for k in range(j):
            s -= l_mat[j][k] * l_mat[j][k] * pivots[k]
        pivots.append(s)
        prod_p *= s
        minors.append(prod_p)
        if s == 0:
            raise ValueError(f"Zero pivot encountered at index {j}")
        for i in range(j + 1, n):
            t = a[i][j]
            for k in range(j):
                t -= l_mat[i][k] * l_mat[j][k] * pivots[k]
            l_mat[i][j] = t / s
    return pivots, minors


def pauli_gq() -> dict[str, list[list[GQ]]]:
    return {
        "I": [[GQ1, GQ0], [GQ0, GQ1]],
        "X": [[GQ0, GQ1], [GQ1, GQ0]],
        "Y": [[GQ0, -GQI], [GQI, GQ0]],
        "Z": [[GQ1, GQ0], [GQ0, -GQ1]],
    }


def make_check(
    cid: str,
    method: str,
    expected: object,
    actual: object,
    tolerance: object,
    passed: bool,
) -> dict[str, object]:
    return {
        "id": cid,
        "method": method,
        "expected": expected,
        "actual": actual,
        "tolerance": tolerance,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Module 1: Theorem 4.1 - Scalar Determinant, Bounds, Ratios, N=2 & Planar
# ---------------------------------------------------------------------------

def verify_theorem_41(checks: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    # 1a. Universal commutator Laplacian across eta=+1 and eta=-1
    def herm_basis_np(n: int) -> list[np.ndarray]:
        basis: list[np.ndarray] = []
        for i in range(n):
            e = np.zeros((n, n), dtype=np.complex128)
            e[i, i] = 1.0
            basis.append(e)
        inv_s2 = 1.0 / math.sqrt(2.0)
        for i in range(n):
            for j in range(i + 1, n):
                er = np.zeros((n, n), dtype=np.complex128)
                er[i, j] = inv_s2
                er[j, i] = inv_s2
                basis.append(er)
                ei = np.zeros((n, n), dtype=np.complex128)
                ei[i, j] = 1j * inv_s2
                ei[j, i] = -1j * inv_s2
                basis.append(ei)
        return basis

    def build_DM_full_np(Gs: list[np.ndarray], Hs: list[np.ndarray], etas: list[int]) -> np.ndarray:
        n = Hs[0].shape[0]
        In = np.eye(n, dtype=np.complex128)
        dim = Gs[0].shape[0] * n * n
        D = np.zeros((dim, dim), dtype=np.complex128)
        for G, H, eta in zip(Gs, Hs, etas):
            L_H = np.kron(H, In)
            R_H = np.kron(In, H.T)
            D += np.kron(G, L_H + eta * R_H)
        return D

    def build_delta_direct_and_formula(
        Gs: list[np.ndarray], Hs: list[np.ndarray], etas: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        n = Hs[0].shape[0]
        dV = Gs[0].shape[0]
        In = np.eye(n, dtype=np.complex128)
        Iv = np.eye(dV, dtype=np.complex128)
        D = build_DM_full_np(Gs, Hs, etas)
        basis = herm_basis_np(n)
        m_dim = len(basis)
        M_dir = np.zeros((m_dim, m_dim), dtype=np.float64)
        M_form = np.zeros((m_dim, m_dim), dtype=np.float64)
        comms = []
        for X in basis:
            LX = np.kron(Iv, np.kron(X, In))
            comms.append(D @ LX - LX @ D)
        for a in range(m_dim):
            for b in range(m_dim):
                val = np.trace(comms[a].conj().T @ comms[b]) / (dV * n)
                M_dir[a, b] = float(np.real(val))
                DXb = np.zeros((n, n), dtype=np.complex128)
                for H in Hs:
                    c1 = H @ basis[b] - basis[b] @ H
                    DXb += H @ c1 - c1 @ H
                M_form[a, b] = float(np.real(np.trace(basis[a] @ DXb)))
        return M_dir, M_form

    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    # Test (0,1) at N=3 with non-degenerate spectrum, and (1,0), (2,0), (1,1) at N=2
    H3 = np.diag([-1.0, 0.5, 2.0]).astype(np.complex128)
    M_dir_01, M_form_01 = build_delta_direct_and_formula([np.ones((1, 1), dtype=np.complex128)], [H3], [-1])
    err_lap_01 = float(np.max(np.abs(M_dir_01 - M_form_01)))
    m2_test = 1.5
    eig_01 = np.sort(np.linalg.eigvalsh(M_dir_01))
    lams = np.array([-1.0, 0.5, 2.0])
    eig_expected_01 = np.sort(((lams[:, None] - lams[None, :]) ** 2).ravel())
    err_spec_01 = float(np.max(np.abs(eig_01 - eig_expected_01)))
    logdet_mat_01 = 0.5 * float(np.linalg.slogdet(m2_test * np.eye(9) + M_dir_01)[1])
    logdet_sum_01 = 0.5 * float(np.sum(np.log(m2_test + eig_expected_01)))
    err_logdet_01 = abs(logdet_mat_01 - logdet_sum_01)

    H1_2 = I2 + s3
    H2_2 = 0.7 * s2 + 0.3 * s1
    max_lap_err = err_lap_01
    for Gs, Hs, etas in (
        ([np.ones((1, 1), dtype=np.complex128)], [H1_2 + H2_2], [+1]),
        ([s1, s2], [H1_2, H2_2], [+1, +1]),
        ([s1, s2], [H1_2, H2_2], [+1, -1]),
    ):
        Md, Mf = build_delta_direct_and_formula(Gs, Hs, etas)
        max_lap_err = max(max_lap_err, float(np.max(np.abs(Md - Mf))))

    checks.append(
        make_check(
            "thm41_universal_commutator_laplacian",
            "direct_vs_formula_float64",
            0.0,
            max_lap_err,
            1e-13,
            max_lap_err <= 1e-13,
        )
    )
    checks.append(
        make_check(
            "thm41_n3_real_gaussian_determinant",
            "slogdet_vs_pairwise_sum",
            0.0,
            max(err_spec_01, err_logdet_01),
            1e-13,
            max(err_spec_01, err_logdet_01) <= 1e-13,
        )
    )

    # 1b. Exact N=2 benchmark: H = diag(-1/2, 1/2), m^2 = 1
    H_bench = np.diag([-0.5, 0.5]).astype(np.complex128)
    Md_b, _ = build_delta_direct_and_formula([np.ones((1, 1), dtype=np.complex128)], [H_bench], [-1])
    spec_b = np.sort(np.linalg.eigvalsh(Md_b))
    spec_b_err = float(np.max(np.abs(spec_b - np.array([0.0, 0.0, 1.0, 1.0]))))
    # Exact symbolic derivation of Delta_0(X) = [H, [H, X]] matrix on h_2 from H = diag(-1/2, 1/2)
    lam_s = sp.Symbol("lambda")
    H_b_sp = sp.diag(-sp.Rational(1, 2), sp.Rational(1, 2))
    h2_basis_sp = [
        sp.Matrix([[1, 0], [0, 0]]),
        sp.Matrix([[0, 0], [0, 1]]),
        sp.Matrix([[0, 1], [1, 0]]),
        sp.Matrix([[0, sp.I], [-sp.I, 0]]),
    ]
    h2_norms_sp = [sp.trace(B * B) for B in h2_basis_sp]
    M_b_exact = sp.zeros(4, 4)
    for col_j, Bj in enumerate(h2_basis_sp):
        c1 = H_b_sp * Bj - Bj * H_b_sp
        c2 = H_b_sp * c1 - c1 * H_b_sp
        for row_i, Bi in enumerate(h2_basis_sp):
            M_b_exact[row_i, col_j] = sp.simplify(sp.trace(Bi * c2) / h2_norms_sp[row_i])
    charpoly_b = sp.factor(M_b_exact.charpoly(lam_s).as_expr())
    checks.append(
        make_check(
            "thm41_n2_laplacian_spectrum",
            "exact_symbolic_operator_and_eigvalsh",
            [0, 0, 1, 1],
            [round(float(x), 14) for x in spec_b],
            1e-14,
            spec_b_err <= 1e-14 and charpoly_b == lam_s**2 * (lam_s - 1) ** 2,
        )
    )

    # Symbolic L(z) = 2*log(1 + z), derivatives, non-rescalability, and spectral bounds
    z_sym = sp.Symbol("z", positive=True)
    L_sym = 2 * sp.log(1 + z_sym)
    d1_sym = sp.simplify(sp.diff(L_sym, z_sym, 1))
    d2_sym = sp.simplify(sp.diff(L_sym, z_sym, 2))
    d3_sym = sp.simplify(sp.diff(L_sym, z_sym, 3))
    z_pts = [Fraction(1, 4), Fraction(1, 1), Fraction(4, 1)]
    deriv_signs_ok = True
    bounds_n2_ok = True
    n2_lower_strict_ok = True
    n2_upper_saturated_ok = True
    n2_bounds_rows = []
    for zf in z_pts:
        zv = float(zf)
        d1v = float(d1_sym.subs(z_sym, sp.Rational(zf.numerator, zf.denominator)))
        d2v = float(d2_sym.subs(z_sym, sp.Rational(zf.numerator, zf.denominator)))
        d3v = float(d3_sym.subs(z_sym, sp.Rational(zf.numerator, zf.denominator)))
        if not (d1v > 0.0 and d2v < 0.0 and d3v > 0.0):
            deriv_signs_ok = False
        L_val = 2.0 * math.log(1.0 + zv)
        lo_val = math.log(1.0 + 2.0 * zv)
        hi_val = 2.0 * math.log(1.0 + zv)
        if not (lo_val < L_val - 1e-12):
            n2_lower_strict_ok = False
        if not (abs(L_val - hi_val) <= 1e-15):
            n2_upper_saturated_ok = False
        n2_bounds_rows.append(
            {
                "z": str(zf),
                "L_z": L_val,
                "lower_bound": lo_val,
                "upper_bound": hi_val,
                "lower_strict": bool(lo_val < L_val),
                "upper_saturated": bool(abs(L_val - hi_val) <= 1e-15),
                "L_prime": d1v,
                "L_double_prime": d2v,
                "L_triple_prime": d3v,
            }
        )
    bounds_n2_ok = n2_lower_strict_ok and n2_upper_saturated_ok

    # Non-degenerate N=3 strict inequality check for spectral bounds: H = diag(-1, 0, 2)
    # Nonzero eigenvalues of Delta_0: (1, 1, 4, 4, 9, 9), ell = 6, Q = 28
    deltas_n3 = [1.0, 1.0, 4.0, 4.0, 9.0, 9.0]
    ell_n3 = len(deltas_n3)
    Q_n3 = sum(deltas_n3)
    bounds_n3_strict_ok = True
    for zf in z_pts:
        zv = float(zf)
        L3 = sum(math.log(1.0 + zv * d) for d in deltas_n3)
        lo3 = math.log(1.0 + zv * Q_n3)
        hi3 = ell_n3 * math.log(1.0 + zv * Q_n3 / ell_n3)
        if not (lo3 < L3 < hi3):
            bounds_n3_strict_ok = False

    checks.append(
        make_check(
            "thm41_derivative_signs_and_nonrescalability",
            "symbolic_and_numeric_at_z_1_4_1_4",
            {"L1": ">0", "L2": "<0", "L3": ">0", "exprs": ["2/(z + 1)", "-2/(z + 1)**2", "4/(z + 1)**3"]},
            {"all_signs_hold": deriv_signs_ok, "exprs": [str(d1_sym), str(d2_sym), str(d3_sym)]},
            "exact",
            deriv_signs_ok and d1_sym == 2 / (z_sym + 1) and d2_sym == -2 / (z_sym + 1) ** 2 and d3_sym == 4 / (z_sym + 1) ** 3,
        )
    )
    checks.append(
        make_check(
            "thm41_spectral_bounds_n2_and_strict_n3",
            "analytic_inequalities_at_z_1_4_1_4",
            {"n2_lower_strict_upper_saturated": True, "n3_strict_bounds_ok": True},
            {"n2_lower_strict_upper_saturated": bounds_n2_ok, "n3_strict_bounds_ok": bounds_n3_strict_ok},
            1e-15,
            bounds_n2_ok and bounds_n3_strict_ok,
        )
    )

    # 1c. Origin-curvature threshold (= 2 at g_2=-1, m^2=1) & N=2 exact covariance compression
    N_F = 96
    g2_ref = Fraction(-1, 1)
    g4_ref = Fraction(1, 1)
    m2_ref = Fraction(1, 1)
    T2_D0 = Fraction(2, 1)
    T4_D0 = Fraction(2, 1)
    Q_D0 = Fraction(2, 1)
    crit_ratio = -2 * m2_ref * g2_ref * T2_D0 / Q_D0  # exact 2

    # High-precision 1D quadrature for traceless N=2 expected spread E[z] and -Cov(z, log(1+z))
    # Weight proportional to z^(1/2) * exp(-2*N_F*(g2*z + g4*z^2)) * (1 + z/m^2)^(-N_S) dz.
    # Substitute z = u^2 (z^(1/2) dz = 2 u^2 du, smooth at u=0) and shift exponent by its exact
    # maximum L_max(N_S) on z >= 0 so the integrand is O(1) across all N_S including N_S = 602.
    def n2_moments(ns_val: float) -> tuple[float, float, float]:
        # Log-Boltzmann L(z) = 2*N_F*(z - z^2) - ns_val*log(1 + z); L'(z) = 0 <=>
        # 4*N_F*z^2 + 2*N_F*z + (ns_val - 2*N_F) = 0 (at g2=-1, g4=1, m^2=1).
        c0 = ns_val - 2.0 * N_F
        if c0 >= 0.0:
            z_peak = 0.0
        else:
            disc = (2.0 * N_F) ** 2 - 4.0 * (4.0 * N_F) * c0
            z_peak = (-2.0 * N_F + math.sqrt(disc)) / (8.0 * N_F)

        def log_boltz(z: float) -> float:
            return 2.0 * N_F * (z - z * z) - ns_val * math.log1p(z)

        L_max = log_boltz(z_peak)

        def weight_u(u: float) -> float:
            z = u * u
            expo = log_boltz(z) - L_max
            if expo < -700.0:
                return 0.0
            return 2.0 * z * math.exp(expo)

        u_max = 2.5  # z = 6.25 -> expo < -6000 (exact 0.0 in IEEE-754)
        _check(weight_u(u_max) == 0.0)
        u_peak = math.sqrt(z_peak) if z_peak > 0.0 else 0.05
        pts = sorted({p for p in (0.01, 0.05, 0.15, u_peak, 0.5, 1.0, 1.5) if 0.0 < p < u_max})

        Z0, e0 = quad(weight_u, 0.0, u_max, points=pts, epsabs=0.0, epsrel=1e-13, limit=250)
        Z1, e1 = quad(lambda u: (u * u) * weight_u(u), 0.0, u_max, points=pts, epsabs=0.0, epsrel=1e-13, limit=250)
        Zl, el_err = quad(
            lambda u: math.log1p(u * u) * weight_u(u), 0.0, u_max, points=pts, epsabs=0.0, epsrel=1e-13, limit=250
        )
        Zzl, ezl = quad(
            lambda u: (u * u) * math.log1p(u * u) * weight_u(u),
            0.0,
            u_max,
            points=pts,
            epsabs=0.0,
            epsrel=1e-13,
            limit=250,
        )
        max_rel_quad_err = max(e0 / abs(Z0), e1 / abs(Z1), el_err / abs(Zl), ezl / abs(Zzl))
        _check(max_rel_quad_err < 1e-12, f"N_S={ns_val} quad rel err too large: {max_rel_quad_err}")
        ez = Z1 / Z0
        el = Zl / Z0
        ezl_val = Zzl / Z0
        cov = ezl_val - ez * el
        return ez, cov, max_rel_quad_err

    # Verify d/dN_S E[z] = -Cov(z, log(1+z)) numerically at BOTH N_S = 68 and N_S = 602 via central FD
    eps_ns = 1e-4
    ez_68p, _, _ = n2_moments(68.0 + eps_ns)
    ez_68m, _, _ = n2_moments(68.0 - eps_ns)
    fd_deriv_68 = (ez_68p - ez_68m) / (2.0 * eps_ns)
    _, cov_68, _ = n2_moments(68.0)
    cov_rel_err_68 = abs(fd_deriv_68 - (-cov_68)) / abs(cov_68)

    ez_602p, _, _ = n2_moments(602.0 + eps_ns)
    ez_602m, _, _ = n2_moments(602.0 - eps_ns)
    fd_deriv_602 = (ez_602p - ez_602m) / (2.0 * eps_ns)
    _, cov_602, _ = n2_moments(602.0)
    cov_rel_err_602 = abs(fd_deriv_602 - (-cov_602)) / abs(cov_602)
    cov_identity_err = max(cov_rel_err_68, cov_rel_err_602)

    # Symbolic proof of covariance identity for generic weight w0(z) * (1 + z/m^2)^(-N_S)
    ns_sym = sp.Symbol("N_S", real=True)
    # Check d/dN_S (N1/D0) = -Cov with abstract functions
    Z_fn = sp.Function("Z")(ns_sym)
    N1_fn = sp.Function("N1")(ns_sym)
    E_expr = N1_fn / Z_fn
    dE_dNs = sp.simplify(sp.diff(E_expr, ns_sym))
    # Substituting Z' = -Z * E[log], N1' = -Z * E[z*log] recovers -(E[z*log] - E[z]*E[log])
    El_s, Ezl_s, Ez_s = sp.symbols("E_log E_zlog E_z")
    dE_sub = sp.simplify(
        dE_dNs.subs({sp.diff(Z_fn, ns_sym): -Z_fn * El_s, sp.diff(N1_fn, ns_sym): -Z_fn * Ezl_s, N1_fn: Z_fn * Ez_s})
    )
    cov_sym_ok = sp.simplify(dE_sub + (Ezl_s - Ez_s * El_s)) == 0

    models_ns = [
        ("Pure gravity", 0, "0 real scalars"),
        ("SM", 4, "Higgs doublet (4 real scalars)"),
        ("Minimal PS", 68, "one-bidoublet PS (68 real scalars)"),
        ("GUT SO(10) 10_C + 126bar_C + 120 + 210", 602, "20 + 252 + 120 + 210 = 602 real scalars"),
    ]
    scalar_ratios_table: list[dict[str, object]] = []
    radial_actions_by_model: dict[str, list[dict[str, object]]] = {}
    z_grid = [round(0.25 * k, 4) for k in range(17)]  # 0.0 to 4.0 step 0.25 (includes 0.25, 1.0, 4.0)
    ez_sequence: list[float] = []
    max_n2_quad_rel_err = 0.0

    for label, ns, content_desc in models_ns:
        ratio_f = Fraction(ns, N_F)
        curv_f = g2_ref * T2_D0 + ratio_f * Q_D0 / (2 * m2_ref)  # = -2 + N_S/N_F
        curv_per_T2 = curv_f / T2_D0
        ez_val, cov_val, q_rel_err = n2_moments(float(ns))
        max_n2_quad_rel_err = max(max_n2_quad_rel_err, q_rel_err)
        ez_sequence.append(ez_val)
        rad_at_3 = {}
        for zf in z_pts:
            zv = float(zf)
            # (S_eff(s D_0) - S_eff(0)) / N_F = g2*T2*z + g4*T4*z^2 + (N_S/(2 N_F))*L(z)
            # With g2=-1, g4=1, T2=T4=2, L(z)=2*log(1+z): -2*z + 2*z^2 + (N_S/N_F)*log(1+z)
            val = float(g2_ref * T2_D0) * zv + float(g4_ref * T4_D0) * (zv**2) + float(ratio_f) * math.log1p(zv)
            rad_at_3[f"z_{zf}"] = val

        scalar_ratios_table.append(
            {
                "model": label,
                "scalar_content": content_desc,
                "N_S": ns,
                "N_F": N_F,
                "ratio_exact": str(ratio_f),
                "ratio_float": float(ratio_f),
                "origin_threshold_exact": str(crit_ratio),
                "above_origin_threshold": bool(ratio_f > crit_ratio),
                "local_curvature_exact": str(curv_f),
                "local_curvature_float": float(curv_f),
                "local_curvature_per_T2_exact": str(curv_per_T2),
                "radial_action_at_z": rad_at_3,
                "N2_expected_z": ez_val,
                "N2_expected_dirac_var": 0.5 * ez_val,
                "N2_neg_cov_dEz_dNS": -cov_val,
                "N2_quad_max_rel_err": q_rel_err,
            }
        )
        radial_actions_by_model[label] = [
            {
                "z": zv,
                "action_per_NF": float(g2_ref * T2_D0) * zv
                + float(g4_ref * T4_D0) * (zv**2)
                + float(ratio_f) * math.log1p(zv),
            }
            for zv in z_grid
        ]

    strictly_decreasing_ez = all(ez_sequence[i] > ez_sequence[i + 1] for i in range(len(ez_sequence) - 1))
    threshold_sep_ok = (
        crit_ratio == Fraction(2, 1)
        and Fraction(4, 96) < crit_ratio
        and Fraction(68, 96) < crit_ratio
        and Fraction(602, 96) > crit_ratio
    )
    checks.append(
        make_check(
            "thm41_origin_curvature_threshold_separation",
            "exact_rational_comparison",
            {"threshold": "2", "below": ["0", "1/24", "17/24"], "above": ["301/48"]},
            {
                "threshold": str(crit_ratio),
                "SM": str(Fraction(4, 96)),
                "PS": str(Fraction(68, 96)),
                "GUT": str(Fraction(602, 96)),
                "separated": threshold_sep_ok,
            },
            "exact",
            threshold_sep_ok,
        )
    )
    checks.append(
        make_check(
            "thm41_n2_covariance_compression",
            "symbolic_and_rescaled_u2_quadrature",
            {"symbolic_identity": True, "strictly_decreasing_Ez": True, "fd_rel_err_68_and_602": 0.0, "quad_rel_err": 0.0},
            {
                "symbolic_identity": cov_sym_ok,
                "strictly_decreasing_Ez": strictly_decreasing_ez,
                "fd_rel_err_68": cov_rel_err_68,
                "fd_rel_err_602": cov_rel_err_602,
                "max_quad_rel_err": max_n2_quad_rel_err,
                "Ez_Pure_SM_PS_GUT": ez_sequence,
            },
            1e-9,
            cov_sym_ok
            and strictly_decreasing_ez
            and cov_identity_err <= 1e-9
            and max_n2_quad_rel_err <= 1e-12,
        )
    )

    # 1d. Planar corollaries: Fourier-Bochner multiplier & heavy-m_hat asymptotic shift
    u_s, m_s, ns_p, nf_p, g4_p, m_bare = sp.symbols("u m_hat N_S N_F g_4 m", positive=True)
    K_pair = -sp.log(u_s) + (ns_p / 2) * sp.log(u_s**2 + m_s**2)
    dK_du = sp.factor(sp.diff(K_pair, u_s))
    u_star_target = m_s / sp.sqrt(ns_p - 1)
    d2K_du2_at_star = sp.simplify(sp.diff(K_pair, u_s, 2).subs(u_s, u_star_target))
    u_star_ok = (
        sp.simplify(dK_du.subs(u_s, u_star_target)) == 0
        and sp.simplify(d2K_du2_at_star - 2 * (ns_p - 1) ** 2 / (ns_p * m_s**2)) == 0
    )

    # Numerical verification of Fourier-Bochner identity on zero-mass Gaussian dipole
    # nu(x) = g_sigma(x - a) - g_sigma(x + a), nu_hat(xi) = -2i * sin(a*xi) * exp(-sigma^2*xi^2/2)
    a_dip, sig_dip, mh_dip, ns_dip = 0.7, 0.35, 1.3, 4.0
    # Real-space double integral reduces via convolution y = x1 - x2 to 1D integral with
    # (nu * nu_tilde)(y) = 2*g_{s*sqrt2}(y) - g_{s*sqrt2}(y-2a) - g_{s*sqrt2}(y+2a)
    s2 = sig_dip * math.sqrt(2.0)

    def g_norm(y: float, mu: float) -> float:
        return math.exp(-0.5 * ((y - mu) / s2) ** 2) / (s2 * math.sqrt(2.0 * math.pi))

    def real_integrand(y: float) -> float:
        if y == 0.0:
            return 0.0
        conv = 2.0 * g_norm(y, 0.0) - g_norm(y, 2.0 * a_dip) - g_norm(y, -2.0 * a_dip)
        kern = -math.log(y) + 0.5 * ns_dip * math.log(y * y + mh_dip * mh_dip)
        return 2.0 * conv * kern  # symmetric in y, integrate [0, inf)

    def fourier_integrand(xi: float) -> float:
        if xi == 0.0:
            return 0.0
        # int_R dxi/(2pi) |nu_hat(xi)|^2 * (pi/|xi|) * (1 - N_S * exp(-m_hat*|xi|))
        # = int_0^inf dxi * (4*sin^2(a*xi)*exp(-sig^2*xi^2)) / xi * (1 - N_S * exp(-m_hat*xi))
        nu_hat_sq = 4.0 * (math.sin(a_dip * xi) ** 2) * math.exp(-(sig_dip**2) * (xi**2))
        return nu_hat_sq * (1.0 - ns_dip * math.exp(-mh_dip * xi)) / xi

    # Split [0, 1] via y = exp(-t) (analytic integrand, removes log(y) endpoint singularity) + [1, 15]
    val_real_01, _ = quad(
        lambda t: real_integrand(math.exp(-t)) * math.exp(-t),
        0.0,
        40.0,
        epsabs=1e-14,
        epsrel=1e-13,
        limit=200,
    )
    val_real_15, _ = quad(
        real_integrand,
        1.0,
        15.0,
        points=[1.4],
        epsabs=1e-14,
        epsrel=1e-13,
        limit=200,
    )
    val_real = val_real_01 + val_real_15
    val_four, _ = quad(fourier_integrand, 0.0, 45.0, epsabs=1e-14, epsrel=1e-13, limit=200)
    bochner_err = abs(val_real - val_four)

    # Heavy-m_hat planar shift: t_eff = t + N_S/(2 m_hat^2), g4_eff/g4 = 1 - N_S/(4 m_hat^4)
    # Critical condition t_eff / sqrt(1 - N_S/(4 m_hat^4)) = -4*sqrt(2)
    inv_m2 = sp.Symbol("eps", real=True)  # eps = 1 / m_hat^2
    tc_series = sp.series(
        -4 * sp.sqrt(2) * sp.sqrt(1 - ns_p * inv_m2**2 / 4) - ns_p * inv_m2 / 2,
        inv_m2,
        0,
        3,
    ).removeO()
    tc_expected = -4 * sp.sqrt(2) - ns_p * inv_m2 / 2 + sp.sqrt(2) * ns_p * inv_m2**2 / 2
    tc_series_ok = sp.simplify(tc_series - tc_expected) == 0

    # Bare-coupling substitution eps = 1 / (m^2 * sqrt(N_F * g_4)) and multiply by sqrt(g_4 / N_F)
    g2c_bare = sp.expand(
        tc_series.subs(inv_m2, 1 / (m_bare**2 * sp.sqrt(nf_p * g4_p))) * sp.sqrt(g4_p / nf_p)
    )
    g2c_expected = (
        -4 * sp.sqrt(2) * sp.sqrt(g4_p / nf_p)
        - (ns_p / nf_p) / (2 * m_bare**2)
        + sp.sqrt(2) * (ns_p / nf_p) / (2 * m_bare**4 * sp.sqrt(nf_p * g4_p))
    )
    g2c_bare_ok = sp.simplify(g2c_bare - g2c_expected) == 0

    checks.append(
        make_check(
            "thm41_planar_bochner_and_heavy_mass_shift",
            "symbolic_and_1d_quadrature_formal_continued_contact_branch",
            {
                "u_star": "m_hat/sqrt(N_S - 1)",
                "formal_continued_contact_branch": "-4*sqrt(2) - N_S/(2*m_hat^2) + sqrt(2)*N_S/(2*m_hat^4)",
                "scope_note": "formal expansion of the continued contact branch (global minimality/non-preemption unproved for N_S > 1)",
                "bochner_err": 0.0,
            },
            {
                "u_star_ok": u_star_ok,
                "formal_contact_series_ok": tc_series_ok,
                "g2c_bare_formal_ok": g2c_bare_ok,
                "bochner_err": bochner_err,
            },
            1e-11,
            u_star_ok and tc_series_ok and g2c_bare_ok and bochner_err <= 1e-11,
        )
    )

    radial_figure_data = {
        "n2_spectral_bounds_at_z_1_4_1_4": n2_bounds_rows,
        "z_grid": z_grid,
        "curves_per_NF": radial_actions_by_model,
        "parameters": {"N_F": N_F, "g2": -1.0, "g4": 1.0, "m2": 1.0, "H": "diag(-1/2, 1/2)"},
    }
    return scalar_ratios_table, radial_figure_data


# ---------------------------------------------------------------------------
# Module 2: Proposition 4.2 - Exact O(d_V^3 N^3) Quartic Trace Factorization
# ---------------------------------------------------------------------------

def fast_block_contraction_gq(
    Gs: list[list[list[GQ]]],
    Hs: list[list[list[GQ]]],
    etas: list[int],
) -> tuple[GQ, GQ, int, list[int]]:
    """O(d_V^3 N^3) block-contraction evaluator for T_2, T_4 (for fixed small d_V <= 4).

    Never allocates any d_V*N^2 x d_V*N^2 operator.
    """
    dV = len(Gs[0])
    N = len(Hs[0])
    dN = dV * N
    A = gq_mat_zeros(dN, dN)
    B = gq_mat_zeros(dN, dN)
    for G, H, eta in zip(Gs, Hs, etas):
        HT = gq_mat_transpose(H)
        A = gq_mat_add(A, gq_kron(G, H))
        B = gq_mat_add(B, gq_kron(G, gq_mat_scale(GQ(eta, 0), HT)))

    A2 = gq_mat_mul(A, A)
    A3 = gq_mat_mul(A2, A)
    A4 = gq_mat_mul(A2, A2)
    B2 = gq_mat_mul(B, B)
    B3 = gq_mat_mul(B2, B)
    B4 = gq_mat_mul(B2, B2)

    def partial_tr_N(M: list[list[GQ]]) -> list[list[GQ]]:
        out = gq_mat_zeros(dV, dV)
        for i in range(dV):
            for j in range(dV):
                acc = GQ0
                for a in range(N):
                    acc = acc + M[i * N + a][j * N + a]
                out[i][j] = acc
        return out

    tA = partial_tr_N(A)
    tA2 = partial_tr_N(A2)
    tA3 = partial_tr_N(A3)
    tB = partial_tr_N(B)
    tB2 = partial_tr_N(B2)
    tB3 = partial_tr_N(B3)

    GQ_N = GQ(N, 0)
    T2 = (
        GQ_N * gq_mat_trace(A2)
        + GQ(2, 0) * gq_mat_trace(gq_mat_mul(tA, tB))
        + GQ_N * gq_mat_trace(B2)
    )

    # Extract d_V x d_V spin blocks of size N x N for alternating trace Tr(A B A B)
    A_blk = [
        [[[A[i * N + r][j * N + c] for c in range(N)] for r in range(N)] for j in range(dV)]
        for i in range(dV)
    ]
    B_blk = [
        [[[B[i * N + r][j * N + c] for c in range(N)] for r in range(N)] for j in range(dV)]
        for i in range(dV)
    ]

    # Pair-trace arrays of shape (d_V^2, d_V^2)
    d2 = dV * dV
    P_pair = gq_mat_zeros(d2, d2)
    Q_pair = gq_mat_zeros(d2, d2)
    for i in range(dV):
        for j in range(dV):
            row_idx = i * dV + j
            Aij = A_blk[i][j]
            Bij = B_blk[i][j]
            for k in range(dV):
                for l in range(dV):
                    col_idx = k * dV + l
                    # tr_N(A_{ij} A_{kl})
                    acc_p = GQ0
                    Akl = A_blk[k][l]
                    for r in range(N):
                        for c in range(N):
                            acc_p = acc_p + Aij[r][c] * Akl[c][r]
                    P_pair[row_idx][col_idx] = acc_p
                    # tr_N(B_{ij} B_{kl})
                    acc_q = GQ0
                    Bkl = B_blk[k][l]
                    for r in range(N):
                        for c in range(N):
                            acc_q = acc_q + Bij[r][c] * Bkl[c][r]
                    Q_pair[row_idx][col_idx] = acc_q

    # sum_{i,j,k,l} tr_N(A_{ij} A_{kl}) * tr_N(B_{jk} B_{li})
    alt_term = GQ0
    for i in range(dV):
        for j in range(dV):
            for k in range(dV):
                for l in range(dV):
                    alt_term = alt_term + P_pair[i * dV + j][k * dV + l] * Q_pair[j * dV + k][l * dV + i]

    T4 = (
        GQ_N * gq_mat_trace(A4)
        + GQ(4, 0) * gq_mat_trace(gq_mat_mul(tA3, tB))
        + GQ(4, 0) * gq_mat_trace(gq_mat_mul(tA2, tB2))
        + GQ(4, 0) * gq_mat_trace(gq_mat_mul(tA, tB3))
        + GQ(2, 0) * alt_term
        + GQ_N * gq_mat_trace(B4)
    )
    return T2, T4, dN, [d2, d2]


def ordered_subset_trace_gq(
    Gs: list[list[list[GQ]]],
    Hs: list[list[list[GQ]]],
    etas: list[int],
    order: int,
) -> GQ:
    """Exact Proposition 4.2 ordered-subset sum for T_j (j = 2 or 4)."""
    m = len(Gs)
    N = len(Hs[0])
    In = gq_mat_eye(N)
    total = GQ0
    for word in product(range(m), repeat=order):
        G_prod = Gs[word[0]]
        for idx in word[1:]:
            G_prod = gq_mat_mul(G_prod, Gs[idx])
        trG = gq_mat_trace(G_prod)
        if trG.re == 0 and trG.im == 0:
            continue
        sub_sum = GQ0
        for mask in range(1 << order):
            HL = In
            HR = In
            eta_prod = 1
            for pos in range(order):
                if (mask >> pos) & 1:
                    HL = gq_mat_mul(HL, Hs[word[pos]])
                else:
                    eta_prod *= etas[word[pos]]
                    # Reverse order for right multiplication: R_A R_B = R_{B A}
                    HR = gq_mat_mul(Hs[word[pos]], HR)
            sub_sum = sub_sum + GQ(eta_prod, 0) * gq_mat_trace(HL) * gq_mat_trace(HR)
        total = total + trG * sub_sum
    return total


def direct_kronecker_trace_gq(
    Gs: list[list[list[GQ]]],
    Hs: list[list[list[GQ]]],
    etas: list[int],
) -> tuple[GQ, GQ]:
    """Reference brute-force d_V*N^2 Kronecker construction (kept outside fast evaluator)."""
    dV = len(Gs[0])
    N = len(Hs[0])
    In = gq_mat_eye(N)
    dim = dV * N * N
    D = gq_mat_zeros(dim, dim)
    for G, H, eta in zip(Gs, Hs, etas):
        L_H = gq_kron(H, In)
        R_H = gq_kron(In, gq_mat_transpose(H))
        D = gq_mat_add(D, gq_kron(G, gq_mat_add(L_H, gq_mat_scale(GQ(eta, 0), R_H))))
    D2 = gq_mat_mul(D, D)
    D4 = gq_mat_mul(D2, D2)
    return gq_mat_trace(D2), gq_mat_trace(D4)


def verify_proposition_42(checks: list[dict[str, object]]) -> list[dict[str, object]]:
    P = pauli_gq()
    # Non-commuting Hermitian matrices over Gaussian integers, including nonzero trace
    H1 = gq_mat_add(P["I"], P["Z"])  # I + sigma_3 (trace = 2)
    H2 = P["Y"]                       # sigma_2 ([H1, H2] = -2i sigma_1 != 0)
    H3 = gq_mat_add(gq_mat_scale(GQ(2, 0), P["I"]), P["X"])  # 2I + sigma_1

    cases = [
        ("dV2_N2_signs_pp", [P["X"], P["Y"]], [H1, H2], [+1, +1]),
        ("dV2_N2_signs_pm", [P["X"], P["Y"]], [H1, H2], [+1, -1]),
        ("dV2_N2_signs_mp", [P["X"], P["Y"]], [H1, H2], [-1, +1]),
        (
            "dV4_N2_two_pauli_mixed",
            [gq_kron(P["X"], P["X"]), gq_kron(P["X"], P["Y"]), gq_kron(P["Y"], P["Z"])],
            [H1, H2, H3],
            [+1, -1, -1],
        ),
    ]

    table_rows: list[dict[str, object]] = []
    for name, Gs, Hs, etas in cases:
        dV = len(Gs[0])
        N = len(Hs[0])
        t2_fast, t4_fast, active_dim, pair_shape = fast_block_contraction_gq(Gs, Hs, etas)
        t2_sub = ordered_subset_trace_gq(Gs, Hs, etas, 2)
        t4_sub = ordered_subset_trace_gq(Gs, Hs, etas, 4)
        t2_dir, t4_dir = direct_kronecker_trace_gq(Gs, Hs, etas)

        ok_case = (
            t2_fast == t2_sub == t2_dir
            and t4_fast == t4_sub == t4_dir
            and t2_fast.im == 0
            and t4_fast.im == 0
        )

        checks.append(
            make_check(
                f"prop42_exact_gaussian_int_{name}",
                "exact_gaussian_integer_three_way",
                {"T2": str(t2_dir.re), "T4": str(t4_dir.re)},
                {
                    "T2_fast": str(t2_fast.re),
                    "T2_subset": str(t2_sub.re),
                    "T4_fast": str(t4_fast.re),
                    "T4_subset": str(t4_sub.re),
                    "imag_zero": (t2_fast.im == 0 and t4_fast.im == 0),
                },
                "exact",
                ok_case,
            )
        )
        table_rows.append(
            {
                "case": name,
                "d_V": dV,
                "N": N,
                "signs": etas,
                "T2_exact": str(t2_fast.re),
                "T4_exact": str(t4_fast.re),
                "direct_matrix_dim": dV * N * N,
                "fast_active_dense_dim": active_dim,
                "pair_array_shape": pair_shape,
                "symbolic_op_counts": {
                    "adjacent_terms": "O((d_V N)^3)",
                    "alternating_pair_traces": "O(d_V^4 N^2) <= 4 d_V^3 N^3 for d_V <= 4",
                },
                "exact_match": ok_case,
            }
        )

    return table_rows


# ---------------------------------------------------------------------------
# Module 3-6: Theorem 5.1 - Positive R=1, Periodic Trap, R=2, Sextic, Exp, Lapse
# ---------------------------------------------------------------------------

def build_K_centered_gq(T: int) -> list[list[GQ]]:
    """Centered nearest-neighbor K_{t,t+1} = i/2, K_{t,t-1} = -i/2 (added mod T)."""
    K = gq_mat_zeros(T, T)
    half_i = GQ(0, Fraction(1, 2))
    for t in range(T):
        K[t][(t + 1) % T] = K[t][(t + 1) % T] + half_i
        K[t][(t - 1) % T] = K[t][(t - 1) % T] - half_i
    return K


def build_K_np(T: int, kind: str) -> np.ndarray:
    K = np.zeros((T, T), dtype=np.complex128)
    for t in range(T):
        if kind == "R1":
            K[t, (t + 1) % T] += 0.5j
            K[t, (t - 1) % T] -= 0.5j
        elif kind == "R2":
            K[t, (t + 1) % T] += (2.0 / 3.0) * 1j
            K[t, (t - 1) % T] -= (2.0 / 3.0) * 1j
            K[t, (t + 2) % T] -= (1.0 / 12.0) * 1j
            K[t, (t - 2) % T] += (1.0 / 12.0) * 1j
        else:
            raise ValueError(kind)
    return K


def compute_crossing_matrix_q(T: int, weights: dict[int, Fraction]) -> list[list[Fraction]]:
    """Exact rational L x L crossing matrix C_{ij} = |K_{i-1, -j}|^2 for 1 <= i, j <= L=T/2."""
    L = T // 2
    C = [[Fraction(0) for _ in range(L)] for _ in range(L)]
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            d_raw = (i + j - 1) % T
            dist = min(d_raw, T - d_raw)
            C[i - 1][j - 1] = weights.get(dist, Fraction(0))
    return C


def rational_charpoly_4x4(A: list[list[Fraction]]) -> list[Fraction]:
    """Exact monic characteristic polynomial coeffs [1, -e1, e2, -e3, e4] of 4x4 Q-matrix."""
    M = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in A])
    lam = sp.Symbol("lambda")
    poly = sp.Poly(M.charpoly(lam).as_expr(), lam)
    coeffs = [Fraction(int(c.p), int(c.q)) for c in poly.all_coeffs()]
    return coeffs


def exact_exp_newton_interval(char_coeffs: list[Fraction], degree: int = 64) -> dict[str, object]:
    """Exact rational Newton-sum interval for E = 2 * tr(exp(-A)) given 0 <= A <= 9 I."""
    # char_coeffs = [1, -e1, e2, -e3, e4]
    e1 = -char_coeffs[1]
    e2 = char_coeffs[2]
    e3 = -char_coeffs[3]
    e4 = char_coeffs[4]
    s: list[Fraction] = [Fraction(4), e1]
    s.append(e1 * s[1] - 2 * e2)
    s.append(e1 * s[2] - e2 * s[1] + 3 * e3)
    for n in range(4, degree + 1):
        s.append(e1 * s[n - 1] - e2 * s[n - 2] + e3 * s[n - 3] - e4 * s[n - 4])

    # Alternating Taylor sum S_N = 2 * sum_{n=0}^degree (-1)^n s_n / n!
    acc = Fraction(0)
    fact = 1
    for n in range(degree + 1):
        if n > 0:
            fact *= n
        term = s[n] / fact
        acc = acc + term if (n % 2 == 0) else acc - term
    S_trunc = 2 * acc

    # Remainder bound: 2 * 4 * 9^(degree+1) / (degree+1)!
    rem = Fraction(8 * (9 ** (degree + 1)), math.factorial(degree + 1))
    lo = S_trunc - rem
    hi = S_trunc + rem
    return {
        "sixth_trace_2s3": int(2 * s[3]),
        "S_trunc_float": float(S_trunc),
        "remainder_float": float(rem),
        "lo": lo,
        "hi": hi,
    }


def verify_theorem_51(checks: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    P = pauli_gq()
    reflection_table: list[dict[str, object]] = []

    # --- 5.1(a): Exact T=4 R=1 quartic transfer identity, Gram PSD, and T=2 centered K=0 ---
    g2_q = Fraction(-6, 5)
    g4_q = Fraction(1, 2)
    K4_gq = build_K_centered_gq(4)

    def quartic_direct_T4_gq(x_vec: list[Fraction]) -> Fraction:
        B = gq_mat_zeros(4, 4)
        for t, xv in enumerate(x_vec):
            B[t][t] = GQ(xv, 0)
        D = gq_mat_add(gq_kron(P["X"], K4_gq), gq_kron(P["Y"], B))
        D2 = gq_mat_mul(D, D)
        D4 = gq_mat_mul(D2, D2)
        tr2 = gq_mat_trace(D2)
        tr4 = gq_mat_trace(D4)
        _check(tr2.im == 0 and tr4.im == 0)
        return g2_q * tr2.re + g4_q * tr4.re

    def quartic_transfer_T4_q(x_vec: list[Fraction]) -> Fraction:
        tot = Fraction(0)
        for t in range(4):
            xt = x_vec[t]
            xn = x_vec[(t + 1) % 4]
            v_loc = (2 * g2_q + 2 * g4_q) * (xt**2) + 2 * g4_q * (xt**4)
            tot += v_loc + g4_q * ((xn - xt) ** 2)
        return tot

    x_test = [Fraction(0), Fraction(1), Fraction(-1), Fraction(2)]
    x_zero = [Fraction(0)] * 4
    diff_direct = quartic_direct_T4_gq(x_test) - quartic_direct_T4_gq(x_zero)
    diff_transfer = quartic_transfer_T4_q(x_test) - quartic_transfer_T4_q(x_zero)
    t4_id_ok = diff_direct == diff_transfer
    checks.append(
        make_check(
            "thm51_T4_R1_quartic_transfer_identity",
            "exact_rational_difference",
            str(diff_transfer),
            str(diff_direct),
            "exact",
            t4_id_ok,
        )
    )

    # Transfer Gram matrix on {-2, -1, 0, 1, 2}
    xs_5 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    g2_f, g4_f = float(g2_q), float(g4_q)
    V_5 = (2.0 * g2_f + 2.0 * g4_f) * (xs_5**2) + 2.0 * g4_f * (xs_5**4)
    T_gram_5 = np.exp(-0.5 * V_5[:, None] - 0.5 * V_5[None, :] - g4_f * ((xs_5[:, None] - xs_5[None, :]) ** 2))
    sym_T5 = float(np.max(np.abs(T_gram_5 - T_gram_5.T)))
    min_eig_T5 = float(np.min(np.linalg.eigvalsh(0.5 * (T_gram_5 + T_gram_5.T))))
    checks.append(
        make_check(
            "thm51_R1_transfer_gram_psd",
            "eigvalsh_on_5pt_grid",
            ">= -1e-13",
            min_eig_T5,
            1e-13,
            min_eig_T5 >= -1e-13 and sym_T5 <= 1e-15,
        )
    )

    # Centered T=2 stencil check: K == 0 identically
    K2_gq = build_K_centered_gq(2)
    K2_zero_ok = all(K2_gq[i][j] == GQ0 for i in range(2) for j in range(2))
    checks.append(
        make_check(
            "thm51_T2_centered_stencil_zero",
            "exact_gaussian_rational",
            True,
            K2_zero_ok,
            "exact",
            K2_zero_ok,
        )
    )

    reflection_table.append(
        {
            "regime": "R=1 quartic (T=4, g2=-6/5, g4=1/2)",
            "os_status": "positive",
            "exact_witness": f"S(X)-S(0)={diff_direct}; 5pt transfer min_eig={min_eig_T5:.6e}",
            "quadrature_min_eig": None,
        }
    )

    # --- 5.1(b): Periodic trap counterexample (R=3, T=8 -> C > 0) and T=10 (T >= 3R -> minor < 0) ---
    w_r3 = {1: Fraction(4, 1), 2: Fraction(1, 10), 3: Fraction(1, 1)}
    C_T8_R3 = compute_crossing_matrix_q(8, w_r3)
    piv_T8, min_T8 = rational_ldlt_pivots(C_T8_R3)
    C_T8_np = np.array([[float(x) for x in row] for row in C_T8_R3], dtype=np.float64)
    min_eig_T8_R3 = float(np.min(np.linalg.eigvalsh(C_T8_np)))
    weyl_lower_T8 = 0.5 * (5.0 - math.sqrt(13.0)) - 0.1
    t8_pd_ok = all(p > 0 for p in piv_T8) and all(m > 0 for m in min_T8) and (min_eig_T8_R3 >= weyl_lower_T8 - 1e-15)
    checks.append(
        make_check(
            "thm51_T8_R3_periodic_counterexample_C_pd",
            "exact_rational_LDLT_pivots_and_eigvalsh",
            "all_pivots_positive",
            {
                "pivots": [str(p) for p in piv_T8],
                "leading_minors": [str(m) for m in min_T8],
                "min_eig": min_eig_T8_R3,
                "weyl_lower_bound": weyl_lower_T8,
            },
            "exact",
            t8_pd_ok,
        )
    )

    C_T10_R3 = compute_crossing_matrix_q(10, w_r3)
    minor_13_T10 = C_T10_R3[0][0] * C_T10_R3[2][2] - C_T10_R3[0][2] * C_T10_R3[2][0]
    checks.append(
        make_check(
            "thm51_T10_R3_sufficient_bound_minor",
            "exact_rational_2x2_minor",
            "-1",
            str(minor_13_T10),
            "exact",
            minor_13_T10 == Fraction(-1, 1),
        )
    )
    reflection_table.append(
        {
            "regime": "R=3 quartic periodic trap (T=8 vs T=10)",
            "os_status": "positive at T=8; fails at T=10 (T>=3R)",
            "exact_witness": (
                f"T=8 pivots={[str(p) for p in piv_T8]}, min_eig={min_eig_T8_R3:.10f}; "
                f"T=10 minor(1,3)={minor_13_T10}"
            ),
            "quadrature_min_eig": None,
        }
    )

    # --- 5.1(b): 6D R=2, T=6 range test (exact minor -1/144^2 & 3^6 deterministic GH Gram) ---
    w_r2 = {1: Fraction(4, 9), 2: Fraction(1, 144)}
    C_T6_R2 = compute_crossing_matrix_q(6, w_r2)
    minor_12_T6 = C_T6_R2[0][0] * C_T6_R2[1][1] - C_T6_R2[0][1] * C_T6_R2[1][0]
    expected_minor_r2 = Fraction(-1, 144 * 144)
    v_neg = [Fraction(1, 64), Fraction(-1, 1), Fraction(0, 1)]
    vCv = sum(v_neg[i] * C_T6_R2[i][j] * v_neg[j] for i in range(3) for j in range(3))
    checks.append(
        make_check(
            "thm51_T6_R2_analytic_minor_and_direction",
            "exact_rational",
            {"minor_12": str(expected_minor_r2), "vCv": "-1/9216"},
            {"minor_12": str(minor_12_T6), "vCv": str(vCv)},
            "exact",
            minor_12_T6 == expected_minor_r2 and vCv == Fraction(-1, 9216),
        )
    )

    # 3-node physicists' Gauss-Hermite on T=6: mu_pos = (3*64^2/2, 3/2, 3/2)
    gh_u, gh_w = hermgauss(3)
    mu_pos = np.array([3.0 * (64.0**2) / 2.0, 1.5, 1.5], dtype=np.float64)
    nodes_site = [gh_u / math.sqrt(mu) for mu in mu_pos]  # {0, +/- 1/64}, {0, +/- 1}, {0, +/- 1}

    # Build 27 half-configurations u = (u0, u1, u2) and half weights w_u
    half_u = np.array(list(product(nodes_site[0], nodes_site[1], nodes_site[2])), dtype=np.float64)  # (27, 3)
    half_w = np.array([a * b * c for a, b, c in product(gh_w, gh_w, gh_w)], dtype=np.float64)        # (27,)

    # Full 729 configs (u, reverse(v)) = (u0, u1, u2, v2, v1, v0)
    K6_R2 = build_K_np(6, "R2")
    K6_2_diag = float(np.real(K6_R2 @ K6_R2)[0, 0])
    K6_abs2 = np.abs(K6_R2) ** 2
    g2_r2, g4_r2 = -0.8, 0.35

    # Cross-check vectorized quartic action vs direct 12x12 matrix trace on one nontrivial point
    s1_np = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2_np = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    b_chk6 = np.array([1.0 / 64.0, -1.0, 0.0, 1.0, -1.0, 1.0 / 64.0], dtype=np.float64)
    D12 = np.kron(s1_np, K6_R2) + np.kron(s2_np, np.diag(b_chk6.astype(np.complex128)))
    D12_0 = np.kron(s1_np, K6_R2)
    D12_2 = D12 @ D12
    D12_02 = D12_0 @ D12_0
    s_direct_6 = float(np.real(np.trace(g2_r2 * (D12_2 - D12_02) + g4_r2 * (D12_2 @ D12_2 - D12_02 @ D12_02))))
    s_vec_6 = float(
        (2.0 * g2_r2 + 4.0 * g4_r2 * K6_2_diag) * np.sum(b_chk6**2)
        + 2.0 * g4_r2 * np.sum(b_chk6**4)
        + 2.0 * g4_r2 * np.sum(K6_abs2 * ((b_chk6[:, None] - b_chk6[None, :]) ** 2))
    )
    err_t6_formula = abs(s_direct_6 - s_vec_6)

    # Evaluate 27x27 matrix S(u, theta v)
    n_h6 = half_u.shape[0]
    B_pair6 = np.empty((n_h6, n_h6, 6), dtype=np.float64)
    B_pair6[:, :, :3] = half_u[:, None, :]
    B_pair6[:, :, 3:] = half_u[None, :, ::-1]
    B_flat6 = B_pair6.reshape(-1, 6)
    # Pairwise sum over distinct (t, s) without large temporary tensor
    hop_term6 = np.zeros(B_flat6.shape[0], dtype=np.float64)
    for t in range(6):
        for s in range(t + 1, 6):
            w_ts = K6_abs2[t, s]
            if w_ts > 0.0:
                hop_term6 += 2.0 * w_ts * ((B_flat6[:, t] - B_flat6[:, s]) ** 2)
    S_flat6 = (
        (2.0 * g2_r2 + 4.0 * g4_r2 * K6_2_diag) * np.sum(B_flat6**2, axis=1)
        + 2.0 * g4_r2 * np.sum(B_flat6**4, axis=1)
        + 2.0 * g4_r2 * hop_term6
    )
    S_mat6 = S_flat6.reshape(n_h6, n_h6)
    S_mat6 = S_mat6 - float(np.min(S_mat6))
    G_T6_R2 = np.outer(half_w, half_w) * np.exp(-S_mat6)
    G_T6_R2 /= float(np.sum(G_T6_R2))
    sym_T6 = float(np.max(np.abs(G_T6_R2 - G_T6_R2.T)))
    min_eig_T6_R2 = float(np.min(np.linalg.eigvalsh(0.5 * (G_T6_R2 + G_T6_R2.T))))
    target_T6_R2 = -8.8741861e-7
    checks.append(
        make_check(
            "thm51_T6_R2_3pow6_quadrature_os_min",
            "deterministic_3pow6_GH_gram",
            target_T6_R2,
            min_eig_T6_R2,
            2e-10,
            abs(min_eig_T6_R2 - target_T6_R2) <= 2e-10 and sym_T6 <= 1e-13 and err_t6_formula <= 1e-13,
        )
    )
    reflection_table.append(
        {
            "regime": "R=2 quartic (T=6, g2=-0.8, g4=0.35)",
            "os_status": "fails",
            "exact_witness": f"minor(1,2)={minor_12_T6}; v^T C v={vCv}",
            "quadrature_min_eig": min_eig_T6_R2,
        }
    )

    # --- 5.1(c.i) & (c.ii): Exact T=4 sextic & +/- exponential rational certificates ---
    # For K_{t,t+1} = i/2, M = K/i + B is real; A = (K + iB)^dag (K + iB) = M^T M is real symmetric Q-matrix!
    K_over_i = [
        [Fraction(0), Fraction(1, 2), Fraction(0), Fraction(-1, 2)],
        [Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(-1, 2), Fraction(0), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(0)],
    ]

    def build_A_T4_q(x_val: int, y_val: int) -> list[list[Fraction]]:
        diag_b = [Fraction(0), Fraction(x_val), Fraction(y_val), Fraction(0)]
        M = [[K_over_i[r][c] + (diag_b[r] if r == c else Fraction(0)) for c in range(4)] for r in range(4)]
        A = [[sum(M[k][i] * M[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        return A

    # Cross-check 8x8 Tr(D^6) = 2 tr(A^3) and Tr(exp(-D^2)) = 2 tr(exp(-A)) on (2, -2)
    K4_np = build_K_np(4, "R1")
    B_chk4 = np.diag([0.0, 2.0, -2.0, 0.0]).astype(np.complex128)
    D8_chk = np.kron(s1_np, K4_np) + np.kron(s2_np, B_chk4)
    D8_2 = D8_chk @ D8_chk
    tr6_8x8 = float(np.real(np.trace(D8_2 @ D8_2 @ D8_2)))
    trexp_8x8 = float(np.real(np.trace(expm(-D8_2))))
    A_chk_np = (K4_np + 1j * B_chk4).conj().T @ (K4_np + 1j * B_chk4)
    ev_chk4 = np.linalg.eigvalsh(A_chk_np)
    err_block_iso = max(
        abs(tr6_8x8 - 2.0 * float(np.sum(ev_chk4**3))) / max(1.0, abs(tr6_8x8)),
        abs(trexp_8x8 - 2.0 * float(np.sum(np.exp(-ev_chk4)))) / max(1.0, abs(trexp_8x8)),
    )

    cfgs = [(0, 0), (0, 2), (2, 2), (2, -2)]
    expected_charpolys = {
        (0, 0): [Fraction(1), Fraction(-2), Fraction(1), Fraction(0), Fraction(0)],
        (0, 2): [Fraction(1), Fraction(-6), Fraction(5), Fraction(-1), Fraction(0)],
        (2, 2): [Fraction(1), Fraction(-10), Fraction(27), Fraction(-10), Fraction(1)],
        (2, -2): [Fraction(1), Fraction(-10), Fraction(23), Fraction(-10), Fraction(1)],
    }
    expected_tr6 = {(0, 0): 4, (0, 2): 258, (2, 2): 440, (2, -2): 680}
    expected_E_boxes = {
        (0, 0): (Fraction(54715, 10000), Fraction(54716, 10000)),
        (0, 2): (Fraction(45340, 10000), Fraction(45341, 10000)),
        (2, 2): (Fraction(32797, 10000), Fraction(32798, 10000)),
        (2, -2): (Fraction(32415, 10000), Fraction(32416, 10000)),
    }

    exp_certs: dict[tuple[int, int], dict[str, object]] = {}
    charpoly_all_ok = True
    tr6_all_ok = True
    norm_bound_9I_ok = True
    boxes_all_ok = True

    for xy in cfgs:
        A_q = build_A_T4_q(xy[0], xy[1])
        cp = rational_charpoly_4x4(A_q)
        if cp != expected_charpolys[xy]:
            charpoly_all_ok = False
        # Verify 9I - A > 0 via exact rational LDL^T (certifies 0 <= A < 9I since A = M^T M >= 0)
        M_9mA = [[(Fraction(9) if i == j else Fraction(0)) - A_q[i][j] for j in range(4)] for i in range(4)]
        piv_9, _ = rational_ldlt_pivots(M_9mA)
        if not all(p > 0 for p in piv_9):
            norm_bound_9I_ok = False
        cert = exact_exp_newton_interval(cp, degree=64)
        if cert["sixth_trace_2s3"] != expected_tr6[xy]:
            tr6_all_ok = False
        lo_box, hi_box = expected_E_boxes[xy]
        if not (cert["lo"] > lo_box and cert["hi"] < hi_box):
            boxes_all_ok = False
        exp_certs[xy] = cert

    # Also verify B -> -B symmetry on (0, -2) and (-2, -2) for the 3-point sextic matrix
    cp_0m2 = rational_charpoly_4x4(build_A_T4_q(0, -2))
    cp_m2m2 = rational_charpoly_4x4(build_A_T4_q(-2, -2))
    sym_neg_ok = (cp_0m2 == expected_charpolys[(0, 2)]) and (cp_m2m2 == expected_charpolys[(2, 2)])

    # Exact rational certificate for sextic 3-point determinant at g6 = 1/1000:
    # a = exp(-36/1000), b = exp(-240/1000), det = (1-b)(1 + b - 2*a^2).
    # Using exact alternating Taylor bounds for exp(-x), x > 0:
    #   exp(-x) < 1 - x + x^2/2   and   exp(-x) > 1 - x + x^2/2 - x^3/6.
    x_b = Fraction(240, 1000)
    x_2a = Fraction(72, 1000)
    b_upper = Fraction(1) - x_b + (x_b**2) / 2
    a2_lower = Fraction(1) - x_2a + (x_2a**2) / 2 - (x_2a**3) / 6
    sextic_factor_upper = Fraction(1) + b_upper - 2 * a2_lower  # strictly < 0!
    b_exact_f = math.exp(-0.24)
    a_exact_f = math.exp(-0.036)
    sextic_det_float = (1.0 - b_exact_f) * (1.0 + b_exact_f - 2.0 * (a_exact_f**2))
    sextic_cert_ok = (b_upper < 1) and (sextic_factor_upper < 0) and (sextic_det_float < 0.0) and sym_neg_ok

    # Exact rational outward-interval certificates for BOTH exponential signs (all f0 > 0)
    # +f0: 2*E_{22} - 2*E_{2,-2} > 0
    pos_exp_diff_lo = 2 * exp_certs[(2, 2)]["lo"] - 2 * exp_certs[(2, -2)]["hi"]
    # -f0: E_{00} + E_{22} - 2*E_{02} < 0
    neg_exp_diff_hi = exp_certs[(0, 0)]["hi"] + exp_certs[(2, 2)]["hi"] - 2 * exp_certs[(0, 2)]["lo"]
    exp_both_signs_ok = (
        charpoly_all_ok
        and norm_bound_9I_ok
        and boxes_all_ok
        and (pos_exp_diff_lo > 0)
        and (neg_exp_diff_hi < 0)
        and (err_block_iso <= 1e-13)
    )

    checks.append(
        make_check(
            "thm51_T4_sextic_rational_certificate",
            "exact_rational_traces_and_taylor_bound",
            {"sixth_traces": [4, 258, 440, 680], "factor_upper_lt_0": True},
            {
                "sixth_traces": [exp_certs[xy]["sixth_trace_2s3"] for xy in cfgs],
                "factor_upper_exact": str(sextic_factor_upper),
                "det_float": sextic_det_float,
            },
            "exact",
            tr6_all_ok and sextic_cert_ok,
        )
    )
    checks.append(
        make_check(
            "thm51_T4_exponential_both_signs_rational_certificate",
            "exact_newton_sums_deg64_plus_remainder",
            {
                "charpolys_match": True,
                "A_lt_9I_exact": True,
                "boxes_certified": True,
                "pos_f0_gap_lo_gt_0": True,
                "neg_f0_gap_hi_lt_0": True,
            },
            {
                "charpolys_match": charpoly_all_ok,
                "A_lt_9I_exact": norm_bound_9I_ok,
                "boxes_certified": boxes_all_ok,
                "E_values": {f"{xy[0]}_{xy[1]}": exp_certs[xy]["S_trunc_float"] for xy in cfgs},
                "pos_f0_gap_lo_float": float(pos_exp_diff_lo),
                "neg_f0_gap_hi_float": float(neg_exp_diff_hi),
                "remainder_bound": exp_certs[(0, 0)]["remainder_float"],
                "block_isospectral_err": err_block_iso,
            },
            "exact",
            exp_both_signs_ok,
        )
    )

    # --- 5.1(c.i): General higher powers k=3,4,5 exact quadratic range check ---
    # Verify [z^2] Tr((sigma_1 (x) K + z sigma_2 (x) B)^(2k)):
    # d^2 / (db_0 db_d) Tr(D^{2k})|_{b=0} = 4*k*(-1)^d * 4^{-d} for d = k-1, and 0 for d = k!
    higher_k_rows = []
    higher_k_ok = True
    for k_pow, T_ring in ((3, 8), (4, 12), (5, 14)):
        d_range = k_pow - 1
        K_ring = build_K_centered_gq(T_ring)
        # Precompute K^ell for ell = 0..2k-2
        K_pows: list[list[list[GQ]]] = [gq_mat_eye(T_ring)]
        for _ in range(2 * k_pow - 2):
            K_pows.append(gq_mat_mul(K_pows[-1], K_ring))

        # Mixed second derivative d^2/(db_0 db_j) Tr(D^{2k})|_{b=0}
        # = 2 * k * sum_{ell=0}^{2k-2} 2*(-1)^ell * (K^ell)_{0,j} * (K^{2k-2-ell})_{j,0}
        def mixed_deriv_0j(j_idx: int) -> Fraction:
            acc = GQ0
            for ell in range(2 * k_pow - 1):
                sign_ell = 1 if (ell % 2 == 0) else -1
                term = GQ(sign_ell, 0) * K_pows[ell][0][j_idx] * K_pows[2 * k_pow - 2 - ell][j_idx][0]
                acc = acc + term
            _check(acc.im == 0)
            return Fraction(4 * k_pow, 1) * acc.re

        c_d = mixed_deriv_0j(d_range)
        c_dp1 = mixed_deriv_0j(d_range + 1)
        expected_cd = Fraction(4 * k_pow * ((-1) ** d_range), 4**d_range)
        # Crossing Hessian minor on {1, d_range}: sites 0, d-1 vs reflected -1, -d
        # dist(0, -1)=1, dist(0, -d)=d, dist(d-1, -1)=d, dist(d-1, -d)=2d-1 > d -> entry = 0!
        h_11 = mixed_deriv_0j(1)
        h_1d = c_d
        h_dd = mixed_deriv_0j(2 * d_range - 1)  # distance 2d-1 >= d+1 -> 0
        minor_hd = h_11 * h_dd - h_1d * h_1d
        ok_k = (c_d == expected_cd) and (c_dp1 == 0) and (h_dd == 0) and (minor_hd < 0)
        if not ok_k:
            higher_k_ok = False
        higher_k_rows.append(
            {
                "k": k_pow,
                "T": T_ring,
                "range_d": d_range,
                "coeff_d": str(c_d),
                "coeff_d_plus_1": str(c_dp1),
                "crossing_minor_1_d": str(minor_hd),
            }
        )

    # Independent direct 16x16 SymPy cross-check of d^2/(db_0 db_2) Tr(D^6)|_{b=0} = 3/4 on T=8
    b0_s, b2_s = sp.symbols("b0 b2")
    K8_sp = sp.zeros(8, 8)
    for t_i in range(8):
        K8_sp[t_i, (t_i + 1) % 8] += sp.I / 2
        K8_sp[t_i, (t_i - 1) % 8] -= sp.I / 2
    B8_sp = sp.diag(b0_s, 0, b2_s, 0, 0, 0, 0, 0)
    # Using isospectral chiral block A = (K + i B)^dag (K + i B): Tr(D^6) = 2 tr(A^3)
    M8_sp = K8_sp / sp.I + B8_sp
    A8_sp = M8_sp.T * M8_sp
    # Truncate polynomial terms beyond b0^1 * b2^1 when computing tr(A^3)
    def trunc_b0b2(mat: sp.Matrix) -> sp.Matrix:
        return mat.applyfunc(
            lambda e: sp.Poly(sp.expand(e), b0_s, b2_s).trunc(0)
            if False
            else sp.Add(
                *[
                    c * (b0_s**p0) * (b2_s**p2)
                    for (p0, p2), c in sp.Poly(sp.expand(e), b0_s, b2_s).terms()
                    if p0 <= 1 and p2 <= 1
                ]
            )
        )

    A8_2_tr = trunc_b0b2(A8_sp * A8_sp)
    tr6_poly = sp.expand(2 * sp.trace(A8_2_tr * A8_sp))
    direct_d2_b0b2 = sp.diff(tr6_poly, b0_s, b2_s).subs({b0_s: 0, b2_s: 0})
    direct_k3_ok = direct_d2_b0b2 == sp.Rational(3, 4)

    checks.append(
        make_check(
            "thm51_higher_powers_k3_4_5_quadratic_range",
            "exact_rational_ring_expansion_and_direct_T8_sympy",
            {"analytic_range_and_minor": True, "direct_T8_k3_mixed_deriv": "3/4"},
            {"rows": higher_k_rows, "direct_T8_k3_mixed_deriv": str(direct_d2_b0b2)},
            "exact",
            higher_k_ok and direct_k3_ok,
        )
    )

    # --- 5.1(c.i)-(c.ii): 4D 3^4 deterministic Gauss-Hermite OS Gram matrices at T=4 ---
    # 3-node physicists' GH with mu = 3/8 -> nodes are {-2, 0, +2}
    mu_t4 = 3.0 / 8.0
    nodes_t4 = gh_u / math.sqrt(mu_t4)
    half_u4 = np.array(list(product(nodes_t4, nodes_t4)), dtype=np.float64)     # (9, 2)
    half_w4 = np.array([a * b for a, b in product(gh_w, gh_w)], dtype=np.float64)  # (9,)
    n_h4 = half_u4.shape[0]

    # Precompute eigenvalues of A = (K + iB)^dag (K + iB) for all 81 (u, reverse(v)) pairs
    eigs_A4 = np.empty((n_h4, n_h4, 4), dtype=np.float64)
    for iu in range(n_h4):
        for iv in range(n_h4):
            b_vec = np.array([half_u4[iu, 0], half_u4[iu, 1], half_u4[iv, 1], half_u4[iv, 0]], dtype=np.float64)
            C_mat = K4_np + 1j * np.diag(b_vec.astype(np.complex128))
            A_mat = C_mat.conj().T @ C_mat
            eigs_A4[iu, iv, :] = np.linalg.eigvalsh(0.5 * (A_mat + A_mat.conj().T))

    def eval_t4_gram_min(S_mat: np.ndarray) -> tuple[float, float]:
        S_sh = S_mat - float(np.min(S_mat))
        G = np.outer(half_w4, half_w4) * np.exp(-S_sh)
        G /= float(np.sum(G))
        sym_err = float(np.max(np.abs(G - G.T)))
        min_ev = float(np.min(np.linalg.eigvalsh(0.5 * (G + G.T))))
        return min_ev, sym_err

    # Positive control: R=1 quartic (g2=-6/5, g4=1/2)
    S_q4 = 2.0 * (g2_f * np.sum(eigs_A4, axis=2) + g4_f * np.sum(eigs_A4**2, axis=2))
    min_q4, sym_q4 = eval_t4_gram_min(S_q4)

    # Sextic: g6 = 1/1000
    S_sextic = (1.0 / 1000.0) * 2.0 * np.sum(eigs_A4**3, axis=2)
    min_sextic, sym_sextic = eval_t4_gram_min(S_sextic)
    target_sextic = -8.2244419e-4

    # Positive exponential: +(5/2) Tr exp(-D^2)
    S_exp_pos = 2.5 * 2.0 * np.sum(np.exp(-eigs_A4), axis=2)
    min_exp_pos, sym_exp_pos = eval_t4_gram_min(S_exp_pos)
    target_exp_pos = -1.6298059e-4

    # Negative exponential: -(5/2) Tr exp(-D^2)
    S_exp_neg = -2.5 * 2.0 * np.sum(np.exp(-eigs_A4), axis=2)
    min_exp_neg, sym_exp_neg = eval_t4_gram_min(S_exp_neg)
    target_exp_neg = -1.6490049e-3

    checks.append(
        make_check(
            "thm51_T4_R1_quartic_3pow4_control_psd",
            "deterministic_3pow4_GH_gram",
            ">= -1e-13",
            min_q4,
            1e-13,
            min_q4 >= -1e-13 and sym_q4 <= 1e-13,
        )
    )
    checks.append(
        make_check(
            "thm51_T4_R1_sextic_3pow4_quadrature_os_min",
            "deterministic_3pow4_GH_gram",
            target_sextic,
            min_sextic,
            2e-10,
            abs(min_sextic - target_sextic) <= 2e-10 and sym_sextic <= 1e-13,
        )
    )
    checks.append(
        make_check(
            "thm51_T4_R1_pos_exp_3pow4_quadrature_os_min",
            "deterministic_3pow4_GH_gram",
            target_exp_pos,
            min_exp_pos,
            2e-10,
            abs(min_exp_pos - target_exp_pos) <= 2e-10 and sym_exp_pos <= 1e-13,
        )
    )
    checks.append(
        make_check(
            "thm51_T4_R1_neg_exp_3pow4_quadrature_os_min",
            "deterministic_3pow4_GH_gram",
            target_exp_neg,
            min_exp_neg,
            2e-10,
            abs(min_exp_neg - target_exp_neg) <= 2e-10 and sym_exp_neg <= 1e-13,
        )
    )

    reflection_table.extend(
        [
            {
                "regime": "R=1 sextic (T=4, g6=1/1000)",
                "os_status": "fails",
                "exact_witness": "traces=(4,258,440,680); rational factor upper < 0",
                "quadrature_min_eig": min_sextic,
            },
            {
                "regime": "R=1 +f0 Tr exp(-D^2) (T=4, f0=5/2)",
                "os_status": "fails (all f0 > 0)",
                "exact_witness": f"2(E_22-E_2m2) >= {float(pos_exp_diff_lo):.6f} > 0",
                "quadrature_min_eig": min_exp_pos,
            },
            {
                "regime": "R=1 -f0 Tr exp(-D^2) (T=4, f0=5/2)",
                "os_status": "fails (all f0 > 0)",
                "exact_witness": f"E_00+E_22-2E_02 <= {float(neg_exp_diff_hi):.6f} < 0",
                "quadrature_min_eig": min_exp_neg,
            },
        ]
    )

    # --- 5.1(c.iii): Dynamical temporal link-lapse e_t ---
    T_lap = 6
    kappa_q = Fraction(3, 5)
    d_s = 2
    e_links = [
        Fraction(1, 1),
        Fraction(2, 3),
        Fraction(5, 4),
        Fraction(3, 2),
        Fraction(7, 5),
        Fraction(11, 6),
    ]
    K_lap = gq_mat_zeros(T_lap, T_lap)
    for j in range(T_lap):
        val = GQ(0, kappa_q * e_links[j])
        K_lap[j][(j + 1) % T_lap] = K_lap[j][(j + 1) % T_lap] + val
        K_lap[(j + 1) % T_lap][j] = K_lap[(j + 1) % T_lap][j] - val

    # Direct trace with spatial multiplicity d_s: D = sigma_1 (x) K_lap (x) I_{d_s}
    Id_s = gq_mat_eye(d_s)
    D_lap = gq_kron(P["X"], gq_kron(K_lap, Id_s))
    D_lap2 = gq_mat_mul(D_lap, D_lap)
    D_lap4 = gq_mat_mul(D_lap2, D_lap2)
    tr2_lap = gq_mat_trace(D_lap2)
    tr4_lap = gq_mat_trace(D_lap4)
    walk_tr2 = 4 * d_s * (kappa_q**2) * sum(ej**2 for ej in e_links)
    walk_tr4 = 2 * d_s * (kappa_q**4) * (
        2 * sum(ej**4 for ej in e_links)
        + 4 * sum((e_links[j] ** 2) * (e_links[(j + 1) % T_lap] ** 2) for j in range(T_lap))
    )
    lapse_walk_ok = (tr2_lap.im == 0 and tr4_lap.im == 0 and tr2_lap.re == walk_tr2 and tr4_lap.re == walk_tr4)
    checks.append(
        make_check(
            "thm51_T6_dynamical_lapse_walk_polynomial",
            "exact_rational_trace_vs_walk_poly",
            {"Tr_D2": str(walk_tr2), "Tr_D4": str(walk_tr4)},
            {"Tr_D2": str(tr2_lap.re), "Tr_D4": str(tr4_lap.re)},
            "exact",
            lapse_walk_ok,
        )
    )

    # Symbolic 2x2 determinant on {0, 1} and strictly positive {a, a+1} (and concrete {1, 2})
    c_sym, a_sym = sp.symbols("c a", positive=True)
    M_01 = sp.Matrix([[1, 1], [1, sp.exp(-c_sym)]])
    det_01 = sp.simplify(M_01.det())

    # On {a, a+1}, K(u,v) = exp(-c*u*v); multiply row/col u by exp(+c*(a*u - a^2/2))
    def lapse_2x2_shifted_det(a_val: sp.Expr) -> sp.Expr:
        u_vals = [a_val, a_val + 1]
        M_raw = sp.Matrix([[sp.exp(-c_sym * u * v) for v in u_vals] for u in u_vals])
        D_scale = sp.diag(*[sp.exp(c_sym * (a_val * u - a_val**2 / 2)) for u in u_vals])
        M_norm = sp.simplify(D_scale * M_raw * D_scale)
        return sp.simplify(M_norm.det())

    det_a_gen = lapse_2x2_shifted_det(a_sym)
    det_12 = lapse_2x2_shifted_det(sp.Integer(1))

    # Diagonal unit-normalization on {1, 2}: det = 1 - exp(c) < 0
    M_raw_12 = sp.Matrix([[sp.exp(-c_sym * u * v) for v in (1, 2)] for u in (1, 2)])
    D_diag_12 = sp.diag(*[sp.exp(c_sym * (u**2) / 2) for u in (1, 2)])
    det_12_diag = sp.simplify((D_diag_12 * M_raw_12 * D_diag_12).det())

    lapse_minor_ok = (
        sp.simplify(det_01 - (sp.exp(-c_sym) - 1)) == 0
        and sp.simplify(det_a_gen - (sp.exp(-c_sym) - 1)) == 0
        and sp.simplify(det_12 - (sp.exp(-c_sym) - 1)) == 0
        and sp.simplify(det_12_diag - (1 - sp.exp(c_sym))) == 0
    )
    checks.append(
        make_check(
            "thm51_dynamical_lapse_2x2_minor",
            "symbolic_exact",
            {"det_01": "exp(-c) - 1", "det_a_ap1_shifted": "exp(-c) - 1", "det_12_diag_norm": "1 - exp(c)"},
            {
                "det_01": str(det_01),
                "det_a_ap1_shifted": str(det_a_gen),
                "det_12_shifted": str(det_12),
                "det_12_diag_norm": str(det_12_diag),
            },
            "exact",
            lapse_minor_ok,
        )
    )
    reflection_table.append(
        {
            "regime": "Dynamical temporal link-lapse quartic (T=6)",
            "os_status": (
                "fails under site-through reflection t -> -t (edge map j -> -1-j, "
                "distinct from fixed-hopping link reflection t -> -1-t)"
            ),
            "exact_witness": "det(shift-norm) = exp(-c) - 1 < 0 on {0,1} and {1,2}; det(diag-norm) = 1 - exp(c) < 0",
            "quadrature_min_eig": None,
        }
    )

    os_minima_figure_data = {
        "deterministic_quadrature_note": (
            "Reported grid eigenvalues are deterministic Gauss-Hermite quadrature values on "
            "specified positive reflection-invariant product reference measures; continuous-field "
            "theorems are certified by the exact localized point-kernel witnesses."
        ),
        "entries": [
            {
                "grid": "3^4",
                "action": "R=1 quartic control (g2=-6/5, g4=1/2)",
                "lambda_min": min_q4,
                "symmetry_err": sym_q4,
                "target": ">= 0",
            },
            {
                "grid": "3^6",
                "action": "R=2 quartic (g2=-0.8, g4=0.35)",
                "lambda_min": min_eig_T6_R2,
                "symmetry_err": sym_T6,
                "target": target_T6_R2,
            },
            {
                "grid": "3^4",
                "action": "R=1 sextic (g6=1/1000)",
                "lambda_min": min_sextic,
                "symmetry_err": sym_sextic,
                "target": target_sextic,
            },
            {
                "grid": "3^4",
                "action": "R=1 positive exponential (+5/2 Tr exp(-D^2))",
                "lambda_min": min_exp_pos,
                "symmetry_err": sym_exp_pos,
                "target": target_exp_pos,
            },
            {
                "grid": "3^4",
                "action": "R=1 negative exponential (-5/2 Tr exp(-D^2))",
                "lambda_min": min_exp_neg,
                "symmetry_err": sym_exp_neg,
                "target": target_exp_neg,
            },
        ],
    }
    return reflection_table, os_minima_figure_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paper XI Script 2 deterministic verifier.")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Emit strict JSON to stdout without writing the sibling results JSON file.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional explicit path for writing JSON output.",
    )
    args = parser.parse_args(argv)

    checks: list[dict[str, object]] = []
    scalar_ratios_table, radial_figure_data = verify_theorem_41(checks)
    factorization_table = verify_proposition_42(checks)
    reflection_table, os_minima_figure_data = verify_theorem_51(checks)

    all_passed = all(bool(c["passed"]) for c in checks)
    elapsed_s = round(time.perf_counter() - _T0, 4)

    base_result: dict[str, object] = round_sig(
        {
            "schema_version": "paper11.script2.v1",
            "script": "verify_os_positivity_and_matter_determinant.py",
            "threads": 1,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sympy": sp.__version__,
            },
            "checks": checks,
            "tables": {
                "scalar_ratios": scalar_ratios_table,
                "factorization": factorization_table,
                "reflection": reflection_table,
            },
            "figure_data": {
                "radial_actions": radial_figure_data,
                "os_minima": os_minima_figure_data,
            },
            "all_passed": all_passed,
        },
        sig=12,
    )

    file_payload = json.dumps(base_result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    stdout_result = dict(base_result)
    stdout_result["elapsed_s"] = elapsed_s
    stdout_payload = json.dumps(stdout_result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"

    if not args.no_write:
        out_path = (
            Path(args.out)
            if args.out is not None
            else Path(__file__).resolve().parent / "os_positivity_and_matter_determinant_results.json"
        )
        with open(out_path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(file_payload)

    sys.stdout.write(stdout_payload)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
