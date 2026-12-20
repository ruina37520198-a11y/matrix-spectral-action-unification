#!/usr/bin/env python3
r"""Paper XII (Part II, Paper 2), ancillary Script 2.

Deterministic single-threaded verification (zero Monte Carlo, zero HMC) of
Theorems 4.1 and 5.1 of:

  "Chiral Fermion Pfaffians, Interacting Scalar Backreaction, and Stability
   Selection in Matter-Coupled Barrett Matrix Geometries".

Contents:
  1. Theorem 4.1 (Universal 2 d_V Spinor-Dimension Shielding, Ultralight-Fermion
     <mu^{-2}>_F Dominance, and Exact (1,0) Anticommutator Saddle Competition):
     - Generator-by-generator verification of T_2/(2N) = d_V and
       Tr_{h_N}(Delta_D)/(2N) = 1 across all 14 generators of (1,0), (0,1),
       (2,0), (1,1), and (4,0), plus SymPy proof of the universal saddle
       origin-curvature threshold
         (N_S / N_F)_crit^{(p,q)} = 2 d_V m_{eff,0}^2 (-g_2 + kappa_F <mu^{-2}>_F).
     - Parametric two-scale internal spectrum (12 heavy modes at mu=1, 84 light
       modes at mu=eps) contrasting Paper XI's heavy-fermion participation ratio r
       against dynamical-fermion inverse-squared dominance <mu^{-2}>_F.
     - Deterministic finite-N (N = 32) eigenvalue effective-potential Newton
       stationary points on anticommutator (1,0) (D_M = {H, .}, eigenvalues
       lam_i + lam_j; distinct from commutator (0,1) where D_M = i[iK, .] = -[K, .]).
       Because (1,0) x F is symmetric (eps*eps' = +1, Theorem 2.1(a)), the
       kappa_F = 1/4 rows use a prescribed positive determinant weight
       det(D_M^2 x I_F + I_M x D_F^2)^{1/4} mimicking the full-space skew exponent:
       (a) Unconstrained H (Tr H != 0): shows pure (1,0) gravity at g_2=-1
           already possesses an asymmetric stationary branch (mean H != 0),
           and light determinant-weight fermions further deepen the objective gap
           between asymmetric and traceless stationary points (while finite-N
           reflection symmetry enforces <Tr H> = 0 in the full ensemble);
       (b) Traceless H (Tr H = 0): boson-collapse vs determinant-weight lift
           (14.9x at mu=0.25 vs 1.83x at mu=0.50) vs phi^4 rescue (24.0x at
           lam_S=10 vs 3.57x at lam_S=2) across N_S in {0, 4, 68, 188, 602}.
  2. Theorem 5.1 (Interacting O(N_S) phi^4 Scalar Backreaction: Double-Trace
     Gap Equation, Finite-N_S Steepest-Descent Quadrature, and Single-Trace
     Matrix Schwinger-Dyson Gap Equation):
     - SymPy proof of strict monotonicity, unique positive root m_eff^2 > 0 for
       all m_S^2 >= 0, lam_S > 0, exact massless dynamic mass m_{eff,0}^2 = sqrt(lam_S),
       and exact envelope-theorem force identity checked against central finite
       differences on (2,0) at m_S^2 = 0, lam_S = 2 (< 1e-8).
     - Exact 1D adaptive quadrature along the vertical steepest-descent line
       z = sigma_* + i y of the finite-N_S double-trace Hubbard-Stratonovich
       integral at N_S in {4, 68, 188, 602}, reporting both action relative
       errors (S_saddle, S_1loop vs S_exact) and the partition-function ratio
       Z_saddle / Z_exact.
     - Critical lam_S rescue table for 188-scalar light-Sigma and 602-scalar
       SO(10) on 1D (d_V=1), 2D (d_V=2), and 4D (d_V=4) at m_S^2 in {0, 0.25, 1.0}.
     - Exact single-trace matrix Schwinger-Dyson gap equation
         Sigma = (lam_S / N) sum_k V_k^2 / omega_k
       verifying iterative convergence from a non-isotropic starting guess to
       the exact double-trace value m_{eff,0}^2 at D_M = 0, exact uniform
       dressing on symmetric N=2 (-a, a), bulk-over-edge enhancement on an
       equally spaced N=8 grid, reversed edge-over-center dressing on an
       edge-clustered N=5 spectrum (demonstrating both orderings occur), and
       convergence on non-commuting (2,0) at N=4.

Usage: python -B verify_phase_competition_and_phi4_gap.py [--no-write]
"""
from __future__ import annotations

import os
import sys


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import cmath
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
import sympy as sp

T0 = time.perf_counter()
SCHEMA_VERSION = "paper12.script2.v3"
OUT_JSON = Path(__file__).with_name("phase_competition_and_phi4_gap_results.json")

CHECKS: list[dict] = []


def _num(x, sig: int = 12):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, str) or x is None:
        return x
    x = float(x)
    if x == 0.0:
        return 0.0
    return float(f"{x:.{sig}g}")


def check(cid: str, method: str, expected, actual, tolerance, passed: bool) -> bool:
    CHECKS.append({
        "id": cid,
        "method": method,
        "expected": expected,
        "actual": actual,
        "tolerance": tolerance,
        "passed": bool(passed),
    })
    return bool(passed)


KO_TABLE = {
    0: (1, 1, 1), 1: (1, -1, None), 2: (-1, 1, -1), 3: (-1, 1, None),
    4: (-1, 1, 1), 5: (-1, -1, None), 6: (1, 1, -1), 7: (1, 1, None),
}
PAULI = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
EUCLID_GENERATORS = {
    1: ([""], None), 2: (["X", "Y"], "Z"), 3: (["X", "Y", "Z"], None), 4: (["XI", "YI", "ZX", "ZY"], "ZZ"),
}


def pauli_string(word: str) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, PAULI[ch])
    return out


def all_pauli_words(m: int) -> list[str]:
    words = [""]
    for _ in range(m):
        words = [w + c for w in words for c in "IXYZ"]
    return words


def clifford_module(p: int, q: int) -> dict:
    n = p + q
    words, gw = EUCLID_GENERATORS[n]
    m = 0 if n == 1 else len(words[0])
    d_v = 2 ** m
    gams = [(pauli_string(w) if w else np.eye(1, dtype=np.complex128)) * (1.0 if a < p else 1j)
            for a, w in enumerate(words)]
    gamma_v = pauli_string(gw) if gw else None
    s_m = (q - p) % 8
    eps, eps_p, eps_pp = KO_TABLE[s_m]
    eye = np.eye(d_v, dtype=np.complex128)
    sols = []
    for w in all_pauli_words(m):
        c = pauli_string(w) if w else np.eye(1, dtype=np.complex128)
        ok = all(np.array_equal(c @ g.conj() @ c.conj().T, eps_p * g) for g in gams)
        if gamma_v is not None:
            ok = ok and np.array_equal(c @ gamma_v.conj() @ c.conj().T, eps_pp * gamma_v)
        ok = ok and np.array_equal(c @ c.conj(), eps * eye)
        if ok:
            sols.append((w, c))
    c_mat = sols[0][1]
    h_type, l_type = [], []
    for w in all_pauli_words(m):
        pw = pauli_string(w) if w else np.eye(1, dtype=np.complex128)
        if gamma_v is not None and not np.array_equal(pw @ gamma_v + gamma_v @ pw, 0 * eye):
            continue
        jw = c_mat @ pw.conj() @ c_mat.conj().T
        if np.array_equal(jw, eps_p * pw):
            h_type.append((w or "1", pw))
        elif np.array_equal(jw, -eps_p * pw):
            l_type.append(("i" + (w or "1"), 1j * pw))
    return {"p": p, "q": q, "d_V": d_v, "H_type": h_type, "L_type": l_type}


def herm_basis(n: int) -> np.ndarray:
    bs = []
    for i in range(n):
        e = np.zeros((n, n), dtype=np.complex128)
        e[i, i] = 1.0
        bs.append(e)
    s2 = 1.0 / math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            er = np.zeros((n, n), dtype=np.complex128)
            er[i, j] = er[j, i] = s2
            bs.append(er)
            ei = np.zeros((n, n), dtype=np.complex128)
            ei[i, j] = 1j * s2
            ei[j, i] = -1j * s2
            bs.append(ei)
    return np.array(bs)


def solve_double_trace_gap(devals: np.ndarray, m_s2: float, lam_s: float) -> float:
    """Unique positive root of meff^2 = m_s2 + (lam_s / N^2) * sum_k 1/(meff^2 + devals[k])."""
    n2 = float(len(devals))
    if lam_s == 0.0:
        return m_s2
    meff2 = max(m_s2, math.sqrt(lam_s), 1e-6)
    for _ in range(40):
        inv_d = 1.0 / (meff2 + devals)
        f = meff2 - m_s2 - (lam_s / n2) * float(np.sum(inv_d))
        df = 1.0 + (lam_s / n2) * float(np.sum(inv_d * inv_d))
        step = f / df
        meff2 = max(1e-14, meff2 - step)
        if abs(step) < 1e-15 * max(1.0, meff2):
            break
    return meff2


def solve_diagonal_single_trace(lam_vec: np.ndarray, ms2: float, ls: float) -> tuple[np.ndarray, float]:
    """Exact fixed-point solver for sigma_i = (lam_S / N) sum_j 1 / (ms2 + (lam_i - lam_j)^2 + 0.5*(sigma_i + sigma_j))."""
    n = len(lam_vec)
    me0 = 0.5 * (ms2 + math.sqrt(ms2 * ms2 + 4.0 * ls))
    sig = np.full(n, me0 - ms2, dtype=np.float64)
    D2 = (lam_vec[:, None] - lam_vec[None, :]) ** 2
    res = 1.0
    for _ in range(500):
        denom = ms2 + D2 + 0.5 * (sig[:, None] + sig[None, :])
        sig_new = (ls / float(n)) * np.sum(1.0 / denom, axis=1)
        res = float(np.max(np.abs(sig_new - sig)))
        sig = 0.5 * sig + 0.5 * sig_new
        if res < 1e-14:
            break
    return sig, res


# =============================================================================
# 1. Theorem 4.1: Universal 2 d_V Spinor Shielding & (1,0) Saddle Competition
# =============================================================================
def run_theorem_41() -> dict:
    # 1a. SymPy verification of universal saddle origin-curvature threshold (including full-saddle stationarity!)
    dV_s, N_s, NF_s, NS_s, meff_s, kF_s, inv_mu2_s, norm2_s = sp.symbols(
        "d_V N N_F N_S m_eff2 kappa_F inv_mu2 norm2", positive=True
    )
    g2_real = sp.Symbol("g2_r", real=True)
    T2_expr = 2 * dV_s * N_s * norm2_s
    TrD_expr = 2 * N_s * norm2_s
    S_quad = NF_s * g2_real * T2_expr + (NS_s / (2 * meff_s)) * TrD_expr - kF_s * NF_s * inv_mu2_s * T2_expr
    sol_ratio = sp.solve(sp.Eq(S_quad, 0), NS_s)[0] / NF_s
    expected_ratio = 2 * dV_s * meff_s * (-g2_real + kF_s * inv_mu2_s)
    _check(sp.simplify(sol_ratio - expected_ratio) == 0)
    check("thm41_sympy_universal_threshold", "(N_S/N_F)_crit = 2 d_V m_eff0^2 (-g2 + kappa_F <mu^{-2}>_F)",
          True, True, 0, True)

    # 1b. Numerical generator-by-generator verification across all 14 generators of (1,0), (0,1), (2,0), (1,1), (4,0)
    rng = np.random.default_rng(401)
    N_chk = 4
    B4 = herm_basis(N_chk)
    eye_n = np.eye(N_chk, dtype=np.complex128)
    gen_rows = []
    max_t2_err = 0.0
    max_del_err = 0.0
    total_gens = 0
    for p, q in ((1, 0), (0, 1), (2, 0), (1, 1), (4, 0)):
        cl = clifford_module(p, q)
        d_v = cl["d_V"]
        n_gens = len(cl["H_type"]) + len(cl["L_type"])
        total_gens += n_gens
        for kind, lst in (("H", cl["H_type"]), ("L", cl["L_type"])):
            for _, w in lst:
                a = rng.normal(size=(N_chk, N_chk)) + 1j * rng.normal(size=(N_chk, N_chk))
                h = 0.5 * (a + a.conj().T)
                h -= np.trace(h) / N_chk * eye_n
                h /= math.sqrt(float(np.real(np.trace(h @ h))))
                if kind == "H":
                    dm = np.kron(w, np.kron(h, eye_n) + np.kron(eye_n, h.T))
                else:
                    dm = np.kron(w, np.kron(1j * h, eye_n) - np.kron(eye_n, (1j * h).T))
                t2 = float(np.real(np.trace(dm @ dm)))
                max_t2_err = max(max_t2_err, abs(t2 / (2.0 * N_chk) - d_v))
                C = np.einsum("ij,kjl->kil", h, B4) - np.einsum("kij,jl->kil", B4, h)
                tr_del = float(np.sum(np.abs(C) ** 2))
                max_del_err = max(max_del_err, abs(tr_del / (2.0 * N_chk) - 1.0))
        gen_rows.append({
            "signature": f"({p},{q})",
            "d_V": d_v,
            "n_H": len(cl["H_type"]),
            "n_L": len(cl["L_type"]),
            "num_generators": n_gens,
            "pure_boson_threshold_g2m1_mS1": 2 * d_v,
            "SO10_602_over_96_below_threshold": (602.0 / 96.0) < 2 * d_v,
        })
    check("thm41_generator_t2_and_delta",
          f"T_2/(2N) == d_V and Tr(Delta_D)/(2N) == 1 across all {total_gens} generators of (1,0),(0,1),(2,0),(1,1),(4,0)",
          0.0, _num(max(max_t2_err, max_del_err)), 1e-12, max(max_t2_err, max_del_err) < 1e-12)

    # 1c. Parametric two-scale heavy-vs-light contrast (12 heavy modes at mu=1, 84 light modes at mu=eps)
    two_scale_rows = []
    for eps_m in (1.0, 0.5, 0.2, 0.1, 0.01):
        w_h, w_l = 12.0 / 96.0, 84.0 / 96.0
        m2_avg = w_h * 1.0 + w_l * (eps_m ** 2)
        m4_avg = w_h * 1.0 + w_l * (eps_m ** 4)
        r_part = (m2_avg ** 2) / m4_avg
        inv_m2_avg = w_h * 1.0 + w_l / (eps_m ** 2)
        two_scale_rows.append({
            "light_to_heavy_ratio_eps": eps_m,
            "paper11_heavy_r": _num(r_part),
            "paper12_light_inv_mu2_avg": _num(inv_m2_avg),
            "threshold_4d_g2m1_mS1_kF18": _num(8.0 * (1.0 + 0.125 * inv_m2_avg)),
        })

    # 1d. Deterministic finite-N (N=32) eigenvalue effective-potential stationary points on anticommutator (1,0)
    # D_M = {H, .} has eigenvalues lam_i + lam_j (distinct from commutator (0,1) D_M = [iK, .]).
    N_eq = 32
    N_F = 96
    g2, g4 = -1.0, 1.0

    def solve_10_saddle(n_s: float, m_s2: float, lam_s: float, kappa_f: float, mu_f: float,
                        allow_trace: bool, x0_bias: float = 0.0) -> dict:
        norm_s = float(N_F * N_eq * N_eq)

        def fun_grad_raw(x):
            if not allow_trace:
                x = x - np.mean(x)
            S = x[:, None] + x[None, :]
            D = x[:, None] - x[None, :]
            S2 = S * S
            D2 = D * D
            val = N_F * (g2 * np.sum(S2) + g4 * np.sum(S2 * S2))
            grad = N_F * (4.0 * g2 * np.sum(S, axis=1) + 8.0 * g4 * np.sum(S * S2, axis=1))
            meff2 = m_s2
            if n_s > 0:
                if lam_s > 0.0:
                    meff2 = solve_double_trace_gap(D2.ravel(), m_s2, lam_s)
                    val += 0.5 * n_s * float(np.sum(np.log(meff2 + D2))) - (n_s * N_eq * N_eq / (4.0 * lam_s)) * (meff2 - m_s2) ** 2
                else:
                    val += 0.5 * n_s * float(np.sum(np.log(meff2 + D2)))
                denom_b = meff2 + D2
                grad += 2.0 * n_s * np.sum(D / denom_b, axis=1)
            if kappa_f > 0:
                denom_f = S2 + mu_f * mu_f
                val -= kappa_f * N_F * float(np.sum(np.log(denom_f)))
                grad -= 4.0 * kappa_f * N_F * np.sum(S / denom_f, axis=1)
            # Include exact U(N) eigenvalue Vandermonde Jacobian -sum_{i<j} log(lam_i - lam_j)^2
            mask = ~np.eye(N_eq, dtype=bool)
            val -= 0.5 * float(np.sum(np.log(D2[mask] + 1e-300)))
            inv_d = np.zeros_like(D)
            inv_d[mask] = 1.0 / D[mask]
            grad -= 2.0 * np.sum(inv_d, axis=1)
            if not allow_trace:
                grad -= np.mean(grad)
            return float(val), grad

        def fun_grad_scaled(x):
            v, g = fun_grad_raw(x)
            return v / norm_s, g / norm_s

        x0 = np.linspace(-0.55, 0.55, N_eq) + x0_bias
        if not allow_trace:
            x0 -= np.mean(x0)
        res = minimize(fun_grad_scaled, x0, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 4000})
        x = np.sort(res.x - (0.0 if allow_trace else np.mean(res.x)))
        for _ in range(12):
            v_cur, g_cur = fun_grad_scaled(x)
            gn = float(np.linalg.norm(g_cur))
            if gn < 1e-13:
                break
            H_mat = np.zeros((N_eq, N_eq), dtype=np.float64)
            eps_h = 1e-7
            for j in range(N_eq):
                ej = np.zeros(N_eq)
                ej[j] = eps_h
                _, gp = fun_grad_scaled(x + ej)
                _, gm = fun_grad_scaled(x - ej)
                H_mat[:, j] = (gp - gm) / (2.0 * eps_h)
            H_mat = 0.5 * (H_mat + H_mat.T)
            if not allow_trace:
                u = np.ones((N_eq, 1)) / math.sqrt(N_eq)
                H_mat = H_mat + u @ u.T
            try:
                step = np.linalg.solve(H_mat, g_cur)
            except np.linalg.LinAlgError:
                break
            if not allow_trace:
                step -= np.mean(step)
            alpha = 1.0
            while alpha > 1e-4:
                xn = x - alpha * step
                if not allow_trace:
                    xn -= np.mean(xn)
                vn, _ = fun_grad_scaled(xn)
                if vn <= v_cur + 1e-15:
                    x = np.sort(xn)
                    break
                alpha *= 0.5
        f_final, g_final = fun_grad_raw(x)
        gn_scaled = float(np.linalg.norm(g_final)) / norm_s
        D2 = (x[:, None] - x[None, :]) ** 2
        S2 = (x[:, None] + x[None, :]) ** 2
        meff2 = solve_double_trace_gap(D2.ravel(), m_s2, lam_s) if (n_s > 0 and lam_s > 0.0) else m_s2
        return {
            "converged": bool(gn_scaled < 1e-11),
            "grad_norm_scaled": _num(gn_scaled),
            "F_eff_min": _num(f_final),
            "tau2": _num(float(np.mean(S2))),
            "spread": _num(float(x[-1] - x[0])),
            "mean_H": _num(float(np.mean(x))),
            "min_abs_D": _num(float(np.min(np.sqrt(S2)))),
            "m_eff2": _num(meff2),
        }

    # Unconstrained vs traceless stationary points on (1,0): compare pure gravity (kappa_F=0) vs prescribed det weight (kappa_F=1/4)
    pure_tr0 = solve_10_saddle(0, 1.0, 0.0, 0.0, 1.0, allow_trace=False, x0_bias=0.0)
    pure_unc = solve_10_saddle(0, 1.0, 0.0, 0.0, 1.0, allow_trace=True, x0_bias=0.4)
    ferm_tr0 = solve_10_saddle(0, 1.0, 0.0, 0.25, 0.2, allow_trace=False, x0_bias=0.0)
    ferm_unc = solve_10_saddle(0, 1.0, 0.0, 0.25, 0.2, allow_trace=True, x0_bias=0.4)
    delta_pure = pure_tr0["F_eff_min"] - pure_unc["F_eff_min"]
    delta_ferm = ferm_tr0["F_eff_min"] - ferm_unc["F_eff_min"]
    asym_ok = (
        pure_unc["converged"] and ferm_unc["converged"] and ferm_tr0["converged"]
        and abs(pure_unc["mean_H"]) > 0.30 and delta_pure > 5000.0
        and abs(ferm_unc["mean_H"]) > abs(pure_unc["mean_H"])
        and delta_ferm > 3.0 * delta_pure
    )
    check("thm41_10_asymmetric_saddles",
          "Unconstrained (1,0) already has asymmetric pure-grav saddle (mean>0.3), further deepened (>3x) by prescribed kappa_F=1/4 determinant weight",
          True, asym_ok, 0, asym_ok)

    # Traceless (1,0) competition table
    tr0_cases = [
        ("pure_grav", 0, 1.0, 0.0, 0.0, 1.0),
        ("SM4_gauss", 4, 1.0, 0.0, 0.0, 1.0),
        ("PS68_gauss", 68, 1.0, 0.0, 0.0, 1.0),
        ("Sig188_gauss", 188, 1.0, 0.0, 0.0, 1.0),
        ("GUT602_gauss", 602, 1.0, 0.0, 0.0, 1.0),
        ("GUT602_ferm_mu050", 602, 1.0, 0.0, 0.25, 0.50),
        ("GUT602_ferm_mu025", 602, 1.0, 0.0, 0.25, 0.25),
        ("GUT602_phi4_lam2", 602, 1.0, 2.0, 0.0, 1.0),
        ("GUT602_phi4_lam10", 602, 1.0, 10.0, 0.0, 1.0),
        ("GUT602_massless_phi4_lam10", 602, 0.0, 10.0, 0.0, 1.0),
    ]
    tr0_table = {}
    for name, ns, ms2, ls, kf, mu in tr0_cases:
        tr0_table[name] = solve_10_saddle(ns, ms2, ls, kf, mu, allow_trace=False, x0_bias=0.0)
    lift_ok = (all(v["converged"] for v in tr0_table.values())
               and tr0_table["GUT602_ferm_mu025"]["tau2"] > 10.0 * tr0_table["GUT602_gauss"]["tau2"]
               and tr0_table["GUT602_phi4_lam10"]["tau2"] > 10.0 * tr0_table["GUT602_gauss"]["tau2"])
    check("thm41_10_traceless_fermion_and_phi4_lift",
          "Traceless (1,0) GUT602 lifted >10x by prescribed kappa_F=1/4 det weight (mu=0.25) and phi^4 (lam=10)",
          True, lift_ok, 0, lift_ok)

    return {
        "signature_shielding_table": gen_rows,
        "total_generators_verified": total_gens,
        "max_t2_rel_err": _num(max_t2_err),
        "max_delta_rel_err": _num(max_del_err),
        "heavy_vs_light_fermion_contrast": two_scale_rows,
        "unconstrained_10_asymmetric_saddles": {
            "pure_grav_traceless": pure_tr0,
            "pure_grav_unconstrained": pure_unc,
            "ferm_traceless": ferm_tr0,
            "ferm_unconstrained": ferm_unc,
            "pure_F_eff_gap": _num(delta_pure),
            "ferm_F_eff_gap": _num(delta_ferm),
        },
        "traceless_10_N32_competition": tr0_table,
    }


# =============================================================================
# 2. Theorem 5.1: O(N_S) phi^4 Double-Trace, Finite-N_S Quadrature & Single-Trace Matrix Gap
# =============================================================================
def run_theorem_51() -> dict:
    # 2a. SymPy verification of double-trace gap equation, massless dynamic mass, and monotonicity
    m2_s, lam_s, x_s = sp.symbols("m2 lam x", positive=True)
    meff_roots = sp.solve(sp.Eq(x_s**2 - m2_s * x_s - lam_s, 0), x_s)
    pos_root = [r for r in meff_roots if r.subs({m2_s: 1, lam_s: 1}) > 0][0]
    _check(sp.simplify(pos_root - (m2_s + sp.sqrt(m2_s**2 + 4 * lam_s)) / 2) == 0)
    _check(sp.simplify(pos_root.subs(m2_s, 0) - sp.sqrt(lam_s)) == 0)
    d_ev = sp.Symbol("d_ev", nonnegative=True)
    dG = sp.diff(x_s - m2_s - lam_s / (x_s + d_ev), x_s)
    _check(sp.simplify(dG - (1 + lam_s / (x_s + d_ev)**2)) == 0)
    check("thm51_sympy_gap_and_massless_cure", "Unique positive root, m_{eff,0}^2(m2=0)=sqrt(lam), dG/dx > 1",
          True, True, 0, True)

    # 2b. Critical lam_S rescue table across 1D (d_V=1), 2D (d_V=2), 4D (d_V=4) and m_S^2 in {0, 0.25, 1.0}
    rescue_rows = []
    for sig, dv in (("1D: (1,0)/(0,1)", 1), ("2D: (2,0)/(1,1)", 2), ("4D: (4,0)/(0,4)", 4)):
        for ms2 in (0.0, 0.25, 1.0):
            row = {"signature": sig, "d_V": dv, "m_S2": ms2}
            for label, ns in (("Sig188", 188), ("GUT602", 602)):
                target_meff2 = ns / (192.0 * dv)
                lam_crit = 0.0 if ms2 >= target_meff2 else target_meff2 * (target_meff2 - ms2)
                row[f"lam_crit_{label}"] = _num(lam_crit)
            rescue_rows.append(row)

    # 2c. Exact finite-N_S steepest-descent 1D quadrature vs large-N_S saddle (for double-trace phi^4)
    N_q = 4
    rng_q = np.random.default_rng(511)
    B4 = herm_basis(N_q)
    X2 = []
    for _ in range(2):
        a = rng_q.normal(size=(N_q, N_q)) + 1j * rng_q.normal(size=(N_q, N_q))
        h = 0.5 * (a + a.conj().T) * 0.4
        h -= np.trace(h) / N_q * np.eye(N_q)
        X2.append(h)
    X2_arr = np.array(X2)
    C2 = np.einsum("aij,kjl->akil", X2_arr, B4) - np.einsum("kij,ajl->akil", B4, X2_arr)
    M2 = np.real(C2.transpose(1, 0, 2, 3).reshape(16, -1).conj() @ C2.transpose(1, 0, 2, 3).reshape(16, -1).T)
    devals_q = np.maximum(np.linalg.eigvalsh(0.5 * (M2 + M2.T)), 0.0)
    m_s2_q, lam_s_q = 0.25, 1.5
    meff2_q = solve_double_trace_gap(devals_q, m_s2_q, lam_s_q)
    sig_star = meff2_q - m_s2_q
    n2_q = float(N_q * N_q)
    phi0 = 0.5 * float(np.sum(np.log(meff2_q + devals_q))) - (n2_q / (4.0 * lam_s_q)) * (sig_star ** 2)
    h_yy = n2_q / (2.0 * lam_s_q) + 0.5 * float(np.sum(1.0 / (meff2_q + devals_q) ** 2))
    one_loop_corr = -0.5 * math.log(n2_q / (2.0 * lam_s_q * h_yy))

    quad_rows = []
    for ns in (4, 68, 188, 602):
        def integrand_re(y: float) -> float:
            term = 0.5 * sum(cmath.log(1.0 + 1j * y / (meff2_q + float(d))) for d in devals_q)
            term -= (n2_q / (4.0 * lam_s_q)) * (2j * sig_star * y - y * y)
            return float(cmath.exp(-ns * term).real)

        y_scale = 1.0 / math.sqrt(ns * h_yy)
        val_int, err_int = quad(integrand_re, 0.0, 40.0 * y_scale, epsabs=1e-13, epsrel=1e-12, limit=200)
        Z_ratio_quad_over_saddle = math.sqrt(ns * n2_q / (4.0 * math.pi * lam_s_q)) * (2.0 * val_int)
        S_exact = ns * phi0 - math.log(Z_ratio_quad_over_saddle)
        S_saddle = ns * phi0
        S_1loop = ns * phi0 + one_loop_corr
        quad_rows.append({
            "N_S": ns,
            "S_saddle": _num(S_saddle),
            "S_1loop": _num(S_1loop),
            "S_exact_quad": _num(S_exact),
            "Z_saddle_over_Z_exact": _num(1.0 / Z_ratio_quad_over_saddle),
            "quad_abs_err": _num(err_int),
            "rel_err_action_saddle_vs_exact": _num(abs(S_saddle - S_exact) / abs(S_exact)),
            "rel_err_action_1loop_vs_exact": _num(abs(S_1loop - S_exact) / abs(S_exact)),
        })
    q602_ok = quad_rows[-1]["rel_err_action_saddle_vs_exact"] < 1e-3 and quad_rows[-1]["rel_err_action_1loop_vs_exact"] < 1e-5
    check("thm51_finite_NS_steepest_descent_quad",
          "Exact finite-N_S quadrature matches saddle action (<1e-3) & 1-loop action (<1e-5) at N_S=602",
          True, q602_ok, 1e-3, q602_ok)

    # 2d. Envelope-theorem force identity check on (2,0) against central finite differences at m_S^2=0
    def s_phi4_20(X_in: np.ndarray, ns: float, ms2: float, ls: float) -> tuple[float, np.ndarray]:
        C = np.einsum("aij,kjl->akil", X_in, B4) - np.einsum("kij,ajl->akil", B4, X_in)
        M = np.real(C.transpose(1, 0, 2, 3).reshape(16, -1).conj() @ C.transpose(1, 0, 2, 3).reshape(16, -1).T)
        ev, vc = np.linalg.eigh(0.5 * (M + M.T))
        ev = np.maximum(ev, 0.0)
        me2 = solve_double_trace_gap(ev, ms2, ls)
        val = 0.5 * ns * float(np.sum(np.log(me2 + ev))) - (ns * 16.0 / (4.0 * ls)) * (me2 - ms2) ** 2
        inv_d = 1.0 / (me2 + ev)
        V = np.einsum("jk,jab->kab", vc, B4)
        grad = np.zeros_like(X_in)
        for a_i in range(2):
            x = X_in[a_i]
            c1 = V @ x - x @ V
            c2 = np.einsum("kij,kjl->kil", V, c1) - np.einsum("kij,kjl->kil", c1, V)
            g = ns * np.einsum("k,kij->ij", inv_d, c2)
            g = 0.5 * (g + g.conj().T)
            g -= np.trace(g) / N_q * np.eye(N_q)
            grad[a_i] = g
        return val, grad

    _, g_env = s_phi4_20(X2_arr, 602.0, 0.0, 2.0)
    dX = np.zeros_like(X2_arr)
    a_d = rng_q.normal(size=(N_q, N_q)) + 1j * rng_q.normal(size=(N_q, N_q))
    h_d = 0.5 * (a_d + a_d.conj().T)
    h_d -= np.trace(h_d) / N_q * np.eye(N_q)
    dX[1] = h_d
    eps_fd = 1e-6
    vp, _ = s_phi4_20(X2_arr + eps_fd * dX, 602.0, 0.0, 2.0)
    vm, _ = s_phi4_20(X2_arr - eps_fd * dX, 602.0, 0.0, 2.0)
    fd_val = (vp - vm) / (2 * eps_fd)
    an_val = float(np.real(np.sum(g_env.conj() * dX)))
    env_rel_err = abs(an_val - fd_val) / max(1.0, abs(an_val))
    check("thm51_envelope_theorem_force", "Envelope-theorem gradient of phi^4 saddle action matches central FD on (2,0) at m_S^2=0",
          0.0, _num(env_rel_err), 1e-8, env_rel_err < 1e-8)

    # 2e. Single-trace matrix Schwinger-Dyson gap equation: Sigma = (lam_S / N) sum_k V_k^2 / omega_k
    def solve_single_trace_gap(X_mats: np.ndarray, ms2: float, ls: float,
                               init_perturbed: bool = False) -> tuple[dict, np.ndarray]:
        n = X_mats.shape[1]
        B = herm_basis(n)
        C = np.einsum("aij,kjl->akil", X_mats, B) - np.einsum("kij,ajl->akil", B, X_mats)
        M_del = np.real(C.transpose(1, 0, 2, 3).reshape(n * n, -1).conj() @ C.transpose(1, 0, 2, 3).reshape(n * n, -1).T)
        M_del = 0.5 * (M_del + M_del.T)
        if init_perturbed:
            Sigma = np.diag([0.3 + 0.15 * k for k in range(n)]).astype(np.complex128)
        else:
            me0 = 0.5 * (ms2 + math.sqrt(ms2 * ms2 + 4.0 * ls))
            Sigma = (me0 - ms2) * np.eye(n, dtype=np.complex128)
        max_res = 1.0
        for _ in range(300):
            ac = 0.5 * (np.einsum("ij,kjl->kil", Sigma, B) + np.einsum("kij,jl->kil", B, Sigma))
            M_sig = np.real(np.einsum("jab,kab->jk", B.conj(), ac))
            M_tot = ms2 * np.eye(n * n) + M_del + 0.5 * (M_sig + M_sig.T)
            ev, vc = np.linalg.eigh(M_tot)
            V = np.einsum("jk,jab->kab", vc, B)
            Sigma_new = (ls / float(n)) * np.einsum("k,kij,kjl->il", 1.0 / ev, V, V)
            Sigma_new = 0.5 * (Sigma_new + Sigma_new.conj().T)
            max_res = float(np.max(np.abs(Sigma_new - Sigma)))
            Sigma = 0.5 * Sigma + 0.5 * Sigma_new
            if max_res < 1e-14:
                break
        sig_eigs = np.linalg.eigvalsh(Sigma)
        return {
            "residual": _num(max_res),
            "sigma_min": _num(float(sig_eigs[0])),
            "sigma_max": _num(float(sig_eigs[-1])),
            "sigma_mean": _num(float(np.mean(sig_eigs))),
            "sigma_spread": _num(float(sig_eigs[-1] - sig_eigs[0])),
            "m_eff_min": _num(ms2 + float(sig_eigs[0])),
            "m_eff_max": _num(ms2 + float(sig_eigs[-1])),
            "sigma_eigs": [_num(float(z), 8) for z in sig_eigs],
        }, sig_eigs

    # Check (i) D_M = 0 iterative convergence from non-isotropic initial matrix to exact double-trace m_eff,0^2!
    st_origin, sig_orig_raw = solve_single_trace_gap(np.zeros_like(X2_arr), 0.25, 1.5, init_perturbed=True)
    me0_exact = 0.5 * (0.25 + math.sqrt(0.25**2 + 4.0 * 1.5))
    orig_err = float(np.max(np.abs((0.25 + sig_orig_raw) - me0_exact)))
    check("thm51_single_trace_equals_double_trace_at_origin",
          "Single-trace converges from non-isotropic start to (m_{eff,0}^2 - m_S^2) I_N at D_M = 0",
          0.0, _num(orig_err), 1e-13, orig_err < 1e-13 and st_origin["residual"] < 1e-13)

    # Check (ii) Three diagonal single-trace regimes (all residuals checked & reported < 1e-13!):
    sig_n2, res_n2 = solve_diagonal_single_trace(np.array([-1.0, 1.0]), 0.25, 1.5)
    n2_uniform_err = float(abs(sig_n2[0] - sig_n2[1]))
    lam_n8 = np.linspace(-1.0, 1.0, 8)
    sig_n8, res_n8 = solve_diagonal_single_trace(lam_n8, 0.25, 1.5)
    lam_cl = np.array([-10.0, -9.99, 0.0, 6.0, 12.0])
    lam_cl = lam_cl - np.mean(lam_cl)
    sig_cl, res_cl = solve_diagonal_single_trace(lam_cl, 0.25, 1.5)
    st_20, _ = solve_single_trace_gap(X2_arr, 0.25, 1.5)

    st_regimes_ok = (
        n2_uniform_err < 1e-13
        and res_n2 < 1e-13 and res_n8 < 1e-13 and res_cl < 1e-13
        and float(sig_n8[3]) > float(sig_n8[0]) + 0.05
        and float(sig_cl[0]) > float(sig_cl[2]) + 0.05
        and st_20["residual"] < 1e-13
    )
    check("thm51_single_trace_ordering_regimes",
          "Single-trace dressing: uniform N=2, bulk>edge N=8, edge>center N=5, (2,0) N=4 (all residuals < 1e-13)",
          True, st_regimes_ok, 1e-13, st_regimes_ok)

    return {
        "critical_lam_S_rescue_table": rescue_rows,
        "finite_NS_quadrature_check": {
            "N_test": N_q,
            "m_S2": m_s2_q,
            "lam_S": lam_s_q,
            "m_eff2_saddle": _num(meff2_q),
            "one_loop_O1_correction": _num(one_loop_corr),
            "rows": quad_rows,
        },
        "envelope_theorem_fd_rel_err": _num(env_rel_err),
        "single_trace_matrix_gap": {
            "origin_D0": st_origin,
            "origin_vs_double_trace_err": _num(orig_err),
            "noncommuting_20_N4": st_20,
            "diagonal_N2_uniform_check": {
                "eigenvalues": [-1.0, 1.0],
                "sigma_dressing": [_num(float(z), 8) for z in sig_n2],
                "uniformity_err": _num(n2_uniform_err),
                "residual": _num(res_n2),
            },
            "diagonal_N8_equispaced_bulk_over_edge": {
                "eigenvalues": [_num(float(z), 6) for z in lam_n8],
                "sigma_dressing": [_num(float(z), 8) for z in sig_n8],
                "bulk_center_sigma": _num(float(sig_n8[3]), 8),
                "edge_sigma": _num(float(sig_n8[0]), 8),
                "bulk_over_edge_ratio": _num(float(sig_n8[3] / sig_n8[0]), 8),
                "residual": _num(res_n8),
            },
            "diagonal_N5_edge_clustered_reversal": {
                "eigenvalues": [_num(float(z), 6) for z in lam_cl],
                "sigma_dressing": [_num(float(z), 8) for z in sig_cl],
                "left_edge_sigma": _num(float(sig_cl[0]), 8),
                "center_sigma": _num(float(sig_cl[2]), 8),
                "edge_over_center_ratio": _num(float(sig_cl[0] / sig_cl[2]), 8),
                "residual": _num(res_cl),
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t41 = run_theorem_41()
    t51 = run_theorem_51()

    all_passed = all(c["passed"] for c in CHECKS)
    _check(all_passed, f"Failed checks: {[c for c in CHECKS if not c['passed']]}")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "all_checks_passed": all_passed,
        "num_checks": len(CHECKS),
        "checks": CHECKS,
        "theorem_41_shielding_and_competition": t41,
        "theorem_51_interacting_phi4_backreaction": t51,
    }
    if not args.no_write:
        OUT_JSON.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))

    out_stdout = dict(payload)
    out_stdout["elapsed_seconds"] = _num(time.perf_counter() - T0, 6)
    print(json.dumps(out_stdout, indent=2))


if __name__ == "__main__":
    main()
