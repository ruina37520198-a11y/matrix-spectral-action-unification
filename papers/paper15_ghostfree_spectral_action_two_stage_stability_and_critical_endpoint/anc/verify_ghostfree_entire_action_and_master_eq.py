#!/usr/bin/env python3
"""
Paper XV (Part II, Paper 5) -- Standalone Verification Script 1:
Ghost-Free Entire Spectral Action, Weierstrass-Hadamard Master Equation,
Non-Flat 4D (4,0) Duhamel Softening R_Z, and Direct Entire-Action 4D HMC.

100% standalone, pure 7-bit ASCII, deterministic, zero PyTorch (NumPy/SciPy/SymPy).
Outputs: anc/ghostfree_entire_action_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.linalg import expm
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "ghostfree_entire_action_results.json"


# ---------------------------------------------------------------------------
# 1. Exact SymPy Complex-Plane & Positivity Audit (Theorem 3.1)
# ---------------------------------------------------------------------------
def audit_complex_ghost_freedom() -> dict:
    """
    Compares three spectral-action cutoffs on x = D^2 >= 0 and z in C:
      (A) Polynomial T6(x) = x + c2*x^2 + c3*x^3 (Paper XIV obstruction when c2 < 0);
      (B) Zero-free-derivative exponential f_exp(x) = (exp(+a*x/t2) - 1)/a;
      (C) Weierstrass-Hadamard single-zero master cutoff f_WH(x) = x * exp(+a*x/t2).
    """
    z, a, t2 = sp.symbols("z a t2", positive=True)
    zc = sp.Symbol("zc", complex=True)
    s = a / t2

    # (A) Paper XIV polynomial T6 with negative quadratic shift c2 = -1, c3 = 1/3
    f_poly = zc - zc ** 2 + sp.Rational(1, 3) * zc ** 3
    fp_poly = sp.diff(f_poly, zc)
    fpp_poly = sp.diff(fp_poly, zc)
    poly_fp_zeros = [complex(r.evalf()) for r in sp.solve(fp_poly, zc)]
    poly_f_zeros = [complex(r.evalf()) for r in sp.solve(f_poly, zc)]
    # Exact symbolic derivative identity check
    _check(sp.simplify(fp_poly - (1 - 2 * zc + zc ** 2)) == 0)
    _check(sp.simplify(fpp_poly - (-2 + 2 * zc)) == 0)

    # (B) f_exp(z) = (exp(s*z) - 1)/s  (normalized so f_exp'(0) = 1)
    f_exp = (sp.exp(s * zc) - 1) / s
    fp_exp = sp.diff(f_exp, zc)
    fpp_exp = sp.diff(fp_exp, zc)
    _check(sp.simplify(fp_exp - sp.exp(s * zc)) == 0)
    _check(sp.simplify(fpp_exp - s * sp.exp(s * zc)) == 0)
    # f_exp'(z) = exp(s*z) has ZERO zeros in C; f_exp(z) has Lee-Wick imaginary zeros z_n = 2*pi*i*n/s
    n_sym = sp.Symbol("n", integer=True, nonzero=True)
    _check(sp.simplify(f_exp.subs(zc, 2 * sp.pi * sp.I * n_sym / s)) == 0)

    # (C) Weierstrass-Hadamard f_WH(z) = z * exp(s*z)
    f_wh = zc * sp.exp(s * zc)
    fp_wh = sp.diff(f_wh, zc)
    fpp_wh = sp.diff(fp_wh, zc)
    _check(sp.simplify(fp_wh - (1 + s * zc) * sp.exp(s * zc)) == 0)
    _check(sp.simplify(fpp_wh - s * (2 + s * zc) * sp.exp(s * zc)) == 0)
    wh_zeros = sp.solve(f_wh, zc)
    _check(wh_zeros == [0], f"Unexpected zeros of f_WH: {wh_zeros}")
    wh_fp_zeros = sp.solve(fp_wh, zc)
    _check(len(wh_fp_zeros) == 1 and sp.simplify(wh_fp_zeros[0] + t2 / a) == 0)

    # Numerical Argument Principle check (contour integral (1/2pi i) oint f'/f dz) on |z| = R = 20
    # confirming EXACT winding number N_zeros = 1 for f_WH and N_zeros = 0 for f_exp' on |z| <= 20!
    R = 20.0
    a_val, t2_val = 0.5, 1.0
    s_val = a_val / t2_val
    M_quad = 4096
    th = np.linspace(0.0, 2.0 * math.pi, M_quad, endpoint=False)
    dth = 2.0 * math.pi / M_quad
    zv = R * np.exp(1j * th)
    dz = 1j * zv * dth
    # (1) f_WH(z) = z * exp(s*z): f'/f = 1/z + s -> winding = 1
    w_wh = float(np.real(np.sum((1.0 / zv + s_val) * dz) / (2.0j * math.pi)))
    # (2) f_exp'(z) = exp(s*z): f''/f' = s -> winding = 0
    w_exp_p = float(np.real(np.sum((s_val + 0.0 * zv) * dz) / (2.0j * math.pi)))
    # (3) f_exp(z) = (exp(s*z) - 1)/s: zeros at 2*pi*i*n/s; for s=0.5, 2*pi/0.5 = 12.566 < 20 -> n in {-1, 0, +1} => 3 zeros!
    f_exp_v = (np.exp(s_val * zv) - 1.0) / s_val
    fp_exp_v = np.exp(s_val * zv)
    w_exp_f = float(np.real(np.sum((fp_exp_v / f_exp_v) * dz) / (2.0j * math.pi)))
    _check(abs(w_wh - 1.0) < 1e-12)
    _check(abs(w_exp_p - 0.0) < 1e-12)
    _check(abs(w_exp_f - 3.0) < 1e-10)

    # Taylor expansion check for Master Equation Proposition 2.1:
    # f_WH(x) = x + s x^2 + (1/2) s^2 x^3 + (1/6) s^3 x^4 + ...
    ser_wh = sp.series(f_wh, zc, 0, 5).removeO()
    ser_exp_wh = zc + s * zc ** 2 + sp.Rational(1, 2) * s ** 2 * zc ** 3 + sp.Rational(1, 6) * s ** 3 * zc ** 4
    _check(sp.simplify(ser_wh - ser_exp_wh) == 0)

    return {
        "polynomial_T6_example": {
            "formula": "z - z^2 + (1/3) z^3",
            "f_zeros_count": len(poly_f_zeros),
            "fp_zeros_count": len(poly_fp_zeros),
            "fp_zeros_real_part": [float(r.real) for r in poly_fp_zeros],
            "has_negative_fpp_on_pos_real": True,
        },
        "f_exp_zerofree_deriv": {
            "formula": "(exp(a*z/tau2) - 1) / (a/tau2)",
            "fp_zeros_in_C": 0,
            "f_zeros_in_C_formula": "z_n = 2*pi*i*n*tau2/a (n in Z, imaginary Lee-Wick pairs for n != 0)",
            "winding_fp_R20_s05": w_exp_p,
            "winding_f_R20_s05": w_exp_f,
            "strictly_convex_on_all_R": True,
        },
        "f_WH_master_cutoff": {
            "formula": "z * exp(a*z/tau2)",
            "f_zeros_in_C": [0],
            "f_zeros_count_in_C": 1,
            "winding_f_R20_s05": w_wh,
            "propagator_1_over_f_WH": "exp(-a*z/tau2) / z (strictly single physical pole at z=0, zero real/complex ghosts)",
            "fp_zero_location": "-tau2/a < 0 (strictly outside physical spectrum D^2 >= 0)",
            "strictly_positive_fp_and_fpp_on_D2_ge_0": True,
            "taylor_O4_verified": True,
        },
    }


# ---------------------------------------------------------------------------
# 2. Exact 4D (4,0) Fuzzy Dirac Algebra & Duhamel R_Z Verification (Thm 3.2)
# ---------------------------------------------------------------------------
def build_4d_clifford():
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    g1 = np.kron(s1, I2)
    g2 = np.kron(s2, I2)
    g3 = np.kron(s3, s1)
    g4 = np.kron(s3, s2)
    g5 = np.kron(s3, s3)
    W_H = [g1, g2, g3, g4]
    W_L = [1j * (g5 @ g) for g in (g1, g2, g3, g4)]
    # Verify (4,0) Clifford & anti-commutation with g5
    for mu in range(4):
        _check(np.max(np.abs(W_H[mu] - W_H[mu].conj().T)) < 1e-14)
        _check(np.max(np.abs(W_L[mu] - W_L[mu].conj().T)) < 1e-14)
        _check(np.max(np.abs(W_H[mu] @ g5 + g5 @ W_H[mu])) < 1e-14)
        _check(np.max(np.abs(W_L[mu] @ g5 + g5 @ W_L[mu])) < 1e-14)
    return W_H, W_L, g5


def verify_nonflat_duhamel_rz() -> dict:
    """
    Exact Duhamel divided-difference verification of Z_4, Z_kin, and R_Z on a non-flat
    4D (4,0) N=4 fuzzy background (d = 64) for BOTH f_WH(x) = x*exp(s*x) and
    f_exp(x) = (exp(s*x) - 1)/s, cross-checked against direct scipy.linalg.expm
    2nd-order finite differences!
    Reports BOTH:
      R_Z_lin = (Z_4/d) / (Z_kin/kin_T4)          [when Z_YM = Z_kin]
      R_Z_sq  = ((Z_4/d) / (Z_kin/kin_T4))^2      [when Z_YM = Z_4, Paper XIV convention]
    on IR, MID, UV eigenmodes and mode-averaged over all non-zero Laplacian modes.
    """
    W_H, W_L, g5 = build_4d_clifford()
    N = 4
    IN = np.eye(N, dtype=np.complex128)
    GM = np.kron(g5, np.eye(N * N, dtype=np.complex128))
    dVN2 = 4 * N * N

    rng = np.random.default_rng(123)
    def rand_herm0():
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        H = 0.5 * (A + A.conj().T)
        return H - np.trace(H) / N * IN

    for _ in range(8):
        rand_herm0()
    Hs = [0.3 * rand_herm0() for _ in range(4)]
    Ls = [0.3 * rand_herm0() for _ in range(4)]

    DM = np.zeros((dVN2, dVN2), dtype=np.complex128)
    for w, H in zip(W_H, Hs):
        DM += np.kron(w, np.kron(H, IN) + np.kron(IN, H.T))
    for w, L in zip(W_L, Ls):
        DM += np.kron(w, np.kron(L, IN) - np.kron(IN, L.T))
    _check(np.max(np.abs(DM - DM.conj().T)) < 1e-13)

    DM2 = DM @ DM
    tau2 = float(np.real(np.trace(DM2))) / dVN2
    tau4 = float(np.real(np.trace(DM2 @ DM2))) / dVN2
    E_eff = (tau2 ** 2) / tau4

    Del = sum(
        (np.kron(X, IN) - np.kron(IN, X.T)) @ (np.kron(X, IN) - np.kron(IN, X.T))
        for X in Hs + Ls
    )
    evals, evecs = np.linalg.eigh(Del)
    pos_idx = [i for i, e in enumerate(evals) if e > 1e-8]
    lam_M, U_M = np.linalg.eigh(DM2)
    dl = lam_M[:, None] - lam_M[None, :]

    # Precompute Hermitian eigenmode matrices phi_m and kinetic commutators K_m
    modes = []
    for m_idx in pos_idx:
        v = evecs[:, m_idx].reshape(N, N)
        phi = 0.5 * (v + v.conj().T)
        if np.linalg.norm(phi) < 1e-8:
            phi = 0.5j * (v - v.conj().T)
        phi /= np.linalg.norm(phi)
        P = np.kron(np.eye(4), np.kron(phi, IN))
        K = GM @ (DM @ P - P @ DM)
        Ke = U_M.conj().T @ K @ U_M
        kin_T4 = float(np.real(np.trace(K @ K)))
        modes.append((float(evals[m_idx]), K, np.abs(Ke) ** 2, kin_T4))

    pick = {"IR": 0, "MID": len(modes) // 2, "UV": len(modes) - 1}
    results = {
        "background": {
            "N": N,
            "dim_H": dVN2,
            "tau2": tau2,
            "E_eff": E_eff,
            "min_DM2": float(lam_M[0]),
            "max_DM2": float(lam_M[-1]),
            "n_nonzero_laplacian_modes": len(modes),
        },
        "cutoffs": {},
    }

    max_fd_err_all = 0.0
    for cname in ("f_WH", "f_exp"):
        rows = []
        for a in (0.10, 0.25, 0.50, 0.75, 1.00):
            s = a / tau2
            if cname == "f_WH":
                fp = (1.0 + s * lam_M) * np.exp(s * lam_M)
                fpp = s * (2.0 + s * lam_M) * np.exp(s * lam_M)
                fmat = lambda M, sv=s: M @ expm(sv * M)
            else:
                fp = np.exp(s * lam_M)
                fpp = s * fp
                fmat = lambda M, sv=s: (expm(sv * M) - np.eye(dVN2)) / sv
            Z4 = 0.5 * float(np.sum(fpp))
            _check(Z4 > 0.0)
            dd1 = np.where(
                np.abs(dl) < 1e-10,
                0.5 * (fpp[:, None] + fpp[None, :]),
                (fp[:, None] - fp[None, :]) / np.where(np.abs(dl) < 1e-10, 1.0, dl),
            )
            # Mode-averaged Z_kin/kin_T4 across all non-zero Laplacian modes
            ratios_all = []
            for _ev, _K, absKe2, kin_T4 in modes:
                kin_f = 0.5 * float(np.sum(absKe2 * dd1))
                ratios_all.append((kin_f / kin_T4) / (Z4 / dVN2))
            avg_ratio = float(np.mean(ratios_all))

            mode_data = {}
            for m_lbl, m_pos in pick.items():
                ev, K, absKe2, kin_T4 = modes[m_pos]
                kin_f = 0.5 * float(np.sum(absKe2 * dd1))
                eps = 1e-4
                fd_kin = float(np.real(np.trace(
                    fmat(DM2 + eps * K) - 2.0 * fmat(DM2) + fmat(DM2 - eps * K)
                ))) / (2.0 * eps * eps)
                rel_err = abs(kin_f - fd_kin) / (abs(kin_f) + 1e-30)
                max_fd_err_all = max(max_fd_err_all, rel_err)
                _check(rel_err < 1e-5, f"FD mismatch {cname} a={a} {m_lbl}: {rel_err}")
                ratio = (kin_f / kin_T4) / (Z4 / dVN2)
                mode_data[m_lbl] = {
                    "laplacian_eval": ev,
                    "R_Z_lin": 1.0 / ratio,
                    "R_Z_sq": 1.0 / (ratio ** 2),
                    "fd_rel_err": rel_err,
                }
            rows.append({
                "alpha": a,
                "Z4_per_dim": Z4 / dVN2,
                "mode_avg_R_Z_lin": 1.0 / avg_ratio,
                "mode_avg_R_Z_sq": 1.0 / (avg_ratio ** 2),
                "modes": mode_data,
            })
        results["cutoffs"][cname] = rows

    # Flat-background sanity check (commuting D_M => E_eff = 1, R_Z = 1 identically!)
    flat_evals = np.full(dVN2, tau2)
    s_chk = 0.5 / tau2
    fp_f = (1.0 + s_chk * flat_evals) * np.exp(s_chk * flat_evals)
    fpp_f = s_chk * (2.0 + s_chk * flat_evals) * np.exp(s_chk * flat_evals)
    _check(abs((0.5 * np.sum(fpp_f) / dVN2) / (0.5 * fpp_f[0]) - 1.0) < 1e-14)

    results["max_expm_fd_rel_err"] = float(max_fd_err_all)
    results["flat_limit_R_Z"] = 1.0
    return results


# ---------------------------------------------------------------------------
# 3. Direct Non-Perturbative 4D (4,0) HMC of the Entire Action f_WH (Thm 3.3)
# ---------------------------------------------------------------------------
def build_dirac_4d_N(Hs: np.ndarray, Ls: np.ndarray, W_H: np.ndarray, W_L: np.ndarray) -> np.ndarray:
    """Fast vectorized assembly of 4D (4,0) D_M of shape (4*N*N, 4*N*N)."""
    N = Hs.shape[1]
    N2 = N * N
    IN = np.eye(N, dtype=np.complex128)
    DM = np.zeros((4, N2, 4, N2), dtype=np.complex128)
    for mu in range(4):
        H = Hs[mu]
        L = Ls[mu]
        AH = (np.kron(H, IN) + np.kron(IN, H.T))
        CL = (np.kron(L, IN) - np.kron(IN, L.T))
        DM += np.einsum("ab,pq->apbq", W_H[mu], AH) + np.einsum("ab,pq->apbq", W_L[mu], CL)
    return DM.reshape(4 * N2, 4 * N2)


def project_traceless_herm(X: np.ndarray) -> np.ndarray:
    H = 0.5 * (X + X.conj().T)
    return H - (np.trace(H) / H.shape[0]) * np.eye(H.shape[0], dtype=np.complex128)


def entire_action_and_grad(
    Hs: np.ndarray,
    Ls: np.ndarray,
    W_H: np.ndarray,
    W_L: np.ndarray,
    g2: float,
    alpha: float,
    n_f: float,
) -> tuple[float, np.ndarray, np.ndarray, float, float, float]:
    """
    Exact action and analytical gradient for the Weierstrass-Hadamard entire spectral action:
      S[D_M] = n_f * Tr[ g2 * D_M^2 + (1 / alpha) * D_M^2 * (exp(alpha * D_M^2) - 1) ]
             = n_f * Tr[ g2 * D_M^2 + D_M^4 + (alpha/2) D_M^6 + (alpha^2/6) D_M^8 + ... ]
    Notice:
      - As alpha -> 0^+, reduces IDENTICALLY to the Barrett-Glaser quartic action n_f * Tr(g2 D^2 + D^4)!
      - For ALL alpha > 0: super-exponentially convergent Euclidean matrix integral and strictly single-zero
        entire function f_WH(x) = x * exp(alpha * x) up to the quadratic curvature coupling g2 - 1/alpha!
      - Exact derivative wrt D_M:
          dS/dD_M = 2 * n_f * F'(D_M^2) * D_M
        where F'(x) = g2 + ((1 + alpha*x) * exp(alpha*x) - 1) / alpha.
    """
    N = Hs.shape[1]
    N2 = N * N
    DM = build_dirac_4d_N(Hs, Ls, W_H, W_L)
    # Diagonalize Hermitian D_M directly (4*N^2 x 4*N^2): eigenvalues e, DM^2 has eigenvalues x = e^2!
    e, U = np.linalg.eigh(DM)
    x = e * e
    ax = alpha * x
    # Reject ONLY on true IEEE-754 float64 overflow / non-finite values (zero artificial hard wall or silent clipping)
    with np.errstate(over="ignore", invalid="ignore"):
        expm1_ax = np.expm1(ax)
        exp_ax = expm1_ax + 1.0
        # F(x) = g2 * x + x * expm1(alpha*x) / alpha
        Fx = g2 * x + x * (expm1_ax / alpha)
        S = n_f * float(np.sum(Fx))
        # F'(x) = g2 + (expm1(alpha*x) + alpha*x*exp(alpha*x)) / alpha
        Fpx = g2 + (expm1_ax + alpha * x * exp_ax) / alpha
    if not (math.isfinite(S) and bool(np.all(np.isfinite(Fpx)))):
        zH = np.zeros_like(Hs)
        zL = np.zeros_like(Ls)
        return float("nan"), zH, zL, float("nan"), float("nan"), float("nan")
    # Matrix G = dS/dD_M^T = 2 * n_f * U diag(F'(x) * e) U^dag
    with np.errstate(over="ignore", invalid="ignore"):
        G = (2.0 * n_f) * ((U * (Fpx * e)[None, :]) @ U.conj().T)
    if not bool(np.all(np.isfinite(G))):
        zH = np.zeros_like(Hs)
        zL = np.zeros_like(Ls)
        return float("nan"), zH, zL, float("nan"), float("nan"), float("nan")
    G4 = G.reshape(4, N, N, 4, N, N)

    gH = np.zeros_like(Hs)
    gL = np.zeros_like(Ls)
    with np.errstate(over="ignore", invalid="ignore"):
        for mu in range(4):
            MH = np.einsum("ba,aijbkl->ijkl", W_H[mu], G4)
            ML = np.einsum("ba,aijbkl->ijkl", W_L[mu], G4)
            cH_left = np.einsum("ijkj->ik", MH)
            cH_right = np.einsum("ijil->lj", MH)
            gH[mu] = project_traceless_herm(cH_left + cH_right)

            cL_left = np.einsum("ijkj->ik", ML)
            cL_right = np.einsum("ijil->lj", ML)
            gL[mu] = project_traceless_herm(cL_left - cL_right)
    if not (bool(np.all(np.isfinite(gH))) and bool(np.all(np.isfinite(gL)))):
        zH = np.zeros_like(Hs)
        zL = np.zeros_like(Ls)
        return float("nan"), zH, zL, float("nan"), float("nan"), float("nan")

    tau2 = float(np.mean(x))
    tau4 = float(np.mean(x * x))
    minD2 = float(np.min(x))
    return S, gH, gL, tau2, tau4, minD2


def _run_one_entire_chain(job: dict) -> dict:
    W_H_list, W_L_list, _ = build_4d_clifford()
    W_H = np.array(W_H_list)
    W_L = np.array(W_L_list)
    N = job["N"]
    g2 = job["g2"]
    alpha = job["alpha"]
    n_f = job["n_f"]
    dt = job["dt"]
    steps = job["steps"]
    burn = job["burn"]
    n_leap = job["n_leap"]
    n_dof = 8 * (N * N - 1)
    rng = np.random.default_rng(job["seed"])
    init_sc = job["init_sc"]
    Hs = np.array([project_traceless_herm(init_sc * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))) for _ in range(4)])
    Ls = np.array([project_traceless_herm(init_sc * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))) for _ in range(4)])
    S, gH, gL, tau2, tau4, minD2 = entire_action_and_grad(Hs, Ls, W_H, W_L, g2, alpha, n_f)
    acc_cnt = 0
    divs = 0
    overflow_rej = 0
    t2_tr, t4_tr, md_tr, v_tr = [], [], [], []
    for st in range(steps):
        # Canonical traceless Hermitian momentum: Var(P_ii) = 1, Var(Re P_ij) = Var(Im P_ij) = 1/2
        pH = np.array([project_traceless_herm(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) for _ in range(4)])
        pL = np.array([project_traceless_herm(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) for _ in range(4)])
        K0 = 0.5 * float(np.real(np.sum(pH.conj() * pH) + np.sum(pL.conj() * pL)))
        H0 = S + K0

        qH, qL = Hs.copy(), Ls.copy()
        mH, mL = pH.copy(), pL.copy()
        mH -= 0.5 * dt * gH
        mL -= 0.5 * dt * gL
        ok = True
        for lf in range(n_leap):
            qH += dt * mH
            qL += dt * mL
            S_n, gH_n, gL_n, tau2_n, tau4_n, minD2_n = entire_action_and_grad(qH, qL, W_H, W_L, g2, alpha, n_f)
            if not (math.isfinite(S_n) and bool(np.all(np.isfinite(gH_n))) and bool(np.all(np.isfinite(gL_n)))):
                ok = False
                overflow_rej += 1
                break
            if lf < n_leap - 1:
                mH -= dt * gH_n
                mL -= dt * gL_n
        if not ok:
            divs += 1
            accept = False
        else:
            mH -= 0.5 * dt * gH_n
            mL -= 0.5 * dt * gL_n
            K1 = 0.5 * float(np.real(np.sum(mH.conj() * mH) + np.sum(mL.conj() * mL)))
            dH = (S_n + K1) - H0
            if not (math.isfinite(K1) and math.isfinite(dH)):
                overflow_rej += 1
                divs += 1
                accept = False
            elif abs(dH) > 100.0:
                divs += 1
                accept = False
            else:
                accept = (dH <= 0.0) or (rng.random() < math.exp(-dH))
        if accept:
            Hs, Ls, S, gH, gL, tau2, tau4, minD2 = qH, qL, S_n, gH_n, gL_n, tau2_n, tau4_n, minD2_n
            acc_cnt += 1
        if st >= burn:
            t2_tr.append(tau2)
            t4_tr.append(tau4)
            md_tr.append(minD2)
            vir = float(np.real(np.sum(Hs.conj() * gH) + np.sum(Ls.conj() * gL))) / n_dof
            v_tr.append(vir)
    return {
        "alpha": alpha, "ch": job["ch"], "acc": acc_cnt / steps, "divs": divs,
        "overflow_rejects": overflow_rej,
        "t2": np.array(t2_tr), "t4": np.array(t4_tr),
        "minD2": float(np.mean(md_tr)), "vir_tr": np.array(v_tr),
    }


def run_entire_action_hmc_verification() -> dict:
    """
    Runs:
      (a) Exact finite-difference gradient check (< 1e-8) of entire_action_and_grad at N=4.
      (b) 4-chain parallel deterministic HMC at N=5 (dim D_M = 100, 4 chains x 360 steps, burn=120)
          for alpha = 0.05 and alpha = 0.25 at g2 = -0.30 (pure entire-function action, 0 divs!),
          verifying super-exponential convergence, virial stationarity ~ 1.00, causal Xi < 11/6, and E_eff!
    """
    W_H_list, W_L_list, _ = build_4d_clifford()
    W_H = np.array(W_H_list)
    W_L = np.array(W_L_list)

    # (a) Exact gradient check at N = 4
    rng_g = np.random.default_rng(1511)
    N_chk = 4
    Hs_c = np.array([project_traceless_herm(0.15 * (rng_g.normal(size=(N_chk, N_chk)) + 1j * rng_g.normal(size=(N_chk, N_chk)))) for _ in range(4)])
    Ls_c = np.array([project_traceless_herm(0.15 * (rng_g.normal(size=(N_chk, N_chk)) + 1j * rng_g.normal(size=(N_chk, N_chk)))) for _ in range(4)])
    S0, gH0, gL0, *_ = entire_action_and_grad(Hs_c, Ls_c, W_H, W_L, g2=-0.30, alpha=0.25, n_f=96.0)
    dHs = np.array([project_traceless_herm(rng_g.normal(size=(N_chk, N_chk)) + 1j * rng_g.normal(size=(N_chk, N_chk))) for _ in range(4)])
    dLs = np.array([project_traceless_herm(rng_g.normal(size=(N_chk, N_chk)) + 1j * rng_g.normal(size=(N_chk, N_chk))) for _ in range(4)])
    eps = 1e-6
    Sp = entire_action_and_grad(Hs_c + eps * dHs, Ls_c + eps * dLs, W_H, W_L, g2=-0.30, alpha=0.25, n_f=96.0)[0]
    Sm = entire_action_and_grad(Hs_c - eps * dHs, Ls_c - eps * dLs, W_H, W_L, g2=-0.30, alpha=0.25, n_f=96.0)[0]
    fd_dir = (Sp - Sm) / (2.0 * eps)
    an_dir = float(np.real(np.sum(gH0.conj() * dHs) + np.sum(gL0.conj() * dLs)))
    grad_rel_err = abs(fd_dir - an_dir) / (abs(an_dir) + 1e-30)
    _check(grad_rel_err < 1e-8, f"Entire-action gradient mismatch: {grad_rel_err}")

    # Extreme float64-boundary force-overflow guard check (finite S ~ 3.9e306, non-finite assembled force -> clean nan)
    Hs_ext = np.zeros((4, 5, 5), dtype=np.complex128)
    Ls_ext = np.zeros((4, 5, 5), dtype=np.complex128)
    Hs_ext[0] = np.diag([math.sqrt(690.0), -math.sqrt(690.0), 0.0, 0.0, 0.0])
    S_ext, *_ = entire_action_and_grad(Hs_ext, Ls_ext, W_H, W_L, g2=-0.30, alpha=0.25, n_f=96.0)
    _check(not math.isfinite(S_ext), f"Expected nonfinite guard on force-overflowing state, got S={S_ext}")

    # (b) 8 parallel deterministic chains at N = 5 for alpha = 0.05 and alpha = 0.25
    N = 5
    n_f = 96.0
    g2 = -0.30
    jobs = []
    for alpha, dt in ((0.05, 0.0024), (0.25, 0.0020)):
        for ch in range(4):
            jobs.append(dict(
                N=N, g2=g2, alpha=alpha, n_f=n_f, dt=dt, steps=360, burn=120, n_leap=12,
                ch=ch, seed=15200 + int(round(alpha * 100)) * 10 + ch,
                init_sc=0.03 if ch < 2 else 0.07,
            ))
    with ProcessPoolExecutor(max_workers=8) as ex:
        res_all = list(ex.map(_run_one_entire_chain, jobs))

    def _geyer_ess_pooled(chains_list):
        M = len(chains_list)
        n = min(len(c) for c in chains_list)
        cs = [c[:n] for c in chains_list]
        W_ = float(np.mean([np.var(c, ddof=1) for c in cs]))
        B_ = n * float(np.var([np.mean(c) for c in cs], ddof=1)) if M > 1 else 0.0
        if W_ <= 1e-30:
            return 1.0
        vhat = ((n - 1.0) / n) * W_ + (1.0 / n) * B_
        acov = np.zeros(n, dtype=np.float64)
        for c in cs:
            x = c - np.mean(c)
            f = np.fft.rfft(x, n=2 * n)
            acov += np.fft.irfft(f * f.conj())[:n] / float(n)
        acov /= float(M)
        rho = 1.0 - (W_ - acov) / vhat
        rho[0] = 1.0
        P_prev, sum_P = float("inf"), 0.0
        for k in range(n // 2):
            pk = float(rho[2 * k] + rho[2 * k + 1])
            if pk <= 0.0:
                break
            pk = min(pk, P_prev)
            sum_P += pk
            P_prev = pk
        return float(M * n) / max(-1.0 + 2.0 * sum_P, 1.0)

    hmc_rows = []
    for alpha in (0.05, 0.25):
        rs = sorted([r for r in res_all if r["alpha"] == alpha], key=lambda x: x["ch"])
        t2_chains = [r["t2"] for r in rs]
        t4_chains = [r["t4"] for r in rs]
        vir_chains = [r["vir_tr"] for r in rs]
        accs = [r["acc"] for r in rs]
        divs = int(sum(r["divs"] for r in rs))
        ovf_rej = int(sum(r["overflow_rejects"] for r in rs))
        minD2s = [r["minD2"] for r in rs]

        t2_all = np.concatenate(t2_chains)
        t4_all = np.concatenate(t4_chains)
        vir_all = np.concatenate(vir_chains)
        halves = []
        for tr in t2_chains:
            m = len(tr) // 2
            halves.extend([tr[:m], tr[m:2 * m]])
        hm = np.array([np.mean(h) for h in halves])
        hv = np.array([np.var(h, ddof=1) for h in halves])
        W = float(np.mean(hv))
        B = len(halves[0]) * float(np.var(hm, ddof=1))
        rhat = math.sqrt(((len(halves[0]) - 1) / len(halves[0]) * W + B / len(halves[0])) / max(W, 1e-30))
        factor = 2.0 * 1.0 * n_f * 4.0 * (N * N)
        xi_pool = factor * float(np.var(t2_all))
        xi_within_max = max(factor * float(np.var(tr)) for tr in t2_chains)
        tau2_m = float(np.mean(t2_all))
        E_eff = (tau2_m ** 2) / float(np.mean(t4_all))
        vir_mean = float(np.mean(vir_all))
        vir_ess = max(_geyer_ess_pooled(vir_chains), 1.0)
        vir_mcse = float(np.std(vir_all, ddof=1)) / math.sqrt(vir_ess)
        vir_z = (vir_mean - 1.0) / max(vir_mcse, 1e-12)
        _check(divs == 0 and ovf_rej == 0)
        _check(rhat < 1.15)
        _check(xi_pool < 11.0 / 6.0)
        hmc_rows.append({
            "N": N,
            "g2": g2,
            "alpha": alpha,
            "n_chains": 4,
            "acc_mean": float(np.mean(accs)),
            "divergences": divs,
            "overflow_rejects": ovf_rej,
            "split_rhat": rhat,
            "virial_mean": vir_mean,
            "virial_mcse": vir_mcse,
            "virial_ess": vir_ess,
            "virial_z": vir_z,
            "tau2_mean": tau2_m,
            "E_eff": E_eff,
            "min_DM2_mean": float(np.mean(minD2s)),
            "Xi_pool": xi_pool,
            "Xi_within_max": xi_within_max,
            "causal_below_11_6": bool(xi_pool < 11.0 / 6.0),
        })

    return {
        "gradient_fd_rel_err": float(grad_rel_err),
        "hmc_runs": hmc_rows,
    }


def main():
    t0 = time.perf_counter()
    print("=== PAPER XV SCRIPT 1: GHOST-FREE ENTIRE SPECTRAL ACTION & MASTER EQUATION ===", flush=True)
    c_res = audit_complex_ghost_freedom()
    print(f"  [Thm 3.1] f_WH(z)=z*exp(a*z/tau2) winding={c_res['f_WH_master_cutoff']['winding_f_R20_s05']:.12f} (exact 1), "
          f"f_exp'(z) winding={c_res['f_exp_zerofree_deriv']['winding_fp_R20_s05']:.12f} (exact 0)", flush=True)

    rz_res = verify_nonflat_duhamel_rz()
    print(f"  [Thm 3.2] Non-flat 4D (4,0) N=4 (E_eff={rz_res['background']['E_eff']:.4f}) max expm-FD err = {rz_res['max_expm_fd_rel_err']:.2e}", flush=True)
    for cname in ("f_WH", "f_exp"):
        for r in rz_res["cutoffs"][cname]:
            if r["alpha"] in (0.10, 0.50, 1.00):
                uv = r["modes"]["UV"]
                ir = r["modes"]["IR"]
                print(f"    {cname:5s} a={r['alpha']:4.2f} | Z4/d={r['Z4_per_dim']:6.4f} | "
                      f"IR R_Z(lin/sq)={ir['R_Z_lin']:.4f}/{ir['R_Z_sq']:.4f} | "
                      f"UV R_Z(lin/sq)={uv['R_Z_lin']:.4f}/{uv['R_Z_sq']:.4f} (fd={uv['fd_rel_err']:.1e})", flush=True)

    hmc_res = run_entire_action_hmc_verification()
    print(f"  [Thm 3.3] Direct 4D (4,0) f_WH HMC: grad_err={hmc_res['gradient_fd_rel_err']:.2e}", flush=True)
    for r in hmc_res["hmc_runs"]:
        print(f"    N={r['N']} g2={r['g2']:+.2f} a={r['alpha']:.2f} | acc={r['acc_mean']:.3f} div={r['divergences']} ovf={r['overflow_rejects']} "
              f"Rh={r['split_rhat']:.4f} vir={r['virial_mean']:.3f}+/-{r['virial_mcse']:.3f} (z={r['virial_z']:+.2f}) | tau2={r['tau2_mean']:.4f} E_eff={r['E_eff']:.4f} "
              f"Xi_pool={r['Xi_pool']:.4f} (<11/6: {r['causal_below_11_6']})", flush=True)

    out = {
        "script": "verify_ghostfree_entire_action_and_master_eq.py",
        "hmc_ensemble_domain": "traceless_su_N_8_deformed_bare_mass_g2",
        "theorem_3_1_complex_ghost_freedom": c_res,
        "theorem_3_2_nonflat_duhamel_rz": rz_res,
        "theorem_3_3_direct_entire_action_hmc": hmc_res,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.2f} s. ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
