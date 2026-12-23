#!/usr/bin/env python3
"""
Paper XVIII -- Standalone Verification Script 1:
First-Principles All-Orders Non-Polynomial Fluctuation-Dissipation Theorem,
Pure 6-Symbol Master-Action 4D (4,0) WH-HMC (Zero Bare g_2 Parameter),
Deformed Geometric WH-HMC Finite-N Convergence (N = 4..7), and Ensemble-Averaged
Duhamel Kinetic-Quartic Ratios R_Z(IR, avg, UV).

100% standalone, pure 7-bit ASCII, LF, bit-for-bit deterministic, zero PyTorch (NumPy/SciPy/SymPy).
Usage: PYTHONHASHSEED=0 python -B verify_pure_master_entire_fd_and_rz_hmc.py
Outputs: pure_master_entire_fd_and_rz_hmc_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm as sp_norm, rankdata
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "pure_master_entire_fd_and_rz_hmc_results.json"
XI_CAUSAL_CEILING = 11.0 / 6.0


def _num(x: float | None, sig: int = 8):
    if x is None:
        return None
    xf = float(x)
    if not math.isfinite(xf):
        return None
    if xf == 0.0:
        return 0.0
    return float(f"{xf:.{sig}g}")


# ---------------------------------------------------------------------------
# 1. Exact SymPy Proof of All-Orders Non-Polynomial FD & R_Z Factorization
# ---------------------------------------------------------------------------
def verify_all_orders_nonpoly_fd_sympy() -> dict:
    """
    Theorem 2.1 (All-Orders Non-Polynomial Fluctuation-Dissipation & R_Z Factorization):
    For D = D_M x 1_F + gamma_M x D_F with {D_M, gamma_M} = 0, gamma_M^2 = 1_M,
    D^2 = D_M^2 x 1_F + 1_M x D_F^2 has exact commuting summands, so for ANY entire
    function F(X):
      S[D_M, D_F] = Tr_{M x F} F(D^2) = S_0[D_M] + O_1[D_M] Tr_F(D_F^2) + O_2[D_M] Tr_F(D_F^4) + O(D_F^6),
      where O_1 = Tr_M F'(D_M^2), O_2 = (1/2) Tr_M F''(D_M^2).
    Integrating out D_M with weight exp(-S_0[D_M]), S_0 = N_F Tr_M F(D_M^2), gives to O(D_F^4):
      V_4(D_F) = <O_2>_0 Tr_F(D_F^4) - (1/2) Var_0(O_1) (Tr_F(D_F^2))^2
               = <O_2>_0 [ Tr_F(D_F^4) - (Xi_entire / N_F) (Tr_F(D_F^2))^2 ],
    with exact all-orders FD parameter:
      Xi_entire = N_F * Var_0(O_1) / (2 <O_2>_0) = N_F * Var_0(Tr_M F'(D_M^2)) / <Tr_M F''(D_M^2)>_0.
    Under canonical scalar normalization A_kin = d_M <Z_kin>, gauge normalization A_YM = 1/(16 g_X^2),
    and quartic prefactor A_4 = <O_2>_0 = d_M <Z_4>, the dimensionless ratio R_Z = A_YM A_4 / A_kin^2
    factors out of BOTH single-trace and double-trace terms identically:
      V_4^{can}(M_X) = R_Z * [ V_{4,cl}^{flat}(g_X) - (Xi_entire g_X^2 / 24) ||phi||_{188}^4 ],
    preserving the exact positivity ceiling Xi_entire < 11/6 for every R_Z > 0.
    Also proves exact single-parameter rescaling of the pure 6-symbol master action:
      S_0 = N_F Tr_M( D_M^2 exp(alpha D_M^2 / Lambda^2) ) = kappa Tr_M( y exp(y) ),
      y = (alpha / Lambda^2) D_M^2,  kappa = N_F Lambda^2 / alpha,
      => Xi_entire^{pure}(kappa) = kappa * Var_0(Sum (1+y_i) e^{y_i}) / <Sum (2+y_i) e^{y_i}>_0.
    """
    x, y, a, Lam, NF, g2, g4, dM, v_t2 = sp.symbols(
        "x y alpha Lambda N_F g_2 g_4 d_M Var_tau2", positive=True
    )
    # 1a. Verify exact Taylor expansion of F(x + y) through O(y^2) for generic smooth F:
    F = sp.Function("F")
    ser = sp.series(F(x + y), y, 0, 3).removeO()
    expected_ser = F(x) + sp.diff(F(x), x) * y + sp.Rational(1, 2) * sp.diff(F(x), x, 2) * y ** 2
    _check(sp.simplify(ser - expected_ser) == 0)

    # 1b. Verify exact reduction to Paper XIV quartic formula F(x) = g_2 x + g_4 x^2:
    F_q = g2 * x + g4 * x ** 2
    Fp_q = sp.diff(F_q, x)
    Fpp_q = sp.diff(F_q, x, 2)
    # O_1 = g_2 dM + 2 g_4 dM tau_2 => Var(O_1) = (2 g_4 dM)^2 Var(tau_2), <Tr F''> = 2 g_4 dM:
    Xi_q_from_entire = sp.simplify(NF * ((2 * g4 * dM) ** 2 * v_t2) / (2 * g4 * dM))
    _check(sp.simplify(Xi_q_from_entire - 2 * g4 * NF * dM * v_t2) == 0)

    # 1c. Verify exact canonical R_Z factorization on BOTH single-trace and double-trace terms:
    A_kin, A_YM, A_4, R_Z_lbl, gX, tr2_can, tr4_can, Xi_e = sp.symbols(
        "A_kin A_YM A_4 R_Z g_X tr2_can tr4_can Xi_entire", positive=True
    )
    # Canonical rescaling: D_F = (1 / sqrt(16 A_kin)) * D_F^{can} (matches Paper XIV when A_kin = A_YM = 1/(16 g_X^2))
    # => Tr_F(D_F^2) = tr2_can / (16 A_kin), Tr_F(D_F^4) = tr4_can / (16 A_kin)^2
    V4_raw = A_4 * (tr4_can / (16 * A_kin) ** 2 - (Xi_e / NF) * (tr2_can / (16 * A_kin)) ** 2)
    V4_with_RZ = sp.simplify(V4_raw.subs(A_4, R_Z_lbl * A_kin ** 2 / A_YM))
    V4_sub = sp.simplify(V4_with_RZ.subs(A_YM, 1 / (16 * gX ** 2)))
    _check(sp.simplify(V4_sub - R_Z_lbl * (gX ** 2 / 16) * (tr4_can - (Xi_e / NF) * tr2_can ** 2)) == 0)

    # 1d. Verify exact single-parameter kappa = N_F Lambda^2 / alpha rescaling of pure 6-symbol master action:
    #     With F_pure(x) = x * exp(alpha * x / Lambda^2) and y = (alpha / Lambda^2) * x,
    #     N_F * F_pure(x) = (N_F * Lambda^2 / alpha) * y * exp(y) = kappa * y * exp(y),
    #     F_pure'(x) = (1 + y) * exp(y),  F_pure''(x) = (alpha / Lambda^2) * (2 + y) * exp(y).
    F_p = x * sp.exp(a * x / Lam ** 2)
    Fp_p = sp.simplify(sp.diff(F_p, x).subs(x, Lam ** 2 * y / a))
    Fpp_p = sp.simplify(sp.diff(F_p, x, 2).subs(x, Lam ** 2 * y / a))
    _check(sp.simplify(Fp_p - (1 + y) * sp.exp(y)) == 0)
    _check(sp.simplify(Fpp_p - (a / Lam ** 2) * (2 + y) * sp.exp(y)) == 0)
    # Therefore N_F * Var(Sum F_pure') / <Sum F_pure''> = kappa * Var(Sum (1+y) e^y) / <Sum (2+y) e^y>:
    var_o1, mean_o2 = sp.symbols("Var_O1y Mean_O2y", positive=True)
    Xi_pure_ratio = sp.simplify(NF * var_o1 / ((a / Lam ** 2) * mean_o2))
    kappa_sym = NF * Lam ** 2 / a
    _check(sp.simplify(Xi_pure_ratio - kappa_sym * var_o1 / mean_o2) == 0)

    # 1e. Verify 1D numerical check of exact cumulant matching vs direct partition function quadrature!
    #     Take 1D toy x = u^2 (u in R) with S_0(u) = kappa * u^2 * exp(u^2) and perturbation S(u, eps) = F(u^2 + eps):
    #     Direct -ln <exp(-(F(u^2+eps) - F(u^2)))> vs Taylor c_1 eps + (1/2)(<F''> - Var(F')) eps^2!
    from scipy.integrate import quad
    kap_t = 0.30
    Z0, _ = quad(lambda u: math.exp(-kap_t * (u * u) * math.exp(u * u)), -4.0, 4.0, epsabs=1e-13, epsrel=1e-13)
    m_Fp, _ = quad(lambda u: ((1.0 + u*u) * math.exp(u*u)) * math.exp(-kap_t*(u*u)*math.exp(u*u)), -4.0, 4.0, epsabs=1e-13, epsrel=1e-13)
    m_Fp /= Z0
    m_Fp2, _ = quad(lambda u: (((1.0 + u*u) * math.exp(u*u))**2) * math.exp(-kap_t*(u*u)*math.exp(u*u)), -4.0, 4.0, epsabs=1e-13, epsrel=1e-13)
    m_Fp2 /= Z0
    m_Fpp, _ = quad(lambda u: ((2.0 + u*u) * math.exp(u*u)) * math.exp(-kap_t*(u*u)*math.exp(u*u)), -4.0, 4.0, epsabs=1e-13, epsrel=1e-13)
    m_Fpp /= Z0
    var_Fp = m_Fp2 - m_Fp ** 2
    def V_eff_1d(eps_v: float) -> float:
        Z_e, _ = quad(lambda u: math.exp(-kap_t * (u*u + eps_v) * math.exp(u*u + eps_v)), -4.0, 4.0, epsabs=1e-13, epsrel=1e-13)
        return -math.log(Z_e / Z0)
    h = 1e-4
    v0 = 0.0
    vp, vm = V_eff_1d(h), V_eff_1d(-h)
    fd1 = (vp - vm) / (2.0 * h)
    fd2 = (vp - 2.0 * v0 + vm) / (h * h)
    an1 = kap_t * m_Fp
    an2 = kap_t * m_Fpp - (kap_t ** 2) * var_Fp
    toy_fd1_err = abs(fd1 - an1) / abs(an1)
    toy_fd2_err = abs(fd2 - an2) / abs(an2)
    _check(toy_fd1_err < 1e-7 and toy_fd2_err < 1e-6)

    return {
        "taylor_commuting_D2_exact": True,
        "quartic_limit_matches_paper14_exact": True,
        "canonical_RZ_factorization_both_terms_exact": True,
        "pure_6symbol_single_param_kappa_rescaling_exact": True,
        "toy_1d_cumulant_fd1_rel_err": _num(toy_fd1_err, 4),
        "toy_1d_cumulant_fd2_rel_err": _num(toy_fd2_err, 4),
        "formula_Xi_entire": "N_F * Var_0(Tr_M F'(D_M^2)) / <Tr_M F''(D_M^2)>_0",
        "formula_pure_6sym": "kappa * Var_0(Sum (1+y_i) e^{y_i}) / <Sum (2+y_i) e^{y_i}>_0, kappa = N_F Lambda^2 / alpha",
    }


# ---------------------------------------------------------------------------
# 2. Exact 4D (4,0) Fuzzy Dirac Operator, Entire-Action HMC & Duhamel R_Z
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
    W_H = np.array([g1, g2, g3, g4], dtype=np.complex128)
    W_L = np.array([1j * (g5 @ g) for g in (g1, g2, g3, g4)], dtype=np.complex128)
    return W_H, W_L, g5


def project_traceless_herm_batch(X: np.ndarray) -> np.ndarray:
    N = X.shape[1]
    H = 0.5 * (X + np.swapaxes(X.conj(), -1, -2))
    tr = np.trace(H, axis1=-2, axis2=-1) / float(N)
    H -= tr[:, None, None] * np.eye(N, dtype=np.complex128)[None, :, :]
    return H


def build_dirac_4d_N(Hs: np.ndarray, Ls: np.ndarray, W_H: np.ndarray, W_L: np.ndarray) -> np.ndarray:
    """Build 4D (4,0) Barrett Dirac operator D_M = sum gamma^a x {H_a,.} + sum gamma^{abc} x [i L_{abc},.]
    on the standard traceless Barrett sub-ensemble (Tr H_a = Tr L_{abc} = 0; removing the flat trace mode H_a = h I_N
    restricts the sampled action consistently with the traceless gradient and exact virial normalization)."""
    N = Hs.shape[1]
    N2 = N * N
    IN = np.eye(N, dtype=np.complex128)
    DM = np.zeros((4, N2, 4, N2), dtype=np.complex128)
    for mu in range(4):
        H = Hs[mu]
        L = Ls[mu]
        AH = np.kron(H, IN) + np.kron(IN, H.T)
        CL = np.kron(L, IN) - np.kron(IN, L.T)
        DM += np.einsum("ab,pq->apbq", W_H[mu], AH) + np.einsum("ab,pq->apbq", W_L[mu], CL)
    return DM.reshape(4 * N2, 4 * N2)


def entire_action_and_grad(
    Hs: np.ndarray,
    Ls: np.ndarray,
    W_H: np.ndarray,
    W_L: np.ndarray,
    g2: float,
    alpha: float,
    n_f: float,
    mode: str = "deformed",
):
    N = Hs.shape[1]
    DM = build_dirac_4d_N(Hs, Ls, W_H, W_L)
    e, U = np.linalg.eigh(DM)
    with np.errstate(over="ignore", invalid="ignore"):
        x = e * e
        ax = alpha * x
        expm1_ax = np.expm1(ax)
        exp_ax = expm1_ax + 1.0
        if mode == "pure_master":
            Fx = x * exp_ax
            Fpx = (1.0 + ax) * exp_ax
            Fppx = alpha * (2.0 + ax) * exp_ax
        else:
            Fx = g2 * x + x * (expm1_ax / alpha)
            Fpx = g2 + (expm1_ax + ax * exp_ax) / alpha
            Fppx = (2.0 + ax) * exp_ax
        S = n_f * float(np.sum(Fx))
    if not (math.isfinite(S) and bool(np.all(np.isfinite(Fpx))) and bool(np.all(np.isfinite(Fppx)))):
        z = np.zeros_like(Hs)
        return float("nan"), z, z, None
    with np.errstate(over="ignore", invalid="ignore"):
        G = (2.0 * n_f) * ((U * (Fpx * e)[None, :]) @ U.conj().T)
    if not bool(np.all(np.isfinite(G))):
        z = np.zeros_like(Hs)
        return float("nan"), z, z, None
    G4 = G.reshape(4, N, N, 4, N, N)
    gH = np.zeros_like(Hs)
    gL = np.zeros_like(Ls)
    with np.errstate(over="ignore", invalid="ignore"):
        for mu in range(4):
            MH = np.einsum("ba,aijbkl->ijkl", W_H[mu], G4)
            ML = np.einsum("ba,aijbkl->ijkl", W_L[mu], G4)
            gH[mu] = np.einsum("ijkj->ik", MH) + np.einsum("ijil->lj", MH)
            gL[mu] = np.einsum("ijkj->ik", ML) - np.einsum("ijil->lj", ML)
    gH = project_traceless_herm_batch(gH)
    gL = project_traceless_herm_batch(gL)
    if not (bool(np.all(np.isfinite(gH))) and bool(np.all(np.isfinite(gL)))):
        z = np.zeros_like(Hs)
        return float("nan"), z, z, None
    obs = {
        "tau2": float(np.mean(x)),
        "tau4": float(np.mean(x * x)),
        "O1": float(np.sum(Fpx)),
        "O2_twice": float(np.sum(Fppx)),
        "e": e, "U": U, "Fpx": Fpx, "Fppx": Fppx, "DM": DM,
    }
    return S, gH, gL, obs


def measure_duhamel_rz_on_config(Hs: np.ndarray, Ls: np.ndarray, obs: dict, g5: np.ndarray) -> dict:
    """Exact Duhamel divided-difference Z_4 and Z_kin on ALL positive Laplacian modes (IR quartile, full avg, UV quartile).
    Returns per-configuration linear observables (Z4, Zkin_IR, Zkin_avg, Zkin_UV) so the ensemble ratio
      R_Z^(band) = (<Z_YM>_0 <Z_4>_0) / (<Z_kin^(band)>_0)^2 = (<Z_4>_0 / <Z_kin^(band)>_0)^2
    matches Theorem 2.1 Eq. (2.4) identically (with Z_YM = Z_4 in the single-trace spectral action)."""
    N = Hs.shape[1]
    N2 = N * N
    dM = 4 * N2
    IN = np.eye(N, dtype=np.complex128)
    GM = np.kron(g5, np.eye(N2, dtype=np.complex128))
    DM = obs["DM"]
    lam_M = obs["e"] ** 2
    U_M = obs["U"]
    fp = obs["Fpx"]
    fpp = obs["Fppx"]

    Z4_per_dim = 0.5 * float(np.sum(fpp)) / float(dM)
    dl = lam_M[:, None] - lam_M[None, :]
    dd1 = np.where(
        np.abs(dl) < 1e-10,
        0.5 * (fpp[:, None] + fpp[None, :]),
        (fp[:, None] - fp[None, :]) / np.where(np.abs(dl) < 1e-10, 1.0, dl),
    )

    Del = np.zeros((N2, N2), dtype=np.complex128)
    for X in list(Hs) + list(Ls):
        C = np.kron(X, IN) - np.kron(IN, X.T)
        Del += C @ C
    evals, evecs = np.linalg.eigh(0.5 * (Del + Del.conj().T))
    # Matrix Laplacian Del on M_N(C) has exact 1D constant nullspace (span{I_N}) on connected HMC configs;
    # require EVERY one of the N^2 - 1 positive modes to yield a finite, positive Duhamel kinetic weight.
    _check(abs(float(evals[0])) < 1e-10, f"Expected exact zero mode of Del, got {evals[0]}")
    _check(float(evals[1]) > 1e-8, f"Unexpected near-zero non-constant Laplacian mode: {evals[1]}")
    pos_idx = list(range(1, N2))

    def eval_zkin(m_idx):
        v = evecs[:, m_idx].reshape(N, N)
        phi = 0.5 * (v + v.conj().T)
        if np.linalg.norm(phi) < 1e-8:
            phi = 0.5j * (v - v.conj().T)
        phi /= np.linalg.norm(phi)
        P = np.kron(np.eye(4, dtype=np.complex128), np.kron(phi, IN))
        K = GM @ (DM @ P - P @ DM)
        kin_T4 = float(np.real(np.trace(K @ K)))
        _check(kin_T4 > 1e-12, f"Degenerate kinetic mode norm kin_T4={kin_T4}")
        Ke = U_M.conj().T @ K @ U_M
        kin_f = 0.5 * float(np.sum((np.abs(Ke) ** 2) * dd1))
        z = kin_f / kin_T4
        _check(math.isfinite(z) and z > 0.0, f"Invalid Duhamel kinetic weight z={z}")
        return z

    zkins = [eval_zkin(m) for m in pos_idx]
    _check(len(zkins) == N2 - 1 and len(zkins) >= 4)
    q = max(1, len(zkins) // 4)
    return {
        "n_pos_modes": int(len(zkins)),
        "Z4": Z4_per_dim,
        "Zkin_IR": float(np.mean(zkins[:q])),
        "Zkin_avg": float(np.mean(zkins)),
        "Zkin_UV": float(np.mean(zkins[-q:])),
    }


def _sample_canonical_momentum(rng: np.random.Generator, N: int) -> np.ndarray:
    P_out = np.zeros((4, N, N), dtype=np.complex128)
    for mu in range(4):
        M = np.zeros((N, N), dtype=np.complex128)
        for i in range(N):
            M[i, i] = rng.normal()
            for j in range(i + 1, N):
                v = (rng.normal() + 1j * rng.normal()) / math.sqrt(2.0)
                M[i, j] = v
                M[j, i] = v.conjugate()
        M -= (np.trace(M) / float(N)) * np.eye(N, dtype=np.complex128)
        P_out[mu] = M
    return P_out


def _run_chain(job: dict) -> dict:
    W_H, W_L, g5 = build_4d_clifford()
    N = job["N"]
    g2 = job["g2"]
    alpha = job["alpha"]
    n_f = job["n_f"]
    mode = job["mode"]
    dt = job["dt"]
    steps = job["steps"]
    burn = job["burn"]
    n_leap = job["n_leap"]
    rz_stride = job["rz_stride"]
    n_dof = 8 * (N * N - 1)

    rng = np.random.default_rng(job["seed"])
    init_sc = job["init_sc"]
    Hs = project_traceless_herm_batch(init_sc * (rng.normal(size=(4, N, N)) + 1j * rng.normal(size=(4, N, N))))
    Ls = project_traceless_herm_batch(init_sc * (rng.normal(size=(4, N, N)) + 1j * rng.normal(size=(4, N, N))))
    S, gH, gL, obs = entire_action_and_grad(Hs, Ls, W_H, W_L, g2, alpha, n_f, mode=mode)
    _check(obs is not None and math.isfinite(S))

    acc_cnt = 0
    divs = 0
    t2_tr, t4_tr, o1_tr, o2t_tr, vir_tr = [], [], [], [], []
    rz_samples = []

    for st in range(steps):
        pH = _sample_canonical_momentum(rng, N)
        pL = _sample_canonical_momentum(rng, N)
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
            S_n, gH_n, gL_n, obs_n = entire_action_and_grad(qH, qL, W_H, W_L, g2, alpha, n_f, mode=mode)
            if obs_n is None or not math.isfinite(S_n):
                ok = False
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
            if not math.isfinite(dH) or abs(dH) > 100.0:
                divs += 1
                accept = False
            else:
                accept = (dH <= 0.0) or (rng.random() < math.exp(-dH))
        if accept:
            Hs, Ls, S, gH, gL, obs = qH, qL, S_n, gH_n, gL_n, obs_n
            acc_cnt += 1
        if st >= burn:
            t2_tr.append(obs["tau2"])
            t4_tr.append(obs["tau4"])
            o1_tr.append(obs["O1"])
            o2t_tr.append(obs["O2_twice"])
            vir = float(np.real(np.sum(Hs.conj() * gH) + np.sum(Ls.conj() * gL))) / n_dof
            vir_tr.append(vir)
            if (st - burn) % rz_stride == 0:
                rz_samples.append(measure_duhamel_rz_on_config(Hs, Ls, obs, g5))

    return {
        "tag": job["tag"], "ch": job["ch"], "N": N, "g2": g2, "alpha": alpha, "mode": mode, "n_f": n_f,
        "acc": acc_cnt / steps, "divs": divs,
        "t2": np.array(t2_tr, dtype=np.float64), "t4": np.array(t4_tr, dtype=np.float64),
        "O1": np.array(o1_tr, dtype=np.float64), "O2_twice": np.array(o2t_tr, dtype=np.float64),
        "vir": np.array(vir_tr, dtype=np.float64),
        "rz_samples": rz_samples,
    }


# ---------------------------------------------------------------------------
# 3. Vehtari Rank-Folded Split-Rhat, Geyer IPS ESS, and Chain-Level MCSE
# ---------------------------------------------------------------------------
def _split_halves(chains: list[np.ndarray]) -> list[np.ndarray]:
    halves = []
    for c in chains:
        m = len(c) // 2
        halves.extend([c[:m], c[m:2 * m]])
    return halves


def _classical_rhat(cs: list[np.ndarray]) -> float:
    n = min(len(c) for c in cs)
    arr = np.array([c[:n] for c in cs], dtype=np.float64)
    span = float(np.ptp(arr))
    if span <= 0.0:
        return 1.0
    arr_s = (arr - float(np.mean(arr))) / span
    means = np.mean(arr_s, axis=1)
    W = float(np.mean(np.var(arr_s, axis=1, ddof=1)))
    B = n * float(np.var(means, ddof=1))
    return math.sqrt(max((((n - 1.0) / n) * W + (1.0 / n) * B) / max(W, 1e-30), 1.0))


def vehtari_rhat(chains: list[np.ndarray]) -> float:
    halves = _split_halves(chains)
    flat = np.concatenate(halves)
    n = len(halves[0])
    def _rn(cs):
        f = np.concatenate(cs)
        ranks = rankdata(f, method="average")
        z = sp_norm.ppf((ranks - 0.375) / (len(f) + 0.25))
        return [z[i * n:(i + 1) * n] for i in range(len(cs))]
    r_bulk = _classical_rhat(_rn(halves))
    med = float(np.median(flat))
    r_tail = _classical_rhat(_rn([np.abs(h - med) for h in halves]))
    return max(r_bulk, r_tail)


def geyer_ips_ess(chains: list[np.ndarray]) -> float:
    cs = _split_halves(chains)
    M = len(cs)
    n = min(len(c) for c in cs)
    arr = np.array([c[:n] for c in cs], dtype=np.float64)
    span = float(np.ptp(arr))
    if span <= 0.0:
        return 1.0
    arr_s = (arr - float(np.mean(arr))) / span
    means = np.mean(arr_s, axis=1)
    W = float(np.mean(np.var(arr_s, axis=1, ddof=1)))
    B = n * float(np.var(means, ddof=1)) if M > 1 else 0.0
    vhat = ((n - 1.0) / n) * W + (1.0 / n) * B
    acov = np.zeros(n, dtype=np.float64)
    for i in range(M):
        x = arr_s[i] - means[i]
        f = np.fft.rfft(x, n=2 * n)
        acov += np.fft.irfft(f * f.conj())[:n] / float(n)
    acov /= float(M)
    rho = 1.0 - (W - acov) / max(vhat, 1e-30)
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


def run_all_hmc_ensembles() -> dict:
    W_H, W_L, _ = build_4d_clifford()
    # 1. Exact FD gradient check (< 1e-8) on BOTH pure_master and deformed:
    rng_g = np.random.default_rng(18101)
    Hs_c = project_traceless_herm_batch(0.12 * (rng_g.normal(size=(4, 4, 4)) + 1j * rng_g.normal(size=(4, 4, 4))))
    Ls_c = project_traceless_herm_batch(0.12 * (rng_g.normal(size=(4, 4, 4)) + 1j * rng_g.normal(size=(4, 4, 4))))
    dHs = project_traceless_herm_batch(rng_g.normal(size=(4, 4, 4)) + 1j * rng_g.normal(size=(4, 4, 4)))
    dLs = project_traceless_herm_batch(rng_g.normal(size=(4, 4, 4)) + 1j * rng_g.normal(size=(4, 4, 4)))
    grad_errs = {}
    for mode, g2, alpha in [("pure_master", 0.0, 0.50), ("deformed", -0.30, 0.25)]:
        S0, gH0, gL0, _ = entire_action_and_grad(Hs_c, Ls_c, W_H, W_L, g2, alpha, 96.0, mode=mode)
        eps = 1e-6
        Sp = entire_action_and_grad(Hs_c + eps * dHs, Ls_c + eps * dLs, W_H, W_L, g2, alpha, 96.0, mode=mode)[0]
        Sm = entire_action_and_grad(Hs_c - eps * dHs, Ls_c - eps * dLs, W_H, W_L, g2, alpha, 96.0, mode=mode)[0]
        fd = (Sp - Sm) / (2.0 * eps)
        an = float(np.real(np.sum(gH0.conj() * dHs) + np.sum(gL0.conj() * dLs)))
        err = abs(fd - an) / max(abs(an), 1e-30)
        _check(err < 1e-8)
        grad_errs[mode] = _num(err, 4)

    # 2. Comprehensive deterministic zero-divergence HMC ensembles:
    #    (A) Pure 6-symbol master action S_0 = kappa * Tr(y exp(y)) [ZERO g_2!]:
    #        kappa sweep at N=4 + finite-N convergence N=4, 5, 6, 7 at kappa=0.30 (and N=4, 5, 6 at kappa=0.10, 0.01)
    #    (B) Deformed WH geometric phase (g_2 = -0.30):
    #        12x alpha sweep (0.25, 1.00, 3.00) at N=4 + finite-N convergence N=4, 5, 6, 7 at alpha=0.25!
    configs = [
        # tag, mode, N, g2, alpha, n_f_or_kappa, dt, steps, burn, n_leap, rz_stride, init_lo, init_hi
        ("pure_N4_k2p00",  "pure_master", 4,  0.00, 1.00, 2.00, 0.0100, 440, 120, 10, 16, 0.03, 0.06),
        ("pure_N4_k0p80",  "pure_master", 4,  0.00, 1.00, 0.80, 0.0120, 440, 120, 10, 16, 0.03, 0.06),
        ("pure_N4_k0p30",  "pure_master", 4,  0.00, 1.00, 0.30, 0.0120, 480, 120, 10, 16, 0.03, 0.06),
        ("pure_N5_k0p30",  "pure_master", 5,  0.00, 1.00, 0.30, 0.0090, 400, 100, 10, 16, 0.03, 0.06),
        ("pure_N6_k0p30",  "pure_master", 6,  0.00, 1.00, 0.30, 0.0070, 340,  90, 10, 20, 0.03, 0.06),
        ("pure_N7_k0p30",  "pure_master", 7,  0.00, 1.00, 0.30, 0.0055, 240,  70, 10, 20, 0.02, 0.04),
        ("pure_N4_k0p10",  "pure_master", 4,  0.00, 1.00, 0.10, 0.0120, 440, 120, 10, 16, 0.03, 0.06),
        ("pure_N5_k0p10",  "pure_master", 5,  0.00, 1.00, 0.10, 0.0080, 380, 100, 10, 16, 0.03, 0.06),
        ("pure_N6_k0p10",  "pure_master", 6,  0.00, 1.00, 0.10, 0.0060, 320,  80, 10, 20, 0.03, 0.06),
        ("pure_N4_k0p01",  "pure_master", 4,  0.00, 1.00, 0.01, 0.0080, 440, 120, 10, 16, 0.03, 0.06),
        ("pure_N6_k0p01",  "pure_master", 6,  0.00, 1.00, 0.01, 0.0050, 300,  80, 10, 20, 0.03, 0.06),
        ("def_N4_gm03_a025", "deformed",  4, -0.30, 0.25, 96.0, 0.0020, 440, 120, 10, 16, 0.02, 0.045),
        ("def_N4_gm03_a100", "deformed",  4, -0.30, 1.00, 96.0, 0.0016, 440, 120, 10, 16, 0.02, 0.045),
        ("def_N4_gm03_a300", "deformed",  4, -0.30, 3.00, 96.0, 0.0012, 440, 120, 10, 16, 0.02, 0.045),
        ("def_N5_gm03_a025", "deformed",  5, -0.30, 0.25, 96.0, 0.0018, 380, 100, 10, 16, 0.02, 0.045),
        ("def_N6_gm03_a025", "deformed",  6, -0.30, 0.25, 96.0, 0.0014, 320,  80, 10, 20, 0.02, 0.045),
        ("def_N7_gm03_a025", "deformed",  7, -0.30, 0.25, 96.0, 0.0012, 240,  70, 10, 20, 0.02, 0.04),
    ]

    jobs = []
    for idx, (tag, mode, N, g2, alpha, nf, dt, steps, burn, n_leap, rzs, ilo, ihi) in enumerate(configs):
        for ch in range(4):
            jobs.append(dict(
                tag=tag, mode=mode, N=N, g2=g2, alpha=alpha, n_f=nf,
                dt=dt, steps=steps, burn=burn, n_leap=n_leap, rz_stride=rzs,
                ch=ch, seed=18500 + idx * 10 + ch,
                init_sc=ilo if ch < 2 else ihi,
            ))

    n_workers = min(16, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_all = list(ex.map(_run_chain, jobs))

    rows_pure, rows_def = [], []
    for tag, mode, N, g2, alpha, nf, *_ in configs:
        rs = sorted([r for r in res_all if r["tag"] == tag], key=lambda x: x["ch"])
        accs = [r["acc"] for r in rs]
        divs = int(sum(r["divs"] for r in rs))
        o1_cs = [r["O1"] for r in rs]
        o2t_cs = [r["O2_twice"] for r in rs]
        t2_cs = [r["t2"] for r in rs]
        t4_cs = [r["t4"] for r in rs]
        vir_cs = [r["vir"] for r in rs]

        o1_all = np.concatenate(o1_cs)
        o2t_all = np.concatenate(o2t_cs)
        t2_all = np.concatenate(t2_cs)
        t4_all = np.concatenate(t4_cs)
        vir_all = np.concatenate(vir_cs)

        rhat_o1 = vehtari_rhat(o1_cs)
        ess_o1 = geyer_ips_ess(o1_cs)
        vir_mean = float(np.mean(vir_all))
        vir_ess = max(geyer_ips_ess(vir_cs), 1.0)
        vir_mcse = float(np.std(vir_all, ddof=1)) / math.sqrt(vir_ess)
        vir_z = (vir_mean - 1.0) / max(vir_mcse, 1e-12)

        # Pooled exact all-orders Xi_EXACT + 4-chain independent standard error (zero within-chain correlation bias):
        xi_exact = nf * float(np.var(o1_all, ddof=1)) / float(np.mean(o2t_all))
        xi_chains = [nf * float(np.var(o1c, ddof=1)) / float(np.mean(o2c)) for o1c, o2c in zip(o1_cs, o2t_cs)]
        xi_se = float(np.std(xi_chains, ddof=1)) / math.sqrt(len(xi_chains))
        xi_quartic_naive = (2.0 * nf * 4.0 * N * N) * float(np.var(t2_all, ddof=1)) if mode == "deformed" else None

        # Exact ensemble-expectation ratio R_Z^(band) = (<Z_4>_0 / <Z_kin^(band)>_0)^2 matching Eq. (2.4)
        # over ALL positive Laplacian modes, with 4-chain independent standard errors:
        rz_all = [s for r in rs for s in r["rz_samples"]]
        n_pos_modes = int(rz_all[0]["n_pos_modes"])
        z4_mean = float(np.mean([s["Z4"] for s in rz_all]))
        zk_ir_mean = float(np.mean([s["Zkin_IR"] for s in rz_all]))
        zk_avg_mean = float(np.mean([s["Zkin_avg"] for s in rz_all]))
        zk_uv_mean = float(np.mean([s["Zkin_UV"] for s in rz_all]))
        rz_ir_sq = (z4_mean / zk_ir_mean) ** 2
        rz_avg_sq = (z4_mean / zk_avg_mean) ** 2
        rz_uv_sq = (z4_mean / zk_uv_mean) ** 2
        rz_ir_lin = z4_mean / zk_ir_mean
        rz_avg_lin = z4_mean / zk_avg_mean

        def _chain_rz(r_ch, key):
            zs = r_ch["rz_samples"]
            return (float(np.mean([s["Z4"] for s in zs])) / float(np.mean([s[key] for s in zs]))) ** 2

        rz_avg_se = float(np.std([_chain_rz(r, "Zkin_avg") for r in rs], ddof=1)) / math.sqrt(len(rs))
        rz_ir_se = float(np.std([_chain_rz(r, "Zkin_IR") for r in rs], ddof=1)) / math.sqrt(len(rs))
        rz_uv_se = float(np.std([_chain_rz(r, "Zkin_UV") for r in rs], ddof=1)) / math.sqrt(len(rs))

        tau2_m = float(np.mean(t2_all))
        eeff = (tau2_m ** 2) / float(np.mean(t4_all))

        _check(divs == 0, f"Unexpected divergence in {tag}: divs={divs}")
        _check(rhat_o1 < 1.06, f"Poor mixing in {tag}: Vehtari Rhat={rhat_o1}")
        _check(abs(vir_z) < 3.5, f"Virial Schwinger-Dyson violation in {tag}: z={vir_z}")
        _check(xi_exact + 3.0 * xi_se < XI_CAUSAL_CEILING, f"Causal ceiling 3-sigma check violated in {tag}: Xi={xi_exact}+/-{xi_se}")

        rec = {
            "tag": tag, "mode": mode, "N": int(N), "dim_DM": int(4 * N * N), "n_pos_laplacian_modes": n_pos_modes,
            "g2": g2 if mode == "deformed" else None,
            "alpha": alpha if mode == "deformed" else None,
            "kappa_or_NF": nf,
            "n_chains": 4, "acc_mean": _num(float(np.mean(accs)), 5), "divergences": divs,
            "vehtari_rhat_O1": _num(rhat_o1, 5), "geyer_ess_O1": _num(ess_o1, 5),
            "virial_mean": _num(vir_mean, 5), "virial_mcse": _num(vir_mcse, 4), "virial_z": _num(vir_z, 4),
            "tau2_mean": _num(tau2_m, 6), "E_eff": _num(eeff, 5),
            "Xi_EXACT": _num(xi_exact, 6), "Xi_EXACT_se_4ch": _num(xi_se, 4),
            "Xi_quartic_naive": _num(xi_quartic_naive, 6) if xi_quartic_naive is not None else None,
            "causal_below_11_6": bool(xi_exact + 3.0 * xi_se < XI_CAUSAL_CEILING),
            "R_Z_IR_sq": _num(rz_ir_sq, 6), "R_Z_IR_sq_se_4ch": _num(rz_ir_se, 4),
            "R_Z_avg_sq": _num(rz_avg_sq, 6), "R_Z_avg_sq_se_4ch": _num(rz_avg_se, 4),
            "R_Z_UV_sq": _num(rz_uv_sq, 6), "R_Z_UV_sq_se_4ch": _num(rz_uv_se, 4),
            "R_Z_IR_lin": _num(rz_ir_lin, 6), "R_Z_avg_lin": _num(rz_avg_lin, 6),
        }
        (rows_pure if mode == "pure_master" else rows_def).append(rec)

    # Extract headline large-N anchors exported to Script 3 (consistent primary R_Z = R_Z_avg_sq on BOTH!):
    p_n7 = [r for r in rows_pure if r["tag"] == "pure_N7_k0p30"][0]
    p_n6 = [r for r in rows_pure if r["tag"] == "pure_N6_k0p30"][0]
    d_n7 = [r for r in rows_def if r["tag"] == "def_N7_gm03_a025"][0]

    # Verify alpha-robustness contrast at N=4 (deformed g2=-0.30, alpha=0.25, 1.00, 3.00):
    d4_a025 = [r for r in rows_def if r["tag"] == "def_N4_gm03_a025"][0]
    d4_a100 = [r for r in rows_def if r["tag"] == "def_N4_gm03_a100"][0]
    d4_a300 = [r for r in rows_def if r["tag"] == "def_N4_gm03_a300"][0]
    naive_drop_ratio = d4_a025["Xi_quartic_naive"] / d4_a300["Xi_quartic_naive"]
    exact_3pt = [d4_a025["Xi_EXACT"], d4_a100["Xi_EXACT"], d4_a300["Xi_EXACT"]]
    exact_3pt_rel_spread = (max(exact_3pt) - min(exact_3pt)) / float(np.mean(exact_3pt))
    exact_endpt_rel_diff = abs(d4_a025["Xi_EXACT"] - d4_a300["Xi_EXACT"]) / d4_a025["Xi_EXACT"]
    _check(naive_drop_ratio > 1.8 and exact_3pt_rel_spread < 0.15)

    return {
        "gradient_fd_rel_errs": grad_errs,
        "pure_6symbol_master_action_ensembles": rows_pure,
        "deformed_wh_geometric_phase_ensembles": rows_def,
        "alpha_12x_robustness_N4": {
            "naive_quartic_Xi_drop_factor_0p25_to_3p00": _num(naive_drop_ratio, 4),
            "exact_entire_Xi_3pt_rel_spread_0p25_1p00_3p00": _num(exact_3pt_rel_spread, 4),
            "exact_entire_Xi_endpoint_rel_diff_0p25_to_3p00": _num(exact_endpt_rel_diff, 4),
        },
        "exported_first_principles_anchors": {
            "U1_PURE6SYM_N7_k0p30": {
                "source_tag": p_n7["tag"],
                "Xi_EXACT": p_n7["Xi_EXACT"], "Xi_se": p_n7["Xi_EXACT_se_4ch"],
                "R_Z_primary_avg_sq": p_n7["R_Z_avg_sq"],
                "R_Z_avg_sq": p_n7["R_Z_avg_sq"], "R_Z_IR_sq": p_n7["R_Z_IR_sq"], "R_Z_UV_sq": p_n7["R_Z_UV_sq"],
            },
            "U1_PURE6SYM_N6_k0p30": {
                "source_tag": p_n6["tag"],
                "Xi_EXACT": p_n6["Xi_EXACT"], "Xi_se": p_n6["Xi_EXACT_se_4ch"],
                "R_Z_primary_avg_sq": p_n6["R_Z_avg_sq"],
                "R_Z_avg_sq": p_n6["R_Z_avg_sq"], "R_Z_IR_sq": p_n6["R_Z_IR_sq"], "R_Z_UV_sq": p_n6["R_Z_UV_sq"],
            },
            "U2_WH_DEFORM_N7_gm03": {
                "source_tag": d_n7["tag"],
                "Xi_EXACT": d_n7["Xi_EXACT"], "Xi_se": d_n7["Xi_EXACT_se_4ch"],
                "R_Z_primary_avg_sq": d_n7["R_Z_avg_sq"],
                "R_Z_avg_sq": d_n7["R_Z_avg_sq"], "R_Z_IR_sq": d_n7["R_Z_IR_sq"], "R_Z_UV_sq": d_n7["R_Z_UV_sq"],
            },
        },
    }


def main():
    t0 = time.perf_counter()
    print("=== PAPER XVIII SCRIPT 1: ALL-ORDERS ENTIRE FD & PURE 6-SYMBOL MASTER ACTION WH-HMC ===", flush=True)
    sym_res = verify_all_orders_nonpoly_fd_sympy()
    print(f"  [Thm 2.1 SymPy+1D] exact FD & R_Z factorization PASS (1D toy err={sym_res['toy_1d_cumulant_fd2_rel_err']:.2e})", flush=True)

    hmc_res = run_all_hmc_ensembles()
    print(f"  [Grad checks] pure_master={hmc_res['gradient_fd_rel_errs']['pure_master']:.2e}, "
          f"deformed={hmc_res['gradient_fd_rel_errs']['deformed']:.2e}", flush=True)
    print("  [Pure 6-Symbol Master Action (ZERO g_2!)]", flush=True)
    for r in hmc_res["pure_6symbol_master_action_ensembles"]:
        print(f"    {r['tag']:15s} | N={r['N']} k={r['kappa_or_NF']:4.2f} | acc={r['acc_mean']:.3f} div={r['divergences']} "
              f"Rh={r['vehtari_rhat_O1']:.4f} vir={r['virial_mean']:.3f}(z={r['virial_z']:+.2f}) | "
              f"Xi={r['Xi_EXACT']:.4f}+/-{r['Xi_EXACT_se_4ch']:.4f} | "
              f"R_Z(IR/avg/UV)={r['R_Z_IR_sq']:.3f}/{r['R_Z_avg_sq']:.3f}/{r['R_Z_UV_sq']:.3f}", flush=True)
    print("  [Deformed WH Geometric Phase (g_2 = -0.30)]", flush=True)
    for r in hmc_res["deformed_wh_geometric_phase_ensembles"]:
        print(f"    {r['tag']:17s} | N={r['N']} a={r['alpha']:4.2f} | acc={r['acc_mean']:.3f} div={r['divergences']} "
              f"Rh={r['vehtari_rhat_O1']:.4f} vir={r['virial_mean']:.3f}(z={r['virial_z']:+.2f}) | "
              f"Xi_q={r['Xi_quartic_naive']:.4f} -> Xi_EX={r['Xi_EXACT']:.4f}+/-{r['Xi_EXACT_se_4ch']:.4f} | "
              f"R_Z(IR/avg/UV)={r['R_Z_IR_sq']:.3f}/{r['R_Z_avg_sq']:.3f}/{r['R_Z_UV_sq']:.3f}", flush=True)

    out = {
        "schema_version": "paper18_script1_v1",
        "script": "verify_pure_master_entire_fd_and_rz_hmc.py",
        "theorem_2_1_all_orders_nonpoly_fd_sympy": sym_res,
        "theorem_2_2_direct_wh_hmc_measurements": hmc_res,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.1f} s. ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
