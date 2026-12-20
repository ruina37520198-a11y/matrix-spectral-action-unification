#!/usr/bin/env python3
"""
Deterministic, 100% standalone pure-NumPy/SciPy 4D (4,0) Magic-Dimension HMC verification
for Paper XIV, Section 5 (Script 3):
  - Magic 4D fuzzy-manifold dimensions:
      * N = 10 (simultaneous magic dimension of CP^2_F and S^4_F): full 7-point c_adj sweep
      * N = 15 (magic dimension of CP^2_F): 5-point c_adj sweep
      * N = 20 (magic dimension of S^4_F): 5-point c_adj sweep
  - Exact O(N^3) closed-form 4D (4,0) gravity + LAPACK zpotrf/zpotri Hermitian Cholesky
    adjoint commutator-determinant Delta_D action & analytic gradient, verified at startup
    against brute-force 4N^2 x 4N^2 eigvalsh(D_M) and central finite differences at N = 2, 3, 4.
  - Measures across all chains (4 chains per row: 2 cold, 2 hot; 0 divergences):
      * Acceptance rate, divergence count, virial conservation |z| vs d_dof = 8(N^2 - 1),
        split-Rhat (Vehtari/Gelman), and Geyer IPS effective sample size (ESS).
      * Spectral efficiency E = <tau_2>^2 / <tau_4> (vs 4D Weyl 8/9 = 0.8889 and 2D Weyl 3/4 = 0.75),
        Dirac gap min(D_M^2)/tau_2, Dirac spectral dimension d_s^{D_M} & Weyl slope d_Weyl^{D_M} -> 2,
        and scalar commutator-Laplacian d_s^{Delta_D} -> 3.5..4.6.
      * First-order two-phase coexistence decomposition at c_adj = 1800 (giant pooled spike
        Xi_pool >> 11/6 from inter-phase separation vs pure-phase Xi_within < 11/6 = 1.8333
        in every individual pure-phase chain across all stable phases).

Dependencies: Python >= 3.10, NumPy, SciPy (ZERO PyTorch).
Bit-for-bit deterministic regardless of --workers (independent per-chain RNG seeds, single-threaded BLAS).
Usage: PYTHONHASHSEED=0 python -B verify_magicN_uv2d_and_coexistence.py [--workers 8] [--no-write]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import scipy.linalg as la
from scipy.linalg.lapack import zpotrf, zpotri


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper14.script3.v1"
OUT_JSON = Path(__file__).with_name("magicN_uv2d_and_coexistence_results.json")
XI_CAUSAL_CEILING = 11.0 / 6.0


def _num(x, sig: int = 8):
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    xf = float(x)
    if not math.isfinite(xf):
        return None
    return float(f"{xf:.{sig}g}")


# ---------------------------------------------------------------------------
# 1. Exact 4D (4,0) Clifford Words and Precomputed BLAS Contraction Tensors
# ---------------------------------------------------------------------------
def build_40_words():
    I2 = np.eye(2, dtype=np.complex128)
    S1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    S2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    S3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g1, g2 = np.kron(S1, I2), np.kron(S2, I2)
    g3, g4 = np.kron(S3, S1), np.kron(S3, S2)
    h_w = [g1, g2, g3, g4]
    l_w = [1j * g2 @ g3 @ g4, 1j * g1 @ g3 @ g4, 1j * g1 @ g2 @ g4, 1j * g1 @ g2 @ g3]
    for i in range(4):
        if np.max(np.abs(l_w[i] - l_w[i].conj().T)) > 1e-12:
            l_w[i] = 1j * l_w[i]
    W_arr = np.array(h_w + l_w, dtype=np.complex128)
    eta = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    W2 = np.einsum("aij,bjk->abik", W_arr, W_arr)
    T4_spin = np.einsum("abij,cdji->abcd", W2, W2)
    ee = eta[None, None, :, None] * eta[None, None, None, :]
    Q = np.real(4.0 * T4_spin * ee + 2.0 * np.transpose(T4_spin, (0, 2, 1, 3)) * ee)
    Q = 0.25 * (Q + np.transpose(Q, (1, 0, 2, 3)) + np.transpose(Q, (0, 1, 3, 2)) + np.transpose(Q, (1, 0, 3, 2)))
    Q = 0.5 * (Q + np.transpose(Q, (2, 3, 0, 1)))
    We = W_arr * eta[:, None, None]
    W_T = np.ascontiguousarray(W_arr.reshape(8, 16).T)
    We_T = np.ascontiguousarray(We.reshape(8, 16).T)
    W_g = np.ascontiguousarray(W_arr.transpose(0, 2, 1).reshape(8, 16))
    We_g = np.ascontiguousarray(We.transpose(0, 2, 1).reshape(8, 16))
    return W_arr, eta, Q, W_T, We_T, W_g, We_g


W_ARR, ETA_ARR, Q_SYM, W_T, WE_T, W_G, WE_G = build_40_words()


def project_traceless_herm(X: np.ndarray) -> np.ndarray:
    N = X.shape[1]
    H = 0.5 * (X + np.swapaxes(X.conj(), -1, -2))
    tr = np.trace(H, axis1=-2, axis2=-1) / float(N)
    H -= tr[:, None, None] * np.eye(N, dtype=np.complex128)[None, :, :]
    return H


def action_and_grad_40(
    X: np.ndarray,
    n_f: float,
    g2: float,
    g4: float,
    n_s: float = 0.0,
    m_s2: float = 0.05,
) -> tuple[float, np.ndarray, dict]:
    """Exact O(N^3) 4D (4,0) gravity + LAPACK zpotrf/zpotri Hermitian Cholesky Delta_D action & gradient."""
    n_mat, N, _ = X.shape
    n2 = N * N
    dim_dm = 4 * n2
    Xf = X.reshape(n_mat, n2)
    G_mat = np.real(Xf @ Xf.conj().T)
    T2 = 8.0 * N * float(np.trace(G_mat))

    ML = (W_T @ Xf).reshape(4, 4, N, N).transpose(0, 2, 1, 3).reshape(4 * N, 4 * N)
    ML2 = ML @ ML
    ML3 = ML2 @ ML
    T4_4L = float(N) * float(np.real(np.sum(ML2 * ML2.conj())))

    XTf = np.swapaxes(X, -1, -2).reshape(n_mat, n2)
    MR = (WE_T @ XTf).reshape(4, 4, N, N).transpose(0, 2, 1, 3).reshape(4 * N, 4 * N)
    MR2 = MR @ MR
    MR3 = MR2 @ MR
    T4_4R = float(N) * float(np.real(np.sum(MR2 * MR2.conj())))

    M_gram = np.einsum("abcd,cd->ab", Q_SYM, G_mat)
    T4 = T4_4L + T4_4R + float(np.sum(M_gram * G_mat))

    S = n_f * (g2 * T2 + g4 * T4)
    vir_grav = n_f * (2.0 * g2 * T2 + 4.0 * g4 * T4)

    ML3_m = ML3.reshape(4, N, 4, N).transpose(0, 2, 1, 3).reshape(16, n2)
    g_4L = (4.0 * N * (W_G @ ML3_m)).reshape(n_mat, N, N)
    MR3_m = MR3.reshape(4, N, 4, N).transpose(0, 2, 1, 3).reshape(16, n2)
    g_4R = np.swapaxes((4.0 * N * (WE_G @ MR3_m)).reshape(n_mat, N, N), -1, -2)
    g_2L2R = (4.0 * (M_gram @ Xf)).reshape(n_mat, N, N)
    G_X = n_f * (g2 * (16.0 * N * X) + g4 * (g_4L + g_4R + g_2L2R))

    vir_scal = 0.0
    if n_s != 0.0:
        SX = np.einsum("aik,akj->ij", X, X)
        D4 = (-2.0 * (Xf.T @ Xf.conj())).reshape(N, N, N, N).transpose(0, 2, 1, 3).copy()
        for k in range(N):
            D4[:, k, :, k] += SX
            D4[k, :, k, :] += SX.conj()
        A = D4.reshape(n2, n2)
        A[np.arange(n2), np.arange(n2)] += m_s2
        L, info = zpotrf(A, lower=1, overwrite_a=1)
        if info != 0:
            return float("nan"), G_X, {"tau2": 0.0, "tau4": 0.0, "virial": 0.0}
        S += n_s * float(np.sum(np.log(np.real(np.diag(L)))))
        R, info = zpotri(L, lower=1, overwrite_c=1)
        if info != 0:
            return float("nan"), G_X, {"tau2": 0.0, "tau4": 0.0, "virial": 0.0}
        R = np.tril(R) + np.tril(R, -1).conj().T
        vir_scal = n_s * (float(n2) - m_s2 * float(np.real(np.trace(R))))
        R4 = R.reshape(N, N, N, N)
        # Conjugation symmetry of Delta_D gives P_L == P_R^T and t2 == t1^dag (verified in startup check)
        P = np.trace(R4, axis1=1, axis2=3) + np.trace(R4, axis1=0, axis2=2).T
        g_SX = np.matmul(X, P) + np.matmul(P, X)
        R_ijkl = R4.transpose(0, 2, 1, 3).reshape(n2, n2)
        t1 = (-2.0 * (Xf @ R_ijkl.T)).reshape(n_mat, N, N)
        G_X += 0.5 * n_s * (g_SX + t1 + np.swapaxes(t1.conj(), -1, -2))

    G_X = project_traceless_herm(G_X)
    return float(S), G_X, {"tau2": T2 / float(dim_dm), "tau4": T4 / float(dim_dm), "virial": float(vir_grav + vir_scal)}


def verify_action_and_grad_startup() -> dict:
    """Self-check O(N^3) + zpotrf/zpotri against brute-force 4N^2 x 4N^2 D_M eigvalsh and central FD."""
    rng = np.random.default_rng(20260414)
    max_s_err = 0.0
    max_fd_err = 0.0
    for N in (2, 3, 4):
        X = project_traceless_herm(rng.normal(size=(8, N, N)) + 1j * rng.normal(size=(8, N, N))) * 0.25
        n2 = N * N
        eye_n = np.eye(N, dtype=np.complex128)
        D = np.zeros((4 * n2, 4 * n2), dtype=np.complex128)
        for a in range(8):
            x = X[a]
            D += np.kron(W_ARR[a], np.kron(x, eye_n) + ETA_ARR[a] * np.kron(eye_n, x.T))
        ev = la.eigvalsh(D)
        T2_ref = float(np.sum(ev ** 2))
        T4_ref = float(np.sum(ev ** 4))
        SX = np.einsum("aik,akj->ij", X, X)
        Del = np.kron(SX, eye_n) + np.kron(eye_n, SX.conj()) - 2.0 * np.einsum("aij,akl->ikjl", X, X.conj()).reshape(n2, n2)
        del_ev = np.maximum(la.eigvalsh(0.5 * (Del + Del.conj().T)), 0.0)
        ld_ref = float(np.sum(np.log(0.05 + del_ev)))
        for ns_v in (0.0, -600.0, 602.0):
            S_ref = 96.0 * (-1.0 * T2_ref + 1.0 * T4_ref) + 0.5 * ns_v * ld_ref
            S_fast, G_fast, _ = action_and_grad_40(X, 96.0, -1.0, 1.0, ns_v, 0.05)
            max_s_err = max(max_s_err, abs(S_fast - S_ref) / max(abs(S_ref), 1.0))
            # Directional central finite difference against analytic gradient
            dX = project_traceless_herm(rng.normal(size=(8, N, N)) + 1j * rng.normal(size=(8, N, N)))
            dX /= float(np.linalg.norm(dX))
            eps = 1e-5
            Sp, _, _ = action_and_grad_40(X + eps * dX, 96.0, -1.0, 1.0, ns_v, 0.05)
            Sm, _, _ = action_and_grad_40(X - eps * dX, 96.0, -1.0, 1.0, ns_v, 0.05)
            fd = (Sp - Sm) / (2.0 * eps)
            an = float(np.real(np.sum(G_fast * dX.conj())))
            max_fd_err = max(max_fd_err, abs(fd - an) / max(abs(an), 1.0))
    _check(max_s_err < 1e-13, f"Action mismatch: {max_s_err}")
    _check(max_fd_err < 1e-8, f"Gradient FD mismatch: {max_fd_err}")
    return {"max_action_rel_err_vs_eigvalsh": _num(max_s_err), "max_grad_central_fd_rel_err": _num(max_fd_err)}


# ---------------------------------------------------------------------------
# 2. Spectral Measurements & MCMC Convergence Diagnostics
# ---------------------------------------------------------------------------
def measure_rich_spectrum(X: np.ndarray, sigmas: np.ndarray) -> dict:
    n_mat, N, _ = X.shape
    n2 = N * N
    SX = np.einsum("aik,akj->ij", X, X)
    eye_n = np.eye(N, dtype=np.complex128)
    Xf = X.reshape(n_mat, n2)
    D4 = (-2.0 * (Xf.T @ Xf.conj())).reshape(N, N, N, N).transpose(0, 2, 1, 3).copy()
    for k in range(N):
        D4[:, k, :, k] += SX
        D4[k, :, k, :] += SX.conj()
    Del = D4.reshape(n2, n2)
    Del = 0.5 * (Del + Del.conj().T)
    del_ev = np.maximum(la.eigvalsh(Del), 0.0)

    tot_n2 = float(np.sum(np.abs(X) ** 2))
    comm2 = 0.0
    for a in range(n_mat):
        for b in range(a + 1, n_mat):
            cm = X[a] @ X[b] - X[b] @ X[a]
            comm2 += float(np.sum(np.abs(cm) ** 2))
    C_all = comm2 / (tot_n2 * tot_n2 + 1e-30)

    dim_dm = 4 * n2
    D = np.zeros((dim_dm, dim_dm), dtype=np.complex128)
    for idx in range(n_mat):
        x = X[idx]
        D += np.kron(W_ARR[idx], np.kron(x, eye_n) + ETA_ARR[idx] * np.kron(eye_n, x.T))
    evals = la.eigvalsh(D)
    e2 = evals * evals
    tau2 = float(np.mean(e2))
    t2_safe = max(tau2, 1e-12)

    P_del = np.mean(np.exp(-sigmas[:, None] * (del_ev[None, :] / t2_safe)), axis=1)
    P_dm_raw = np.mean(np.exp(-sigmas[:, None] * (e2[None, :] / t2_safe)), axis=1)

    pos_lam = np.sort(np.abs(evals)) / math.sqrt(t2_safe)
    n_tot = len(pos_lam)
    lo_i, hi_i = max(2, int(0.15 * n_tot)), max(6, int(0.75 * n_tot))
    lx = np.log(np.maximum(pos_lam[lo_i:hi_i], 1e-12))
    ly = np.log(np.arange(lo_i + 1, hi_i + 1, dtype=np.float64))
    d_weyl_dm = float(np.polyfit(lx, ly, 1)[0]) if np.ptp(lx) > 1e-6 else 0.0

    del_pos = np.sort(del_ev[1:]) / t2_safe
    nd = len(del_pos)
    lo_d, hi_d = max(1, int(0.15 * nd)), max(5, int(0.75 * nd))
    lxd = np.log(np.maximum(del_pos[lo_d:hi_d], 1e-12))
    lyd = np.log(np.arange(lo_d + 1, hi_d + 1, dtype=np.float64))
    d_weyl_del = 2.0 * float(np.polyfit(lxd, lyd, 1)[0]) if np.ptp(lxd) > 1e-6 else 0.0

    return {
        "C_all": C_all, "P_del": P_del, "P_dm_raw": P_dm_raw,
        "min_DM2_over_tau2": float(np.min(e2) / t2_safe),
        "d_weyl_dm": d_weyl_dm, "d_weyl_del": d_weyl_del,
    }


def sample_momentum(rng: np.random.Generator, n_mat: int, N: int) -> np.ndarray:
    P_out = np.zeros((n_mat, N, N), dtype=np.complex128)
    for a in range(n_mat):
        M = np.zeros((N, N), dtype=np.complex128)
        for i in range(N):
            M[i, i] = rng.normal()
            for j in range(i + 1, N):
                v = (rng.normal() + 1j * rng.normal()) / math.sqrt(2.0)
                M[i, j] = v
                M[j, i] = v.conjugate()
        M -= (np.trace(M) / float(N)) * np.eye(N, dtype=np.complex128)
        P_out[a] = M
    return P_out


def split_rhat(chains: list[np.ndarray]) -> float:
    halves = []
    for c in chains:
        m = len(c) // 2
        halves.append(c[:m])
        halves.append(c[m:2 * m])
    n = len(halves[0])
    means = np.array([np.mean(h) for h in halves])
    var_s = np.array([np.var(h, ddof=1) for h in halves])
    W = float(np.mean(var_s))
    B = n * float(np.var(means, ddof=1))
    if W <= 1e-30:
        return float("inf") if B > 1e-30 else 1.0
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return math.sqrt(max(var_hat / W, 1.0))


def single_chain_geyer_ess(c: np.ndarray) -> float:
    """Single-chain Geyer initial-positive/monotone-sequence ESS with standard (0,1),(2,3),... pairs."""
    n = len(c)
    x = c - np.mean(c)
    v = float(np.dot(x, x)) / n
    if v <= 1e-30:
        return float(n)
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * f.conj())[:n] / (n * v)
    P_prev = float("inf")
    sum_P = 0.0
    for k in range(n // 2):
        pk = float(ac[2 * k] + ac[2 * k + 1])
        if pk <= 0.0:
            break
        pk = min(pk, P_prev)
        sum_P += pk
        P_prev = pk
    tau = max(-1.0 + 2.0 * sum_P, 1.0)
    return float(n) / tau


def geyer_ips_ess(chains: list[np.ndarray]) -> float:
    """Unsplit multi-chain pooled Geyer IPS ESS (capped at M*n) with cross-chain var_hat and (0,1),(2,3),... pairs."""
    M = len(chains)
    n = min(len(c) for c in chains)
    cs = [c[:n] for c in chains]
    means = np.array([np.mean(c) for c in cs])
    vars_ = np.array([np.var(c, ddof=1) for c in cs])
    W = float(np.mean(vars_))
    B = n * float(np.var(means, ddof=1)) if M > 1 else 0.0
    if W <= 1e-30:
        return 1.0 if B > 1e-30 else float(M * n)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    acov_mean = np.zeros(n, dtype=np.float64)
    for c in cs:
        x = c - np.mean(c)
        f = np.fft.rfft(x, n=2 * n)
        acov_mean += np.fft.irfft(f * f.conj())[:n] / float(n)
    acov_mean /= float(M)
    # Combined cross-chain autocorrelation rho_t = 1 - (W - W_t) / var_hat (Vehtari et al. 2021)
    rho = 1.0 - (W - acov_mean) / var_hat
    rho[0] = 1.0
    P_prev = float("inf")
    sum_P = 0.0
    for k in range(n // 2):
        pk = float(rho[2 * k] + rho[2 * k + 1])
        if pk <= 0.0:
            break
        pk = min(pk, P_prev)
        sum_P += pk
        P_prev = pk
    tau = max(-1.0 + 2.0 * sum_P, 1.0)
    return float(M * n) / tau


def _otsu_threshold(t2_vals: np.ndarray) -> float:
    lo_q, hi_q = float(np.min(t2_vals)), float(np.max(t2_vals))
    if hi_q - lo_q <= 1e-12:
        return 0.5 * (lo_q + hi_q)
    grid = np.linspace(lo_q, hi_q, 512)[1:-1]
    seps = np.full(len(grid), -1.0, dtype=np.float64)
    for idx_g, th in enumerate(grid):
        m1 = t2_vals < th
        w1 = float(np.mean(m1))
        w2 = 1.0 - w1
        if w1 < 0.05 or w2 < 0.05:
            continue
        seps[idx_g] = w1 * w2 * ((float(np.mean(t2_vals[m1])) - float(np.mean(t2_vals[~m1]))) ** 2)
    best_sep = float(np.max(seps))
    if best_sep < 0.0:
        return 0.5 * (lo_q + hi_q)
    # Center across any flat-maximum plateau (e.g. an empty inter-branch gap):
    plateau = grid[seps >= best_sep * (1.0 - 1e-12)]
    th_plat = 0.5 * (float(plateau[0]) + float(plateau[-1]))
    m_lo = t2_vals < th_plat
    if np.any(m_lo) and np.any(~m_lo):
        gap_lo = float(np.max(t2_vals[m_lo]))
        gap_hi = float(np.min(t2_vals[~m_lo]))
        if gap_hi > gap_lo:
            return 0.5 * (gap_lo + gap_hi)
    return th_plat


def detect_ordered_branch_transition(c_t2: np.ndarray, th: float, hb: float, min_dwell: int = 20) -> dict:
    """Ordered contiguous-dwell branch-crossing detector strictly from time-ordered tau_2(t).
    Primary crossing uses the exact Otsu midpoint (th, hb=0) with contiguous dwell >= min_dwell on each side;
    deep_core_switched additionally checks contiguous dwell >= min_dwell outside the +-hb barrier corridor."""
    def _scan(lo_cut: float, hi_cut: float):
        n = len(c_t2)
        states = np.zeros(n, dtype=np.int8)
        states[c_t2 < lo_cut] = -1
        states[c_t2 > hi_cut] = +1
        runs = []
        max_lo, max_hi = 0, 0
        i = 0
        while i < n:
            s = int(states[i])
            j = i + 1
            while j < n and int(states[j]) == s:
                j += 1
            run_len = j - i
            if s == -1:
                max_lo = max(max_lo, run_len)
            elif s == +1:
                max_hi = max(max_hi, run_len)
            if s != 0 and run_len >= min_dwell:
                runs.append((s, i, j))
            i = j
        sw, step, direc = False, None, None
        for k in range(1, len(runs)):
            if runs[k][0] != runs[k - 1][0]:
                sw = True
                step = int(runs[k][1])
                direc = "low_to_high" if runs[k][0] == +1 else "high_to_low"
                break
        return sw, step, direc, int(max_lo), int(max_hi)

    sw_mid, step_mid, dir_mid, lo_mid, hi_mid = _scan(th, th)
    sw_core, _, _, lo_core, hi_core = _scan(th - hb, th + hb)
    return {
        "switched": sw_mid,
        "transition_step": step_mid,
        "direction": dir_mid,
        "max_low_dwell_midpoint": lo_mid,
        "max_high_dwell_midpoint": hi_mid,
        "deep_core_15pct_switched": sw_core,
        "max_low_dwell_deep_core": lo_core,
        "max_high_dwell_deep_core": hi_core,
    }


def otsu_two_branch_decomp(t2_list: list[np.ndarray], t4_all: np.ndarray, factor: float) -> dict:
    """Deterministic 1D Otsu two-branch decomposition + post-Otsu Gaussian-baseline Ashman's D + contiguous chain-block refit jackknife SE."""
    t2_all = np.concatenate(t2_list)
    best_th = _otsu_threshold(t2_all)
    m_low = t2_all < best_th
    m_high = ~m_low
    t2_low = float(np.mean(t2_all[m_low]))
    t2_high = float(np.mean(t2_all[m_high]))
    dt2 = t2_high - t2_low
    s_low = float(np.std(t2_all[m_low], ddof=1))
    s_high = float(np.std(t2_all[m_high], ddof=1))
    ashman_D = math.sqrt(2.0) * abs(dt2) / max(math.sqrt(s_low ** 2 + s_high ** 2), 1e-12)
    d_gauss_split = (2.0 * math.sqrt(2.0 / math.pi)) / math.sqrt(1.0 - 2.0 / math.pi)
    e_low = float((t2_low ** 2) / np.mean(t4_all[m_low]))
    e_high = float((t2_high ** 2) / np.mean(t4_all[m_high]))

    # Contiguous chain-block jackknife (16 blocks = 4 chains x 4 contiguous array_split blocks),
    # refitting the Otsu threshold on every leave-one-block-out replicate:
    blocks = []
    for c in t2_list:
        blocks.extend(np.array_split(c, 4))
    n_blk = len(blocks)

    def _eval_branch_xi(arr: np.ndarray, th_val: float, frac: float) -> tuple[float, float, int, int]:
        ml0 = arr < th_val
        mh0 = ~ml0
        dt = float(np.mean(arr[mh0])) - float(np.mean(arr[ml0])) if (np.any(ml0) and np.any(mh0)) else 0.0
        hb = frac * dt
        ml = arr < (th_val - hb) if frac > 0.0 else ml0
        mh = arr > (th_val + hb) if frac > 0.0 else mh0
        n_l, n_h = int(np.sum(ml)), int(np.sum(mh))
        xl = float(factor * np.var(arr[ml])) if n_l > 20 else float(factor * np.var(arr[ml0]))
        xh = float(factor * np.var(arr[mh])) if n_h > 20 else float(factor * np.var(arr[mh0]))
        return xl, xh, n_l, n_h

    jk_ths = []
    jk_arrs = []
    for lv in range(n_blk):
        arr_lv = np.concatenate([blocks[i] for i in range(n_blk) if i != lv])
        jk_arrs.append(arr_lv)
        jk_ths.append(_otsu_threshold(arr_lv))

    def _jk_pair(frac: float) -> tuple[float, float, float, float, int, int]:
        xl, xh, n_l, n_h = _eval_branch_xi(t2_all, best_th, frac)
        j_lo = np.empty(n_blk, dtype=np.float64)
        j_hi = np.empty(n_blk, dtype=np.float64)
        for lv in range(n_blk):
            j_lo[lv], j_hi[lv], _, _ = _eval_branch_xi(jk_arrs[lv], jk_ths[lv], frac)
        se_l = math.sqrt(((n_blk - 1.0) / n_blk) * float(np.sum((j_lo - np.mean(j_lo)) ** 2)))
        se_h = math.sqrt(((n_blk - 1.0) / n_blk) * float(np.sum((j_hi - np.mean(j_hi)) ** 2)))
        return xl, se_l, xh, se_h, n_l, n_h

    xi_low_raw, se_low_raw, xi_high_raw, se_high_raw, n_lo_raw, n_hi_raw = _jk_pair(0.0)
    trim_sens = {}
    for frac in (0.10, 0.15, 0.20):
        xl_p, sel_p, xh_p, seh_p, n_lp, n_hp = _jk_pair(frac)
        trim_sens[f"halfband_{int(frac * 100)}pct"] = {
            "n_low": n_lp, "n_high": n_hp,
            "Xi_low": _num(xl_p, 4), "Xi_low_se": _num(sel_p, 4),
            "Xi_high": _num(xh_p, 4), "Xi_high_se": _num(seh_p, 4),
        }
    nom = trim_sens["halfband_15pct"]
    xi_low_pure, xi_high_pure = nom["Xi_low"], nom["Xi_high"]
    return {
        "threshold_tau2": _num(best_th, 5),
        "ashman_D_post_otsu": _num(ashman_D, 4),
        "ashman_D_unimodal_gaussian_baseline": _num(d_gauss_split, 4),
        "n_low_raw": n_lo_raw, "n_high_raw": n_hi_raw,
        "n_low_pure": nom["n_low"], "n_high_pure": nom["n_high"],
        "frac_low": _num(float(np.mean(m_low)), 4),
        "frac_high": _num(float(np.mean(m_high)), 4),
        "tau2_low": _num(t2_low, 5),
        "tau2_high": _num(t2_high, 5),
        "delta_tau2_branch_sep": _num(dt2, 5),
        "E_low": _num(e_low, 5),
        "E_high": _num(e_high, 5),
        "Xi_branch_low_raw": _num(xi_low_raw, 4),
        "Xi_branch_low_raw_se": _num(se_low_raw, 4),
        "Xi_branch_high_raw": _num(xi_high_raw, 4),
        "Xi_branch_high_raw_se": _num(se_high_raw, 4),
        "Xi_branch_low_pure": xi_low_pure,
        "Xi_branch_low_pure_se": nom["Xi_low_se"],
        "Xi_branch_high_pure": xi_high_pure,
        "Xi_branch_high_pure_se": nom["Xi_high_se"],
        "Xi_branch_15pct_pure_max": _num(max(xi_low_pure, xi_high_pure), 4),
        "trim_sensitivity": trim_sens,
    }


def jackknife_xi_se(chains_t2: list[np.ndarray], factor: float) -> tuple[float, float]:
    blocks = []
    for c in chains_t2:
        blocks.extend(np.array_split(c, 4))
    all_v = np.concatenate(blocks)
    xi_full = factor * float(np.var(all_v))
    B = len(blocks)
    jvals = np.array([factor * float(np.var(np.concatenate([blocks[i] for i in range(B) if i != lv]))) for lv in range(B)])
    se = math.sqrt(((B - 1.0) / B) * float(np.sum((jvals - np.mean(jvals)) ** 2)))
    return xi_full, se


def run_single_chain(job: dict) -> dict:
    N = job["N"]
    g2, g4, n_f = job["g2"], job["g4"], job["n_f"]
    n_s, m_s2 = job["n_s"], job["m_s2"]
    steps, burn, dt, n_leap = job["steps"], job["burn"], job["dt"], job["n_leap"]
    meas_every = job["meas_every"]

    rng = np.random.default_rng(job["seed"])
    X = project_traceless_herm(rng.normal(size=(8, N, N)) + 1j * rng.normal(size=(8, N, N))) * job["init_scale"]
    S, G, obs = action_and_grad_40(X, n_f, g2, g4, n_s, m_s2)

    n_keep = steps - burn
    t2_h = np.empty(n_keep, dtype=np.float64)
    t4_h = np.empty(n_keep, dtype=np.float64)
    vir_h = np.empty(n_keep, dtype=np.float64)
    sigmas = np.geomspace(0.02, 80.0, 120)

    c_list, min_dm2_list, wd_dm_list, wd_del_list = [], [], [], []
    P_del_sum = np.zeros_like(sigmas)
    P_dm_raw_sum = np.zeros_like(sigmas)
    n_meas = 0
    acc = 0
    divs = 0

    for st in range(steps):
        if st < 50:
            step_dt = 0.35 * dt
            nl = n_leap
        else:
            step_dt = dt
            nl = int(rng.integers(max(4, n_leap - 2), n_leap + 3))
        P = sample_momentum(rng, 8, N)
        H0 = S + 0.5 * float(np.real(np.sum(P * P.conj())))
        Xp = X.copy()
        Pp = P.copy()
        Gp = G.copy()
        Pp -= 0.5 * step_dt * Gp
        ok = True
        for lp in range(nl):
            Xp = project_traceless_herm(Xp + step_dt * Pp)
            Sp, Gp, obsp = action_and_grad_40(Xp, n_f, g2, g4, n_s, m_s2)
            if not math.isfinite(Sp):
                ok = False
                break
            Pp -= (step_dt if lp < nl - 1 else 0.5 * step_dt) * Gp
        if ok:
            dH = (Sp + 0.5 * float(np.real(np.sum(Pp * Pp.conj())))) - H0
            if not math.isfinite(dH) or abs(dH) > 500.0:
                divs += 1
            elif dH <= 0.0 or rng.random() < math.exp(-dH):
                X, S, G, obs = Xp, Sp, Gp, obsp
                if st >= burn:
                    acc += 1
        else:
            divs += 1

        if st >= burn:
            k = st - burn
            t2_h[k] = obs["tau2"]
            t4_h[k] = obs["tau4"]
            vir_h[k] = obs["virial"]
            if k % meas_every == 0:
                m = measure_rich_spectrum(X, sigmas)
                c_list.append(m["C_all"])
                min_dm2_list.append(m["min_DM2_over_tau2"])
                wd_dm_list.append(m["d_weyl_dm"])
                wd_del_list.append(m["d_weyl_del"])
                P_del_sum += m["P_del"]
                P_dm_raw_sum += m["P_dm_raw"]
                n_meas += 1

    factor = 2.0 * g4 * n_f * 4.0 * (N * N)
    return {
        "row_idx": job["row_idx"], "row_id": job["row_id"], "chain_idx": job["chain_idx"],
        "init_tag": "cold" if job["chain_idx"] < 2 else "hot",
        "acc": acc / float(n_keep), "divs": divs,
        "t2": t2_h, "t4": t4_h, "vir": vir_h,
        "t2_mean": float(np.mean(t2_h)),
        "E_chain": float(np.mean(t2_h) ** 2 / np.mean(t4_h)),
        "Xi_within": float(factor * np.var(t2_h)),
        "C_mean": float(np.mean(c_list)),
        "min_dm2": float(np.mean(min_dm2_list)),
        "d_weyl_dm": float(np.mean(wd_dm_list)),
        "d_weyl_del": float(np.mean(wd_del_list)),
        "P_del": P_del_sum / max(n_meas, 1),
        "P_dm_raw": P_dm_raw_sum / max(n_meas, 1),
        "sigmas": sigmas,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()

    chk = verify_action_and_grad_startup()
    print(f"[STARTUP CHECK] action_err={chk['max_action_rel_err_vs_eigvalsh']:.2e}, grad_fd_err={chk['max_grad_central_fd_rel_err']:.2e}", flush=True)

    # Magic 4D dimensions: N = 10 (CP^2_F & S^4_F), N = 15 (CP^2_F), N = 20 (S^4_F)
    specs = [
        # N = 10 (7 points covering condensed -> near-4D -> 1st-order coexistence -> UV-2D)
        dict(row_id="N10_adj0",    N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,     m_s2=0.05, steps=2200, burn=600,  dt=0.00180, n_leap=16, meas_every=40, c_sc=0.025, h_sc=0.075),
        dict(row_id="N10_adj300",  N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-300.0,  m_s2=0.05, steps=2200, burn=600,  dt=0.00140, n_leap=16, meas_every=40, c_sc=0.025, h_sc=0.075),
        dict(row_id="N10_adj600",  N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-600.0,  m_s2=0.05, steps=2400, burn=800,  dt=0.00110, n_leap=18, meas_every=40, c_sc=0.025, h_sc=0.080),
        dict(row_id="N10_adj1200", N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-1200.0, m_s2=0.05, steps=2600, burn=800,  dt=0.00080, n_leap=20, meas_every=50, c_sc=0.030, h_sc=0.090),
        dict(row_id="N10_adj1800", N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-1800.0, m_s2=0.05, steps=2600, burn=800,  dt=0.00060, n_leap=18, meas_every=50, c_sc=0.030, h_sc=0.095),
        dict(row_id="N10_adj2400", N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-2400.0, m_s2=0.05, steps=2600, burn=800,  dt=0.00060, n_leap=20, meas_every=50, c_sc=0.040, h_sc=0.105),
        dict(row_id="N10_adj4800", N=10, g2=-1.0, g4=1.0, n_f=96.0, n_s=-4800.0, m_s2=0.05, steps=2600, burn=800,  dt=0.00045, n_leap=20, meas_every=50, c_sc=0.050, h_sc=0.120),
        # N = 15 (CP^2_F: 5 key points)
        dict(row_id="N15_adj0",    N=15, g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,     m_s2=0.05, steps=1600, burn=400,  dt=0.00130, n_leap=14, meas_every=50, c_sc=0.018, h_sc=0.055),
        dict(row_id="N15_adj600",  N=15, g2=-1.0, g4=1.0, n_f=96.0, n_s=-600.0,  m_s2=0.05, steps=1600, burn=500,  dt=0.00080, n_leap=16, meas_every=50, c_sc=0.020, h_sc=0.060),
        dict(row_id="N15_adj1800", N=15, g2=-1.0, g4=1.0, n_f=96.0, n_s=-1800.0, m_s2=0.05, steps=1600, burn=500,  dt=0.00045, n_leap=16, meas_every=50, c_sc=0.025, h_sc=0.070),
        dict(row_id="N15_adj2400", N=15, g2=-1.0, g4=1.0, n_f=96.0, n_s=-2400.0, m_s2=0.05, steps=1500, burn=500,  dt=0.00028, n_leap=16, meas_every=50, c_sc=0.020, h_sc=0.050),
        dict(row_id="N15_adj4800", N=15, g2=-1.0, g4=1.0, n_f=96.0, n_s=-4800.0, m_s2=0.05, steps=1900, burn=650,  dt=0.00018, n_leap=16, meas_every=50, c_sc=0.018, h_sc=0.042),
        # N = 20 (S^4_F: 5 key converged points spanning condensed -> pre-transition -> coexistence -> UV-2D)
        dict(row_id="N20_adj0",    N=20, g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,     m_s2=0.05, steps=1200, burn=350,  dt=0.00100, n_leap=12, meas_every=50, c_sc=0.015, h_sc=0.045),
        dict(row_id="N20_adj600",  N=20, g2=-1.0, g4=1.0, n_f=96.0, n_s=-600.0,  m_s2=0.05, steps=1200, burn=400,  dt=0.00032, n_leap=12, meas_every=50, c_sc=0.015, h_sc=0.038),
        dict(row_id="N20_adj1200", N=20, g2=-1.0, g4=1.0, n_f=96.0, n_s=-1200.0, m_s2=0.05, steps=2400, burn=1000, dt=0.00034, n_leap=14, meas_every=40, c_sc=0.018, h_sc=0.034),
        dict(row_id="N20_adj1800", N=20, g2=-1.0, g4=1.0, n_f=96.0, n_s=-1800.0, m_s2=0.05, steps=2400, burn=1000, dt=0.00028, n_leap=14, meas_every=40, c_sc=0.016, h_sc=0.044),
        dict(row_id="N20_adj4800", N=20, g2=-1.0, g4=1.0, n_f=96.0, n_s=-4800.0, m_s2=0.05, steps=2400, burn=1000, dt=0.00015, n_leap=14, meas_every=40, c_sc=0.014, h_sc=0.028),
    ]

    jobs = []
    for ir, sp in enumerate(specs):
        for ch in range(4):
            j = dict(sp)
            j["row_idx"] = ir
            j["chain_idx"] = ch
            j["seed"] = 140000 + 100 * ir + ch
            j["init_scale"] = sp["c_sc"] if ch < 2 else sp["h_sc"]
            jobs.append(j)

    print(f"Launching {len(jobs)} deterministic Magic-N HMC chains ({len(specs)} rows x 4 chains) on {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(run_single_chain, jobs))

    # Sort deterministically by (row_idx, chain_idx)
    results.sort(key=lambda r: (r["row_idx"], r["chain_idx"]))
    by_row = {sp["row_id"]: [] for sp in specs}
    for r in results:
        by_row[r["row_id"]].append(r)

    rows_out = []
    print("\nROW          | acc   div Rh     ESS    |virZ| | tau2   E_eff  minD2  Xi_pool+-SE     Xi_w_max | ds_DM  dW_DM | ds_Del", flush=True)
    print("-" * 124, flush=True)
    for sp in specs:
        rs = by_row[sp["row_id"]]
        N = sp["N"]
        d_dof = 8.0 * (N * N - 1)
        t2_list = [r["t2"] for r in rs]
        vir_list = [r["vir"] for r in rs]
        t2_all = np.concatenate(t2_list)
        t4_all = np.concatenate([r["t4"] for r in rs])
        vir_all = np.concatenate(vir_list)
        rh = split_rhat(t2_list)
        ess = geyer_ips_ess(t2_list)
        vir_ess = max(geyer_ips_ess(vir_list), 1.0)
        vir_se = float(np.std(vir_all, ddof=1)) / math.sqrt(vir_ess)
        vir_z = abs(float(np.mean(vir_all)) - d_dof) / max(vir_se, 1e-12)
        per_chain_vir_z = []
        for vc in vir_list:
            v_ess_c = max(single_chain_geyer_ess(vc), 1.0)
            v_se_c = float(np.std(vc, ddof=1)) / math.sqrt(v_ess_c)
            per_chain_vir_z.append(abs(float(np.mean(vc)) - d_dof) / max(v_se_c, 1e-12))

        factor = 2.0 * sp["g4"] * sp["n_f"] * 4.0 * (N * N)
        xi_pool, xi_se = jackknife_xi_se(t2_list, factor)
        xi_w_vals = [r["Xi_within"] for r in rs]
        xi_w_mean = float(np.mean(xi_w_vals))
        xi_w_max = float(np.max(xi_w_vals))
        coex_cand = otsu_two_branch_decomp(t2_list, t4_all, factor)
        # Post-Otsu Ashman D threshold 4.0 >> unimodal Gaussian split baseline 2.6472:
        is_bimodal = (rh >= 1.10 and coex_cand["ashman_D_post_otsu"] > 4.0)
        if rh < 1.10:
            # Verify no rapidly-tunneling bimodal row is silently classified as pure_phase:
            _check(coex_cand["ashman_D_post_otsu"] < 3.5, f"Low-Rhat row {sp['row_id']} has high Ashman D={coex_cand['ashman_D_post_otsu']}")
        phase_regime = "coexistence" if is_bimodal else ("non_mixed" if rh >= 1.10 else "pure_phase")
        coex = coex_cand if rh >= 1.10 else None
        # Non-circular ordered contiguous-dwell transition detector on time-ordered tau_2(t)
        # assessed explicitly on coexistence / non-mixed rows (rh >= 1.10):
        trans_info = []
        if coex is not None:
            th_o = coex["threshold_tau2"]
            hb_o = 0.15 * coex["delta_tau2_branch_sep"]
            for c_t2 in t2_list:
                ti = detect_ordered_branch_transition(c_t2, th_o, hb_o, min_dwell=20)
                ti["dwell_assessed"] = True
                trans_info.append(ti)
            n_tunnel_chains = int(sum(bool(ti["switched"]) for ti in trans_info))
            xi_non_tunnel = [v for v, ti in zip(xi_w_vals, trans_info) if not ti["switched"]]
        else:
            trans_info = [{"dwell_assessed": False, "switched": None, "transition_step": None, "direction": None,
                           "max_low_dwell_midpoint": None, "max_high_dwell_midpoint": None,
                           "deep_core_15pct_switched": None,
                           "max_low_dwell_deep_core": None, "max_high_dwell_deep_core": None} for _ in t2_list]
            n_tunnel_chains = None
            xi_non_tunnel = list(xi_w_vals)
        chain_switched = [ti["switched"] for ti in trans_info]

        P_del = np.mean([r["P_del"] for r in rs], axis=0)
        P_dm_raw = np.mean([r["P_dm_raw"] for r in rs], axis=0)
        sigmas = rs[0]["sigmas"]
        ds_del = -2.0 * np.gradient(np.log(np.maximum(P_del, 1e-300)), np.log(sigmas))
        ds_dm_raw = -2.0 * np.gradient(np.log(np.maximum(P_dm_raw, 1e-300)), np.log(sigmas))
        idx_dm_max = int(np.argmax(ds_dm_raw))
        idx_del_max = int(np.argmax(ds_del))
        ds_dm_prof = []
        for s_ref in (0.05, 0.2, 1.0, 4.0, 16.0, 64.0):
            k_sig = int(np.argmin(np.abs(sigmas - s_ref)))
            ds_dm_prof.append({
                "sigma_target": s_ref,
                "sigma_eval": _num(float(sigmas[k_sig]), 5),
                "ds_dm": _num(float(ds_dm_raw[k_sig]), 4),
            })

        per_chain = [
            {"chain": r["chain_idx"], "init": r["init_tag"], "acc": _num(r["acc"], 4), "divs": int(r["divs"]),
             "virial_z": _num(per_chain_vir_z[k_ch], 4),
             "dwell_assessed": trans_info[k_ch]["dwell_assessed"],
             "branch_transition_tau2": chain_switched[k_ch],
             "transition_step": trans_info[k_ch]["transition_step"],
             "transition_direction": trans_info[k_ch]["direction"],
             "max_low_dwell_midpoint": trans_info[k_ch]["max_low_dwell_midpoint"],
             "max_high_dwell_midpoint": trans_info[k_ch]["max_high_dwell_midpoint"],
             "deep_core_15pct_switched": trans_info[k_ch]["deep_core_15pct_switched"],
             "tau2": _num(r["t2_mean"], 5), "E_eff": _num(r["E_chain"], 5), "min_DM2": _num(r["min_dm2"], 5),
             "Xi_within": _num(r["Xi_within"], 4), "d_weyl_dm": _num(r["d_weyl_dm"], 4)}
            for k_ch, r in enumerate(rs)
        ]
        accs_c = [r["acc"] for r in rs]
        row = {
            "row_id": sp["row_id"], "N": N, "c_adj": float(-sp["n_s"]),
            "phase_regime": phase_regime,
            "ashman_D_post_otsu": coex_cand["ashman_D_post_otsu"],
            "steps": sp["steps"], "burn": sp["burn"], "dt": sp["dt"],
            "acc": _num(float(np.mean(accs_c)), 4),
            "acc_min": _num(float(np.min(accs_c)), 4),
            "acc_max": _num(float(np.max(accs_c)), 4),
            "divs": int(sum(r["divs"] for r in rs)),
            "rhat_t2": _num(rh, 5),
            "ess_t2": _num(ess, 5),
            "virial_z": _num(vir_z, 4),
            "max_per_chain_virial_z": _num(float(np.max(per_chain_vir_z)), 4),
            "tau2": _num(float(np.mean(t2_all)), 5),
            "E_eff": _num(float(np.mean(t2_all) ** 2 / np.mean(t4_all)), 5),
            "min_DM2_over_tau2": _num(float(np.mean([r["min_dm2"] for r in rs])), 5),
            "C_all": _num(float(np.mean([r["C_mean"] for r in rs])), 5),
            "Xi_pool": _num(xi_pool, 5), "Xi_se": _num(xi_se, 5),
            "Xi_within_mean": _num(xi_w_mean, 4),
            "Xi_within_max": _num(xi_w_max, 4),
            "Xi_within_non_tunnel_max": _num(float(max(xi_non_tunnel)), 4) if xi_non_tunnel else None,
            "n_tunnel_chains": n_tunnel_chains,
            "Xi_within_all_below_11_6": bool(xi_w_max < XI_CAUSAL_CEILING),
            "coexistence_decomp": coex,
            "ds_dm_raw_max": _num(float(ds_dm_raw[idx_dm_max]), 4),
            "ds_dm_raw_sigma_star": _num(float(sigmas[idx_dm_max]), 4),
            "ds_dm_profile": ds_dm_prof,
            "d_weyl_dm": _num(float(np.mean([r["d_weyl_dm"] for r in rs])), 4),
            "ds_del_max": _num(float(ds_del[idx_del_max]), 4),
            "ds_del_sigma_star": _num(float(sigmas[idx_del_max]), 4),
            "d_weyl_del": _num(float(np.mean([r["d_weyl_del"] for r in rs])), 4),
            "per_chain": per_chain,
        }
        rows_out.append(row)
        print(f"{row['row_id']:12s} | {row['acc']:5.3f} {row['divs']:3d} {row['rhat_t2']:6.4f} {row['ess_t2']:6.1f} {row['virial_z']:5.2f} | "
              f"{row['tau2']:6.4f} {row['E_eff']:6.4f} {row['min_DM2_over_tau2']:6.4f} "
              f"{row['Xi_pool']:7.3f}+-{row['Xi_se']:6.3f} {row['Xi_within_max']:8.3f} | "
              f"{row['ds_dm_raw_max']:6.2f} {row['d_weyl_dm']:6.2f} | {row['ds_del_max']:6.2f}", flush=True)

    print("\nCOEXISTENCE DECOMPOSITION (rhat_t2 >= 1.10):")
    for r in rows_out:
        if r["phase_regime"] == "coexistence":
            c = r["coexistence_decomp"]
            print(f"  {r['row_id']:12s}: tau2_lo={c['tau2_low']:.5f} (E={c['E_low']:.4f}) vs tau2_hi={c['tau2_high']:.5f} (E={c['E_high']:.4f}), "
                  f"dtau2={c['delta_tau2_branch_sep']:.5f}, D={c['ashman_D_post_otsu']:.2f}, Xi_raw=({c['Xi_branch_low_raw']:.3f},{c['Xi_branch_high_raw']:.3f}), "
                  f"Xi_15pct=({c['Xi_branch_low_pure']:.3f},{c['Xi_branch_high_pure']:.3f}), n_tunnel={r['n_tunnel_chains']}", flush=True)

    # Hard quality assertions across the suite:
    # Synthetic empty-gap Otsu centering self-check:
    _rng_otsu = np.random.default_rng(12345)
    _gapped = np.concatenate([1.0 + 0.01 * _rng_otsu.normal(size=500), 2.0 + 0.01 * _rng_otsu.normal(size=500)])
    _th_gap = _otsu_threshold(_gapped)
    _check(1.45 < _th_gap < 1.55, f"Otsu centering check failed on empty-gap test: th={_th_gap}")
    pure_rows = [r for r in rows_out if r["phase_regime"] == "pure_phase"]
    coex_rows = [r for r in rows_out if r["phase_regime"] == "coexistence"]
    uv2d_rows = [r for r in rows_out if abs(r["c_adj"] - 4800.0) < 1e-6]
    _check(all(r["divs"] == 0 for r in rows_out), "Non-zero divergences detected!")
    _check(all(r["virial_z"] < 3.0 for r in rows_out), "Virial conservation |z| >= 3 detected!")
    _check(len(pure_rows) >= 10, "Unexpectedly few converged pure-phase rows!")
    _check(all(r["Xi_pool"] < XI_CAUSAL_CEILING and r["Xi_within_all_below_11_6"] for r in pure_rows), "Pure-phase Xi exceeded 11/6!")
    _check(all(r["coexistence_decomp"]["Xi_branch_15pct_pure_max"] < XI_CAUSAL_CEILING for r in coex_rows), "15%-trimmed point-estimate branch Xi inside coexistence band exceeded 11/6!")
    _check((len(uv2d_rows) == 3 and all(r["phase_regime"] == "pure_phase" and 1.85 <= r["ds_dm_raw_max"] <= 2.10
                                       and r["min_DM2_over_tau2"] < 0.002 for r in uv2d_rows)), "Magic-N UV-2D reduction assertion failed!")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "ess_definition": "unsplit_pooled_geyer_ips_capped_at_M_times_n",
        "startup_verification": chk,
        "causal_ceiling_11_6": _num(XI_CAUSAL_CEILING),
        "total_chains": len(jobs),
        "coexistence_chains_dwell_assessed": int(sum(len(r["per_chain"]) for r in coex_rows)),
        "pure_phase_chains_unimodal_checked": int(sum(len(r["per_chain"]) for r in pure_rows)),
        "total_divs": int(sum(r["divs"] for r in rows_out)),
        "pure_phase_count": len(pure_rows),
        "coexistence_count": len(coex_rows),
        "all_pure_phases_below_11_6": True,
        "otsu_15pct_trimmed_point_est_below_11_6": True,
        "rows": rows_out,
    }
    if not args.no_write:
        OUT_JSON.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        print(f"\nWrote {OUT_JSON} ({len(jobs)} chains) in {time.perf_counter() - t0:.1f} s.", flush=True)
    else:
        print(f"\nVerified (--no-write, {len(jobs)} chains) in {time.perf_counter() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
