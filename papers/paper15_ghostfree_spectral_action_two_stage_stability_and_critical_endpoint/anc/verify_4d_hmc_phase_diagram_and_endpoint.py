#!/usr/bin/env python3
"""
Paper XV (Part II, Paper 5) -- Standalone Verification Script 3:
Deterministic 96-Chain 4D (4,0) Traceless su(N)^8 HMC 2D Phase Diagram in (g_2, c_adj):
Track A Adjoint Crossover Region (N = 8, 10, 15) and Track B Pure-Quartic Coexistence Diagnostics.

100% standalone, pure 7-bit ASCII, bit-for-bit deterministic, zero PyTorch (NumPy/SciPy).
Outputs: anc/4d_hmc_phase_diagram_and_endpoint_results.json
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
from scipy.stats import gaussian_kde, norm as sp_norm, rankdata


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "4d_hmc_phase_diagram_and_endpoint_results.json"
XI_CAUSAL_CEILING = 11.0 / 6.0


def _num(x, sig: int = 8):
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    xf = float(x)
    return float(f"{xf:.{sig}g}") if math.isfinite(xf) else None


# ---------------------------------------------------------------------------
# 1. Exact 4D (4,0) Clifford Words and O(N^3) + LAPACK Cholesky Action/Grad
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


def action_and_grad_40(X: np.ndarray, n_f: float, g2: float, g4: float, n_s: float = 0.0, m_s2: float = 0.05):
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
        P = np.trace(R4, axis1=1, axis2=3) + np.trace(R4, axis1=0, axis2=2).T
        g_SX = np.matmul(X, P) + np.matmul(P, X)
        R_ijkl = R4.transpose(0, 2, 1, 3).reshape(n2, n2)
        t1 = (-2.0 * (Xf @ R_ijkl.T)).reshape(n_mat, N, N)
        G_X += 0.5 * n_s * (g_SX + t1 + np.swapaxes(t1.conj(), -1, -2))

    G_X = project_traceless_herm(G_X)
    return float(S), G_X, {"tau2": T2 / float(dim_dm), "tau4": T4 / float(dim_dm), "virial": float(vir_grav + vir_scal)}


def verify_action_and_grad_startup() -> dict:
    rng = np.random.default_rng(15301)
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
        for ns_v in (0.0, -450.0):
            S_ref = 96.0 * (-0.30 * T2_ref + 1.0 * T4_ref) + 0.5 * ns_v * ld_ref
            S_fast, G_fast, _ = action_and_grad_40(X, 96.0, -0.30, 1.0, ns_v, 0.05)
            max_s_err = max(max_s_err, abs(S_fast - S_ref) / max(abs(S_ref), 1.0))
            dX = project_traceless_herm(rng.normal(size=(8, N, N)) + 1j * rng.normal(size=(8, N, N)))
            dX /= float(np.linalg.norm(dX))
            eps = 1e-5
            Sp, _, _ = action_and_grad_40(X + eps * dX, 96.0, -0.30, 1.0, ns_v, 0.05)
            Sm, _, _ = action_and_grad_40(X - eps * dX, 96.0, -0.30, 1.0, ns_v, 0.05)
            fd = (Sp - Sm) / (2.0 * eps)
            an = float(np.real(np.sum(G_fast * dX.conj())))
            max_fd_err = max(max_fd_err, abs(fd - an) / max(abs(an), 1.0))
    _check(max_s_err < 1e-13 and max_fd_err < 1e-8)
    return {"max_action_rel_err": _num(max_s_err), "max_grad_fd_rel_err": _num(max_fd_err)}


def measure_spectrum(X: np.ndarray, sigmas: np.ndarray) -> dict:
    n_mat, N, _ = X.shape
    n2 = N * N
    SX = np.einsum("aik,akj->ij", X, X)
    eye_n = np.eye(N, dtype=np.complex128)
    Xf = X.reshape(n_mat, n2)
    D4 = (-2.0 * (Xf.T @ Xf.conj())).reshape(N, N, N, N).transpose(0, 2, 1, 3).copy()
    for k in range(N):
        D4[:, k, :, k] += SX
        D4[k, :, k, :] += SX.conj()
    Del = 0.5 * (D4.reshape(n2, n2) + D4.reshape(n2, n2).conj().T)
    del_ev = np.maximum(la.eigvalsh(Del), 0.0)

    dim_dm = 4 * n2
    D = np.zeros((dim_dm, dim_dm), dtype=np.complex128)
    for idx in range(n_mat):
        x = X[idx]
        D += np.kron(W_ARR[idx], np.kron(x, eye_n) + ETA_ARR[idx] * np.kron(eye_n, x.T))
    evals = la.eigvalsh(D)
    e2 = evals * evals
    t2_safe = max(float(np.mean(e2)), 1e-12)
    P_del = np.mean(np.exp(-sigmas[:, None] * (del_ev[None, :] / t2_safe)), axis=1)
    P_dm_raw = np.mean(np.exp(-sigmas[:, None] * (e2[None, :] / t2_safe)), axis=1)

    pos_lam = np.sort(np.abs(evals)) / math.sqrt(t2_safe)
    n_tot = len(pos_lam)
    lo_i, hi_i = max(2, int(0.15 * n_tot)), max(6, int(0.75 * n_tot))
    lx = np.log(np.maximum(pos_lam[lo_i:hi_i], 1e-12))
    ly = np.log(np.arange(lo_i + 1, hi_i + 1, dtype=np.float64))
    d_weyl_dm = float(np.polyfit(lx, ly, 1)[0]) if np.ptp(lx) > 1e-6 else 0.0

    return {
        "P_del": P_del, "P_dm_raw": P_dm_raw,
        "min_DM2_over_tau2": float(np.min(e2) / t2_safe),
        "d_weyl_dm": d_weyl_dm,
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


def _split_halves(chains: list[np.ndarray]) -> list[np.ndarray]:
    halves = []
    for c in chains:
        m = len(c) // 2
        halves.extend([c[:m], c[m:2 * m]])
    return halves


def _classical_rhat_on_chains(cs: list[np.ndarray]) -> float | None:
    n = min(len(c) for c in cs)
    if n < 2:
        return None
    arr = np.array([c[:n] for c in cs], dtype=np.float64)
    span = float(np.ptp(arr))
    if span == 0.0:
        return None
    # Scale-invariant normalization (handles arbitrarily small nonconstant scales such as 1e-17)
    arr_s = (arr - float(np.mean(arr))) / span
    means = np.mean(arr_s, axis=1)
    var_s = np.var(arr_s, axis=1, ddof=1)
    W = float(np.mean(var_s))
    B = n * float(np.var(means, ddof=1))
    if W == 0.0:
        return float("inf") if B > 0.0 else None
    return math.sqrt(max((((n - 1.0) / n) * W + (1.0 / n) * B) / W, 1.0))


def split_rhat(chains: list[np.ndarray]) -> float | None:
    """Classical Gelman-Rubin split-Rhat (scale-invariant; returns None on constant traces)."""
    return _classical_rhat_on_chains(_split_halves(chains))


def _rank_normalize_chains(cs: list[np.ndarray]) -> list[np.ndarray]:
    n = min(len(c) for c in cs)
    flat = np.concatenate([c[:n] for c in cs])
    S = len(flat)
    ranks = rankdata(flat, method="average")
    z = sp_norm.ppf((ranks - 0.375) / (S + 0.25))
    return [z[i * n:(i + 1) * n] for i in range(len(cs))]


def vehtari_rank_folded_rhat(chains: list[np.ndarray]) -> tuple[float | None, float | None, float | None]:
    """Vehtari et al. (2021) split rank-normalized bulk & folded tail Rhat (catches pure variance mismatch)."""
    halves = _split_halves(chains)
    flat = np.concatenate(halves)
    if float(np.ptp(flat)) == 0.0:
        return None, None, None
    rh_bulk = _classical_rhat_on_chains(_rank_normalize_chains(halves))
    med = float(np.median(flat))
    folded = [np.abs(h - med) for h in halves]
    rh_tail = _classical_rhat_on_chains(_rank_normalize_chains(folded))
    if rh_bulk is None or rh_tail is None:
        return rh_bulk, rh_tail, None
    return rh_bulk, rh_tail, max(rh_bulk, rh_tail)


def single_chain_geyer_ess(c: np.ndarray) -> float | None:
    """Single-chain Geyer IPS ESS with (0,1),(2,3),... pairs (tau >= 1 -> capped at n; scale-invariant)."""
    n = len(c)
    span = float(np.ptp(c))
    if span == 0.0:
        return None
    x = (c - float(np.mean(c))) / span
    v = float(np.dot(x, x)) / n
    if v == 0.0:
        return None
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


def geyer_ips_ess(chains: list[np.ndarray], split: bool = True) -> float | None:
    """Multi-chain split (default) or unsplit Vehtari/Geyer IPS ESS (tau >= 1 -> capped at M*n; scale-invariant)."""
    cs_in = _split_halves(chains) if split else chains
    M = len(cs_in)
    n = min(len(c) for c in cs_in)
    arr = np.array([c[:n] for c in cs_in], dtype=np.float64)
    span = float(np.ptp(arr))
    if span == 0.0:
        return None
    arr_s = (arr - float(np.mean(arr))) / span
    means = np.mean(arr_s, axis=1)
    vars_ = np.var(arr_s, axis=1, ddof=1)
    W = float(np.mean(vars_))
    B = n * float(np.var(means, ddof=1)) if M > 1 else 0.0
    if W == 0.0:
        return 1.0 if B > 0.0 else None
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    acov_mean = np.zeros(n, dtype=np.float64)
    for i in range(M):
        x = arr_s[i] - means[i]
        f = np.fft.rfft(x, n=2 * n)
        acov_mean += np.fft.irfft(f * f.conj())[:n] / float(n)
    acov_mean /= float(M)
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


def otsu_two_branch_decomp(
    t2_all: np.ndarray,
    t4_all: np.ndarray,
    factor: float,
    within_bw: float | None = None,
) -> dict | None:
    lo_q, hi_q = float(np.min(t2_all)), float(np.max(t2_all))
    if hi_q - lo_q == 0.0:
        return None
    grid = np.linspace(lo_q, hi_q, 256)[1:-1]
    best_th = None
    best_sep = -1.0
    for th in grid:
        m1 = t2_all < th
        w1 = float(np.mean(m1))
        w2 = 1.0 - w1
        if w1 < 0.05 or w2 < 0.05:
            continue
        sep = w1 * w2 * ((float(np.mean(t2_all[m1])) - float(np.mean(t2_all[~m1]))) ** 2)
        if sep > best_sep:
            best_sep = sep
            best_th = float(th)
    if best_th is None:
        return None
    m_low = t2_all < best_th
    m_high = ~m_low
    n_lo, n_hi = int(np.sum(m_low)), int(np.sum(m_high))
    if n_lo < 2 or n_hi < 2:
        return None
    t2_low = float(np.mean(t2_all[m_low]))
    t2_high = float(np.mean(t2_all[m_high]))
    dt2 = t2_high - t2_low
    v_lo = float(np.var(t2_all[m_low], ddof=1))
    v_hi = float(np.var(t2_all[m_high], ddof=1))
    ashman_d = math.sqrt(2.0) * abs(dt2) / math.sqrt(max(v_lo + v_hi, 1e-300))
    w_min = min(n_lo, n_hi) / float(len(t2_all))
    # KDE valley-depth modality test on a +-3*h padded grid (keeps sharp boundary modes strictly interior!):
    s_pool = max(float(np.std(t2_all, ddof=1)), 1e-300)
    if within_bw is not None and within_bw > 0.0:
        bw_fac = max(within_bw / s_pool, float(len(t2_all)) ** (-0.2))
        kde = gaussian_kde(t2_all, bw_method=bw_fac)
    else:
        kde = gaussian_kde(t2_all, bw_method="scott")
    h_eff = float(kde.factor) * s_pool
    pad = 3.0 * h_eff
    kde_grid = np.linspace(lo_q - pad, hi_q + pad, 512)
    pdf = kde(kde_grid)
    pks = [i for i in range(1, len(pdf) - 1) if pdf[i] > pdf[i - 1] and pdf[i] >= pdf[i + 1]]
    if len(pks) >= 2:
        top2 = sorted(pks, key=lambda i: pdf[i], reverse=True)[:2]
        ia, ib = min(top2), max(top2)
        valley_ratio = float(np.min(pdf[ia:ib + 1]) / min(pdf[ia], pdf[ib]))
    else:
        valley_ratio = 1.0
    half_band = 0.15 * dt2
    m_low_p = t2_all < (best_th - half_band)
    m_high_p = t2_all > (best_th + half_band)
    xi_lo = float(factor * np.var(t2_all[m_low_p])) if int(np.sum(m_low_p)) > 20 else float(factor * np.var(t2_all[m_low]))
    xi_hi = float(factor * np.var(t2_all[m_high_p])) if int(np.sum(m_high_p)) > 20 else float(factor * np.var(t2_all[m_high]))
    return {
        "delta_tau2_latent": _num(dt2, 5),
        "tau2_low": _num(t2_low, 5),
        "tau2_high": _num(t2_high, 5),
        "ashman_D_post_otsu": _num(ashman_d, 4),
        "kde_n_peaks": int(len(pks)),
        "kde_valley_ratio": _num(valley_ratio, 4),
        "min_class_weight": _num(w_min, 4),
        "Xi_branch_pure_max": _num(max(xi_lo, xi_hi), 4),
        "_raw": {"ashman_d": ashman_d, "valley_ratio": valley_ratio, "w_min": w_min},
    }


def verify_diagnostic_edge_cases() -> dict:
    """Built-in unit tests for modality vs mixing, boundary modes, variance-mismatch Rhat, and constant traces."""
    rng = np.random.default_rng(15399)
    # 1. Broad unimodal Beta(2,2) must NOT be misclassified as bimodal (D ~ 3.05 < 3.5, KDE valley_ratio == 1.0)
    b_chains = [rng.beta(2.0, 2.0, size=1000) for _ in range(4)]
    b_all = np.concatenate(b_chains)
    b_otsu = otsu_two_branch_decomp(b_all, b_all * b_all, 1.0)
    _check(b_otsu is not None and b_otsu["_raw"]["valley_ratio"] >= 0.95 and b_otsu["_raw"]["ashman_d"] < 3.5)
    # 2. Sharp boundary modes near {1, 2} (4 well-mixed bimodal chains) MUST be detected as bimodal on padded grid!
    bm_chains = [np.where(rng.random(400) < 0.5, 1.0, 2.0) + rng.normal(0.0, 1e-4, size=400) for _ in range(4)]
    bm_all = np.concatenate(bm_chains)
    bm_otsu = otsu_two_branch_decomp(bm_all, bm_all * bm_all, 1.0)
    _check(bm_otsu is not None and bm_otsu["kde_n_peaks"] >= 2 and bm_otsu["_raw"]["valley_ratio"] < 0.1 and bm_otsu["_raw"]["ashman_d"] > 100.0)
    # 3. Pure variance disagreement (zero-mean chains with std 1 vs 100) must trigger folded Rhat >> 1.15
    v_chains = [rng.normal(0.0, s, size=400) for s in (1.0, 1.0, 100.0, 100.0)]
    rh_b, rh_t, rh_rf = vehtari_rank_folded_rhat(v_chains)
    _check(rh_rf is not None and rh_rf > 1.5)
    # 4. Tiny-scale (1e-17) nonconstant trace remains scale-invariant; constant trace returns None cleanly
    tiny_chains = [1e-17 * rng.normal(0.0, 1.0, size=200) for _ in range(4)]
    _check(split_rhat(tiny_chains) is not None and geyer_ips_ess(tiny_chains) is not None)
    c_chains = [np.ones(200) for _ in range(4)]
    _check(split_rhat(c_chains) is None and geyer_ips_ess(c_chains) is None)
    _check(otsu_two_branch_decomp(np.ones(800), np.ones(800), 1.0) is None)
    return {
        "beta22_ashman_D_post_otsu": b_otsu["ashman_D_post_otsu"],
        "beta22_kde_valley_ratio": b_otsu["kde_valley_ratio"],
        "boundary_bimodal_valley_ratio": bm_otsu["kde_valley_ratio"],
        "variance_mismatch_folded_rhat": _num(rh_rf, 4),
        "scale_invariant_1e17_and_constant_guarded": True,
    }


def run_single_chain(job: dict) -> dict:
    N = job["N"]
    g2, g4, n_f, n_s, m_s2 = job["g2"], job["g4"], job["n_f"], job["n_s"], job["m_s2"]
    steps, burn, dt, n_leap, meas_every = job["steps"], job["burn"], job["dt"], job["n_leap"], job["meas_every"]
    rng = np.random.default_rng(job["seed"])
    X = project_traceless_herm(rng.normal(size=(8, N, N)) + 1j * rng.normal(size=(8, N, N))) * job["init_scale"]
    S, G, obs = action_and_grad_40(X, n_f, g2, g4, n_s, m_s2)

    n_keep = steps - burn
    t2_h = np.empty(n_keep, dtype=np.float64)
    t4_h = np.empty(n_keep, dtype=np.float64)
    vir_h = np.empty(n_keep, dtype=np.float64)
    sigmas = np.geomspace(0.02, 80.0, 120)
    P_del_sum = np.zeros_like(sigmas)
    P_dm_sum = np.zeros_like(sigmas)
    min_dm2_l, wd_dm_l = [], []
    n_meas = 0
    acc = 0
    divs = 0

    for st in range(steps):
        step_dt = 0.30 * dt if st < 80 else dt
        nl = n_leap if st < 80 else int(rng.integers(max(4, n_leap - 2), n_leap + 3))
        P = sample_momentum(rng, 8, N)
        H0 = S + 0.5 * float(np.real(np.sum(P * P.conj())))
        Xp, Pp, Gp = X.copy(), P.copy(), G.copy()
        Pp -= 0.5 * step_dt * Gp
        ok = True
        for lf in range(nl):
            Xp = project_traceless_herm(Xp + step_dt * Pp)
            Sp, Gp, obsp = action_and_grad_40(Xp, n_f, g2, g4, n_s, m_s2)
            if not (math.isfinite(Sp) and bool(np.all(np.isfinite(Gp)))):
                ok = False
                break
            if lf < nl - 1:
                Pp -= step_dt * Gp
        if ok:
            Pp -= 0.5 * step_dt * Gp
            dH = (Sp + 0.5 * float(np.real(np.sum(Pp * Pp.conj())))) - H0
            if not math.isfinite(dH) or abs(dH) > 100.0:
                divs += 1
            elif dH <= 0.0 or rng.random() < math.exp(-dH):
                X, S, G, obs = Xp, Sp, Gp, obsp
                acc += 1
        else:
            divs += 1
        if st >= burn:
            k = st - burn
            t2_h[k] = obs["tau2"]
            t4_h[k] = obs["tau4"]
            vir_h[k] = obs["virial"]
            if k % meas_every == 0:
                sp_m = measure_spectrum(X, sigmas)
                P_del_sum += sp_m["P_del"]
                P_dm_sum += sp_m["P_dm_raw"]
                min_dm2_l.append(sp_m["min_DM2_over_tau2"])
                wd_dm_l.append(sp_m["d_weyl_dm"])
                n_meas += 1

    factor = 2.0 * g4 * n_f * 4.0 * (N * N)
    return {
        "row_idx": job["row_idx"], "chain_idx": job["chain_idx"], "row_id": job["row_id"],
        "acc": acc / float(steps), "divs": divs,
        "t2": t2_h, "t4": t4_h, "vir": vir_h,
        "Xi_within": float(factor * np.var(t2_h)),
        "P_del": P_del_sum / max(n_meas, 1), "P_dm_raw": P_dm_sum / max(n_meas, 1),
        "sigmas": sigmas,
        "min_dm2": float(np.mean(min_dm2_l)), "d_weyl_dm": float(np.mean(wd_dm_l)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.perf_counter()

    print("=== PAPER XV SCRIPT 3: 4D (4,0) HMC 2D PHASE DIAGRAM, CROSSOVER REGION & TRACK B COEXISTENCE ===", flush=True)
    chk = verify_action_and_grad_startup()
    diag_chk = verify_diagnostic_edge_cases()
    print(f"  [Startup check] action_err={chk['max_action_rel_err']:.2e}, grad_fd_err={chk['max_grad_fd_rel_err']:.2e} | "
          f"Beta(2,2) D={diag_chk['beta22_ashman_D_post_otsu']:.2f}, var-mismatch Rhat={diag_chk['variance_mismatch_folded_rhat']:.2f}", flush=True)

    # 24 rows x 4 chains = 96 deterministic chains (0 divergences)
    row_defs = []
    # Track A: Adjoint gap-closing ridge -> critical endpoint in [-0.15, -0.10]
    for tag, g2, cadj, Ns in [
        ("A_g-0.32_c450", -0.32, 450, (8, 10, 15)),
        ("A_g-0.26_c400", -0.26, 400, (8, 10, 15)),
        ("A_g-0.20_c300", -0.20, 300, (8, 10, 15)),
        ("A_g-0.15_c230", -0.15, 230, (10, 15)),
        ("A_g-0.10_c160", -0.10, 160, (10, 15)),
        ("A_g+0.00_c120",  0.00, 120, (10, 15)),
    ]:
        for N in Ns:
            row_defs.append(("TrackA", f"{tag}_N{N}", N, g2, cadj))
    # Track B: Pure quartic c_adj = 0 peak FSS (N = 8, 10, 15)
    for N, g2s in [
        (8,  (-0.388, -0.382, -0.376)),
        (10, (-0.388, -0.382, -0.375)),
        (15, (-0.398, -0.390, -0.382)),
    ]:
        for g2 in g2s:
            row_defs.append(("TrackB", f"B_N{N}_g{g2:+.3f}", N, g2, 0))

    specs = []
    for track, rid, N, g2, cadj in row_defs:
        if N == 8:
            steps, burn, dt, csc, hsc = 1800, 500, (0.0015 if cadj == 0 else 0.0013), 0.025, (0.055 if cadj == 0 else 0.070)
        elif N == 10:
            steps, burn, dt, csc, hsc = 1600, 500, (0.0012 if cadj == 0 else 0.0010), 0.020, (0.050 if cadj == 0 else 0.062)
        else:
            steps, burn, dt, csc, hsc = 1300, 400, (0.00090 if cadj == 0 else 0.00060), 0.015, (0.042 if cadj == 0 else 0.048)
        specs.append(dict(
            track=track, row_id=rid, N=N, g2=g2, g4=1.0, n_f=96.0, n_s=-float(cadj), cadj=cadj,
            m_s2=0.05, steps=steps, burn=burn, dt=dt, n_leap=16, meas_every=60, c_sc=csc, h_sc=hsc,
        ))

    jobs = []
    for ir, sp in enumerate(specs):
        for ch in range(4):
            j = dict(sp)
            j["row_idx"] = ir
            j["chain_idx"] = ch
            j["seed"] = 158000 + 100 * ir + ch
            j["init_scale"] = sp["c_sc"] if ch < 2 else sp["h_sc"]
            jobs.append(j)

    print(f"  Launching {len(jobs)} deterministic chains ({len(specs)} rows x 4 chains) on {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(run_single_chain, jobs))
    res.sort(key=lambda r: (r["row_idx"], r["chain_idx"]))
    by_row = {sp["row_id"]: [] for sp in specs}
    for r in res:
        by_row[r["row_id"]].append(r)

    rows_out = []
    tot_divs = 0
    print("\n  ROW                  N | acc   div Rh     virZ  | tau2   E_eff  minD2  Xi_pool  Xi_w_max | U4_bind  dtau2   | ds_DM dW_DM ds_Del", flush=True)
    print("  " + "-" * 130, flush=True)
    for sp in specs:
        rs = by_row[sp["row_id"]]
        N = sp["N"]
        t2_list = [r["t2"] for r in rs]
        vir_list = [r["vir"] for r in rs]
        t2_all = np.concatenate(t2_list)
        t4_all = np.concatenate([r["t4"] for r in rs])
        vir_all = np.concatenate(vir_list)
        rh = split_rhat(t2_list)
        rh_bulk, rh_tail, rh_rf = vehtari_rank_folded_rhat(t2_list)
        ess_split = geyer_ips_ess(t2_list, split=True)
        ess_unsplit = geyer_ips_ess(t2_list, split=False)
        vir_ess_raw = geyer_ips_ess(vir_list, split=True)
        vir_ess = max(vir_ess_raw if vir_ess_raw is not None else 1.0, 1.0)
        d_dof = 8.0 * (N * N - 1)
        vir_z = (float(np.mean(vir_all)) - d_dof) / max(float(np.std(vir_all, ddof=1)) / math.sqrt(vir_ess), 1e-12)
        per_chain_vir_z = []
        for vc in vir_list:
            ve_raw = single_chain_geyer_ess(vc)
            ve_c = max(ve_raw if ve_raw is not None else 1.0, 1.0)
            per_chain_vir_z.append(abs(float(np.mean(vc)) - d_dof) / max(float(np.std(vc, ddof=1)) / math.sqrt(ve_c), 1e-12))
        factor = 2.0 * sp["g4"] * sp["n_f"] * 4.0 * (N * N)
        xi_pool = factor * float(np.var(t2_all))
        xi_w_avg = float(np.mean([r["Xi_within"] for r in rs]))
        xi_w_max = max(r["Xi_within"] for r in rs)
        dt_c = t2_all - float(np.mean(t2_all))
        m2 = float(np.mean(dt_c ** 2)); m4 = float(np.mean(dt_c ** 4))
        u4 = (1.0 - m4 / (3.0 * m2 * m2)) if m2 > 1e-30 else None
        # Separate mixing (max(split-Rhat, rank-folded Rhat) >= 1.15) from modality (within-ESS-scaled padded-grid KDE
        # valley_ratio < 0.75 AND unrounded post-Otsu Ashman D > 3.5 AND w_min >= 0.10):
        is_constant = (float(np.ptp(t2_all)) == 0.0)
        s_within = math.sqrt(max(float(np.mean([np.var(c, ddof=1) for c in t2_list])), 1e-300))
        ess_within_sum = sum(max(single_chain_geyer_ess(c) or 1.0, 1.0) for c in t2_list)
        bw_within = 1.06 * s_within * (max(ess_within_sum, 10.0) ** (-0.2)) if not is_constant else None
        otsu_cand = otsu_two_branch_decomp(t2_all, t4_all, factor, within_bw=bw_within)
        if otsu_cand is not None:
            raw_m = otsu_cand.pop("_raw")
            ashman_d_raw = raw_m["ashman_d"]
            kde_vr_raw = raw_m["valley_ratio"]
            w_min_raw = raw_m["w_min"]
            ashman_d = otsu_cand["ashman_D_post_otsu"]
            kde_vr = otsu_cand["kde_valley_ratio"]
        else:
            ashman_d_raw, kde_vr_raw, w_min_raw = None, None, None
            ashman_d, kde_vr = None, None
        is_bimodal = bool(otsu_cand is not None and kde_vr_raw < 0.75 and ashman_d_raw > 3.5 and w_min_raw >= 0.10)
        is_non_mixing = bool((rh is not None and rh >= 1.15) or (rh_rf is not None and rh_rf >= 1.15))
        otsu = otsu_cand if (is_bimodal or is_non_mixing) else None
        dtau2 = otsu["delta_tau2_latent"] if otsu is not None else None
        P_del = np.mean([r["P_del"] for r in rs], axis=0)
        P_dm = np.mean([r["P_dm_raw"] for r in rs], axis=0)
        sig = rs[0]["sigmas"]
        ds_del_arr = -2.0 * np.gradient(np.log(np.maximum(P_del, 1e-300)), np.log(sig))
        ds_dm_arr = -2.0 * np.gradient(np.log(np.maximum(P_dm, 1e-300)), np.log(sig))
        ds_del = float(np.max(ds_del_arr))
        ds_dm = float(np.max(ds_dm_arr))
        dW = float(np.mean([r["d_weyl_dm"] for r in rs]))
        acc = float(np.mean([r["acc"] for r in rs]))
        divs = int(sum(r["divs"] for r in rs))
        tot_divs += divs
        tau2 = float(np.mean(t2_all))
        E_eff = float((tau2 ** 2) / np.mean(t4_all))
        minD2 = float(np.mean([r["min_dm2"] for r in rs]))
        idxs = [int(round(q * (len(sig) - 1))) for q in (0.15, 0.35, 0.60, 0.85)]
        prof = [_num(ds_dm_arr[i], 4) for i in idxs]
        _check(divs == 0, f"Divergence in {sp['row_id']}")
        _check(acc >= 0.85, f"Low acc in {sp['row_id']}: {acc}")
        rh_s = f"{rh:6.4f}" if rh is not None else "  null"
        u4_s = f"{u4:+7.4f}" if u4 is not None else "   null"
        dt_s = f"{dtau2:8.5f}" if dtau2 is not None else "     ---"
        print(f"  {sp['row_id']:19s} {N:2d} | {acc:5.3f} {divs:3d} {rh_s} {vir_z:+5.2f} | "
              f"{tau2:6.4f} {E_eff:6.4f} {minD2:6.4f} {xi_pool:8.3f} {xi_w_max:8.3f} | "
              f"{u4_s} {dt_s} | {ds_dm:5.2f} {dW:5.2f} {ds_del:5.2f}", flush=True)
        rows_out.append({
            "track": sp["track"], "row_id": sp["row_id"], "N": N, "g2": sp["g2"], "c_adj": sp["cadj"],
            "acc": _num(acc, 4), "divs": divs,
            "split_rhat": _num(rh, 5), "rank_folded_rhat": _num(rh_rf, 5),
            "ess_split": _num(ess_split, 5), "ess_unsplit": _num(ess_unsplit, 5),
            "virial_ess_split": _num(vir_ess, 5), "virial_z": _num(vir_z, 4),
            "max_per_chain_virial_z": _num(float(np.max(per_chain_vir_z)), 4),
            "tau2": _num(tau2, 5), "per_chain_tau2": [_num(float(np.mean(c)), 5) for c in t2_list],
            "E_eff": _num(E_eff, 5), "min_DM2_over_tau2": _num(minD2, 5),
            "Xi_pool": _num(xi_pool, 5), "Xi_within_avg": _num(xi_w_avg, 5), "Xi_within_max": _num(xi_w_max, 5),
            "Xi_pool_over_N2": _num(xi_pool / (N * N), 5),
            "U4_binder": _num(u4, 5), "ashman_D_post_otsu": _num(ashman_d, 4),
            "kde_valley_ratio": _num(kde_vr, 4),
            "mixing_status": "indeterminate_constant" if is_constant else ("non_mixing" if is_non_mixing else "mixed"),
            "modality_status": "indeterminate_constant" if is_constant else ("bimodal_pooled" if is_bimodal else "unimodal_sampled"),
            "is_bimodal": is_bimodal, "delta_tau2_latent": _num(dtau2, 5),
            "otsu": otsu, "ds_DM_grid_max": _num(ds_dm, 4), "ds_DM_peak": _num(ds_dm, 4),
            "d_weyl_DM": _num(dW, 4), "ds_Del_grid_max": _num(ds_del, 4), "ds_Del_peak": _num(ds_del, 4),
            "ds_DM_profile_4sig": prof,
        })

    # Distinguish bimodal pooled coexistence candidate, non-mixing weak split, single-branch trapping, constant, and unimodal crossover:
    coex_couplings = {(r["g2"], r["c_adj"]) for r in rows_out
                      if r["track"] == "TrackA" and (r["is_bimodal"] or r["mixing_status"] == "non_mixing")}
    for r in rows_out:
        if r["mixing_status"] == "indeterminate_constant":
            r["phase_status"] = "indeterminate_constant"
            r["delta_tau2_branch_sep"] = None
            r["delta_tau2_latent"] = None
        elif r["is_bimodal"]:
            r["phase_status"] = "bimodal_pooled_coexistence_candidate"
            r["delta_tau2_branch_sep"] = r["delta_tau2_latent"]
        elif r["mixing_status"] == "non_mixing":
            r["phase_status"] = "non_mixing_weak_split"
            r["delta_tau2_branch_sep"] = r["delta_tau2_latent"]
        elif r["track"] == "TrackA" and (r["g2"], r["c_adj"]) in coex_couplings:
            r["phase_status"] = "single_branch_unresolved"
            r["delta_tau2_branch_sep"] = None
            r["delta_tau2_latent"] = None
        else:
            r["phase_status"] = "unimodal_on_sampled_trajectories"
            r["delta_tau2_branch_sep"] = None
            r["delta_tau2_latent"] = None

    # Verify Track A smooth crossover candidates at g2 = -0.10, 0.00 (Rhat < 1.10, Xi_pool < 11/6, unimodal on sampled runs)
    for r in rows_out:
        if r["track"] == "TrackA" and r["g2"] >= -0.10:
            _check(r["split_rhat"] is not None and r["split_rhat"] < 1.10)
            _check(r["rank_folded_rhat"] is not None and r["rank_folded_rhat"] < 1.10)
            _check(r["Xi_pool"] < XI_CAUSAL_CEILING and r["phase_status"] == "unimodal_on_sampled_trajectories")

    # Compute Track B peak Xi_max(N) coexistence diagnostics across N = 8, 10, 15
    trackB_peaks = {}
    for N in (8, 10, 15):
        cand = [r for r in rows_out if r["track"] == "TrackB" and r["N"] == N]
        pk = max(cand, key=lambda x: x["Xi_pool"])
        trackB_peaks[f"N{N}"] = {
            "g2_peak": pk["g2"], "Xi_max_pool": pk["Xi_pool"], "Xi_within_max_at_peak": pk["Xi_within_max"],
            "split_rhat_at_peak": pk["split_rhat"], "U4_binder_at_peak": pk["U4_binder"],
            "Xi_max": pk["Xi_pool"], "Xi_max_over_N2": pk["Xi_pool_over_N2"],
            "delta_tau2": pk["delta_tau2_branch_sep"],
        }
    _check(trackB_peaks["N15"]["Xi_max"] > trackB_peaks["N10"]["Xi_max"] > trackB_peaks["N8"]["Xi_max"])

    out = {
        "script": "verify_4d_hmc_phase_diagram_and_endpoint.py",
        "hmc_ensemble_domain": "traceless_su_N_8",
        "total_chains": len(jobs),
        "total_divergences": tot_divs,
        "startup_check": chk,
        "diagnostic_edge_case_checks": diag_chk,
        "bimodality_criterion": "within-ESS-scaled +-3h padded-grid KDE >=2 peaks with unrounded valley_ratio < 0.75, unrounded post-Otsu Ashman D > 3.5 (> Uniform 3.464, Beta(2,2) 3.078, Normal 2.650), and w_min >= 0.10; separated from mixing_status (max(split_rhat, rank_folded_rhat) >= 1.15); ESS uses tau >= 1 (capped at M*n)",
        "trackB_peak_scaling": trackB_peaks,
        "rows": rows_out,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"\nSaved {OUT_JSON.name} in {time.perf_counter() - t0:.1f} s ({len(jobs)} chains, {tot_divs} divs). ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
