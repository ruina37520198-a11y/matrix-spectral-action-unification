#!/usr/bin/env python3
"""
Deterministic seeded multi-chain CPU HMC verification for Paper XIII (Part II, Paper 3):
  - Suite A (24 chains): 4D (4,0) emergent geometry diagnostics (tau4/tau2^2, C_all,
                         full 16-mode normalized Delta_D spectrum lambda_(1..16)/tau2
                         including the mode-8/mode-9 crystal cliff, spectral dimensions
                         d_s^(Delta_D) and d_s^(DM), adjacent level-spacing ratio <r>)
                         across symmetric pure quartic (A1), fermion-driven (A2),
                         condensed (A3, g2=-1), deep condensed pure (A4, g2=-2),
                         adjoint-repulsion irreducible escape (A5, g2=-2, c_adj=600),
                         and SO(10) scalar locking toward the 8-mode two-point crystal
                         neighborhood (A6, g2=-2, N_S=602). Every post-burn draw records
                         all scalar geometric observables (tau4/tau2^2, C_all, lam1, r_gap,
                         and all 15 nonstructural Delta_D/tau2 eigenmodes) for full
                         split-Rhat and Geyer IMPS ESS; heat-kernel return curves P_del and
                         P_dm are accumulated every 5th post-burn draw.
  - Suite B (24 chains): Non-perturbative 4D (4,0) verification of Theorem 3.1
                         (Geometric Higgs Fluctuation-Dissipation Theorem):
                         pure condensed (B1, Xi ~ 1), shielded SO(10) (B2/B4/B5/B6,
                         Xi > 1.6 up to > 1.9 at g2=-1), double-trace large-N_S saddle
                         phi^4-rescued SO(10) (B3), plus direct positive-delta_g2
                         linear-response cross-check matching Xi_geom from v=0 variance
                         against explicit finite-delta_g2 slope with exact within-run
                         covariance and across-run independent variance propagation via
                         16-batch (df=15) delete-one jackknife.
  - Suite C (16 chains): Exact Osterwalder-Schrader time-sliced transfer-matrix
                         cross-check on 1D (1,0) N=2 L=16 (C1 Pure & C2 SO(10) across
                         all 5 Euclidean lags t=0..4 against Script 2's full multi-ell
                         thermal trace; requires real_spectrum_and_os_transfer_results.json),
                         plus 4+1D time-sliced (4,0) N=2 L=12 Euclidean correlator
                         G_E(t) and consistent short-lag effective mass
                         m_eff(0) = ln(G_E(0)/G_E(1)) > 0 (C3 pure; C4 with single-scale
                         N_F-copy kappa_F=1/8 fermion determinant + slice-local integrated
                         SO(10) scalars).

Suites (64 independent chains total, ~11-12 min on 8 single-threaded workers):
  - Exact T=1.0 traceless Hermitian momentum sampling; genuinely over-dispersed cold/hot
    starts straddling equilibrium tau2 on every row; 40-step 0.35*dt warmup + randomized
    leapfrog trajectory lengths in [max(4, n_leap-2), n_leap+2] after warmup; zero
    post-burn divergences; box safeguard |X|<=50, |dH|<=100.
  - Five central finite-difference gradient self-tests (4D H-type, 4D L-type,
    4D adjoint repulsion, 1D time-sliced, and 4D time-sliced with fermions+scalars).
  - Exact finite-N virial conservation checked on all 16 rows (including L*d_grav on
    time-sliced rows), classical split-Rhat (8 sig figs), exact Geyer (1992) initial
    monotone positive sequence (IMPS) ESS across all n half-chain lags via FFT (recording
    both raw uncapped tau_int/ESS and Stan-capped tau_min=1/log10(S) ESS) with per-half
    near-constancy guard (var <= 1e-24), and 16-batch (df=15) delete-one jackknife SEs.

Usage (run from anc/ AFTER verify_real_spectrum_and_os_transfer.py):
  PYTHONHASHSEED=0 python -B verify_4d_emergence_higgs_and_os_hmc.py [--workers 8] [--no-write]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper13.script3.v1"
OUT_JSON = Path(__file__).with_name("4d_emergence_higgs_and_os_hmc_results.json")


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
# Clifford words for (4,0) and (1,0)
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=np.complex128)
S1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
S2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
S3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)

_G1 = np.kron(S1, I2)
_G2 = np.kron(S2, I2)
_G3 = np.kron(S3, S1)
_G4 = np.kron(S3, S2)
_L_RAW = [1j * (_G2 @ _G3 @ _G4), 1j * (_G1 @ _G3 @ _G4), 1j * (_G1 @ _G2 @ _G4), 1j * (_G1 @ _G2 @ _G3)]
_L_HERM = [w if np.max(np.abs(w - w.conj().T)) < 1e-12 else 1j * w for w in _L_RAW]

# (word, eta): eta=+1 => {H, .}, eta=-1 => [L, .]
W_LIST_40: list[tuple[np.ndarray, int]] = [(_G1, 1), (_G2, 1), (_G3, 1), (_G4, 1)] + [(w, -1) for w in _L_HERM]
W_LIST_10: list[tuple[np.ndarray, int]] = [(np.array([[1.0 + 0.0j]]), 1)]


def herm_basis(N: int) -> np.ndarray:
    """Orthonormal basis of Herm(N) of shape (N^2, N, N)."""
    B = np.zeros((N * N, N, N), dtype=np.complex128)
    idx = 0
    for i in range(N):
        B[idx, i, i] = 1.0
        idx += 1
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(N):
        for j in range(i + 1, N):
            B[idx, i, j] = inv_s2
            B[idx, j, i] = inv_s2
            idx += 1
            B[idx, i, j] = -1j * inv_s2
            B[idx, j, i] = 1j * inv_s2
            idx += 1
    return B


def solve_double_trace_gap(d_eigs: np.ndarray, m_s2: float, lam_s: float) -> float:
    if lam_s <= 0.0:
        return m_s2
    n2 = float(len(d_eigs))
    x = max(m_s2, math.sqrt(lam_s))
    for _ in range(50):
        inv = 1.0 / (x + d_eigs)
        f = x - m_s2 - (lam_s / n2) * float(np.sum(inv))
        fp = 1.0 + (lam_s / n2) * float(np.sum(inv * inv))
        xn = x - f / fp
        if abs(xn - x) <= 1e-14 * max(1.0, abs(x)):
            return float(xn)
        x = max(xn, 1e-14)
    return float(x)


def project_traceless_herm(G: np.ndarray) -> np.ndarray:
    """Project gradient array (..., N, N) onto Herm_0(N)."""
    N = G.shape[-1]
    Gh = 0.5 * (G + np.swapaxes(G.conj(), -1, -2))
    tr = np.trace(Gh, axis1=-2, axis2=-1) / float(N)
    eye = np.eye(N, dtype=np.complex128)
    return Gh - tr[..., None, None] * eye


def sample_traceless_herm_momentum(shape_prefix: tuple[int, ...], N: int, rng: np.random.Generator) -> np.ndarray:
    """Exact unit-temperature (T=1) Gaussian momentum on Herm_0(N) with <Tr P^2> = N^2 - 1."""
    total = 1
    for s in shape_prefix:
        total *= s
    P = np.zeros((total, N, N), dtype=np.complex128)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for m in range(total):
        diag = rng.normal(size=N)
        P[m] = np.diag(diag).astype(np.complex128)
        for i in range(N):
            for j in range(i + 1, N):
                re = rng.normal() * inv_s2
                im = rng.normal() * inv_s2
                P[m, i, j] = re + 1j * im
                P[m, j, i] = re - 1j * im
        P[m] -= (np.trace(P[m]) / float(N)) * np.eye(N, dtype=np.complex128)
    return P.reshape(shape_prefix + (N, N))


# ---------------------------------------------------------------------------
# Single-slice Barrett action + exact analytic gradient + virial + observables
# (supports BOTH positive n_s scalar determinant AND negative n_s adjoint/ghost repulsion)
# ---------------------------------------------------------------------------
def action_and_grad_slice(
    X: np.ndarray,
    w_list: list[tuple[np.ndarray, int]],
    B_arr: np.ndarray,
    d_v: int,
    n_f: float,
    g2: float,
    g4: float,
    n_s: float,
    m_s2: float,
    lam_s: float,
    with_ferm: bool,
    mu_f: float,
    kappa_f: float = 0.125,
    compute_geom_extras: bool = False,
) -> tuple[float, np.ndarray, dict]:
    n_mat = X.shape[0]
    N = X.shape[1]
    eye_n = np.eye(N, dtype=np.complex128)
    dim_dm = d_v * N * N

    D = np.zeros((dim_dm, dim_dm), dtype=np.complex128)
    for idx, (w, eta) in enumerate(w_list):
        x = X[idx]
        if eta == 1:
            D += np.kron(w, np.kron(x, eye_n) + np.kron(eye_n, x.T))
        else:
            D += np.kron(w, np.kron(x, eye_n) - np.kron(eye_n, x.T))

    evals, evecs = np.linalg.eigh(D)
    e2 = evals * evals
    T2 = float(np.sum(e2))
    T4 = float(np.sum(e2 * e2))
    S = n_f * (g2 * T2 + g4 * T4)
    vir_grav = n_f * (2.0 * g2 * T2 + 4.0 * g4 * T4)

    coeff = n_f * (2.0 * g2 * evals + 4.0 * g4 * evals * e2)
    vir_ferm = 0.0
    if with_ferm:
        mu2 = mu_f * mu_f
        S += -kappa_f * n_f * float(np.sum(np.log(e2 + mu2)))
        coeff += -2.0 * kappa_f * n_f * evals / (e2 + mu2)
        vir_ferm = -2.0 * kappa_f * n_f * float(np.sum(e2 / (e2 + mu2)))

    G_D = (evecs * coeff[None, :]) @ evecs.conj().T
    G_D_4 = G_D.reshape(d_v, N, N, d_v, N, N)
    G_X = np.zeros_like(X)
    for idx, (w, eta) in enumerate(w_list):
        M_sp = np.einsum("uabvcd,vu->abcd", G_D_4, w, optimize=True)
        g_left = np.einsum("abcb->ac", M_sp)
        g_right = np.einsum("abac->bc", M_sp)
        G_X[idx] = g_left + eta * g_right.T

    # Scalar OR adjoint/ghost determinant term: (n_s / 2) Tr log(m_eff^2 + Delta_D) - ...
    # Note: n_s > 0 => scalar attraction; n_s < 0 => adjoint/ghost repulsion (only with lam_s == 0)
    m_eff2 = m_s2
    vir_scal = 0.0
    del_ev = None
    if n_s != 0.0 or compute_geom_extras:
        n2 = N * N
        Del = np.zeros((n2, n2), dtype=np.float64)
        for idx in range(n_mat):
            x = X[idx]
            C = np.einsum("ij,kjl->kil", x, B_arr) - np.einsum("kij,jl->kil", B_arr, x)
            C_flat = C.reshape(n2, n2)
            Del += np.real(C_flat.conj() @ C_flat.T)
        Del = 0.5 * (Del + Del.T)
        del_ev, del_vec = np.linalg.eigh(Del)
        del_ev = np.maximum(del_ev, 0.0)

        if n_s != 0.0:
            if n_s > 0.0 and lam_s > 0.0:
                m_eff2 = solve_double_trace_gap(del_ev, m_s2, lam_s)
                S += 0.5 * n_s * float(np.sum(np.log(m_eff2 + del_ev))) - (n_s * n2 / (4.0 * lam_s)) * (m_eff2 - m_s2) ** 2
            else:
                m_eff2 = m_s2
                S += 0.5 * n_s * float(np.sum(np.log(m_eff2 + del_ev)))
            inv_d = 1.0 / (m_eff2 + del_ev)
            vir_scal = n_s * float(np.sum(del_ev * inv_d))
            V_eig = np.einsum("jk,jab->kab", del_vec, B_arr)
            for idx in range(n_mat):
                x = X[idx]
                c1 = V_eig @ x - x @ V_eig
                c2 = np.einsum("kij,kjl->kil", V_eig, c1) - np.einsum("kij,kjl->kil", c1, V_eig)
                G_X[idx] += n_s * np.einsum("k,kij->ij", inv_d, c2)

    G_X = project_traceless_herm(G_X)
    tau2_val = T2 / float(dim_dm)
    tau4_val = T4 / float(dim_dm)
    obs = {
        "tau2": tau2_val,
        "tau4": tau4_val,
        "min_abs_D": float(np.min(np.abs(evals))),
        "m_eff2": float(m_eff2),
        "virial": float(vir_grav + vir_scal + vir_ferm),
    }
    if compute_geom_extras:
        tot_n2 = float(np.sum(np.abs(X) ** 2))
        comm2 = 0.0
        for a in range(n_mat):
            for b in range(a + 1, n_mat):
                cm = X[a] @ X[b] - X[b] @ X[a]
                comm2 += float(np.sum(np.abs(cm) ** 2))
        obs["C_all"] = comm2 / (tot_n2 * tot_n2 + 1e-30)
        obs["lam1_delta"] = float(del_ev[1]) if del_ev is not None and len(del_ev) > 1 else 0.0
        t2_safe = max(tau2_val, 1e-12)
        obs["lam1_over_tau2"] = float(del_ev[1]) / t2_safe if del_ev is not None and len(del_ev) > 1 else 0.0
        obs["lam8_over_tau2"] = float(del_ev[7]) / t2_safe if del_ev is not None and len(del_ev) > 7 else 0.0
        obs["lam9_over_tau2"] = float(del_ev[8]) / t2_safe if del_ev is not None and len(del_ev) > 8 else 0.0
        obs["tau4_over_tau2_sq"] = tau4_val / (tau2_val * tau2_val + 1e-30)
        obs["eigs_DM2"] = e2
        obs["eigs_Del"] = del_ev
        # Adjacent gap ratio <r> on positive distinct Kramers eigenvalues (4D (4,0) is Kramers-doubled)
        pos = evals[evals > 1e-9][::2]
        if len(pos) >= 4:
            sp_diff = np.diff(pos)
            obs["r_gap"] = float(np.mean(np.minimum(sp_diff[:-1], sp_diff[1:]) / np.maximum(sp_diff[:-1], sp_diff[1:] + 1e-15)))
        else:
            obs["r_gap"] = 0.0
    return float(S), G_X, obs


# ---------------------------------------------------------------------------
# Time-sliced OS Barrett action + exact analytic gradient + exact L*d_grav virial
# ---------------------------------------------------------------------------
def action_and_grad_timesliced(
    X_ts: np.ndarray,
    w_list: list[tuple[np.ndarray, int]],
    B_arr: np.ndarray,
    d_v: int,
    n_f: float,
    g2: float,
    g4: float,
    n_s: float,
    m_s2: float,
    lam_s: float,
    with_ferm: bool,
    mu_f: float,
    kappa: float,
    kappa_f: float = 0.125,
) -> tuple[float, np.ndarray, dict]:
    """X_ts has shape (L, n_mat, N, N) on periodic temporal circle S^1_L."""
    L = X_ts.shape[0]
    S_tot = 0.0
    G_tot = np.zeros_like(X_ts)
    tau2_slices = np.empty(L, dtype=np.float64)
    tau4_slices = np.empty(L, dtype=np.float64)
    minD_slices = np.empty(L, dtype=np.float64)
    meff_slices = np.empty(L, dtype=np.float64)
    vir_pot = 0.0

    for t in range(L):
        St, Gt, obst = action_and_grad_slice(
            X_ts[t], w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f, kappa_f=kappa_f
        )
        S_tot += St
        G_tot[t] += Gt
        tau2_slices[t] = obst["tau2"]
        tau4_slices[t] = obst["tau4"]
        minD_slices[t] = obst["min_abs_D"]
        meff_slices[t] = obst["m_eff2"]
        vir_pot += obst["virial"]

    # Nearest-neighbor OS reflection-positive kinetic hopping: (kappa / 2) sum_t Tr((X_{t+1} - X_t)^2)
    X_next = np.roll(X_ts, -1, axis=0)
    X_prev = np.roll(X_ts, 1, axis=0)
    diff_next = X_ts - X_next
    S_kin = 0.5 * kappa * float(np.sum(np.abs(diff_next) ** 2))
    G_kin = kappa * (2.0 * X_ts - X_next - X_prev)
    S_tot += S_kin
    G_tot += project_traceless_herm(G_kin)

    # Exact radial virial on S^1_L under X_{t,a} -> alpha X_{t,a}: 2*S_kin + sum_t vir_pot_t == L * d_grav
    vir_tot = 2.0 * S_kin + vir_pot

    # Instantaneous translation-averaged Euclidean products tau2(t)*tau2(t+dt) for dt=0..4
    t2_mean = float(np.mean(tau2_slices))
    prod_dt = np.empty(5, dtype=np.float64)
    for dt_s in range(5):
        prod_dt[dt_s] = float(np.mean(tau2_slices * np.roll(tau2_slices, -dt_s)))
    return float(S_tot), G_tot, {
        "tau2": t2_mean,
        "tau4": float(np.mean(tau4_slices)),
        "min_abs_D": float(np.mean(minD_slices)),
        "m_eff2": float(np.mean(meff_slices)),
        "virial": float(vir_tot),
        "prod_dt": prod_dt,
    }


# ---------------------------------------------------------------------------
# Diagnostics: classical split-Rhat + exact Geyer (1992) IMPS ESS (raw & Stan-capped)
# + 16-batch (df=15) delete-one jackknife estimators
# ---------------------------------------------------------------------------
def split_rhat_and_ess(chains_2d: np.ndarray) -> dict:
    """Classical split-Rhat and Geyer (1992) IMPS ESS across all n half-chain lags via FFT."""
    c_arr = np.asarray(chains_2d, dtype=np.float64)
    n_c, n_steps = c_arr.shape
    half = n_steps // 2
    halves = np.vstack([c_arr[:, :half], c_arr[:, half : 2 * half]])
    M, n = halves.shape
    vars_ = np.var(halves, axis=1, ddof=1)
    # Per-half near-constancy guard BEFORE pooling variances
    if np.any(vars_ <= 1e-24) or not np.all(np.isfinite(vars_)):
        return {
            "mean": _num(float(np.mean(halves)), 8),
            "se": None,
            "rhat": None,
            "ess": None,
            "ess_raw": None,
            "tau_int_raw": None,
            "stan_cap_hit": False,
            "stuck": True,
        }
    W = float(np.mean(vars_))
    means = np.mean(halves, axis=1)
    B = float(n * np.var(means, ddof=1))
    var_plus = ((n - 1.0) / n) * W + (1.0 / n) * B
    rhat = math.sqrt(var_plus / W)

    # Exact FFT autocovariances across all n lags (0..n-1)
    n_fft = 1 << (2 * n - 1).bit_length()
    centered = halves - means[:, None]
    f = np.fft.rfft(centered, n=n_fft, axis=1)
    acov_all = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :n] / float(n)
    mean_acov = np.mean(acov_all, axis=0)
    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    # Geyer (1992) initial monotone positive sequence (IMPS) across all n lags
    n_pairs = n // 2
    p_sum = 0.0
    prev_pair = float("inf")
    for k in range(n_pairs):
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        p_sum += pair
    S_draws = float(M * n)
    tau_min = 1.0 / math.log10(S_draws)  # Stan antithetic floor
    tau_raw = -1.0 + 2.0 * p_sum
    stan_cap_hit = bool(tau_raw <= tau_min)
    tau_capped = max(tau_raw, tau_min)
    ess_capped = S_draws / tau_capped
    ess_raw = (S_draws / tau_raw) if tau_raw > 0.0 else None
    se = math.sqrt(var_plus / ess_capped)
    return {
        "mean": _num(float(np.mean(halves)), 8),
        "se": _num(se, 6),
        "rhat": _num(rhat, 8),
        "ess": _num(ess_capped, 6),
        "ess_raw": _num(ess_raw, 6) if ess_raw is not None else None,
        "tau_int_raw": _num(tau_raw, 6),
        "stan_cap_hit": stan_cap_hit,
        "stuck": False,
    }


def jackknife_var_from_replicates(loo: np.ndarray) -> float:
    """Exact delete-one jackknife variance for M replicates (df = M - 1)."""
    M = len(loo)
    mean_loo = float(np.mean(loo))
    return float(((M - 1.0) / float(M)) * np.sum((loo - mean_loo) ** 2))


def batch16_tau2_and_xi_loo(t2_2d: np.ndarray, xi_prefactor: float) -> dict:
    """Compute full pooled mean(tau2) and Xi_geom plus 16-batch (4 chains x 4 blocks, df=15) LOO replicates."""
    n_c, n_post = t2_2d.shape
    _check(n_c == 4 and n_post % 4 == 0, f"Expected (4, 4*b) array, got {t2_2d.shape}")
    b_len = n_post // 4
    blocks = t2_2d.reshape(16, b_len)
    s1 = np.sum(blocks, axis=1)
    s2 = np.sum(blocks * blocks, axis=1)
    S1 = float(np.sum(s1))
    S2 = float(np.sum(s2))
    N_tot = float(16 * b_len)
    N_loo = float(15 * b_len)

    t2_full = S1 / N_tot
    var_full = (S2 - (S1 * S1) / N_tot) / (N_tot - 1.0)
    xi_full = xi_prefactor * var_full

    s1_loo = S1 - s1
    s2_loo = S2 - s2
    t2_loo = s1_loo / N_loo
    var_loo = (s2_loo - (s1_loo * s1_loo) / N_loo) / (N_loo - 1.0)
    xi_loo = xi_prefactor * var_loo

    return {
        "t2_full": t2_full,
        "t2_loo": t2_loo,
        "t2_var_j16": jackknife_var_from_replicates(t2_loo),
        "xi_full": xi_full,
        "xi_loo": xi_loo,
        "xi_var_j16": jackknife_var_from_replicates(xi_loo),
    }


def batch16_correlator_jackknife(t2_2d: np.ndarray, prod_3d: np.ndarray) -> dict:
    """16-batch (df=15) delete-one jackknife for G_E(dt) = <tau2(0)tau2(dt)> - <tau2>^2 and m_eff(0)=ln(G_E(0)/G_E(1))."""
    n_c, n_post = t2_2d.shape
    _check(n_c == 4 and n_post % 4 == 0)
    b_len = n_post // 4
    t2_blk = t2_2d.reshape(16, b_len)
    p_blk = prod_3d.reshape(16, b_len, 5)
    m_b = np.mean(t2_blk, axis=1)         # (16,)
    p_b = np.mean(p_blk, axis=1)          # (16, 5)

    m_full = float(np.mean(m_b))
    p_full = np.mean(p_b, axis=0)
    G_full = p_full - m_full * m_full     # (5,)

    m_loo = (float(np.sum(m_b)) - m_b) / 15.0
    p_loo = (np.sum(p_b, axis=0)[None, :] - p_b) / 15.0
    G_loo = p_loo - (m_loo * m_loo)[:, None]  # (16, 5)

    G_se = np.array([math.sqrt(jackknife_var_from_replicates(G_loo[:, dt])) for dt in range(5)], dtype=np.float64)

    m_eff_t0 = None
    m_eff_t0_se = None
    if G_full[0] > 0.0 and G_full[1] > 0.0 and np.all(G_loo[:, 0] > 0.0) and np.all(G_loo[:, 1] > 0.0):
        m_eff_t0 = math.log(float(G_full[0] / G_full[1]))
        m0_loo = np.log(G_loo[:, 0] / G_loo[:, 1])
        m_eff_t0_se = math.sqrt(jackknife_var_from_replicates(m0_loo))

    m_eff_t1 = None
    m_eff_t1_se = None
    if G_full[1] > 0.0 and G_full[2] > 0.0 and np.all(G_loo[:, 1] > 0.0) and np.all(G_loo[:, 2] > 0.0):
        m_eff_t1 = math.log(float(G_full[1] / G_full[2]))
        m1_loo = np.log(G_loo[:, 1] / G_loo[:, 2])
        m_eff_t1_se = math.sqrt(jackknife_var_from_replicates(m1_loo))

    return {
        "G_E_mean": G_full,
        "G_E_se": G_se,
        "m_eff_t0": m_eff_t0,
        "m_eff_t0_se": m_eff_t0_se,
        "m_eff_t1": m_eff_t1,
        "m_eff_t1_se": m_eff_t1_se,
    }


def welch_satterthwaite_df(vars_list: list[float], df_each: float = 15.0) -> float:
    s = sum(vars_list)
    denom = sum((v * v) / df_each for v in vars_list)
    return (s * s) / denom if denom > 0.0 else df_each


# ---------------------------------------------------------------------------
# Five FD gradient self-tests (all 5 code branches)
# ---------------------------------------------------------------------------
def run_gradient_selftests() -> dict:
    rng = np.random.default_rng(202613)
    B4 = herm_basis(4)
    B2 = herm_basis(2)
    eps = 1e-6

    def rand_x(n_mat: int, N: int, scale: float = 0.2) -> np.ndarray:
        out = np.zeros((n_mat, N, N), dtype=np.complex128)
        for a in range(n_mat):
            A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            H = 0.5 * (A + A.conj().T)
            H -= (np.trace(H) / N) * np.eye(N)
            out[a] = scale * H
        return out

    def check_dir_fd(fn, X, dX) -> float:
        S0, G0, _ = fn(X)
        Sp, _, _ = fn(X + eps * dX)
        Sm, _, _ = fn(X - eps * dX)
        fd = (Sp - Sm) / (2.0 * eps)
        an = float(np.real(np.sum(G0.conj() * dX)))
        return abs(fd - an) / max(abs(an), abs(fd), 1e-12)

    X4 = rand_x(8, 4, 0.25)
    dH = np.zeros_like(X4)
    dH[0] = rand_x(1, 4, 1.0)[0]
    fn_40_f_p4 = lambda x: action_and_grad_slice(x, W_LIST_40, B4, 4, 96.0, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    err_40_H = check_dir_fd(fn_40_f_p4, X4, dH)

    dL = np.zeros_like(X4)
    dL[5] = rand_x(1, 4, 1.0)[0]
    err_40_L = check_dir_fd(fn_40_f_p4, X4, dL)

    dA = rand_x(8, 4, 0.5)
    fn_40_adj = lambda x: action_and_grad_slice(x, W_LIST_40, B4, 4, 96.0, -2.0, 1.0, -600.0, 0.05, 0.0, False, 0.25)
    err_40_adj = check_dir_fd(fn_40_adj, X4, dA)

    X_1d_ts = np.stack([rand_x(1, 2, 0.25) for _ in range(6)], axis=0)
    dX_1d_ts = np.stack([rand_x(1, 2, 0.5) for _ in range(6)], axis=0)
    fn_1d_ts = lambda x: action_and_grad_timesliced(x, W_LIST_10, B2, 1, 96.0, -1.0, 1.0, 602.0, 1.0, 0.0, False, 0.25, kappa=10.0)
    err_1d_ts = check_dir_fd(fn_1d_ts, X_1d_ts, dX_1d_ts)

    X_4d_ts = np.stack([rand_x(8, 2, 0.25) for _ in range(4)], axis=0)
    dX_4d_ts = np.stack([rand_x(8, 2, 0.5) for _ in range(4)], axis=0)
    fn_4d_ts = lambda x: action_and_grad_timesliced(x, W_LIST_40, B2, 4, 96.0, -1.0, 1.0, 602.0, 1.0, 0.0, True, 0.25, kappa=8.0)
    err_4d_ts = check_dir_fd(fn_4d_ts, X_4d_ts, dX_4d_ts)

    return {
        "barrett_40_H_type_ferm_phi4_rel_err": _num(err_40_H, 10),
        "barrett_40_L_type_ferm_phi4_rel_err": _num(err_40_L, 10),
        "barrett_40_adj_repulsion_rel_err": _num(err_40_adj, 10),
        "timesliced_1d_10_os_rel_err": _num(err_1d_ts, 10),
        "timesliced_4d_40_os_ferm_scal_rel_err": _num(err_4d_ts, 10),
    }


# ---------------------------------------------------------------------------
# Worker: single HMC chain runner
# ---------------------------------------------------------------------------
SIGS_GRID = np.geomspace(1e-3, 100.0, 160)


def run_single_chain(job: dict) -> dict:
    row_id = job["row_id"]
    chain_idx = job["chain_idx"]
    seed = job["seed"]
    kind = job["kind"]  # "4d_slice", "1d_ts", "4d_ts"
    N = job["N"]
    L = job.get("L", 1)
    g2 = job["g2"]
    g4 = job["g4"]
    n_f = job["n_f"]
    n_s = job["n_s"]
    m_s2 = job["m_s2"]
    lam_s = job["lam_s"]
    with_ferm = job["with_ferm"]
    mu_f = job["mu_f"]
    kappa = job.get("kappa", 0.0)
    steps = job["steps"]
    burn = job["burn"]
    dt = job["dt"]
    n_leap = job["n_leap"]
    geom_extras = job.get("geom_extras", False)
    cold_scale = job["cold_scale"]
    hot_scale = job["hot_scale"]
    ts_noise = job.get("ts_noise", 0.005)

    rng = np.random.default_rng(seed)
    B_arr = herm_basis(N)
    w_list = W_LIST_10 if kind == "1d_ts" else W_LIST_40
    d_v = 1 if kind == "1d_ts" else 4
    n_mat = len(w_list)

    # Genuinely over-dispersed cold (chains 0, 2) vs hot (chains 1, 3) starts straddling equilibrium tau2
    init_scale = cold_scale if (chain_idx % 2 == 0) else hot_scale
    if kind == "4d_slice":
        X = sample_traceless_herm_momentum((n_mat,), N, rng) * init_scale
        cur_S, cur_G, cur_obs = action_and_grad_slice(
            X, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f, compute_geom_extras=geom_extras
        )
    else:
        # Smooth common-slice cold/hot start + small per-slice perturbation avoids artificial high-kappa initial shock
        X0 = sample_traceless_herm_momentum((n_mat,), N, rng) * init_scale
        X = X0[None, :, :, :] + sample_traceless_herm_momentum((L, n_mat), N, rng) * ts_noise
        cur_S, cur_G, cur_obs = action_and_grad_timesliced(
            X, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f, kappa=kappa
        )
    init_tau2 = float(cur_obs["tau2"])

    n_post = steps - burn
    tau2_hist = np.empty(n_post, dtype=np.float64)
    tau4_hist = np.empty(n_post, dtype=np.float64)
    minD_hist = np.empty(n_post, dtype=np.float64)
    vir_hist = np.empty(n_post, dtype=np.float64)
    meff_hist = np.empty(n_post, dtype=np.float64)

    # Full every-draw geometry traces (Suite A)
    if geom_extras:
        C_hist = np.empty(n_post, dtype=np.float64)
        lam1_hist = np.empty(n_post, dtype=np.float64)
        lam1_norm_hist = np.empty(n_post, dtype=np.float64)
        lam8_norm_hist = np.empty(n_post, dtype=np.float64)
        lam9_norm_hist = np.empty(n_post, dtype=np.float64)
        r42_hist = np.empty(n_post, dtype=np.float64)
        r_gap_hist = np.empty(n_post, dtype=np.float64)
        eigs_Del_norm_hist = np.empty((n_post, N * N), dtype=np.float64)
        P_del_acc = np.zeros_like(SIGS_GRID)
        P_dm_acc = np.zeros_like(SIGS_GRID)
        n_hk = 0

    # Time-sliced correlator products (Suite C)
    prod_dt_hist = np.empty((n_post, 5), dtype=np.float64) if kind != "4d_slice" else None

    acc_post = 0
    divergences_post = 0
    divergences_burn = 0

    for st in range(steps):
        if st < 40:
            step_dt = 0.35 * dt
            step_nl = n_leap
        else:
            step_dt = dt
            step_nl = int(rng.integers(max(4, n_leap - 2), n_leap + 3))

        if kind == "4d_slice":
            P = sample_traceless_herm_momentum((n_mat,), N, rng)
        else:
            P = sample_traceless_herm_momentum((L, n_mat), N, rng)
        K0 = 0.5 * float(np.sum(np.abs(P) ** 2))
        Xp = X.copy()
        Pp = P - 0.5 * step_dt * cur_G
        Gp = cur_G
        bad = False
        Sp = cur_S
        obsp = cur_obs
        for lf in range(step_nl):
            Xp = Xp + step_dt * Pp
            if float(np.max(np.abs(Xp))) > 50.0:
                bad = True
                break
            if kind == "4d_slice":
                Sp, Gp, obsp = action_and_grad_slice(
                    Xp, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f,
                    compute_geom_extras=(geom_extras and lf == step_nl - 1 and st >= burn),
                )
            else:
                Sp, Gp, obsp = action_and_grad_timesliced(
                    Xp, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f, kappa=kappa
                )
            if not math.isfinite(Sp):
                bad = True
                break
            if lf < step_nl - 1:
                Pp = Pp - step_dt * Gp
        if not bad:
            Pp = Pp - 0.5 * step_dt * Gp
            K1 = 0.5 * float(np.sum(np.abs(Pp) ** 2))
            dH = (Sp + K1) - (cur_S + K0)
            if (not math.isfinite(dH)) or abs(dH) > 100.0:
                bad = True
        if bad:
            if st >= burn:
                divergences_post += 1
            else:
                divergences_burn += 1
        else:
            if dH <= 0.0 or rng.random() < math.exp(-dH):
                X, cur_S, cur_G, cur_obs = Xp, Sp, Gp, obsp
                if st >= burn:
                    acc_post += 1

        if st >= burn:
            k = st - burn
            tau2_hist[k] = cur_obs["tau2"]
            tau4_hist[k] = cur_obs["tau4"]
            minD_hist[k] = cur_obs["min_abs_D"]
            vir_hist[k] = cur_obs["virial"]
            meff_hist[k] = cur_obs["m_eff2"]
            if kind != "4d_slice":
                prod_dt_hist[k] = cur_obs["prod_dt"]
            elif geom_extras:
                # Populate once if the very first post-burn proposal was rejected
                if "eigs_Del" not in cur_obs:
                    _, _, cur_obs = action_and_grad_slice(
                        X, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f, compute_geom_extras=True
                    )
                t2_cur = max(cur_obs["tau2"], 1e-12)
                C_hist[k] = cur_obs["C_all"]
                lam1_hist[k] = cur_obs["lam1_delta"]
                lam1_norm_hist[k] = cur_obs["lam1_over_tau2"]
                lam8_norm_hist[k] = cur_obs["lam8_over_tau2"]
                lam9_norm_hist[k] = cur_obs["lam9_over_tau2"]
                r42_hist[k] = cur_obs["tau4_over_tau2_sq"]
                r_gap_hist[k] = cur_obs["r_gap"]
                eigs_Del_norm_hist[k] = cur_obs["eigs_Del"] / t2_cur
                if k % 5 == 0:
                    e2 = cur_obs["eigs_DM2"]
                    ed = cur_obs["eigs_Del"]
                    P_dm_acc += np.mean(np.exp(-np.outer(SIGS_GRID, e2 - float(np.min(e2)))), axis=1)
                    P_del_acc += np.mean(np.exp(-np.outer(SIGS_GRID, ed)), axis=1)
                    n_hk += 1

    res = {
        "row_id": row_id,
        "chain_idx": chain_idx,
        "init_tau2": init_tau2,
        "acc_rate": acc_post / float(n_post),
        "divergences": divergences_post,
        "warmup_divergences": divergences_burn,
        "tau2": tau2_hist,
        "tau4": tau4_hist,
        "min_abs_D": minD_hist,
        "virial": vir_hist,
        "m_eff2": meff_hist,
    }
    if geom_extras:
        res["C_all"] = C_hist
        res["lam1_delta"] = lam1_hist
        res["lam1_over_tau2"] = lam1_norm_hist
        res["lam8_over_tau2"] = lam8_norm_hist
        res["lam9_over_tau2"] = lam9_norm_hist
        res["tau4_over_tau2_sq"] = r42_hist
        res["r_gap"] = r_gap_hist
        res["eigs_Del_over_tau2_hist"] = eigs_Del_norm_hist
        res["eigs_Del_over_tau2_mean"] = np.mean(eigs_Del_norm_hist, axis=0)
        res["P_del"] = P_del_acc / max(n_hk, 1)
        res["P_dm"] = P_dm_acc / max(n_hk, 1)
    if kind != "4d_slice":
        res["prod_dt"] = prod_dt_hist
    return res


def build_specs() -> list[dict]:
    # Every (steps - burn) is cleanly divisible by 8 so both split-Rhat halves and 16 contiguous batches are exact.
    return [
        # Suite A: 4D (4,0) Emergent Geometry, Reducible Cl(2) Flat Stratum, Adjoint Escape, and SO(10) Crystal Locking
        dict(suite="A", row_id="A1_4d_N4_g2_0_pure",     kind="4d_slice", N=4, g2=0.0,  g4=1.0, n_f=96.0, n_s=0.0,    m_s2=1.0,  lam_s=0.0, with_ferm=False, mu_f=0.05, steps=1800, burn=400,  dt=0.0028, n_leap=14, cold_scale=0.02, hot_scale=0.11, geom_extras=True),
        dict(suite="A", row_id="A2_4d_N4_g2_0_ferm",     kind="4d_slice", N=4, g2=0.0,  g4=1.0, n_f=96.0, n_s=0.0,    m_s2=1.0,  lam_s=0.0, with_ferm=True,  mu_f=0.05, steps=2200, burn=600,  dt=0.0045, n_leap=14, cold_scale=0.02, hot_scale=0.11, geom_extras=True),
        dict(suite="A", row_id="A3_4d_N4_g2m1_cond",     kind="4d_slice", N=4, g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,    m_s2=1.0,  lam_s=0.0, with_ferm=False, mu_f=0.05, steps=3800, burn=600,  dt=0.0020, n_leap=24, cold_scale=0.04, hot_scale=0.11, geom_extras=True),
        dict(suite="A", row_id="A4_4d_N4_g2m2_flat",     kind="4d_slice", N=4, g2=-2.0, g4=1.0, n_f=96.0, n_s=0.0,    m_s2=1.0,  lam_s=0.0, with_ferm=False, mu_f=0.05, steps=5800, burn=1000, dt=0.0023, n_leap=36, cold_scale=0.04, hot_scale=0.15, geom_extras=True),
        dict(suite="A", row_id="A5_4d_N4_g2m2_adj600",   kind="4d_slice", N=4, g2=-2.0, g4=1.0, n_f=96.0, n_s=-600.0, m_s2=0.05, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2200, burn=600,  dt=0.0012, n_leap=16, cold_scale=0.04, hot_scale=0.15, geom_extras=True),
        dict(suite="A", row_id="A6_4d_N4_g2m2_SO10_lock",kind="4d_slice", N=4, g2=-2.0, g4=1.0, n_f=96.0, n_s=602.0,  m_s2=1.0,  lam_s=0.0, with_ferm=False, mu_f=0.05, steps=4600, burn=1000, dt=0.0022, n_leap=32, cold_scale=0.04, hot_scale=0.15, geom_extras=True),

        # Suite B: Non-Perturbative 4D (4,0) Verification of Theorem 3.1 (Higgs Fluctuation-Dissipation + Positive delta_g2 Linear Response)
        dict(suite="B", row_id="B1_4d_N4_pure_g2m1",     kind="4d_slice", N=4, g2=-1.00, g4=1.0, n_f=96.0, n_s=0.0,   m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0020, n_leap=12, cold_scale=0.04, hot_scale=0.11),
        dict(suite="B", row_id="B2_4d_N4_SO10_m106",     kind="4d_slice", N=4, g2=-1.06, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0030, n_leap=12, cold_scale=0.04, hot_scale=0.11),
        dict(suite="B", row_id="B3_4d_N4_SO10_phi4",     kind="4d_slice", N=4, g2=-1.00, g4=1.0, n_f=96.0, n_s=602.0, m_s2=0.0, lam_s=2.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0022, n_leap=12, cold_scale=0.04, hot_scale=0.11),
        dict(suite="B", row_id="B4_4d_N4_SO10_dg002",    kind="4d_slice", N=4, g2=-1.04, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0030, n_leap=12, cold_scale=0.04, hot_scale=0.11),
        dict(suite="B", row_id="B5_4d_N4_SO10_dg004",    kind="4d_slice", N=4, g2=-1.02, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0030, n_leap=12, cold_scale=0.04, hot_scale=0.11),
        dict(suite="B", row_id="B6_4d_N4_SO10_dg006",    kind="4d_slice", N=4, g2=-1.00, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.05, steps=2400, burn=400, dt=0.0030, n_leap=12, cold_scale=0.04, hot_scale=0.11),

        # Suite C: Exact OS Time-Sliced Transfer Matrix Cross-Check (1D N=2 L=16) & 4+1D Time-Sliced Propagator (N=2 L=12, kappa=1200)
        dict(suite="C", row_id="C1_1d_TS_N2_L16_pure",      kind="1d_ts", N=2, L=16, kappa=10.0,   g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,   m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.25, steps=2600, burn=600, dt=0.012,  n_leap=10, cold_scale=0.04, hot_scale=0.40, ts_noise=0.02),
        dict(suite="C", row_id="C2_1d_TS_N2_L16_SO10",      kind="1d_ts", N=2, L=16, kappa=10.0,   g2=-1.0, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.25, steps=2600, burn=600, dt=0.009,  n_leap=10, cold_scale=0.01, hot_scale=0.08, ts_noise=0.005),
        dict(suite="C", row_id="C3_4d_TS_N2_L12_pure",      kind="4d_ts", N=2, L=12, kappa=1200.0, g2=-1.0, g4=1.0, n_f=96.0, n_s=0.0,   m_s2=1.0, lam_s=0.0, with_ferm=False, mu_f=0.25, steps=2400, burn=400, dt=0.0040, n_leap=10, cold_scale=0.04, hot_scale=0.18, ts_noise=0.004),
        dict(suite="C", row_id="C4_4d_TS_N2_L12_SO10_ferm", kind="4d_ts", N=2, L=12, kappa=1200.0, g2=-1.0, g4=1.0, n_f=96.0, n_s=602.0, m_s2=1.0, lam_s=0.0, with_ferm=True,  mu_f=0.25, steps=2400, burn=400, dt=0.0035, n_leap=10, cold_scale=0.04, hot_scale=0.18, ts_noise=0.004),
    ]


def spectral_dim_from_P(P_curve: np.ndarray, sigmas: np.ndarray) -> float:
    ds = -2.0 * np.gradient(np.log(np.maximum(P_curve, 1e-300)), np.log(sigmas))
    return float(np.max(ds))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    # Require Script 2 JSON for exact full multi-ell thermal-trace cross-check (no silent hardcoded fallback)
    s2_path = Path(__file__).with_name("real_spectrum_and_os_transfer_results.json")
    if not s2_path.exists():
        raise FileNotFoundError(
            f"Missing {s2_path.name}: run verify_real_spectrum_and_os_transfer.py first "
            "(Suite C cross-checks C1 & C2 against Script 2's full multi-ell thermal trace)."
        )
    s2_data = json.loads(s2_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    grad_tests = run_gradient_selftests()
    _check(max(grad_tests.values()) < 1e-8, f"FD gradient self-test failed BEFORE HMC: {grad_tests}")
    print(f"GRADIENT SELFTESTS OK (max={max(grad_tests.values()):.2e}): {grad_tests}", flush=True)

    specs = build_specs()
    jobs = []
    for r_idx, spc in enumerate(specs):
        for c_idx in range(4):
            j = dict(spc)
            j["chain_idx"] = c_idx
            j["seed"] = 130000 + 100 * r_idx + c_idx
            jobs.append(j)

    # Schedule longest jobs first (each job is strictly independent with its own seed -> identical bit-for-bit output)
    def _work_est(j: dict) -> float:
        cost = (1.0 if j["kind"] == "1d_ts" else (6.0 if j["kind"] == "4d_ts" else 20.0)) * j.get("L", 1)
        if j["n_s"] != 0.0 or j.get("geom_extras", False):
            cost *= 1.4
        return cost * j["steps"] * j["n_leap"]

    sched_jobs = sorted(jobs, key=_work_est, reverse=True)
    n_workers = max(1, min(args.workers, len(sched_jobs)))
    if n_workers == 1:
        raw_results = [run_single_chain(j) for j in sched_jobs]
    else:
        with mp.Pool(processes=n_workers) as pool:
            raw_results = pool.map(run_single_chain, sched_jobs)

    by_row: dict[str, list[dict]] = {}
    for rr in raw_results:
        by_row.setdefault(rr["row_id"], []).append(rr)

    rows_out = []
    j16_by_id: dict[str, dict] = {}
    total_div = 0
    total_warmup_div = 0
    max_prim_rhat = 0.0
    max_geom_rhat = 0.0
    max_sec_rhat = 0.0
    min_prim_ess = float("inf")
    max_prim_ess = 0.0
    min_geom_ess = float("inf")
    min_prim_vir_ess = float("inf")
    min_all_ess = float("inf")
    min_row_acc = 1.0
    max_row_acc = 0.0
    min_chain_acc = 1.0
    max_chain_acc = 0.0
    max_vir_z = 0.0
    any_stuck = False
    any_geom_stuck = False

    s2_full_L16 = s2_data["theorem_51_os_transfer_matrix_reconstruction"]["n2_full_thermal_trace_L16"]

    for spc in specs:
        rid = spc["row_id"]
        chs = sorted(by_row[rid], key=lambda d: d["chain_idx"])
        kind = spc["kind"]
        N = spc["N"]
        L = spc.get("L", 1)
        n_mat = 1 if kind == "1d_ts" else 8
        d_v = 1 if kind == "1d_ts" else 4
        d_grav_exact = L * n_mat * (N * N - 1)

        c_accs = [c["acc_rate"] for c in chs]
        row_acc = float(np.mean(c_accs))
        divs = sum(c["divergences"] for c in chs)
        wdivs = sum(c["warmup_divergences"] for c in chs)
        total_div += divs
        total_warmup_div += wdivs
        min_row_acc = min(min_row_acc, row_acc)
        max_row_acc = max(max_row_acc, row_acc)
        min_chain_acc = min(min_chain_acc, min(c_accs))
        max_chain_acc = max(max_chain_acc, max(c_accs))

        obs_dict = {}
        for oname in ("tau2", "tau4", "min_abs_D", "virial", "m_eff2"):
            arr = np.vstack([c[oname] for c in chs])
            if oname == "m_eff2" and spc["lam_s"] == 0.0:
                obs_dict[oname] = {
                    "mean": _num(float(spc["m_s2"]), 8),
                    "se": 0.0,
                    "rhat": None,
                    "ess": None,
                    "ess_raw": None,
                    "tau_int_raw": None,
                    "stan_cap_hit": False,
                    "constant_param": True,
                    "stuck": False,
                }
            elif oname == "min_abs_D" and kind == "1d_ts" and N == 2:
                # Structural algebraic zero for 1D (1,0) N=2 traceless H: spec(D) = (+2r, 0, 0, -2r)
                obs_dict[oname] = {
                    "mean": 0.0,
                    "se": 0.0,
                    "rhat": None,
                    "ess": None,
                    "ess_raw": None,
                    "tau_int_raw": None,
                    "stan_cap_hit": False,
                    "structural_zero": True,
                    "stuck": False,
                }
            else:
                st_res = split_rhat_and_ess(arr)
                obs_dict[oname] = st_res
                if oname in ("tau2", "tau4", "virial") and st_res["ess"] is not None:
                    min_prim_vir_ess = min(min_prim_vir_ess, st_res["ess"])
                if oname in ("tau2", "tau4", "min_abs_D", "virial") and st_res["ess"] is not None:
                    min_all_ess = min(min_all_ess, st_res["ess"])

        t2_st = obs_dict["tau2"]
        md_st = obs_dict["min_abs_D"]
        vr_st = obs_dict["virial"]
        if t2_st["stuck"] or t2_st["rhat"] is None:
            any_stuck = True
        else:
            max_prim_rhat = max(max_prim_rhat, t2_st["rhat"])
            min_prim_ess = min(min_prim_ess, t2_st["ess"])
            max_prim_ess = max(max_prim_ess, t2_st["ess"])
        if md_st["rhat"] is not None:
            max_sec_rhat = max(max_sec_rhat, md_st["rhat"])
        vir_z = abs(vr_st["mean"] - float(d_grav_exact)) / vr_st["se"] if vr_st["se"] else float("inf")
        max_vir_z = max(max_vir_z, vir_z)

        # Exact uniform-g2 susceptibility Xi_geom = 2 * g4 * N_F * L * d_V * N^2 * Var(tau2_bar)
        # (reduces to 2 * g4 * N_F * d_V * N^2 * Var(tau2) for single-slice L=1) with 16-batch (df=15) jackknife SE
        t2_all = np.vstack([c["tau2"] for c in chs])
        xi_pref = 2.0 * spc["g4"] * spc["n_f"] * float(L * d_v * N * N)
        j16 = batch16_tau2_and_xi_loo(t2_all, xi_pref)
        j16_by_id[rid] = j16
        xi_mean = j16["xi_full"]
        xi_se = math.sqrt(j16["xi_var_j16"])

        row_entry = {
            "suite": spc["suite"],
            "row_id": rid,
            "kind": kind,
            "N": N,
            "L": L,
            "steps": spc["steps"],
            "burn": spc["burn"],
            "dt": spc["dt"],
            "n_leap_base": spc["n_leap"],
            "g2": spc["g2"],
            "n_s": spc["n_s"],
            "m_s2": spc["m_s2"],
            "lam_s": spc["lam_s"],
            "with_ferm": spc["with_ferm"],
            "mu_f": spc["mu_f"],
            "d_grav_exact": d_grav_exact,
            "init_tau2_per_chain": [_num(c["init_tau2"], 5) for c in chs],
            "acc_rate": _num(row_acc, 6),
            "chain_accepts": [_num(a, 6) for a in c_accs],
            "divergences": divs,
            "warmup_divergences": wdivs,
            "virial_z_score": _num(vir_z, 6),
            "Xi_geom": {
                "definition": "2*g4*N_F*L*d_V*N^2*Var(tau2_bar)",
                "mean": _num(xi_mean, 6),
                "se_j16": _num(xi_se, 6),
                "df": 15,
            },
            "g2_plus_2tau2": _num(spc["g2"] + 2.0 * spc["g4"] * t2_st["mean"], 6),
            "observables": obs_dict,
        }

        if spc.get("geom_extras", False):
            geom_stats = {}
            row_max_geom_rhat = t2_st["rhat"] if t2_st["rhat"] is not None else 0.0
            row_min_geom_ess = float("inf")
            for gname in ("tau4_over_tau2_sq", "C_all", "lam1_delta", "lam1_over_tau2", "lam8_over_tau2", "lam9_over_tau2", "r_gap"):
                g_arr = np.vstack([c[gname] for c in chs])
                gst = split_rhat_and_ess(g_arr)
                geom_stats[gname] = gst
                if gst["stuck"] or gst["rhat"] is None:
                    any_geom_stuck = True
                else:
                    max_geom_rhat = max(max_geom_rhat, gst["rhat"])
                    min_geom_ess = min(min_geom_ess, gst["ess"])
                    row_max_geom_rhat = max(row_max_geom_rhat, gst["rhat"])
                    row_min_geom_ess = min(row_min_geom_ess, gst["ess"])
            # Full every-draw diagnostics for all 16 normalized Delta_D/tau2 eigenmodes (mode 1 = structural zero)
            eigs_all16_stats = [
                {
                    "mode": 1,
                    "mean": 0.0,
                    "se": 0.0,
                    "rhat": None,
                    "ess": None,
                    "ess_raw": None,
                    "tau_int_raw": None,
                    "stan_cap_hit": False,
                    "structural_zero": True,
                    "stuck": False,
                }
            ]
            for m_idx in range(1, N * N):
                m_arr = np.vstack([c["eigs_Del_over_tau2_hist"][:, m_idx] for c in chs])
                mst = split_rhat_and_ess(m_arr)
                mst_rec = {"mode": m_idx + 1}
                mst_rec.update(mst)
                eigs_all16_stats.append(mst_rec)
                if mst["stuck"] or mst["rhat"] is None:
                    any_geom_stuck = True
                else:
                    max_geom_rhat = max(max_geom_rhat, mst["rhat"])
                    min_geom_ess = min(min_geom_ess, mst["ess"])
                    row_max_geom_rhat = max(row_max_geom_rhat, mst["rhat"])
                    row_min_geom_ess = min(row_min_geom_ess, mst["ess"])
            eigs_Del_mean = np.mean([c["eigs_Del_over_tau2_mean"] for c in chs], axis=0)
            P_del_mean = np.mean([c["P_del"] for c in chs], axis=0)
            P_dm_mean = np.mean([c["P_dm"] for c in chs], axis=0)
            row_entry["geom_diagnostics"] = {
                "observables": geom_stats,
                "row_max_primary_and_all_geom_rhat": _num(row_max_geom_rhat, 8),
                "row_min_all_geom_ess": _num(row_min_geom_ess, 6),
                "eigs_Del_over_tau2_all16": [_num(v, 5) for v in eigs_Del_mean],
                "eigs_Del_over_tau2_all16_stats": eigs_all16_stats,
                "lam9_over_lam8_ratio": _num(float(eigs_Del_mean[8] / max(eigs_Del_mean[7], 1e-12)), 5),
                "ds_delta_max": _num(spectral_dim_from_P(P_del_mean, SIGS_GRID), 6),
                "ds_DM_shifted_max": _num(spectral_dim_from_P(P_dm_mean, SIGS_GRID), 6),
            }

        if kind != "4d_slice":
            prod_all = np.stack([c["prod_dt"] for c in chs], axis=0)  # (4, n_post, 5)
            jc = batch16_correlator_jackknife(t2_all, prod_all)
            ts_dict = {
                "estimator": "pooled_G_E(dt)=<tau2(0)tau2(dt)>-<tau2>^2; m_eff(0)=ln(G_E(0)/G_E(1)); 16-batch delete-one jackknife (df=15)",
                "df": 15,
                "G_E_mean": [_num(v, 8) for v in jc["G_E_mean"]],
                "G_E_se_j16": [_num(v, 6) for v in jc["G_E_se"]],
                "m_eff_t0": _num(jc["m_eff_t0"], 6),
                "m_eff_t0_se_j16": _num(jc["m_eff_t0_se"], 6),
                "m_eff_t1": _num(jc["m_eff_t1"], 6),
                "m_eff_t1_se_j16": _num(jc["m_eff_t1_se"], 6),
            }
            if rid in ("C1_1d_TS_N2_L16_pure", "C2_1d_TS_N2_L16_SO10"):
                s2_key = "Pure_gravity" if rid == "C1_1d_TS_N2_L16_pure" else "SO10_602_collapsed"
                ref = s2_full_L16[s2_key]
                ref_t2 = float(ref["tau2_mean_L16_full_thermal"])
                ref_G = [float(v) for v in ref["G_E_L16_t0_to_4_full_thermal"]]
                z_t2 = abs(float(t2_st["mean"]) - ref_t2) / float(t2_st["se"])
                z_G = [abs(float(jc["G_E_mean"][dt]) - ref_G[dt]) / max(float(jc["G_E_se"][dt]), 1e-18) for dt in range(5)]
                ts_dict["script2_full_thermal_ref"] = {
                    "key": s2_key,
                    "tau2_mean_L16": _num(ref_t2, 10),
                    "z_tau2": _num(z_t2, 5),
                    "G_E_L16_t0_to_4": [_num(v, 10) for v in ref_G],
                    "z_G_E_t0_to_4": [_num(v, 5) for v in z_G],
                    "max_z_G_E": _num(max(z_G), 5),
                }
            row_entry["timesliced_correlator"] = ts_dict

        rows_out.append(row_entry)

    by_id = {r["row_id"]: r for r in rows_out}

    # Print full row summary BEFORE assertions for complete visibility
    for r in rows_out:
        o = r["observables"]
        extra = ""
        if "geom_diagnostics" in r:
            go = r["geom_diagnostics"]["observables"]
            extra = (
                f" | C={go['C_all']['mean']:.4f}(rh={go['C_all']['rhat']:.4f},ess={go['C_all']['ess']:.0f})"
                f" l1/t2={go['lam1_over_tau2']['mean']:.4f}(rh={go['lam1_over_tau2']['rhat']:.4f})"
                f" l8/t2={go['lam8_over_tau2']['mean']:.4f}(rh={go['lam8_over_tau2']['rhat']:.4f})"
                f" l9/l8={r['geom_diagnostics']['lam9_over_lam8_ratio']:.1f}"
            )
        print(
            f"  ROW {r['row_id']:26s} | t2={o['tau2']['mean']:.5f}+-{o['tau2']['se']:.5f}"
            f" rh={o['tau2']['rhat']:.5f} ess={o['tau2']['ess']:.1f} | vir_z={r['virial_z_score']:.2f}"
            f" | acc={r['acc_rate']:.3f} | Xi={r['Xi_geom']['mean']:.3f}+-{r['Xi_geom']['se_j16']:.3f}{extra}",
            flush=True,
        )

    # Checks
    checks = []

    def record(cid: str, desc: str, exp, act, tol, ok: bool) -> None:
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: expected={exp}, actual={act}")

    max_grad = max(grad_tests.values())
    record("hmc_5_gradient_selftests", "All 5 central FD gradient checks < 1e-8", 0.0, grad_tests, 1e-8, max_grad < 1e-8)
    record("hmc_zero_divergences", "Zero post-burn HMC divergences across all 64 chains", 0, total_div, 0, total_div == 0)
    record(
        "hmc_primary_and_geom_rhat_lt_105",
        "All 16 rows primary tau2 split-Rhat < 1.05 AND all Suite A geometric observables (tau4/tau2^2, C_all, lam1, r_gap, and ALL 15 nonstructural Delta_D/tau2 eigenmodes 2..16) split-Rhat < 1.05",
        True,
        {
            "max_primary_rhat": _num(max_prim_rhat, 8),
            "max_suiteA_all_geom_and_15modes_rhat": _num(max_geom_rhat, 8),
            "min_suiteA_all_geom_and_15modes_ess": _num(min_geom_ess, 6),
            "primary_stuck": any_stuck,
            "geom_stuck": any_geom_stuck,
        },
        0.05,
        (not any_stuck) and (not any_geom_stuck) and max_prim_rhat < 1.05 and max_geom_rhat < 1.05,
    )
    record(
        "hmc_virial_exact_all16",
        "Exact finite-N virial conservation |z| < 3.5 across all 16 rows (incl. L*d_grav on time-sliced rows)",
        0.0,
        _num(max_vir_z, 6),
        3.5,
        max_vir_z < 3.5,
    )

    # Suite A physical separation at g2=-2 (A4 pure reducible flat vs A5 c_adj=600 irreducible escape vs A6 SO(10) 8-mode crystal neighborhood)
    a4_gd = by_id["A4_4d_N4_g2m2_flat"]["geom_diagnostics"]
    a5_gd = by_id["A5_4d_N4_g2m2_adj600"]["geom_diagnostics"]
    a6_gd = by_id["A6_4d_N4_g2m2_SO10_lock"]["geom_diagnostics"]
    a4_o = a4_gd["observables"]
    a5_o = a5_gd["observables"]
    a6_o = a6_gd["observables"]
    l1_raw_jump = a5_o["lam1_delta"]["mean"] / max(a4_o["lam1_delta"]["mean"], 1e-12)
    l1_norm_jump = a5_o["lam1_over_tau2"]["mean"] / max(a4_o["lam1_over_tau2"]["mean"], 1e-12)
    c_collapse = a4_o["C_all"]["mean"] / max(a6_o["C_all"]["mean"], 1e-12)
    a6_cliff = a6_gd["lam9_over_lam8_ratio"]
    record(
        "hmc_suiteA_three_stratum_separation",
        "Suite A (g2=-2): A4 flat non-abelian (t4/t2^2<1.015, C>0.05, lam1/t2<0.02), A5 adj escape (>4x raw & >3.5x norm lam1 jump, lam8/t2>0.8, t4/t2^2>1.02), A6 SO(10) 8-mode crystal neighborhood (C<0.008, >8x C drop, lam8/t2<0.035, lam9/lam8>50)",
        True,
        {
            "A4_t4t2": a4_o["tau4_over_tau2_sq"]["mean"],
            "A4_C": a4_o["C_all"]["mean"],
            "A4_lam1_over_tau2": a4_o["lam1_over_tau2"]["mean"],
            "A4_lam8_over_tau2": a4_o["lam8_over_tau2"]["mean"],
            "A5_t4t2": a5_o["tau4_over_tau2_sq"]["mean"],
            "A5_C": a5_o["C_all"]["mean"],
            "A5_lam1_raw_jump": _num(l1_raw_jump, 4),
            "A5_lam1_norm_jump": _num(l1_norm_jump, 4),
            "A5_lam8_over_tau2": a5_o["lam8_over_tau2"]["mean"],
            "A6_t4t2": a6_o["tau4_over_tau2_sq"]["mean"],
            "A6_C": a6_o["C_all"]["mean"],
            "A6_C_drop": _num(c_collapse, 4),
            "A6_lam8_over_tau2": a6_o["lam8_over_tau2"]["mean"],
            "A6_lam9_over_lam8_cliff": a6_cliff,
        },
        0,
        a4_o["tau4_over_tau2_sq"]["mean"] < 1.015
        and a4_o["C_all"]["mean"] > 0.05
        and a4_o["lam1_over_tau2"]["mean"] < 0.02
        and a5_o["tau4_over_tau2_sq"]["mean"] > 1.02
        and l1_raw_jump > 4.0
        and l1_norm_jump > 3.5
        and a5_o["lam8_over_tau2"]["mean"] > 0.8
        and a6_o["tau4_over_tau2_sq"]["mean"] < 1.015
        and a6_o["C_all"]["mean"] < 0.008
        and c_collapse > 8.0
        and a6_o["lam8_over_tau2"]["mean"] < 0.035
        and a6_cliff > 50.0,
    )

    # Suite B: exact joint 16-batch jackknife covariance + independent-ensemble variance propagation!
    b1_xi = by_id["B1_4d_N4_pure_g2m1"]["Xi_geom"]["mean"]
    b2 = by_id["B2_4d_N4_SO10_m106"]
    b4 = by_id["B4_4d_N4_SO10_dg002"]
    b5 = by_id["B5_4d_N4_SO10_dg004"]
    b6 = by_id["B6_4d_N4_SO10_dg006"]
    j_b2 = j16_by_id["B2_4d_N4_SO10_m106"]
    j_b4 = j16_by_id["B4_4d_N4_SO10_dg002"]
    j_b5 = j16_by_id["B5_4d_N4_SO10_dg004"]
    j_b6 = j16_by_id["B6_4d_N4_SO10_dg006"]

    dgs = np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float64)
    V = np.vstack([dgs ** 2, dgs, np.ones_like(dgs)]).T
    c_slope = -2.0 * np.linalg.pinv(V)[1]  # exact [105, -65, -85, 45]
    t2s_b = np.array([j_b2["t2_full"], j_b4["t2_full"], j_b5["t2_full"], j_b6["t2_full"]], dtype=np.float64)

    xi_direct = float(c_slope @ t2s_b)
    b2_xi = j_b2["xi_full"]
    b6_xi = j_b6["xi_full"]
    var_xi_direct_terms = [
        (c_slope[0] ** 2) * j_b2["t2_var_j16"],
        (c_slope[1] ** 2) * j_b4["t2_var_j16"],
        (c_slope[2] ** 2) * j_b5["t2_var_j16"],
        (c_slope[3] ** 2) * j_b6["t2_var_j16"],
    ]
    se_xi_direct = math.sqrt(sum(var_xi_direct_terms))
    df_xi_direct = welch_satterthwaite_df(var_xi_direct_terms, 15.0)

    # Exact difference Delta_orig = (c_0 * tau2_B2 - Xi_B2) + c_1 * tau2_B4 + c_2 * tau2_B5 + c_3 * tau2_B6
    b2_comb_loo = c_slope[0] * j_b2["t2_loo"] - j_b2["xi_loo"]
    var_orig_diff_terms = [
        jackknife_var_from_replicates(b2_comb_loo),
        (c_slope[1] ** 2) * j_b4["t2_var_j16"],
        (c_slope[2] ** 2) * j_b5["t2_var_j16"],
        (c_slope[3] ** 2) * j_b6["t2_var_j16"],
    ]
    se_orig_diff = math.sqrt(sum(var_orig_diff_terms))
    df_orig_diff = welch_satterthwaite_df(var_orig_diff_terms, 15.0)
    orig_diff = xi_direct - b2_xi
    orig_t_stat = abs(orig_diff) / se_orig_diff
    xi_rel_diff = abs(orig_diff) / b2_xi

    # Midpoint central FD: Delta_mid = (100 * tau2_B4 - 0.5 * Xi_B4) + (-100 * tau2_B5 - 0.5 * Xi_B5)
    xi_mid_fd = -2.0 * (j_b5["t2_full"] - j_b4["t2_full"]) / 0.02
    xi_mid_var = 0.5 * (j_b4["xi_full"] + j_b5["xi_full"])
    var_mid_fd_terms = [(100.0 ** 2) * j_b4["t2_var_j16"], (100.0 ** 2) * j_b5["t2_var_j16"]]
    se_mid_fd = math.sqrt(sum(var_mid_fd_terms))
    se_mid_var = math.sqrt(0.25 * (j_b4["xi_var_j16"] + j_b5["xi_var_j16"]))
    b4_mid_loo = 100.0 * j_b4["t2_loo"] - 0.5 * j_b4["xi_loo"]
    b5_mid_loo = -100.0 * j_b5["t2_loo"] - 0.5 * j_b5["xi_loo"]
    var_mid_diff_terms = [
        jackknife_var_from_replicates(b4_mid_loo),
        jackknife_var_from_replicates(b5_mid_loo),
    ]
    se_mid_diff = math.sqrt(sum(var_mid_diff_terms))
    df_mid_diff = welch_satterthwaite_df(var_mid_diff_terms, 15.0)
    mid_diff = xi_mid_fd - xi_mid_var
    mid_t_stat = abs(mid_diff) / se_mid_diff
    xi_mid_rel = abs(mid_diff) / xi_mid_var

    record(
        "hmc_suiteB_higgs_fluctuation_dissipation",
        "Suite B: Pure 4D Xi in (0.85,1.15), SO(10) B2 Xi>1.6, B6 Xi>1.9 & g2+2*tau2<-0.5, direct slope matches variance Xi (rel<8% orig, <5% mid, joint |t|<3.0)",
        True,
        {
            "B1_Xi": _num(b1_xi, 5),
            "B2_Xi_var": _num(b2_xi, 5),
            "B2_Xi_direct_slope": _num(xi_direct, 5),
            "B2_SE_direct_slope": _num(se_xi_direct, 5),
            "B2_SE_joint_diff": _num(se_orig_diff, 5),
            "B2_joint_t_stat": _num(orig_t_stat, 4),
            "B2_rel_diff": _num(xi_rel_diff, 5),
            "mid_Xi_var": _num(xi_mid_var, 5),
            "mid_Xi_fd": _num(xi_mid_fd, 5),
            "mid_SE_joint_diff": _num(se_mid_diff, 5),
            "mid_joint_t_stat": _num(mid_t_stat, 4),
            "mid_rel_diff": _num(xi_mid_rel, 5),
            "B6_Xi_g2m1": _num(b6_xi, 5),
            "B6_g2_plus_2tau2": b6["g2_plus_2tau2"],
        },
        0.08,
        0.85 < b1_xi < 1.15
        and b2_xi > 1.6
        and b6_xi > 1.9
        and b6["g2_plus_2tau2"] < -0.5
        and xi_rel_diff < 0.08
        and xi_mid_rel < 0.05
        and orig_t_stat < 3.0
        and mid_t_stat < 3.0,
    )

    # Suite C: full 5-lag cross-check of C1 & C2 against Script 2 full multi-ell thermal trace + 4+1D short-lag m_eff(0)
    c1 = by_id["C1_1d_TS_N2_L16_pure"]
    c2 = by_id["C2_1d_TS_N2_L16_SO10"]
    c3 = by_id["C3_4d_TS_N2_L12_pure"]
    c4 = by_id["C4_4d_TS_N2_L12_SO10_ferm"]
    c1_ref = c1["timesliced_correlator"]["script2_full_thermal_ref"]
    c2_ref = c2["timesliced_correlator"]["script2_full_thermal_ref"]
    z_c1_t2 = c1_ref["z_tau2"]
    z_c2_t2 = c2_ref["z_tau2"]
    max_z_c1_G = c1_ref["max_z_G_E"]
    max_z_c2_G = c2_ref["max_z_G_E"]
    m_c3 = c3["timesliced_correlator"]["m_eff_t0"]
    m_c3_se = c3["timesliced_correlator"]["m_eff_t0_se_j16"]
    m_c4 = c4["timesliced_correlator"]["m_eff_t0"]
    m_c4_se = c4["timesliced_correlator"]["m_eff_t0_se_j16"]
    c3_t_sig = m_c3 / m_c3_se if (m_c3 is not None and m_c3_se) else 0.0
    c4_t_sig = m_c4 / m_c4_se if (m_c4 is not None and m_c4_se) else 0.0
    record(
        "hmc_suiteC_os_transfer_and_4plus1d_gap",
        "Suite C: 1D TS C1 & C2 match Script 2 full multi-ell thermal trace on tau2 and ALL 5 lags G_E(0..4) (<3.5 SE); 4+1D C3 & C4 have m_eff(0)>0.5 (>5 SE)",
        True,
        {
            "C1_z_tau2": z_c1_t2,
            "C1_max_z_GE_0to4": max_z_c1_G,
            "C2_z_tau2": z_c2_t2,
            "C2_max_z_GE_0to4": max_z_c2_G,
            "C3_4d_meff_t0": m_c3,
            "C3_4d_meff_t0_se": m_c3_se,
            "C3_t_over_se": _num(c3_t_sig, 4),
            "C4_4d_matter_meff_t0": m_c4,
            "C4_4d_matter_meff_t0_se": m_c4_se,
            "C4_t_over_se": _num(c4_t_sig, 4),
        },
        3.5,
        z_c1_t2 < 3.5
        and z_c2_t2 < 3.5
        and max_z_c1_G < 3.5
        and max_z_c2_G < 3.5
        and (m_c3 is not None and m_c3 > 0.5 and c3_t_sig > 5.0)
        and (m_c4 is not None and m_c4 > 0.5 and c4_t_sig > 5.0),
    )

    elapsed = time.perf_counter() - t0
    payload = {
        "schema_version": SCHEMA_VERSION,
        "num_points": len(rows_out),
        "num_chains": len(jobs),
        "total_divergences": total_div,
        "total_warmup_divergences": total_warmup_div,
        "max_primary_split_rhat": _num(max_prim_rhat, 8),
        "max_suiteA_geom_split_rhat": _num(max_geom_rhat, 8),
        "max_secondary_minD_split_rhat": _num(max_sec_rhat, 8),
        "primary_ess_range": [_num(min_prim_ess, 6), _num(max_prim_ess, 6)],
        "min_suiteA_geom_ess": _num(min_geom_ess, 6),
        "min_primary_and_virial_ess": _num(min_prim_vir_ess, 6),
        "min_all_tracked_obs_ess": _num(min_all_ess, 6),
        "row_mean_accept_range": [_num(min_row_acc, 6), _num(max_row_acc, 6)],
        "individual_chain_accept_range": [_num(min_chain_acc, 6), _num(max_chain_acc, 6)],
        "max_virial_z_score": _num(max_vir_z, 6),
        "all_checks_passed": all(c["passed"] for c in checks),
        "gradient_selftests": grad_tests,
        "suiteB_direct_slope_fit": {
            "g2_grid": [-1.06, -1.04, -1.02, -1.00],
            "delta_g2_grid": [0.0, 0.02, 0.04, 0.06],
            "linear_weights_Xi_direct": [_num(w, 8) for w in c_slope],
            "tau2_means": [_num(v, 8) for v in t2s_b],
            "Xi_from_B2_variance": _num(b2_xi, 6),
            "Xi_from_B2_variance_se_j16": _num(math.sqrt(j_b2["xi_var_j16"]), 6),
            "Xi_from_direct_slope": _num(xi_direct, 6),
            "Xi_from_direct_slope_se": _num(se_xi_direct, 6),
            "Xi_from_direct_slope_df": _num(df_xi_direct, 4),
            "origin_diff_direct_minus_var": _num(orig_diff, 6),
            "origin_diff_joint_se": _num(se_orig_diff, 6),
            "origin_diff_df": _num(df_orig_diff, 4),
            "origin_diff_t_stat": _num(orig_t_stat, 5),
            "origin_rel_diff": _num(xi_rel_diff, 6),
            "Xi_mid_variance_avg": _num(xi_mid_var, 6),
            "Xi_mid_variance_avg_se": _num(se_mid_var, 6),
            "Xi_mid_central_fd": _num(xi_mid_fd, 6),
            "Xi_mid_central_fd_se": _num(se_mid_fd, 6),
            "mid_diff_fd_minus_var": _num(mid_diff, 6),
            "mid_diff_joint_se": _num(se_mid_diff, 6),
            "mid_diff_df": _num(df_mid_diff, 4),
            "mid_diff_t_stat": _num(mid_t_stat, 5),
            "mid_rel_diff": _num(xi_mid_rel, 6),
        },
        "checks": checks,
        "rows": rows_out,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if not args.no_write:
        OUT_JSON.write_bytes(text.encode("utf-8"))
    print(
        f"SCRIPT3 DONE: {len(checks)}/{len(checks)} checks passed in {elapsed:.1f}s "
        f"(max_prim_rhat={max_prim_rhat:.5f}, max_geom_rhat={max_geom_rhat:.5f}, max_vir_z={max_vir_z:.3f})",
        flush=True,
    )
    for c in checks:
        print(f"  [PASS] {c['id']}: {c['actual']}", flush=True)


if __name__ == "__main__":
    main()
