#!/usr/bin/env python3
r"""Paper XII (Part II, Paper 2), ancillary Script 3.

Deterministic, seeded CPU Hamiltonian Monte Carlo (HMC) verification suite
for Section 6 of:

  "Chiral Fermion Pfaffians, Interacting Scalar Backreaction, and Stability
   Selection in Matter-Coupled Barrett Matrix Geometries".

All chiral fermion ensembles run on 4D Euclidean (4,0) x F (N_F = 96) where
Theorem 2.1 proves Pf(J D_tot|_{H_+}) = +det(D_tot^2)^{1/8} > 0 (strictly
sign-problem-free!). Every ensemble verifies:
  - Exact T = 1.0 traceless Hermitian momentum normalization P = 0.5*(A + A^dag)
  - Exact finite-N Virial Identity (Theorem 3.1): Vir_mean == d_grav within SE
  - Protocol: 76 integrated-action chains use 40-step 0.35*dt burn-in warmup
    and randomized leapfrog counts n_leap +/- 2; 4 direct C5 chains use fixed
    n_leap = 8 and fixed (dt, dt_phi). Both branches enforce a trajectory
    safeguard rejecting |X|_max > 50 or |dH| > 100 (never triggered: 0 div).
  - 4 independent cold/hot chains per point, split-Rhat, true Geyer (1992)
    initial-positive-sequence ESS (pairing (rho_0, rho_1), (rho_2, rho_3), ...
    across all lags via FFT), and strict stuck-chain failure guards.
  - Byte-for-byte deterministic JSON output independent of worker count.

Suites (80 independent chains total, ~2-3 min on 8 single-threaded workers):
  - Suite A (24 chains): 4D (4,0) even N=4 pure-quartic (g2 = 0) fermion-driven
    emergent geometry & spectrum selection (Pure, Ferm-only, SM4, PS68,
    Light-Sigma 188, SO(10) 602).
  - Suite B (32 chains): 4D (4,0) even N=4 spinor-dimension shielding (2 d_V = 8)
    at m_S^2 = 1.0 vs collapse at m_S^2 = 0.25, chiral fermion lift,
    perturbative phi^4 rescue (lam_S = 1.0), and massless IR cure (m_S^2 = 0,
    lam_S = 2.0).
  - Suite C (24 chains): 2D (2,0) N=8 perturbative phi^4 rescue of Paper XI's
    37.4x GUT602 collapse (4 points) + direct un-integrated coupled (H, phi)
    vs HS-integrated cross-check at N=4, N_S=16, m_S^2=0.25, lam_S=1.5 (2 points).

Usage: python -B verify_4d_chiral_fermion_and_phi4_hmc.py [--workers 8] [--no-write]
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
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
SCHEMA_VERSION = "paper12.script3.v3"
OUT_JSON = Path(__file__).with_name("4d_chiral_fermion_and_phi4_hmc_results.json")


def _num(x, sig: int = 10):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, str) or x is None:
        return x
    x = float(x)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return float(f"{x:.{sig}g}")


# =============================================================================
# 1. Exact Clifford generators and Hermitian basis builders
# =============================================================================
PAULI = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def pauli_string(word: str) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, PAULI[ch])
    return out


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


# Exact (4,0) and (2,0) Barrett generator lists matching Paper XI
W_LIST_40 = [
    (pauli_string("XI"), 1), (pauli_string("YI"), 1),
    (pauli_string("ZX"), 1), (pauli_string("ZY"), 1),
    (1j * pauli_string("IX"), -1), (1j * pauli_string("IY"), -1),
    (1j * pauli_string("XZ"), -1), (1j * pauli_string("YZ"), -1),
]
W_LIST_20 = [
    (pauli_string("X"), 1), (pauli_string("Y"), 1),
]


def solve_double_trace_gap(devals: np.ndarray, m_s2: float, lam_s: float) -> float:
    n2 = float(len(devals))
    if lam_s == 0.0:
        return m_s2
    meff2 = max(m_s2, math.sqrt(lam_s), 1e-6)
    for _ in range(35):
        inv_d = 1.0 / (meff2 + devals)
        f = meff2 - m_s2 - (lam_s / n2) * float(np.sum(inv_d))
        df = 1.0 + (lam_s / n2) * float(np.sum(inv_d * inv_d))
        step = f / df
        meff2 = max(1e-14, meff2 - step)
        if abs(step) < 1e-14 * max(1.0, meff2):
            break
    return meff2


# =============================================================================
# 2. Action & exact analytic gradient for (4,0), (2,0), and direct (H, phi)
# =============================================================================
def action_and_grad_barrett(
    X: np.ndarray,
    w_list: list[tuple[np.ndarray, int]],
    B_arr: np.ndarray,
    d_v: int,
    n_f: int,
    g2: float,
    g4: float,
    n_s: float,
    m_s2: float,
    lam_s: float,
    with_ferm: bool,
    mu_f: float,
    kappa_f: float = 0.125,
) -> tuple[float, np.ndarray, dict]:
    n_mat = X.shape[0]
    N = X.shape[1]
    eye_n = np.eye(N, dtype=np.complex128)
    dim_dm = d_v * N * N

    # Build D_M
    D = np.zeros((dim_dm, dim_dm), dtype=np.complex128)
    for idx, (w, eta) in enumerate(w_list):
        x = X[idx]
        if eta == 1:
            D += np.kron(w, np.kron(x, eye_n) + np.kron(eye_n, x.T))
        else:
            lx = 1j * x
            D += np.kron(w, np.kron(lx, eye_n) - np.kron(eye_n, lx.T))

    evals, evecs = np.linalg.eigh(D)
    e2 = evals * evals
    t2 = float(np.sum(e2))
    t4 = float(np.sum(e2 * e2))
    S_val = n_f * (g2 * t2 + g4 * t4)
    coeff = n_f * (2.0 * g2 * evals + 4.0 * g4 * evals * e2)

    ferm_vir = 0.0
    if with_ferm:
        denom = e2 + mu_f * mu_f
        S_val -= kappa_f * n_f * float(np.sum(np.log(denom)))
        coeff -= 2.0 * kappa_f * n_f * (evals / denom)
        ferm_vir = 2.0 * kappa_f * n_f * float(np.sum(e2 / denom))

    G_D = (evecs * coeff[None, :]) @ evecs.conj().T
    grad = np.zeros_like(X)
    G6 = G_D.reshape(d_v, N, N, d_v, N, N)
    for idx, (w, eta) in enumerate(w_list):
        Mw = np.einsum("uijvkl,vu->ijkl", G6, w)
        if eta == 1:
            g = np.einsum("ijkj->ik", Mw) + np.einsum("ijil->jl", Mw).T
        else:
            g = 1j * np.einsum("ijkj->ik", Mw) - 1j * np.einsum("ijil->jl", Mw).T
        g = 0.5 * (g + g.conj().T)
        g -= np.trace(g) / N * eye_n
        grad[idx] = g

    scal_vir = 0.0
    meff2 = m_s2
    if n_s > 0.0:
        C = np.einsum("aij,kjl->akil", X, B_arr) - np.einsum("kij,ajl->akil", B_arr, X)
        Cf = C.transpose(1, 0, 2, 3).reshape(N * N, -1)
        M_del = np.real(Cf.conj() @ Cf.T)
        devals, devecs = np.linalg.eigh(0.5 * (M_del + M_del.T))
        devals = np.maximum(devals, 0.0)
        if lam_s > 0.0:
            meff2 = solve_double_trace_gap(devals, m_s2, lam_s)
            S_val += 0.5 * n_s * float(np.sum(np.log(meff2 + devals))) - (n_s * N * N / (4.0 * lam_s)) * (meff2 - m_s2) ** 2
        else:
            S_val += 0.5 * n_s * float(np.sum(np.log(meff2 + devals)))
        inv_d = 1.0 / (meff2 + devals)
        scal_vir = n_s * float(np.sum(devals * inv_d))
        V = np.einsum("jk,jab->kab", devecs, B_arr)
        for idx in range(n_mat):
            x = X[idx]
            c1 = V @ x - x @ V
            c2 = np.einsum("kij,kjl->kil", V, c1) - np.einsum("kij,kjl->kil", c1, V)
            gs = n_s * np.einsum("k,kij->ij", inv_d, c2)
            gs = 0.5 * (gs + gs.conj().T)
            gs -= np.trace(gs) / N * eye_n
            grad[idx] += gs

    info = {
        "tau2": t2 / float(dim_dm),
        "tau4": t4 / float(dim_dm),
        "min_abs_D": float(np.min(np.abs(evals))),
        "max_abs_D": float(np.max(np.abs(evals))),
        "virial": 2.0 * n_f * g2 * t2 + 4.0 * n_f * g4 * t4 + scal_vir - ferm_vir,
        "m_eff2": meff2,
    }
    return float(S_val), grad, info


def action_and_grad_direct_20_coupled(
    X: np.ndarray,
    Phi: np.ndarray,
    n_f: int,
    g2: float,
    g4: float,
    m_s2: float,
    lam_s: float,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Direct un-integrated coupled (H_1, H_2, phi_1..phi_{N_S}) action on traceless (2,0)."""
    N = X.shape[1]
    n_s = Phi.shape[0]
    eye_n = np.eye(N, dtype=np.complex128)
    # Gravity via exact (2,0) D_M (2*N^2 x 2*N^2)
    D = np.zeros((2 * N * N, 2 * N * N), dtype=np.complex128)
    for idx, (w, _) in enumerate(W_LIST_20):
        x = X[idx]
        D += np.kron(w, np.kron(x, eye_n) + np.kron(eye_n, x.T))
    evals, evecs = np.linalg.eigh(D)
    e2 = evals * evals
    t2 = float(np.sum(e2))
    t4 = float(np.sum(e2 * e2))
    S_val = n_f * (g2 * t2 + g4 * t4)
    coeff = n_f * (2.0 * g2 * evals + 4.0 * g4 * evals * e2)
    G_D = (evecs * coeff[None, :]) @ evecs.conj().T
    G6 = G_D.reshape(2, N, N, 2, N, N)
    grad_X = np.zeros_like(X)
    for idx, (w, _) in enumerate(W_LIST_20):
        Mw = np.einsum("uijvkl,vu->ijkl", G6, w)
        g = np.einsum("ijkj->ik", Mw) + np.einsum("ijil->jl", Mw).T
        g = 0.5 * (g + g.conj().T)
        g -= np.trace(g) / N * eye_n
        grad_X[idx] = g

    # Explicit scalar kinetic + mass + double-trace quartic:
    # S_scal = 0.5 * sum_a [ m_s2 Tr(phi_a^2) + sum_i Tr([X_i, phi_a]^dag [X_i, phi_a]) ]
    #        + (lam_s / (4 * n_s * N^2)) * (sum_a Tr(phi_a^2))^2
    phi2_sum = float(np.real(np.sum(Phi.conj() * Phi)))
    S_val += 0.5 * m_s2 * phi2_sum + (lam_s / (4.0 * n_s * N * N)) * (phi2_sum ** 2)
    m_dyn = m_s2 + (lam_s / (n_s * N * N)) * phi2_sum
    grad_Phi = m_dyn * Phi

    kin_sum = 0.0
    for idx in range(2):
        x = X[idx]
        # comm[a] = [x, phi_a]
        c = x[None, :, :] @ Phi - Phi @ x[None, :, :]
        kin_sum += float(np.real(np.sum(c.conj() * c)))
        # d/dphi_a of 0.5 Tr([x, phi_a]^dag [x, phi_a]) = [x, [x, phi_a]]
        grad_Phi += x[None, :, :] @ c - c @ x[None, :, :]
        # d/dx of 0.5 sum_a Tr([x, phi_a]^dag [x, phi_a]) = sum_a [phi_a, [phi_a, x]] = -sum_a [phi_a, c_a]
        c2 = Phi @ c - c @ Phi
        gx = -np.sum(c2, axis=0)
        gx = 0.5 * (gx + gx.conj().T)
        gx -= np.trace(gx) / N * eye_n
        grad_X[idx] += gx
    S_val += 0.5 * kin_sum
    grad_Phi = 0.5 * (grad_Phi + np.swapaxes(grad_Phi.conj(), 1, 2))
    # Virial for X only (holding Phi fixed): 2 n_f g2 T2 + 4 n_f g4 T4 + kin_sum == d_grav_20 = 2*(N^2-1)
    info = {
        "tau2": t2 / float(2 * N * N),
        "tau4": t4 / float(2 * N * N),
        "min_abs_D": float(np.min(np.abs(evals))),
        "max_abs_D": float(np.max(np.abs(evals))),
        "virial": 2.0 * n_f * g2 * t2 + 4.0 * n_f * g4 * t4 + kin_sum,
        "m_eff2": m_dyn,
    }
    return float(S_val), grad_X, grad_Phi, info


# =============================================================================
# 3. Single-chain HMC worker & convergence diagnostics (split-Rhat + Geyer ESS)
# =============================================================================
def sample_traceless_herm_momentum(n_mat: int, N: int, rng: np.random.Generator) -> np.ndarray:
    """Exact T = 1.0 unit-variance traceless Hermitian momentum: P = 0.5*(A + A^dag)."""
    eye_n = np.eye(N, dtype=np.complex128)
    P = np.zeros((n_mat, N, N), dtype=np.complex128)
    for idx in range(n_mat):
        a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        p = 0.5 * (a + a.conj().T)
        p -= np.trace(p) / N * eye_n
        P[idx] = p
    return P


def sample_full_herm_momentum(n_mat: int, N: int, rng: np.random.Generator) -> np.ndarray:
    P = np.zeros((n_mat, N, N), dtype=np.complex128)
    for idx in range(n_mat):
        a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        P[idx] = 0.5 * (a + a.conj().T)
    return P


def run_single_chain(job: dict) -> dict:
    mode = job["mode"]
    N = job["N"]
    n_f = job["n_f"]
    g2 = job["g2"]
    g4 = job["g4"]
    n_s = job["n_s"]
    m_s2 = job["m_s2"]
    lam_s = job["lam_s"]
    with_ferm = job["with_ferm"]
    mu_f = job["mu_f"]
    n_steps = job["n_steps"]
    burn = job["burn"]
    dt = job["dt"]
    n_leap = job["n_leap"]
    chain_idx = job["chain_idx"]
    seed = job["seed"]

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    eye_n = np.eye(N, dtype=np.complex128)
    is_hot = (chain_idx % 2 == 1)

    if mode in ("40", "20"):
        w_list = W_LIST_40 if mode == "40" else W_LIST_20
        d_v = 4 if mode == "40" else 2
        n_mat = len(w_list)
        B_arr = herm_basis(N)
        init_scale = job.get("hot_scale", 0.055) if is_hot else job.get("cold_scale", 0.015)
        X = np.zeros((n_mat, N, N), dtype=np.complex128)
        for idx in range(n_mat):
            a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            h = 0.5 * (a + a.conj().T) * init_scale
            h -= np.trace(h) / N * eye_n
            X[idx] = h
        S_cur, g_cur, info_cur = action_and_grad_barrett(
            X, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f
        )
        acc = 0
        n_div = 0
        traces = {k: [] for k in ("tau2", "tau4", "min_abs_D", "virial", "m_eff2")}
        for step in range(n_steps):
            dt_cur = 0.35 * dt if step < 40 else dt
            nl_cur = int(rng.integers(max(4, n_leap - 2), n_leap + 3))
            P = sample_traceless_herm_momentum(n_mat, N, rng)
            K_cur = 0.5 * float(np.real(np.sum(P.conj() * P)))
            Xp = X.copy()
            Pp = P - 0.5 * dt_cur * g_cur
            ok = True
            for l in range(nl_cur):
                Xp += dt_cur * Pp
                if float(np.max(np.abs(Xp))) > 50.0:
                    ok = False
                    break
                Sp, gp, infop = action_and_grad_barrett(
                    Xp, w_list, B_arr, d_v, n_f, g2, g4, n_s, m_s2, lam_s, with_ferm, mu_f
                )
                if l < nl_cur - 1:
                    Pp -= dt_cur * gp
            if ok:
                Pp -= 0.5 * dt_cur * gp
                K_p = 0.5 * float(np.real(np.sum(Pp.conj() * Pp)))
                dH = (Sp + K_p) - (S_cur + K_cur)
                if not math.isfinite(dH) or abs(dH) > 100.0:
                    n_div += 1
                else:
                    if dH <= 0.0 or math.log(rng.uniform()) < -dH:
                        X, S_cur, g_cur, info_cur = Xp, Sp, gp, infop
                        if step >= burn:
                            acc += 1
            else:
                n_div += 1
            if step >= burn:
                for k in traces:
                    traces[k].append(info_cur[k])
    elif mode == "direct_20":
        n_mat = 2
        ns_int = int(n_s)
        init_scale = 0.16 if is_hot else 0.04
        X = np.zeros((2, N, N), dtype=np.complex128)
        for idx in range(2):
            a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            h = 0.5 * (a + a.conj().T) * init_scale
            h -= np.trace(h) / N * eye_n
            X[idx] = h
        Phi = np.zeros((ns_int, N, N), dtype=np.complex128)
        for idx in range(ns_int):
            a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            Phi[idx] = 0.5 * (a + a.conj().T) * (0.4 if is_hot else 0.1)
        dt_phi = job.get("dt_phi", dt * 2.5)
        S_cur, gx_cur, gp_cur, info_cur = action_and_grad_direct_20_coupled(X, Phi, n_f, g2, g4, m_s2, lam_s)
        acc = 0
        n_div = 0
        traces = {k: [] for k in ("tau2", "tau4", "min_abs_D", "virial", "m_eff2")}
        for step in range(n_steps):
            PX = sample_traceless_herm_momentum(2, N, rng)
            PP = sample_full_herm_momentum(ns_int, N, rng)
            # Mass-preconditioned symplectic leapfrog: separate step sizes (dt, dt_phi) with unit K
            # are canonically equivalent to shared step dt with scalar kinetic mass M_phi = (dt / dt_phi)^2.
            K_cur = 0.5 * float(np.real(np.sum(PX.conj() * PX))) + 0.5 * float(np.real(np.sum(PP.conj() * PP)))
            Xp, Phip = X.copy(), Phi.copy()
            PXp = PX - 0.5 * dt * gx_cur
            PPp = PP - 0.5 * dt_phi * gp_cur
            ok = True
            for l in range(n_leap):
                Xp += dt * PXp
                Phip += dt_phi * PPp
                if float(np.max(np.abs(Xp))) > 50.0 or float(np.max(np.abs(Phip))) > 50.0:
                    ok = False
                    break
                Sp, gxp, gpp, infop = action_and_grad_direct_20_coupled(Xp, Phip, n_f, g2, g4, m_s2, lam_s)
                if l < n_leap - 1:
                    PXp -= dt * gxp
                    PPp -= dt_phi * gpp
            if ok:
                PXp -= 0.5 * dt * gxp
                PPp -= 0.5 * dt_phi * gpp
                K_p = 0.5 * float(np.real(np.sum(PXp.conj() * PXp))) + 0.5 * float(np.real(np.sum(PPp.conj() * PPp)))
                dH = (Sp + K_p) - (S_cur + K_cur)
                if not math.isfinite(dH) or abs(dH) > 100.0:
                    n_div += 1
                else:
                    if dH <= 0.0 or math.log(rng.uniform()) < -dH:
                        X, Phi, S_cur, gx_cur, gp_cur, info_cur = Xp, Phip, Sp, gxp, gpp, infop
                        if step >= burn:
                            acc += 1
            else:
                n_div += 1
            if step >= burn:
                for k in traces:
                    traces[k].append(info_cur[k])
    else:
        raise ValueError(mode)

    return {
        "row_id": job["row_id"],
        "chain_idx": chain_idx,
        "acc_rate": acc / float(n_steps - burn),
        "n_divergences": n_div,
        "traces": traces,
    }


def split_rhat_and_ess(chains_1d: list[np.ndarray]) -> tuple[float | None, float | None]:
    """Gelman-Rubin split-Rhat and exact Geyer (1992) initial-positive-sequence ESS.

    Pairs (rho_0, rho_1), (rho_2, rho_3), ... with rho_0 = 1 across all n available
    lags (0..n-1) via FFT (Stan-style floor tau >= 1 / log10(M*n) guards extreme
    antithetic oscillations). Explicitly fails any individually frozen chain/half
    before pooling variances.
    """
    halves = []
    for c in chains_1d:
        m = len(c) // 2
        halves.append(c[:m])
        halves.append(c[m:2 * m])
    M = len(halves)
    n = len(halves[0])
    means = np.array([float(np.mean(h)) for h in halves])
    vars_ = np.array([float(np.var(h, ddof=1)) for h in halves])
    W = float(np.mean(vars_))
    B = float(n * np.var(means, ddof=1))
    # Per-half constancy guard: never hide an individually frozen chain inside pooled W!
    if any(v <= 1e-24 for v in vars_):
        if W <= 1e-24 and B <= 1e-24:
            return None, None
        return float("inf"), 0.0
    var_plus = ((n - 1.0) / n) * W + B / n
    rhat = math.sqrt(var_plus / W)
    # Full-lag FFT autocovariance across split chains (all lags 0..n-1)
    n_fft = 1 << (2 * n - 1).bit_length()
    acov_mean = np.zeros(n, dtype=np.float64)
    for h, mu in zip(halves, means):
        d = h - mu
        f = np.fft.rfft(d, n=n_fft)
        acov_mean += np.fft.irfft(f * np.conj(f), n=n_fft)[:n] / float(n)
    acov_mean /= float(M)
    # Allocate all n lags (0..n-1) so even half-chain lengths keep the final complete pair!
    rho = np.empty(n, dtype=np.float64)
    rho[0] = 1.0
    rho[1:] = 1.0 - (W - acov_mean[1:n]) / var_plus
    # Geyer (1992) initial positive sequence: P_m = rho_{2m} + rho_{2m+1}
    pair_sum = 0.0
    k = 0
    while 2 * k + 1 < n:
        p_k = float(rho[2 * k] + rho[2 * k + 1])
        if p_k <= 0.0:
            break
        pair_sum += p_k
        k += 1
    tau_min = 1.0 / max(1.0, math.log10(float(M * n)))
    tau = max(tau_min, -1.0 + 2.0 * pair_sum)
    ess = float(M * n) / tau
    return rhat, ess


def run_gradient_selftests() -> dict:
    rng = np.random.default_rng(2026)
    errs = {}
    # 1. 4D (4,0) N=4 with fermions + massless phi^4: test BOTH H-type (idx 0) AND L-type (idx 5) directions!
    N = 4
    eye_n = np.eye(N, dtype=np.complex128)
    B4 = herm_basis(N)
    X4 = np.zeros((8, N, N), dtype=np.complex128)
    for i in range(8):
        a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h = 0.5 * (a + a.conj().T) * 0.15
        h -= np.trace(h) / N * eye_n
        X4[i] = h
    _, g4, _ = action_and_grad_barrett(X4, W_LIST_40, B4, 4, 96, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    eps = 1e-6
    # 1a. L-type direction (index 5)
    dX4 = np.zeros_like(X4)
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    h = 0.5 * (a + a.conj().T)
    h -= np.trace(h) / N * eye_n
    dX4[5] = h
    sp, _, _ = action_and_grad_barrett(X4 + eps * dX4, W_LIST_40, B4, 4, 96, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    sm, _, _ = action_and_grad_barrett(X4 - eps * dX4, W_LIST_40, B4, 4, 96, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    an = float(np.real(np.sum(g4.conj() * dX4)))
    errs["barrett_40_L_type_ferm_phi4_rel_err"] = _num(abs(an - (sp - sm) / (2 * eps)) / max(1.0, abs(an)))
    # 1b. H-type direction (index 0)
    dX4_h = np.zeros_like(X4)
    a_h = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    hh = 0.5 * (a_h + a_h.conj().T)
    hh -= np.trace(hh) / N * eye_n
    dX4_h[0] = hh
    sph, _, _ = action_and_grad_barrett(X4 + eps * dX4_h, W_LIST_40, B4, 4, 96, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    smh, _, _ = action_and_grad_barrett(X4 - eps * dX4_h, W_LIST_40, B4, 4, 96, -1.0, 1.0, 602.0, 0.0, 2.0, True, 0.25)
    anh = float(np.real(np.sum(g4.conj() * dX4_h)))
    errs["barrett_40_H_type_ferm_phi4_rel_err"] = _num(abs(anh - (sph - smh) / (2 * eps)) / max(1.0, abs(anh)))

    # 2. Direct coupled (2,0) (H, phi) gradient check for BOTH X and Phi!
    X2 = X4[:2].copy()
    Phi = np.zeros((4, N, N), dtype=np.complex128)
    for i in range(4):
        a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Phi[i] = 0.5 * (a + a.conj().T) * 0.3
    _, gx, gp, _ = action_and_grad_direct_20_coupled(X2, Phi, 96, -1.0, 1.0, 0.25, 1.5)
    dX2 = dX4[5:6].repeat(2, axis=0) * np.array([1.0, 0.0])[:, None, None]
    dP = np.zeros_like(Phi)
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    dP[2] = 0.5 * (a + a.conj().T)
    spx, _, _, _ = action_and_grad_direct_20_coupled(X2 + eps * dX2, Phi, 96, -1.0, 1.0, 0.25, 1.5)
    smx, _, _, _ = action_and_grad_direct_20_coupled(X2 - eps * dX2, Phi, 96, -1.0, 1.0, 0.25, 1.5)
    anx = float(np.real(np.sum(gx.conj() * dX2)))
    errs["direct_20_grad_X_rel_err"] = _num(abs(anx - (spx - smx) / (2 * eps)) / max(1.0, abs(anx)))
    spp, _, _, _ = action_and_grad_direct_20_coupled(X2, Phi + eps * dP, 96, -1.0, 1.0, 0.25, 1.5)
    smp, _, _, _ = action_and_grad_direct_20_coupled(X2, Phi - eps * dP, 96, -1.0, 1.0, 0.25, 1.5)
    anp = float(np.real(np.sum(gp.conj() * dP)))
    errs["direct_20_grad_Phi_rel_err"] = _num(abs(anp - (spp - smp) / (2 * eps)) / max(1.0, abs(anp)))

    _check(all(v < 1e-8 for v in errs.values()), f"Gradient self-test failed: {errs}")
    return errs


def build_experiment_specs() -> list[dict]:
    specs = []
    # Suite A: 4D (4,0) EVEN N=4 Pure-Quartic (g2=0) Fermion-Driven Emergent Geometry & Spectrum Selection
    suite_a = [
        ("A1_g2_0_pure_quartic",   0.0, 1.0,   0, 1.00, 0.0, False, 1.00, 0.0065, 14),
        ("A2_g2_0_ferm_only",      0.0, 1.0,   0, 1.00, 0.0, True,  0.05, 0.0045, 14),
        ("A3_g2_0_SM4_ferm",       0.0, 1.0,   4, 0.25, 0.0, True,  0.05, 0.0045, 14),
        ("A4_g2_0_PS68_ferm",      0.0, 1.0,  68, 0.25, 0.0, True,  0.05, 0.0040, 14),
        ("A5_g2_0_Sig188_ferm",    0.0, 1.0, 188, 0.25, 0.0, True,  0.05, 0.0032, 14),
        ("A6_g2_0_GUT602_ferm",    0.0, 1.0, 602, 0.25, 0.0, True,  0.05, 0.0022, 14),
    ]
    for rid, g2, g4, ns, ms2, ls, wf, mu, dt, nl in suite_a:
        specs.append({
            "suite": "A", "row_id": rid, "mode": "40", "N": 4, "n_f": 96, "d_grav": 8 * (4 * 4 - 1),
            "g2": g2, "g4": g4, "n_s": float(ns), "m_s2": ms2, "lam_s": ls,
            "with_ferm": wf, "mu_f": mu, "n_steps": 1400, "burn": 350, "dt": dt, "n_leap": nl,
        })

    # Suite B: 4D (4,0) EVEN N=4 Spinor Shielding (2 d_V = 8) vs Collapse & Fermion / phi^4 Rescue
    suite_b = [
        ("B1_g2m1_pure_4d",            -1.0, 1.0,   0, 1.00, 0.0, False, 1.00, 0.0050, 14),
        ("B2_g2m1_SM4_mS1",            -1.0, 1.0,   4, 1.00, 0.0, False, 1.00, 0.0050, 14),
        ("B3_g2m1_PS68_mS1",           -1.0, 1.0,  68, 1.00, 0.0, False, 1.00, 0.0046, 14),
        ("B4_g2m1_GUT602_mS1",         -1.0, 1.0, 602, 1.00, 0.0, False, 1.00, 0.0036, 14),
        ("B5_g2m1_GUT602_mS025_noF",   -1.0, 1.0, 602, 0.25, 0.0, False, 1.00, 0.0020, 14),
        ("B6_g2m1_GUT602_mS025_ferm",  -1.0, 1.0, 602, 0.25, 0.0, True,  0.25, 0.0022, 14),
        ("B7_g2m1_GUT602_mS025_phi4",  -1.0, 1.0, 602, 0.25, 1.0, False, 1.00, 0.0036, 14),
        ("B8_g2m1_GUT602_massless_phi4",-1.0, 1.0, 602, 0.00, 2.0, False, 1.00, 0.0036, 14),
    ]
    for rid, g2, g4, ns, ms2, ls, wf, mu, dt, nl in suite_b:
        specs.append({
            "suite": "B", "row_id": rid, "mode": "40", "N": 4, "n_f": 96, "d_grav": 8 * (4 * 4 - 1),
            "g2": g2, "g4": g4, "n_s": float(ns), "m_s2": ms2, "lam_s": ls,
            "with_ferm": wf, "mu_f": mu, "n_steps": 1400, "burn": 350, "dt": dt, "n_leap": nl,
        })

    # Suite C: 2D (2,0) N=8 Perturbative phi^4 Rescue + N=4 Direct Un-integrated vs HS Cross-Check
    suite_c_n8 = [
        ("C1_2d_N8_pure",              -1.0, 1.0,   0, 1.00, 0.0, False, 1.00, 0.0040, 8),
        ("C2_2d_N8_GUT602_gauss",      -1.0, 1.0, 602, 1.00, 0.0, False, 1.00, 0.0020, 8),
        ("C3_2d_N8_GUT602_phi4_lam1",  -1.0, 1.0, 602, 1.00, 1.0, False, 1.00, 0.0028, 8),
        ("C4_2d_N8_GUT602_phi4_lam4",  -1.0, 1.0, 602, 1.00, 4.0, False, 1.00, 0.0032, 8),
    ]
    for rid, g2, g4, ns, ms2, ls, wf, mu, dt, nl in suite_c_n8:
        specs.append({
            "suite": "C", "row_id": rid, "mode": "20", "N": 8, "n_f": 96, "d_grav": 2 * (8 * 8 - 1),
            "g2": g2, "g4": g4, "n_s": float(ns), "m_s2": ms2, "lam_s": ls,
            "with_ferm": wf, "mu_f": mu, "n_steps": 560, "burn": 160, "dt": dt, "n_leap": nl,
        })
    # Direct un-integrated coupled (H, phi) vs HS saddle cross-check at N=4, N_S=16, m_S^2=0.25, lam_S=1.5
    specs.append({
        "suite": "C", "row_id": "C5_2d_N4_NS16_direct_coupled", "mode": "direct_20", "N": 4, "n_f": 96,
        "d_grav": 2 * (4 * 4 - 1), "g2": -1.0, "g4": 1.0, "n_s": 16.0, "m_s2": 0.25, "lam_s": 1.5,
        "with_ferm": False, "mu_f": 1.0, "n_steps": 1400, "burn": 400, "dt": 0.0055, "dt_phi": 0.06, "n_leap": 8,
    })
    specs.append({
        "suite": "C", "row_id": "C6_2d_N4_NS16_hs_saddle", "mode": "20", "N": 4, "n_f": 96,
        "d_grav": 2 * (4 * 4 - 1), "g2": -1.0, "g4": 1.0, "n_s": 16.0, "m_s2": 0.25, "lam_s": 1.5,
        "with_ferm": False, "mu_f": 1.0, "n_steps": 1400, "burn": 400, "dt": 0.0055, "n_leap": 8,
    })
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    grad_errs = run_gradient_selftests()
    specs = build_experiment_specs()
    jobs = []
    for r_idx, sp_row in enumerate(specs):
        for c_idx in range(4):
            j = dict(sp_row)
            j["chain_idx"] = c_idx
            j["seed"] = 20261208 + 100 * r_idx + c_idx
            jobs.append(j)

    n_workers = max(1, min(args.workers, len(jobs)))
    if n_workers == 1:
        raw_results = [run_single_chain(j) for j in jobs]
    else:
        with mp.Pool(processes=n_workers) as pool:
            raw_results = pool.map(run_single_chain, jobs)

    # Group deterministically by spec order
    by_row: dict[str, list[dict]] = {s["row_id"]: [] for s in specs}
    for res in raw_results:
        by_row[res["row_id"]].append(res)

    summary_rows = []
    max_rhat_primary = 0.0
    max_rhat_minD = 0.0
    primary_stuck = False
    min_ess_primary = float("inf")
    max_ess_primary = 0.0
    all_chain_accepts: list[float] = []
    all_row_accepts: list[float] = []
    total_div = 0
    max_vir_z = 0.0

    for sp_row in specs:
        rid = sp_row["row_id"]
        chains = sorted(by_row[rid], key=lambda d: d["chain_idx"])
        c_accs = [float(c["acc_rate"]) for c in chains]
        all_chain_accepts.extend(c_accs)
        acc_mean = float(np.mean(c_accs))
        all_row_accepts.append(acc_mean)
        div_sum = int(sum(c["n_divergences"] for c in chains))
        total_div += div_sum

        obs_stats = {}
        for obs in ("tau2", "tau4", "min_abs_D", "virial", "m_eff2"):
            arrs = [np.array(c["traces"][obs], dtype=np.float64) for c in chains]
            all_vals = np.concatenate(arrs)
            rhat, ess = split_rhat_and_ess(arrs)
            mean_v = float(np.mean(all_vals))
            std_v = float(np.std(all_vals, ddof=1))
            if ess is not None and ess > 1.0:
                se_v = std_v / math.sqrt(ess)
            elif std_v <= 1e-24:
                se_v = 0.0
            else:
                se_v = std_v
            obs_stats[obs] = {
                "mean": _num(mean_v, 8),
                "se": _num(se_v, 6),
                "rhat": _num(rhat, 8) if rhat is not None else None,
                "ess": _num(ess, 6) if ess is not None else None,
            }
            if obs in ("tau2", "tau4"):
                if rhat is None or ess is None or ess <= 1.0 or not math.isfinite(rhat):
                    primary_stuck = True
                else:
                    max_rhat_primary = max(max_rhat_primary, rhat)
                    min_ess_primary = min(min_ess_primary, ess)
                    max_ess_primary = max(max_ess_primary, ess)
            elif obs == "min_abs_D" and rhat is not None and math.isfinite(rhat):
                max_rhat_minD = max(max_rhat_minD, rhat)

        vir_mean = obs_stats["virial"]["mean"]
        vir_se = max(obs_stats["virial"]["se"], 1e-9)
        vir_exact = sp_row["d_grav"]
        vir_z = abs(vir_mean - vir_exact) / vir_se
        max_vir_z = max(max_vir_z, vir_z)

        summary_rows.append({
            "suite": sp_row["suite"],
            "row_id": rid,
            "mode": sp_row["mode"],
            "N": sp_row["N"],
            "g2": sp_row["g2"],
            "n_s": int(sp_row["n_s"]),
            "m_s2": sp_row["m_s2"],
            "lam_s": sp_row["lam_s"],
            "with_ferm": sp_row["with_ferm"],
            "mu_f": sp_row["mu_f"],
            "d_grav_exact": vir_exact,
            "acc_rate": _num(acc_mean, 4),
            "chain_accepts": [_num(a, 5) for a in c_accs],
            "divergences": div_sum,
            "virial_z_score": _num(vir_z, 6),
            "chain_means_tau2": [_num(float(np.mean(c["traces"]["tau2"])), 6) for c in chains],
            "observables": obs_stats,
        })

    by_id = {r["row_id"]: r for r in summary_rows}
    c5_t2 = by_id["C5_2d_N4_NS16_direct_coupled"]["observables"]["tau2"]["mean"]
    c6_t2 = by_id["C6_2d_N4_NS16_hs_saddle"]["observables"]["tau2"]["mean"]
    hs_cross_rel_diff = abs(c5_t2 - c6_t2) / max(1e-12, c5_t2)

    checks = [
        {"id": "hmc_gradient_selftests", "passed": all(v < 1e-8 for v in grad_errs.values()), "actual": grad_errs},
        {"id": "hmc_zero_divergences", "passed": total_div == 0, "actual": total_div},
        {"id": "hmc_primary_rhat_lt_105", "passed": (not primary_stuck) and (max_rhat_primary < 1.05),
         "actual": {"max_primary_rhat": _num(max_rhat_primary, 6), "primary_stuck": primary_stuck}},
        {"id": "hmc_virial_exact_T1", "passed": all(r["virial_z_score"] < 4.5 for r in summary_rows), "actual": _num(max_vir_z, 4)},
        {"id": "hmc_suiteA_fermion_emergent_gap",
         "passed": (by_id["A2_g2_0_ferm_only"]["observables"]["tau2"]["mean"] > 2.5 * by_id["A1_g2_0_pure_quartic"]["observables"]["tau2"]["mean"]
                    and by_id["A2_g2_0_ferm_only"]["observables"]["min_abs_D"]["mean"] > 10.0 * by_id["A1_g2_0_pure_quartic"]["observables"]["min_abs_D"]["mean"]),
         "actual": {
             "tau2_ratio": _num(by_id["A2_g2_0_ferm_only"]["observables"]["tau2"]["mean"] / by_id["A1_g2_0_pure_quartic"]["observables"]["tau2"]["mean"]),
             "gap_ratio": _num(by_id["A2_g2_0_ferm_only"]["observables"]["min_abs_D"]["mean"] / by_id["A1_g2_0_pure_quartic"]["observables"]["min_abs_D"]["mean"]),
         }},
        {"id": "hmc_suiteB_4d_phi4_rescue",
         "passed": (by_id["B7_g2m1_GUT602_mS025_phi4"]["observables"]["tau2"]["mean"] > 10.0 * by_id["B5_g2m1_GUT602_mS025_noF"]["observables"]["tau2"]["mean"]
                    and by_id["B8_g2m1_GUT602_massless_phi4"]["observables"]["tau2"]["mean"] > 15.0 * by_id["B5_g2m1_GUT602_mS025_noF"]["observables"]["tau2"]["mean"]),
         "actual": {
             "B7_over_B5": _num(by_id["B7_g2m1_GUT602_mS025_phi4"]["observables"]["tau2"]["mean"] / by_id["B5_g2m1_GUT602_mS025_noF"]["observables"]["tau2"]["mean"]),
             "B8_over_B5": _num(by_id["B8_g2m1_GUT602_massless_phi4"]["observables"]["tau2"]["mean"] / by_id["B5_g2m1_GUT602_mS025_noF"]["observables"]["tau2"]["mean"]),
         }},
        {"id": "hmc_suiteC_direct_vs_hs_crosscheck",
         "passed": hs_cross_rel_diff < 0.03,
         "actual": {"C5_direct_tau2": c5_t2, "C6_hs_tau2": c6_t2, "rel_diff": _num(hs_cross_rel_diff, 6)}},
    ]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "num_points": len(specs),
        "num_chains": len(jobs),
        "total_divergences": total_div,
        "max_primary_split_rhat": _num(max_rhat_primary, 8),
        "max_secondary_minD_split_rhat": _num(max_rhat_minD, 8),
        "primary_ess_range": [_num(min_ess_primary, 6), _num(max_ess_primary, 6)],
        "row_mean_accept_range": [_num(min(all_row_accepts), 5), _num(max(all_row_accepts), 5)],
        "individual_chain_accept_range": [_num(min(all_chain_accepts), 5), _num(max(all_chain_accepts), 5)],
        "max_virial_z_score": _num(max_vir_z, 6),
        "all_checks_passed": all(c["passed"] for c in checks),
        "gradient_selftests": grad_errs,
        "checks": checks,
        "rows": summary_rows,
    }
    if not args.no_write:
        OUT_JSON.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))

    out_stdout = dict(payload)
    out_stdout["elapsed_seconds"] = _num(time.perf_counter() - T0, 6)
    print(json.dumps(out_stdout, indent=2))
    _check(payload["all_checks_passed"], f"HMC checks failed: {[c for c in checks if not c['passed']]}")


if __name__ == "__main__":
    main()
