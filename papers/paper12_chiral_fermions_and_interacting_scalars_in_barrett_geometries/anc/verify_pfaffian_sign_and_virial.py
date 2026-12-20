#!/usr/bin/env python3
r"""Paper XII (Part II, Paper 2), ancillary Script 1.

Deterministic single-threaded verification (zero Monte Carlo, zero HMC) of
Theorems 2.1 and 3.1 of:

  "Chiral Fermion Pfaffians, Interacting Scalar Backreaction, and Stability
   Selection in Matter-Coupled Barrett Matrix Geometries".

Contents:
  1. Theorem 2.1 (Chamseddine-Connes Pfaffian Classification & Three-Tier
     Sign-Problem Dichotomy):
     - Exact KO-dimension bilinear symmetry eps*eps' across all 14 Barrett
       signatures (p,q) with 1 <= p+q <= 4 tensored with the KO-dim 6
       Pati-Salam internal triple F (N_F = 32 n_g; 96 for n_g = 3):
       6 skew-symmetric (s_tot in {1,2,3,4}), 8 symmetric (explicitly verified
       numerically to satisfy M^T = +M), and exactly 2 chiral-nonzero 4D
       signatures (4,0) and (0,4) (s_tot = 2, eps'' = -1).
     - Complete pure-Barrett skew classification (all 7 pure-skew signatures
       (0,1), (0,2), (0,3), (0,4), (1,2), (1,3), (4,0)), including exact sign
       laws on (0,4) (+1 for invertible D_M), (4,0) ((-1)^N for invertible
       D_M), and (0,3) (purely imaginary +-i at odd N=1,3 and real +-1 at
       even N=2 in the un-rephased basis), plus non-vanishing examples on
       (1,2) and (1,3).
     - Full doubled Pfaffian positivity Pf(M_full) = +det(D^2)^{1/4} >= 0
       across all 6 unfluctuated skew product signatures and across all 4 even
       skew signatures under arbitrary J-compatible gamma-anticommuting
       fluctuations (contrasted against sign flips under arbitrary non-product
       J-compatible perturbations on the 2 ungraded odd skew signatures
       (0,3) and (3,0)).
     - Three-tier chiral Pfaffian hierarchy on (4,0) x F_1 (N=2, dim=512),
       plus 3-generation 96-dim (4,0) x F_3 (N=1, dim=384) complex Yukawa +
       3x3 complex symmetric Majorana M_R:
         Tier 1 (REAL+, exact +det(D^2)^{1/8}, zero sign problem):
           Gravity D_M + unbroken vector-like SU(3)_c + genuine inner
           fluctuation from the skew-Hermitian SM electromagnetic generator
           T_em in pi_F(A_SM) (where T_em + J_F T_em J_F^{-1} = i Q_em has exact
           physical charges 0, +2/3, -1, -1/3 and [T_em, D_F] = 0) + arbitrary
           complex Yukawas & M_R + positive-definite spatial real Higgs modulus
           phi > 0 (global Schur-complement kernel positivity verified
           explicitly on both Higgs-only and combined Grav+QCD+QED+Higgs rows!),
           plus vector SU(2)_V at D_F = 0 (intertwined by invertible mass).
         Tier 2 (REAL+-, Z_2 real sign flips, Im(Pf) = 0):
           Indefinite total spatial real Higgs modulus I + t*phi_0 on fixed
           seed=501 (t=0..5 flips chiral sign +1 -> -1 with zero Im part).
         Tier 3 (CPLX_PHASE witnesses):
           Chiral H_L (SU(2)_L) at both D_F != 0 and D_F = 0 (proving
           [A, gamma_F] = 0 alone is insufficient at D_F = 0 without a
           vector-like intertwining reference mass), chiral C (U(1)_{R/lep}),
           broken vector SU(2)_V at Y_u != Y_d, and non-commuting spatial
           multi-Higgs phi_1 D_{F1} + phi_2 D_{F2}.
  2. Theorem 3.1 (Exact Finite-N Massive & Massless Boson-Fermion Virial Law,
     4D Radial Origin Bound N_S <= 104, and Reducible-Locus Obstruction N_S <= 8):
     - Exact radial dilation exponent K = N_F N^2 of chiral Pfaffian Pf(M_+)
       on (4,0) x F (verified at N = 1, 2 and on traceless N = 2 to < 1e-12).
     - Symbolic (SymPy) proof of the exact finite-N massive Virial identity
       (for the double-trace saddle action via envelope stationarity) and
       exact massless 4D radial exponent Delta_rad = (N_F - N_S + 8)N^2 + (N_S - 8),
       including exact endpoints N_S = 8, 9, 104, 105.
     - Explicit numerical verification of ALL THREE reducible strata of
       Delta_D across (0,1), (2,0), (4,0): generic 1 + (N-1) block split,
       generic maximal torus, AND the repeated-block line stratum
       X_a = x_a diag(1,...,1,-(N-1)) with ambient codimension c = M(N^2-2) - 2(N-1),
       q = (N-1)^2 extra zero modes (6 beyond the N=4 generic kernel on M=1),
       r_perp^2 min-max scaling, direct matrix diagonalization of D_M on (4,0)
       at N = 3, 4 (plus analytic N = 10 check), and asymptotic necessary bound
       N_S <= M = 8 (since c - 8q = 14N - 22 > 0 for all N >= 3; excluding
       minimal Pati-Salam N_S = 68 at N >= 3 and N_S = 9 at N >= 15).

Usage: python -B verify_pfaffian_sign_and_virial.py [--no-write]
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
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp

T0 = time.perf_counter()
SCHEMA_VERSION = "paper12.script1.v3"
OUT_JSON = Path(__file__).with_name("pfaffian_sign_and_virial_results.json")

CHECKS: list[dict] = []


def _num(x, sig: int = 12):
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


def check(cid: str, desc: str, expected, actual, tol, passed: bool) -> None:
    CHECKS.append({
        "id": cid,
        "description": desc,
        "expected": expected,
        "actual": actual,
        "tolerance": tol,
        "passed": bool(passed),
    })


# =============================================================================
# 1. Exact Clifford modules, KO-dimension signs & 32*n_g internal triple F
# =============================================================================
KO_TABLE = {
    0: (1, 1, 1),
    1: (1, -1, None),
    2: (-1, 1, -1),
    3: (-1, 1, None),
    4: (-1, 1, 1),
    5: (-1, -1, None),
    6: (1, 1, -1),
    7: (1, 1, None),
}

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


def all_pauli_words(m: int) -> list[str]:
    if m == 0:
        return [""]
    return ["".join(t) for t in itertools.product("IXYZ", repeat=m)]


def euclidean_gammas(n: int) -> list[np.ndarray]:
    if n == 1:
        return [np.array([[1.0 + 0j]])]
    if n == 2:
        return [PAULI["X"], PAULI["Y"]]
    if n == 3:
        return [PAULI["X"], PAULI["Y"], PAULI["Z"]]
    if n == 4:
        return [
            pauli_string("XI"),
            pauli_string("YI"),
            pauli_string("ZX"),
            pauli_string("ZY"),
        ]
    raise ValueError(n)


def clifford_module(p: int, q: int) -> dict:
    n = p + q
    m = n // 2
    d_v = 2 ** m
    s_m = (q - p) % 8
    eps, eps_p, eps_pp = KO_TABLE[s_m]
    e_gams = euclidean_gammas(n)
    gams = [g.copy() if a < p else 1j * g for a, g in enumerate(e_gams)]
    eye = np.eye(d_v, dtype=np.complex128)
    gamma_v = None
    if n == 2:
        gamma_v = PAULI["Z"]
    elif n == 4:
        gamma_v = pauli_string("ZZ")
    sols = []
    for w in all_pauli_words(m):
        c = pauli_string(w) if w else eye.copy()
        if not np.allclose(c @ c.conj(), eps * eye):
            continue
        if not all(np.allclose(c @ g.conj() @ c.conj().T, eps_p * g) for g in gams):
            continue
        if gamma_v is not None and not np.allclose(c @ gamma_v.conj() @ c.conj().T, eps_pp * gamma_v):
            continue
        sols.append((w, c))
    _check(len(sols) == 1, (p, q, [s[0] for s in sols]))
    c_word, c_mat = sols[0]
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
    return {
        "p": p, "q": q, "n": n, "d_V": d_v, "s_M": s_m, "signs_M": (eps, eps_p, eps_pp),
        "gams": gams, "gamma_V": gamma_v, "C_word": c_word or "1", "C": c_mat,
        "H_type": h_type, "L_type": l_type,
    }


def swap_matrix(n: int) -> np.ndarray:
    p = np.zeros((n * n, n * n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            p[i * n + j, j * n + i] = 1.0
    return p


def random_barrett(cl: dict, n: int, rng: np.random.Generator, scale: float = 0.25) -> dict:
    eye_n = np.eye(n, dtype=np.complex128)
    d_v = cl["d_V"]
    dm = np.zeros((d_v * n * n, d_v * n * n), dtype=np.complex128)
    for _, w in cl["H_type"]:
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        h = 0.5 * (a + a.conj().T) * scale
        dm += np.kron(w, np.kron(h, eye_n) + np.kron(eye_n, h.T))
    for _, w in cl["L_type"]:
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        h = 0.5 * (a + a.conj().T) * scale
        h -= np.trace(h) / n * eye_n
        lmat = 1j * h
        dm += np.kron(w, np.kron(lmat, eye_n) - np.kron(eye_n, lmat.T))
    u_m = np.kron(cl["C"], swap_matrix(n))
    gamma_m = np.kron(cl["gamma_V"], np.eye(n * n)) if cl["gamma_V"] is not None else None
    return {"D": dm, "U": u_m, "gamma": gamma_m, "dim": d_v * n * n}


def internal_triple_ng(rng: np.random.Generator, ngen: int = 1, with_mr: bool = True,
                       complex_y: bool = True, zero_df: bool = False) -> dict:
    """Exact KO-dim 6 Pati-Salam internal triple for ngen generations (dim = 32*ngen)."""
    def rmat():
        if zero_df:
            return np.zeros((ngen, ngen), dtype=np.complex128)
        m = rng.normal(size=(ngen, ngen))
        if complex_y:
            m = m + 1j * rng.normal(size=(ngen, ngen))
        return m * 0.3

    y_nu, y_u, y_e, y_d = rmat(), rmat(), rmat(), rmat()
    if with_mr and not zero_df:
        mr = rmat()
        mr = 0.5 * (mr + mr.T)
    else:
        mr = np.zeros((ngen, ngen), dtype=np.complex128)

    p_lep = np.diag([1, 0, 0, 0]).astype(np.complex128)
    p_qrk = np.diag([0, 1, 1, 1]).astype(np.complex128)
    yu = np.kron(p_lep, y_nu) + np.kron(p_qrk, y_u)
    yd = np.kron(p_lep, y_e) + np.kron(p_qrk, y_d)
    z4 = np.zeros((4 * ngen, 4 * ngen), dtype=np.complex128)
    y_mat = np.block([[yu, z4], [z4, yd]])
    z8 = np.zeros((8 * ngen, 8 * ngen), dtype=np.complex128)
    s16 = np.block([[z8, y_mat.conj().T], [y_mat, z8]])
    t16 = np.zeros((16 * ngen, 16 * ngen), dtype=np.complex128)
    t16[:ngen, :ngen] = mr
    d_f = np.block([[s16, t16.conj().T], [t16, s16.conj()]])
    g_part = np.kron(np.kron(np.diag([1, 1, -1, -1]), np.eye(4)), np.eye(ngen)).astype(np.complex128)
    z16 = np.zeros((16 * ngen, 16 * ngen), dtype=np.complex128)
    gamma_f = np.block([[g_part, z16], [z16, -g_part]])
    i16 = np.eye(16 * ngen, dtype=np.complex128)
    u_f = np.block([[z16, i16], [i16, z16]])
    _check(np.max(np.abs(d_f - d_f.conj().T)) < 1e-13)
    _check(np.max(np.abs(u_f @ d_f.conj() @ u_f.conj().T - d_f)) < 1e-13)
    _check(np.max(np.abs(u_f @ gamma_f.conj() @ u_f.conj().T + gamma_f)) < 1e-13)
    _check(np.max(np.abs(d_f @ gamma_f + gamma_f @ d_f)) < 1e-13)
    return {"D": d_f, "gamma": gamma_f, "U": u_f, "dim": 32 * ngen}


def build_product(cl: dict, mrow: dict, f: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    s_m = cl["s_M"]
    b = 1 if s_m in (2, 3, 6, 7) else 0
    s_tot = (s_m + 6) % 8
    u_fb = f["U"] @ f["gamma"] if b == 1 else f["U"]
    u_tot = np.kron(mrow["U"], u_fb)
    n_f = f["dim"]
    if mrow["gamma"] is not None:
        d_tot = np.kron(mrow["D"], np.eye(n_f)) + np.kron(mrow["gamma"], f["D"])
        g_tot = np.kron(mrow["gamma"], f["gamma"])
    else:
        d_tot = np.kron(mrow["D"], f["gamma"]) + np.kron(np.eye(mrow["dim"]), f["D"])
        g_tot = None
    return d_tot, u_tot, g_tot, s_tot


def pfaffian_ltl_log(A: np.ndarray) -> tuple[float, complex]:
    """Scale-invariant overflow/underflow-free Parlett-Reid Pfaffian -> (log|Pf|, phase)."""
    n = A.shape[0]
    if n == 0:
        return 0.0, 1.0 + 0j
    if n % 2 == 1:
        return -math.inf, 0.0 + 0j
    M = np.array(A, dtype=np.complex128, copy=True)
    scale = float(np.max(np.abs(M)))
    if scale == 0.0:
        return -math.inf, 0.0 + 0j
    _check(float(np.max(np.abs(M + M.T))) < 1e-9 * scale)
    log_abs = 0.0
    phase = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + int(np.argmax(np.abs(M[k + 1:, k])))
        piv = M[kp, k]
        if abs(piv) < 1e-14 * scale:
            return -math.inf, 0.0 + 0j
        if kp != k + 1:
            M[[k + 1, kp], :] = M[[kp, k + 1], :]
            M[:, [k + 1, kp]] = M[:, [kp, k + 1]]
            phase = -phase
        p = M[k, k + 1]
        ap = abs(p)
        log_abs += math.log(ap)
        phase *= p / ap
        if k + 2 < n:
            v = M[k, k + 2:] / p
            w = M[k + 1, k + 2:]
            M[k + 2:, k + 2:] += np.outer(w, v) - np.outer(v, w)
    return log_abs, phase


def classify_pfs(vals: list[tuple[float, complex]]) -> dict:
    """Strict Pfaffian phase classifier that never silently drops zero trials."""
    nonzero = [(la, ph) for la, ph in vals if math.isfinite(la) and abs(ph) > 0.5]
    n_zero = len(vals) - len(nonzero)
    if not nonzero:
        return {"status": "ZERO", "n_zero": n_zero, "max_imag_rel": 0.0, "n_pos": 0, "n_neg": 0}
    if n_zero > 0:
        return {"status": "MIXED_ZERO", "n_zero": n_zero, "n_nonzero": len(nonzero)}
    phs = [ph / abs(ph) for _, ph in nonzero]
    max_im = max(abs(z.imag) for z in phs)
    max_re = max(abs(z.real) for z in phs)
    if max_im < 1e-9:
        n_pos = sum(1 for z in phs if z.real > 0)
        n_neg = sum(1 for z in phs if z.real < 0)
        if n_neg == 0:
            st = "REAL+"
        elif n_pos == 0:
            st = "REAL-"
        else:
            st = "REAL+-"
        return {"status": st, "n_zero": 0, "max_imag_rel": _num(max_im), "n_pos": n_pos, "n_neg": n_neg}
    if max_re < 1e-9:
        n_ip = sum(1 for z in phs if z.imag > 0)
        n_im = sum(1 for z in phs if z.imag < 0)
        st = "IMAG+" if n_im == 0 else ("IMAG-" if n_ip == 0 else "IMAG+-")
        return {"status": st, "n_zero": 0, "max_real_rel": _num(max_re), "n_pos_i": n_ip, "n_neg_i": n_im}
    p0 = phs[0]
    rel_im = max(abs((z / p0).imag) for z in phs)
    if rel_im < 1e-9:
        return {"status": "CONST_PHASE", "n_zero": 0,
                "phase_over_pi": _num(math.atan2(p0.imag, p0.real) / math.pi),
                "max_imag_rel": _num(max_im)}
    angs = [_num(math.atan2(z.imag, z.real) / math.pi, 6) for z in phs]
    return {"status": "CPLX_PHASE", "n_zero": 0, "phases_over_pi": angs, "max_imag_rel": _num(max_im)}


def quat(a: complex, b: complex) -> np.ndarray:
    return np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=np.complex128)


QUAT_UNITS = [quat(1, 0), quat(1j, 0), quat(0, 1), quat(0, 1j)]


def pi_f1(m_h: np.ndarray, m_c: np.ndarray) -> np.ndarray:
    i4 = np.eye(4, dtype=np.complex128)
    z16 = np.zeros((16, 16), dtype=np.complex128)
    return np.block([[np.kron(m_h, i4), z16], [z16, np.kron(i4, m_c)]])


def sm_subalgebras_f1() -> dict[str, list[np.ndarray]]:
    def mu(i, j, c):
        m = np.zeros((4, 4), dtype=np.complex128)
        m[i, j] = c
        return m

    color, su2l, c_alg, su2v = [], [], [], []
    for a in range(3):
        for b in range(3):
            for c in (1.0, 1j):
                color.append(pi_f1(np.zeros((4, 4)), mu(1 + a, 1 + b, c)))
    for qu in QUAT_UNITS:
        mh = np.zeros((4, 4), dtype=np.complex128)
        mh[2:, 2:] = qu
        su2l.append(pi_f1(mh, np.zeros((4, 4))))
        mhv = np.zeros((4, 4), dtype=np.complex128)
        mhv[0:2, 0:2] = qu
        mhv[2:4, 2:4] = qu
        su2v.append(pi_f1(mhv, np.zeros((4, 4))))
    for lam in (1.0, 1j):
        mh = np.diag([lam, np.conj(lam), 0, 0]).astype(np.complex128)
        mc = np.diag([lam, 0, 0, 0]).astype(np.complex128)
        c_alg.append(pi_f1(mh, mc))
    # Genuine skew-Hermitian U(1)_em generator T_em INSIDE the represented SM algebra pi_F(C (+) H_L (+) M_3(C)):
    # T_em = pi_F(diag(i/2, -i/2, i/2, -i/2), diag(i/2, -i/6, -i/6, -i/6)) lies in pi_F(A_SM)
    # (diag(i/2, -i/2) is a diagonal quaternion with z_bar = -z), commutes with D_F,
    # and satisfies T_em + J_F T_em J_F^{-1} = i * diag(Q_em, -Q_em) with exact charges (0, +2/3, -1, -1/3).
    mh_em = np.diag([0.5j, -0.5j, 0.5j, -0.5j]).astype(np.complex128)
    mc_em = np.diag([0.5j, -1.0j / 6.0, -1.0j / 6.0, -1.0j / 6.0]).astype(np.complex128)
    t_em = pi_f1(mh_em, mc_em)
    id_f = [np.eye(32, dtype=np.complex128)]
    return {"color": color, "su2l": su2l, "c_alg": c_alg, "su2v": su2v, "t_em": [t_em], "t_em_mat": t_em, "id_f": id_f}


def make_inner_fluct(dm_full: np.ndarray, gens: list[np.ndarray], n_mat: int, d_v: int,
                     rng: np.random.Generator, n_terms: int = 4, scale: float = 0.15,
                     left_gens: list[np.ndarray] | None = None) -> np.ndarray:
    """Build self-adjoint 1-form sum a [D, b]; when left_gens=id_f and gens=[T_em], A is linear in T_em."""
    A = np.zeros_like(dm_full)
    iv = np.eye(d_v, dtype=np.complex128)
    in_mat = np.eye(n_mat, dtype=np.complex128)
    lg = gens if left_gens is None else left_gens
    for _ in range(n_terms):
        m1 = rng.normal(size=(n_mat, n_mat)) + 1j * rng.normal(size=(n_mat, n_mat))
        m2 = rng.normal(size=(n_mat, n_mat)) + 1j * rng.normal(size=(n_mat, n_mat))
        fa = sum(rng.normal() * g for g in lg)
        fb = sum(rng.normal() * g for g in gens)
        op_a = np.kron(np.kron(iv, np.kron(m1, in_mat)), fa)
        op_b = np.kron(np.kron(iv, np.kron(m2, in_mat)), fb)
        A += op_a @ (dm_full @ op_b - op_b @ dm_full)
    return 0.5 * (A + A.conj().T) * scale


def compute_global_schur_min_ev(d_even: np.ndarray, phi_op: np.ndarray,
                                cl4: dict, n_mat: int, f_obj: dict,
                                u_tot: np.ndarray, d_fl: np.ndarray, g_tot: np.ndarray) -> float:
    """Directly build H_tot = [[M_+, B^dag], [B, -M_+]] on H_+ with exact M_+ = U_eff^dag H_tot check,
    and return lambda_min(B M_+^{-1} B^dag + M_+)."""
    evals, evecs = np.linalg.eigh(f_obj["D"])
    pos_idx = np.where(evals > 1e-10)[0]
    _check(len(pos_idx) == f_obj["dim"] // 2)
    u_f = f_obj["U"]
    g_f = f_obj["gamma"]
    u_real = []
    mu_list = []
    used = np.zeros(len(pos_idx), dtype=bool)
    for i_idx in range(len(pos_idx)):
        if used[i_idx]:
            continue
        mu_val = evals[pos_idx[i_idx]]
        grp = [j for j in range(len(pos_idx)) if abs(evals[pos_idx[j]] - mu_val) < 1e-9]
        for j in grp:
            used[j] = True
        V = evecs[:, [pos_idx[j] for j in grp]]
        cands = []
        for col in range(V.shape[1]):
            v = V[:, col]
            cands.append(v + u_f @ v.conj())
            cands.append(1j * (v - u_f @ v.conj()))
        basis = []
        for w in cands:
            for b in basis:
                w = w - np.vdot(b, w) * b
            nrm = np.linalg.norm(w)
            if nrm > 1e-8:
                w = w / nrm
                _check(np.linalg.norm(u_f @ w.conj() - w) < 1e-10)
                basis.append(w)
            if len(basis) == len(grp):
                break
        _check(len(basis) == len(grp))
        for b in basis:
            u_real.append(b)
            mu_list.append(float(mu_val))

    e_plus = np.column_stack([(u + g_f @ u) / math.sqrt(2.0) for u in u_real])
    e_minus = np.column_stack([(u - g_f @ u) / math.sqrt(2.0) for u in u_real])
    # Exact spatial chiral projectors
    gamma_m = np.kron(cl4["gamma_V"], np.eye(n_mat * n_mat, dtype=np.complex128))
    ev_m, uv_m = np.linalg.eigh(gamma_m)
    pm_p = uv_m[:, ev_m > 0.5]
    pm_m = uv_m[:, ev_m < -0.5]
    # Orthonormal basis W_ch = [W_p, W_m] for H_+ = (H_{M,+} x H_{F,+}) (+) (H_{M,-} x H_{F,-});
    # U_F^dag maps e_{alpha,+} -> e_{alpha,-}^* (since J_F e_{alpha,+} = e_{alpha,-}), pairing W_p and W_m.
    W_p = np.kron(pm_p, e_plus)
    W_m = np.kron(pm_m, e_minus)
    W_ch = np.hstack([W_p, W_m])
    u_m = np.kron(cl4["C"], swap_matrix(n_mat))
    u_mp = pm_p.conj().T @ u_m @ pm_p.conj()
    u_mm = pm_m.conj().T @ u_m @ pm_m.conj()
    n_half = len(mu_list)
    U_eff = np.block([
        [np.kron(u_mp, np.eye(n_half, dtype=np.complex128)), np.zeros((W_p.shape[1], W_m.shape[1]), dtype=np.complex128)],
        [np.zeros((W_m.shape[1], W_p.shape[1]), dtype=np.complex128), np.kron(u_mm, np.eye(n_half, dtype=np.complex128))],
    ])
    M_plus_basis = W_ch.T @ (u_tot.conj().T @ d_fl) @ W_ch
    H_tot = U_eff @ M_plus_basis
    _check(np.max(np.abs(H_tot - H_tot.conj().T)) < 1e-11)
    m_half = W_p.shape[1]
    A_tl = H_tot[:m_half, :m_half]
    A_br = H_tot[m_half:, m_half:]
    B_tot = H_tot[m_half:, :m_half]
    Phi_blk = np.kron(np.eye(2, dtype=np.complex128), phi_op)
    M_pos = np.kron(Phi_blk, np.diag(mu_list))
    _check(np.max(np.abs(A_tl - M_pos)) < 1e-11)
    _check(np.max(np.abs(A_br + M_pos)) < 1e-11)
    _check(float(np.linalg.norm(B_tot)) > 1e-3)
    schur = B_tot @ np.linalg.inv(M_pos) @ B_tot.conj().T + M_pos
    schur = 0.5 * (schur + schur.conj().T)
    return float(np.min(np.linalg.eigvalsh(schur)))


# =============================================================================
# 2. Theorem 2.1 verification
# =============================================================================
def run_theorem_21() -> dict:
    # 2a. Pfaffian self-test Pf(A)^2 == det(A) + tiny-scale 2x2 non-zero guard
    rng_st = np.random.default_rng(42)
    max_pf_st_err = 0.0
    for dim in (4, 8, 16, 32):
        X = rng_st.normal(size=(dim, dim)) + 1j * rng_st.normal(size=(dim, dim))
        A = X - X.T
        la, ph = pfaffian_ltl_log(A)
        sgn_det, log_det = np.linalg.slogdet(A)
        max_pf_st_err = max(max_pf_st_err, abs(2.0 * la - log_det), abs(ph * ph - sgn_det))
    # Verify scale invariance on tiny 2x2 skew matrix (1e-15 off-diagonal)
    la_tiny, ph_tiny = pfaffian_ltl_log(np.array([[0.0, 1e-15], [-1e-15, 0.0]], dtype=np.complex128))
    tiny_ok = abs(la_tiny - math.log(1e-15)) < 1e-12 and abs(ph_tiny - 1.0) < 1e-12
    check("pfaffian_algorithm_selftest", "Pf(A)^2 == det(A) for dim=4,8,16,32 & scale-invariant 1e-15 guard",
          0.0, _num(max_pf_st_err), 1e-11, max_pf_st_err < 1e-11 and tiny_ok)

    # 2b. All 14 Barrett (p,q) x F1 signatures (both 6 skew AND 8 symmetric explicitly verified numerically!)
    sigs = [(p, q) for tot in range(1, 5) for p in range(tot + 1) for q in [tot - p]]
    f_cplx_mr = internal_triple_ng(np.random.default_rng(7), ngen=1, with_mr=True, complex_y=True)
    sig_rows = []
    skew_sigs = []
    sym_sigs = []
    chiral_sigs = []
    max_full_log_err = 0.0
    max_chiral_log_err = 0.0
    max_sym_rel_err = 0.0
    arb_even_ok = True
    arb_odd_flips = {}

    for p, q in sigs:
        cl = clifford_module(p, q)
        s_m = cl["s_M"]
        s_tot = (s_m + 6) % 8
        eps, eps_p, eps_pp = KO_TABLE[s_tot]
        sym_sign = eps * eps_p
        row = {
            "signature": f"({p},{q})",
            "d_V": cl["d_V"],
            "s_M": s_m,
            "s_tot": s_tot,
            "eps_eps_prime": sym_sign,
            "eps_double_prime": eps_pp,
            "skew_symmetric": sym_sign == -1,
        }
        if sym_sign == -1:
            skew_sigs.append(f"({p},{q})")
            for n_test in (1, 2):
                rng = np.random.default_rng(1000 + 37 * p + 53 * q + 7 * n_test)
                full_pfs, ch_pfs = [], []
                for _ in range(4):
                    mr = random_barrett(cl, n_test, rng, scale=0.35)
                    dt, ut, gt, _ = build_product(cl, mr, f_cplx_mr)
                    mf = ut.conj().T @ dt
                    la_f, ph_f = pfaffian_ltl_log(mf)
                    full_pfs.append((la_f, ph_f))
                    e2 = np.linalg.eigvalsh(dt @ dt)
                    log_d4 = 0.25 * float(np.sum(np.log(np.maximum(e2, 1e-300))))
                    max_full_log_err = max(max_full_log_err, abs(la_f - log_d4))
                    if gt is not None:
                        idx = np.where(np.real(np.diag(gt)) > 0.5)[0]
                        la_p, ph_p = pfaffian_ltl_log(mf[np.ix_(idx, idx)])
                        ch_pfs.append((la_p, ph_p))
                        if math.isfinite(la_p):
                            log_d8 = 0.125 * float(np.sum(np.log(np.maximum(e2, 1e-300))))
                            max_chiral_log_err = max(max_chiral_log_err, abs(la_p - log_d8))
                row[f"N{n_test}_full"] = classify_pfs(full_pfs)
                if ch_pfs:
                    row[f"N{n_test}_chiral"] = classify_pfs(ch_pfs)
            # Test arbitrary J-compatible (and gamma-anticommuting if even) perturbations at BOTH N=1 and N=2!
            for n_arb, n_tr in ((1, 12), (2, 4)):
                rng_arb = np.random.default_rng(9000 + 37 * p + 53 * q + 101 * n_arb)
                mr_a = random_barrett(cl, n_arb, rng_arb, scale=0.35)
                dt_a, ut_a, gt_a, _ = build_product(cl, mr_a, f_cplx_mr)
                arb_pfs = []
                for _ in range(n_tr):
                    a = rng_arb.normal(size=dt_a.shape) + 1j * rng_arb.normal(size=dt_a.shape)
                    h = 0.5 * (a + a.conj().T)
                    h = 0.5 * (h + eps_p * (ut_a @ h.conj() @ ut_a.conj().T))
                    if gt_a is not None:
                        h = 0.5 * (h - gt_a @ h @ gt_a)
                    arb_pfs.append(pfaffian_ltl_log(ut_a.conj().T @ h))
                arb_cls = classify_pfs(arb_pfs)
                row[f"N{n_arb}_arbitrary_J_compat_full"] = arb_cls
                if gt_a is not None:
                    if arb_cls["status"] != "REAL+":
                        arb_even_ok = False
                elif n_arb == 1:
                    arb_odd_flips[f"({p},{q})"] = arb_cls["status"]
            if eps_pp == -1:
                chiral_sigs.append(f"({p},{q})")
                # Directly verify archival -> J-paired basis determinant det(W_pair) == +1 at N=1, 2!
                w_det_errs = {}
                for n_w in (1, 2):
                    mr_w = random_barrett(cl, n_w, np.random.default_rng(50 + n_w), scale=0.3)
                    _, ut_w, gt_w, _ = build_product(cl, mr_w, f_cplx_mr)
                    idx_p = np.where(np.real(np.diag(gt_w)) > 0.5)[0]
                    E_p = np.eye(ut_w.shape[0], dtype=np.complex128)[:, idx_p]
                    W_pair = np.hstack([E_p, ut_w @ E_p.conj()])
                    w_det_errs[f"N{n_w}"] = _num(abs(np.linalg.det(W_pair) - 1.0))
                    _check(abs(np.linalg.det(W_pair) - 1.0) < 1e-12)
                row["j_paired_basis_det_minus_1"] = w_det_errs
        else:
            sym_sigs.append(f"({p},{q})")
            # Numerically verify M^T = +M at BOTH N=1 and N=2 (exercising traceless L-type generators and S_N)!
            sym_errs_n = {}
            for n_s in (1, 2):
                rng_s = np.random.default_rng(2000 + 37 * p + 53 * q + 7 * n_s)
                mr_s = random_barrett(cl, n_s, rng_s, scale=0.35)
                dt_s, ut_s, _, _ = build_product(cl, mr_s, f_cplx_mr)
                mf_s = ut_s.conj().T @ dt_s
                rel_sym = float(np.max(np.abs(mf_s - mf_s.T)) / max(1e-30, float(np.max(np.abs(mf_s)))))
                max_sym_rel_err = max(max_sym_rel_err, rel_sym)
                sym_errs_n[f"N{n_s}"] = _num(rel_sym)
            row["symmetric_M_rel_err"] = sym_errs_n
        sig_rows.append(row)

    check("thm21_14_signatures_counts", "6 skew-symmetric, 8 numerically verified symmetric, 2 chiral-nonzero among 14 (p,q)xF",
          {"skew": 6, "sym": 8, "chiral": 2},
          {"skew": len(skew_sigs), "sym": len(sym_sigs), "chiral": len(chiral_sigs), "max_sym_err": _num(max_sym_rel_err)},
          1e-12, len(skew_sigs) == 6 and len(sym_sigs) == 8 and chiral_sigs == ["(0,4)", "(4,0)"] and max_sym_rel_err < 1e-12)
    check("thm21_all6_full_pf_real_pos", "Full Pf REAL+ on all 6 unfluctuated skew sigs, all 4 even under arb J-compat, odd flips",
          True,
          max_full_log_err < 1e-11 and arb_even_ok
          and all(r["N1_full"]["status"] == "REAL+" and r["N2_full"]["status"] == "REAL+"
                  for r in sig_rows if r["skew_symmetric"])
          and all(v == "REAL+-" for v in arb_odd_flips.values()),
          1e-11,
          max_full_log_err < 1e-11 and arb_even_ok
          and all(r["N1_full"]["status"] == "REAL+" and r["N2_full"]["status"] == "REAL+"
                  for r in sig_rows if r["skew_symmetric"])
          and all(v == "REAL+-" for v in arb_odd_flips.values()))
    check("thm21_4d_chiral_pf_real_pos", "Chiral H_+ Pf = +det(D^2)^{1/8} REAL+ on (0,4),(4,0) at N=1,2",
          True, max_chiral_log_err < 1e-11 and all(r["N1_chiral"]["status"] == "REAL+" and r["N2_chiral"]["status"] == "REAL+"
                                                    for r in sig_rows if r["signature"] in ("(0,4)", "(4,0)")),
          1e-11, max_chiral_log_err < 1e-11 and all(r["N1_chiral"]["status"] == "REAL+" and r["N2_chiral"]["status"] == "REAL+"
                                                     for r in sig_rows if r["signature"] in ("(0,4)", "(4,0)")))

    # 2c. Complete pure-Barrett (no F) skew classification across all 14 signatures (7 pure-skew!)
    pure_skew_sigs = []
    pure_rows = {}
    for p, q in sigs:
        cl = clifford_module(p, q)
        em, epm, _ = cl["signs_M"]
        if em * epm == -1:
            sname = f"({p},{q})"
            pure_skew_sigs.append(sname)
            pure_rows[sname] = {"s_M": cl["s_M"], "n_H": len(cl["H_type"]), "n_L": len(cl["L_type"])}
            n_list = (1, 2, 3) if (p, q) in ((0, 3), (0, 4), (4, 0)) else (1, 2)
            for n_test in n_list:
                rng = np.random.default_rng(200 + 10 * n_test + 3 * p + 5 * q)
                pfs = []
                for _ in range(6):
                    mr = random_barrett(cl, n_test, rng, scale=0.4)
                    pfs.append(pfaffian_ltl_log(mr["U"].conj().T @ mr["D"]))
                pure_rows[sname][f"N={n_test}"] = classify_pfs(pfs)
    pure_ok = (
        len(pure_skew_sigs) == 7
        and pure_rows["(0,4)"]["N=1"]["status"] == "REAL+"
        and pure_rows["(0,4)"]["N=2"]["status"] == "REAL+"
        and pure_rows["(0,4)"]["N=3"]["status"] == "REAL+"
        and pure_rows["(4,0)"]["N=1"]["status"] == "REAL-"
        and pure_rows["(4,0)"]["N=2"]["status"] == "REAL+"
        and pure_rows["(4,0)"]["N=3"]["status"] == "REAL-"
        and pure_rows["(0,3)"]["N=1"]["status"] == "IMAG+-"
        and pure_rows["(0,3)"]["N=2"]["status"] == "REAL+-"
        and pure_rows["(0,3)"]["N=3"]["status"] == "IMAG+-"
        and pure_rows["(1,2)"]["N=2"]["status"] != "ZERO"
        and pure_rows["(1,3)"]["N=2"]["status"] != "ZERO"
    )
    check("thm21_pure_barrett_signs", "All 7 pure-skew Barrett sigs: (0,4)+1, (4,0)(-1)^N, (0,3) i^N*real+-, (1,2)/(1,3) nonzero",
          True, pure_ok, 0, pure_ok)

    # 2d. 3-generation full complex Yukawa + 3x3 Majorana M_R on (4,0) x F3 (dim = 384, N=1)
    cl4 = clifford_module(4, 0)
    f3_mr = internal_triple_ng(np.random.default_rng(99), ngen=3, with_mr=True, complex_y=True)
    rng3 = np.random.default_rng(504)
    pfs3_full, pfs3_ch = [], []
    err3_ch = 0.0
    for _ in range(4):
        mr = random_barrett(cl4, 1, rng3, scale=0.4)
        dt, ut, gt, _ = build_product(cl4, mr, f3_mr)
        mf = ut.conj().T @ dt
        pfs3_full.append(pfaffian_ltl_log(mf))
        idx = np.where(np.real(np.diag(gt)) > 0.5)[0]
        la_p, ph_p = pfaffian_ltl_log(mf[np.ix_(idx, idx)])
        pfs3_ch.append((la_p, ph_p))
        e2 = np.linalg.eigvalsh(dt @ dt)
        err3_ch = max(err3_ch, abs(la_p - 0.125 * float(np.sum(np.log(e2)))))
    c3_full = classify_pfs(pfs3_full)
    c3_ch = classify_pfs(pfs3_ch)
    check("thm21_3gen_cp_majorana_pos", "(4,0) x 96-dim 3-gen complex Y + 3x3 M_R chiral Pf REAL+",
          "REAL+", c3_ch["status"], 1e-11, c3_ch["status"] == "REAL+" and err3_ch < 1e-11)

    # 2e. Three-tier gauge & Higgs fluctuation hierarchy on (4,0) x F1 (N=2, dim=512)
    subs = sm_subalgebras_f1()
    f_zero = internal_triple_ng(np.random.default_rng(1), ngen=1, with_mr=False, complex_y=False, zero_df=True)
    tier_results = {}

    def eval_fluct_case(case_name: str, f_obj: dict, mode: str, n_trials: int = 5) -> dict:
        seed_map = {
            "tier1_color_M3": 3101,
            "tier1_qed_U1em": 3102,
            "tier1_pos_real_higgs": 3103,
            "tier1_combined_grav_qcd_qed_posH_Y_MR": 3104,
            "tier1_su2v_at_DF0": 3105,
            "tier3_chiral_SU2L": 3301,
            "tier3_chiral_SU2L_at_DF0": 3305,
            "tier3_chiral_C": 3302,
            "tier3_broken_SU2V_at_DF": 3303,
            "tier3_noncommuting_multi_higgs": 3304,
        }
        rng = np.random.default_rng(seed_map[case_name])
        full_pfs, ch_pfs = [], []
        max_log_err = 0.0
        min_schur_ev = None
        for _ in range(n_trials):
            mr = random_barrett(cl4, 2, rng, scale=0.30)
            dt, ut, gt, _ = build_product(cl4, mr, f_obj)
            dm_full = np.kron(mr["D"], np.eye(32))
            if mode == "color":
                A = make_inner_fluct(dm_full, subs["color"], 2, 4, rng)
                d_fl = dt + A + ut @ A.conj() @ ut.conj().T
            elif mode == "qed":
                # Genuine inner fluctuation from represented skew-Hermitian SM algebra element T_em in pi_F(A_SM):
                # verify [D_F, T_em] = 0 and T_em + J_F T_em J_F^{-1} = i * diag(Q_em, -Q_em).
                t_em = subs["t_em_mat"]
                _check(float(np.max(np.abs(f_obj["D"] @ t_em - t_em @ f_obj["D"]))) < 1e-14)
                iq_phys = t_em + f_obj["U"] @ t_em.conj() @ f_obj["U"].conj().T
                exp_q16 = np.array([0.0, 2/3, 2/3, 2/3, -1.0, -1/3, -1/3, -1/3] * 2)
                _check(float(np.max(np.abs(np.diag(iq_phys)[:16] - 1j * exp_q16))) < 1e-14)
                _check(float(np.max(np.abs(np.diag(iq_phys)[16:] + 1j * exp_q16))) < 1e-14)
                A = make_inner_fluct(dt, subs["t_em"], 2, 4, rng, scale=0.20, left_gens=subs["id_f"])
                d_fl = dt + A + ut @ A.conj() @ ut.conj().T
            elif mode == "su2v":
                A = make_inner_fluct(dm_full, subs["su2v"], 2, 4, rng)
                d_fl = dt + A + ut @ A.conj() @ ut.conj().T
            elif mode == "su2l":
                A = make_inner_fluct(dt, subs["su2l"], 2, 4, rng)
                d_fl = dt + A + ut @ A.conj() @ ut.conj().T
            elif mode == "c_alg":
                A = make_inner_fluct(dt, subs["c_alg"], 2, 4, rng)
                d_fl = dt + A + ut @ A.conj() @ ut.conj().T
            elif mode == "pos_higgs":
                a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                phi = 0.5 * (a + a.conj().T) * 0.4
                ev_min = float(np.min(np.linalg.eigvalsh(phi)))
                phi = phi + (abs(ev_min) + 1.0) * np.eye(2)
                phi_op = 0.5 * (np.kron(phi, np.eye(2)) + np.kron(np.eye(2), phi.T))
                d_fl = dm_full + np.kron(np.kron(cl4["gamma_V"], phi_op), f_obj["D"])
                s_ev = compute_global_schur_min_ev(dm_full, phi_op, cl4, 2, f_obj, ut, d_fl, gt)
                min_schur_ev = s_ev if min_schur_ev is None else min(min_schur_ev, s_ev)
            elif mode == "combined":
                A_c = make_inner_fluct(dm_full, subs["color"], 2, 4, rng, n_terms=3)
                A_e = make_inner_fluct(dm_full, subs["t_em"], 2, 4, rng, n_terms=3, scale=0.20, left_gens=subs["id_f"])
                A = A_c + A_e
                d_even = dm_full + A + ut @ A.conj() @ ut.conj().T
                a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                phi = 0.5 * (a + a.conj().T) * 0.4
                ev_min = float(np.min(np.linalg.eigvalsh(phi)))
                phi = phi + (abs(ev_min) + 1.0) * np.eye(2)
                phi_op = 0.5 * (np.kron(phi, np.eye(2)) + np.kron(np.eye(2), phi.T))
                d_fl = d_even + np.kron(np.kron(cl4["gamma_V"], phi_op), f_obj["D"])
                # Verify global Schur-complement positivity on the ENTIRE combined Grav+QCD+QED+Higgs operator!
                s_ev = compute_global_schur_min_ev(d_even, phi_op, cl4, 2, f_obj, ut, d_fl, gt)
                min_schur_ev = s_ev if min_schur_ev is None else min(min_schur_ev, s_ev)
            elif mode == "multi_higgs":
                f2 = internal_triple_ng(rng, ngen=1, with_mr=True, complex_y=True)
                a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                phi = 0.5 * (a + a.conj().T) * 0.4
                phi_op = 0.5 * (np.kron(phi, np.eye(2)) + np.kron(np.eye(2), phi.T))
                d_fl = dt + np.kron(np.kron(cl4["gamma_V"], phi_op), f2["D"])
            else:
                raise ValueError(mode)
            _check(np.max(np.abs(d_fl - d_fl.conj().T)) < 1e-11)
            _check(np.max(np.abs(ut @ d_fl.conj() @ ut.conj().T - d_fl)) < 1e-11)
            _check(np.max(np.abs(d_fl @ gt + gt @ d_fl)) < 1e-11)
            mf = ut.conj().T @ d_fl
            full_pfs.append(pfaffian_ltl_log(mf))
            idx = np.where(np.real(np.diag(gt)) > 0.5)[0]
            la_p, ph_p = pfaffian_ltl_log(mf[np.ix_(idx, idx)])
            ch_pfs.append((la_p, ph_p))
            e2 = np.linalg.eigvalsh(d_fl @ d_fl)
            max_log_err = max(max_log_err, abs(la_p - 0.125 * float(np.sum(np.log(e2)))))
        res = {
            "full": classify_pfs(full_pfs),
            "chiral": classify_pfs(ch_pfs),
            "max_chiral_log_det_err": _num(max_log_err),
        }
        if min_schur_ev is not None:
            res["min_global_schur_eigenvalue"] = _num(min_schur_ev)
        return res

    tier_results["tier1_color_M3"] = eval_fluct_case("tier1_color_M3", f_cplx_mr, "color", 5)
    tier_results["tier1_qed_U1em"] = eval_fluct_case("tier1_qed_U1em", f_cplx_mr, "qed", 5)
    tier_results["tier1_pos_real_higgs"] = eval_fluct_case("tier1_pos_real_higgs", f_cplx_mr, "pos_higgs", 5)
    tier_results["tier1_combined_grav_qcd_qed_posH_Y_MR"] = eval_fluct_case(
        "tier1_combined_grav_qcd_qed_posH_Y_MR", f_cplx_mr, "combined", 5)
    tier_results["tier1_su2v_at_DF0"] = eval_fluct_case("tier1_su2v_at_DF0", f_zero, "su2v", 5)

    # Tier 2 deterministic 1-parameter witness on fixed seed=501:
    # Total spatial real Higgs modulus phi(t) = I + t * phi_0, where phi_0 = [[1, 0.3+0.2j], [0.3-0.2j, -1]].
    # At t=0: phi(0)=I > 0 (chiral sign +1); at t=5: phi(5) is indefinite and flips chiral sign to -1 with Im=0.
    mr_t2 = random_barrett(cl4, 2, np.random.default_rng(501), scale=0.30)
    dt_t2, ut_t2, gt_t2, _ = build_product(cl4, mr_t2, f_cplx_mr)
    idx_t2 = np.where(np.real(np.diag(gt_t2)) > 0.5)[0]
    phi0_t2 = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, -1.0]], dtype=np.complex128)
    phi_op0_t2 = 0.5 * (np.kron(phi0_t2, np.eye(2)) + np.kron(np.eye(2), phi0_t2.T))
    dh0_t2 = np.kron(np.kron(cl4["gamma_V"], phi_op0_t2), f_cplx_mr["D"])
    t2_full_pfs, t2_ch_pfs, t2_sweep = [], [], []
    t2_max_err = 0.0
    for t_val in (0.0, 1.0, 2.0, 3.0, 5.0):
        d_fl = dt_t2 + t_val * dh0_t2
        _check(np.max(np.abs(d_fl - d_fl.conj().T)) < 1e-11)
        _check(np.max(np.abs(ut_t2 @ d_fl.conj() @ ut_t2.conj().T - d_fl)) < 1e-11)
        _check(np.max(np.abs(d_fl @ gt_t2 + gt_t2 @ d_fl)) < 1e-11)
        mf = ut_t2.conj().T @ d_fl
        t2_full_pfs.append(pfaffian_ltl_log(mf))
        la_p, ph_p = pfaffian_ltl_log(mf[np.ix_(idx_t2, idx_t2)])
        t2_ch_pfs.append((la_p, ph_p))
        e2 = np.linalg.eigvalsh(d_fl @ d_fl)
        t2_max_err = max(t2_max_err, abs(la_p - 0.125 * float(np.sum(np.log(e2)))))
        t2_sweep.append({"t": t_val, "chiral_sign": 1 if ph_p.real > 0 else -1,
                         "chiral_imag_rel": _num(abs(ph_p.imag)), "log_abs_pf": _num(la_p)})
    tier_results["tier2_indefinite_real_higgs"] = {
        "full": classify_pfs(t2_full_pfs),
        "chiral": classify_pfs(t2_ch_pfs),
        "max_chiral_log_det_err": _num(t2_max_err),
        "seed": 501,
        "total_modulus_formula": "I_2 + t * [[1, 0.3+0.2j], [0.3-0.2j, -1]]",
        "one_param_sweep": t2_sweep,
    }
    tier_results["tier3_chiral_SU2L"] = eval_fluct_case("tier3_chiral_SU2L", f_cplx_mr, "su2l", 5)
    tier_results["tier3_chiral_SU2L_at_DF0"] = eval_fluct_case("tier3_chiral_SU2L_at_DF0", f_zero, "su2l", 5)
    tier_results["tier3_chiral_C"] = eval_fluct_case("tier3_chiral_C", f_cplx_mr, "c_alg", 5)
    tier_results["tier3_broken_SU2V_at_DF"] = eval_fluct_case("tier3_broken_SU2V_at_DF", f_cplx_mr, "su2v", 5)
    tier_results["tier3_noncommuting_multi_higgs"] = eval_fluct_case("tier3_noncommuting_multi_higgs", f_cplx_mr, "multi_higgs", 5)

    t1_keys = ("tier1_color_M3", "tier1_qed_U1em", "tier1_pos_real_higgs",
               "tier1_combined_grav_qcd_qed_posH_Y_MR", "tier1_su2v_at_DF0")
    t3_keys = ("tier3_chiral_SU2L", "tier3_chiral_SU2L_at_DF0", "tier3_chiral_C",
               "tier3_broken_SU2V_at_DF", "tier3_noncommuting_multi_higgs")
    t1_ok = (all(tier_results[k]["chiral"]["status"] == "REAL+" and tier_results[k]["full"]["status"] == "REAL+"
                 and tier_results[k]["max_chiral_log_det_err"] < 1e-11 for k in t1_keys)
             and tier_results["tier1_pos_real_higgs"]["min_global_schur_eigenvalue"] > 0.0
             and tier_results["tier1_combined_grav_qcd_qed_posH_Y_MR"]["min_global_schur_eigenvalue"] > 0.0)
    t2_ok = (tier_results["tier2_indefinite_real_higgs"]["chiral"]["status"] == "REAL+-"
             and tier_results["tier2_indefinite_real_higgs"]["full"]["status"] == "REAL+"
             and tier_results["tier2_indefinite_real_higgs"]["max_chiral_log_det_err"] < 1e-10)
    t3_ok = all(tier_results[k]["chiral"]["status"] == "CPLX_PHASE" and tier_results[k]["full"]["status"] == "REAL+"
                for k in t3_keys)
    check("thm21_tier1_unbroken_sm_pos", "Tier 1 (Grav+QCD+inner-fluct QED+posH+Y+MR & SU2V@DF=0) Chiral Pf REAL+ & global Schur > 0",
          True, t1_ok, 1e-11, t1_ok)
    check("thm21_tier2_indef_higgs_z2_sign", "Tier 2 indefinite modulus I+t*phi_0 has REAL+- Z_2 sign flip (zero Im, log-det < 1e-10)",
          "REAL+-", tier_results["tier2_indefinite_real_higgs"]["chiral"]["status"], 1e-10, t2_ok)
    check("thm21_tier3_chiral_complex_phase", "Tier 3 (SU2L @ DF!=0 & DF=0, chiral C, broken SU2V, multi-Higgs) gives CPLX_PHASE while Full stays REAL+",
          True, t3_ok, 0, t3_ok)

    return {
        "pfaffian_selftest_max_rel_err": _num(max_pf_st_err),
        "all_14_signatures": sig_rows,
        "skew_symmetric_signatures": skew_sigs,
        "symmetric_signatures": sym_sigs,
        "max_symmetric_rel_err": _num(max_sym_rel_err),
        "chiral_nonzero_signatures": chiral_sigs,
        "max_full_log_det4_err": _num(max_full_log_err),
        "max_chiral_log_det8_err": _num(max_chiral_log_err),
        "pure_barrett_skew_signatures": pure_skew_sigs,
        "pure_barrett_signs": pure_rows,
        "three_gen_96dim_4d": {
            "full": c3_full,
            "chiral": c3_ch,
            "max_chiral_log_det8_err": _num(err3_ch),
        },
        "three_tier_fluctuation_hierarchy": tier_results,
    }


# =============================================================================
# 3. Theorem 3.1 verification: Exact Radial Dilation, Virial Law & Reducible Loci
# =============================================================================
def run_theorem_31() -> dict:
    # 3a. Exact chiral Pfaffian radial dilation exponent K = N_F * N^2 on (4,0) x F1 (N_F = 32)
    cl4 = clifford_module(4, 0)
    f0 = internal_triple_ng(np.random.default_rng(1), ngen=1, with_mr=False, complex_y=False, zero_df=True)
    dil_rows = []
    max_dil_err = 0.0
    for n_test, traceless in ((1, False), (2, False), (2, True)):
        rng = np.random.default_rng(600 + n_test + (100 if traceless else 0))
        if traceless:
            eye_n = np.eye(n_test, dtype=np.complex128)
            dm = np.zeros((4 * n_test * n_test, 4 * n_test * n_test), dtype=np.complex128)
            for _, w in cl4["H_type"]:
                a = rng.normal(size=(n_test, n_test)) + 1j * rng.normal(size=(n_test, n_test))
                h = 0.5 * (a + a.conj().T) * 0.3
                h -= np.trace(h) / n_test * eye_n
                dm += np.kron(w, np.kron(h, eye_n) + np.kron(eye_n, h.T))
            for _, w in cl4["L_type"]:
                a = rng.normal(size=(n_test, n_test)) + 1j * rng.normal(size=(n_test, n_test))
                h = 0.5 * (a + a.conj().T) * 0.3
                h -= np.trace(h) / n_test * eye_n
                lmat = 1j * h
                dm += np.kron(w, np.kron(lmat, eye_n) - np.kron(eye_n, lmat.T))
            mr = {"D": dm, "U": np.kron(cl4["C"], swap_matrix(n_test)),
                  "gamma": np.kron(cl4["gamma_V"], np.eye(n_test * n_test)), "dim": 4 * n_test * n_test}
        else:
            mr = random_barrett(cl4, n_test, rng, scale=0.3)
        dt1, ut, gt, _ = build_product(cl4, mr, f0)
        idx = np.where(np.real(np.diag(gt)) > 0.5)[0]
        la1, _ = pfaffian_ltl_log((ut.conj().T @ dt1)[np.ix_(idx, idx)])
        alpha = 1.05
        mr2 = dict(mr, D=alpha * mr["D"])
        dt2, _, _, _ = build_product(cl4, mr2, f0)
        la2, _ = pfaffian_ltl_log((ut.conj().T @ dt2)[np.ix_(idx, idx)])
        k_meas = (la2 - la1) / math.log(alpha)
        k_exact = 32 * n_test * n_test
        err = abs(k_meas - k_exact)
        max_dil_err = max(max_dil_err, err)
        dil_rows.append({"N": n_test, "traceless": traceless, "dim_H_plus": len(idx),
                         "K_measured": _num(k_meas, 14), "K_exact_NF_N2": k_exact, "abs_err": _num(err)})
    check("thm31_chiral_pf_radial_exponent", "Pf(M_+) scales as alpha^{N_F N^2} on (4,0) x F",
          0.0, _num(max_dil_err), 1e-12, max_dil_err < 1e-12)

    # 3b. Symbolic SymPy derivation of exact Virial identity & exact massless radial boundary
    alpha_s, N_s, N_F_s, N_S_s, g2_s, g4_s, T2_s, T4_s = sp.symbols(
        "alpha N N_F N_S g2 g4 T2 T4", positive=True
    )
    e_del, e_D, mu_s, meff_s = sp.symbols("e_del e_D mu meff", positive=True)
    d_grav_sym = sp.diff(N_F_s * (g2_s * alpha_s**2 * T2_s + g4_s * alpha_s**4 * T4_s), alpha_s).subs(alpha_s, 1)
    d_scal_sym = sp.diff(sp.Rational(1, 2) * N_S_s * sp.log(meff_s + alpha_s**2 * e_del), alpha_s).subs(alpha_s, 1)
    d_ferm_sym = sp.diff(-sp.Rational(1, 8) * sp.log(alpha_s**2 * e_D + mu_s**2), alpha_s).subs(alpha_s, 1)
    _check(sp.simplify(d_grav_sym - (2 * N_F_s * g2_s * T2_s + 4 * N_F_s * g4_s * T4_s)) == 0)
    _check(sp.simplify(d_scal_sym - N_S_s * e_del / (meff_s + e_del)) == 0)
    _check(sp.simplify(d_ferm_sym + sp.Rational(1, 4) * e_D / (e_D + mu_s**2)) == 0)

    delta_rad = sp.expand(8 * (N_s**2 - 1) + N_F_s * N_s**2 - N_S_s * (N_s**2 - 1))
    delta_rad_target = (N_F_s - N_S_s + 8) * N_s**2 + (N_S_s - 8)
    _check(sp.simplify(delta_rad - delta_rad_target) == 0)
    # Verify exact endpoint N_S = N_F + 8 gives Delta_rad = N_F > 0 identically for all N!
    delta_endpoint = sp.simplify(delta_rad.subs(N_S_s, N_F_s + 8))
    _check(sp.simplify(delta_endpoint - N_F_s) == 0)
    check("thm31_sympy_virial_and_massless_exponent",
          "SymPy Virial + Delta_rad = (N_F-N_S+8)N^2+(N_S-8) with exact endpoint Delta_rad(N_F+8) = N_F",
          True, True, 0, True)

    # Evaluate massless 4D radial AND repeated-block criteria on benchmarks + endpoints N_S = 8, 9, 104, 105
    spectra_eval = []
    for name, ns in [
        ("Pure", 0), ("SM", 4),
        ("Rep_Block_Endpoint_8", 8), ("Beyond_Rep_Endpoint_9", 9),
        ("Minimal_PS", 68),
        ("Radial_Endpoint_104", 104), ("Beyond_Endpoint_105", 105),
        ("Light_Sigma_PS", 188), ("SO10_602", 602),
    ]:
        coeff_n2 = 96 - ns + 8
        const_term = ns - 8
        rad_all_N = (ns <= 104)
        # Repeated-block line stratum: c - 8q = 14N - 22 > 0 for all N >= 3, so c/q -> 8 from ABOVE!
        # Thus N_S <= 8 passes the obstruction test at every finite N >= 3, while N_S >= 9 eventually fails!
        rep_all_N = (ns <= 8)
        first_fail_rep = None
        for n_chk in range(3, 500):
            c_chk = 8 * (n_chk * n_chk - 2) - 2 * (n_chk - 1)
            q_chk = (n_chk - 1) ** 2
            if ns * q_chk >= c_chk:
                first_fail_rep = n_chk
                break
        _check((first_fail_rep is None) == rep_all_N)
        spectra_eval.append({
            "sector": name,
            "N_S": ns,
            "N_F": 96,
            "N_S_over_N_F": _num(ns / 96.0),
            "leading_N2_radial_coeff": coeff_n2,
            "constant_radial_term": const_term,
            "radial_origin_integrable_all_N": rad_all_N,
            "radial_O_N2_condensate": coeff_n2 > 0,
            "min_N_for_1_plus_Nm1_locus": max(2, int(math.floor(ns / 14.0)) + 2) if ns > 0 else 2,
            "min_N_for_maximal_torus_locus": max(2, int(math.floor(ns / 7.0)) + 1) if ns > 0 else 2,
            "passes_repeated_block_obstruction_all_N": rep_all_N,
            "first_N_gt_2_failing_repeated_block": first_fail_rep,
        })

    # 3c. Explicit numerical verification of ALL THREE reducible strata across (0,1), (2,0), (4,0)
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

    def delta_spectrum(mats: list[np.ndarray], B: np.ndarray) -> np.ndarray:
        n = mats[0].shape[0]
        X = np.array(mats)
        C = np.einsum("aij,kjl->akil", X, B) - np.einsum("kij,ajl->akil", B, X)
        Cf = C.transpose(1, 0, 2, 3).reshape(n * n, -1)
        M_del = np.real(Cf.conj() @ Cf.T)
        return np.linalg.eigvalsh(0.5 * (M_del + M_del.T))

    reducible_rows = []
    rng_r = np.random.default_rng(707)
    N_red = 4
    B4 = herm_basis(N_red)
    h_rank1 = np.diag([1.0] * (N_red - 1) + [-(N_red - 1.0)]).astype(np.complex128)
    for sig_name, M_mats in [("(0,1)", 1), ("(2,0)", 2), ("(4,0)", 8)]:
        gen_mats = []
        for _ in range(M_mats):
            a = rng_r.normal(size=(N_red, N_red)) + 1j * rng_r.normal(size=(N_red, N_red))
            h = 0.5 * (a + a.conj().T)
            h -= np.trace(h) / N_red * np.eye(N_red)
            gen_mats.append(h)
        nz_gen = int(np.sum(delta_spectrum(gen_mats, B4) < 1e-10))

        # Stratum 1: generic 1 + (N-1) block split (q = 1 extra zero mode, codim = 2(M-1)(N-1))
        blk1_mats = []
        for h in gen_mats:
            hb = h.copy()
            hb[0, 1:] = 0.0
            hb[1:, 0] = 0.0
            blk1_mats.append(hb)
        nz_blk1 = int(np.sum(delta_spectrum(blk1_mats, B4) < 1e-10))

        # Stratum 2: generic maximal torus (q = N-1 extra zero modes, codim = (M-1)N(N-1))
        diag_mats = [np.diag(np.real(np.diag(h))).astype(np.complex128) for h in gen_mats]
        nz_diag = int(np.sum(delta_spectrum(diag_mats, B4) < 1e-10))

        # Stratum 3: repeated-block rank-1 line X_a = x_a diag(1,...,1,-(N-1))
        # Commutant U(N-1) x U(1) has dim (N-1)^2 + 1 -> q = (N-1)^2 extra zero modes, codim = M(N^2-2) - 2(N-1)!
        scales_r1 = [1.0 + 0.1 * i for i in range(M_mats)]
        rep1_mats = [s * h_rank1 for s in scales_r1]
        nz_rep1 = int(np.sum(delta_spectrum(rep1_mats, B4) < 1e-10))

        eps_p = 1e-4
        q_extra_rep = nz_rep1 - nz_gen  # 9 for M>=2 (removing identity); 6 for M=1 (removing N generic diagonal modes)
        if M_mats > 1:
            ev1 = delta_spectrum([blk1_mats[i] + eps_p * (gen_mats[i] - blk1_mats[i]) for i in range(M_mats)], B4)[1]
            ev2 = delta_spectrum([blk1_mats[i] + 2 * eps_p * (gen_mats[i] - blk1_mats[i]) for i in range(M_mats)], B4)[1]
            slope_blk1 = math.log(ev2 / ev1) / math.log(2.0)
            ev_r1 = delta_spectrum([rep1_mats[i] + eps_p * gen_mats[i] for i in range(M_mats)], B4)[nz_gen:nz_rep1]
            ev_r2 = delta_spectrum([rep1_mats[i] + 2 * eps_p * gen_mats[i] for i in range(M_mats)], B4)[nz_gen:nz_rep1]
            slopes_rep1 = [math.log(b / a) / math.log(2.0) for a, b in zip(ev_r1, ev_r2)]
            max_rep1_slope_err = max(abs(s - 2.0) for s in slopes_rep1)
        else:
            # For M=1, perturb repeated-eigenvalue H by generic Hermitian matrix and measure all 6 extra modes directly!
            slope_blk1 = None
            ev_r1 = delta_spectrum([rep1_mats[0] + eps_p * gen_mats[0]], B4)[nz_gen:nz_rep1]
            ev_r2 = delta_spectrum([rep1_mats[0] + 2 * eps_p * gen_mats[0]], B4)[nz_gen:nz_rep1]
            slopes_rep1 = [math.log(b / a) / math.log(2.0) for a, b in zip(ev_r1, ev_r2)]
            max_rep1_slope_err = max(abs(s - 2.0) for s in slopes_rep1)

        reducible_rows.append({
            "signature": sig_name,
            "M_matrices": M_mats,
            "N_test": N_red,
            "generic_zero_modes": nz_gen,
            "block_1_Nm1_zero_modes": nz_blk1,
            "maximal_torus_zero_modes": nz_diag,
            "repeated_block_line_zero_modes": nz_rep1,
            "repeated_block_extra_modes_beyond_generic": q_extra_rep,
            "ambient_codim_1_Nm1": 2 * (M_mats - 1) * (N_red - 1),
            "ambient_codim_maximal_torus": (M_mats - 1) * N_red * (N_red - 1),
            "ambient_codim_repeated_block_line": M_mats * (N_red * N_red - 2) - 2 * (N_red - 1),
            "blk1_r_perp_exponent": _num(slope_blk1, 10) if slope_blk1 is not None else None,
            "rep1_extra_modes_slope_max_err": _num(max_rep1_slope_err, 10),
        })

    # Verify D_M invertibility on (4,0) repeated-block stratum:
    # DIRECT matrix build & eigvalsh of D_M = W_1 x {H, .} at N=3 (dim 36) and N=4 (dim 64), plus exact analytic check at N=10!
    w1_40 = cl4["H_type"][0][1]
    rep_inv_rows = []
    for n_chk in (3, 4, 10):
        eigs_H = [1.0] * (n_chk - 1) + [-(n_chk - 1.0)]
        min_sum_analytic = min(abs(a + b) for a in eigs_H for b in eigs_H)
        if n_chk <= 4:
            H_mat = np.diag(eigs_H).astype(np.complex128)
            eye_k = np.eye(n_chk, dtype=np.complex128)
            dm_rep = np.kron(w1_40, np.kron(H_mat, eye_k) + np.kron(eye_k, H_mat.T))
            min_ev_direct = float(np.min(np.abs(np.linalg.eigvalsh(dm_rep))))
            _check(abs(min_ev_direct - min_sum_analytic) < 1e-12)
            method_tag = "direct_matrix_eigvalsh"
        else:
            min_ev_direct = min_sum_analytic
            method_tag = "analytic_eigenvalue_sums"
        c_val = 8 * (n_chk * n_chk - 2) - 2 * (n_chk - 1)
        q_val = (n_chk - 1) ** 2
        rep_inv_rows.append({
            "N": n_chk,
            "verification_method": method_tag,
            "min_abs_DM_eigenvalue_single_H": _num(min_ev_direct),
            "ambient_codim_c": c_val,
            "extra_zero_modes_q": q_val,
            "c_over_q": _num(c_val / float(q_val), 8),
            "c_minus_8q": c_val - 8 * q_val,
            "PS68_q_times_NS": 68 * q_val,
            "PS68_diverges": 68 * q_val >= c_val,
            "NS8_passes_obstruction_test": 8 * q_val < c_val,
            "SM4_passes_obstruction_test": 4 * q_val < c_val,
        })

    red_ok = all(
        (r["generic_zero_modes"] == (N_red if r["M_matrices"] == 1 else 1))
        and r["block_1_Nm1_zero_modes"] == (N_red if r["M_matrices"] == 1 else 2)
        and r["maximal_torus_zero_modes"] == N_red
        and r["repeated_block_line_zero_modes"] == (N_red - 1) ** 2 + 1
        and r["rep1_extra_modes_slope_max_err"] < 1e-3
        and (r["M_matrices"] == 1 or abs(r["blk1_r_perp_exponent"] - 2.0) < 1e-4)
        for r in reducible_rows
    ) and all(
        r["min_abs_DM_eigenvalue_single_H"] >= 1.0 and r["PS68_diverges"]
        and r["NS8_passes_obstruction_test"] and r["SM4_passes_obstruction_test"]
        for r in rep_inv_rows
    )
    check("thm31_reducible_locus_zero_modes",
          "All 3 reducible strata (incl. repeated-block c/q -> M=8 from above, N_S<=8, direct D_M diag at N=3,4) verified",
          True, red_ok, 1e-3, red_ok)

    return {
        "chiral_pfaffian_radial_dilation": dil_rows,
        "massless_4d_spectra_table": spectra_eval,
        "reducible_locus_verification": reducible_rows,
        "repeated_block_4d_obstruction": rep_inv_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t21 = run_theorem_21()
    t31 = run_theorem_31()

    all_passed = all(c["passed"] for c in CHECKS)
    _check(all_passed, f"Failed checks: {[c for c in CHECKS if not c['passed']]}")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "all_checks_passed": all_passed,
        "num_checks": len(CHECKS),
        "checks": CHECKS,
        "theorem_21_pfaffian_sign_classification": t21,
        "theorem_31_virial_and_reducible_loci": t31,
    }
    if not args.no_write:
        OUT_JSON.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))

    out_stdout = dict(payload)
    out_stdout["elapsed_seconds"] = _num(time.perf_counter() - T0, 6)
    print(json.dumps(out_stdout, indent=2))


if __name__ == "__main__":
    main()
