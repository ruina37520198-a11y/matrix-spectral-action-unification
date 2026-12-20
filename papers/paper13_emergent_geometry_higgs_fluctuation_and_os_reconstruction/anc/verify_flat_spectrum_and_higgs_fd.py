#!/usr/bin/env python3
"""
Deterministic symbolic and numerical verification for Paper XIII (Part II, Paper 3):
  - Theorem 2.1: Exact 14-signature flat-spectrum classification (4 pure / 5 rank-1 mixed /
                 5 four-dimensional), unconditional odd-N flatness obstruction across all five
                 rank-1 mixed signatures via trace-orthonormal Gram identity
                 sum H_a x H_a^T = sum L_b x L_b^T, unconditional rank<=2 / block-dim<=2
                 obstruction forbidding irreducible flat vacua on (4,0)/(0,4) at all N>=3,
                 abelian S^1-circle vacua across all five 4D signatures for N=2..7 (30 cases),
                 non-abelian 2-colored Cl(2) block-reducible vacua for N=2,4,6 with exact
                 sum-cancellation verification, odd-N proportional two-point ansatz
                 E_odd(N) = (N^2-1)/(N^2+1) vs (2,1) N=3 multi-matrix E=8/9 and (3,0)/(0,3)
                 central-word E=2/3, asymptotic d-dimensional Weyl efficiency law
                 E_d = 1 - 4/(d+2)^2 vs truncated round S^2 & S^4, and N=4 four-stratum Delta_D
                 zero-mode hierarchy (8 -> 4 -> 2 -> 1).
  - Theorem 3.1: Exact geometric fluctuation-dissipation theorem for the spectral-action
                 Higgs potential:
                   mu_{H,eff}^2 = a_Y (g_2 + 2 g_4 <tau_2>_0) + 2 g_4 e_M,
                   lambda_{H,eff} / lambda_H^{cl} = 1 - Xi_geom * r(Y_F),
                 with exact zero odd-v parity on 96-dim F_3, deep-condensed fixed-shape saddle
                 limit Xi_geom^{sad} = E(D_M), fermion-determinant generalization, and adaptive
                 quadrature verification of the action-level cumulant identity on (1,0) N=2.

Zero Monte Carlo / zero HMC (< 5 s single-threaded).
Usage: PYTHONHASHSEED=0 python -B verify_flat_spectrum_and_higgs_fd.py [--no-write]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.integrate as integrate
import scipy.optimize as optimize
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper13.script1.v1"
OUT_JSON = Path(__file__).with_name("flat_spectrum_and_higgs_fd_results.json")


def _num(x: float, sig: int = 12) -> float:
    if not math.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


# ---------------------------------------------------------------------------
# Exact Gaussian-integer Clifford modules for all 14 Barrett signatures
# (identical to Paper XI / Paper XII convention, self-contained!)
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=np.complex128)
S1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
S2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
S3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def kron_list(mats: list[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def clifford_module(p: int, q: int) -> dict:
    """Build exact Barrett (p,q) Clifford generators and H-type / L-type words."""
    n = p + q
    k = n // 2
    d_v = 1 << k
    # Base Euclidean Hermitian gammas (length 2k or 2k+1)
    euc = []
    for j in range(k):
        ops1 = [S3] * j + [S1] + [I2] * (k - 1 - j)
        ops2 = [S3] * j + [S2] + [I2] * (k - 1 - j)
        euc.append(kron_list(ops1))
        euc.append(kron_list(ops2))
    if n % 2 == 1:
        euc.append(kron_list([S3] * k) if k > 0 else np.array([[1.0 + 0.0j]]))

    # Signature: first p have gamma^2 = +I (Hermitian), last q have gamma^2 = -I (anti-Hermitian)
    gams = []
    for idx in range(n):
        if idx < p:
            gams.append(euc[idx])
        else:
            gams.append(1j * euc[idx])

    # Classify odd products of distinct gammas by Barrett H-type (product is Hermitian) vs L-type (anti-Hermitian)
    # Wait: in Barrett (2015), D_M = sum_{r odd} W_r x (X_r . +/- . X_r^T) with exact Hermiticity:
    # A product W = g_{i1} ... g_{ir} (r odd, i1 < ... < ir) has W^dag = eta_W * W where eta_W in {+1, -1}:
    #   eta_W = +1 => H-type (anticommutator {H, .}, Hermitian word W)
    #   eta_W = -1 => L-type (commutator [i K, .], anti-Hermitian word W -> W x [i K, .] = (i W) x [K, .] = W_herm x [K, .])
    from itertools import combinations
    h_words = []
    l_words = []
    for r in range(1, n + 1, 2):
        for comb in combinations(range(n), r):
            W = np.eye(d_v, dtype=np.complex128)
            for idx in comb:
                W = W @ gams[idx]
            if np.max(np.abs(W - W.conj().T)) < 1e-12:
                h_words.append((comb, W))
            elif np.max(np.abs(W + W.conj().T)) < 1e-12:
                l_words.append((comb, 1j * W))  # Hermitianized word for W_h x [K, .]
            else:
                raise RuntimeError(f"Non-definite Clifford word for ({p},{q}), comb={comb}")
    return {"p": p, "q": q, "n": n, "d_V": d_v, "H_words": h_words, "L_words": l_words}


def herm_traceless_basis(N: int) -> list[np.ndarray]:
    """Orthonormal basis of Herm_0(N) under Frobenius inner product <A,B> = Tr(A^dag B)."""
    basis = []
    for i in range(N):
        for j in range(i + 1, N):
            m1 = np.zeros((N, N), dtype=np.complex128)
            m1[i, j] = m1[j, i] = 1.0 / math.sqrt(2.0)
            basis.append(m1)
            m2 = np.zeros((N, N), dtype=np.complex128)
            m2[i, j] = -1j / math.sqrt(2.0)
            m2[j, i] = 1j / math.sqrt(2.0)
            basis.append(m2)
    for k in range(1, N):
        v = np.zeros(N, dtype=np.complex128)
        v[:k] = 1.0
        v[k] = -float(k)
        v /= math.sqrt(k * (k + 1.0))
        basis.append(np.diag(v))
    _check(len(basis) == N * N - 1)
    return basis


def build_delta_D(Xs: list[np.ndarray]) -> np.ndarray:
    N = Xs[0].shape[0]
    In = np.eye(N, dtype=np.complex128)
    D = np.zeros((N * N, N * N), dtype=np.complex128)
    for X in Xs:
        adX = np.kron(X, In) - np.kron(In, X.T)
        D += adX @ adX
    return D


def build_40_DM(mod40: dict, Hs: list[np.ndarray], Ls: list[np.ndarray]) -> np.ndarray:
    N = Hs[0].shape[0]
    In = np.eye(N, dtype=np.complex128)
    D = np.zeros((4 * N * N, 4 * N * N), dtype=np.complex128)
    for (_, w), H in zip(mod40["H_words"], Hs):
        D += np.kron(w, np.kron(H, In) + np.kron(In, H.T))
    for (_, w), L in zip(mod40["L_words"], Ls):
        D += np.kron(w, np.kron(L, In) - np.kron(In, L.T))
    return D


# ---------------------------------------------------------------------------
# Theorem 2.1 verification
# ---------------------------------------------------------------------------
def verify_theorem_21(checks: list[dict]) -> dict:
    def record(cid: str, desc: str, exp, act, tol, ok: bool) -> None:
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: expected={exp}, actual={act}")

    # 1. All 14 Barrett signatures (1 <= p+q <= 4) involution flat-spectrum classification at N=2, 4, 6
    sig_rows = []
    pure_sigs = []
    mixed_sigs = []
    max_mixed_flat_err = 0.0
    for tot in range(1, 5):
        for p in range(tot, -1, -1):
            q = tot - p
            mod = clifford_module(p, q)
            nH, nL = len(mod["H_words"]), len(mod["L_words"])
            dV = mod["d_V"]
            is_mixed = (nH >= 1 and nL >= 1)
            errs_by_N = {}
            ratios_by_N = {}
            nzero_N4 = 0
            for N in (2, 4, 6):
                Q = np.diag([1.0] * (N // 2) + [-1.0] * (N // 2)).astype(np.complex128)
                In = np.eye(N, dtype=np.complex128)
                AQ = np.kron(Q, In) + np.kron(In, Q.T)
                CQ = np.kron(Q, In) - np.kron(In, Q.T)
                D = np.zeros((dV * N * N, dV * N * N), dtype=np.complex128)
                if nH > 0:
                    D += np.kron(mod["H_words"][0][1], 0.5 * AQ)
                if nL > 0:
                    D += np.kron(mod["L_words"][0][1], 0.5 * CQ)
                ev2 = np.linalg.eigvalsh(D @ D)
                t2 = float(ev2.mean())
                t4 = float((ev2**2).mean())
                flat_err = float(np.max(np.abs(ev2 - 1.0)))
                errs_by_N[f"N{N}"] = _num(flat_err)
                ratios_by_N[f"N{N}"] = _num(t4 / (t2 * t2))
                if N == 4:
                    nzero_N4 = int(np.sum(ev2 < 1e-12))
                if is_mixed:
                    max_mixed_flat_err = max(max_mixed_flat_err, flat_err)
            # Check Delta_D zero-mode count on the abelian involution at N=4 (exact N^2/2 = 8!)
            Q4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)
            del_ev = np.linalg.eigvalsh(build_delta_D([0.5 * Q4]))
            del_zeros_N4 = int(np.sum(del_ev < 1e-12))
            _check(del_zeros_N4 == 8)  # N^2 / 2
            row = {
                "signature": f"({p},{q})",
                "d_V": dV,
                "n_H": nH,
                "n_L": nL,
                "class": "mixed_HL" if is_mixed else ("pure_H" if nH > 0 else "pure_L"),
                "admits_flat_involution_D2_eq_I": is_mixed,
                "involution_flat_err": errs_by_N,
                "involution_tau4_over_tau2_sq": ratios_by_N,
                "involution_n_zero_N4": nzero_N4,
                "delta_D_zero_modes_N4": del_zeros_N4,
            }
            sig_rows.append(row)
            if is_mixed:
                mixed_sigs.append(f"({p},{q})")
            else:
                pure_sigs.append(f"({p},{q})")

    # Also verify full multi-generator (h, l) in S^3 x S^3 family on 4D (4,0) and (0,4) at N=4:
    rng = np.random.default_rng(2026)
    mod40 = clifford_module(4, 0)
    mod04 = clifford_module(0, 4)
    s3xs3_max_err = 0.0
    Q4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)
    for mod_4d in (mod40, mod04):
        for _ in range(5):
            hv = rng.normal(size=4); hv /= np.linalg.norm(hv)
            lv = rng.normal(size=4); lv /= np.linalg.norm(lv)
            Hs = [0.5 * hv[a] * Q4 for a in range(4)]
            Ls = [0.5 * lv[b] * Q4 for b in range(4)]
            D4 = build_40_DM(mod_4d, Hs, Ls)
            ev2 = np.linalg.eigvalsh(D4 @ D4)
            s3xs3_max_err = max(s3xs3_max_err, float(np.max(np.abs(ev2 - 1.0))))
    record("thm21_14_sig_dichotomy",
           "Exact 10 mixed vs 4 pure flat-spectrum dichotomy across all 14 signatures (N=2,4,6) & S^3xS^3 4D family",
           {"mixed": 10, "pure": 4, "max_err_lt": 1e-13},
           {"mixed": len(mixed_sigs), "pure": len(pure_sigs), "max_err": _num(max(max_mixed_flat_err, s3xs3_max_err))},
           1e-13,
           len(mixed_sigs) == 10 and len(pure_sigs) == 4 and max(max_mixed_flat_err, s3xs3_max_err) < 1e-13)

    # 1b. Exact Parallelogram S^1-Circle Flat-Spectrum Theorem across ALL 5 four-dimensional signatures
    #     (4,0), (3,1), (2,2), (1,3), (0,4) for all N=2..7 (30 cases total)!
    import itertools
    s1_4d_rows = []
    max_s1_err = 0.0
    for p in range(4, -1, -1):
        q = 4 - p
        mod4 = clifford_module(p, q)
        Hw = [w for _, w in mod4["H_words"]]
        Lw = [w for _, w in mod4["L_words"]]
        # Find exact matching anticommuting pair (i1,i2) in H and (j1,j2) in L
        matched_quad = None
        N_find = 3
        th3 = 2.0 * math.pi * np.arange(N_find) / N_find
        c3, s3_v = 0.5 * np.cos(th3), 0.5 * np.sin(th3)
        I3 = np.eye(N_find, dtype=np.complex128)
        Ac3 = np.kron(np.diag(c3), I3) + np.kron(I3, np.diag(c3))
        As3 = np.kron(np.diag(s3_v), I3) + np.kron(I3, np.diag(s3_v))
        Cc3 = np.kron(np.diag(c3), I3) - np.kron(I3, np.diag(c3))
        Cs3 = np.kron(np.diag(s3_v), I3) - np.kron(I3, np.diag(s3_v))
        for i1, i2 in itertools.combinations(range(len(Hw)), 2):
            if np.max(np.abs(Hw[i1] @ Hw[i2] + Hw[i2] @ Hw[i1])) > 1e-10:
                continue
            for j1, j2 in itertools.permutations(range(len(Lw)), 2):
                if np.max(np.abs(Lw[j1] @ Lw[j2] + Lw[j2] @ Lw[j1])) > 1e-10:
                    continue
                for sg0, sg1 in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
                    D3 = np.kron(Hw[i1], Ac3) + np.kron(Hw[i2], As3) + np.kron(Lw[j1], sg0 * Cs3) + np.kron(Lw[j2], sg1 * Cc3)
                    err3 = float(np.max(np.abs(np.linalg.eigvalsh(D3 @ D3) - 1.0)))
                    if err3 < 1e-12:
                        matched_quad = (i1, i2, j1, j2, sg0, sg1)
                        break
                if matched_quad:
                    break
            if matched_quad:
                break
        _check(matched_quad is not None, f"Failed to find S^1 parallelogram quad for ({p},{q})")
        i1, i2, j1, j2, sg0, sg1 = matched_quad
        Ns_test = (2, 3, 4, 5, 6, 7)
        errs_s1 = {}
        zeros_s1 = {}
        for N_s in Ns_test:
            th = 2.0 * math.pi * np.arange(N_s) / N_s
            cv, sv = 0.5 * np.cos(th), 0.5 * np.sin(th)
            Ins = np.eye(N_s, dtype=np.complex128)
            Dc = np.diag(cv).astype(np.complex128)
            Ds = np.diag(sv).astype(np.complex128)
            Ac = np.kron(Dc, Ins) + np.kron(Ins, Dc)
            As = np.kron(Ds, Ins) + np.kron(Ins, Ds)
            Cc = np.kron(Dc, Ins) - np.kron(Ins, Dc)
            Cs = np.kron(Ds, Ins) - np.kron(Ins, Ds)
            D_s1 = np.kron(Hw[i1], Ac) + np.kron(Hw[i2], As) + np.kron(Lw[j1], sg0 * Cs) + np.kron(Lw[j2], sg1 * Cc)
            err_s = float(np.max(np.abs(np.linalg.eigvalsh(D_s1 @ D_s1) - 1.0)))
            max_s1_err = max(max_s1_err, err_s)
            del_s1 = np.linalg.eigvalsh(build_delta_D([Dc, Ds, sg0 * Ds, sg1 * Dc]))
            nz_s1 = int(np.sum(del_s1 < 1e-12))
            _check(nz_s1 == N_s)  # Exact Cartan zero-mode count = N!
            errs_s1[f"N{N_s}"] = _num(err_s)
            zeros_s1[f"N{N_s}"] = nz_s1
        s1_4d_rows.append({"signature": f"({p},{q})", "max_errs": errs_s1, "delta_D_zero_modes": zeros_s1})

    record("thm21_4d_S1_parallelogram_all_N",
           "Exact Parallelogram S^1-Circle flat vacuum D_M^2=I across all five 4D signatures for all N=2..7 (30 cases; dim ker Delta_D = N)",
           {"count_4d_sigs": 5, "total_cases": 30, "max_err_lt": 1e-13},
           {"count_4d_sigs": len(s1_4d_rows), "total_cases": sum(len(r["max_errs"]) for r in s1_4d_rows), "max_err": _num(max_s1_err)},
           1e-13,
           len(s1_4d_rows) == 5 and sum(len(r["max_errs"]) for r in s1_4d_rows) == 30 and max_s1_err < 1e-13)

    # 1c. Exact Non-Abelian 2-Colored Cl(2) Block-Reducible Flat Vacuum across ALL FIVE 4D signatures for even N=2,4,6!
    # Choosing (W1,W2) in H_words and (Wp1,Wp2) in L_words with {W1,W2}={Wp1,Wp2}={W1,Wp1}={W2,Wp2}=0,
    # [W1,Wp2]=[W2,Wp1]=0, and W1*W2 + s*Wp1*Wp2 = 0 (s in {+1,-1}), setting
    # Q1 = diag_r(0.5 cos(a_r) U_r S1 U_r^dag), Q2 = diag_r(0.5 sin(a_r) U_r S2 U_r^dag) (r=1..N/2)
    # gives exact D_M^2 = I_{4N^2} with non-abelian C_all > 0 and exact dim ker Delta_D = N/2!
    cl2_4d_rows = []
    max_cl2_err = 0.0
    rng_cl2 = np.random.default_rng(1302)
    for p, q in ((4, 0), (3, 1), (2, 2), (1, 3), (0, 4)):
        mod = clifford_module(p, q)
        Hw = [w for _, w in mod["H_words"]]
        Lw = [w for _, w in mod["L_words"]]
        quartet = None
        for a1 in range(len(Hw)):
            for a2 in range(a1 + 1, len(Hw)):
                W1, W2 = Hw[a1], Hw[a2]
                if np.max(np.abs(W1 @ W2 + W2 @ W1)) > 1e-10:
                    continue
                for b1 in range(len(Lw)):
                    for b2 in range(len(Lw)):
                        if b1 == b2:
                            continue
                        Wp1, Wp2 = Lw[b1], Lw[b2]
                        if np.max(np.abs(Wp1 @ Wp2 + Wp2 @ Wp1)) > 1e-10:
                            continue
                        if np.max(np.abs(W1 @ Wp1 + Wp1 @ W1)) > 1e-10 or np.max(np.abs(W2 @ Wp2 + Wp2 @ W2)) > 1e-10:
                            continue
                        if np.max(np.abs(W1 @ Wp2 - Wp2 @ W1)) > 1e-10 or np.max(np.abs(W2 @ Wp1 - Wp1 @ W2)) > 1e-10:
                            continue
                        for s in (1.0, -1.0):
                            if np.max(np.abs(W1 @ W2 + s * (Wp1 @ Wp2))) < 1e-10:
                                quartet = (W1, W2, Wp1, Wp2, s)
                                break
                        if quartet:
                            break
                    if quartet:
                        break
                if quartet:
                    break
            if quartet:
                break
        _check(quartet is not None, f"Missing Cl(2) quartet on ({p},{q})")
        W1, W2, Wp1, Wp2, s = quartet
        # Verify exact algebraic sum-cancellation identity: s * W1 @ Wp2 == W2 @ Wp1
        _check(np.max(np.abs(s * (W1 @ Wp2) - (W2 @ Wp1))) < 1e-12)
        errs_c = {}
        zeros_c = {}
        comm_c = {}
        for N_c in (2, 4, 6):
            k_blk = N_c // 2
            Q1 = np.zeros((N_c, N_c), dtype=np.complex128)
            Q2 = np.zeros((N_c, N_c), dtype=np.complex128)
            for r_b in range(k_blk):
                al = 0.3 + 0.45 * r_b
                U_b, _ = np.linalg.qr(rng_cl2.normal(size=(2, 2)) + 1j * rng_cl2.normal(size=(2, 2)))
                Q1[2 * r_b:2 * r_b + 2, 2 * r_b:2 * r_b + 2] = 0.5 * math.cos(al) * (U_b @ S1 @ U_b.conj().T)
                Q2[2 * r_b:2 * r_b + 2, 2 * r_b:2 * r_b + 2] = 0.5 * math.sin(al) * (U_b @ S2 @ U_b.conj().T)
            Inc = np.eye(N_c, dtype=np.complex128)
            D_c = (np.kron(W1, np.kron(Q1, Inc) + np.kron(Inc, Q1.T))
                   + np.kron(W2, np.kron(Q2, Inc) + np.kron(Inc, Q2.T))
                   + np.kron(Wp1, np.kron(Q1, Inc) - np.kron(Inc, Q1.T))
                   + np.kron(Wp2, s * (np.kron(Q2, Inc) - np.kron(Inc, Q2.T))))
            err_c = float(np.max(np.abs(np.linalg.eigvalsh(D_c @ D_c) - 1.0)))
            max_cl2_err = max(max_cl2_err, err_c)
            Xs_c = [Q1, Q2, Q1, s * Q2]
            del_c = np.linalg.eigvalsh(build_delta_D(Xs_c))
            nz_c = int(np.sum(del_c < 1e-11))
            _check(nz_c == k_blk)
            n2_c = sum(float(np.sum(np.abs(X)**2)) for X in Xs_c)
            c2_c = sum(float(np.sum(np.abs(Xs_c[i] @ Xs_c[j] - Xs_c[j] @ Xs_c[i])**2)) for i in range(4) for j in range(i + 1, 4))
            errs_c[f"N{N_c}"] = _num(err_c)
            zeros_c[f"N{N_c}"] = nz_c
            comm_c[f"N{N_c}"] = _num(c2_c / (n2_c**2), 6)
        cl2_4d_rows.append({"signature": f"({p},{q})", "max_errs": errs_c, "delta_D_zero_modes": zeros_c, "C_comm": comm_c})

    # Verify exact mixed-term sum cancellation on Cl(2): {A1,C2}(Y) != 0 individually, while {A1,C2}+{A2,C1} = 2 ad_{{Q1,Q2}} = 0!
    indiv_rem = np.linalg.norm(
        (S1 @ (S2 @ S3 - S3 @ S2) + (S2 @ S3 - S3 @ S2) @ S1)
        + (S2 @ (S1 @ S3 + S3 @ S1) - (S1 @ S3 + S3 @ S1) @ S2)
    )
    sum_rem = np.linalg.norm(
        (S1 @ (S2 @ S3 - S3 @ S2) + (S2 @ S3 - S3 @ S2) @ S1)
        + (S2 @ (S1 @ S3 + S3 @ S1) - (S1 @ S3 + S3 @ S1) @ S2)
        + (S2 @ (S1 @ S3 - S3 @ S1) + (S1 @ S3 - S3 @ S1) @ S2)
        + (S1 @ (S2 @ S3 + S3 @ S2) - (S2 @ S3 + S3 @ S2) @ S1)
    )
    _check(indiv_rem > 3.9 and sum_rem < 1e-14)

    record("thm21_4d_Cl2_nonabelian_block_flat",
           "Exact Non-Abelian 2-colored Cl(2) block-reducible flat vacuum D_M^2=I across all five 4D signatures for N=2,4,6 (dim ker Delta_D = N/2; exact sum cancellation)",
           {"count_4d_sigs": 5, "max_err_lt": 1e-13},
           {"count_4d_sigs": len(cl2_4d_rows), "max_err": _num(max_cl2_err), "mixed_sum_rem": _num(sum_rem)},
           1e-13,
           len(cl2_4d_rows) == 5 and max_cl2_err < 1e-13 and sum_rem < 1e-13)

    # 1d. Rank-1 mixed odd-N nuances:
    # (i) Exact (1,1) identity [A_H, C_L] = A_{[H,L]} (forcing [H,L]=0 => even N only);
    # (ii) Explicit (2,1) N=3 multi-matrix abelian example exceeding 4/5: H1=L1=diag(1,-1,0), H2=(sqrt(2)/3)*diag(1,1,-2) => E = 8/9;
    # (iii) (3,0) and (0,3) have central scalar minority word => equal-amplitude Q_odd gives E = 2/3 at N=3!
    H_r = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); H_r = 0.5 * (H_r + H_r.conj().T)
    L_r = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); L_r = 0.5 * (L_r + L_r.conj().T)
    Y_r = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    lhs_11 = (H_r @ (L_r @ Y_r - Y_r @ L_r) + (L_r @ Y_r - Y_r @ L_r) @ H_r) - (L_r @ (H_r @ Y_r + Y_r @ H_r) - (H_r @ Y_r + Y_r @ H_r) @ L_r)
    comm_HL = H_r @ L_r - L_r @ H_r
    rhs_11 = comm_HL @ Y_r + Y_r @ comm_HL
    err_11_id = float(np.linalg.norm(lhs_11 - rhs_11))
    # (2,1) N=3 multi-matrix abelian construction (3 mutually anticommuting words: 2 H-words, 1 L-word)
    mod21 = clifford_module(2, 1)
    h21 = [w for _, w in mod21["H_words"]]
    l21 = [w for _, w in mod21["L_words"]]
    # Find 2 anticommuting H-words that both anticommute with the sole L-word
    W_L21 = l21[0]
    anti_H21 = [w for w in h21 if np.max(np.abs(w @ W_L21 + W_L21 @ w)) < 1e-10]
    W_H1_21, W_H2_21 = None, None
    for i_a in range(len(anti_H21)):
        for i_b in range(i_a + 1, len(anti_H21)):
            if np.max(np.abs(anti_H21[i_a] @ anti_H21[i_b] + anti_H21[i_b] @ anti_H21[i_a])) < 1e-10:
                W_H1_21, W_H2_21 = anti_H21[i_a], anti_H21[i_b]
                break
        if W_H1_21 is not None:
            break
    _check(W_H1_21 is not None)
    I3c = np.eye(3, dtype=np.complex128)
    D1_21 = np.diag([1.0, -1.0, 0.0]).astype(np.complex128)
    D2_21 = (math.sqrt(2.0) / 3.0) * np.diag([1.0, 1.0, -2.0]).astype(np.complex128)
    DM_21_cex = (np.kron(W_H1_21, np.kron(D1_21, I3c) + np.kron(I3c, D1_21))
                 + np.kron(W_H2_21, np.kron(D2_21, I3c) + np.kron(I3c, D2_21))
                 + np.kron(W_L21, np.kron(D1_21, I3c) - np.kron(I3c, D1_21)))
    ev_21 = np.linalg.eigvalsh(DM_21_cex @ DM_21_cex)
    E_21_N3 = float(ev_21.mean()**2 / (ev_21**2).mean())
    # (3,0) and (0,3) equal-amplitude Q_odd at N=3 (minority word is central scalar, so commutes with majority word!)
    Q_odd3 = np.diag([1.0, 1.0, -2.0]).astype(np.complex128)
    E_30_03_raw = {}
    for p_c, q_c in ((3, 0), (0, 3)):
        mc = clifford_module(p_c, q_c)
        Wh_c = mc["H_words"][0][1]
        Wl_c = mc["L_words"][0][1]
        # Verify minority word is scalar (commutes with all majority words)
        Dc3 = np.kron(Wh_c, np.kron(Q_odd3, I3c) + np.kron(I3c, Q_odd3)) + np.kron(Wl_c, np.kron(Q_odd3, I3c) - np.kron(I3c, Q_odd3))
        ev_c3 = np.linalg.eigvalsh(Dc3 @ Dc3)
        E_30_03_raw[f"({p_c},{q_c})"] = float(ev_c3.mean()**2 / (ev_c3**2).mean())
    E_30_03 = {k: _num(v, 8) for k, v in E_30_03_raw.items()}

    record("thm21_rank1_odd_N_nuances",
           "Exact (1,1) [A_H,C_L]=A_{[H,L]} identity, (2,1) N=3 multi-matrix abelian E=8/9 > 4/5, and (3,0)/(0,3) central-word Q_odd E=2/3",
           {"err_11_lt": 1e-13, "E_21_N3": _num(8.0 / 9.0, 8), "E_30_03": _num(2.0 / 3.0, 8)},
           {"err_11": _num(err_11_id), "E_21_N3": _num(E_21_N3, 8), "E_30_03": E_30_03},
           1e-12,
           err_11_id < 1e-13 and abs(E_21_N3 - 8.0 / 9.0) < 1e-12
           and all(abs(v - 2.0 / 3.0) < 1e-12 for v in E_30_03_raw.values()))

    # 1e. Verify Clifford-word trace-orthonormality across all 5 rank-1 mixed signatures and (4,0)/(0,4)
    #     (underpinning the unconditional Gram identity sum H_a x H_a^T = sum L_b x L_b^T and (4,0)/(0,4) rank<=2 proof)
    gram_sigs = [(1, 1), (3, 0), (2, 1), (1, 2), (0, 3), (4, 0), (0, 4)]
    max_gram_ortho_err = 0.0
    for pg, qg in gram_sigs:
        mg = clifford_module(pg, qg)
        words_g = [w for _, w in mg["H_words"]] + [w for _, w in mg["L_words"]]
        nw = len(words_g)
        G_w = np.zeros((nw, nw), dtype=np.complex128)
        for ia in range(nw):
            for ib in range(nw):
                G_w[ia, ib] = np.trace(words_g[ia] @ words_g[ib]) / float(mg["d_V"])
        max_gram_ortho_err = max(max_gram_ortho_err, float(np.max(np.abs(G_w - np.eye(nw)))))
    record("thm21_gram_word_orthonormality",
           "Hermitianized Clifford words are trace-orthonormal across all 5 rank-1 mixed signatures and (4,0)/(0,4)",
           0.0, {"signatures_checked": len(gram_sigs), "max_gram_err": _num(max_gram_ortho_err)}, 1e-14,
           max_gram_ortho_err < 1e-14)

    # 2. Pure-type (2,0) 10-start local BFGS check (observed upper bounds on infimum; analytic proof rules out E=1)
    pure20_mins = {}
    for N_t in (2, 3, 4):
        B0 = herm_traceless_basis(N_t)
        dim0 = len(B0)
        In = np.eye(N_t, dtype=np.complex128)
        def obj_20(v: np.ndarray) -> float:
            H1 = sum(v[i] * B0[i] for i in range(dim0))
            H2 = sum(v[dim0 + i] * B0[i] for i in range(dim0))
            D = np.kron(S1, np.kron(H1, In) + np.kron(In, H1.T)) + np.kron(S2, np.kron(H2, In) + np.kron(In, H2.T))
            e2 = np.linalg.eigvalsh(D @ D)
            m = float(e2.mean())
            if m < 1e-15:
                return 10.0
            return float((e2**2).mean() / (m * m))
        best = 10.0
        for _ in range(10):
            v0 = rng.normal(size=2 * dim0)
            res = optimize.minimize(obj_20, v0, method="BFGS", options={"maxiter": 150})
            best = min(best, float(res.fun))
        pure20_mins[f"N{N_t}"] = _num(best, 8)
    record("thm21_pure20_local_bfgs_check",
           "10-start local BFGS upper bounds on traceless (2,0) tau4/tau2^2 (>1.999 at N=2, >1.499 at N=3,4; analytic obstruction proves >1)",
           {"N2_gt": 1.999, "N3_N4_gt": 1.499}, pure20_mins, 1e-3,
           pure20_mins["N2"] > 1.999 and pure20_mins["N3"] > 1.499 and pure20_mins["N4"] > 1.499)

    # 3. SymPy exact universal Weyl efficiency law E_d = 1 - 4/(d+2)^2 & odd-N frustration E_odd(N) = (N^2-1)/(N^2+1)
    d_sym, u_sym, N_sym, r_sym = sp.symbols("d u N r", positive=True)
    int_0 = sp.integrate(u_sym**(d_sym - 1), (u_sym, 0, 1))
    int_2 = sp.integrate(u_sym**(d_sym + 1), (u_sym, 0, 1))
    int_4 = sp.integrate(u_sym**(d_sym + 3), (u_sym, 0, 1))
    E_d_expr = sp.simplify(int_2**2 / (int_0 * int_4))
    E_d_target = sp.simplify(1 - 4 / (d_sym + 2)**2)
    _check(sp.simplify(E_d_expr - E_d_target) == 0)

    # Exact odd-N frustration proof in SymPy:
    # Q = diag(m,...,m [k times], -k,...,-k [m times]) with k=(N+1)/2, m=(N-1)/2, Tr(Q) = k*m - m*k = 0!
    # Eigenvalues of {Q,.}^2: k^2 copies of (2m)^2, m^2 copies of (2k)^2, 2km copies of (m-k)^2 = 1.
    # Eigenvalues of [Q,.]^2: k^2+m^2 copies of 0, 2km copies of (k+m)^2 = N^2.
    # With {wH, wL} = 0 (anti-commuting pair, e.g. idx 0 and idx 7 in (4,0)), D^2 = {Q,.}^2 + r * [Q,.]^2 (r = l^2/h^2):
    k_s = (N_sym + 1) / 2
    m_s = (N_sym - 1) / 2
    e_kk = 4 * m_s**2
    e_mm = 4 * k_s**2
    e_km = (m_s - k_s)**2 + r_sym * (k_s + m_s)**2
    t2_odd = sp.simplify((k_s**2 * e_kk + m_s**2 * e_mm + 2 * k_s * m_s * e_km) / N_sym**2)
    t4_odd = sp.simplify((k_s**2 * e_kk**2 + m_s**2 * e_mm**2 + 2 * k_s * m_s * e_km**2) / N_sym**2)
    ratio_odd_r = sp.simplify(t4_odd / t2_odd**2)
    dr_ratio = sp.simplify(sp.diff(ratio_odd_r, r_sym))
    r_opt = sp.solve(sp.Eq(dr_ratio, 0), r_sym)[0]
    ratio_opt = sp.simplify(ratio_odd_r.subs(r_sym, r_opt))
    E_odd_opt = sp.simplify(1 / ratio_opt)
    _check(sp.simplify(E_odd_opt - (N_sym**2 - 1) / (N_sym**2 + 1)) == 0)
    _check(sp.simplify(r_opt - 1) == 0)

    # Compare finite-size Truncated Round S^2 (lambda=+/-k, deg 2k per sign => 4k total) and
    # Truncated Round S^4 (Camporesi-Higuchi lambda=+-(n+2), deg 4*C(n+3,3) per sign => 4/3*(n+1)(n+2)(n+3) total)
    s2_rows = []
    for N_f in (4, 8, 20, 50):
        ks = np.arange(1, N_f + 1, dtype=np.float64)
        degs = 4.0 * ks
        t0 = degs.sum()
        t2 = np.sum(degs * ks**2) / t0
        t4 = np.sum(degs * ks**4) / t0
        s2_rows.append({"N_cut": N_f, "efficiency": _num(t2 * t2 / t4, 8), "weyl_limit_d2": 0.75})

    s4_rows = []
    for L_f in (4, 10, 30, 60):
        ns = np.arange(0, L_f + 1, dtype=np.float64)
        lams = ns + 2.0
        degs = (4.0 / 3.0) * (ns + 1.0) * (ns + 2.0) * (ns + 3.0)
        t0 = degs.sum()
        t2 = np.sum(degs * lams**2) / t0
        t4 = np.sum(degs * lams**4) / t0
        s4_rows.append({"L_max": L_f, "efficiency": _num(t2 * t2 / t4, 8), "weyl_limit_d4": _num(8.0 / 9.0, 8)})

    odd_rows = []
    for N_o in (3, 5, 7, 9):
        k_o = (N_o + 1) // 2
        m_o = (N_o - 1) // 2
        Q_o = np.diag([float(m_o)] * k_o + [float(-k_o)] * m_o).astype(np.complex128)
        del_o = np.linalg.eigvalsh(build_delta_D([Q_o, Q_o]))
        nz_o = int(np.sum(del_o < 1e-11))
        _check(nz_o == k_o * k_o + m_o * m_o)
        E_val = (N_o**2 - 1) / (N_o**2 + 1)
        odd_rows.append({
            "N": N_o,
            "r_opt_l2_over_h2": 1.0,
            "tau4_over_tau2_sq": _num((N_o**2 + 1) / (N_o**2 - 1), 8),
            "efficiency": _num(E_val, 8),
            "delta_D_zero_modes": nz_o,
            "beats_4d_weyl_8_over_9": bool(E_val > 8.0 / 9.0),
        })

    record("thm21_sympy_weyl_and_odd_N",
           "SymPy asymptotic Weyl law E_d = 1 - 4/(d+2)^2 (vs truncated round S^2_50 <1e-3 & S^4_60 <5e-3) and proportional odd-N ansatz E_odd(N) = (N^2-1)/(N^2+1)",
           {"S2_err_lt": 1e-3, "S4_err_lt": 5e-3},
           {"E_d": str(E_d_target), "E_odd": str(E_odd_opt), "r_opt": str(r_opt),
            "S2_N50": s2_rows[-1]["efficiency"], "S4_L60": s4_rows[-1]["efficiency"],
            "odd_zeros_3_5_7_9": [r["delta_D_zero_modes"] for r in odd_rows]},
           {"S2_err_lt": 1e-3, "S4_err_lt": 5e-3},
           abs(s2_rows[-1]["efficiency"] - 0.75) < 1e-3 and abs(s4_rows[-1]["efficiency"] - 8.0 / 9.0) < 5e-3)

    # 4. Exact non-abelian Clifford involution escape at N=4 vs abelian two-point involution crystal!
    # Take the 4 Euclidean 4x4 gamma matrices Gamma_a (mutually anticommuting traceless involutions, {Gamma_a, Gamma_b}=2 delta_{ab} I_4)
    # Note: on M_4(C), compare 4-gamma Clifford tuple H_a = 0.5*Gamma_a, L_b = 0 (projected from 5-matrix fuzzy S^4) vs H_a = h_a*Gamma_a, L_b = l_b*Gamma_b,
    # vs abelian H_a = h_a*Q, L_b = l_b*Q!
    # Also construct exact pair of NON-COMMUTING involutions (Q1, Q2) on N=4 with [Q1, Q2] != 0!
    G1 = np.kron(S1, I2); G2 = np.kron(S2, I2); G3 = np.kron(S3, S1); G4 = np.kron(S3, S2)
    G_all = [G1, G2, G3, G4]
    def inspect_40_config(name: str, Hs: list[np.ndarray], Ls: list[np.ndarray]) -> dict:
        D = build_40_DM(mod40, Hs, Ls)
        ev2 = np.linalg.eigvalsh(D @ D)
        t2 = float(ev2.mean())
        t4 = float((ev2**2).mean())
        Xs = Hs + Ls
        del_ev = np.maximum(np.linalg.eigvalsh(build_delta_D(Xs)), 0.0)
        tot_n2 = sum(float(np.sum(np.abs(X)**2)) for X in Xs)
        comm2 = sum(float(np.sum(np.abs(Xs[a] @ Xs[b] - Xs[b] @ Xs[a])**2))
                    for a in range(8) for b in range(a + 1, 8))
        n_del_zero = int(np.sum(del_ev < 1e-11))
        # Normalize to unit tau2 so lam1(Delta_D) is dimensionless!
        scale2 = t2
        return {
            "name": name,
            "tau4_over_tau2_sq": _num(t4 / (t2 * t2), 8),
            "efficiency": _num(t2 * t2 / t4, 8),
            "C_comm": _num(comm2 / (tot_n2**2), 8),
            "delta_D_zero_modes": n_del_zero,
            "delta_D_min_nonzero_normed": _num(float(del_ev[n_del_zero]) / scale2, 8) if n_del_zero < len(del_ev) else 0.0,
            "min_DM2_over_tau2": _num(float(ev2.min()) / scale2, 8),
            "Tr_log_0p05_plus_Delta_unit_tau2": _num(float(np.sum(np.log(0.05 + del_ev / scale2))), 8),
        }

    # Test 4 explicit N=4 (4,0) configurations:
    # (a) Abelian two-point involution: H_1 = Q/2, L_4 = Q/2 (dim ker Delta_D = 8 = N^2/2, E = 1)
    Z4 = np.zeros((4, 4), dtype=np.complex128)
    cfg_abel = inspect_40_config("Abelian_2pt_involution", [0.5 * Q4, Z4, Z4, Z4], [Z4, Z4, Z4, 0.5 * Q4])
    # (a2) Abelian parallelogram S^1_4 regular square (dim ker Delta_D = 4 = N, E = 1)
    Dc4 = np.diag([0.5, 0.0, -0.5, 0.0]).astype(np.complex128)
    Ds4 = np.diag([0.0, 0.5, 0.0, -0.5]).astype(np.complex128)
    # In mod40: H_words are (0,), (1,), (2,), (3,); L_words are (1,2,3)[idx 3], (0,2,3)[idx 2], (0,1,3)[idx 1], (0,1,2)[idx 0] -> find signs
    # Actually let's use exact quartet found in 1b/1c for (4,0):
    mod40_hw = [w for _, w in mod40["H_words"]]
    mod40_lw = [w for _, w in mod40["L_words"]]
    q_s1_40 = None
    for j1 in range(4):
        for j2 in range(4):
            if j1 == j2: continue
            if np.max(np.abs(mod40_hw[0] @ mod40_lw[j1] + mod40_lw[j1] @ mod40_hw[0])) < 1e-10 and np.max(np.abs(mod40_hw[1] @ mod40_lw[j2] + mod40_lw[j2] @ mod40_hw[1])) < 1e-10:
                if np.max(np.abs(mod40_hw[0] @ mod40_lw[j2] - mod40_lw[j2] @ mod40_hw[0])) < 1e-10:
                    s_40 = 1.0 if np.max(np.abs(mod40_hw[0] @ mod40_hw[1] + mod40_lw[j1] @ mod40_lw[j2])) < 1e-10 else -1.0
                    q_s1_40 = (j1, j2, s_40)
                    break
        if q_s1_40: break
    j1_40, j2_40, s_40 = q_s1_40
    # Wait: for S^1_4, L_{j1} = Ds4, L_{j2} = s' Dc4 where H0 L_{j2} + H1 L_{j1} cross term cancels:
    # W0 W'_{j2} + s' W1 W'_{j1} = 0? Let's pick exact sign giving err < 1e-13!
    Ls_s1 = [Z4] * 4
    for s_try in (1.0, -1.0):
        Ls_tmp = [Z4] * 4
        Ls_tmp[j1_40] = Ds4
        Ls_tmp[j2_40] = s_try * Dc4
        D_tmp = build_40_DM(mod40, [Dc4, Ds4, Z4, Z4], Ls_tmp)
        if float(np.max(np.abs(np.linalg.eigvalsh(D_tmp @ D_tmp) - 1.0))) < 1e-12:
            Ls_s1 = Ls_tmp
            break
    cfg_s1_4 = inspect_40_config("Abelian_S1_square_N4", [Dc4, Ds4, Z4, Z4], Ls_s1)
    # (a3) Non-abelian 2-colored Cl(2) block-reducible (2x2 oplus 2x2) flat vacuum (dim ker Delta_D = 2 = N/2, E = 1, C > 0!)
    Q1_blk = np.zeros((4, 4), dtype=np.complex128)
    Q2_blk = np.zeros((4, 4), dtype=np.complex128)
    Q1_blk[:2, :2] = 0.5 * math.cos(0.4) * S1
    Q2_blk[:2, :2] = 0.5 * math.sin(0.4) * S2
    Q1_blk[2:, 2:] = 0.5 * math.cos(1.1) * S1
    Q2_blk[2:, 2:] = 0.5 * math.sin(1.1) * S2
    Ls_cl2 = [Z4] * 4
    Ls_cl2[j1_40] = Q1_blk
    Ls_cl2[j2_40] = s_40 * Q2_blk
    cfg_cl2_blk = inspect_40_config("Nonabelian_Cl2_block_2x2", [Q1_blk, Q2_blk, Z4, Z4], Ls_cl2)
    _check(abs(cfg_s1_4["efficiency"] - 1.0) < 1e-12 and cfg_s1_4["delta_D_zero_modes"] == 4)
    _check(abs(cfg_cl2_blk["efficiency"] - 1.0) < 1e-12 and cfg_cl2_blk["delta_D_zero_modes"] == 2)
    # (b) Two-involution anti-commuting pair: H_1 = G1/2, L_4 = G2/2 (non-flat, E = 0.5)
    cfg_pair = inspect_40_config("Nonabelian_G1_G2_pair", [0.5 * G1, Z4, Z4, Z4], [Z4, Z4, Z4, 0.5 * G2])
    # (c) 4-gamma Clifford tuple (pure H-type 4 gammas, projected from 5-matrix fuzzy S^4): H_a = G_a / 2, L_b = 0
    cfg_fs4_H = inspect_40_config("Four_Gamma_Clifford_4H", [0.5 * g for g in G_all], [Z4] * 4)
    # (d) Full 8-matrix Clifford-coupled (H_a = G_a/2, L_b = G_b/2, matching anticommuting index 7-a!)
    cfg_fs4_HL = inspect_40_config("Clifford_4H_4L_matched", [0.5 * g for g in G_all], [0.5 * g for g in reversed(G_all)])
    # (e) Orthogonal Clifford pair with COMMUTING words: H_1=G1/2, H_2=G2/2, L_1=G3/2, L_2=G4/2!
    cfg_cl4 = inspect_40_config("Clifford_G1G2_G3G4", [0.5 * G1, 0.5 * G2, Z4, Z4], [0.5 * G3, 0.5 * G4, Z4, Z4])
    escape_configs = [cfg_abel, cfg_s1_4, cfg_cl2_blk, cfg_pair, cfg_fs4_H, cfg_fs4_HL, cfg_cl4]
    # Verify exact 8 -> 4 -> 2 -> 1 Delta_D zero-mode hierarchy across the 4 strata!
    record("thm21_nonabelian_irreducibility_gap",
           "Exact N=4 Delta_D zero-mode hierarchy: 8 (2-pt) -> 4 (S^1_4) -> 2 (Cl(2) block) -> 1 (irreducible 4-gamma Clifford)",
           {"abel_zeros": 8, "s1_zeros": 4, "cl2_block_zeros": 2, "clifford_zeros": 1},
           {"abel_zeros": cfg_abel["delta_D_zero_modes"], "s1_zeros": cfg_s1_4["delta_D_zero_modes"],
            "cl2_block_zeros": cfg_cl2_blk["delta_D_zero_modes"], "fs4_H_zeros": cfg_fs4_H["delta_D_zero_modes"],
            "cl4_zeros": cfg_cl4["delta_D_zero_modes"], "cl2_block_eff": cfg_cl2_blk["efficiency"],
            "cl4_eff": cfg_cl4["efficiency"]},
           0,
           cfg_abel["delta_D_zero_modes"] == 8 and cfg_s1_4["delta_D_zero_modes"] == 4
           and cfg_cl2_blk["delta_D_zero_modes"] == 2 and cfg_fs4_H["delta_D_zero_modes"] == 1
           and cfg_cl4["delta_D_zero_modes"] == 1
           and cfg_cl4["Tr_log_0p05_plus_Delta_unit_tau2"] > cfg_cl2_blk["Tr_log_0p05_plus_Delta_unit_tau2"]
           > cfg_s1_4["Tr_log_0p05_plus_Delta_unit_tau2"] > cfg_abel["Tr_log_0p05_plus_Delta_unit_tau2"])

    return {
        "all_14_signatures": sig_rows,
        "mixed_signatures_count": len(mixed_sigs),
        "pure_signatures_count": len(pure_sigs),
        "s3xs3_4d_flat_max_err": _num(s3xs3_max_err),
        "four_d_S1_parallelogram_vacua": s1_4d_rows,
        "four_d_Cl2_nonabelian_block_vacua": cl2_4d_rows,
        "rank1_odd_N_nuances": {
            "sig11_commutator_identity_err": _num(err_11_id),
            "sig21_N3_multimatrix_abelian_E": _num(E_21_N3, 8),
            "sig30_03_N3_central_word_Qodd_E": E_30_03,
        },
        "pure_20_local_bfgs_upper_bounds": pure20_mins,
        "weyl_efficiency_law": {
            "formula": "E_d = 1 - 4/(d+2)^2",
            "values": {"d1": _num(5/9, 8), "d2": 0.75, "d3": _num(21/25, 8), "d4": _num(8/9, 8)},
            "truncated_round_S2_convergence": s2_rows,
            "truncated_round_S4_convergence": s4_rows,
        },
        "odd_N_proportional_two_point_ansatz": {
            "formula": "E_odd(N) = (N^2 - 1)/(N^2 + 1)",
            "r_opt_formula": "l^2/h^2 = 1",
            "rows": odd_rows,
        },
        "nonabelian_N4_comparison": escape_configs,
    }


# ---------------------------------------------------------------------------
# Theorem 3.1 verification: Exact Geometric Higgs Fluctuation-Dissipation Theorem
# ---------------------------------------------------------------------------
def build_f3_yukawa_majorana(seed: int = 77) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact 96-dim 3-generation KO-dim-6 internal triple F_3 separated into Y_F and M_F."""
    rng = np.random.default_rng(seed)
    def rand_c3():
        return rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Yu, Yd, Ynu, Ye = rand_c3(), rand_c3(), rand_c3(), rand_c3()
    mr_raw = rand_c3()
    MR = 0.5 * (mr_raw + mr_raw.T)  # complex symmetric 3x3 Majorana

    # 96-dim ordering: 48 particle (16 x 3 gen) + 48 antiparticle (16 x 3 gen)
    # Within 16 particle states: 8 right-handed [nuR, uR(3), eR, dR(3)], 8 left-handed [nuL, uL(3), eL, dL(3)]
    Y_block = np.zeros((48, 48), dtype=np.complex128)
    # Map R (0..23) <-> L (24..47): each of 8 slots is a 3x3 generation block
    # Slots in R: 0=nuR, 1..3=uR, 4=eR, 5..7=dR; same in L
    def put_3x3(mat, slot_r, slot_c, blk):
        mat[3 * slot_r : 3 * (slot_r + 1), 3 * slot_c : 3 * (slot_c + 1)] = blk

    put_3x3(Y_block, 0, 8, Ynu)
    for c in range(3):
        put_3x3(Y_block, 1 + c, 9 + c, Yu)
    put_3x3(Y_block, 4, 12, Ye)
    for c in range(3):
        put_3x3(Y_block, 5 + c, 13 + c, Yd)
    Y_part = Y_block + Y_block.conj().T

    # Majorana block connects nuR (particle slot 0) <-> anti-nuR (antiparticle slot 0)
    M_off = np.zeros((48, 48), dtype=np.complex128)
    put_3x3(M_off, 0, 0, MR)

    Z48 = np.zeros((48, 48), dtype=np.complex128)
    # Real structure J_F = U_F K with U_F = [[0, I48], [I48, 0]]; J_F D_F = +D_F J_F => D_anti = D_part^*!
    Y_F = np.block([[Y_part, Z48], [Z48, Y_part.conj()]])
    M_F = np.block([[Z48, M_off], [M_off.conj().T, Z48]])
    U_F = np.block([[Z48, np.eye(48)], [np.eye(48), Z48]])
    g_part = np.diag([1.0] * 24 + [-1.0] * 24)
    gamma_F = np.block([[g_part, Z48], [Z48, -g_part]])

    # Verify all KO-dim 6 axioms!
    _check(np.max(np.abs(Y_F - Y_F.conj().T)) < 1e-14)
    _check(np.max(np.abs(M_F - M_F.conj().T)) < 1e-14)
    _check(np.max(np.abs(U_F @ Y_F.conj() @ U_F.conj().T - Y_F)) < 1e-14)
    _check(np.max(np.abs(U_F @ M_F.conj() @ U_F.conj().T - M_F)) < 1e-14)
    _check(np.max(np.abs(Y_F @ gamma_F + gamma_F @ Y_F)) < 1e-14)
    _check(np.max(np.abs(M_F @ gamma_F + gamma_F @ M_F)) < 1e-14)
    return Y_F, M_F, U_F, gamma_F


def verify_theorem_31(checks: list[dict]) -> dict:
    def record(cid: str, desc: str, exp, act, tol, ok: bool) -> None:
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: expected={exp}, actual={act}")

    # 1. SymPy exact cumulant derivation of mu_{H,eff}^2 and lambda_{H,eff}/lambda_H^{cl} = 1 - Xi_geom * r(Y_F)
    g2, g4, aY, bY, eM, NF, dV, N = sp.symbols("g2 g4 aY bY eM NF dV N", positive=True)
    T2_mean, Var_T2 = sp.symbols("T2_mean Var_T2", real=True)
    tau2_mean = T2_mean / (dV * N**2)
    Var_tau2 = Var_T2 / (dV * N**2)**2
    # V_eff(v) = (1/(dV N^2)) * [ g2*dV*N^2*aY*v^2 + g4*dV*N^2*(bY*v^4 + 2*eM*v^2) + F(2*g4*aY*v^2) ]
    # Cumulant expansion of F(alpha) = -ln <exp(-alpha T2)>_0 = alpha <T2>_0 - (1/2) alpha^2 Var_0(T2) + O(alpha^3)
    v = sp.symbols("v", real=True)
    alpha = 2 * g4 * aY * v**2
    V_eff = (g2 * aY * v**2 + g4 * (bY * v**4 + 2 * eM * v**2)
             + (alpha * T2_mean - sp.Rational(1, 2) * alpha**2 * Var_T2) / (dV * N**2))
    mu_eff_sq = sp.simplify(sp.diff(V_eff, v, 2).subs(v, 0) / 2)
    lam_eff = sp.simplify(sp.diff(V_eff, v, 4).subs(v, 0) / 24)
    lam_cl = g4 * bY
    r_YF = aY**2 / (NF * bY)
    Xi_geom = 2 * g4 * NF * dV * N**2 * Var_tau2
    _check(sp.simplify(mu_eff_sq - (aY * (g2 + 2 * g4 * tau2_mean) + 2 * g4 * eM)) == 0)
    _check(sp.simplify(lam_eff / lam_cl - (1 - Xi_geom * r_YF)) == 0)

    # Fixed-shape Gaussian saddle limit: S(tau2) = NF*dV*N^2*(g2*tau2 + (g4/E)*tau2^2) => S'' = 2*g4*NF*dV*N^2/E => Var_sad = E/S''_{E=1}
    E_sym = sp.Symbol("E", positive=True)
    Xi_saddle_E = sp.simplify(Xi_geom.subs(Var_T2, E_sym * (dV * N**2)**2 / (2 * g4 * NF * dV * N**2)))
    _check(sp.simplify(Xi_saddle_E - E_sym) == 0)
    Xi_saddle_flat = sp.simplify(Xi_saddle_E.subs(E_sym, 1))
    _check(Xi_saddle_flat == 1)
    record("thm31_sympy_fluctuation_dissipation",
           "SymPy exact cumulant proof: lam_eff/lam_cl = 1 - Xi_geom*r(Y_F) and fixed-shape saddle limit Xi_geom^{sad} = E (1 at E=1)",
           True, {"Xi_saddle_general": str(Xi_saddle_E), "Xi_saddle_flat": int(Xi_saddle_flat)}, 0, True)

    # 2. Exact Z_2 parity check on 96-dim 3-generation F_3 (zero odd powers of v in Tr(D_F(v)^2) and Tr(D_F(v)^4))
    Y_F, M_F, _, _ = build_f3_yukawa_majorana(seed=77)
    tr_YM = abs(complex(np.trace(Y_F @ M_F)))
    tr_Y3M = abs(complex(np.trace(Y_F @ Y_F @ Y_F @ M_F)))
    tr_YM3 = abs(complex(np.trace(Y_F @ M_F @ M_F @ M_F)))
    max_odd = max(tr_YM, tr_Y3M, tr_YM3)
    # Check exact polynomial decomposition Tr(D_F(v)^4) = b_Y v^4 + 2 e_M v^2 + d_M
    a_Y = float(np.trace(Y_F @ Y_F).real)
    b_Y = float(np.trace(Y_F @ Y_F @ Y_F @ Y_F).real)
    c_M = float(np.trace(M_F @ M_F).real)
    d_M = float(np.trace(M_F @ M_F @ M_F @ M_F).real)
    # Cross term in (v Y + M)^4 is v^2 * (4 Tr(Y^2 M^2) + 2 Tr(Y M Y M)); define 2 e_M = 4 Tr(Y^2 M^2) + 2 Tr(Y M Y M)
    e_M_exact = float((2.0 * np.trace(Y_F @ Y_F @ M_F @ M_F) + np.trace(Y_F @ M_F @ Y_F @ M_F)).real)
    poly_err = 0.0
    for vv in (0.37, -0.83, 1.41):
        Dv = vv * Y_F + M_F
        t2_num = float(np.trace(Dv @ Dv).real)
        t4_num = float(np.trace(Dv @ Dv @ Dv @ Dv).real)
        t2_exp = a_Y * vv**2 + c_M
        t4_exp = b_Y * vv**4 + 2.0 * e_M_exact * vv**2 + d_M
        poly_err = max(poly_err, abs(t2_num - t2_exp) / abs(t2_exp), abs(t4_num - t4_exp) / abs(t4_exp))
    record("thm31_f3_exact_z2_parity",
           "Exact zero odd-v traces & polynomial decomposition of Tr(D_F(v)^2,4) on 96-dim complex 3-gen F_3",
           0.0, {"max_odd_trace": _num(max_odd), "poly_rel_err": _num(poly_err)}, 1e-13,
           max_odd < 1e-13 and poly_err < 1e-13)

    # 3. High-precision non-perturbative 1D adaptive quadrature verification on finite-N (1,0) traceless N=2!
    # For traceless N=2 (1,0), X = r * (n . sigma) on R^3 (measure 4 pi r^2 dr, d_V=1, N=2, d_V*N^2=4):
    #   T_2(r) = 8 r^2  =>  tau_2(r) = T_2 / 4 = 2 r^2
    #   T_4(r) = 32 r^4 =>  tau_4(r) = 8 r^4 = 2 * tau_2^2!
    #   Scalar Delta_D eigenvalues on Herm(2): {0, 0, 4 r^2, 4 r^2} => S_scal(r) = N_S * log(m_s2 + 4 r^2)
    # Test across 4 physical regimes (Pure g2=-1, Condensed g2=-4, Shielded/Near-trans N_S=150, Fermion-det kappa_F=1/8)!
    quad_rows = []
    max_mu_err = 0.0
    max_lam_err = 0.0
    aY_t = 12.0  # pure-top normalized units (r_96 = 12/96 = 1/8)
    bY_t = 12.0
    NF_t = 96.0
    r_test = (aY_t**2) / (NF_t * bY_t)  # 0.125 exact

    quad_cases = [
        ("N2_10_pure_g2m1",          dict(g2=-1.0, g4=1.0, N_S=0,   m_s2=1.0, kappa_F=0.0, mu_F=0.5)),
        ("N2_10_deep_g2m4",          dict(g2=-4.0, g4=1.0, N_S=0,   m_s2=1.0, kappa_F=0.0, mu_F=0.5)),
        ("N2_10_near_trans_NS150",   dict(g2=-1.0, g4=1.0, N_S=150, m_s2=1.0, kappa_F=0.0, mu_F=0.5)),
        ("N2_10_ferm_coupled_k18",   dict(g2=-1.0, g4=1.0, N_S=0,   m_s2=1.0, kappa_F=0.125, mu_F=0.5)),
    ]
    for cname, kw in quad_cases:
        g2v, g4v, nsv, ms2v, kfv, mufv = kw["g2"], kw["g4"], kw["N_S"], kw["m_s2"], kw["kappa_F"], kw["mu_F"]
        # Exact action S_0(r) at v=0 (plus optional fermion det -2*kf*NF*log(4r^2+mu^2) - 2*kf*NF*log(mu^2))
        def S_of_r_v(r: float, vv: float) -> float:
            t2r = 8.0 * r * r
            t4r = 32.0 * (r**4)
            A = aY_t * vv * vv
            B = bY_t * (vv**4)
            S = NF_t * (g2v * t2r + g4v * t4r) + (g2v * 4.0 + 2.0 * g4v * t2r) * A + g4v * 4.0 * B
            if nsv > 0:
                S += nsv * math.log(ms2v + 4.0 * r * r)
            if kfv > 0:
                # 12 top modes have mass^2 = mufv^2 + vv^2, remaining 84 modes have mass^2 = mufv^2
                # D_M^2 eigenvalues: {4r^2, 4r^2, 0, 0}
                m2_top = mufv * mufv + vv * vv
                m2_rest = mufv * mufv
                S += -kfv * (12.0 * (2.0 * math.log(4.0 * r * r + m2_top) + 2.0 * math.log(m2_top))
                             + 84.0 * (2.0 * math.log(4.0 * r * r + m2_rest) + 2.0 * math.log(m2_rest)))
            return S

        # Shift by S_min for numerical stability
        rs_scan = np.linspace(1e-4, 2.5, 4000)
        s0_min = float(min(S_of_r_v(float(r), 0.0) for r in rs_scan))

        def log_Z(vv: float) -> float:
            val, _ = integrate.quad(lambda r: (r * r) * math.exp(-(S_of_r_v(r, vv) - s0_min)), 0.0, 3.0, epsabs=1e-14, epsrel=1e-13, limit=200)
            return math.log(val) - s0_min

        # Exact moments at v=0 by adaptive quadrature
        Z0, _ = integrate.quad(lambda r: (r * r) * math.exp(-(S_of_r_v(r, 0.0) - s0_min)), 0.0, 3.0, epsabs=1e-14, epsrel=1e-13, limit=200)
        def exp_0(fn) -> float:
            num, _ = integrate.quad(lambda r: (r * r) * fn(r) * math.exp(-(S_of_r_v(r, 0.0) - s0_min)), 0.0, 3.0, epsabs=1e-14, epsrel=1e-13, limit=200)
            return num / Z0

        # Exact analytical cumulants (including fermion-det extension when kfv > 0!)
        # Let g_1(r) = dS/d(v^2)|_{v=0}, g_2(r) = d^2 S / d(v^2)^2 |_{v=0}
        def g1_fn(r: float) -> float:
            val = (g2v * 4.0 + 2.0 * g4v * 8.0 * r * r) * aY_t
            if kfv > 0:
                val += -kfv * 12.0 * (2.0 / (4.0 * r * r + mufv * mufv) + 2.0 / (mufv * mufv))
            return val
        def g2_fn(r: float) -> float:
            val = 2.0 * g4v * 4.0 * bY_t
            if kfv > 0:
                val += kfv * 12.0 * (2.0 / (4.0 * r * r + mufv * mufv)**2 + 2.0 / (mufv * mufv)**2)
            return val

        eg1 = exp_0(g1_fn)
        eg1_sq = exp_0(lambda r: g1_fn(r)**2)
        var_g1 = eg1_sq - eg1 * eg1
        eg2 = exp_0(g2_fn)

        # V_eff(u) = -(1/4) (log_Z(sqrt(u)) - log_Z(0)) where u = v^2
        mu_pred = eg1 / 4.0
        lam_pred = 0.5 * (eg2 - var_g1) / 4.0

        # Direct high-order one-sided 5-point forward FD of V_eff(u) w.r.t. u = v^2 around u=0 (u=0, h, 2h, 3h, 4h)!
        h = 1e-4 if kfv == 0 else 5e-5
        V0 = 0.0
        lZ0 = log_Z(0.0)
        Vs = [-(log_Z(math.sqrt(j * h)) - lZ0) / 4.0 for j in range(5)]
        # 4th-order forward stencil for first derivative at 0: (-25 V0 + 48 V1 - 36 V2 + 16 V3 - 3 V4) / (12 h)
        mu_fd = (-25*Vs[0] + 48*Vs[1] - 36*Vs[2] + 16*Vs[3] - 3*Vs[4]) / (12.0 * h)
        # 3rd-order forward stencil for second derivative at 0: (35 V0 - 104 V1 + 114 V2 - 56 V3 + 11 V4) / (12 h^2)
        d2V_fd = (35*Vs[0] - 104*Vs[1] + 114*Vs[2] - 56*Vs[3] + 11*Vs[4]) / (12.0 * h * h)
        lam_fd = 0.5 * d2V_fd

        mu_err = abs(mu_pred - mu_fd) / max(abs(mu_pred), 1e-12)
        lam_err = abs(lam_pred - lam_fd) / max(abs(lam_pred), 1e-12)
        max_mu_err = max(max_mu_err, mu_err)
        max_lam_err = max(max_lam_err, lam_err)

        tau2_0 = exp_0(lambda r: 2.0 * r * r)
        tau2_sq0 = exp_0(lambda r: (2.0 * r * r)**2)
        var_tau2 = tau2_sq0 - tau2_0 * tau2_0
        xi_geom = 2.0 * g4v * NF_t * 4.0 * var_tau2
        quad_rows.append({
            "case": cname,
            "tau2_mean": _num(tau2_0, 8),
            "Xi_geom": _num(xi_geom, 8),
            "mu_H_eff_sq_exact": _num(mu_pred, 10),
            "mu_H_eff_sq_fd": _num(mu_fd, 10),
            "mu_rel_err": _num(mu_err, 6),
            "lam_H_eff_exact": _num(lam_pred, 10),
            "lam_H_eff_fd": _num(lam_fd, 10),
            "lam_rel_err": _num(lam_err, 6),
            "lam_over_cl_bosonic": _num(1.0 - xi_geom * r_test, 8),
        })

    record("thm31_exact_quadrature_fd_match",
           "Exact non-perturbative 1D quadrature verifies mu_{H,eff}^2 (<1e-9) and lam_{H,eff} (<1e-6) incl. fermion det",
           {"max_mu_err_lt": 1e-9, "max_lam_err_lt": 1e-6},
           {"max_mu_err": _num(max_mu_err), "max_lam_err": _num(max_lam_err)},
           1e-6,
           max_mu_err < 1e-9 and max_lam_err < 1e-6)

    return {
        "f3_z2_parity": {
            "max_odd_trace": _num(max_odd),
            "polynomial_rel_err": _num(poly_err),
        },
        "exact_n2_quadrature_verification": quad_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    checks: list[dict] = []
    t21 = verify_theorem_21(checks)
    t31 = verify_theorem_31(checks)
    elapsed = time.perf_counter() - t0

    payload = {
        "schema_version": SCHEMA_VERSION,
        "all_checks_passed": all(c["passed"] for c in checks),
        "num_checks": len(checks),
        "checks": checks,
        "theorem_21_flat_spectrum_obstruction": t21,
        "theorem_31_higgs_fluctuation_dissipation": t31,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if not args.no_write:
        OUT_JSON.write_bytes(text.encode("utf-8"))
    print(f"SCRIPT1 DONE: {len(checks)}/{len(checks)} checks passed in {elapsed:.2f}s")
    for c in checks:
        print(f"  [PASS] {c['id']}: {c['actual']}")


if __name__ == "__main__":
    main()
