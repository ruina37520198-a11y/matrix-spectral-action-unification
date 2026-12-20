#!/usr/bin/env python3
"""
Deterministic, 100% standalone pure-NumPy/SciPy verification for Paper XIV (Script 2):
Exact Untruncated 68-Scalar (9-Invariant) and 188-Scalar (43-Invariant) One-Loop
Pati-Salam Quartic RGEs and Two Radiative Obstruction (No-Go) Theorems.

ZERO PyTorch dependency. Derives all 43 CP-even U(1)_PQ x U(1)_{Delta_R} Hermitian G_422 quartic invariants of
Phi(1,2,2)_C + Sigma(15,2,2)_C + Delta_R(10bar,1,3)_C and their exact 188x188
analytical bilinear Hessians from scratch in pure NumPy (~15 s), verifying:
  - Theorem 4.1 (Machine-Precision Closure of 188-Scalar 43-Coupling RGE Algebra):
      * Exact G_422 gauge invariance of all 48 CP-even Hermitian candidate quartics (< 1e-13)
        and numerical linear rank = 43.
      * Complete 43x43x43 scalar-loop tensor S_{k,ij} (1849 pairs, closure < 1e-11;
        every nonzero entry matches an integer multiple of 1/16 to < 1e-9) and 43x6 gauge-box matrix
        G_{k,m} (closure < 1e-12; every nonzero entry matches an integer multiple of 1/8 to < 1e-10).
      * Exact reproduction of the Paper IX pure-Phi subsector (32, 32, 12; 0, 24, 16
        and 9/8, 9/8, 15/4; 0, 0, -3) to < 1e-11 and direct 188x188 Coleman-Weinberg
        Hessian beta cross-check across 5 random field points to < 1e-12.
  - Theorem 4.2 (68-Scalar Untruncated vs Radial-Truncated Literature Correction):
      * Direct comparison of 1-mode radial truncation (n_d = 1, both unprojected 4 g_X^2 portal
        and sin^2(beta)-projected portal) against the untruncated 68-scalar 9-invariant RGE
        (all 60 real components of Delta_R) at M_I = 2.73e12 GeV -> M_X = 7.37e15 GeV.
      * Shows the untruncated Phi^2 Delta_R^2 portal drives lam_SM(M_I) below target at
        exact SO(10) (rho_nu = 1.00) and shifts the exact M_h = 125.20 GeV locus under the
        fixed-ratio deformation to rho_nu* in [0.78, 0.82], where Xi_geom in [0.4, 1.0] < 11/6
        smoothly dials M_h across 125.20 GeV.
  - Theorem 4.3 (No-Go Theorem A: Rank-4 Color-Breaking Radiative Instability):
      * Pure 60-scalar Delta_R(10bar,1,3)_C under minimal a_4 single-trace boundary
        (Del4_11(M_X) = 8 g_X^2, Xi = 0): full-rank color-symmetric direction
        I_4 x I_2 crosses zero at mu_cross = 7.90e14 GeV (and 8.22e14 GeV in full 68-sc) and
        reaches V = -0.114 at M_I while rank-1 Delta_R^0 remains positive (+0.151).
      * Pure 120-scalar Sigma(15,2,2)_C (frozen S_1 = 0.60) develops a negative colored witness
        (minV_120 <= -0.0439 while neutral Sigma^{15}_u remains positive).
      * Multi-trace grid obstruction: adding O(60)-symmetric positive double-trace
        +delta_DT g_X^2 (|Phi|^2 + |Delta_R|^2)^2 across all 18 tested grid points up to
        delta_DT = 5.0 fails to restore positivity on S^67 for R_Z >= 0.25.
  - Theorem 4.4 (No-Go Theorem B: Full 188-Scalar Radiative Over-Decompression):
      * On Paper IX Witnesses A, B, C (exact PQ-aligned 3rd-generation Yukawas,
        ic_res < 1e-14, f_res < 1e-13), light Sigma(15,2,2)_C + Delta_R at minimal
        a_4 (R_Z = 1.00) boosts beta_scal(Phi) by ~20x, driving lam_H(M_I) < 0 across
        all tested mixing angles alpha in [17.913, 60] deg even at Xi = 0.
      * Phenomenological uniform suppression R_Z < 1 (delta_DT = Xi = 0) recovers the
        M_h = 125.20 GeV crossing at R_Z* = 0.1762 on retuned (22 deg, 0.78) and at two
        physical (lam_s > 0) crossings R_Z* = 0.0990 and 0.1277 on the two-sum-rule root
        (17.913 deg, 0.70733) in [0.05, 1.00] (with lam_s = -0.0351 < 0 at R_Z = 0.05),
        while explicit archived colored directions remain negative across all 22 tested
        (R_Z, delta_DT) points.

Dependencies: Python >= 3.10, NumPy, SciPy (ZERO PyTorch).
Usage: PYTHONHASHSEED=0 python -B verify_untruncated_68_and_188_patisalam_rge.py [--no-write]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm, qr
from scipy.optimize import brentq


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper14.script2.v1"
OUT_JSON = Path(__file__).with_name("untruncated_68_and_188_patisalam_rge_results.json")

# PDG 2024 & Paper IX / XIII unified electroweak & Pati-Salam constants
M_T_CEN = 172.57
M_H_CEN = 125.20
M_W_CEN = 80.3692
V_EW = 246.22
ALPHA_S_CEN = 0.1180
M_I_BENCH = 2.73e12
M_X_1BI_BENCH = 7.37e15
M_X_1522_R5 = 6.879734938707873e15
M_I_WITC = 2.15e12
M_X_WITC_R3 = 6.206353517591415e15
K1 = 1.0 / (16.0 * math.pi ** 2)
K2 = K1 * K1

B1_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
B2_SM = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0, 35.0 / 6.0, 12.0],
    [11.0 / 10.0, 9.0 / 2.0, -26.0],
])
CY_SM = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])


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
# 1. Self-contained 2-loop SM & G_422 Gauge / Yukawa RGEs (identical to Papers IX/XIII)
# ---------------------------------------------------------------------------
def derive_g422_beta(n_bidoublet: int = 1, n_1522: int = 0) -> tuple[np.ndarray, np.ndarray]:
    C2G = [Fraction(4), Fraction(2), Fraction(2)]
    IR_4 = {1: (1, Fraction(0), Fraction(0)), 4: (4, Fraction(1, 2), Fraction(15, 8)),
            10: (10, Fraction(3), Fraction(9, 2)), 15: (15, Fraction(4), Fraction(4))}
    IR_2 = {1: (1, Fraction(0), Fraction(0)), 2: (2, Fraction(1, 2), Fraction(3, 4)), 3: (3, Fraction(2), Fraction(2))}
    fermions = [(4, 2, 1, 3), (4, 1, 2, 3)]
    scalars = [(1, 2, 2, n_bidoublet), (10, 1, 3, 1)]
    if n_1522 > 0:
        scalars.append((15, 2, 2, n_1522))
    b1 = [-Fraction(11, 3) * C2G[i] for i in range(3)]
    B2 = [[Fraction(0)] * 3 for _ in range(3)]
    for i in range(3):
        B2[i][i] = -Fraction(34, 3) * C2G[i] ** 2
    for r4, rL, rR, mult in fermions:
        d = [IR_4[r4][0], IR_2[rL][0], IR_2[rR][0]]
        S = [IR_4[r4][1], IR_2[rL][1], IR_2[rR][1]]
        C = [IR_4[r4][2], IR_2[rL][2], IR_2[rR][2]]
        T = [mult * (d[0] * d[1] * d[2] // d[i]) * S[i] for i in range(3)]
        for i in range(3):
            b1[i] += Fraction(2, 3) * T[i]
            B2[i][i] += (Fraction(10, 3) * C2G[i] + 2 * C[i]) * T[i]
            for j in range(3):
                if j != i:
                    B2[i][j] += 2 * T[i] * C[j]
    for r4, rL, rR, mult in scalars:
        d = [IR_4[r4][0], IR_2[rL][0], IR_2[rR][0]]
        S = [IR_4[r4][1], IR_2[rL][1], IR_2[rR][1]]
        C = [IR_4[r4][2], IR_2[rL][2], IR_2[rR][2]]
        T = [mult * (d[0] * d[1] * d[2] // d[i]) * S[i] for i in range(3)]
        for i in range(3):
            b1[i] += Fraction(1, 3) * T[i]
            B2[i][i] += (Fraction(2, 3) * C2G[i] + 4 * C[i]) * T[i]
            for j in range(3):
                if j != i:
                    B2[i][j] += 4 * T[i] * C[j]
    return np.array([float(x) for x in b1]), np.array([[float(x) for x in row] for row in B2])


B1_422_1BI, B2_422_1BI = derive_g422_beta(1, 0)
B1_422_1522, B2_422_1522 = derive_g422_beta(1, 1)


def run_sm_2loop(m_t: float = M_T_CEN, m_h: float = M_H_CEN, m_w: float = M_W_CEN,
                 alpha_s: float = ALPHA_S_CEN, restore_tree_quad: bool = False):
    gY = 0.35830 + 0.00011 * (m_t - 173.34) - 0.00020 * (m_w - 80.384) / 0.014
    g1 = math.sqrt(5.0 / 3.0) * gY
    g2 = 0.64779 + 0.00004 * (m_t - 173.34) + 0.00011 * (m_w - 80.384) / 0.014
    g3 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    yt = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam = 0.12604 + 0.00206 * (m_h - 125.15) - 0.00004 * (m_t - 173.34)
    if restore_tree_quad:
        lam += ((m_h - 125.15) ** 2) / (2.0 * V_EW * V_EW)

    def rhs(_t, y):
        g1v, g2v, g3v, ytv, lv = y
        g = np.array([g1v, g2v, g3v])
        g1s, g2s, g3s, yts = g1v * g1v, g2v * g2v, g3v * g3v, ytv * ytv
        dg = K1 * (g ** 3) * B1_SM + K2 * (g ** 3) * (B2_SM @ (g ** 2) - CY_SM * yts)
        dyt = K1 * ytv * (4.5 * yts - 8.0 * g3s - 2.25 * g2s - 0.85 * g1s) + K2 * ytv * (
            -12.0 * yts ** 2 + 6.0 * lv ** 2 - 12.0 * lv * yts
            + yts * (36.0 * g3s + (225.0 / 16.0) * g2s + (393.0 / 80.0) * g1s)
            - 108.0 * g3s ** 2 + 9.0 * g3s * g2s + (19.0 / 15.0) * g3s * g1s
            - (23.0 / 4.0) * g2s ** 2 - (9.0 / 20.0) * g2s * g1s + (1187.0 / 600.0) * g1s ** 2
        )
        dlam = K1 * (
            24.0 * lv ** 2 + 12.0 * lv * yts - 6.0 * yts ** 2
            - lv * (9.0 * g2s + 1.8 * g1s)
            + (9.0 / 8.0) * g2s ** 2 + (9.0 / 20.0) * g1s * g2s + (27.0 / 200.0) * g1s ** 2
        ) + K2 * (
            -312.0 * lv ** 3 - 144.0 * lv ** 2 * yts + 36.0 * lv ** 2 * (3.0 * g2s + 0.6 * g1s)
            - 3.0 * lv * yts ** 2 + lv * yts * (80.0 * g3s + 22.5 * g2s + 8.5 * g1s)
            + lv * (-(73.0 / 8.0) * g2s ** 2 + (117.0 / 20.0) * g2s * g1s + (1887.0 / 200.0) * g1s ** 2)
            + 30.0 * yts ** 3 - 32.0 * yts ** 2 * g3s - (8.0 / 5.0) * yts ** 2 * g1s
            - (9.0 / 4.0) * yts * g2s ** 2 + (63.0 / 10.0) * yts * g2s * g1s - (171.0 / 100.0) * yts * g1s ** 2
            + (305.0 / 16.0) * g2s ** 3 - (289.0 / 80.0) * g2s ** 2 * g1s
            - (1677.0 / 400.0) * g2s * g1s ** 2 - (3411.0 / 2000.0) * g1s ** 3
        )
        return np.array([dg[0], dg[1], dg[2], dyt, dlam])

    sol = solve_ivp(rhs, [math.log(m_t), math.log(1.22e19)], [g1, g2, g3, yt, lam],
                    dense_output=True, rtol=1e-11, atol=1e-13)
    _check(sol.success and abs(sol.t[-1] - math.log(1.22e19)) < 1e-6)
    return sol


def ps_couplings_at_MI(sol_sm, m_i: float) -> tuple[float, float, float, float, float]:
    ti = math.log(m_i)
    _check(sol_sm.t[0] <= ti <= sol_sm.t[-1])
    g1, g2, g3, yt, lam = sol_sm.sol(ti)
    a1i, a3i = 4.0 * math.pi / (g1 ** 2), 4.0 * math.pi / (g3 ** 2)
    g2r = math.sqrt(4.0 * math.pi / ((5.0 / 3.0) * (a1i - 0.4 * a3i)))
    return float(g3), float(g2), float(g2r), float(yt), float(lam)


def f_R_crit_cw(g4: float, gR: float) -> float:
    B_full = 6.0 * (0.5 * g4 ** 2) ** 2 + 2.0 * (0.5 * gR ** 2) ** 2 + (gR ** 2 + 1.5 * g4 ** 2) ** 2
    return float((6.0 * B_full) ** 0.25)


def build_sm_mh_interpolator(m_i: float) -> CubicSpline:
    """Fast deterministic high-accuracy inverse map lam_SM(M_I) -> M_h (GeV) via Buttazzo 2-loop SM."""
    tI = math.log(m_i)
    mhs = np.linspace(55.0, 210.0, 45)
    lams = np.array([float(run_sm_2loop(m_h=float(m), restore_tree_quad=True).sol(tI)[4]) for m in mhs])
    _check(np.all(np.diff(lams) > 0.0))
    return CubicSpline(lams, mhs)


def mh_from_lam_exact(lam_sm_I: float, tI: float, sp_hint: CubicSpline) -> float:
    if not math.isfinite(lam_sm_I):
        return float("nan")
    lo_l, hi_l = float(sp_hint.x[0]), float(sp_hint.x[-1])
    if lam_sm_I < lo_l or lam_sm_I > hi_l:
        return float("nan")
    mh0 = float(sp_hint(lam_sm_I))
    lo = max(50.0, mh0 - 4.0)
    hi = min(220.0, mh0 + 4.0)
    try:
        return float(brentq(lambda m: float(run_sm_2loop(m_h=m, restore_tree_quad=True).sol(tI)[4]) - lam_sm_I,
                            lo, hi, xtol=1e-5))
    except ValueError:
        return float("nan")


def rhs_ps_portal_1mode(_t, y, nd: float, c_box: float = -2.0):
    g4, gL, gR, y4, fR, l1, l2, lp, ls = y
    g = np.array([g4, gL, gR])
    dg = K1 * (g ** 3) * B1_422_1BI + K2 * (g ** 3) * (B2_422_1BI @ (g ** 2))
    dy4 = K1 * y4 * (6.0 * y4 ** 2 + 1.875 * fR ** 2 - 11.25 * g4 ** 2 - 2.25 * gL ** 2 - 2.25 * gR ** 2)
    dfR = K1 * fR * (4.25 * fR ** 2 + 2.0 * y4 ** 2 - 11.25 * g4 ** 2 - 4.5 * gR ** 2)
    gam_phi = 16.0 * y4 ** 2 - 9.0 * gL ** 2 - 9.0 * gR ** 2
    gam_del = 2.0 * fR ** 2 - 54.0 * g4 ** 2 - 24.0 * gR ** 2
    dl1 = K1 * (32.0 * l1 ** 2 + 32.0 * l1 * l2 + 12.0 * l2 ** 2 + nd * lp ** 2
                + 1.125 * gL ** 4 + 3.75 * gL ** 2 * gR ** 2 + 1.125 * gR ** 4 + l1 * gam_phi)
    dl2 = K1 * (24.0 * l1 * l2 + 16.0 * l2 ** 2 - 3.0 * gL ** 2 * gR ** 2 - 8.0 * y4 ** 4 + l2 * gam_phi)
    B_g = 1.5 * g4 ** 4 + 0.5 * gR ** 4 + (gR ** 2 + 1.5 * g4 ** 2) ** 2
    dlp = K1 * (lp * (20.0 * l1 + 16.0 * l2 + 4.0 * (nd + 1.0) * ls + 4.0 * lp + 0.5 * gam_phi + 0.5 * gam_del)
                + 6.0 * gR ** 4 + c_box * y4 ** 2 * fR ** 2)
    dls = K1 * ((4.0 * nd + 16.0) * ls ** 2 + 4.0 * lp ** 2 + 6.0 * B_g - fR ** 4 + ls * gam_del)
    return np.array([dg[0], dg[1], dg[2], dy4, dfR, dl1, dl2, dlp, dls])


def ps_1522_matrix_yukawa_beta(Y1, Y2, S1, S2, fR):
    R_Y = Y1.conj().T @ Y1 + Y2.conj().T @ Y2
    L_Y = Y1 @ Y1.conj().T + Y2 @ Y2.conj().T
    R_S = S1.conj().T @ S1 + S2.conj().T @ S2
    L_S = S1 @ S1.conj().T + S2 @ S2.conj().T
    fdf = fR.conj().T @ fR
    bY1 = ((L_Y + 3.75 * L_S) @ Y1 + Y1 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y1 @ Y2.conj().T @ Y2 + Y2 @ Y2.conj().T @ Y1)
           - 7.5 * (S1 @ Y2.conj().T @ S2 + S2 @ Y2.conj().T @ S1)
           + 4.0 * float(np.real(np.trace(R_Y))) * Y1 + 8.0 * np.trace(Y2.conj().T @ Y1) * Y2)
    bY2 = ((L_Y + 3.75 * L_S) @ Y2 + Y2 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y2 @ Y1.conj().T @ Y1 + Y1 @ Y1.conj().T @ Y2)
           - 7.5 * (S2 @ Y1.conj().T @ S1 + S1 @ Y1.conj().T @ S2)
           + 4.0 * float(np.real(np.trace(R_Y))) * Y2 + 8.0 * np.trace(Y1.conj().T @ Y2) * Y1)
    bS1 = ((L_Y + 3.75 * L_S) @ S1 + S1 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y1 @ S2.conj().T @ Y2 + Y2 @ S2.conj().T @ Y1)
           + 0.5 * (S1 @ S2.conj().T @ S2 + S2 @ S2.conj().T @ S1)
           + float(np.real(np.trace(R_S))) * S1 + 2.0 * np.trace(S2.conj().T @ S1) * S2)
    bS2 = ((L_Y + 3.75 * L_S) @ S2 + S2 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y2 @ S1.conj().T @ Y1 + Y1 @ S1.conj().T @ Y2)
           + 0.5 * (S2 @ S1.conj().T @ S1 + S1 @ S1.conj().T @ S2)
           + float(np.real(np.trace(R_S))) * S2 + 2.0 * np.trace(S1.conj().T @ S2) * S1)
    bfR = ((R_Y + 3.75 * R_S).T @ fR + fR @ (R_Y + 3.75 * R_S)
           + 3.75 * fR @ fR.conj().T @ fR + 0.5 * float(np.real(np.trace(fdf))) * fR)
    return bY1, bY2, bS1, bS2, bfR


# ---------------------------------------------------------------------------
# 2. Exact 188-Real-Scalar Bases, Gauge Generators, 48-Weyl Yukawas, & Analytical Hessians
# ---------------------------------------------------------------------------
def build_bases():
    T4 = []
    for i in range(4):
        for j in range(i + 1, 4):
            M1 = np.zeros((4, 4), dtype=np.complex128); M1[i, j] = M1[j, i] = 0.5
            M2 = np.zeros((4, 4), dtype=np.complex128); M2[i, j] = -0.5j; M2[j, i] = 0.5j
            T4.extend([M1, M2])
    T4.append(np.diag([0.5, -0.5, 0.0, 0.0]).astype(np.complex128))
    T4.append(np.diag([1.0, 1.0, -2.0, 0.0]).astype(np.complex128) / (2.0 * math.sqrt(3.0)))
    T4.append(np.diag([1.0, 1.0, 1.0, -3.0]).astype(np.complex128) / (2.0 * math.sqrt(6.0)))
    C4 = np.array([math.sqrt(2.0) * T for T in T4])

    Ms = []
    for a in range(2):
        for b in range(2):
            E = np.zeros((2, 2), dtype=np.complex128); E[a, b] = 1.0 / math.sqrt(2.0)
            Ms.append(E); Ms.append(1j * E)
    Ms = np.array(Ms)

    sym_c = []
    for i in range(4):
        S = np.zeros((4, 4), dtype=np.complex128); S[i, i] = 1.0; sym_c.append(S)
        for j in range(i + 1, 4):
            S = np.zeros((4, 4), dtype=np.complex128); S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0); sym_c.append(S)
    sym_r = [
        np.diag([1.0, 0.0]).astype(np.complex128),
        np.diag([0.0, 1.0]).astype(np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128) / math.sqrt(2.0),
    ]
    D_bas = []
    for Sc in sym_c:
        for Sr in sym_r:
            D = np.einsum("ij,ab->ijab", Sc, Sr) / math.sqrt(2.0)
            D_bas.append(D); D_bas.append(1j * D)
    D_bas = np.array(D_bas)
    return T4, Ms, C4, D_bas


def build_g422_generators_188():
    T4, Ms, _, D_bas = build_bases()
    sig = [
        np.array([[0, 1], [1, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128) / 2.0,
        np.array([[1, 0], [0, -1]], dtype=np.complex128) / 2.0,
    ]

    def real_rep_bid(op_fn):
        R = np.zeros((8, 8), dtype=np.float64)
        for b in range(8):
            dM = op_fn(Ms[b])
            for a in range(8):
                R[a, b] = 2.0 * float(np.real(np.trace(Ms[a].conj().T @ dM)))
        return R

    R_L_8 = [real_rep_bid(lambda M, s=s: 1j * (s @ M)) for s in sig]
    R_R_8 = [real_rep_bid(lambda M, s=s: -1j * (M @ s)) for s in sig]

    R_4_15 = []
    for G in T4:
        R = np.zeros((15, 15), dtype=np.float64)
        for B in range(15):
            comm = 1j * (G @ T4[B] - T4[B] @ G)
            for A in range(15):
                R[A, B] = 2.0 * float(np.real(np.trace(T4[A] @ comm)))
        R_4_15.append(R)

    def real_rep_del(op_fn):
        R = np.zeros((60, 60), dtype=np.float64)
        for b in range(60):
            dD = op_fn(D_bas[b])
            for a in range(60):
                R[a, b] = 2.0 * float(np.real(np.vdot(D_bas[a], dD)))
        return R

    R_4_60 = [real_rep_del(lambda D, Tc=G.conj(): -1j * (np.einsum("ik,kjab->ijab", Tc, D) + np.einsum("jk,ikab->ijab", Tc, D))) for G in T4]
    R_R_60 = [real_rep_del(lambda D, sc=s.conj(): -1j * (np.einsum("ac,ijcb->ijab", sc, D) + np.einsum("bc,ijac->ijab", sc, D))) for s in sig]

    G4, GL, GR = [], [], []
    for k in range(15):
        M = np.zeros((188, 188), dtype=np.float64)
        M[8:128, 8:128] = np.kron(R_4_15[k], np.eye(8))
        M[128:188, 128:188] = R_4_60[k]
        G4.append(M)
    for k in range(3):
        M = np.zeros((188, 188), dtype=np.float64)
        M[:8, :8] = R_L_8[k]
        M[8:128, 8:128] = np.kron(np.eye(15), R_L_8[k])
        GL.append(M)
    for k in range(3):
        M = np.zeros((188, 188), dtype=np.float64)
        M[:8, :8] = R_R_8[k]
        M[8:128, 8:128] = np.kron(np.eye(15), R_R_8[k])
        M[128:188, 128:188] = R_R_60[k]
        GR.append(M)

    # Exact Casimir verification:
    C4 = -sum(M @ M for M in G4)
    CL = -sum(M @ M for M in GL)
    CR = -sum(M @ M for M in GR)
    _check(np.max(np.abs(np.diag(C4)[:8] - 0.0)) < 1e-13)
    _check(np.max(np.abs(np.diag(C4)[8:128] - 4.0)) < 1e-13)
    _check(np.max(np.abs(np.diag(C4)[128:] - 4.5)) < 1e-13)
    _check(np.max(np.abs(np.diag(CL)[:128] - 0.75)) < 1e-13)
    _check(np.max(np.abs(np.diag(CL)[128:] - 0.0)) < 1e-13)
    _check(np.max(np.abs(np.diag(CR)[:128] - 0.75)) < 1e-13)
    _check(np.max(np.abs(np.diag(CR)[128:] - 2.0)) < 1e-13)
    return G4, GL, GR


def build_188_yukawas(Y1, Y2, S1, S2, fR):
    T4, _, _, _ = build_bases()
    ng, dim = 3, 48
    eps_map = {(0, 0): (1, 1, +1.0), (0, 1): (1, 0, -1.0), (1, 0): (0, 1, -1.0), (1, 1): (0, 0, +1.0)}

    def add_bid(C_mat, M1, M2):
        out = []
        for a in range(2):
            for b in range(2):
                a2, b2, sgn = eps_map[(a, b)]
                for is_im in (False, True):
                    fac = (1j if is_im else 1.0) / math.sqrt(2.0)
                    fac_c = (-1j if is_im else 1.0) / math.sqrt(2.0)
                    B_LR = np.zeros((24, 24), dtype=np.complex128)
                    for c1 in range(4):
                        for c2 in range(4):
                            cv = C_mat[c1, c2]
                            if cv == 0.0:
                                continue
                            r1, col1 = (2 * c1 + a) * ng, (2 * c2 + b) * ng
                            B_LR[r1:r1 + ng, col1:col1 + ng] += cv * fac * M1
                            r2, col2 = (2 * c1 + a2) * ng, (2 * c2 + b2) * ng
                            B_LR[r2:r2 + ng, col2:col2 + ng] += cv * sgn * fac_c * M2
                    Ymat = np.zeros((dim, dim), dtype=np.complex128)
                    Ymat[:24, 24:] = B_LR
                    Ymat[24:, :24] = B_LR.T
                    out.append(Ymat)
        return out

    Y_phi = add_bid(np.eye(4, dtype=np.complex128), Y1, Y2)
    Y_sig = []
    for A_idx in range(15):
        Y_sig.extend(add_bid(math.sqrt(2.0) * T4[A_idx], S1, S2))

    sym_c = []
    for i in range(4):
        S = np.zeros((4, 4)); S[i, i] = 1.0; sym_c.append(S)
        for j in range(i + 1, 4):
            S = np.zeros((4, 4)); S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0); sym_c.append(S)
    sym_r = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0]), np.array([[0.0, 1.0], [1.0, 0.0]]) / math.sqrt(2.0)]
    Y_del = []
    for Sc in sym_c:
        for Sr in sym_r:
            K = np.kron(np.kron(Sc, Sr), fR)
            for is_im in (False, True):
                fac = (1j if is_im else 1.0) / math.sqrt(2.0)
                Ymat = np.zeros((dim, dim), dtype=np.complex128)
                Ymat[24:, 24:] = fac * K
                Y_del.append(Ymat)
    return np.array(Y_phi + Y_sig + Y_del)


def direct_cw_beta_188(phi, Y_spec, Y_phys, G4, GL, GR, g4, gL, gR, gX, xi):
    """Unreduced 188x188 analytical Hessian Coleman-Weinberg beta_V(phi) for independent cross-check."""
    n = 188
    M = np.tensordot(phi, Y_spec, axes=([0], [0]))
    Md = M.conj().T
    A = Md @ M
    r2 = float(np.dot(phi, phi))
    P = np.einsum("ij,ajk->aik", Md, Y_spec)
    Q = P + np.conj(np.swapaxes(P, 1, 2))
    Qf = Q.reshape(n, -1)
    H1 = np.real(Qf @ Qf.conj().T)
    YA = np.einsum("aij,jk->aik", Y_spec, A).reshape(n, -1)
    Yf = Y_spec.reshape(n, -1)
    H2 = 2.0 * np.real(YA.conj() @ Yf.T)
    H_cl = (H1 + H2) / (4.0 * gX ** 2)
    c_fd = -(gX ** 2 / 24.0) * xi
    H_tot = H_cl + 4.0 * c_fd * r2 * np.eye(n) + 8.0 * c_fd * np.outer(phi, phi)
    b_scal = 0.5 * float(np.sum(H_tot * H_tot))

    vecs = [g4 * (R @ phi) for R in G4] + [gL * (R @ phi) for R in GL] + [gR * (R @ phi) for R in GR]
    Vmat = np.array(vecs)
    MG2 = Vmat @ Vmat.T
    b_gauge = 1.5 * float(np.sum(MG2 * MG2))

    Mp = np.tensordot(phi, Y_phys, axes=([0], [0]))
    Ap = Mp.conj().T @ Mp
    b_ferm = -float(np.real(np.trace(Ap @ Ap)))

    grad_tot = np.real(np.einsum("ij,aji->a", A, Q)) / (4.0 * gX ** 2) + 4.0 * c_fd * r2 * phi
    gam = np.zeros(n)
    gam[:8] = np.real(np.einsum("aij,aij->a", Y_phys[:8].conj(), Y_phys[:8])) - 3.0 * (0.75 * gL ** 2 + 0.75 * gR ** 2)
    gam[8:128] = np.real(np.einsum("aij,aij->a", Y_phys[8:128].conj(), Y_phys[8:128])) - 3.0 * (4.0 * g4 ** 2 + 0.75 * gL ** 2 + 0.75 * gR ** 2)
    gam[128:] = np.real(np.einsum("aij,aij->a", Y_phys[128:].conj(), Y_phys[128:])) - 3.0 * (4.5 * g4 ** 2 + 2.0 * gR ** 2)
    b_anom = float(np.dot(gam * phi, grad_tot))
    return b_scal + b_gauge + b_ferm + b_anom


CANDIDATE_DEGREES_48 = [
    ("Phi4_1", (4, 0, 0)), ("Phi4_2", (4, 0, 0)),
    ("Del4_00", (0, 0, 4)), ("Del4_10", (0, 0, 4)), ("Del4_01", (0, 0, 4)), ("Del4_11", (0, 0, 4)),
    ("Del4_20", (0, 0, 4)), ("Del4_02", (0, 0, 4)), ("Del4_12", (0, 0, 4)), ("Del4_21", (0, 0, 4)),
    ("Phi2Del2_1", (2, 0, 2)), ("Phi2Del2_2", (2, 0, 2)),
    ("PhiSigDel2_1_re", (1, 1, 2)), ("PhiSigDel2_2_re", (1, 1, 2)),
    ("P2S2_11", (2, 2, 0)), ("P2S2_12", (2, 2, 0)), ("P2S2_21", (2, 2, 0)), ("P2S2_22", (2, 2, 0)),
    ("P2S2_holo1_re", (2, 2, 0)), ("P2S2_holo2_re", (2, 2, 0)),
    ("PS3_11_re", (1, 3, 0)), ("PS3_12_re", (1, 3, 0)), ("PS3_21_re", (1, 3, 0)), ("PS3_22_re", (1, 3, 0)),
    ("S2D2_C0R0", (0, 2, 2)), ("S2D2_C0R1", (0, 2, 2)),
    ("S2D2_C1R0", (0, 2, 2)), ("S2D2_C1R1", (0, 2, 2)),
    ("S2D2_C2R0", (0, 2, 2)), ("S2D2_C2R1", (0, 2, 2)),
    ("S2D2_C3R0", (0, 2, 2)), ("S2D2_C3R1", (0, 2, 2)),
    ("S4_T0_00", (0, 4, 0)), ("S4_T0_01", (0, 4, 0)), ("S4_T0_10", (0, 4, 0)), ("S4_T0_11", (0, 4, 0)),
    ("S4_T1_00", (0, 4, 0)), ("S4_T1_01", (0, 4, 0)), ("S4_T1_10", (0, 4, 0)), ("S4_T1_11", (0, 4, 0)),
    ("S4_T2_00", (0, 4, 0)), ("S4_T2_01", (0, 4, 0)), ("S4_T2_10", (0, 4, 0)), ("S4_T2_11", (0, 4, 0)),
    ("S4_T3_00", (0, 4, 0)), ("S4_T3_01", (0, 4, 0)), ("S4_T3_10", (0, 4, 0)), ("S4_T3_11", (0, 4, 0)),
]


class PureNumpyHessian48:
    """Exact pure-NumPy analytical values and 188x188 bilinear Hessians of all 48 CP-even G_422 quartics."""

    def __init__(self):
        _, self.Ms, self.C4, self.D_bas = build_bases()
        Ms, C4, D = self.Ms, self.C4, self.D_bas
        Mc, Dc = Ms.conj(), D.conj()
        self.Mc, self.Dc = Mc, Dc
        self.PR_bas = np.einsum("pax,qay->pqxy", Mc, Ms)
        self.PL_bas = np.einsum("pcu,qdu->pqcd", Mc, Ms)
        self.MM_cu = np.einsum("pax,qby->pqaxby", Mc, Ms)
        self.MM_uu = np.einsum("pax,qby->pqaxby", Ms, Ms)
        self.MM_cc = self.MM_uu.conj()
        self.m_PS = np.einsum("pax,qax->pq", Mc, Ms)
        self.CC_mat = np.einsum("Aik,Bkj->ABij", C4, C4)
        self.CC_4 = np.einsum("Aij,Bkl->ABijkl", C4, C4)
        self.DC_bas = np.einsum("pikab,qjkab->pqij", Dc, D)
        self.DR_bas = np.einsum("pijac,qijbc->pqab", Dc, D)
        self.DMcr_bas = np.einsum("pikac,qjkbc->pqijab", Dc, D)
        self.DMcp_bas = np.einsum("pijab,qijcd->pqabcd", Dc, D)
        self.DMrp_bas = np.einsum("pijab,klab->pqijkl", Dc, D) if False else np.einsum("pijab,qklab->pqijkl", Dc, D)
        self.DMfull_bas = np.einsum("pjlyv,qikxv->pqjlikxy", Dc, D)
        self.I15 = np.eye(15, dtype=np.complex128)

    @staticmethod
    def _sym(M):
        r = np.real(M)
        return r + r.T

    @staticmethod
    def _H_pair(sl1, J1, sl2, J2, H2_blocks):
        H = np.zeros((188, 188), dtype=np.float64)
        M12 = np.real(J1.reshape(J1.shape[0], -1) @ J2.reshape(J2.shape[0], -1).T)
        H[sl1, sl2] += M12
        H[sl2, sl1] += M12.T
        for sa, sb, mat in H2_blocks:
            H[sa, sb] += mat
        return H

    @staticmethod
    def _kron_S(M15, M8):
        R = np.real(np.einsum("AB,pq->ApBq", M15, M8).reshape(120, 120))
        return R + R.T

    def eval_values_48(self, phi: np.ndarray) -> np.ndarray:
        """Fast pure-NumPy evaluation of all 48 CP-even candidate quartics at phi in R^188 (~0.2 ms)."""
        Phi = np.tensordot(phi[:8], self.Ms, axes=([0], [0]))
        Sig_bid = np.tensordot(phi[8:128].reshape(15, 8), self.Ms, axes=([1], [0]))
        Sig = np.tensordot(self.C4, Sig_bid, axes=([0], [0]))
        Del = np.tensordot(phi[128:], self.D_bas, axes=([0], [0]))
        Pc, Sd, Delc = Phi.conj(), np.swapaxes(Sig.conj(), 0, 1), Del.conj()

        P_R = Pc.T @ Phi
        trP = float(np.real(np.trace(P_R)))
        P_L = np.einsum("cu,du->cd", Pc, Phi)
        P_LR = np.einsum("ax,by->axby", Pc, Phi)
        PP_c = np.einsum("ax,by->axby", Pc, Pc)

        nD = float(np.real(np.einsum("ijab,ijab->", Delc, Del)))
        C_D = np.einsum("ikab,jkab->ij", Delc, Del)
        R_D = np.einsum("ijac,ijbc->ab", Delc, Del)
        M_cr = np.einsum("ikac,jkbc->ijab", Delc, Del)
        M_cp = np.einsum("ijab,ijcd->abcd", Delc, Del)
        M_rp = np.einsum("ijab,klab->ijkl", Delc, Del)
        M_full_D = np.einsum("jlyv,ikxv->jlikxy", Delc, Del)

        trS = 0.5 * float(np.dot(phi[8:128], phi[8:128]))
        S_LR = np.einsum("Aax,Aby->axby", Sig_bid.conj(), Sig_bid)
        S_R = np.einsum("avau->vu", S_LR)
        S_L = np.einsum("dxcx->dc", S_LR)
        T_SS = np.einsum("Aax,Aby->axby", Sig_bid, Sig_bid)
        T_SdSd = T_SS.conj()
        A12 = np.einsum("ikax,kjby->ijaxby", Sd, Sig)
        A12_00 = np.einsum("jiczcz->ji", A12)
        A12_R = np.einsum("jicxcz->jixz", A12)
        A12_L = np.einsum("jiazcz->jiac", A12)
        B_SS = np.einsum("ikax,kjby->ijaxby", Sig, Sig)
        B_SdSd = np.transpose(B_SS.conj(), (1, 0, 4, 5, 2, 3))

        PS_col = np.einsum("ax,ijax->ij", Pc, Sig)
        PS_full = np.einsum("ax,ijay->ijxy", Pc, Sig)
        PS_L = np.einsum("cx,ijax->ijca", Pc, Sig)
        PS_all = np.einsum("cz,ijax->ijczax", Pc, Sig)
        A_C1 = np.einsum("ijax,kiax->jk", Sd, Sig)
        A_C1R = np.einsum("ijax,kiay->jkxy", Sd, Sig)
        SS_R0 = np.einsum("ijax,klax->ijkl", Sd, Sig)
        SS_R1 = np.einsum("ijax,klay->ijklxy", Sd, Sig)

        v_c = [
            trP * trP, np.einsum("xy,yx->", P_R, P_R),
            nD * nD, np.einsum("ij,ji->", C_D, C_D), np.einsum("ab,ba->", R_D, R_D),
            np.einsum("ijab,jiba->", M_cr, M_cr), np.einsum("ijkl,klij->", M_rp, M_rp),
            np.einsum("abcd,cdab->", M_cp, M_cp), np.einsum("ij,ji->", C_D, C_D), np.einsum("ab,ba->", R_D, R_D),
            trP * nD, np.einsum("ab,ba->", P_R, R_D),
            2.0 * np.einsum("ij,ji->", PS_col, C_D), 2.0 * np.einsum("ijxy,jiyx->", PS_full, M_cr),
            trP * trS, np.einsum("uv,vu->", P_R, S_R), np.einsum("cd,dc->", P_L, S_L),
            np.einsum("cudv,dvcu->", P_LR, S_LR),
            2.0 * np.einsum("axby,axby->", PP_c, T_SS), 2.0 * np.einsum("aybx,axby->", PP_c, T_SS),
            2.0 * np.einsum("ij,ji->", PS_col, A12_00), 2.0 * np.einsum("ijzx,jixz->", PS_full, A12_R),
            2.0 * np.einsum("ijca,jiac->", PS_L, A12_L), 2.0 * np.einsum("ijczax,jiaxcz->", PS_all, A12),
            trS * nD, np.einsum("xy,yx->", S_R, R_D), np.einsum("jk,jk->", A_C1, C_D),
            np.einsum("jkxy,jkyx->", A_C1R, M_cr), np.einsum("ij,ji->", A12_00, C_D),
            np.einsum("ijxy,jiyx->", A12_R, M_cr), np.einsum("ijkl,jlik->", SS_R0, M_rp),
            np.einsum("ijklxy,jlikxy->", SS_R1, M_full_D),
            trS * trS, np.einsum("xy,yx->", S_R, S_R), np.einsum("ab,ba->", S_L, S_L),
            np.einsum("axby,byax->", S_LR, S_LR),
            np.einsum("axby,axby->", T_SdSd, T_SS), np.einsum("axby,aybx->", T_SdSd, T_SS),
            np.einsum("axby,bxay->", T_SdSd, T_SS), np.einsum("axby,byax->", T_SdSd, T_SS),
            np.einsum("ij,ji->", A12_00, A12_00), np.einsum("ijxy,jiyx->", A12_R, A12_R),
            np.einsum("ijab,jiba->", A12_L, A12_L), np.einsum("ijaxby,jibyax->", A12, A12),
            np.einsum("ijbyax,jiaxby->", B_SdSd, B_SS), np.einsum("ijbxay,jiaxby->", B_SdSd, B_SS),
            np.einsum("ijaybx,jiaxby->", B_SdSd, B_SS), np.einsum("ijaxby,jiaxby->", B_SdSd, B_SS),
        ]
        return np.array([float(np.real(x)) for x in v_c], dtype=np.float64)

    def eval_hessians_48(self, phi: np.ndarray) -> np.ndarray:
        """Exact analytical 188x188 Hessians of all 48 CP-even candidate quartics (~240 ms/pt)."""
        Ms, Mc, C4, D, Dc = self.Ms, self.Mc, self.C4, self.D_bas, self.Dc
        slP, slS, slD, slPS = slice(0, 8), slice(8, 128), slice(128, 188), slice(0, 128)
        I15, PL_bas, m_PS = self.I15, self.PL_bas, self.m_PS

        Phi = np.tensordot(phi[:8], Ms, axes=([0], [0]))
        Sig_bid = np.tensordot(phi[8:128].reshape(15, 8), Ms, axes=([1], [0]))
        Sig_bid_c = Sig_bid.conj()
        Sig = np.tensordot(C4, Sig_bid, axes=([0], [0]))
        Del = np.tensordot(phi[128:], D, axes=([0], [0]))
        Pc, Sd, Delc = Phi.conj(), np.swapaxes(Sig.conj(), 0, 1), Del.conj()

        P_R = Pc.T @ Phi
        trP = float(np.real(np.trace(P_R)))
        JP_R = np.einsum("pax,ay->pxy", Mc, Phi) + np.einsum("ax,pay->pxy", Pc, Ms)
        JtrP = phi[:8]
        P_L = np.einsum("cu,du->cd", Pc, Phi)
        JP_L = np.einsum("pcu,du->pcd", Mc, Phi) + np.einsum("cu,pdu->pcd", Pc, Ms)
        P_LR = np.einsum("ax,by->axby", Pc, Phi)
        JP_LR = np.einsum("pax,by->paxby", Mc, Phi) + np.einsum("ax,pby->paxby", Pc, Ms)
        PP_c = np.einsum("ax,by->axby", Pc, Pc)
        JPP_c = np.einsum("pax,by->paxby", Mc, Pc) + np.einsum("ax,pby->paxby", Pc, Mc)

        nD = float(np.real(np.einsum("ijab,ijab->", Delc, Del)))
        JnD = phi[128:]
        C_D = np.einsum("ikab,jkab->ij", Delc, Del)
        JC_D = np.einsum("pikab,jkab->pij", Dc, Del) + np.einsum("ikab,pjkab->pij", Delc, D)
        R_D = np.einsum("ijac,ijbc->ab", Delc, Del)
        JR_D = np.einsum("pijac,ijbc->pab", Dc, Del) + np.einsum("ijac,pijbc->pab", Delc, D)
        M_cr = np.einsum("ikac,jkbc->ijab", Delc, Del)
        JM_cr = np.einsum("pikac,jkbc->pijab", Dc, Del) + np.einsum("ikac,pjkbc->pijab", Delc, D)
        M_cp = np.einsum("ijab,ijcd->abcd", Delc, Del)
        JM_cp = np.einsum("pijab,ijcd->pabcd", Dc, Del) + np.einsum("ijab,pijcd->pabcd", Delc, D)
        M_rp = np.einsum("ijab,klab->ijkl", Delc, Del)
        JM_rp = np.einsum("pijab,klab->pijkl", Dc, Del) + np.einsum("ijab,pklab->pijkl", Delc, D)
        M_full_D = np.einsum("jlyv,ikxv->jlikxy", Delc, Del)
        JM_full_D = np.einsum("pjlyv,ikxv->pjlikxy", Dc, Del) + np.einsum("jlyv,pikxv->pjlikxy", Delc, D)

        trS = 0.5 * float(np.dot(phi[8:128], phi[8:128]))
        JtrS = phi[8:128]
        S_LR = np.einsum("Aax,Aby->axby", Sig_bid_c, Sig_bid)
        JS_LR = (np.einsum("pax,Aby->Apaxby", Mc, Sig_bid) + np.einsum("Aax,pby->Apaxby", Sig_bid_c, Ms)).reshape(120, 2, 2, 2, 2)
        S_R = np.einsum("avau->vu", S_LR)
        JS_R = np.einsum("Aavau->Avu", JS_LR)
        S_L = np.einsum("dxcx->dc", S_LR)
        JS_L = np.einsum("Adxcx->Adc", JS_LR)
        T_SS = np.einsum("Aax,Aby->axby", Sig_bid, Sig_bid)
        JT_SS = (np.einsum("pax,Aby->Apaxby", Ms, Sig_bid) + np.einsum("Aax,pby->Apaxby", Sig_bid, Ms)).reshape(120, 2, 2, 2, 2)
        T_SdSd, JT_SdSd = T_SS.conj(), JT_SS.conj()

        A12 = np.einsum("ikax,kjby->ijaxby", Sd, Sig)
        C4_Sig = np.einsum("Aik,kjby->Aijby", C4, Sig)
        Sd_C4 = np.einsum("ikax,Akj->Aijax", Sd, C4)
        JA12 = (np.einsum("pax,Aijby->Apijaxby", Mc, C4_Sig) + np.einsum("Aijax,pby->Apijaxby", Sd_C4, Ms)).reshape(120, 4, 4, 2, 2, 2, 2)
        A12_00, JA12_00 = np.einsum("jiczcz->ji", A12), np.einsum("Ajiczcz->Aji", JA12)
        A12_R, JA12_R = np.einsum("jicxcz->jixz", A12), np.einsum("Ajicxcz->Ajixz", JA12)
        A12_L, JA12_L = np.einsum("jiazcz->jiac", A12), np.einsum("Ajiazcz->Ajiac", JA12)

        B_SS = np.einsum("ikax,kjby->ijaxby", Sig, Sig)
        Sig_C4 = np.einsum("ikax,Akj->Aijax", Sig, C4)
        JB_SS = (np.einsum("pax,Aijby->Apijaxby", Ms, C4_Sig) + np.einsum("Aijax,pby->Apijaxby", Sig_C4, Ms)).reshape(120, 4, 4, 2, 2, 2, 2)
        B_SdSd = np.transpose(B_SS.conj(), (1, 0, 4, 5, 2, 3))
        JB_SdSd = np.transpose(JB_SS.conj(), (0, 2, 1, 5, 6, 3, 4))

        Hs = []
        # 1. Phi^4 (2)
        HP1 = np.zeros((188, 188)); HP1[slP, slP] = 2.0 * trP * np.eye(8) + 2.0 * np.outer(JtrP, JtrP)
        Hs.append(HP1)
        Hs.append(self._H_pair(slP, JP_R, slP, np.swapaxes(JP_R, 1, 2),
                               [(slP, slP, 2.0 * self._sym(np.einsum("pqxy,yx->pq", self.PR_bas, P_R)))]))
        # 2. Del^4 (8)
        HD0 = np.zeros((188, 188)); HD0[slD, slD] = 2.0 * nD * np.eye(60) + 2.0 * np.outer(JnD, JnD)
        H_D10 = self._H_pair(slD, JC_D, slD, np.swapaxes(JC_D, 1, 2), [(slD, slD, 2.0 * self._sym(np.einsum("pqij,ji->pq", self.DC_bas, C_D)))])
        H_D01 = self._H_pair(slD, JR_D, slD, np.swapaxes(JR_D, 1, 2), [(slD, slD, 2.0 * self._sym(np.einsum("pqab,ba->pq", self.DR_bas, R_D)))])
        Hs.extend([
            HD0, H_D10, H_D01,
            self._H_pair(slD, JM_cr, slD, np.transpose(JM_cr, (0, 2, 1, 4, 3)), [(slD, slD, 2.0 * self._sym(np.einsum("pqijab,jiba->pq", self.DMcr_bas, M_cr)))]),
            self._H_pair(slD, JM_rp, slD, np.transpose(JM_rp, (0, 3, 4, 1, 2)), [(slD, slD, 2.0 * self._sym(np.einsum("pqijkl,klij->pq", self.DMrp_bas, M_rp)))]),
            self._H_pair(slD, JM_cp, slD, np.transpose(JM_cp, (0, 3, 4, 1, 2)), [(slD, slD, 2.0 * self._sym(np.einsum("pqabcd,cdab->pq", self.DMcp_bas, M_cp)))]),
            H_D10.copy(), H_D01.copy(),
        ])
        # 3. Phi^2 Del^2 (2)
        Hs.append(self._H_pair(slP, JtrP[:, None], slD, JnD[:, None], [(slP, slP, nD * np.eye(8)), (slD, slD, trP * np.eye(60))]))
        Hs.append(self._H_pair(slP, JP_R, slD, np.swapaxes(JR_D, 1, 2),
                               [(slP, slP, self._sym(np.einsum("pqab,ba->pq", self.PR_bas, R_D))),
                                (slD, slD, self._sym(np.einsum("pqab,ba->pq", self.DR_bas, P_R)))]))
        # 4. Phi Sig Del^2 (2)
        PS_col = np.einsum("ax,ijax->ij", Pc, Sig)
        JPS_col = np.zeros((128, 4, 4), dtype=np.complex128)
        JPS_col[:8] = np.einsum("pax,ijax->pij", Mc, Sig)
        JPS_col[8:] = np.einsum("ax,Aij,qax->Aqij", Pc, C4, Ms).reshape(120, 4, 4)
        H_PS_1 = 2.0 * np.real(np.einsum("pq,A->pAq", m_PS, np.einsum("Aij,ji->A", C4, C_D)).reshape(8, 120))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_col, slD, np.swapaxes(JC_D, 1, 2),
                               [(slP, slS, H_PS_1), (slS, slP, H_PS_1.T),
                                (slD, slD, 2.0 * self._sym(np.einsum("pqji,ij->pq", self.DC_bas, PS_col)))]))
        PS_full = np.einsum("ax,ijay->ijxy", Pc, Sig)
        JPS_full = np.zeros((128, 4, 4, 2, 2), dtype=np.complex128)
        JPS_full[:8] = np.einsum("pax,ijay->pijxy", Mc, Sig)
        JPS_full[8:] = np.einsum("ax,Aij,qay->Aqijxy", Pc, C4, Ms).reshape(120, 4, 4, 2, 2)
        H_PS_2 = 2.0 * np.real(np.einsum("pax,qay,Axy->pAq", Mc, Ms, np.einsum("Aij,jiyx->Axy", C4, M_cr)).reshape(8, 120))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_full, slD, np.transpose(JM_cr, (0, 2, 1, 4, 3)),
                               [(slP, slS, H_PS_2), (slS, slP, H_PS_2.T),
                                (slD, slD, 2.0 * self._sym(np.einsum("pqjiyx,ijxy->pq", self.DMcr_bas, PS_full)))]))
        # 5. Phi^2 Sig^2 (6)
        Hs.extend([
            self._H_pair(slP, JtrP[:, None], slS, JtrS[:, None], [(slP, slP, trS * np.eye(8)), (slS, slS, trP * np.eye(120))]),
            self._H_pair(slP, JP_R, slS, np.swapaxes(JS_R, 1, 2),
                         [(slP, slP, self._sym(np.einsum("pquv,vu->pq", self.PR_bas, S_R))),
                          (slS, slS, self._kron_S(I15, np.einsum("pqvu,uv->pq", self.PR_bas, P_R)))]),
            self._H_pair(slP, JP_L, slS, np.swapaxes(JS_L, 1, 2),
                         [(slP, slP, self._sym(np.einsum("pqcd,dc->pq", PL_bas, S_L))),
                          (slS, slS, self._kron_S(I15, np.einsum("pqdc,cd->pq", PL_bas, P_L)))]),
            self._H_pair(slP, JP_LR, slS, np.transpose(JS_LR, (0, 3, 4, 1, 2)),
                         [(slP, slP, self._sym(np.einsum("pqcudv,dvcu->pq", self.MM_cu, S_LR))),
                          (slS, slS, self._kron_S(I15, np.einsum("pqdvcu,cudv->pq", self.MM_cu, P_LR)))]),
            self._H_pair(slP, 2.0 * JPP_c, slS, JT_SS,
                         [(slP, slP, 2.0 * self._sym(np.einsum("pqaxby,axby->pq", self.MM_cc, T_SS))),
                          (slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,axby->pq", self.MM_uu, PP_c)))]),
            self._H_pair(slP, 2.0 * np.transpose(JPP_c, (0, 1, 4, 3, 2)), slS, JT_SS,
                         [(slP, slP, 2.0 * self._sym(np.einsum("pqaybx,axby->pq", self.MM_cc, T_SS))),
                          (slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,aybx->pq", self.MM_uu, PP_c)))]),
        ])
        # 6. Phi Sig^3 (4)
        H_PS_31 = 2.0 * np.real(np.einsum("pq,A->pAq", m_PS, np.einsum("Aij,ji->A", C4, A12_00)).reshape(8, 120))
        H_SS_31 = 2.0 * self._kron_S(np.einsum("ABji,ij->AB", self.CC_mat, PS_col), np.einsum("pqczcz->pq", self.MM_cu))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_col, slS, np.swapaxes(JA12_00, 1, 2), [(slP, slS, H_PS_31), (slS, slP, H_PS_31.T), (slS, slS, H_SS_31)]))
        H_PS_32 = 2.0 * np.real(np.einsum("paz,qax,Azx->pAq", Mc, Ms, np.einsum("Aij,jixz->Azx", C4, A12_R)).reshape(8, 120))
        H_SS_32 = 2.0 * self._sym(np.einsum("ABji,pqcxcz,ijzx->ApBq", self.CC_mat, self.MM_cu, PS_full).reshape(120, 120))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_full, slS, np.transpose(JA12_R, (0, 2, 1, 4, 3)), [(slP, slS, H_PS_32), (slS, slP, H_PS_32.T), (slS, slS, H_SS_32)]))
        PS_L = np.einsum("cx,ijax->ijca", Pc, Sig)
        JPS_L = np.zeros((128, 4, 4, 2, 2), dtype=np.complex128)
        JPS_L[:8] = np.einsum("pcx,ijax->pijca", Mc, Sig)
        JPS_L[8:] = np.einsum("cx,Aij,qax->Aqijca", Pc, C4, Ms).reshape(120, 4, 4, 2, 2)
        H_PS_33 = 2.0 * np.real(np.einsum("pcx,qax,Aca->pAq", Mc, Ms, np.einsum("Aij,jiac->Aca", C4, A12_L)).reshape(8, 120))
        H_SS_33 = 2.0 * self._sym(np.einsum("ABji,pqazcz,ijca->ApBq", self.CC_mat, self.MM_cu, PS_L).reshape(120, 120))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_L, slS, np.transpose(JA12_L, (0, 2, 1, 4, 3)), [(slP, slS, H_PS_33), (slS, slP, H_PS_33.T), (slS, slS, H_SS_33)]))
        PS_all = np.einsum("cz,ijax->ijczax", Pc, Sig)
        JPS_all = np.zeros((128, 4, 4, 2, 2, 2, 2), dtype=np.complex128)
        JPS_all[:8] = np.einsum("pcz,ijax->pijczax", Mc, Sig)
        JPS_all[8:] = np.einsum("cz,Aij,qax->Aqijczax", Pc, C4, Ms).reshape(120, 4, 4, 2, 2, 2, 2)
        H_PS_34 = 2.0 * np.real(np.einsum("pcz,qax,Aczax->pAq", Mc, Ms, np.einsum("Aij,jiaxcz->Aczax", C4, A12)).reshape(8, 120))
        H_SS_34 = 2.0 * self._sym(np.einsum("ABji,pqaxcz,ijczax->ApBq", self.CC_mat, self.MM_cu, PS_all).reshape(120, 120))
        Hs.append(self._H_pair(slPS, 2.0 * JPS_all, slS, np.transpose(JA12, (0, 2, 1, 5, 6, 3, 4)), [(slP, slS, H_PS_34), (slS, slP, H_PS_34.T), (slS, slS, H_SS_34)]))
        # 7. Sig^2 Del^2 (8)
        A_C1 = np.einsum("ijax,kiax->jk", Sd, Sig)
        JA_C1 = (np.einsum("Aij,pax,kiax->Apjk", C4, Mc, Sig) + np.einsum("ijax,Bki,qax->Bqjk", Sd, C4, Ms)).reshape(120, 4, 4)
        A_C1R = np.einsum("ijax,kiay->jkxy", Sd, Sig)
        JA_C1R = (np.einsum("Aij,pax,kiay->Apjkxy", C4, Mc, Sig) + np.einsum("ijax,Bki,qay->Bqjkxy", Sd, C4, Ms)).reshape(120, 4, 4, 2, 2)
        SS_R0 = np.einsum("ijax,klax->ijkl", Sd, Sig)
        JSS_R0 = (np.einsum("Aij,pax,klax->Apijkl", C4, Mc, Sig) + np.einsum("ijax,Bkl,qax->Bqijkl", Sd, C4, Ms)).reshape(120, 4, 4, 4, 4)
        SS_R1 = np.einsum("ijax,klay->ijklxy", Sd, Sig)
        JSS_R1 = (np.einsum("Aij,pax,klay->Apijklxy", C4, Mc, Sig) + np.einsum("ijax,Bkl,qay->Bqijklxy", Sd, C4, Ms)).reshape(120, 4, 4, 4, 4, 2, 2)
        Hs.extend([
            self._H_pair(slS, JtrS[:, None], slD, JnD[:, None], [(slS, slS, nD * np.eye(120)), (slD, slD, trS * np.eye(60))]),
            self._H_pair(slS, JS_R, slD, np.swapaxes(JR_D, 1, 2),
                         [(slS, slS, self._kron_S(I15, np.einsum("pqxy,yx->pq", self.PR_bas, R_D))),
                          (slD, slD, self._sym(np.einsum("pqyx,xy->pq", self.DR_bas, S_R)))]),
            self._H_pair(slS, JA_C1, slD, JC_D,
                         [(slS, slS, self._kron_S(np.einsum("BAkj,jk->AB", self.CC_mat, C_D), m_PS)),
                          (slD, slD, self._sym(np.einsum("pqjk,jk->pq", self.DC_bas, A_C1)))]),
            self._H_pair(slS, JA_C1R, slD, np.transpose(JM_cr, (0, 1, 2, 4, 3)),
                         [(slS, slS, self._sym(np.einsum("BAkj,pqxy,jkyx->ApBq", self.CC_mat, self.PR_bas, M_cr).reshape(120, 120))),
                          (slD, slD, self._sym(np.einsum("pqjkyx,jkxy->pq", self.DMcr_bas, A_C1R)))]),
            self._H_pair(slS, JA12_00, slD, np.swapaxes(JC_D, 1, 2),
                         [(slS, slS, self._kron_S(np.einsum("ABij,ji->AB", self.CC_mat, C_D), m_PS)),
                          (slD, slD, self._sym(np.einsum("pqji,ij->pq", self.DC_bas, A12_00)))]),
            self._H_pair(slS, JA12_R, slD, np.transpose(JM_cr, (0, 2, 1, 4, 3)),
                         [(slS, slS, self._sym(np.einsum("ABij,pqxy,jiyx->ApBq", self.CC_mat, self.PR_bas, M_cr).reshape(120, 120))),
                          (slD, slD, self._sym(np.einsum("pqjiyx,ijxy->pq", self.DMcr_bas, A12_R)))]),
            self._H_pair(slS, JSS_R0, slD, np.transpose(JM_rp, (0, 3, 1, 4, 2)),
                         [(slS, slS, self._kron_S(np.einsum("ABijkl,jlik->AB", self.CC_4, M_rp), m_PS)),
                          (slD, slD, self._sym(np.einsum("pqjlik,ijkl->pq", self.DMrp_bas, SS_R0)))]),
            self._H_pair(slS, JSS_R1, slD, np.transpose(JM_full_D, (0, 3, 1, 4, 2, 5, 6)),
                         [(slS, slS, self._sym(np.einsum("ABijkl,pqxy,jlikxy->ApBq", self.CC_4, self.PR_bas, M_full_D).reshape(120, 120))),
                          (slD, slD, self._sym(np.einsum("pqjlikxy,ijklxy->pq", self.DMfull_bas, SS_R1)))]),
        ])
        # 8. Sig^4 (16)
        HS0 = np.zeros((188, 188)); HS0[slS, slS] = 2.0 * trS * np.eye(120) + 2.0 * np.outer(JtrS, JtrS)
        Hs.extend([
            HS0,
            self._H_pair(slS, JS_R, slS, np.swapaxes(JS_R, 1, 2), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqxy,yx->pq", self.PR_bas, S_R)))]),
            self._H_pair(slS, JS_L, slS, np.swapaxes(JS_L, 1, 2), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqab,ba->pq", PL_bas, S_L)))]),
            self._H_pair(slS, JS_LR, slS, np.transpose(JS_LR, (0, 3, 4, 1, 2)), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,byax->pq", self.MM_cu, S_LR)))]),
            self._H_pair(slS, JT_SdSd, slS, JT_SS, [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,axby->pq", self.MM_uu, T_SdSd)))]),
            self._H_pair(slS, JT_SdSd, slS, np.transpose(JT_SS, (0, 1, 4, 3, 2)), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqaybx,axby->pq", self.MM_uu, T_SdSd)))]),
            self._H_pair(slS, JT_SdSd, slS, np.transpose(JT_SS, (0, 3, 2, 1, 4)), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqbxay,axby->pq", self.MM_uu, T_SdSd)))]),
            self._H_pair(slS, JT_SdSd, slS, np.transpose(JT_SS, (0, 3, 4, 1, 2)), [(slS, slS, 2.0 * self._kron_S(I15, np.einsum("pqbyax,axby->pq", self.MM_uu, T_SdSd)))]),
            self._H_pair(slS, JA12_00, slS, np.swapaxes(JA12_00, 1, 2), [(slS, slS, 2.0 * self._kron_S(np.einsum("ABij,ji->AB", self.CC_mat, A12_00), m_PS))]),
            self._H_pair(slS, JA12_R, slS, np.transpose(JA12_R, (0, 2, 1, 4, 3)), [(slS, slS, 2.0 * self._sym(np.einsum("ABij,pqxy,jiyx->ApBq", self.CC_mat, self.PR_bas, A12_R).reshape(120, 120)))]),
            self._H_pair(slS, JA12_L, slS, np.transpose(JA12_L, (0, 2, 1, 4, 3)), [(slS, slS, 2.0 * self._sym(np.einsum("ABij,pqab,jiba->ApBq", self.CC_mat, PL_bas, A12_L).reshape(120, 120)))]),
            self._H_pair(slS, JA12, slS, np.transpose(JA12, (0, 2, 1, 5, 6, 3, 4)), [(slS, slS, 2.0 * self._sym(np.einsum("ABij,pqaxby,jibyax->ApBq", self.CC_mat, self.MM_cu, A12).reshape(120, 120)))]),
            self._H_pair(slS, np.transpose(JB_SdSd, (0, 1, 2, 5, 6, 3, 4)), slS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                         [(slS, slS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijbyax->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]),
            self._H_pair(slS, np.transpose(JB_SdSd, (0, 1, 2, 5, 4, 3, 6)), slS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                         [(slS, slS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijbxay->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]),
            self._H_pair(slS, np.transpose(JB_SdSd, (0, 1, 2, 3, 6, 5, 4)), slS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                         [(slS, slS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijaybx->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]),
            self._H_pair(slS, JB_SdSd, slS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                         [(slS, slS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijaxby->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]),
        ])
        return np.array(Hs, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Theorem 4.1: Derive Exact 43-Coupling Tensors from Scratch in Pure NumPy
# ---------------------------------------------------------------------------
class Exact188Algebra:
    def __init__(self):
        t0 = time.time()
        self.hess_eng = PureNumpyHessian48()
        self.G4, self.GL, self.GR = build_g422_generators_188()
        names_48 = [x[0] for x in CANDIDATE_DEGREES_48]
        degs_48 = np.array([x[1] for x in CANDIDATE_DEGREES_48], dtype=np.int64)

        rng = np.random.default_rng(20260414)
        n_pts = 56
        self.phis = rng.normal(size=(n_pts, 188)) * 0.35
        M_all = np.array([self.hess_eng.eval_values_48(p) for p in self.phis])

        # Check 1: exact G_422 gauge invariance across all 48 CP-even candidates
        R_rand = (sum(rng.normal() * M for M in self.G4)
                  + sum(rng.normal() * M for M in self.GL)
                  + sum(rng.normal() * M for M in self.GR))
        U_g = expm(0.15 * R_rand)
        v0 = M_all[0]
        v1 = self.hess_eng.eval_values_48(U_g @ self.phis[0])
        self.gauge_inv_max_rel_err = float(np.max(np.abs(v1 - v0) / (np.abs(v0) + 1.0)))
        _check(self.gauge_inv_max_rel_err < 1e-12)

        # Check 2: exact rank = 43 via SVD + QR column-pivoted basis (keeping Phi4_1, Phi4_2 first)
        _, sv, _ = np.linalg.svd(M_all, full_matrices=False)
        rank = int(np.sum(sv > 1e-10 * sv[0]))
        _check(rank == 43, f"Expected rank 43, got {rank}")
        kept = [0, 1]
        rem = [i for i in range(48) if i not in kept]
        Q0, _ = np.linalg.qr(M_all[:, kept])
        M_rem = M_all[:, rem] - Q0 @ (Q0.T @ M_all[:, rem])
        _, _, piv = qr(M_rem, pivoting=True)
        kept += [rem[p] for p in piv[:rank - len(kept)]]
        self.kept_idx = np.array(kept, dtype=np.int64)
        self.names = [names_48[i] for i in self.kept_idx]
        self.degs = degs_48[self.kept_idx]
        self.K = rank
        self.A_bas = M_all[:, self.kept_idx]
        self.A_pinv = np.linalg.pinv(self.A_bas)
        self.sv_rank_ratio = float(sv[rank] / sv[rank - 1])
        self.cond_A = float(np.linalg.cond(self.A_bas))

        # Check 3: exact 43x43x43 scalar-loop tensor S[k,i,j] via pure-NumPy analytical Hessians
        T_gram = np.zeros((n_pts, rank, rank), dtype=np.float64)
        for m in range(n_pts):
            H = self.hess_eng.eval_hessians_48(self.phis[m])[self.kept_idx]
            Hf = H.reshape(rank, -1)
            T_gram[m] = 0.5 * (Hf @ Hf.T)
        T_flat = T_gram.reshape(n_pts, rank * rank)
        S_flat = self.A_pinv @ T_flat
        res_S = self.A_bas @ S_flat - T_flat
        norms_T = np.linalg.norm(T_flat, axis=0)
        res_norms = np.linalg.norm(res_S, axis=0)
        nz_mask = norms_T > 1e-8
        self.max_S_closure_err = float(np.max(res_norms[nz_mask] / norms_T[nz_mask]))
        self.max_S_zero_pair_abs_err = float(np.max(res_norms[~nz_mask])) if np.any(~nz_mask) else 0.0
        _check(self.max_S_closure_err < 1e-10 and self.max_S_zero_pair_abs_err < 1e-10)
        self.S = S_flat.reshape(rank, rank, rank)

        # Rational structure check: 16 * S[k,i,j] exact integers!
        S16 = 16.0 * self.S
        self.max_S_16th_rational_err = float(np.max(np.abs(S16 - np.round(S16))))
        self.S_nonzero_count = int(np.sum(np.abs(np.round(S16)) > 0))
        _check(self.max_S_16th_rational_err < 1e-8)

        # Pure Phi Paper IX cross-check: (32, 32, 12; 0, 24, 16)
        self.phi_scalar_coeffs = [
            float(self.S[0, 0, 0]), float(2.0 * self.S[0, 0, 1]), float(self.S[0, 1, 1]),
            float(self.S[1, 0, 0]), float(2.0 * self.S[1, 0, 1]), float(self.S[1, 1, 1]),
        ]
        exp_phi_s = [32.0, 32.0, 12.0, 0.0, 24.0, 16.0]
        self.phi_scalar_max_err = max(abs(a - b) for a, b in zip(self.phi_scalar_coeffs, exp_phi_s))
        _check(self.phi_scalar_max_err < 1e-10)

        # Check 4: exact 43x6 gauge-box matrix G[k,m]
        def gbox(g4, gL, gR):
            out = np.zeros(n_pts)
            for m in range(n_pts):
                p = self.phis[m]
                vecs = [g4 * (R @ p) for R in self.G4] + [gL * (R @ p) for R in self.GL] + [gR * (R @ p) for R in self.GR]
                Vmat = np.array(vecs)
                MG2 = Vmat @ Vmat.T
                out[m] = 1.5 * float(np.sum(MG2 * MG2))
            return out

        gb4, gbL, gbR = gbox(1, 0, 0), gbox(0, 1, 0), gbox(0, 0, 1)
        gb4L = gbox(1, 1, 0) - gb4 - gbL
        gb4R = gbox(1, 0, 1) - gb4 - gbR
        gbLR = gbox(0, 1, 1) - gbL - gbR
        G_pts = np.column_stack([gb4, gbL, gbR, gb4L, gb4R, gbLR])
        self.G = self.A_pinv @ G_pts
        self.max_G_closure_err = float(np.max(
            np.linalg.norm(self.A_bas @ self.G - G_pts, axis=0) / np.maximum(np.linalg.norm(G_pts, axis=0), 1e-12)
        ))
        _check(self.max_G_closure_err < 1e-11)
        G8 = 8.0 * self.G
        self.max_G_8th_rational_err = float(np.max(np.abs(G8 - np.round(G8))))
        self.G_nonzero_count = int(np.sum(np.abs(np.round(G8)) > 0))
        _check(self.max_G_8th_rational_err < 1e-9)

        self.phi_gauge_coeffs = [float(self.G[0, 1]), float(self.G[0, 2]), float(self.G[0, 5]), float(self.G[1, 5])]
        exp_phi_g = [1.125, 1.125, 3.75, -3.0]
        self.phi_gauge_max_err = max(abs(a - b) for a, b in zip(self.phi_gauge_coeffs, exp_phi_g))
        _check(self.phi_gauge_max_err < 1e-11)

        # Check 5: Direct ODE RHS vs unreduced 188x188 Hessian Coleman-Weinberg beta!
        gX = 0.585
        Z3 = np.zeros((3, 3), dtype=np.complex128)
        Y1t = np.diag([0, 0, gX]).astype(np.complex128)
        S1t = np.diag([0, 0, 2.0 * gX]).astype(np.complex128)
        fRt = np.diag([0, 0, math.sqrt(8.0) * gX]).astype(np.complex128)
        c0, ic_res = self.build_spectral_ic(Y1t, Z3, S1t, Z3, fRt, gX, xi=1.0, canonical_rescale=True)
        F0, f_res = self.eval_ferm_box_coeffs(Y1t, Z3, S1t, Z3, fRt)
        g4, gL, gR = 0.59, 0.55, 0.51
        g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
        g_mon = np.array([g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs])
        gam_v = np.array([4.0 * gX ** 2 - 2.25 * (gLs + gRs),
                          4.0 * gX ** 2 - (12.0 * g4s + 2.25 * (gLs + gRs)),
                          4.0 * gX ** 2 - (13.5 * g4s + 6.0 * gRs)])
        dc_43 = np.einsum("kij,i,j->k", self.S, c0, c0) + self.G @ g_mon + (self.degs @ gam_v) * c0 + F0
        Y_arr = build_188_yukawas(Y1t, Z3, S1t, Z3, fRt)
        rng_chk = np.random.default_rng(77)
        max_ode_err = 0.0
        for _ in range(5):
            p = rng_chk.normal(size=188) * 0.3
            b_dir = direct_cw_beta_188(p, Y_arr, Y_arr, self.G4, self.GL, self.GR, g4, gL, gR, gX, xi=1.0)
            b_43 = float(self.eval_invs(p) @ dc_43)
            max_ode_err = max(max_ode_err, abs(b_43 - b_dir) / (abs(b_dir) + 1e-12))
        self.direct_cw_ode_max_rel_err = float(max_ode_err)
        self.direct_cw_ic_res = float(ic_res)
        self.direct_cw_f_res = float(f_res)
        _check(self.direct_cw_ode_max_rel_err < 1e-11)
        self.tensor_derivation_sec = float(time.time() - t0)

    def eval_invs(self, phi: np.ndarray) -> np.ndarray:
        return self.hess_eng.eval_values_48(phi)[self.kept_idx]

    def project_V(self, V_on_phis: np.ndarray) -> tuple[np.ndarray, float]:
        c = self.A_pinv @ V_on_phis
        res = float(np.linalg.norm(self.A_bas @ c - V_on_phis) / (np.linalg.norm(V_on_phis) + 1e-30))
        return c, res

    def eval_ferm_box_coeffs(self, Y1, Y2, S1, S2, fR) -> tuple[np.ndarray, float]:
        Y_all = build_188_yukawas(Y1, Y2, S1, S2, fR)
        M = np.tensordot(self.phis, Y_all, axes=([1], [0]))
        A = np.matmul(np.conj(np.swapaxes(M, 1, 2)), M)
        bf = -np.real(np.einsum("mij,mji->m", A, A))
        return self.project_V(bf)

    def build_spectral_ic(self, Y1X, Y2X, S1X, S2X, fRX, gX: float, xi: float, canonical_rescale: bool = True):
        Y_phys = build_188_yukawas(Y1X, Y2X, S1X, S2X, fRX)
        if canonical_rescale:
            trP = float(np.real(np.trace(Y1X.conj().T @ Y1X + Y2X.conj().T @ Y2X)))
            trS = float(np.real(np.trace(S1X.conj().T @ S1X + S2X.conj().T @ S2X)))
            trD = float(np.real(np.trace(fRX.conj().T @ fRX)))
            s_phi = gX / math.sqrt(trP) if trP > 0 else 0.0
            s_sig = 2.0 * gX / math.sqrt(trS) if trS > 0 else 0.0
            s_del = math.sqrt(8.0) * gX / math.sqrt(trD) if trD > 0 else 0.0
            Y_use = np.concatenate([Y_phys[:8] * s_phi, Y_phys[8:128] * s_sig, Y_phys[128:] * s_del], axis=0)
        else:
            Y_use = Y_phys
        M = np.tensordot(self.phis, Y_use, axes=([1], [0]))
        A = np.matmul(np.conj(np.swapaxes(M, 1, 2)), M)
        V_cl = np.real(np.einsum("mij,mji->m", A, A)) / (8.0 * gX ** 2)
        r2 = np.sum(self.phis ** 2, axis=1)
        V_fd = -(gX ** 2 / 24.0) * xi * (r2 ** 2)
        return self.project_V(V_cl + V_fd)


# ---------------------------------------------------------------------------
# 4. Theorem 4.2: Untruncated 68-Scalar (9-Invariant) vs Radial-Truncated n_d = 1
# ---------------------------------------------------------------------------
def verify_68scalar_vs_radial_truncation(alg: Exact188Algebra, sp_mh_273: CubicSpline) -> dict:
    sol_sm = run_sm_2loop(restore_tree_quad=False)
    g4_I, gL_I, gR_I, yt_I, lam_sm_I = ps_couplings_at_MI(sol_sm, M_I_BENCH)
    fcrit_I = f_R_crit_cw(g4_I, gR_I)
    tI, tX = math.log(M_I_BENCH), math.log(M_X_1BI_BENCH)

    pd_idx = [i for i in range(alg.K) if alg.degs[i, 1] == 0]
    inv_names = [alg.names[i] for i in pd_idx]
    _check(len(pd_idx) == 9)
    p_id = {n: i for i, n in enumerate(inv_names)}
    S_pd = alg.S[np.ix_(pd_idx, pd_idx, pd_idx)]
    G_pd = alg.G[pd_idx, :]
    degs_pd = alg.degs[pd_idx, :]

    Z3 = np.zeros((3, 3), dtype=np.complex128)
    F_y4 = alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, Z3)[0][pd_idx]
    F_fR = alg.eval_ferm_box_coeffs(Z3, Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0][pd_idx]
    F_mix = (alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0]
             - alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, Z3)[0]
             - alg.eval_ferm_box_coeffs(Z3, Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0])[pd_idx]

    # Build 403 stability directions on S^67 (400 random + rank-4 I_4 x I_2 + rank-2 Phi + rank-1 Del_R^0)
    rng = np.random.default_rng(777)
    rnd68 = np.zeros((400, 188))
    rnd68[:, :8] = rng.normal(size=(400, 8))
    rnd68[:, 128:] = rng.normal(size=(400, 60))
    rnd68 /= np.linalg.norm(rnd68, axis=1, keepdims=True)
    p_iso = np.zeros(188)
    for sc_i in (0, 4, 7, 9):
        for sr_i in (0, 1):
            p_iso[128 + (sc_i * 3 + sr_i) * 2] = 1.0 / math.sqrt(8.0)
    p_rk2 = np.zeros(188); p_rk2[0] = p_rk2[6] = 1.0 / math.sqrt(2.0)
    p_rk1 = np.zeros(188); p_rk1[182] = 1.0
    A_stab68 = np.array([alg.eval_invs(p)[pd_idx] for p in np.vstack([rnd68, p_iso, p_rk2, p_rk1])])

    phi_s = np.zeros(188); phi_s[182] = math.sqrt(2.0)
    is_ = alg.eval_invs(phi_s)[pd_idx]

    # Part A: Radial-truncated n_d = 1 benchmark at rho_nu = 1.00 (CCvS 2015 / Paper IX Remark 2.3)
    radial_rows = []
    for tb in (2.0, 2.2, 2.4):
        sb, cb = tb / math.sqrt(1.0 + tb ** 2), 1.0 / math.sqrt(1.0 + tb ** 2)
        up = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                       [g4_I, gL_I, gR_I, yt_I / sb, fcrit_I, 0, 0, 0, 0], dense_output=True, rtol=1e-11, atol=1e-13)
        _check(up.success and abs(up.t[-1] - tX) < 1e-6)
        g4X, gLX, gRX, y4X, fRX = [float(up.y[k, -1]) for k in range(5)]
        gX = (g4X + gLX + gRX) / 3.0

        def eval_nd1(xi, portal_proj_sb2: bool = False):
            l1_0 = -(gX ** 2 / 6.0) * xi
            l2_0 = gX ** 2
            lp_0 = (4.0 * gX ** 2 * (sb ** 2 if portal_proj_sb2 else 1.0)) - (gX ** 2 / 3.0) * xi
            ls_0 = 8.0 * gX ** 2 - (gX ** 2 / 6.0) * xi
            sol = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 1.0), [tX, tI],
                            [g4X, gLX, gRX, y4X, fRX, l1_0, l2_0, lp_0, ls_0], rtol=1e-10, atol=1e-12)
            _check(sol.success and abs(sol.t[-1] - tI) < 1e-6)
            l1, l2, lp, ls = [float(sol.y[k, -1]) for k in (5, 6, 7, 8)]
            _check(ls > 0.0)
            lH = l1 + (sb ** 4 + cb ** 4) * l2
            lsm = lH - (lp ** 2) / (4.0 * ls)
            mh = mh_from_lam_exact(lsm, tI, sp_mh_273)
            return {"lam_H_I": lH, "lam_p_I": lp, "lam_s_I": ls, "lam_SM_I": lsm, "M_h_GeV": mh}

        r0 = eval_nd1(0.0, False)
        r0_proj = eval_nd1(0.0, True)
        xi_star = float(brentq(lambda x: eval_nd1(x, False)["M_h_GeV"] - M_H_CEN, 0.0, 11.0 / 6.0, xtol=1e-5))
        xi_star_proj = float(brentq(lambda x: eval_nd1(x, True)["M_h_GeV"] - M_H_CEN, 0.0, 4.0, xtol=1e-5))
        r_star = eval_nd1(xi_star, False)
        _check(0.0 < xi_star < 11.0 / 6.0)
        radial_rows.append({
            "tan_beta": tb, "g_X": _num(gX),
            "M_h_at_Xi0_GeV": _num(r0["M_h_GeV"]),
            "Xi_star_for_125p20": _num(xi_star),
            "within_causal_bound_11_6_unprojected": bool(xi_star < 11.0 / 6.0),
            "M_h_at_Xi0_sin2b_portal_GeV": _num(r0_proj["M_h_GeV"]),
            "Xi_star_sin2b_portal": _num(xi_star_proj),
            "within_causal_bound_11_6_sin2b_proj": bool(xi_star_proj < 11.0 / 6.0),
            "lam_SM_at_Xi_star": _num(r_star["lam_SM_I"]),
        })

    # Part B: Exact untruncated 68-scalar (9-invariant) scan & exact rho_nu* locus
    untrunc_rho_scan = []
    rho_star_table = []
    for tb in (2.0, 5.0):
        sb, cb = tb / math.sqrt(1.0 + tb ** 2), 1.0 / math.sqrt(1.0 + tb ** 2)
        up = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                       [g4_I, gL_I, gR_I, yt_I / sb, fcrit_I, 0, 0, 0, 0], dense_output=True, rtol=1e-11, atol=1e-13)
        _check(up.success and abs(up.t[-1] - tX) < 1e-6)
        gX = float(np.mean(up.y[:3, -1]))
        phi_H = math.sqrt(2.0) * (sb * np.eye(1, 188, 0).ravel() + cb * np.eye(1, 188, 6).ravel())
        iH, iHS = alg.eval_invs(phi_H)[pd_idx], alg.eval_invs(phi_H + phi_s)[pd_idx]

        def run_68(rho: float, xi: float, rz: float = 1.0, delta_dt: float = 0.0):
            a_y, b_y = 12.0 + 4.0 * rho ** 2, 12.0 + 4.0 * rho ** 4
            c0 = np.zeros(9)
            c0[p_id["Phi4_2"]] = rz * 16.0 * (gX ** 2) * b_y / (a_y ** 2)
            c0[p_id["Del4_11"]] = rz * 8.0 * (gX ** 2)
            c0[p_id["Phi2Del2_2"]] = rz * 64.0 * (gX ** 2) * (rho ** 2) / a_y
            net_dt = delta_dt - xi / 6.0
            c0[p_id["Phi4_1"]] += net_dt * (gX ** 2)
            c0[p_id["Del4_00"]] += net_dt * (gX ** 2)
            c0[p_id["Phi2Del2_1"]] += 2.0 * net_dt * (gX ** 2)

            def rhs9(t, c):
                g4, gL, gR, y4, fR = up.sol(t)[:5]
                g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
                gmon = np.array([g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs])
                gam = np.array([(3.0 + rho ** 2) * y4 ** 2 - 2.25 * (gLs + gRs), 0.0, 0.5 * fR ** 2 - (13.5 * g4s + 6.0 * gRs)])
                F = ((3.0 + rho ** 4) / 4.0) * (y4 ** 4) * F_y4 + (fR ** 4) * F_fR + (rho ** 2) * (y4 ** 2 * fR ** 2) * F_mix
                return K1 * (np.einsum("kij,i,j->k", S_pd, c, c) + G_pd @ gmon + (degs_pd @ gam) * c + F)

            sol = solve_ivp(rhs9, [tX, tI], c0, dense_output=True, method="Radau", rtol=1e-10, atol=1e-12)
            _check(sol.success and abs(sol.t[-1] - tI) < 1e-6)
            cI = sol.y[:, -1]
            lH, ls, lp = float(iH @ cI), float(is_ @ cI), float((iHS - iH - is_) @ cI)
            dlam = (lp ** 2) / (4.0 * ls) if ls > 0 else float("nan")
            lsm = lH - dlam
            mv = min(float(np.min(A_stab68 @ sol.sol(tv))) for tv in np.linspace(tI, tX, 10))
            mh = mh_from_lam_exact(lsm, tI, sp_mh_273)
            return {"lam_H_I": lH, "lam_p_I": lp, "lam_s_I": ls, "dlam": dlam, "lam_SM_I": lsm,
                    "M_h_GeV": mh, "minV_68": mv, "cI": cI, "sol": sol}

        for rho in (0.0, 0.367, 0.65, 0.80, 1.00):
            for xi in (0.0, 0.530, 1.023, 11.0 / 6.0):
                res = run_68(rho, xi)
                untrunc_rho_scan.append({
                    "tan_beta": tb, "rho_nu": rho, "Xi": _num(xi),
                    "lam_H_I": _num(res["lam_H_I"]), "lam_p_I": _num(res["lam_p_I"]),
                    "lam_s_I": _num(res["lam_s_I"]), "dlam": _num(res["dlam"]),
                    "lam_SM_I": _num(res["lam_SM_I"]), "M_h_GeV": _num(res["M_h_GeV"]),
                    "minV_68": _num(res["minV_68"]),
                })

        for xi in (0.0, 0.530, 1.023, 11.0 / 6.0):
            r_star = float(brentq(lambda r: run_68(r, xi)["M_h_GeV"] - M_H_CEN, 0.70, 0.88, xtol=1e-5))
            r80 = run_68(0.80, xi)
            rho_star_table.append({
                "tan_beta": tb, "Xi": _num(xi),
                "rho_nu_star_for_125p20": _num(r_star),
                "M_h_at_rho0p80_GeV": _num(r80["M_h_GeV"]),
            })

        if abs(tb - 2.0) < 1e-9:
            xi_star_rho080 = float(brentq(lambda x: run_68(0.80, x)["M_h_GeV"] - M_H_CEN, 0.0, 1.0, xtol=1e-5))
            # Verify exact below-target drive at rho_nu = 1.00, Xi = 0
            r100 = run_68(1.00, 0.0)
            _check(r100["lam_H_I"] < 0.0 and r100["lam_SM_I"] < -0.10)
            # Direct 68-scalar rank-4 I_4 x I_2 zero-crossing scale at rho_nu = 0.80, Xi = 0:
            r80_0 = run_68(0.80, 0.0)
            inv_iso_68 = alg.eval_invs(p_iso)[pd_idx]
            t_cross_68 = float(brentq(lambda tv: float(inv_iso_68 @ r80_0["sol"].sol(tv)), tI, tX, xtol=1e-9))
            mu_cross_68_rho080 = math.exp(t_cross_68)

    return {
        "M_I_GeV": M_I_BENCH, "M_X_GeV": M_X_1BI_BENCH,
        "lam_SM_Buttazzo_at_MI": _num(lam_sm_I),
        "basis_9_invariants": inv_names,
        "radial_truncated_nd1_rho1": radial_rows,
        "untruncated_68_xi_star_at_tb2_rho0p80": _num(xi_star_rho080),
        "untruncated_68_mu_cross_rank4_rho0p80_Xi0_GeV": _num(mu_cross_68_rho080),
        "untruncated_68_rho_star_table": rho_star_table,
        "untruncated_68_scan": untrunc_rho_scan,
    }


# ---------------------------------------------------------------------------
# 5. Theorem 4.3 (No-Go A): Rank-4 Delta_R / Sigma Instability & Multi-Trace Obstruction
# ---------------------------------------------------------------------------
def verify_nogo_A_rank4_and_multitrace(alg: Exact188Algebra, sp_mh_273: CubicSpline) -> dict:
    sol_sm = run_sm_2loop(restore_tree_quad=False)
    g4_I, gL_I, gR_I, yt_I, _ = ps_couplings_at_MI(sol_sm, M_I_BENCH)
    fcrit_I = f_R_crit_cw(g4_I, gR_I)
    tI, tX = math.log(M_I_BENCH), math.log(M_X_1BI_BENCH)
    Z3 = np.zeros((3, 3), dtype=np.complex128)

    # A1: Pure 60-scalar Delta_R (5 invariants)
    del_idx = [i for i in range(alg.K) if alg.degs[i, 0] == 0 and alg.degs[i, 1] == 0]
    d_names = [alg.names[i] for i in del_idx]
    _check(len(del_idx) == 5)
    d_id = {n: i for i, n in enumerate(d_names)}
    S_d = alg.S[np.ix_(del_idx, del_idx, del_idx)]
    G_d = alg.G[del_idx, :]
    F_fR_d = alg.eval_ferm_box_coeffs(Z3, Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0][del_idx]

    up = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                   [g4_I, gL_I, gR_I, yt_I, fcrit_I, 0, 0, 0, 0], dense_output=True, rtol=1e-11, atol=1e-13)
    _check(up.success and abs(up.t[-1] - tX) < 1e-6)
    gX = float(np.mean(up.y[:3, -1]))

    p_iso = np.zeros(188)
    for sc_i in (0, 4, 7, 9):
        for sr_i in (0, 1):
            p_iso[128 + (sc_i * 3 + sr_i) * 2] = 1.0 / math.sqrt(8.0)
    p_rk1 = np.zeros(188); p_rk1[182] = 1.0
    inv_iso = alg.eval_invs(p_iso)[del_idx]
    inv_rk1 = alg.eval_invs(p_rk1)[del_idx]

    def rhsD(t, c):
        g4, gL, gR, _y4, fR = up.sol(t)[:5]
        g4s, gRs = g4 ** 2, gR ** 2
        gmon = np.array([g4s ** 2, gL ** 4, gRs ** 2, g4s * gL ** 2, g4s * gRs, gL ** 2 * gRs])
        gamD = 0.5 * fR ** 2 - (13.5 * g4s + 6.0 * gRs)
        return K1 * (np.einsum("kij,i,j->k", S_d, c, c) + G_d @ gmon + 4.0 * gamD * c + (fR ** 4) * F_fR_d)

    c0_d = np.zeros(5); c0_d[d_id["Del4_11"]] = 8.0 * gX ** 2
    sol_d = solve_ivp(rhsD, [tX, tI], c0_d, dense_output=True, method="Radau", rtol=1e-10, atol=1e-12)
    _check(sol_d.success and abs(sol_d.t[-1] - tI) < 1e-6)
    t_cross = float(brentq(lambda tv: float(inv_iso @ sol_d.sol(tv)), tI, tX, xtol=1e-9))
    cI_d = sol_d.y[:, -1]
    V_rk1_MI = float(inv_rk1 @ cI_d)
    V_iso_MI = float(inv_iso @ cI_d)
    _check(V_rk1_MI > 0.10 and V_iso_MI < -0.05)

    traj_d = []
    for frac in np.linspace(0.0, 1.0, 6):
        tv = tX + frac * (tI - tX)
        cv = sol_d.sol(tv)
        traj_d.append({
            "mu_GeV": _num(math.exp(tv)), "dt_below_MX": _num(tv - tX),
            "V_rank1": _num(float(inv_rk1 @ cv)), "V_rank4_I4xI2": _num(float(inv_iso @ cv)),
        })

    # A2: Pure 120-scalar Sigma(15,2,2)_C (14 independent invariants)
    sig_idx = [i for i in range(alg.K) if alg.degs[i, 0] == 0 and alg.degs[i, 2] == 0]
    _check(len(sig_idx) == 14)
    S_s = alg.S[np.ix_(sig_idx, sig_idx, sig_idx)]
    G_s = alg.G[sig_idx, :]
    S1_u = np.diag([0, 0, 1.0]).astype(np.complex128)
    F_s1 = alg.eval_ferm_box_coeffs(Z3, Z3, S1_u, Z3, Z3)[0][sig_idx]
    c0_s_full, ic_res_s = alg.build_spectral_ic(Z3, Z3, 2.0 * gX * S1_u, Z3, Z3, gX, xi=0.0, canonical_rescale=True)
    _check(ic_res_s < 1e-13)
    c0_s = c0_s_full[sig_idx]

    # Evolve pure Sigma on 1522 gauge trajectory from M_X_1522_R5 -> M_I_BENCH with S1 ~ 0.60
    tX_15 = math.log(M_X_1522_R5)
    sol_g15 = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_422_1522 + K2 * (g ** 3) * (B2_422_1522 @ (g ** 2)),
                        [tI, tX_15], [g4_I, gL_I, gR_I], dense_output=True, rtol=1e-11, atol=1e-13)
    _check(sol_g15.success and abs(sol_g15.t[-1] - tX_15) < 1e-6)
    gX_15 = float(np.mean(sol_g15.y[:, -1]))
    c0_s = (gX_15 ** 2 / gX ** 2) * c0_s

    def rhsS(t, c):
        g4, gL, gR = sol_g15.sol(t)
        g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
        gmon = np.array([g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs])
        s1 = 0.60
        gamS = s1 ** 2 - (12.0 * g4s + 2.25 * (gLs + gRs))
        return K1 * (np.einsum("kij,i,j->k", S_s, c, c) + G_s @ gmon + 4.0 * gamS * c + (s1 ** 4) * F_s1)

    sol_sig = solve_ivp(rhsS, [tX_15, tI], c0_s, method="Radau", rtol=1e-10, atol=1e-12)
    _check(sol_sig.success and abs(sol_sig.t[-1] - tI) < 1e-6)
    cI_s = sol_sig.y[:, -1]
    rng_s = np.random.default_rng(555)
    rnd120 = np.zeros((300, 188))
    rnd120[:, 8:128] = rng_s.normal(size=(300, 120))
    rnd120 /= np.linalg.norm(rnd120, axis=1, keepdims=True)
    A_s120 = np.array([alg.eval_invs(p)[sig_idx] for p in rnd120])
    vals_120 = A_s120 @ cI_s
    idx_120_min = int(np.argmin(vals_120))
    minV_120 = float(vals_120[idx_120_min])
    sig120_witness_col_norm_sq = float(np.sum(rnd120[idx_120_min, 8:120] ** 2))
    p_sig15 = np.zeros(188); p_sig15[120] = 1.0
    V_sig15_u = float(alg.eval_invs(p_sig15)[sig_idx] @ cI_s)
    _check(V_sig15_u > 0.0 and minV_120 < 0.0 and sig120_witness_col_norm_sq > 0.5)

    # A3: Positive O(60)-symmetric multi-trace obstruction on 68-scalar (Phi + 60-comp Delta_R)
    pd_idx = [i for i in range(alg.K) if alg.degs[i, 1] == 0]
    p_id = {alg.names[i]: k for k, i in enumerate(pd_idx)}
    S_pd = alg.S[np.ix_(pd_idx, pd_idx, pd_idx)]
    G_pd = alg.G[pd_idx, :]
    degs_pd = alg.degs[pd_idx, :]
    F_y4 = alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, Z3)[0][pd_idx]
    F_fR = alg.eval_ferm_box_coeffs(Z3, Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0][pd_idx]
    F_mix = (alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0]
             - alg.eval_ferm_box_coeffs(np.diag([0, 0, 1.0]).astype(np.complex128), Z3, Z3, Z3, Z3)[0]
             - alg.eval_ferm_box_coeffs(Z3, Z3, Z3, Z3, np.diag([0, 0, 1.0]).astype(np.complex128))[0])[pd_idx]

    tb = 2.0
    sb, cb = tb / math.sqrt(1.0 + tb ** 2), 1.0 / math.sqrt(1.0 + tb ** 2)
    up2 = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                    [g4_I, gL_I, gR_I, yt_I / sb, fcrit_I, 0, 0, 0, 0], dense_output=True, rtol=1e-11, atol=1e-13)
    _check(up2.success and abs(up2.t[-1] - tX) < 1e-6)
    gX2 = float(np.mean(up2.y[:3, -1]))
    phi_s = np.zeros(188); phi_s[182] = math.sqrt(2.0)
    phi_H = math.sqrt(2.0) * (sb * np.eye(1, 188, 0).ravel() + cb * np.eye(1, 188, 6).ravel())
    iH, is_, iHS = alg.eval_invs(phi_H)[pd_idx], alg.eval_invs(phi_s)[pd_idx], alg.eval_invs(phi_H + phi_s)[pd_idx]
    inv_iso_9 = alg.eval_invs(p_iso)[pd_idx]

    rng68 = np.random.default_rng(777)
    rnd68 = np.zeros((400, 188))
    rnd68[:, :8] = rng68.normal(size=(400, 8)); rnd68[:, 128:] = rng68.normal(size=(400, 60))
    rnd68 /= np.linalg.norm(rnd68, axis=1, keepdims=True)
    A_stab68 = np.array([alg.eval_invs(p)[pd_idx] for p in np.vstack([rnd68, p_iso, p_rk1])])

    multitrace_rows = []
    rho = 0.80
    a_y, b_y = 12.0 + 4.0 * rho ** 2, 12.0 + 4.0 * rho ** 4
    for rz in (1.00, 0.50, 0.25):
        for d_dt in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
            c0 = np.zeros(9)
            c0[p_id["Phi4_2"]] = rz * 16.0 * (gX2 ** 2) * b_y / (a_y ** 2)
            c0[p_id["Del4_11"]] = rz * 8.0 * (gX2 ** 2)
            c0[p_id["Phi2Del2_2"]] = rz * 64.0 * (gX2 ** 2) * (rho ** 2) / a_y
            c0[p_id["Phi4_1"]] += d_dt * (gX2 ** 2)
            c0[p_id["Del4_00"]] += d_dt * (gX2 ** 2)
            c0[p_id["Phi2Del2_1"]] += 2.0 * d_dt * (gX2 ** 2)

            def rhs9(t, c):
                g4, gL, gR, y4, fR = up2.sol(t)[:5]
                g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
                gmon = np.array([g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs])
                gam = np.array([(3.0 + rho ** 2) * y4 ** 2 - 2.25 * (gLs + gRs), 0.0, 0.5 * fR ** 2 - (13.5 * g4s + 6.0 * gRs)])
                F = ((3.0 + rho ** 4) / 4.0) * (y4 ** 4) * F_y4 + (fR ** 4) * F_fR + (rho ** 2) * (y4 ** 2 * fR ** 2) * F_mix
                return K1 * (np.einsum("kij,i,j->k", S_pd, c, c) + G_pd @ gmon + (degs_pd @ gam) * c + F)

            sol = solve_ivp(rhs9, [tX, tI], c0, dense_output=True, method="Radau", rtol=1e-10, atol=1e-12)
            _check(sol.success and abs(sol.t[-1] - tI) < 1e-6)
            cI = sol.y[:, -1]
            lH, ls, lp = float(iH @ cI), float(is_ @ cI), float((iHS - iH - is_) @ cI)
            lsm = lH - (lp ** 2) / (4.0 * ls) if ls > 0 else float("nan")
            mh = mh_from_lam_exact(lsm, tI, sp_mh_273)
            mv = min(float(np.min(A_stab68 @ sol.sol(tv))) for tv in np.linspace(tI, tX, 10))
            v_iso_mi = float(inv_iso_9 @ cI)
            _check(mv < 0.0, f"Unexpected positive minV at R_Z={rz}, d_dt={d_dt}: {mv}")
            multitrace_rows.append({
                "R_Z": rz, "delta_DT": d_dt, "Del4_00_MI": _num(float(cI[p_id["Del4_00"]])),
                "V_rank4_MI": _num(v_iso_mi), "minV_68": _num(mv),
                "M_h_GeV": _num(mh), "stability_check": "negative_witness_found",
                "globally_stable": bool(mv > 0.0),
            })

    return {
        "pure_60_DeltaR": {
            "invariants_5": d_names,
            "couplings_at_MI": {nm: _num(float(cI_d[k])) for k, nm in enumerate(d_names)},
            "V_rank1_unit_sphere_at_MI": _num(V_rk1_MI),
            "lam_s_rank1_at_MI": _num(4.0 * V_rk1_MI),
            "V_rank4_I4xI2_unit_sphere_at_MI": _num(V_iso_MI),
            "V_rank1_at_MI": _num(V_rk1_MI),
            "V_rank4_I4xI2_at_MI": _num(V_iso_MI),
            "mu_cross_rank4_GeV": _num(math.exp(t_cross)),
            "dt_cross_below_MX": _num(t_cross - tX),
            "trajectory": traj_d,
        },
        "pure_120_Sigma": {
            "invariants_count": len(sig_idx),
            "V_neutral_Sig15u_at_MI": _num(V_sig15_u),
            "lam_Sig15u_at_MI": _num(4.0 * V_sig15_u),
            "minV_120_at_MI": _num(minV_120),
            "minV_120_witness_colored_norm_sq": _num(sig120_witness_col_norm_sq),
        },
        "multitrace_O60_obstruction_rho0p80": multitrace_rows,
    }


# ---------------------------------------------------------------------------
# 6. Theorem 4.4 (No-Go B): Full 188-Scalar 43-Coupling Witness A/B/C & Non-Flat R_Z
# ---------------------------------------------------------------------------
def verify_nogo_B_188scalar_witnesses(alg: Exact188Algebra, sp_mh_273: CubicSpline) -> dict:
    Z3 = np.zeros((3, 3), dtype=np.complex128)
    sol_sm = run_sm_2loop(restore_tree_quad=False)

    # Exact Paper IX archived 3rd-generation singular values at M_I (PQ-aligned real projection)
    witness_specs = [
        ("Witness_A", M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256),
        ("Witness_B", M_I_BENCH, M_X_1522_R5, 0.479124, 0.177067, 1.486345),
        ("Witness_C", M_I_WITC, M_X_WITC_R3, 0.480910, 0.188683, 1.497943),
    ]
    sp_mh_215 = build_sm_mh_interpolator(M_I_WITC)

    # Build 492 stability directions on S^187 (300 random + neutral slice + rank-4 I_4 x I_2)
    rng = np.random.default_rng(999)
    rnd = rng.normal(size=(300, 188))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    struct = []
    for th in np.linspace(0, math.pi, 19):
        for ph in np.linspace(0, math.pi / 2, 10):
            v = np.zeros(188)
            v[0] = math.cos(th) * math.cos(ph)
            v[120] = math.sin(th) * math.cos(ph)
            v[182] = math.sin(ph)
            struct.append(v)
    p_iso = np.zeros(188)
    for sc_i in (0, 4, 7, 9):
        for sr_i in (0, 1):
            p_iso[128 + (sc_i * 3 + sr_i) * 2] = 1.0 / math.sqrt(8.0)
    struct.append(p_iso)
    P_stab188 = np.vstack([rnd, np.array(struct)])
    A_stab188 = np.array([alg.eval_invs(p) for p in P_stab188])
    # Colored real components in 188-vector: Sigma colored [8:120] (112) + Delta_R colored [128:182] (54) = 166 total
    col_mask_188 = np.zeros(188, dtype=bool)
    col_mask_188[8:120] = True
    col_mask_188[128:182] = True
    col_norm_sq_stab = np.sum(P_stab188[:, col_mask_188] ** 2, axis=1)
    colored_row_idx = np.where(col_norm_sq_stab > 0.5)[0]
    phi_s = np.zeros(188); phi_s[182] = math.sqrt(2.0)
    inv_S = alg.eval_invs(phi_s)

    def pack(g, y1, s1, fr):
        return np.array([g[0], g[1], g[2], y1, s1, fr], dtype=np.float64)

    def run_188_case(M_I, M_X, yt_I, ynu_I, fR3_I, alpha_deg, fR_fac, rz_dt_xi_list, sp_mh):
        g4_I, gL_I, gR_I, _, _ = ps_couplings_at_MI(sol_sm, M_I)
        ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
        y1_0 = 0.25 * (3.0 * yt_I + ynu_I) / ca
        s1_0 = (0.5 * math.sqrt(3.0)) * (yt_I - ynu_I) / sa
        fr_0 = fR_fac * fR3_I
        tI, tX = math.log(M_I), math.log(M_X)

        def rhs_gy(_t, y):
            g = y[:3]
            y1v, s1v, frv = y[3], y[4], y[5]
            g4s, gLs, gRs = g[0] ** 2, g[1] ** 2, g[2] ** 2
            dg = K1 * (g ** 3) * B1_422_1522 + K2 * (g ** 3) * (B2_422_1522 @ (g ** 2))
            Y1m = np.diag([0, 0, y1v]).astype(np.complex128)
            S1m = np.diag([0, 0, s1v]).astype(np.complex128)
            fRm = np.diag([0, 0, frv]).astype(np.complex128)
            by1, _, bs1, _, bfr = ps_1522_matrix_yukawa_beta(Y1m, Z3, S1m, Z3, fRm)
            gY = 11.25 * g4s + 2.25 * gLs + 2.25 * gRs
            gF = 11.25 * g4s + 4.5 * gRs
            return np.array([dg[0], dg[1], dg[2],
                             K1 * (float(np.real(by1[2, 2])) - gY * y1v),
                             K1 * (float(np.real(bs1[2, 2])) - gY * s1v),
                             K1 * (float(np.real(bfr[2, 2])) - gF * frv)])

        sol_gy = solve_ivp(rhs_gy, [tI, tX], pack([g4_I, gL_I, gR_I], y1_0, s1_0, fr_0),
                           dense_output=True, rtol=1e-10, atol=1e-12)
        _check(sol_gy.success and abs(sol_gy.t[-1] - tX) < 1e-6)

        tg = np.linspace(tI, tX, 25)
        Gg, gamg, Fg = np.zeros((25, 6)), np.zeros((25, 3)), np.zeros((25, alg.K))
        max_f_res = 0.0
        for j, tv in enumerate(tg):
            g4, gL, gR, y1v, s1v, frv = sol_gy.sol(tv)
            g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
            Gg[j] = [g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs]
            gamg[j] = [4.0 * y1v ** 2 - 2.25 * (gLs + gRs),
                       1.0 * s1v ** 2 - (12.0 * g4s + 2.25 * (gLs + gRs)),
                       0.5 * frv ** 2 - (13.5 * g4s + 6.0 * gRs)]
            fc, fres = alg.eval_ferm_box_coeffs(
                np.diag([0, 0, y1v]).astype(np.complex128), Z3,
                np.diag([0, 0, s1v]).astype(np.complex128), Z3,
                np.diag([0, 0, frv]).astype(np.complex128),
            )
            Fg[j] = fc
            max_f_res = max(max_f_res, fres)
        _check(max_f_res < 1e-12)
        spG, spgam, spF = CubicSpline(tg, Gg), CubicSpline(tg, gamg), CubicSpline(tg, Fg)

        g4X, gLX, gRX, y1X, s1X, frX = sol_gy.sol(tX)
        gX = (g4X + gLX + gRX) / 3.0
        c_cl, ic_res = alg.build_spectral_ic(
            np.diag([0, 0, y1X]).astype(np.complex128), Z3,
            np.diag([0, 0, s1X]).astype(np.complex128), Z3,
            np.diag([0, 0, frX]).astype(np.complex128), gX, xi=0.0, canonical_rescale=True,
        )
        c_fd1, _ = alg.build_spectral_ic(
            np.diag([0, 0, y1X]).astype(np.complex128), Z3,
            np.diag([0, 0, s1X]).astype(np.complex128), Z3,
            np.diag([0, 0, frX]).astype(np.complex128), gX, xi=1.0, canonical_rescale=True,
        )
        _check(ic_res < 1e-12)
        c_dt_unit = -6.0 * (c_fd1 - c_cl)  # +1 * g_X^2 * (|Phi|^2 + |Sig|^2 + |Del|^2)^2

        phi_H = np.zeros(188); phi_H[0] = math.sqrt(2.0) * ca; phi_H[120] = math.sqrt(2.0) * sa
        inv_H, inv_HS = alg.eval_invs(phi_H), alg.eval_invs(phi_H + phi_s)

        def rhs43(t, c):
            return K1 * (np.einsum("kij,i,j->k", alg.S, c, c) + alg.G @ spG(t) + (alg.degs @ spgam(t)) * c + spF(t))

        def ev_blow(_t, c):
            return 50.0 - float(np.max(np.abs(c)))
        ev_blow.terminal = True
        ev_blow.direction = -1

        out_rows = []
        raw_lams = []
        for rz, d_dt, xi in rz_dt_xi_list:
            c0 = rz * c_cl + (d_dt - xi / 6.0) * c_dt_unit
            sol_c = solve_ivp(rhs43, [tX, tI], c0, dense_output=True, events=[ev_blow], method="Radau", rtol=1e-9, atol=1e-11)
            if len(sol_c.t_events[0]) > 0:
                t_b = float(sol_c.t_events[0][0])
                out_rows.append({
                    "R_Z": rz, "delta_DT": d_dt, "Xi": _num(xi),
                    "status": "IR_RUNAWAY", "mu_runaway_GeV": _num(math.exp(t_b)),
                    "stability_check": "landau_runaway_before_MI",
                })
                raw_lams.append((float("nan"), float("nan"), float("nan")))
                continue
            _check(sol_c.success and abs(sol_c.t[-1] - tI) < 1e-6, f"Solver failed without runaway: {sol_c.message}")
            cI = sol_c.y[:, -1]
            lH, ls, lp = float(inv_H @ cI), float(inv_S @ cI), float((inv_HS - inv_H - inv_S) @ cI)
            raw_lams.append((lH, ls, lp))
            dlam = (lp ** 2) / (4.0 * ls) if ls > 0 else float("nan")
            lsm = lH - dlam
            mh = mh_from_lam_exact(lsm, tI, sp_mh)
            # Archive BOTH overall sampled upper bound and explicit colored-only witness vector & scale:
            mv, mv_mu, mv_idx = float("inf"), M_I, -1
            mvc, mvc_mu, mvc_idx = float("inf"), M_I, -1
            for tv in np.linspace(tI, tX, 10):
                vals = A_stab188 @ sol_c.sol(tv)
                j_all = int(np.argmin(vals))
                if float(vals[j_all]) < mv:
                    mv, mv_mu, mv_idx = float(vals[j_all]), math.exp(float(tv)), j_all
                j_col_sub = int(np.argmin(vals[colored_row_idx]))
                j_col = int(colored_row_idx[j_col_sub])
                if float(vals[j_col]) < mvc:
                    mvc, mvc_mu, mvc_idx = float(vals[j_col]), math.exp(float(tv)), j_col
            mv_col_nsq = float(col_norm_sq_stab[mv_idx])
            mvc_kind = "rank4_DelR_I4xI2" if mvc_idx == len(P_stab188) - 1 else f"random_colored_ray_{mvc_idx}"
            out_rows.append({
                "R_Z": rz, "delta_DT": d_dt, "Xi": _num(xi), "status": "OK",
                "lam_H_I": _num(lH), "lam_p_I": _num(lp), "lam_s_I": _num(ls),
                "dlam": _num(dlam), "lam_SM_I": _num(lsm), "M_h_GeV": _num(mh),
                "minV_188": _num(mv),
                "minV_188_witness_mu_GeV": _num(mv_mu),
                "minV_188_witness_sector": "colored" if mv_col_nsq > 0.5 else "neutral",
                "minV_188_witness_colored_norm_sq": _num(mv_col_nsq),
                "minV_188_colored_only": _num(mvc),
                "minV_188_colored_witness_mu_GeV": _num(mvc_mu),
                "minV_188_colored_witness_kind": mvc_kind,
                "minV_188_colored_witness_norm_sq": _num(float(col_norm_sq_stab[mvc_idx])),
                "stability_check": "negative_witness_found" if mv < 0.0 else "no_negative_witness_in_scan",
            })
        return {"g_X": _num(gX), "ic_res": _num(ic_res), "f_res": _num(max_f_res), "rows": out_rows, "_raw_lams": raw_lams}

    # Exact 16-digit two-sum-rule root (s_sig = s_del = 1, s_phi = 1.00863) synchronized with Script 1:
    ALPHA_2SR = 17.9133794590952391
    FRFAC_2SR = 0.7073311302512708

    # B1: Minimal a_4 (R_Z = 1.00, delta_DT = 0) across two-sum-rule root + Witness A/B/C angles
    minimal_a4_angle_scan = {}
    for al, ff, lbl in [(ALPHA_2SR, FRFAC_2SR, "WitA_two_sumrule_root"),
                        (22.0, 0.78, "WitA_a22_f078_retuned"), (35.0, 1.00, "WitA_a35"),
                        (45.0, 1.00, "WitA_a45"), (55.0, 1.00, "WitA_a55"), (60.0, 1.00, "WitA_a60")]:
        r = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                         al, ff, [(1.0, 0.0, 0.0), (1.0, 0.0, 0.53), (1.0, 0.0, 1.023), (1.0, 0.0, 11.0 / 6.0)], sp_mh_273)
        r0 = r["rows"][0]
        _check(r0["status"] == "OK" and r0["lam_H_I"] < 0.0 and (r0["lam_s_I"] <= 0.0 or r0["lam_SM_I"] < 0.0))
        minimal_a4_angle_scan[lbl] = r

    for nm, m_i, m_x, yt_i, yn_i, fr_i in witness_specs[1:]:
        sp_use = sp_mh_273 if nm == "Witness_B" else sp_mh_215
        r = run_188_case(m_i, m_x, yt_i, yn_i, fr_i, 45.0, 1.00, [(1.0, 0.0, 0.0), (1.0, 0.0, 1.023)], sp_use)
        _check(r["rows"][0]["status"] == "OK" and r["rows"][0]["lam_H_I"] < 0.0)
        minimal_a4_angle_scan[f"{nm}_a45"] = r

    # B2: Non-flat R_Z & positive double-trace delta_DT scan on retuned benchmark (a=22, f=0.78)
    #     AND exact R_Z* root + explicit colored instability witness at both (22, 0.78) and two-sum-rule root
    rz_dt_grid = [(rz, 0.0, 0.0) for rz in (1.00, 0.50, 0.25, 0.20, 0.175, 0.15)]
    rz_dt_grid += [(rz, d_dt, 0.0) for rz in (1.00, 0.50, 0.25, 0.15) for d_dt in (0.5, 1.0, 2.0, 3.0)]
    nonflat_scan = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                                22.0, 0.78, rz_dt_grid, sp_mh_273)
    for row in nonflat_scan["rows"]:
        _check(row["status"] == "OK" and row["stability_check"] == "negative_witness_found")
        _check(row["minV_188"] < 0.0 and row["minV_188_colored_only"] < 0.0)
    r_015 = [x for x in nonflat_scan["rows"] if x["R_Z"] == 0.15 and x["delta_DT"] == 0.0][0]
    r_020 = [x for x in nonflat_scan["rows"] if x["R_Z"] == 0.20 and x["delta_DT"] == 0.0][0]
    _check(r_015["M_h_GeV"] > M_H_CEN > r_020["M_h_GeV"])

    def mh_at_rz(rz, al=22.0, ff=0.78):
        return run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                            al, ff, [(rz, 0.0, 0.0)], sp_mh_273)["rows"][0]["M_h_GeV"]
    rz_star = float(brentq(lambda r: mh_at_rz(r, 22.0, 0.78) - M_H_CEN, 0.15, 0.20, xtol=1e-4))
    rz_star_detail = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                                  22.0, 0.78, [(rz_star, 0.0, 0.0)], sp_mh_273)["rows"][0]
    _check(rz_star_detail["stability_check"] == "negative_witness_found" and rz_star_detail["minV_188_colored_only"] < 0.0)

    # Fine full-precision polynomial-residual scan on [0.05, 1.00] at two-sum-rule root (17.913379 deg, 0.707331)
    # checking unrounded P(r) = 4*lam_s*(lam_H - lam_target) - lam_p^2 = 0 AND lam_s(r*) > 0:
    lam_sm_target_273 = float(run_sm_2loop(restore_tree_quad=True).sol(math.log(M_I_BENCH))[4])
    rz_grid_ex = [round(float(x), 4) for x in np.linspace(0.05, 0.25, 11)] + [0.35, 0.50, 1.00]
    exact_root_rz_scan = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                                      ALPHA_2SR, FRFAC_2SR, [(r, 0.0, 0.0) for r in rz_grid_ex], sp_mh_273)
    raw_lams_2sr = exact_root_rz_scan.pop("_raw_lams")
    _check(raw_lams_2sr[0][1] < 0.0, "Expected lam_s < 0 at R_Z = 0.05 on the two-sum-rule root!")
    for row in exact_root_rz_scan["rows"]:
        _check(row["status"] == "OK" and row["stability_check"] == "negative_witness_found")
        _check(row["minV_188_colored_only"] < 0.0)

    def poly_res_at_rz(rz):
        res_u = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                             ALPHA_2SR, FRFAC_2SR, [(rz, 0.0, 0.0)], sp_mh_273)
        lH_u, ls_u, lp_u = res_u["_raw_lams"][0]
        return 4.0 * ls_u * (lH_u - lam_sm_target_273) - (lp_u ** 2)

    p_ex = [4.0 * ls_u * (lH_u - lam_sm_target_273) - (lp_u ** 2) for (lH_u, ls_u, lp_u) in raw_lams_2sr]
    physical_2sr_crossings = []
    for k_ex in range(len(rz_grid_ex) - 1):
        if p_ex[k_ex] * p_ex[k_ex + 1] <= 0.0:
            r_cand = float(brentq(poly_res_at_rz, rz_grid_ex[k_ex], rz_grid_ex[k_ex + 1], xtol=1e-6))
            res_det = run_188_case(M_I_BENCH, M_X_1522_R5, 0.479098816, 0.175703310, 1.47484256,
                                   ALPHA_2SR, FRFAC_2SR, [(r_cand, 0.0, 0.0)], sp_mh_273)
            det = res_det["rows"][0]
            lH_c, ls_c, lp_c = res_det["_raw_lams"][0]
            if ls_c > 0.0:
                _check(det["stability_check"] == "negative_witness_found" and det["minV_188_colored_only"] < 0.0)
                physical_2sr_crossings.append({"R_Z_star": _num(r_cand), "detail": det})
    _check(len(physical_2sr_crossings) == 2, f"Expected 2 physical lam_s > 0 crossings, got {len(physical_2sr_crossings)}")
    _check(0.09 < physical_2sr_crossings[0]["R_Z_star"] < 0.11)
    _check(0.12 < physical_2sr_crossings[1]["R_Z_star"] < 0.15)
    rz_star_exact_root = physical_2sr_crossings[-1]["R_Z_star"]
    rz_star_exact_detail = physical_2sr_crossings[-1]["detail"]
    # Strip internal unrounded scratch key from all serialized dicts:
    for d_clean in minimal_a4_angle_scan.values():
        d_clean.pop("_raw_lams", None)
    nonflat_scan.pop("_raw_lams", None)

    return {
        "minimal_a4_witness_angle_scan": minimal_a4_angle_scan,
        "triple_sumrule_nonflat_RZ_deltaDT_scan": nonflat_scan,
        "retuned_a22_f078_RZ_star_for_125p20_at_Xi0": _num(rz_star),
        "retuned_a22_f078_RZ_star_detail": rz_star_detail,
        "two_sumrule_root_a17p913_f07073_rz_scan": exact_root_rz_scan,
        "two_sumrule_root_all_physical_crossings_in_0p05_1p00": physical_2sr_crossings,
        "two_sumrule_root_a17p913_f07073_RZ_star_for_125p20_at_Xi0": rz_star_exact_root,
        "two_sumrule_root_a17p913_f07073_RZ_star_detail": rz_star_exact_detail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    alg = Exact188Algebra()
    print(f"[Theorem 4.1] Pure-NumPy 188-scalar 43-invariant algebra derived in {alg.tensor_derivation_sec:.2f} s:")
    print(f"  gauge_inv_err={alg.gauge_inv_max_rel_err:.2e}, S_closure={alg.max_S_closure_err:.2e} (16*S int err={alg.max_S_16th_rational_err:.2e}, nz={alg.S_nonzero_count})")
    print(f"  G_closure={alg.max_G_closure_err:.2e} (8*G int err={alg.max_G_8th_rational_err:.2e}, nz={alg.G_nonzero_count})")
    print(f"  Paper IX Phi check: scal_err={alg.phi_scalar_max_err:.2e}, gauge_err={alg.phi_gauge_max_err:.2e}, direct_CW_err={alg.direct_cw_ode_max_rel_err:.2e}")

    sp_mh_273 = build_sm_mh_interpolator(M_I_BENCH)
    res_42 = verify_68scalar_vs_radial_truncation(alg, sp_mh_273)
    print(f"[Theorem 4.2] 68-scalar vs n_d=1 verified: Xi*(tb=2.0, rho=0.80)={res_42['untruncated_68_xi_star_at_tb2_rho0p80']:.4f}")
    for r in res_42["radial_truncated_nd1_rho1"]:
        print(f"  n_d=1 (rho=1): tb={r['tan_beta']:.1f} -> M_h(Xi=0)={r['M_h_at_Xi0_GeV']:.2f} GeV, Xi*={r['Xi_star_for_125p20']:.4f}")
    for r in res_42["untruncated_68_rho_star_table"][:4]:
        print(f"  68-sc (tb={r['tan_beta']:.1f}, Xi={r['Xi']:.3f}): rho_nu*={r['rho_nu_star_for_125p20']:.4f}, M_h(rho=0.80)={r['M_h_at_rho0p80_GeV']:.2f} GeV")

    res_43 = verify_nogo_A_rank4_and_multitrace(alg, sp_mh_273)
    p60 = res_43["pure_60_DeltaR"]
    p120 = res_43["pure_120_Sigma"]
    print(f"[Theorem 4.3 No-Go A] Pure 60-scalar Delta_R: V(rank-1,MI)={p60['V_rank1_at_MI']:+.5f}, V(rank-4,MI)={p60['V_rank4_I4xI2_at_MI']:+.5f}, mu_cross={p60['mu_cross_rank4_GeV']:.3e} GeV")
    print(f"                      Pure 120-scalar Sigma: V(Sig15u,MI)={p120['V_neutral_Sig15u_at_MI']:+.5f}, minV_120={p120['minV_120_at_MI']:+.5f}")
    print(f"                      O(60) +delta_DT <= 5.0 at R_Z >= 0.25: ALL {len(res_43['multitrace_O60_obstruction_rho0p80'])} grid points have minV_68 < 0!")

    res_44 = verify_nogo_B_188scalar_witnesses(alg, sp_mh_273)
    print(f"[Theorem 4.4 No-Go B] 188-scalar Witnesses A/B/C: ALL minimal a_4 angles have lam_H(MI) < 0!")
    print(f"                      Retuned (22 deg, 0.78) R_Z* = {res_44['retuned_a22_f078_RZ_star_for_125p20_at_Xi0']:.4f} (colored minV={res_44['retuned_a22_f078_RZ_star_detail']['minV_188_colored_only']:+.5f})")
    print(f"                      Two-sum-rule root (17.913 deg, 0.70733) physical crossings in [0.05, 1.00]: {[c['R_Z_star'] for c in res_44['two_sumrule_root_all_physical_crossings_in_0p05_1p00']]} (colored minV={res_44['two_sumrule_root_a17p913_f07073_RZ_star_detail']['minV_188_colored_only']:+.5f})")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "theorem_4_1_188scalar_43coupling_algebra": {
            "candidate_cp_even_count": 48,
            "exact_rank_cp_even": alg.K,
            "basis_names_43": alg.names,
            "basis_degrees_Phi_Sig_Del": alg.degs.tolist(),
            "gauge_inv_max_rel_err": _num(alg.gauge_inv_max_rel_err),
            "svd_rank_gap_ratio": _num(alg.sv_rank_ratio),
            "cond_A_basis": _num(alg.cond_A),
            "S_tensor_closure_max_rel_err": _num(alg.max_S_closure_err),
            "S_tensor_zero_pair_max_abs_err": _num(alg.max_S_zero_pair_abs_err),
            "S_tensor_16th_integer_max_err": _num(alg.max_S_16th_rational_err),
            "S_tensor_nonzero_entries": alg.S_nonzero_count,
            "G_matrix_closure_max_rel_err": _num(alg.max_G_closure_err),
            "G_matrix_8th_integer_max_err": _num(alg.max_G_8th_rational_err),
            "G_matrix_nonzero_entries": alg.G_nonzero_count,
            "paper9_phi_scalar_coeffs": [_num(x) for x in alg.phi_scalar_coeffs],
            "paper9_phi_scalar_max_err": _num(alg.phi_scalar_max_err),
            "paper9_phi_gauge_coeffs": [_num(x) for x in alg.phi_gauge_coeffs],
            "paper9_phi_gauge_max_err": _num(alg.phi_gauge_max_err),
            "direct_188x188_cw_ode_max_rel_err": _num(alg.direct_cw_ode_max_rel_err),
            "direct_188x188_ic_res": _num(alg.direct_cw_ic_res),
            "direct_188x188_f_res": _num(alg.direct_cw_f_res),
        },
        "theorem_4_2_68scalar_vs_radial_truncation": res_42,
        "theorem_4_3_nogo_A_rank4_and_multitrace": res_43,
        "theorem_4_4_nogo_B_188scalar_witnesses": res_44,
    }

    if not args.no_write:
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {OUT_JSON} in {time.time() - t0:.2f} s.")
    else:
        print(f"Verified (--no-write) in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
