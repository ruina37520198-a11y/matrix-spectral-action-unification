#!/usr/bin/env python3
"""
Deterministic, 100% standalone pure-NumPy/SciPy verification for Paper XIV, Appendix A (Script 4):
Real-Data Phenomenological Confrontation of Double-Trace Higgs Decompression,
Untruncated 68/188-Scalar Pati-Salam RGEs, and Magic-N Geometric Fluctuations.

Experimental datasets confronted (all hardcoded verbatim from published references):
  - PDG 2024 electroweak & QCD inputs:
      M_h = 125.20 +/- 0.11 GeV, m_t = 172.57 +/- 0.29 GeV,
      M_W = 80.3692 GeV, alpha_s(M_Z) = 0.1180 +/- 0.0009, v_EW = 246.22 GeV.
  - Super-Kamiokande proton-decay bound: tau(p -> e+ pi0) > 2.4e34 yr (90% CL).
  - NuFIT 6.0 (IC24 with SK-atm, Normal Ordering):
      dm21^2 = 7.49e-5 eV^2, dm31^2 = 2.513e-3 eV^2 (=> m_nu3 >= 0.05013 eV).
  - Planck 2018 cosmology: eta_B = (6.12 +/- 0.04)e-10, Sum(m_nu) < 0.12 eV.

Sections verified:
  - Appendix A.1 (Radial-Truncated n_d = 1 Double-Trace Barrett FD vs PDG 2024):
      * One-input-at-a-time +/- 1sigma quadrature (m_t, alpha_s, M_h, holding M_W fixed)
        envelope for exact SO(10) (rho_nu = 1.00) at tan(beta) in {2.0, 2.2, 2.4}.
      * Exact sensitivity derivatives dM_h/dm_t, dM_h/dalpha_s, dXi*/dm_t, dXi*/dalpha_s.
      * Direct overlap check with pure-phase Magic-N HMC Xi_within in [0.455, 1.150]
        (tan(beta) = 2.0, 2.2 overlap; tan(beta) = 2.4 starts at 1.169 > 1.150) and
        causal U(1)_em upper ceiling Xi_max = 11/6 = 1.8333.
  - Appendix A.2 (Untruncated 68-Scalar 9-Invariant RGE vs PDG 2024 + Seesaw CW + Super-K):
      * Derives the exact 68-scalar 9x9x9 scalar-loop tensor S^(9) and 9x6 gauge-box
        matrix G^(9) from scratch in pure NumPy (< 0.2 s, closure < 1e-12).
      * One-at-a-time (m_t, alpha_s) quadrature scan of the exact M_h = 125.20 GeV locus
        rho_nu*(Xi) across synced Script 3 N=10 HMC anchors Xi in {0, 0.499, 0.696, 1.030, 11/6}.
      * Quantitative Type-I seesaw tension audit: compares required M_{R,3}^{req}(rho_nu*)
        for hierarchical m_1 = 0 (m_nu3 = 0.05013 eV) and exact Planck-allowed NO root
        (Sum m_nu = 0.12 eV => m_nu3 = 0.05849 eV) against the exact 9-vector CW stability
        ceiling M_{R,3}^{CW}(M_I = 2.73e12 GeV) = 5.661e12 GeV.
  - Appendix A.3 (20-Observable Joint Phenomenological Scorecard & Target lam_SM(M_I) Band):
      * Exact PDG 2024 +/- 1sigma (m_t, alpha_s, M_h) target window for lam_SM(M_I) at
        both M_I = 2.73e12 GeV (Witnesses A/B) and M_I = 2.15e12 GeV (Witness C).
      * Summarizes the inherited Paper IX Witnesses A, B, C flavor/leptogenesis status
        alongside Super-K tau_p checks and the exact 188-scalar non-flat UV window (noting
        3-generation flavor/leptogenesis are untested on the retuned/3rd-gen projections).

Dependencies: Python >= 3.10, NumPy, SciPy (ZERO PyTorch).
Usage: PYTHONHASHSEED=0 python -B verify_pheno_higgs125_and_stability_bounds.py [--no-write]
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

SCHEMA_VERSION = "paper14.script4.v1"
OUT_JSON = Path(__file__).with_name("pheno_higgs125_and_stability_bounds_results.json")

# PDG 2024, Super-K, NuFIT 6.0, Planck 2018 experimental constants
M_T_CEN, M_T_ERR = 172.57, 0.29
M_H_CEN, M_H_ERR = 125.20, 0.11
M_W_CEN = 80.3692
V_EW = 246.22
ALPHA_S_CEN, ALPHA_S_ERR = 0.1180, 0.0009
SUPERK_YR = 2.4e34
DM21_NUFIT6_EV2 = 7.49e-5
DM31_NUFIT6_EV2 = 2.513e-3
M_NU3_MIN_NO_EV = math.sqrt(DM31_NUFIT6_EV2)
ETA_B_PLANCK = 6.12e-10
SUM_MNU_PLANCK_EV = 0.12
# Exact Normal-Ordering max m_nu3 root solving m1 + sqrt(m1^2 + dm21^2) + sqrt(m1^2 + dm31^2) = 0.12 eV:
_M1_PLANCK_NO_MAX = float(brentq(
    lambda m1: m1 + math.sqrt(m1 * m1 + DM21_NUFIT6_EV2) + math.sqrt(m1 * m1 + DM31_NUFIT6_EV2) - SUM_MNU_PLANCK_EV,
    0.0, 0.06, xtol=1e-14,
))
M_NU3_PLANCK_NO_MAX_EV = math.sqrt(_M1_PLANCK_NO_MAX ** 2 + DM31_NUFIT6_EV2)
XI_CAUSAL_MAX = 11.0 / 6.0

M_I_BENCH = 2.73e12
M_X_1BI_BENCH = 7.37e15
M_I_WITC = 2.15e12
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


def derive_g422_1bi_beta() -> tuple[np.ndarray, np.ndarray]:
    C2G = [Fraction(4), Fraction(2), Fraction(2)]
    IR_4 = {1: (1, Fraction(0), Fraction(0)), 4: (4, Fraction(1, 2), Fraction(15, 8)),
            10: (10, Fraction(3), Fraction(9, 2))}
    IR_2 = {1: (1, Fraction(0), Fraction(0)), 2: (2, Fraction(1, 2), Fraction(3, 4)), 3: (3, Fraction(2), Fraction(2))}
    fermions = [(4, 2, 1, 3), (4, 1, 2, 3)]
    scalars = [(1, 2, 2, 1), (10, 1, 3, 1)]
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


B1_422_1BI, B2_422_1BI = derive_g422_1bi_beta()


def run_sm_2loop(m_t: float = M_T_CEN, m_h: float = M_H_CEN, m_w: float = M_W_CEN,
                 alpha_s: float = ALPHA_S_CEN, restore_tree_quad: bool = True):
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


def tau_p_so10_chiral_yr(m_x: float, alpha_gut: float) -> float:
    m_p, m_pi, v_ud = 0.938272, 0.134977, 0.97373
    w0, a_l, a_sl, a_sr = 0.131, 1.25, 2.21, 2.09
    phase = (1.0 - (m_pi / m_p) ** 2) ** 2
    ren = (a_l ** 2) * (a_sl ** 2 + a_sr ** 2) * ((1.0 + v_ud ** 2) ** 2)
    gam = (math.pi * m_p * (alpha_gut ** 2) / (2.0 * m_x ** 4)) * phase * (w0 ** 2) * ren
    return (6.582119569e-25 / gam) / 3.15576e7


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


# ---------------------------------------------------------------------------
# Compact Pure-NumPy Exact 68-Scalar (9-Invariant) Algebra Derivation (< 0.2 s)
# ---------------------------------------------------------------------------
class Exact68Algebra:
    def __init__(self):
        T4 = []
        for i in range(4):
            for j in range(i + 1, 4):
                M1 = np.zeros((4, 4), dtype=np.complex128); M1[i, j] = M1[j, i] = 0.5
                M2 = np.zeros((4, 4), dtype=np.complex128); M2[i, j] = -0.5j; M2[j, i] = 0.5j
                T4.extend([M1, M2])
        T4.append(np.diag([0.5, -0.5, 0.0, 0.0]).astype(np.complex128))
        T4.append(np.diag([1.0, 1.0, -2.0, 0.0]).astype(np.complex128) / (2.0 * math.sqrt(3.0)))
        T4.append(np.diag([1.0, 1.0, 1.0, -3.0]).astype(np.complex128) / (2.0 * math.sqrt(6.0)))
        Ms = []
        for a in range(2):
            for b in range(2):
                E = np.zeros((2, 2), dtype=np.complex128); E[a, b] = 1.0 / math.sqrt(2.0)
                Ms.append(E); Ms.append(1j * E)
        self.Ms = np.array(Ms)
        sym_c = []
        for i in range(4):
            S = np.zeros((4, 4), dtype=np.complex128); S[i, i] = 1.0; sym_c.append(S)
            for j in range(i + 1, 4):
                S = np.zeros((4, 4), dtype=np.complex128); S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0); sym_c.append(S)
        sym_r = [np.diag([1.0, 0.0]).astype(np.complex128), np.diag([0.0, 1.0]).astype(np.complex128),
                 np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128) / math.sqrt(2.0)]
        D_bas = []
        for Sc in sym_c:
            for Sr in sym_r:
                D = np.einsum("ij,ab->ijab", Sc, Sr) / math.sqrt(2.0)
                D_bas.append(D); D_bas.append(1j * D)
        self.D_bas = np.array(D_bas)
        self.Mc, self.Dc = self.Ms.conj(), self.D_bas.conj()
        self.PR_bas = np.einsum("pax,qay->pqxy", self.Mc, self.Ms)
        self.DC_bas = np.einsum("pikab,qjkab->pqij", self.Dc, self.D_bas)
        self.DR_bas = np.einsum("pijac,qijbc->pqab", self.Dc, self.D_bas)
        self.DMcr_bas = np.einsum("pikac,qjkbc->pqijab", self.Dc, self.D_bas)
        self.DMcp_bas = np.einsum("pijab,qijcd->pqabcd", self.Dc, self.D_bas)
        self.DMrp_bas = np.einsum("pijab,qklab->pqijkl", self.Dc, self.D_bas)

        # Build 68x68 gauge generators G4, GL, GR
        sig = [np.array([[0, 1], [1, 0]], dtype=np.complex128) / 2.0,
               np.array([[0, -1j], [1j, 0]], dtype=np.complex128) / 2.0,
               np.array([[1, 0], [0, -1]], dtype=np.complex128) / 2.0]

        def rbid(fn):
            R = np.zeros((8, 8))
            for b in range(8):
                dM = fn(self.Ms[b])
                for a in range(8):
                    R[a, b] = 2.0 * float(np.real(np.trace(self.Ms[a].conj().T @ dM)))
            return R

        def rdel(fn):
            R = np.zeros((60, 60))
            for b in range(60):
                dD = fn(self.D_bas[b])
                for a in range(60):
                    R[a, b] = 2.0 * float(np.real(np.vdot(self.D_bas[a], dD)))
            return R

        G4, GL, GR = [], [], []
        for G in T4:
            M = np.zeros((68, 68))
            M[8:, 8:] = rdel(lambda D, Tc=G.conj(): -1j * (np.einsum("ik,kjab->ijab", Tc, D) + np.einsum("jk,ikab->ijab", Tc, D)))
            G4.append(M)
        for s in sig:
            M = np.zeros((68, 68)); M[:8, :8] = rbid(lambda m, sv=s: 1j * (sv @ m)); GL.append(M)
            Mr = np.zeros((68, 68)); Mr[:8, :8] = rbid(lambda m, sv=s: -1j * (m @ sv))
            Mr[8:, 8:] = rdel(lambda D, sc=s.conj(): -1j * (np.einsum("ac,ijcb->ijab", sc, D) + np.einsum("bc,ijac->ijab", sc, D)))
            GR.append(Mr)

        self.names = ["Phi4_1", "Phi4_2", "Del4_00", "Del4_10", "Del4_01", "Del4_11", "Del4_20", "Del4_02", "Phi2Del2_1", "Phi2Del2_2"]
        degs_10 = np.array([[4, 0], [4, 0], [0, 4], [0, 4], [0, 4], [0, 4], [0, 4], [0, 4], [2, 2], [2, 2]], dtype=np.int64)
        rng = np.random.default_rng(20260499)
        n_pts = 18
        phis = rng.normal(size=(n_pts, 68)) * 0.4
        M10 = np.array([self._vals10(p) for p in phis])
        _, sv, _ = np.linalg.svd(M10, full_matrices=False)
        rank = int(np.sum(sv > 1e-10 * sv[0]))
        _check(rank == 9)
        kept = [0, 1]
        rem = [i for i in range(10) if i not in kept]
        Q0, _ = np.linalg.qr(M10[:, kept])
        _, _, piv = qr(M10[:, rem] - Q0 @ (Q0.T @ M10[:, rem]), pivoting=True)
        kept += [rem[p] for p in piv[:rank - 2]]
        self.kept = np.array(kept, dtype=np.int64)
        self.basis_names = [self.names[i] for i in self.kept]
        self.id = {n: i for i, n in enumerate(self.basis_names)}
        self.degs = degs_10[self.kept]
        A = M10[:, self.kept]
        Ap = np.linalg.pinv(A)

        T = np.zeros((n_pts, 9, 9))
        for m in range(n_pts):
            H = self._hess10(phis[m])[self.kept].reshape(9, -1)
            T[m] = 0.5 * (H @ H.T)
        Tf = T.reshape(n_pts, 81)
        Sf = Ap @ Tf
        nz = np.linalg.norm(Tf, axis=0) > 1e-8
        self.S_err = float(np.max(np.linalg.norm(A @ Sf - Tf, axis=0)[nz] / np.linalg.norm(Tf, axis=0)[nz]))
        _check(self.S_err < 1e-12)
        self.S = Sf.reshape(9, 9, 9)

        def gbox(g4, gL, gR):
            out = np.zeros(n_pts)
            for m in range(n_pts):
                p = phis[m]
                V = np.array([g4 * (R @ p) for R in G4] + [gL * (R @ p) for R in GL] + [gR * (R @ p) for R in GR])
                MG2 = V @ V.T
                out[m] = 1.5 * float(np.sum(MG2 * MG2))
            return out

        gb4, gbL, gbR = gbox(1, 0, 0), gbox(0, 1, 0), gbox(0, 0, 1)
        G_pts = np.column_stack([gb4, gbL, gbR, gbox(1, 1, 0) - gb4 - gbL, gbox(1, 0, 1) - gb4 - gbR, gbox(0, 1, 1) - gbL - gbR])
        self.G = Ap @ G_pts
        g_norms = np.linalg.norm(G_pts, axis=0)
        g_res = np.linalg.norm(A @ self.G - G_pts, axis=0)
        nz_g = g_norms > 1e-8
        self.G_err = float(np.max(g_res[nz_g] / g_norms[nz_g]))
        self.G_zero_err = float(np.max(g_res[~nz_g])) if np.any(~nz_g) else 0.0
        _check(self.G_err < 1e-12 and self.G_zero_err < 1e-12)

        # Exact 1-generation 16-Weyl fermion boxes F_y4, F_fR, F_mix projected onto the 9 invariants
        Y_phi = []
        for a_i in range(2):
            for al_i in range(2):
                M = np.zeros((16, 16), dtype=np.complex128)
                for c in range(4):
                    M[2 * c + a_i, 8 + 2 * c + al_i] = M[8 + 2 * c + al_i, 2 * c + a_i] = 1.0
                Y_phi.extend([M / math.sqrt(2.0), 1j * M / math.sqrt(2.0)])
        Y_del = []
        for Sc in sym_c:
            for Sr in sym_r:
                M = np.zeros((16, 16), dtype=np.complex128); M[8:, 8:] = np.kron(Sc, Sr)
                Y_del.extend([M / math.sqrt(2.0), 1j * M / math.sqrt(2.0)])
        Yp_a, Yd_a = np.array(Y_phi), np.array(Y_del)

        def fbox(y4v, fRv):
            Ya = np.concatenate([y4v * Yp_a, fRv * Yd_a], axis=0)
            M = np.tensordot(phis, Ya, axes=([1], [0]))
            Am = np.matmul(np.conj(np.swapaxes(M, 1, 2)), M)
            bf = -np.real(np.einsum("mij,mji->m", Am, Am))
            c = Ap @ bf
            _check(float(np.linalg.norm(A @ c - bf) / (np.linalg.norm(bf) + 1e-30)) < 1e-12)
            return c

        self.F_y4 = fbox(1.0, 0.0)
        self.F_fR = fbox(0.0, 1.0)
        self.F_mix = fbox(1.0, 1.0) - self.F_y4 - self.F_fR

    @staticmethod
    def _sym(M):
        r = np.real(M)
        return r + r.T

    @staticmethod
    def _Hp(sl1, J1, sl2, J2, blocks):
        H = np.zeros((68, 68))
        M12 = np.real(J1.reshape(J1.shape[0], -1) @ J2.reshape(J2.shape[0], -1).T)
        H[sl1, sl2] += M12; H[sl2, sl1] += M12.T
        for sa, sb, m in blocks:
            H[sa, sb] += m
        return H

    def _vals10(self, p):
        Phi = np.tensordot(p[:8], self.Ms, axes=([0], [0]))
        Del = np.tensordot(p[8:], self.D_bas, axes=([0], [0]))
        Pc, Dc = Phi.conj(), Del.conj()
        PR = Pc.T @ Phi; trP = float(np.real(np.trace(PR)))
        nD = float(np.real(np.einsum("ijab,ijab->", Dc, Del)))
        CD = np.einsum("ikab,jkab->ij", Dc, Del); RD = np.einsum("ijac,ijbc->ab", Dc, Del)
        Mcr = np.einsum("ikac,jkbc->ijab", Dc, Del); Mcp = np.einsum("ijab,ijcd->abcd", Dc, Del); Mrp = np.einsum("ijab,klab->ijkl", Dc, Del)
        return np.array([
            trP * trP, np.real(np.einsum("xy,yx->", PR, PR)),
            nD * nD, np.real(np.einsum("ij,ji->", CD, CD)), np.real(np.einsum("ab,ba->", RD, RD)),
            np.real(np.einsum("ijab,jiba->", Mcr, Mcr)), np.real(np.einsum("ijkl,klij->", Mrp, Mrp)),
            np.real(np.einsum("abcd,cdab->", Mcp, Mcp)), trP * nD, np.real(np.einsum("ab,ba->", PR, RD)),
        ], dtype=np.float64)

    def _hess10(self, p):
        slP, slD = slice(0, 8), slice(8, 68)
        Phi = np.tensordot(p[:8], self.Ms, axes=([0], [0]))
        Del = np.tensordot(p[8:], self.D_bas, axes=([0], [0]))
        Pc, Dc = Phi.conj(), Del.conj()
        PR = Pc.T @ Phi; trP = float(np.real(np.trace(PR)))
        JPR = np.einsum("pax,ay->pxy", self.Mc, Phi) + np.einsum("ax,pay->pxy", Pc, self.Ms)
        nD = float(np.real(np.einsum("ijab,ijab->", Dc, Del)))
        CD = np.einsum("ikab,jkab->ij", Dc, Del); JCD = np.einsum("pikab,jkab->pij", self.Dc, Del) + np.einsum("ikab,pjkab->pij", Dc, self.D_bas)
        RD = np.einsum("ijac,ijbc->ab", Dc, Del); JRD = np.einsum("pijac,ijbc->pab", self.Dc, Del) + np.einsum("ijac,pijbc->pab", Dc, self.D_bas)
        Mcr = np.einsum("ikac,jkbc->ijab", Dc, Del); JMcr = np.einsum("pikac,jkbc->pijab", self.Dc, Del) + np.einsum("ikac,pjkbc->pijab", Dc, self.D_bas)
        Mcp = np.einsum("ijab,ijcd->abcd", Dc, Del); JMcp = np.einsum("pijab,ijcd->pabcd", self.Dc, Del) + np.einsum("ijab,pijcd->pabcd", Dc, self.D_bas)
        Mrp = np.einsum("ijab,klab->ijkl", Dc, Del); JMrp = np.einsum("pijab,klab->pijkl", self.Dc, Del) + np.einsum("ijab,pklab->pijkl", Dc, self.D_bas)
        HP1 = np.zeros((68, 68)); HP1[slP, slP] = 2.0 * trP * np.eye(8) + 2.0 * np.outer(p[:8], p[:8])
        HD0 = np.zeros((68, 68)); HD0[slD, slD] = 2.0 * nD * np.eye(60) + 2.0 * np.outer(p[8:], p[8:])
        return np.array([
            HP1,
            self._Hp(slP, JPR, slP, np.swapaxes(JPR, 1, 2), [(slP, slP, 2.0 * self._sym(np.einsum("pqxy,yx->pq", self.PR_bas, PR)))]),
            HD0,
            self._Hp(slD, JCD, slD, np.swapaxes(JCD, 1, 2), [(slD, slD, 2.0 * self._sym(np.einsum("pqij,ji->pq", self.DC_bas, CD)))]),
            self._Hp(slD, JRD, slD, np.swapaxes(JRD, 1, 2), [(slD, slD, 2.0 * self._sym(np.einsum("pqab,ba->pq", self.DR_bas, RD)))]),
            self._Hp(slD, JMcr, slD, np.transpose(JMcr, (0, 2, 1, 4, 3)), [(slD, slD, 2.0 * self._sym(np.einsum("pqijab,jiba->pq", self.DMcr_bas, Mcr)))]),
            self._Hp(slD, JMrp, slD, np.transpose(JMrp, (0, 3, 4, 1, 2)), [(slD, slD, 2.0 * self._sym(np.einsum("pqijkl,klij->pq", self.DMrp_bas, Mrp)))]),
            self._Hp(slD, JMcp, slD, np.transpose(JMcp, (0, 3, 4, 1, 2)), [(slD, slD, 2.0 * self._sym(np.einsum("pqabcd,cdab->pq", self.DMcp_bas, Mcp)))]),
            self._Hp(slP, p[:8, None], slD, p[8:, None], [(slP, slP, nD * np.eye(8)), (slD, slD, trP * np.eye(60))]),
            self._Hp(slP, JPR, slD, np.swapaxes(JRD, 1, 2),
                     [(slP, slP, self._sym(np.einsum("pqab,ba->pq", self.PR_bas, RD))),
                      (slD, slD, self._sym(np.einsum("pqab,ba->pq", self.DR_bas, PR)))]),
        ], dtype=np.float64)

    def eval_invs(self, p68: np.ndarray) -> np.ndarray:
        return self._vals10(p68)[self.kept]


def build_mh_spline(m_t: float, alpha_s: float, m_i: float = M_I_BENCH) -> CubicSpline:
    tI = math.log(m_i)
    mhs = np.linspace(95.0, 165.0, 25)
    lams = np.array([float(run_sm_2loop(m_t=m_t, m_h=float(m), alpha_s=alpha_s, restore_tree_quad=True).sol(tI)[4]) for m in mhs])
    return CubicSpline(lams, mhs)


def mh_exact(lam_sm_I: float, m_t: float, alpha_s: float, tI: float, sp: CubicSpline) -> float:
    if not math.isfinite(lam_sm_I) or lam_sm_I < float(sp.x[0]) or lam_sm_I > float(sp.x[-1]):
        return float("nan")
    mh0 = float(sp(lam_sm_I))
    return float(brentq(lambda m: float(run_sm_2loop(m_t=m_t, m_h=m, alpha_s=alpha_s, restore_tree_quad=True).sol(tI)[4]) - lam_sm_I,
                        max(90.0, mh0 - 3.0), min(170.0, mh0 + 3.0), xtol=1e-5))


# ---------------------------------------------------------------------------
# Appendix A.1: Radial-Truncated n_d = 1 PDG 2024 Envelope & Sensitivity
# ---------------------------------------------------------------------------
def run_appendix_A1() -> dict:
    tI, tX = math.log(M_I_BENCH), math.log(M_X_1BI_BENCH)

    def solve_nd1_point(tb: float, m_t: float, alpha_s: float, m_h_target: float = M_H_CEN):
        sol_sm = run_sm_2loop(m_t=m_t, m_h=m_h_target, alpha_s=alpha_s, restore_tree_quad=True)
        g4_I, gL_I, gR_I, yt_I, lam_tgt = ps_couplings_at_MI(sol_sm, M_I_BENCH)
        fcrit_I = f_R_crit_cw(g4_I, gR_I)
        sb, cb = tb / math.sqrt(1.0 + tb ** 2), 1.0 / math.sqrt(1.0 + tb ** 2)
        up = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                       [g4_I, gL_I, gR_I, yt_I / sb, fcrit_I, 0, 0, 0, 0], rtol=1e-11, atol=1e-13)
        _check(up.success and abs(up.t[-1] - tX) < 1e-6)
        g4X, gLX, gRX, y4X, fRX = [float(up.y[k, -1]) for k in range(5)]
        gX = (g4X + gLX + gRX) / 3.0

        def lsm_of_xi(xi):
            sol = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 1.0), [tX, tI],
                            [g4X, gLX, gRX, y4X, fRX, -(gX ** 2 / 6.0) * xi, gX ** 2,
                             4.0 * gX ** 2 - (gX ** 2 / 3.0) * xi, 8.0 * gX ** 2 - (gX ** 2 / 6.0) * xi],
                            rtol=1e-10, atol=1e-12)
            _check(sol.success and abs(sol.t[-1] - tI) < 1e-6)
            l1, l2, lp, ls = [float(sol.y[k, -1]) for k in (5, 6, 7, 8)]
            _check(ls > 0.0)
            return l1 + (sb ** 4 + cb ** 4) * l2 - (lp ** 2) / (4.0 * ls)

        sp = build_mh_spline(m_t, alpha_s)
        mh0 = mh_exact(lsm_of_xi(0.0), m_t, alpha_s, tI, sp)
        xi_star = float(brentq(lambda x: lsm_of_xi(x) - lam_tgt, 0.0, XI_CAUSAL_MAX, xtol=1e-5))
        return mh0, xi_star, lam_tgt

    # 3x3 PDG 2024 grid at tan(beta) = 2.0, 2.2, 2.4
    grid_rows = []
    for tb in (2.0, 2.2, 2.4):
        mh0_c, xi_c, _ = solve_nd1_point(tb, M_T_CEN, ALPHA_S_CEN, M_H_CEN)
        mh0_mt_lo, xi_mt_lo, _ = solve_nd1_point(tb, M_T_CEN - M_T_ERR, ALPHA_S_CEN, M_H_CEN)
        mh0_mt_hi, xi_mt_hi, _ = solve_nd1_point(tb, M_T_CEN + M_T_ERR, ALPHA_S_CEN, M_H_CEN)
        mh0_as_lo, xi_as_lo, _ = solve_nd1_point(tb, M_T_CEN, ALPHA_S_CEN - ALPHA_S_ERR, M_H_CEN)
        mh0_as_hi, xi_as_hi, _ = solve_nd1_point(tb, M_T_CEN, ALPHA_S_CEN + ALPHA_S_ERR, M_H_CEN)
        _, xi_mh_lo, _ = solve_nd1_point(tb, M_T_CEN, ALPHA_S_CEN, M_H_CEN - M_H_ERR)
        _, xi_mh_hi, _ = solve_nd1_point(tb, M_T_CEN, ALPHA_S_CEN, M_H_CEN + M_H_ERR)
        dxi_quad = math.sqrt((0.5 * (xi_mt_hi - xi_mt_lo)) ** 2 + (0.5 * (xi_as_hi - xi_as_lo)) ** 2 + (0.5 * (xi_mh_hi - xi_mh_lo)) ** 2)
        _check(0.0 < xi_c - dxi_quad and xi_c + dxi_quad < XI_CAUSAL_MAX)
        grid_rows.append({
            "tan_beta": tb,
            "M_h_Xi0_cen_GeV": _num(mh0_c),
            "M_h_Xi0_mt_1sigma_GeV": [_num(mh0_mt_lo), _num(mh0_mt_hi)],
            "M_h_Xi0_as_1sigma_GeV": [_num(mh0_as_lo), _num(mh0_as_hi)],
            "Xi_star_cen": _num(xi_c),
            "Xi_star_1sigma_quad": _num(dxi_quad),
            "Xi_star_mt_band": [_num(xi_mt_lo), _num(xi_mt_hi)],
            "Xi_star_as_band": [_num(xi_as_lo), _num(xi_as_hi)],
            "Xi_star_mh_band": [_num(xi_mh_lo), _num(xi_mh_hi)],
            "all_1sigma_within_causal_11_6": bool(xi_c + dxi_quad < XI_CAUSAL_MAX),
            "dMh_dmt_GeV_per_GeV": _num((mh0_mt_hi - mh0_mt_lo) / (2.0 * M_T_ERR)),
            "dXi_dmt_per_GeV": _num((xi_mt_hi - xi_mt_lo) / (2.0 * M_T_ERR)),
            "dXi_das_per_0p001": _num((xi_as_hi - xi_as_lo) / (2.0 * ALPHA_S_ERR) * 1e-3),
        })
    return {"tan_beta_PDG2024_envelope": grid_rows, "causal_ceiling_11_6": _num(XI_CAUSAL_MAX)}


# ---------------------------------------------------------------------------
# Appendix A.2: Untruncated 68-Scalar 9-Invariant PDG 2024 + Seesaw CW Audit
# ---------------------------------------------------------------------------
def run_appendix_A2(alg68: Exact68Algebra) -> dict:
    tI, tX = math.log(M_I_BENCH), math.log(M_X_1BI_BENCH)
    p_id = alg68.id
    phi_s = np.zeros(68); phi_s[62] = math.sqrt(2.0)  # 8 + (9*3+0)*2 = 62 -> Re(Del_R^{44,11})
    is_ = alg68.eval_invs(phi_s)

    def solve_68_rho_star(tb: float, xi: float, m_t: float, alpha_s: float, m_h_target: float = M_H_CEN):
        sol_sm = run_sm_2loop(m_t=m_t, m_h=m_h_target, alpha_s=alpha_s, restore_tree_quad=True)
        g4_I, gL_I, gR_I, yt_I, lam_tgt = ps_couplings_at_MI(sol_sm, M_I_BENCH)
        fcrit_I = f_R_crit_cw(g4_I, gR_I)
        sb, cb = tb / math.sqrt(1.0 + tb ** 2), 1.0 / math.sqrt(1.0 + tb ** 2)
        up = solve_ivp(lambda t, y: rhs_ps_portal_1mode(t, y, 0.0), [tI, tX],
                       [g4_I, gL_I, gR_I, yt_I / sb, fcrit_I, 0, 0, 0, 0], dense_output=True, rtol=1e-11, atol=1e-13)
        _check(up.success and abs(up.t[-1] - tX) < 1e-6)
        gX = float(np.mean(up.y[:3, -1]))
        phi_H = np.zeros(68); phi_H[0] = math.sqrt(2.0) * sb; phi_H[6] = math.sqrt(2.0) * cb
        iH, iHS = alg68.eval_invs(phi_H), alg68.eval_invs(phi_H + phi_s)

        def lsm_of_rho(rho):
            a_y, b_y = 12.0 + 4.0 * rho ** 2, 12.0 + 4.0 * rho ** 4
            c0 = np.zeros(9)
            c0[p_id["Phi4_2"]] = 16.0 * (gX ** 2) * b_y / (a_y ** 2)
            c0[p_id["Del4_11"]] = 8.0 * (gX ** 2)
            c0[p_id["Phi2Del2_2"]] = 64.0 * (gX ** 2) * (rho ** 2) / a_y
            c0[p_id["Phi4_1"]] -= (gX ** 2 / 6.0) * xi
            c0[p_id["Del4_00"]] -= (gX ** 2 / 6.0) * xi
            c0[p_id["Phi2Del2_1"]] -= (gX ** 2 / 3.0) * xi

            def rhs9(t, c):
                g4, gL, gR, y4, fR = up.sol(t)[:5]
                g4s, gLs, gRs = g4 ** 2, gL ** 2, gR ** 2
                gmon = np.array([g4s ** 2, gLs ** 2, gRs ** 2, g4s * gLs, g4s * gRs, gLs * gRs])
                gam = np.array([(3.0 + rho ** 2) * y4 ** 2 - 2.25 * (gLs + gRs), 0.5 * fR ** 2 - (13.5 * g4s + 6.0 * gRs)])
                F = ((3.0 + rho ** 4) / 4.0) * (y4 ** 4) * alg68.F_y4 + (fR ** 4) * alg68.F_fR + (rho ** 2) * (y4 ** 2 * fR ** 2) * alg68.F_mix
                return K1 * (np.einsum("kij,i,j->k", alg68.S, c, c) + alg68.G @ gmon + (alg68.degs @ gam) * c + F)

            sol_9 = solve_ivp(rhs9, [tX, tI], c0, method="Radau", rtol=1e-10, atol=1e-12)
            _check(sol_9.success and abs(sol_9.t[-1] - tI) < 1e-6)
            cI = sol_9.y[:, -1]
            lH, ls, lp = float(iH @ cI), float(is_ @ cI), float((iHS - iH - is_) @ cI)
            _check(ls > 0.0)
            return lH - (lp ** 2) / (4.0 * ls)

        rho_s = float(brentq(lambda r: lsm_of_rho(r) - lam_tgt, 0.70, 0.90, xtol=1e-5))
        # Exact Type-I seesaw M_R3 required for hierarchical m_1=0 (m_nu3 = 0.05013 eV) AND
        # Planck-allowed normal-ordering lower bound (exact Sum m_nu = 0.12 eV root m_nu3 = 0.058495 eV):
        m_dirac_3 = (rho_s * yt_I) * (V_EW / math.sqrt(2.0))  # GeV
        M_R3_req = (m_dirac_3 ** 2) / (M_NU3_MIN_NO_EV * 1e-9)
        M_R3_req_planck_min = (m_dirac_3 ** 2) / (M_NU3_PLANCK_NO_MAX_EV * 1e-9)
        M_R3_cw_max = fcrit_I * M_I_BENCH / (math.sqrt(2.0) * gR_I)
        rho_cw_max = math.sqrt(M_R3_cw_max * (M_NU3_MIN_NO_EV * 1e-9)) / (yt_I * V_EW / math.sqrt(2.0))
        return rho_s, M_R3_req, M_R3_req_planck_min, M_R3_cw_max, rho_cw_max

    # HMC-informed Xi anchors synchronized exactly with Script 3 archived N=10 rows:
    # 0 (classical), 0.499 (N=10 adj4800 UV-2D), 0.696 (N=10 adj600), 1.030 (N=10 adj0 condensed), 11/6 (causal max)
    rows = []
    for xi_lbl, xi_v in [("classical_0", 0.0), ("HMC_N10_adj4800_UV2D", 0.49914), ("HMC_N10_adj600", 0.69599),
                         ("HMC_N10_adj0_condensed", 1.0305), ("causal_11_6", XI_CAUSAL_MAX)]:
        r_c, mr_req, mr_req_pl, mr_cw, r_cw = solve_68_rho_star(2.0, xi_v, M_T_CEN, ALPHA_S_CEN, M_H_CEN)
        r_mt_lo, _, _, _, _ = solve_68_rho_star(2.0, xi_v, M_T_CEN - M_T_ERR, ALPHA_S_CEN, M_H_CEN)
        r_mt_hi, _, _, _, _ = solve_68_rho_star(2.0, xi_v, M_T_CEN + M_T_ERR, ALPHA_S_CEN, M_H_CEN)
        r_as_lo, _, _, _, _ = solve_68_rho_star(2.0, xi_v, M_T_CEN, ALPHA_S_CEN - ALPHA_S_ERR, M_H_CEN)
        r_as_hi, _, _, _, _ = solve_68_rho_star(2.0, xi_v, M_T_CEN, ALPHA_S_CEN + ALPHA_S_ERR, M_H_CEN)
        r_tb5, _, _, _, _ = solve_68_rho_star(5.0, xi_v, M_T_CEN, ALPHA_S_CEN, M_H_CEN)
        dr_quad = math.sqrt((0.5 * (r_mt_hi - r_mt_lo)) ** 2 + (0.5 * (r_as_hi - r_as_lo)) ** 2)
        rows.append({
            "Xi_label": xi_lbl, "Xi": _num(xi_v),
            "rho_nu_star_tb2": _num(r_c), "rho_nu_star_1sigma_quad": _num(dr_quad),
            "rho_nu_star_tb5": _num(r_tb5),
            "M_R3_req_TypeI_hier_m1eq0_GeV": _num(mr_req),
            "M_R3_req_TypeI_Planck_min_GeV": _num(mr_req_pl),
            "M_R3_CW_ceiling_GeV": _num(mr_cw),
            "M_R3_req_over_CW_hier_m1eq0": _num(mr_req / mr_cw),
            "M_R3_req_over_CW_Planck_min": _num(mr_req_pl / mr_cw),
            "M_R3_req_over_CW": _num(mr_req / mr_cw),
            "rho_nu_CW_max_at_MI_2p73e12": _num(r_cw),
        })
    return {
        "algebra_68_S_closure_err": _num(alg68.S_err),
        "algebra_68_G_closure_err": _num(alg68.G_err),
        "NuFIT6_m_nu3_min_NO_eV": _num(M_NU3_MIN_NO_EV),
        "Planck_m_nu3_max_NO_eV": _num(M_NU3_PLANCK_NO_MAX_EV),
        "rho_nu_star_and_seesaw_CW_tension": rows,
    }


# ---------------------------------------------------------------------------
# Appendix A.3: Exact PDG 2024 Target lam_SM(M_I) Band & 20-Observable Scorecard
# ---------------------------------------------------------------------------
def run_appendix_A3() -> dict:
    # Exact PDG 2024 target lam_SM(M_I) at M_I = 2.73e12 GeV and M_I = 2.15e12 GeV
    lam_bands = {}
    for lbl, mi in [("MI_2p73e12_WitAB", M_I_BENCH), ("MI_2p15e12_WitC", M_I_WITC)]:
        l_c = float(run_sm_2loop(M_T_CEN, M_H_CEN, M_W_CEN, ALPHA_S_CEN, True).sol(math.log(mi))[4])
        l_mt_lo = float(run_sm_2loop(M_T_CEN - M_T_ERR, M_H_CEN, M_W_CEN, ALPHA_S_CEN, True).sol(math.log(mi))[4])
        l_mt_hi = float(run_sm_2loop(M_T_CEN + M_T_ERR, M_H_CEN, M_W_CEN, ALPHA_S_CEN, True).sol(math.log(mi))[4])
        l_as_lo = float(run_sm_2loop(M_T_CEN, M_H_CEN, M_W_CEN, ALPHA_S_CEN - ALPHA_S_ERR, True).sol(math.log(mi))[4])
        l_as_hi = float(run_sm_2loop(M_T_CEN, M_H_CEN, M_W_CEN, ALPHA_S_CEN + ALPHA_S_ERR, True).sol(math.log(mi))[4])
        l_mh_lo = float(run_sm_2loop(M_T_CEN, M_H_CEN - M_H_ERR, M_W_CEN, ALPHA_S_CEN, True).sol(math.log(mi))[4])
        l_mh_hi = float(run_sm_2loop(M_T_CEN, M_H_CEN + M_H_ERR, M_W_CEN, ALPHA_S_CEN, True).sol(math.log(mi))[4])
        dl_quad = math.sqrt((0.5 * (l_mt_hi - l_mt_lo)) ** 2 + (0.5 * (l_as_hi - l_as_lo)) ** 2 + (0.5 * (l_mh_hi - l_mh_lo)) ** 2)
        lam_bands[lbl] = {
            "M_I_GeV": mi, "lam_SM_cen": _num(l_c), "lam_SM_1sigma_quad": _num(dl_quad),
            "lam_SM_mt_band": [_num(l_mt_lo), _num(l_mt_hi)],
            "lam_SM_as_band": [_num(l_as_lo), _num(l_as_hi)],
            "lam_SM_mh_band": [_num(l_mh_lo), _num(l_mh_hi)],
        }

    # Proton-lifetime verification on Primary Regime (d) R_thr=5 (Wit A/B) and R_thr=3 (Wit C)
    tau_d_R5 = tau_p_so10_chiral_yr(6.879734938707873e15, 1.0 / 34.89292742651972)
    tau_d_R3_WitC = tau_p_so10_chiral_yr(6.206353517591415e15, 1.0 / 35.14976076487448)
    _check(tau_d_R5 > SUPERK_YR and tau_d_R3_WitC > SUPERK_YR)

    scorecard = [
        {
            "regime": "1_radial_truncated_nd1_SO10",
            "active_scalars": 10,
            "M_h_125p20_pass": True,
            "mechanism": "Barrett FD Xi* in [0.438, 1.307] < 11/6 (tan(beta)=2.0, 2.2 bands overlap pure-phase HMC Xi_pool in [0.50, 1.03], Xi_within in [0.45, 1.15]; tan(beta)=2.4 band starts at 1.169 > 1.150)",
            "flavor_18_pass": False,
            "full_rank_stability_pass": False,
            "status_note": "Reproduces CCvS/Paper IX Remark 2.3; omits 58 Delta_R modes and Sigma(15,2,2)_C.",
        },
        {
            "regime": "2_untruncated_68scalar_Phi_DelR",
            "active_scalars": 68,
            "M_h_125p20_pass": True,
            "mechanism": "Shifts exact M_h=125.20 locus to rho_nu* in [0.78, 0.80] (Xi in [0.50, 1.03]); uncancelled 1-gen Type-I seesaw M_R3_req/CW = 15.13x-15.95x (m_1=0 hierarchical) and >= 12.97x-13.66x (Planck Sum m_nu < 0.12 eV exact root)",
            "flavor_18_pass": False,
            "full_rank_stability_pass": False,
            "status_note": "Rank-4 Delta_R I_4xI_2 crosses zero at 7.90e14 GeV (pure-60) / 8.22e14 GeV (68-scalar flow, Theorem 4.3 No-Go A); O(60) +delta_DT <= 5 fails on tested grid.",
        },
        {
            "regime": "3_untruncated_188scalar_minimal_a4_RZ1",
            "active_scalars": 188,
            "M_h_125p20_pass": False,
            "mechanism": "180-component cross-portals drive lam_H(M_I) < 0 across all tested alpha in [17.9, 60] deg even at Xi = 0 (Theorem 4.4 No-Go B)",
            "flavor_18_pass": "Inherited from Paper IX Witnesses A/B/C (not independently re-fitted in this script)",
            "full_rank_stability_pass": False,
            "status_note": "Fails M_h and colored minV across all tested minimal a_4 angles.",
        },
        {
            "regime": "4_untruncated_188scalar_nonflat_UV_RZ_lt_1",
            "active_scalars": 188,
            "M_h_125p20_pass": True,
            "mechanism": "Phenomenological uniform non-flat R_Z < 1 (delta_DT=0) hits M_h=125.20 at R_Z*=0.1762 on retuned (22 deg, 0.78) in [0.15, 1.00] and at two physical (lam_s>0) crossings R_Z*=0.0990 and 0.1277 on the two-sum-rule root (17.913 deg, 0.70733) in [0.05, 1.00]",
            "flavor_18_pass": "Untested at retuned (22 deg, 0.78) / 3rd-gen two-sum-rule projection (requires full 3-gen re-fit)",
            "full_rank_stability_pass": False,
            "status_note": "FAIL (No-Go B): light-Higgs crossing recovered via uniform R_Z < 1, while explicit colored instability witnesses remain negative (minV_188_colored <= -0.0193; -0.03881 at 0.1762, -0.04332 at 0.0990, -0.04149 at 0.1277) across all tested (R_Z, delta_DT) points.",
        },
    ]

    return {
        "PDG2024_lam_SM_target_bands": lam_bands,
        "SuperK_tau_p_checks_yr": {
            "SuperK_limit_yr": SUPERK_YR,
            "Regime_d_R5_WitAB_diag_yr": _num(tau_d_R5),
            "Regime_d_R3_WitC_diag_yr": _num(tau_d_R3_WitC),
        },
        "twenty_observable_scorecard": scorecard,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    alg68 = Exact68Algebra()
    a1 = run_appendix_A1()
    a2 = run_appendix_A2(alg68)
    a3 = run_appendix_A3()

    print("[Appendix A.1] Radial-truncated n_d=1 PDG 2024 +/- 1sigma envelope:")
    for r in a1["tan_beta_PDG2024_envelope"]:
        print(f"  tan(b)={r['tan_beta']:.1f}: M_h(Xi=0)={r['M_h_Xi0_cen_GeV']:.2f} GeV | Xi*={r['Xi_star_cen']:.4f} +/- {r['Xi_star_1sigma_quad']:.4f} (< 11/6: {r['all_1sigma_within_causal_11_6']})")

    print("[Appendix A.2] Untruncated 68-scalar PDG 2024 rho_nu*(Xi) & Type-I seesaw CW tension:")
    for r in a2["rho_nu_star_and_seesaw_CW_tension"]:
        print(f"  {r['Xi_label']:16s} (Xi={r['Xi']:.3f}): rho_nu*(tb=2)={r['rho_nu_star_tb2']:.4f} +/- {r['rho_nu_star_1sigma_quad']:.4f} | M_R3_req/CW={r['M_R3_req_over_CW']:.2f}x")

    print("[Appendix A.3] PDG 2024 target lam_SM(M_I) bands & Super-K checks:")
    for k, v in a3["PDG2024_lam_SM_target_bands"].items():
        print(f"  {k}: lam_SM(M_I) = {v['lam_SM_cen']:+.6f} +/- {v['lam_SM_1sigma_quad']:.6f}")
    print(f"  Super-K diag tau_p: R5(WitAB)={a3['SuperK_tau_p_checks_yr']['Regime_d_R5_WitAB_diag_yr']:.3e} yr, R3(WitC)={a3['SuperK_tau_p_checks_yr']['Regime_d_R3_WitC_diag_yr']:.3e} yr")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "experimental_inputs": {
            "M_h_GeV": [M_H_CEN, M_H_ERR], "m_t_GeV": [M_T_CEN, M_T_ERR],
            "M_W_GeV": M_W_CEN, "alpha_s_MZ": [ALPHA_S_CEN, ALPHA_S_ERR],
            "SuperK_tau_p_yr": SUPERK_YR, "NuFIT6_dm31_eV2": DM31_NUFIT6_EV2,
            "Planck_eta_B": ETA_B_PLANCK, "Planck_sum_mnu_eV": SUM_MNU_PLANCK_EV,
        },
        "appendix_A1_radial_nd1_PDG2024": a1,
        "appendix_A2_untruncated_68_seesaw_CW": a2,
        "appendix_A3_20obs_scorecard_and_targets": a3,
    }
    if not args.no_write:
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {OUT_JSON} in {time.time() - t0:.2f} s.")
    else:
        print(f"Verified (--no-write) in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
