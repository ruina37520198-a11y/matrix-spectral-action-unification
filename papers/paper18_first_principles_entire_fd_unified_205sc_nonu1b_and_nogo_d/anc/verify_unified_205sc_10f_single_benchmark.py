#!/usr/bin/env python3
"""
Paper XVIII -- Standalone Verification Script 3:
Single-Benchmark Unification of the 205-Scalar (60-Coupling) G_422 x U(1)_PQ + 10_F +
General Non-U(1)_B CPV 16-Scalar / 14-Scalar 4-Scale EFT Tower with Exact Integer
kappa_diff = 1, Exact-Rational 63-Block S^204 SOS, Exact Saxion Schur Decoupling,
Exact-Rational 6x6/7x7 Global Minimum Certificates, 19-Observable 3-Gen Flavor,
Signed W_R-Included Boltzmann Leptogenesis, and 7-Point PDG 2024 Sensitivity.

100% standalone inside Paper XVIII anc/ (imports ONLY sibling Script 2 and loads
sibling Script 1 JSON). Pure 7-bit ASCII, LF, deterministic, zero PyTorch.
Usage: PYTHONHASHSEED=0 python -B verify_unified_205sc_10f_single_benchmark.py
Outputs: unified_205sc_10f_single_benchmark_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, qr
from scipy.optimize import brentq, minimize
from scipy.special import kn


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

ANC_DIR = Path(__file__).resolve().parent
if str(ANC_DIR) not in sys.path:
    sys.path.insert(0, str(ANC_DIR))

import verify_nogo_d_and_exact_17c_nonu1b_algebra as s2

SCRIPT1_JSON = ANC_DIR / "pure_master_entire_fd_and_rz_hmc_results.json"
OUT_JSON = ANC_DIR / "unified_205sc_10f_single_benchmark_results.json"

K1 = 1.0 / (16.0 * math.pi * math.pi)
K2 = K1 * K1

# PDG 2024, Huang & Zhou (2020) Table 2, NuFIT 6.0 (IC24 w/ SK-atm NO), Planck 2018
M_Z_CEN = 91.1880
M_W_CEN = 80.3692
M_H_CEN = 125.20
M_T_CEN = 172.57
ALPHA_S_CEN = 0.1180
V_EW = 246.21965
V_H = V_EW / math.sqrt(2.0)
V_HZ = 246.0 / math.sqrt(2.0)
ALPHA_EM = 1.0 / 137.035999084
M_PL = 1.22089e19
G_STAR = 106.75
G_STAR_S0 = 43.0 / 11.0
C_SPH = 28.0 / 79.0
ETA_B_PREFAC = C_SPH * (3.0 / 4.0) * (G_STAR_S0 / G_STAR)
ETA_B_OBS = 6.12e-10
M_STAR_EV = 1.08e-3
SUPERK_YR = 2.4e34
HYPERK_1T10Y_YR = 7.8e34

MASS_MZ_QUARKS_UP = np.array([1.23e-3, 0.620, 168.26], dtype=np.float64)
MASS_MZ_QUARKS_DN = np.array([2.67e-3, 53.16e-3, 2.839], dtype=np.float64)
MASS_MZ_LEPTONS = np.array([0.48307e-3, 0.101766, 1.72856], dtype=np.float64)
CKM_S12, CKM_S23, CKM_S13, CKM_DELTA = 0.22501, 0.04183, 0.003732, 1.147
NUFIT6_DM2_21, NUFIT6_DM2_31 = 7.49e-5, 2.513e-3
NUFIT6_TH12_DEG, NUFIT6_TH23_DEG, NUFIT6_TH13_DEG, NUFIT6_DCP_DEG = 33.68, 43.3, 8.56, 212.0

B1_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0], dtype=np.float64)
B2_SM = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0, 35.0 / 6.0, 12.0],
    [11.0 / 10.0, 9.0 / 2.0, -26.0],
], dtype=np.float64)
CY_SM = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0], dtype=np.float64)
C_Y203_EXACT = np.array([[6.0, 7.5, 1.875], [2.0, 8.5, 1.875], [2.0, 7.5, 4.25]], dtype=np.float64)
C_Y14_EXACT = np.array([[5.0, 1.0, 0.0], [3.0, 3.0, 0.75], [0.0, 2.0, 2.0]], dtype=np.float64)


def _num(x: float | None, sig: int = 8):
    if x is None:
        return None
    xf = float(x)
    if not math.isfinite(xf):
        return None
    if xf == 0.0:
        return 0.0
    return float(f"{xf:.{sig}g}")


def _frac_floor_decimal_float(val: Fraction, sig: int = 7) -> float:
    if val == 0:
        return 0.0
    neg = val < 0
    av = -val if neg else val
    # Exact integer bit-length estimate of floor(log10(av)) -- immune to float(av) underflow/overflow!
    e = ((av.numerator.bit_length() - av.denominator.bit_length()) * 30103) // 100000
    while av < Fraction(10) ** e:
        e -= 1
    while av >= Fraction(10) ** (e + 1):
        e += 1
    scale = Fraction(10) ** (sig - 1 - e)
    scaled = av * scale
    if not neg:
        n_int = scaled.numerator // scaled.denominator
    else:
        n_int = (scaled.numerator + scaled.denominator - 1) // scaled.denominator
    f_out = Fraction(-n_int if neg else n_int, 1) / scale
    fl = float(f_out)
    if Fraction(fl) > val:
        fl = math.nextafter(fl, -math.inf)
    _check(Fraction(fl) <= val)
    return fl


def calibrated_tau_p(MX: float, gX: float) -> float:
    return 4.275e34 * ((MX / 6.8797e15) ** 4) * ((0.58535 / gX) ** 4)


# ---------------------------------------------------------------------------
# 1. Exact Two-Loop Machacek-Vaughn Gauge Betas & 4-Scale Unification
# ---------------------------------------------------------------------------
def compute_b2_machacek_vaughn(C2G: np.ndarray, weyls: list, scals: list) -> np.ndarray:
    n = len(C2G)
    M = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        M[a, a] = -(34.0 / 3.0) * (C2G[a] ** 2)
    for mult, dims, Ts, C2s in weyls:
        tot_d = 1.0
        for d in dims:
            tot_d *= d
        for a in range(n):
            Sa = mult * (tot_d / dims[a]) * Ts[a]
            M[a, a] += Sa * (2.0 * C2s[a] + (10.0 / 3.0) * C2G[a])
            for b in range(n):
                if b != a:
                    M[a, b] += 2.0 * Sa * C2s[b]
    for mult, dims, Ts, C2s in scals:
        tot_d = 1.0
        for d in dims:
            tot_d *= d
        for a in range(n):
            Sa = mult * (tot_d / dims[a]) * Ts[a]
            M[a, a] += Sa * (4.0 * C2s[a] + (2.0 / 3.0) * C2G[a])
            for b in range(n):
                if b != a:
                    M[a, b] += 4.0 * Sa * C2s[b]
    return M


def derive_all_gauge_betas():
    sm_weyl = [
        (3, (1, 2, 3), (0.6 / 36.0, 0.5, 0.5), (0.6 / 36.0, 0.75, 4.0 / 3.0)),
        (3, (1, 1, 3), (0.6 * 4.0 / 9.0, 0.0, 0.5), (0.6 * 4.0 / 9.0, 0.0, 4.0 / 3.0)),
        (3, (1, 1, 3), (0.6 / 9.0, 0.0, 0.5), (0.6 / 9.0, 0.0, 4.0 / 3.0)),
        (3, (1, 2, 1), (0.6 * 0.25, 0.5, 0.0), (0.6 * 0.25, 0.75, 0.0)),
        (3, (1, 1, 1), (0.6, 0.0, 0.0), (0.6, 0.0, 0.0)),
    ]
    sm_scal = [(1, (1, 2, 1), (0.6 * 0.25, 0.5, 0.0), (0.6 * 0.25, 0.75, 0.0))]
    _check(np.max(np.abs(compute_b2_machacek_vaughn(np.array([0.0, 2.0, 3.0]), sm_weyl, sm_scal) - B2_SM)) < 1e-12)

    B1_3221 = np.array([-7.0, -3.0, -7.0 / 3.0, 5.5], dtype=np.float64)
    w3 = [
        (3, (3, 2, 1, 1), (0.5, 0.5, 0.0, 1.0 / 24.0), (4.0 / 3.0, 0.75, 0.0, 1.0 / 24.0)),
        (3, (3, 1, 2, 1), (0.5, 0.0, 0.5, 1.0 / 24.0), (4.0 / 3.0, 0.0, 0.75, 1.0 / 24.0)),
        (3, (1, 2, 1, 1), (0.0, 0.5, 0.0, 3.0 / 8.0), (0.0, 0.75, 0.0, 3.0 / 8.0)),
        (3, (1, 1, 2, 1), (0.0, 0.0, 0.5, 3.0 / 8.0), (0.0, 0.0, 0.75, 3.0 / 8.0)),
    ]
    s3 = [
        (1.0, (1, 2, 2, 1), (0.0, 0.5, 0.5, 0.0), (0.0, 0.75, 0.75, 0.0)),
        (1.0, (1, 1, 3, 1), (0.0, 0.0, 2.0, 1.5), (0.0, 0.0, 2.0, 1.5)),
    ]
    B2_3221 = compute_b2_machacek_vaughn(np.array([3.0, 2.0, 2.0, 0.0]), w3, s3)
    # 1-Weyl SO(10) 10_F split under G_3221: 4_F = (1,2,2,0), 6_F = (3,1,1,-2/3) + (3bar,1,1,+2/3)
    w3_4F = [(1, (1, 2, 2, 1), (0.0, 0.5, 0.5, 0.0), (0.0, 0.75, 0.75, 0.0))]
    w3_6F = [
        (1, (3, 1, 1, 1), (0.5, 0.0, 0.0, 1.0 / 6.0), (4.0 / 3.0, 0.0, 0.0, 1.0 / 6.0)),
        (1, (3, 1, 1, 1), (0.5, 0.0, 0.0, 1.0 / 6.0), (4.0 / 3.0, 0.0, 0.0, 1.0 / 6.0)),
    ]
    B1_3221_4F = B1_3221 + np.array([0.0, 2.0 / 3.0, 2.0 / 3.0, 0.0])
    B1_3221_10F = B1_3221 + 2.0 / 3.0
    B2_3221_4F = compute_b2_machacek_vaughn(np.array([3.0, 2.0, 2.0, 0.0]), w3 + w3_4F, s3)
    B2_3221_10F = compute_b2_machacek_vaughn(np.array([3.0, 2.0, 2.0, 0.0]), w3 + w3_4F + w3_6F, s3)

    C2G4 = np.array([4.0, 2.0, 2.0])
    w4 = [
        (3, (4, 2, 1), (0.5, 0.5, 0.0), (15.0 / 8.0, 0.75, 0.0)),
        (3, (4, 1, 2), (0.5, 0.0, 0.5), (15.0 / 8.0, 0.0, 0.75)),
    ]
    w4_10F = [
        (1, (6, 1, 1), (1.0, 0.0, 0.0), (2.5, 0.0, 0.0)),
        (1, (1, 2, 2), (0.0, 0.5, 0.5), (0.0, 0.75, 0.75)),
    ]
    s4_205 = [
        (1.0, (1, 2, 2), (0.0, 0.5, 0.5), (0.0, 0.75, 0.75)),
        (1.0, (10, 1, 3), (3.0, 0.0, 2.0), (4.5, 0.0, 2.0)),
        (1.0, (15, 2, 2), (4.0, 0.5, 0.5), (4.0, 0.75, 0.75)),
        (0.5, (15, 1, 1), (4.0, 0.0, 0.0), (4.0, 0.0, 0.0)),
        # sigma(1,1,1)_C is a complete gauge singlet -> zero gauge beta contribution
    ]
    B1_422_205 = np.array([-5.0 / 3.0, 2.0, 26.0 / 3.0], dtype=np.float64)
    B1_422_205_10F = B1_422_205 + 2.0 / 3.0
    B2_422_205 = compute_b2_machacek_vaughn(C2G4, w4, s4_205)
    B2_422_205_10F = compute_b2_machacek_vaughn(C2G4, w4 + w4_10F, s4_205)
    # Cross-check exact Paper XVI dB2_4_10F entry [0, 0] = 55/3:
    _check(abs((B2_422_205_10F[0, 0] - B2_422_205[0, 0]) - 55.0 / 3.0) < 1e-12)
    _check(abs((B2_3221_10F[0, 0] - B2_3221[0, 0]) - 38.0 / 3.0) < 1e-12)
    return (B1_3221, B2_3221, B1_3221_4F, B2_3221_4F, B1_3221_10F, B2_3221_10F,
            B1_422_205, B2_422_205, B1_422_205_10F, B2_422_205_10F)


(B1_3221_14, B2_3221_14, B1_3221_4F, B2_3221_4F, B1_3221_10F, B2_3221_10F,
 B1_422_205, B2_422_205, B1_422_205_10F, B2_422_205_10F) = derive_all_gauge_betas()


def run_sm_2loop(m_t: float = M_T_CEN, m_h: float = M_H_CEN, m_w: float = M_W_CEN, alpha_s: float = ALPHA_S_CEN):
    gY = 0.35830 + 0.00011 * (m_t - 173.34) - 0.00020 * (m_w - 80.384) / 0.014
    g1 = math.sqrt(5.0 / 3.0) * gY
    g2 = 0.64779 + 0.00004 * (m_t - 173.34) + 0.00011 * (m_w - 80.384) / 0.014
    g3 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    yt = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam = 0.12604 + 0.00206 * (m_h - 125.15) - 0.00004 * (m_t - 173.34)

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
        return [dg[0], dg[1], dg[2], dyt, dlam]

    sol = solve_ivp(rhs, [math.log(m_t), math.log(1e18)], [g1, g2, g3, yt, lam],
                    method="Radau", dense_output=True, rtol=1e-11, atol=1e-13)
    _check(sol.success)
    return sol


def solve_unification_4scale(
    lgMI: float,
    M_4F: float,
    M_6F: float | None = None,
    m_t: float = M_T_CEN,
    m_h: float = M_H_CEN,
    alpha_s: float = ALPHA_S_CEN,
) -> dict:
    """Exact 2-loop pure-gauge unification across [M_I, M_4F, M_6F, M_C, M_X].
    When M_6F is None, activates full 10_F at the single threshold M_4F = M_sigma."""
    MI = 10.0 ** lgMI
    tI = math.log(MI)
    if M_6F is None:
        M_6F = M_4F
    _check(M_6F >= M_4F >= MI * (1.0 - 1e-12))
    t4F, t6F, tMax = math.log(M_4F), math.log(M_6F), math.log(1.0e19)
    sol_sm = run_sm_2loop(m_t=m_t, m_h=m_h, alpha_s=alpha_s)
    g1I, g2I, g3I, ytI, lamI = [float(x) for x in sol_sm.sol(tI)]
    min_lam_sm = float(np.min(sol_sm.sol(np.linspace(math.log(m_t), tI, 300))[4]))

    def eval_gR(gR_I: float):
        inv_gBL2 = 2.5 * (1.0 / (g1I * g1I) - 0.6 / (gR_I * gR_I))
        if inv_gBL2 <= 0.0:
            return None
        gBL_I = 1.0 / math.sqrt(inv_gBL2)
        if gBL_I >= g3I:
            return None
        g_cur = np.array([g3I, g2I, gR_I, gBL_I], dtype=np.float64)

        def ev_mc(_t, g):
            return g[0] - g[3]
        ev_mc.terminal = True
        ev_mc.direction = -1

        segs = [
            (tI, t4F, B1_3221_14, B2_3221_14),
            (t4F, t6F, B1_3221_4F, B2_3221_4F),
            (t6F, tMax, B1_3221_10F, B2_3221_10F),
        ]
        tC = None
        g4C = gLC = gRC = None
        for ta, tb, b1, B2 in segs:
            if tb <= ta + 1e-12:
                continue
            s = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1 + K2 * (g ** 3) * (B2 @ (g * g)),
                          [ta, tb], g_cur, method="Radau", events=ev_mc, rtol=1e-11, atol=1e-13)
            if not s.success:
                return None
            if len(s.t_events[0]) > 0:
                tC = float(s.t_events[0][0])
                g4C, gLC, gRC, _ = [float(x) for x in s.y_events[0][0]]
                break
            g_cur = s.y[:, -1]
        if tC is None or tC <= t6F + 1e-12:
            return None

        def ev_mx(_t, g):
            return g[0] - g[1]
        ev_mx.terminal = True
        s4 = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_422_205_10F + K2 * (g ** 3) * (B2_422_205_10F @ (g * g)),
                       [tC, tMax], [g4C, gLC, gRC], method="Radau", events=ev_mx, rtol=1e-11, atol=1e-13)
        if not s4.success or len(s4.t_events[0]) == 0:
            return None
        tX = float(s4.t_events[0][0])
        g4X, gLX, gRX = [float(x) for x in s4.y_events[0][0]]
        return (gRX - gLX, tC, tX, g4X, gBL_I, g4C, gLC, gRC)

    prev = None
    root_gR = None
    for gR in np.linspace(0.45, 0.72, 180):
        res = eval_gR(float(gR))
        if res is None:
            continue
        if prev is not None and prev[1] * res[0] <= 0.0:
            root_gR = float(brentq(lambda x: eval_gR(x)[0], prev[0], float(gR), xtol=1e-11))
            break
        prev = (float(gR), res[0])
    _check(root_gR is not None, f"Failed to unify at lgMI={lgMI}, M_4F={M_4F}, M_6F={M_6F}")
    diff, tC, tX, gX, gBL_I, g4C, gLC, gRC = eval_gR(root_gR)
    _check(abs(diff) < 1e-9)
    MC, MX = math.exp(tC), math.exp(tX)
    tau_p = calibrated_tau_p(MX, gX)
    return {
        "lgMI": lgMI, "MI": MI, "M_4F": M_4F, "M_6F": M_6F, "MC": MC, "MX": MX,
        "tI": tI, "t4F": t4F, "t6F": t6F, "tC": tC, "tX": tX,
        "gX": gX, "g3I": g3I, "g2I": g2I, "gR_I": root_gR, "gBL_I": gBL_I,
        "g4C": g4C, "gLC": gLC, "gRC": gRC,
        "ytI": ytI, "lamI": lamI, "min_lam_sm": min_lam_sm,
        "tau_p": tau_p, "tau_p_over_SK": tau_p / SUPERK_YR,
        "tau_p_over_HK": tau_p / HYPERK_1T10Y_YR,
        "sol_sm": sol_sm,
    }


# ---------------------------------------------------------------------------
# 2. Exact 205-Scalar (60-Coupling) G_422 x U(1)_B x U(1)_PQ Algebra &
#    Exact-Rational 63-Block Equivariant SOS Certifier on S^204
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
        for x in range(2):
            E = np.zeros((2, 2), dtype=np.complex128); E[a, x] = 1.0 / math.sqrt(2.0)
            Ms.append(E); Ms.append(1j * E)
    Ms = np.array(Ms)

    Sc = []
    for i in range(4):
        for j in range(i, 4):
            S = np.zeros((4, 4), dtype=np.complex128)
            if i == j:
                S[i, i] = 1.0
            else:
                S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0)
            Sc.append(S)
    Sr = []
    for a in range(2):
        for b in range(a, 2):
            S = np.zeros((2, 2), dtype=np.complex128)
            if a == b:
                S[a, a] = 1.0
            else:
                S[a, b] = S[b, a] = 1.0 / math.sqrt(2.0)
            Sr.append(S)
    D_bas = []
    for sc in Sc:
        for sr in Sr:
            B = np.einsum("ij,ab->ijab", sc, sr) / math.sqrt(2.0)
            D_bas.append(B); D_bas.append(1j * B)
    D_bas = np.array(D_bas)
    return T4, Ms, C4, D_bas


def build_g422_pq_generators_205():
    T4, Ms, C4, D_bas = build_bases()
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    T2 = [0.5 * s1, 0.5 * s2, 0.5 * s3]

    def real_mat(act_fn, bas):
        n = len(bas)
        M = np.zeros((n, n), dtype=np.float64)
        for q in range(n):
            v = act_fn(bas[q])
            for p in range(n):
                M[p, q] = 2.0 * float(np.real(np.vdot(bas[p].ravel(), v.ravel())))
        return M

    G4, GL, GR = [], [], []
    for a in range(15):
        Ta = T4[a]
        M_sig_c = np.zeros((15, 15), dtype=np.float64)
        for B in range(15):
            comm = 1j * (Ta @ C4[B] - C4[B] @ Ta)
            for A in range(15):
                val = np.trace(C4[A] @ comm)
                _check(abs(val.imag) < 1e-13)
                M_sig_c[A, B] = float(val.real)
        M_sig = np.kron(M_sig_c, np.eye(8))
        M_del = real_mat(lambda D: -1j * (np.einsum("ik,kjab->ijab", Ta.conj(), D)
                                          + np.einsum("jk,ikab->ijab", Ta.conj(), D)), D_bas)
        M205 = np.zeros((205, 205), dtype=np.float64)
        M205[8:128, 8:128] = M_sig
        M205[128:188, 128:188] = M_del
        M205[188:203, 188:203] = M_sig_c
        G4.append(M205)
    for a in range(3):
        Ta = T2[a]
        ML_p = real_mat(lambda P: 1j * (Ta @ P), Ms)
        MR_p = real_mat(lambda P: -1j * (P @ Ta), Ms)
        Tac = Ta.conj()
        MR_d = real_mat(lambda D: -1j * (np.einsum("ac,ijcb->ijab", Tac, D)
                                         + np.einsum("bc,ijac->ijab", Tac, D)), D_bas)
        ML205 = np.zeros((205, 205)); ML205[:8, :8] = ML_p; ML205[8:128, 8:128] = np.kron(np.eye(15), ML_p)
        MR205 = np.zeros((205, 205)); MR205[:8, :8] = MR_p; MR205[8:128, 8:128] = np.kron(np.eye(15), MR_p); MR205[128:188, 128:188] = MR_d
        GL.append(ML205); GR.append(MR205)
    GPQ = np.zeros((205, 205), dtype=np.float64)
    GPQ[203, 204] = -1.0; GPQ[204, 203] = 1.0
    C2_4 = -sum(M @ M for M in G4)
    c2_expected = np.diag(np.concatenate([
        np.zeros(8), np.full(120, 4.0), np.full(60, 4.5), np.full(15, 4.0), np.zeros(2)
    ]))
    _check(float(np.max(np.abs(C2_4 - c2_expected))) < 1e-13)
    return G4, GL, GR, GPQ


CANDIDATES_65 = [
    ("Phi4_1", (4, 0, 0, 0, 0)), ("Phi4_2", (4, 0, 0, 0, 0)),
    ("Del4_00", (0, 0, 4, 0, 0)), ("Del4_10", (0, 0, 4, 0, 0)), ("Del4_01", (0, 0, 4, 0, 0)), ("Del4_11", (0, 0, 4, 0, 0)),
    ("Del4_20", (0, 0, 4, 0, 0)), ("Del4_02", (0, 0, 4, 0, 0)), ("Del4_12", (0, 0, 4, 0, 0)), ("Del4_21", (0, 0, 4, 0, 0)),
    ("Phi2Del2_1", (2, 0, 2, 0, 0)), ("Phi2Del2_2", (2, 0, 2, 0, 0)),
    ("PhiSigDel2_1_re", (1, 1, 2, 0, 0)), ("PhiSigDel2_2_re", (1, 1, 2, 0, 0)),
    ("P2S2_11", (2, 2, 0, 0, 0)), ("P2S2_12", (2, 2, 0, 0, 0)), ("P2S2_21", (2, 2, 0, 0, 0)), ("P2S2_22", (2, 2, 0, 0, 0)),
    ("P2S2_holo1_re", (2, 2, 0, 0, 0)), ("P2S2_holo2_re", (2, 2, 0, 0, 0)),
    ("PS3_11_re", (1, 3, 0, 0, 0)), ("PS3_12_re", (1, 3, 0, 0, 0)), ("PS3_21_re", (1, 3, 0, 0, 0)), ("PS3_22_re", (1, 3, 0, 0, 0)),
    ("S2D2_C0R0", (0, 2, 2, 0, 0)), ("S2D2_C0R1", (0, 2, 2, 0, 0)),
    ("S2D2_C1R0", (0, 2, 2, 0, 0)), ("S2D2_C1R1", (0, 2, 2, 0, 0)),
    ("S2D2_C2R0", (0, 2, 2, 0, 0)), ("S2D2_C2R1", (0, 2, 2, 0, 0)),
    ("S2D2_C3R0", (0, 2, 2, 0, 0)), ("S2D2_C3R1", (0, 2, 2, 0, 0)),
    ("S4_T0_00", (0, 4, 0, 0, 0)), ("S4_T0_01", (0, 4, 0, 0, 0)), ("S4_T0_10", (0, 4, 0, 0, 0)), ("S4_T0_11", (0, 4, 0, 0, 0)),
    ("S4_T1_00", (0, 4, 0, 0, 0)), ("S4_T1_01", (0, 4, 0, 0, 0)), ("S4_T1_10", (0, 4, 0, 0, 0)), ("S4_T1_11", (0, 4, 0, 0, 0)),
    ("S4_T2_00", (0, 4, 0, 0, 0)), ("S4_T2_01", (0, 4, 0, 0, 0)), ("S4_T2_10", (0, 4, 0, 0, 0)), ("S4_T2_11", (0, 4, 0, 0, 0)),
    ("S4_T3_00", (0, 4, 0, 0, 0)), ("S4_T3_01", (0, 4, 0, 0, 0)), ("S4_T3_10", (0, 4, 0, 0, 0)), ("S4_T3_11", (0, 4, 0, 0, 0)),
    # 12 Exact H_15(15,1,1)_R Quartics:
    ("H4_1", (0, 0, 0, 4, 0)), ("H4_2", (0, 0, 0, 4, 0)),
    ("H2P2", (2, 0, 0, 2, 0)), ("H2PS_re", (1, 1, 0, 2, 0)),
    ("H2D2_0", (0, 0, 2, 2, 0)), ("H2D2_1", (0, 0, 2, 2, 0)), ("H2D2_2", (0, 0, 2, 2, 0)),
    ("H2S2_0", (0, 2, 0, 2, 0)), ("H2S2_1", (0, 2, 0, 2, 0)), ("H2S2_2", (0, 2, 0, 2, 0)),
    ("H2S2_3", (0, 2, 0, 2, 0)), ("H2S2_4", (0, 2, 0, 2, 0)),
    # 5 Exact PQ Singlet sigma(1,1,1)_C Quartics:
    ("Sig4", (0, 0, 0, 0, 4)),
    ("Sig2_Phi2", (2, 0, 0, 0, 2)),
    ("Sig2_Sig2", (0, 2, 0, 0, 2)),
    ("Sig2_Del2", (0, 0, 2, 0, 2)),
    ("Sig2_H2", (0, 0, 0, 2, 2)),
]


class PureNumpyHessian65:
    """Exact analytical 205x205 Hessians for all 65 candidate G_422 x U(1)_B x U(1)_PQ quartics."""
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
        self.CC_sym = self.CC_mat + np.swapaxes(self.CC_mat, 0, 1)
        self.DC_bas = np.einsum("pikab,qjkab->pqij", Dc, D)
        self.DR_bas = np.einsum("pijac,qijbc->pqab", Dc, D)
        self.DMcr_bas = np.einsum("pikac,qjkbc->pqijab", Dc, D)
        self.DMcp_bas = np.einsum("pijab,qijcd->pqabcd", Dc, D)
        self.DMrp_bas = np.einsum("pijab,qklab->pqijkl", Dc, D)
        self.DMfull_bas = np.einsum("pjlyv,qikxv->pqjlikxy", Dc, D)
        self.I15 = np.eye(15, dtype=np.complex128)
        self.Sig_bas = np.einsum("Aij,pax->Apijax", C4, Ms).reshape(120, 4, 4, 2, 2)

    @staticmethod
    def _sym(M):
        r = np.real(M)
        return r + r.T

    @staticmethod
    def _H_pair(sl1, J1, sl2, J2, H2_blocks):
        H = np.zeros((205, 205), dtype=np.float64)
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

    def eval_values_65(self, p205: np.ndarray) -> np.ndarray:
        phi, h, s_pq = p205[:188], p205[188:203], p205[203:205]
        Phi = np.tensordot(phi[:8], self.Ms, axes=([0], [0]))
        Sig_bid = np.tensordot(phi[8:128].reshape(15, 8), self.Ms, axes=([1], [0]))
        Sig = np.tensordot(self.C4, Sig_bid, axes=([0], [0]))
        Del = np.tensordot(phi[128:], self.D_bas, axes=([0], [0]))
        H = np.tensordot(h, self.C4, axes=([0], [0]))
        H2 = H @ H
        trH2 = float(np.real(np.trace(H2)))
        trH4 = float(np.real(np.trace(H2 @ H2)))
        sig2 = 0.5 * float(np.dot(s_pq, s_pq))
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
        h2d2_2 = np.einsum("ki,lj,ijab,klab->", H, H, Delc, Del)
        trHS = np.einsum("ji,ijax->ax", H, Sig)
        h2s2_4 = np.vdot(trHS, trHS)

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
            # 12 H_15 invariants:
            trH2 * trH2, trH4, trH2 * trP, 2.0 * np.einsum("ij,ji->", H2, PS_col),
            trH2 * nD, np.einsum("ij,ji->", H2, C_D), h2d2_2,
            trH2 * trS, np.einsum("ij,ji->", H2, A12_00), np.einsum("jk,jk->", H2, A_C1),
            np.einsum("ij,kl,jkax,liax->", H, H, Sd, Sig), h2s2_4,
            # 5 sigma(1,1,1)_C invariants:
            sig2 * sig2, sig2 * trP, sig2 * trS, sig2 * nD, sig2 * trH2,
        ]
        return np.array([float(np.real(x)) for x in v_c], dtype=np.float64)

    def eval_hessians_65(self, p205: np.ndarray, idx_list: list[int]) -> list[np.ndarray]:
        phi, h, s_pq = p205[:188], p205[188:203], p205[203:205]
        sP, sS, sD, sPS, sH, sQ = (
            slice(0, 8), slice(8, 128), slice(128, 188), slice(0, 128), slice(188, 203), slice(203, 205)
        )
        pP, pS, pD = phi[sP], phi[sS], phi[sD]
        Ms, Mc, C4, D, Dc = self.Ms, self.Mc, self.C4, self.D_bas, self.Dc
        I15, PL_bas, m_PS = self.I15, self.PL_bas, self.m_PS

        Phi = np.tensordot(pP, Ms, axes=([0], [0]))
        Sig_bid = np.tensordot(pS.reshape(15, 8), Ms, axes=([1], [0]))
        Sig_bid_c = Sig_bid.conj()
        Sig = np.tensordot(C4, Sig_bid, axes=([0], [0]))
        Del = np.tensordot(pD, D, axes=([0], [0]))
        H = np.tensordot(h, C4, axes=([0], [0]))
        H2 = H @ H
        trH2 = float(np.real(np.trace(H2)))
        sig2 = 0.5 * float(np.dot(s_pq, s_pq))
        Pc, Sd, Delc = Phi.conj(), np.swapaxes(Sig.conj(), 0, 1), Del.conj()

        P_R = Pc.T @ Phi; trP = float(np.real(np.trace(P_R)))
        JP_R = np.einsum("pax,ay->pxy", Mc, Phi) + np.einsum("ax,pay->pxy", Pc, Ms); JtrP = pP
        P_L = np.einsum("cu,du->cd", Pc, Phi)
        JP_L = np.einsum("pcu,du->pcd", Mc, Phi) + np.einsum("cu,pdu->pcd", Pc, Ms)
        P_LR = np.einsum("ax,by->axby", Pc, Phi)
        JP_LR = np.einsum("pax,by->paxby", Mc, Phi) + np.einsum("ax,pby->paxby", Pc, Ms)
        PP_c = np.einsum("ax,by->axby", Pc, Pc)
        JPP_c = np.einsum("pax,by->paxby", Mc, Pc) + np.einsum("ax,pby->paxby", Pc, Mc)

        nD = float(np.real(np.einsum("ijab,ijab->", Delc, Del))); JnD = pD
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

        trS = 0.5 * float(np.dot(pS, pS)); JtrS = pS
        S_LR = np.einsum("Aax,Aby->axby", Sig_bid_c, Sig_bid)
        JS_LR = (np.einsum("pax,Aby->Apaxby", Mc, Sig_bid) + np.einsum("Aax,pby->Apaxby", Sig_bid_c, Ms)).reshape(120, 2, 2, 2, 2)
        S_R = np.einsum("avau->vu", S_LR); JS_R = np.einsum("Aavau->Avu", JS_LR)
        S_L = np.einsum("dxcx->dc", S_LR); JS_L = np.einsum("Adxcx->Adc", JS_LR)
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

        PS_col = np.einsum("ax,ijax->ij", Pc, Sig)
        JPS_col = np.zeros((128, 4, 4), dtype=np.complex128)
        JPS_col[:8] = np.einsum("pax,ijax->pij", Mc, Sig)
        JPS_col[8:] = np.einsum("ax,Aij,qax->Aqij", Pc, C4, Ms).reshape(120, 4, 4)

        PS_full = np.einsum("ax,ijay->ijxy", Pc, Sig)
        JPS_full = np.zeros((128, 4, 4, 2, 2), dtype=np.complex128)
        JPS_full[:8] = np.einsum("pax,ijay->pijxy", Mc, Sig)
        JPS_full[8:] = np.einsum("ax,Aij,qay->Aqijxy", Pc, C4, Ms).reshape(120, 4, 4, 2, 2)

        PS_L = np.einsum("cx,ijax->ijca", Pc, Sig)
        JPS_L = np.zeros((128, 4, 4, 2, 2), dtype=np.complex128)
        JPS_L[:8] = np.einsum("pcx,ijax->pijca", Mc, Sig)
        JPS_L[8:] = np.einsum("cx,Aij,qax->Aqijca", Pc, C4, Ms).reshape(120, 4, 4, 2, 2)

        PS_all = np.einsum("cz,ijax->ijczax", Pc, Sig)
        JPS_all = np.zeros((128, 4, 4, 2, 2, 2, 2), dtype=np.complex128)
        JPS_all[:8] = np.einsum("pcz,ijax->pijczax", Mc, Sig)
        JPS_all[8:] = np.einsum("cz,Aij,qax->Aqijczax", Pc, C4, Ms).reshape(120, 4, 4, 2, 2, 2, 2)

        A_C1 = np.einsum("ijax,kiax->jk", Sd, Sig)
        JA_C1 = (np.einsum("Aij,pax,kiax->Apjk", C4, Mc, Sig) + np.einsum("ijax,Bki,qax->Bqjk", Sd, C4, Ms)).reshape(120, 4, 4)
        A_C1R = np.einsum("ijax,kiay->jkxy", Sd, Sig)
        JA_C1R = (np.einsum("Aij,pax,kiay->Apjkxy", C4, Mc, Sig) + np.einsum("ijax,Bki,qay->Bqjkxy", Sd, C4, Ms)).reshape(120, 4, 4, 2, 2)
        SS_R0 = np.einsum("ijax,klax->ijkl", Sd, Sig)
        JSS_R0 = (np.einsum("Aij,pax,klax->Apijkl", C4, Mc, Sig) + np.einsum("ijax,Bkl,qax->Bqijkl", Sd, C4, Ms)).reshape(120, 4, 4, 4, 4)
        SS_R1 = np.einsum("ijax,klay->ijklxy", Sd, Sig)
        JSS_R1 = (np.einsum("Aij,pax,klay->Apijklxy", C4, Mc, Sig) + np.einsum("ijax,Bkl,qay->Bqijklxy", Sd, C4, Ms)).reshape(120, 4, 4, 4, 4, 2, 2)
        J_H2 = np.einsum("Aik,kj->Aij", C4, H) + np.einsum("ik,Akj->Aij", H, C4)

        def H_H2_quad(slQ, Q, JQ, H2Q_blk, factor=1.0):
            Hm = np.zeros((205, 205), dtype=np.float64)
            Hm[sH, sH] = factor * np.real(np.einsum("ABij,ji->AB", self.CC_sym, Q))
            Mhq = factor * np.real(np.einsum("Aij,pji->Ap", J_H2, JQ))
            Hm[sH, slQ] = Mhq; Hm[slQ, sH] = Mhq.T; Hm[slQ, slQ] = factor * H2Q_blk
            return Hm

        def H_trH2_norm(slQ, pQ, q_val):
            Hm = np.zeros((205, 205), dtype=np.float64)
            Hm[sH, sH] = 2.0 * q_val * np.eye(15); Hm[slQ, slQ] = trH2 * np.eye(len(pQ))
            Mhq = 2.0 * np.outer(h, pQ); Hm[sH, slQ] = Mhq; Hm[slQ, sH] = Mhq.T
            return Hm

        def H_sig2_halfnorm(slQ, pQ, q_val):
            Hm = np.zeros((205, 205), dtype=np.float64)
            Hm[sQ, sQ] = q_val * np.eye(2); Hm[slQ, slQ] = sig2 * np.eye(len(pQ))
            Msq = np.outer(s_pq, pQ); Hm[sQ, slQ] = Msq; Hm[slQ, sQ] = Msq.T
            return Hm

        out = []
        for idx in idx_list:
            if idx == 0:
                H0 = np.zeros((205, 205)); H0[sP, sP] = 2.0 * trP * np.eye(8) + 2.0 * np.outer(JtrP, JtrP); out.append(H0)
            elif idx == 1:
                out.append(self._H_pair(sP, JP_R, sP, np.swapaxes(JP_R, 1, 2), [(sP, sP, 2.0 * self._sym(np.einsum("pqxy,yx->pq", self.PR_bas, P_R)))]))
            elif idx == 2:
                H0 = np.zeros((205, 205)); H0[sD, sD] = 2.0 * nD * np.eye(60) + 2.0 * np.outer(JnD, JnD); out.append(H0)
            elif idx in (3, 8):
                out.append(self._H_pair(sD, JC_D, sD, np.swapaxes(JC_D, 1, 2), [(sD, sD, 2.0 * self._sym(np.einsum("pqij,ji->pq", self.DC_bas, C_D)))]))
            elif idx in (4, 9):
                out.append(self._H_pair(sD, JR_D, sD, np.swapaxes(JR_D, 1, 2), [(sD, sD, 2.0 * self._sym(np.einsum("pqab,ba->pq", self.DR_bas, R_D)))]))
            elif idx == 5:
                out.append(self._H_pair(sD, JM_cr, sD, np.transpose(JM_cr, (0, 2, 1, 4, 3)), [(sD, sD, 2.0 * self._sym(np.einsum("pqijab,jiba->pq", self.DMcr_bas, M_cr)))]))
            elif idx == 6:
                out.append(self._H_pair(sD, JM_rp, sD, np.transpose(JM_rp, (0, 3, 4, 1, 2)), [(sD, sD, 2.0 * self._sym(np.einsum("pqijkl,klij->pq", self.DMrp_bas, M_rp)))]))
            elif idx == 7:
                out.append(self._H_pair(sD, JM_cp, sD, np.transpose(JM_cp, (0, 3, 4, 1, 2)), [(sD, sD, 2.0 * self._sym(np.einsum("pqabcd,cdab->pq", self.DMcp_bas, M_cp)))]))
            elif idx == 10:
                out.append(self._H_pair(sP, JtrP[:, None], sD, JnD[:, None], [(sP, sP, nD * np.eye(8)), (sD, sD, trP * np.eye(60))]))
            elif idx == 11:
                out.append(self._H_pair(sP, JP_R, sD, np.swapaxes(JR_D, 1, 2), [
                    (sP, sP, self._sym(np.einsum("pqab,ba->pq", self.PR_bas, R_D))),
                    (sD, sD, self._sym(np.einsum("pqab,ba->pq", self.DR_bas, P_R))),
                ]))
            elif idx == 12:
                H_PS_1 = 2.0 * np.real(np.einsum("pq,A->pAq", m_PS, np.einsum("Aij,ji->A", C4, C_D)).reshape(8, 120))
                out.append(self._H_pair(sPS, 2.0 * JPS_col, sD, np.swapaxes(JC_D, 1, 2), [
                    (sP, sS, H_PS_1), (sS, sP, H_PS_1.T),
                    (sD, sD, 2.0 * self._sym(np.einsum("pqji,ij->pq", self.DC_bas, PS_col))),
                ]))
            elif idx == 13:
                H_PS_2 = 2.0 * np.real(np.einsum("pax,qay,Axy->pAq", Mc, Ms, np.einsum("Aij,jiyx->Axy", C4, M_cr)).reshape(8, 120))
                out.append(self._H_pair(sPS, 2.0 * JPS_full, sD, np.transpose(JM_cr, (0, 2, 1, 4, 3)), [
                    (sP, sS, H_PS_2), (sS, sP, H_PS_2.T),
                    (sD, sD, 2.0 * self._sym(np.einsum("pqjiyx,ijxy->pq", self.DMcr_bas, PS_full))),
                ]))
            elif idx == 14:
                out.append(self._H_pair(sP, JtrP[:, None], sS, JtrS[:, None], [(sP, sP, trS * np.eye(8)), (sS, sS, trP * np.eye(120))]))
            elif idx == 15:
                out.append(self._H_pair(sP, JP_R, sS, np.swapaxes(JS_R, 1, 2), [
                    (sP, sP, self._sym(np.einsum("pquv,vu->pq", self.PR_bas, S_R))),
                    (sS, sS, self._kron_S(I15, np.einsum("pqvu,uv->pq", self.PR_bas, P_R))),
                ]))
            elif idx == 16:
                out.append(self._H_pair(sP, JP_L, sS, np.swapaxes(JS_L, 1, 2), [
                    (sP, sP, self._sym(np.einsum("pqcd,dc->pq", PL_bas, S_L))),
                    (sS, sS, self._kron_S(I15, np.einsum("pqdc,cd->pq", PL_bas, P_L))),
                ]))
            elif idx == 17:
                out.append(self._H_pair(sP, JP_LR, sS, np.transpose(JS_LR, (0, 3, 4, 1, 2)), [
                    (sP, sP, self._sym(np.einsum("pqcudv,dvcu->pq", self.MM_cu, S_LR))),
                    (sS, sS, self._kron_S(I15, np.einsum("pqdvcu,cudv->pq", self.MM_cu, P_LR))),
                ]))
            elif idx == 18:
                out.append(self._H_pair(sP, 2.0 * JPP_c, sS, JT_SS, [
                    (sP, sP, 2.0 * self._sym(np.einsum("pqaxby,axby->pq", self.MM_cc, T_SS))),
                    (sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,axby->pq", self.MM_uu, PP_c))),
                ]))
            elif idx == 19:
                out.append(self._H_pair(sP, 2.0 * np.transpose(JPP_c, (0, 1, 4, 3, 2)), sS, JT_SS, [
                    (sP, sP, 2.0 * self._sym(np.einsum("pqaybx,axby->pq", self.MM_cc, T_SS))),
                    (sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,aybx->pq", self.MM_uu, PP_c))),
                ]))
            elif idx == 20:
                H_PS_31 = 2.0 * np.real(np.einsum("pq,A->pAq", m_PS, np.einsum("Aij,ji->A", C4, A12_00)).reshape(8, 120))
                H_SS_31 = 2.0 * self._kron_S(np.einsum("ABji,ij->AB", self.CC_mat, PS_col), np.einsum("pqczcz->pq", self.MM_cu))
                out.append(self._H_pair(sPS, 2.0 * JPS_col, sS, np.swapaxes(JA12_00, 1, 2), [(sP, sS, H_PS_31), (sS, sP, H_PS_31.T), (sS, sS, H_SS_31)]))
            elif idx == 21:
                H_PS_32 = 2.0 * np.real(np.einsum("paz,qax,Azx->pAq", Mc, Ms, np.einsum("Aij,jixz->Azx", C4, A12_R)).reshape(8, 120))
                H_SS_32 = 2.0 * self._sym(np.einsum("ABji,pqcxcz,ijzx->ApBq", self.CC_mat, self.MM_cu, PS_full).reshape(120, 120))
                out.append(self._H_pair(sPS, 2.0 * JPS_full, sS, np.transpose(JA12_R, (0, 2, 1, 4, 3)), [(sP, sS, H_PS_32), (sS, sP, H_PS_32.T), (sS, sS, H_SS_32)]))
            elif idx == 22:
                H_PS_33 = 2.0 * np.real(np.einsum("pcx,qax,Aca->pAq", Mc, Ms, np.einsum("Aij,jiac->Aca", C4, A12_L)).reshape(8, 120))
                H_SS_33 = 2.0 * self._sym(np.einsum("ABji,pqazcz,ijca->ApBq", self.CC_mat, self.MM_cu, PS_L).reshape(120, 120))
                out.append(self._H_pair(sPS, 2.0 * JPS_L, sS, np.transpose(JA12_L, (0, 2, 1, 4, 3)), [(sP, sS, H_PS_33), (sS, sP, H_PS_33.T), (sS, sS, H_SS_33)]))
            elif idx == 23:
                H_PS_34 = 2.0 * np.real(np.einsum("pcz,qax,Aczax->pAq", Mc, Ms, np.einsum("Aij,jiaxcz->Aczax", C4, A12)).reshape(8, 120))
                H_SS_34 = 2.0 * self._sym(np.einsum("ABji,pqaxcz,ijczax->ApBq", self.CC_mat, self.MM_cu, PS_all).reshape(120, 120))
                out.append(self._H_pair(sPS, 2.0 * JPS_all, sS, np.transpose(JA12, (0, 2, 1, 5, 6, 3, 4)), [(sP, sS, H_PS_34), (sS, sP, H_PS_34.T), (sS, sS, H_SS_34)]))
            elif idx == 24:
                out.append(self._H_pair(sS, JtrS[:, None], sD, JnD[:, None], [(sS, sS, nD * np.eye(120)), (sD, sD, trS * np.eye(60))]))
            elif idx == 25:
                out.append(self._H_pair(sS, JS_R, sD, np.swapaxes(JR_D, 1, 2), [
                    (sS, sS, self._kron_S(I15, np.einsum("pqxy,yx->pq", self.PR_bas, R_D))),
                    (sD, sD, self._sym(np.einsum("pqyx,xy->pq", self.DR_bas, S_R))),
                ]))
            elif idx == 26:
                out.append(self._H_pair(sS, JA_C1, sD, JC_D, [
                    (sS, sS, self._kron_S(np.einsum("BAkj,jk->AB", self.CC_mat, C_D), m_PS)),
                    (sD, sD, self._sym(np.einsum("pqjk,jk->pq", self.DC_bas, A_C1))),
                ]))
            elif idx == 27:
                out.append(self._H_pair(sS, JA_C1R, sD, np.transpose(JM_cr, (0, 1, 2, 4, 3)), [
                    (sS, sS, self._sym(np.einsum("BAkj,pqxy,jkyx->ApBq", self.CC_mat, self.PR_bas, M_cr).reshape(120, 120))),
                    (sD, sD, self._sym(np.einsum("pqjkyx,jkxy->pq", self.DMcr_bas, A_C1R))),
                ]))
            elif idx == 28:
                out.append(self._H_pair(sS, JA12_00, sD, np.swapaxes(JC_D, 1, 2), [
                    (sS, sS, self._kron_S(np.einsum("ABij,ji->AB", self.CC_mat, C_D), m_PS)),
                    (sD, sD, self._sym(np.einsum("pqji,ij->pq", self.DC_bas, A12_00))),
                ]))
            elif idx == 29:
                out.append(self._H_pair(sS, JA12_R, sD, np.transpose(JM_cr, (0, 2, 1, 4, 3)), [
                    (sS, sS, self._sym(np.einsum("ABij,pqxy,jiyx->ApBq", self.CC_mat, self.PR_bas, M_cr).reshape(120, 120))),
                    (sD, sD, self._sym(np.einsum("pqjiyx,ijxy->pq", self.DMcr_bas, A12_R))),
                ]))
            elif idx == 30:
                out.append(self._H_pair(sS, JSS_R0, sD, np.transpose(JM_rp, (0, 3, 1, 4, 2)), [
                    (sS, sS, self._kron_S(np.einsum("ABijkl,jlik->AB", self.CC_4, M_rp), m_PS)),
                    (sD, sD, self._sym(np.einsum("pqjlik,ijkl->pq", self.DMrp_bas, SS_R0))),
                ]))
            elif idx == 31:
                out.append(self._H_pair(sS, JSS_R1, sD, np.transpose(JM_full_D, (0, 3, 1, 4, 2, 5, 6)), [
                    (sS, sS, self._sym(np.einsum("ABijkl,pqxy,jlikxy->ApBq", self.CC_4, self.PR_bas, M_full_D).reshape(120, 120))),
                    (sD, sD, self._sym(np.einsum("pqjlikxy,ijklxy->pq", self.DMfull_bas, SS_R1))),
                ]))
            elif idx == 32:
                H0 = np.zeros((205, 205)); H0[sS, sS] = 2.0 * trS * np.eye(120) + 2.0 * np.outer(JtrS, JtrS); out.append(H0)
            elif idx == 33:
                out.append(self._H_pair(sS, JS_R, sS, np.swapaxes(JS_R, 1, 2), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqxy,yx->pq", self.PR_bas, S_R)))]))
            elif idx == 34:
                out.append(self._H_pair(sS, JS_L, sS, np.swapaxes(JS_L, 1, 2), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqab,ba->pq", PL_bas, S_L)))]))
            elif idx == 35:
                out.append(self._H_pair(sS, JS_LR, sS, np.transpose(JS_LR, (0, 3, 4, 1, 2)), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,byax->pq", self.MM_cu, S_LR)))]))
            elif idx == 36:
                out.append(self._H_pair(sS, JT_SdSd, sS, JT_SS, [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqaxby,axby->pq", self.MM_uu, T_SdSd)))]))
            elif idx == 37:
                out.append(self._H_pair(sS, JT_SdSd, sS, np.transpose(JT_SS, (0, 1, 4, 3, 2)), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqaybx,axby->pq", self.MM_uu, T_SdSd)))]))
            elif idx == 38:
                out.append(self._H_pair(sS, JT_SdSd, sS, np.transpose(JT_SS, (0, 3, 2, 1, 4)), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqbxay,axby->pq", self.MM_uu, T_SdSd)))]))
            elif idx == 39:
                out.append(self._H_pair(sS, JT_SdSd, sS, np.transpose(JT_SS, (0, 3, 4, 1, 2)), [(sS, sS, 2.0 * self._kron_S(I15, np.einsum("pqbyax,axby->pq", self.MM_uu, T_SdSd)))]))
            elif idx == 40:
                out.append(self._H_pair(sS, JA12_00, sS, np.swapaxes(JA12_00, 1, 2), [(sS, sS, 2.0 * self._kron_S(np.einsum("ABij,ji->AB", self.CC_mat, A12_00), m_PS))]))
            elif idx == 41:
                out.append(self._H_pair(sS, JA12_R, sS, np.transpose(JA12_R, (0, 2, 1, 4, 3)), [(sS, sS, 2.0 * self._sym(np.einsum("ABij,pqxy,jiyx->ApBq", self.CC_mat, self.PR_bas, A12_R).reshape(120, 120)))]))
            elif idx == 42:
                out.append(self._H_pair(sS, JA12_L, sS, np.transpose(JA12_L, (0, 2, 1, 4, 3)), [(sS, sS, 2.0 * self._sym(np.einsum("ABij,pqab,jiba->ApBq", self.CC_mat, PL_bas, A12_L).reshape(120, 120)))]))
            elif idx == 43:
                out.append(self._H_pair(sS, JA12, sS, np.transpose(JA12, (0, 2, 1, 5, 6, 3, 4)), [(sS, sS, 2.0 * self._sym(np.einsum("ABij,pqaxby,jibyax->ApBq", self.CC_mat, self.MM_cu, A12).reshape(120, 120)))]))
            elif idx == 44:
                out.append(self._H_pair(sS, np.transpose(JB_SdSd, (0, 1, 2, 5, 6, 3, 4)), sS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                                        [(sS, sS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijbyax->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]))
            elif idx == 45:
                out.append(self._H_pair(sS, np.transpose(JB_SdSd, (0, 1, 2, 5, 4, 3, 6)), sS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                                        [(sS, sS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijbxay->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]))
            elif idx == 46:
                out.append(self._H_pair(sS, np.transpose(JB_SdSd, (0, 1, 2, 3, 6, 5, 4)), sS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                                        [(sS, sS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijaybx->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]))
            elif idx == 47:
                out.append(self._H_pair(sS, JB_SdSd, sS, np.transpose(JB_SS, (0, 2, 1, 3, 4, 5, 6)),
                                        [(sS, sS, 2.0 * self._sym(np.einsum("ABji,pqaxby,ijaxby->ApBq", self.CC_mat, self.MM_uu, B_SdSd).reshape(120, 120)))]))
            elif idx == 48:
                H0 = np.zeros((205, 205)); H0[sH, sH] = 4.0 * trH2 * np.eye(15) + 8.0 * np.outer(h, h); out.append(H0)
            elif idx == 49:
                H0 = np.zeros((205, 205))
                t1 = np.einsum("ABij,ji->AB", self.CC_sym, H2)
                t2 = np.einsum("Aij,jk,Bkl,li->AB", C4, H, C4, H)
                H0[sH, sH] = 4.0 * np.real(t1 + t2); out.append(H0)
            elif idx == 50:
                out.append(H_trH2_norm(sP, pP, trP))
            elif idx == 51:
                H0 = np.zeros((205, 205))
                H0[sH, sH] = 2.0 * np.real(np.einsum("ABij,ji->AB", self.CC_sym, PS_col))
                Mhp = 2.0 * np.real(np.einsum("Aij,pji->Ap", J_H2, JPS_col[:8]))
                Mhs = 2.0 * np.real(np.einsum("Aij,qji->Aq", J_H2, JPS_col[8:]))
                Mps = 2.0 * np.real(np.einsum("pq,Aij,ji->pAq", m_PS, C4, H2).reshape(8, 120))
                H0[sH, sP] = Mhp; H0[sP, sH] = Mhp.T; H0[sH, sS] = Mhs; H0[sS, sH] = Mhs.T
                H0[sP, sS] = Mps; H0[sS, sP] = Mps.T; out.append(H0)
            elif idx == 52:
                out.append(H_trH2_norm(sD, pD, nD))
            elif idx == 53:
                out.append(H_H2_quad(sD, C_D, JC_D, self._sym(np.einsum("pqij,ji->pq", self.DC_bas, H2))))
            elif idx == 54:
                U = np.einsum("ik,ijab->kjab", H, Del); V = np.einsum("klab,lj->kjab", Del, H)
                dU_h = np.einsum("Aik,ijab->Akjab", C4, Del).reshape(15, -1)
                dV_h = np.einsum("klab,Alj->Akjab", Del, C4).reshape(15, -1)
                dU_d = np.einsum("ik,pijab->pkjab", H, D).reshape(60, -1)
                dV_d = np.einsum("pklab,lj->pkjab", D, H).reshape(60, -1)
                H0 = np.zeros((205, 205))
                Mhh = np.real(dU_h.conj() @ dV_h.T); H0[sH, sH] = Mhh + Mhh.T
                Mdd = np.real(dU_d.conj() @ dV_d.T); H0[sD, sD] = Mdd + Mdd.T
                c1 = np.real(dU_h.conj() @ dV_d.T + dV_h.conj() @ dU_d.T)
                c2 = np.real(np.einsum("Aik,pijab,kjab->Ap", C4.conj(), Dc, V)
                             + np.einsum("kjab,pklab,Alj->Ap", U.conj(), D, C4))
                H0[sH, sD] = c1 + c2; H0[sD, sH] = (c1 + c2).T; out.append(H0)
            elif idx == 55:
                out.append(H_trH2_norm(sS, pS, trS))
            elif idx == 56:
                out.append(H_H2_quad(sS, A12_00, JA12_00, self._kron_S(np.einsum("ABij,ji->AB", self.CC_mat, H2), m_PS)))
            elif idx == 57:
                out.append(H_H2_quad(sS, A_C1.T, np.swapaxes(JA_C1, 1, 2), self._kron_S(np.einsum("BAkj,jk->AB", self.CC_mat, H2), m_PS)))
            elif idx == 58:
                U = np.einsum("kjax,ji->kiax", Sig, H); V = np.einsum("kl,liax->kiax", H, Sig)
                dU_h = np.einsum("kjax,Aji->Akiax", Sig, C4).reshape(15, -1)
                dV_h = np.einsum("Akl,liax->Akiax", C4, Sig).reshape(15, -1)
                dU_s = np.einsum("pkjax,ji->pkiax", self.Sig_bas, H).reshape(120, -1)
                dV_s = np.einsum("kl,pliax->pkiax", H, self.Sig_bas).reshape(120, -1)
                H0 = np.zeros((205, 205))
                Mhh = np.real(dU_h.conj() @ dV_h.T); H0[sH, sH] = Mhh + Mhh.T
                Mss = np.real(dU_s.conj() @ dV_s.T); H0[sS, sS] = Mss + Mss.T
                c1 = np.real(dU_h.conj() @ dV_s.T + dV_h.conj() @ dU_s.T)
                c2 = np.real(np.einsum("pkjax,Aji,kiax->Ap", self.Sig_bas.conj(), C4.conj(), V)
                             + np.einsum("kiax,Akl,pliax->Ap", U.conj(), C4, self.Sig_bas))
                H0[sH, sS] = c1 + c2; H0[sS, sH] = (c1 + c2).T; out.append(H0)
            elif idx == 59:
                Z = np.einsum("ji,ijax->ax", H, Sig)
                Jh = np.einsum("Aji,ijax->Aax", C4, Sig).reshape(15, 4)
                Js = np.einsum("ji,pijax->pax", H, self.Sig_bas).reshape(120, 4)
                H0 = np.zeros((205, 205))
                H0[sH, sH] = 2.0 * np.real(Jh.conj() @ Jh.T)
                H0[sS, sS] = 2.0 * np.real(Js.conj() @ Js.T)
                c1 = 2.0 * np.real(Jh.conj() @ Js.T)
                c2 = 2.0 * np.real(np.einsum("ax,Aji,pijax->Ap", Z.conj(), C4, self.Sig_bas))
                H0[sH, sS] = c1 + c2; H0[sS, sH] = (c1 + c2).T; out.append(H0)
            # --- 60..64: 5 Exact Analytical PQ Singlet sigma Hessians ---
            elif idx == 60:  # |sigma|^4 = (0.5 ||s||^2)^2
                H0 = np.zeros((205, 205)); H0[sQ, sQ] = 2.0 * sig2 * np.eye(2) + 2.0 * np.outer(s_pq, s_pq); out.append(H0)
            elif idx == 61:  # |sigma|^2 * trP
                out.append(H_sig2_halfnorm(sP, pP, trP))
            elif idx == 62:  # |sigma|^2 * trS
                out.append(H_sig2_halfnorm(sS, pS, trS))
            elif idx == 63:  # |sigma|^2 * nD
                out.append(H_sig2_halfnorm(sD, pD, nD))
            elif idx == 64:  # |sigma|^2 * trH2 = (0.5 ||s||^2) * ||h||^2
                H0 = np.zeros((205, 205))
                H0[sQ, sQ] = trH2 * np.eye(2)
                H0[sH, sH] = 2.0 * sig2 * np.eye(15)
                Msh = 2.0 * np.outer(s_pq, h)
                H0[sQ, sH] = Msh; H0[sH, sQ] = Msh.T; out.append(H0)
            else:
                raise ValueError(f"Unknown idx {idx}")
        return out


class Exact205Algebra:
    """Exact 205-real-scalar 60-coupling G_422 x U(1)_B x U(1)_PQ quartic algebra."""
    def __init__(self):
        self.hess_eng = PureNumpyHessian65()
        self.G4, self.GL, self.GR, self.GPQ = build_g422_pq_generators_205()
        names_65 = [x[0] for x in CANDIDATES_65]
        degs_65 = np.array([x[1] for x in CANDIDATES_65], dtype=np.int64)
        rng = np.random.default_rng(20261803)

        # Verify ALL 65 analytical 205x205 Hessians against degree-4 Richardson FD:
        p_chk = rng.normal(size=205) * 0.30
        H_all_an = self.hess_eng.eval_hessians_65(p_chk, list(range(65)))
        h_fd = 1e-2
        max_fd_err = 0.0
        for idx in range(65):
            H_an = H_all_an[idx]
            u_d = rng.normal(size=205); u_d /= np.linalg.norm(u_d)
            v_d = rng.normal(size=205); v_d /= np.linalg.norm(v_d)
            an_val = float(u_d @ H_an @ v_d)
            def _g(s):
                return (
                    self.hess_eng.eval_values_65(p_chk + s * u_d + s * v_d)[idx]
                    - self.hess_eng.eval_values_65(p_chk + s * u_d - s * v_d)[idx]
                    - self.hess_eng.eval_values_65(p_chk - s * u_d + s * v_d)[idx]
                    + self.hess_eng.eval_values_65(p_chk - s * u_d - s * v_d)[idx]
                ) / (4.0 * s * s)
            fd_val = (4.0 * _g(h_fd) - _g(2.0 * h_fd)) / 3.0
            max_fd_err = max(max_fd_err, abs(an_val - fd_val) / (abs(an_val) + 1.0))
        self.hess65_fd_err = max_fd_err
        _check(max_fd_err < 1e-10, f"65-inv analytical Hessian FD err: {max_fd_err}")

        n_pts = 85
        self.phis = rng.normal(size=(n_pts, 205)) * 0.35
        M_all = np.array([self.hess_eng.eval_values_65(p) for p in self.phis])

        R_rand = sum(rng.normal() * M for M in self.G4 + self.GL + self.GR + [self.GPQ])
        v0 = M_all[0]
        v1 = self.hess_eng.eval_values_65(expm(0.15 * R_rand) @ self.phis[0])
        self.gauge_inv_err = float(np.max(np.abs(v1 - v0) / (np.abs(v0) + 1.0)))
        _check(self.gauge_inv_err < 1e-13)

        # Keep exact 43 from 0..47 + 12 H_15 (48..59) + 5 sigma (60..64) = 60 independent invariants:
        M48 = M_all[:, :48]
        kept = [0, 1]
        rem = [i for i in range(48) if i not in kept]
        Q0, _ = np.linalg.qr(M48[:, kept])
        M_rem = M48[:, rem] - Q0 @ (Q0.T @ M48[:, rem])
        _, _, piv = qr(M_rem, pivoting=True)
        kept += [rem[p] for p in piv[:41]]
        kept += list(range(48, 65))
        self.kept_idx = kept
        self.K = 60
        self.names = [names_65[i] for i in kept]
        self.degs = degs_65[kept]
        self.A_f = M_all[:, kept]
        _, sv60, _ = np.linalg.svd(self.A_f, full_matrices=False)
        _check(int(np.sum(sv60 > 1e-10 * sv60[0])) == 60)
        self.A_pinv = np.linalg.pinv(self.A_f)

        # Exact 60x60x60 scalar-loop tensor S_60:
        K = 60
        T_mat = np.zeros((n_pts, K * (K + 1) // 2), dtype=np.float64)
        for n in range(n_pts):
            Hs = self.hess_eng.eval_hessians_65(self.phis[n], kept)
            H_flat = np.array([H.ravel() for H in Hs], dtype=np.float64)
            G_tr = 0.5 * (H_flat @ H_flat.T)
            col = 0
            for i in range(K):
                T_mat[n, col] = G_tr[i, i]; col += 1
                for j in range(i + 1, K):
                    T_mat[n, col] = 2.0 * G_tr[i, j]; col += 1
        S_cols = self.A_pinv @ T_mat
        self.S_closure = float(np.max(np.abs(self.A_f @ S_cols - T_mat)) / np.max(np.abs(T_mat)))
        _check(self.S_closure < 1e-11, f"S_60 closure failed: {self.S_closure}")

        self.S = np.zeros((K, K, K), dtype=np.float64)
        col = 0
        for i in range(K):
            self.S[:, i, i] = S_cols[:, col]; col += 1
            for j in range(i + 1, K):
                self.S[:, i, j] = 0.5 * S_cols[:, col]
                self.S[:, j, i] = 0.5 * S_cols[:, col]
                col += 1
        nz = np.abs(self.S) > 1e-7
        self.S16_int_err = float(np.max(np.abs(16.0 * self.S[nz] - np.round(16.0 * self.S[nz]))))
        _check(self.S16_int_err < 1e-7)

        # Exact 60x6 gauge-box matrix G_60:
        gv = np.zeros((n_pts, 6), dtype=np.float64)
        for n, p in enumerate(self.phis):
            v4 = np.array([T @ p for T in self.G4])
            vL = np.array([T @ p for T in self.GL])
            vR = np.array([T @ p for T in self.GR])
            M44 = v4 @ v4.T; MLL = vL @ vL.T; MRR = vR @ vR.T
            M4L = v4 @ vL.T; M4R = v4 @ vR.T; MLR = vL @ vR.T
            gv[n] = [1.5 * np.sum(M44 * M44), 1.5 * np.sum(MLL * MLL), 1.5 * np.sum(MRR * MRR),
                     3.0 * np.sum(M4L * M4L), 3.0 * np.sum(M4R * M4R), 3.0 * np.sum(MLR * MLR)]
        self.G = self.A_pinv @ gv
        self.G_closure = float(np.max(np.abs(self.A_f @ self.G - gv)) / np.max(np.abs(gv)))
        _check(self.G_closure < 1e-13)
        nzg = np.abs(self.G) > 1e-7
        self.G8_int_err = float(np.max(np.abs(8.0 * self.G[nzg] - np.round(8.0 * self.G[nzg]))))
        _check(self.G8_int_err < 1e-8)

        # Direct 205x205 Coleman-Weinberg check:
        p_test = rng.normal(size=205) * 0.30
        c_test = rng.normal(size=60) * 0.05
        Hs_t = self.hess_eng.eval_hessians_65(p_test, kept)
        H_tot = sum(c_test[k] * Hs_t[k] for k in range(60))
        cw_dir = 0.5 * float(np.sum(H_tot * H_tot))
        v_test = self.hess_eng.eval_values_65(p_test)[kept]
        cw_rge = float(v_test @ np.einsum("kij,i,j->k", self.S, c_test, c_test))
        self.cw_205_err = abs(cw_dir - cw_rge) / abs(cw_dir)
        _check(self.cw_205_err < 1e-12)

        self._build_fermion_and_sos_ops()

    def _build_fermion_and_sos_ops(self):
        _, Ms, C4, D_bas = build_bases()
        self.M_P_y = np.zeros((8, 48, 48), dtype=np.complex128)
        self.M_S_y = np.zeros((120, 48, 48), dtype=np.complex128)
        self.M_D_y = np.zeros((60, 48, 48), dtype=np.complex128)
        g3 = 2
        for p in range(8):
            P = Ms[p]
            for c in range(4):
                for a in range(2):
                    for x in range(2):
                        iL = g3 * 8 + c * 2 + a; iR = 24 + g3 * 8 + c * 2 + x
                        self.M_P_y[p, iL, iR] = P[a, x]; self.M_P_y[p, iR, iL] = P[a, x]
        for A in range(15):
            CA = C4[A]
            for p in range(8):
                P = Ms[p]; idx = A * 8 + p
                for i in range(4):
                    for j in range(4):
                        if CA[i, j] == 0:
                            continue
                        for a in range(2):
                            for x in range(2):
                                iL = g3 * 8 + i * 2 + a; iR = 24 + g3 * 8 + j * 2 + x
                                val = CA[i, j] * P[a, x]
                                self.M_S_y[idx, iL, iR] = val; self.M_S_y[idx, iR, iL] = val
        for p in range(60):
            Dp = D_bas[p]
            for i in range(4):
                for j in range(4):
                    for a in range(2):
                        for b in range(2):
                            if Dp[i, j, a, b] == 0:
                                continue
                            iR1 = 24 + g3 * 8 + i * 2 + a; iR2 = 24 + g3 * 8 + j * 2 + b
                            self.M_D_y[p, iR1, iR2] = Dp[i, j, a, b]

        self.MONS_9 = [(4, 0, 0), (0, 4, 0), (0, 0, 4), (2, 2, 0), (3, 1, 0), (1, 3, 0), (2, 0, 2), (0, 2, 2), (1, 1, 2)]
        rng_m = np.random.default_rng(1899)
        pts_y = rng_m.uniform(0.3, 1.5, size=(12, 3))
        V_mon = np.array([[y1 ** a * s1 ** b * fr ** c for (a, b, c) in self.MONS_9] for (y1, s1, fr) in pts_y])
        C_pts = np.zeros((12, 60), dtype=np.float64)
        for m_i, (y1, s1, fr) in enumerate(pts_y):
            vals = np.zeros(len(self.phis), dtype=np.float64)
            for n, p205 in enumerate(self.phis):
                M = (y1 * np.tensordot(p205[:8], self.M_P_y, axes=([0], [0]))
                     + s1 * np.tensordot(p205[8:128], self.M_S_y, axes=([0], [0]))
                     + fr * np.tensordot(p205[128:188], self.M_D_y, axes=([0], [0])))
                MM = M.conj().T @ M
                vals[n] = -float(np.real(np.sum(MM * MM.T)))
            c_fit = self.A_pinv @ vals
            _check(float(np.max(np.abs(self.A_f @ c_fit - vals)) / np.max(np.abs(vals))) < 1e-12)
            C_pts[m_i] = c_fit
        self.C_F60_mon = (np.linalg.pinv(V_mon) @ C_pts).T  # (60, 9)
        self.f60_mon_err = float(np.max(np.abs(V_mon @ self.C_F60_mon.T - C_pts)) / np.max(np.abs(C_pts)))
        _check(self.f60_mon_err < 1e-12)

        # Exact 3-generation 48-Weyl (U(1)_B-averaged CP-even) 60-coupling fermion-box templates:
        eps2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
        M_P1 = np.zeros((8, 8, 8), dtype=np.complex128)
        M_Pt1 = np.zeros((8, 8, 8), dtype=np.complex128)
        M_S1 = np.zeros((120, 8, 8), dtype=np.complex128)
        M_St1 = np.zeros((120, 8, 8), dtype=np.complex128)
        M_D1 = np.zeros((60, 8, 8), dtype=np.complex128)
        for p in range(8):
            P = Ms[p]; Pt = eps2 @ P.conj() @ eps2.T
            for c in range(4):
                M_P1[p, c * 2:c * 2 + 2, c * 2:c * 2 + 2] = P
                M_Pt1[p, c * 2:c * 2 + 2, c * 2:c * 2 + 2] = Pt
        for A in range(15):
            CA = C4[A]
            for p in range(8):
                P = Ms[p]; Pt = eps2 @ P.conj() @ eps2.T; idx = A * 8 + p
                M_S1[idx] = np.kron(CA, P)
                M_St1[idx] = np.kron(CA, Pt)
        for p in range(60):
            M_D1[p] = D_bas[p].transpose(0, 2, 1, 3).reshape(8, 8)
        self._Phis8 = np.tensordot(self.phis[:, :8], M_P1, axes=([1], [0]))
        self._Phits8 = np.tensordot(self.phis[:, :8], M_Pt1, axes=([1], [0]))
        self._Sigs8 = np.tensordot(self.phis[:, 8:128], M_S1, axes=([1], [0]))
        self._Sigts8 = np.tensordot(self.phis[:, 8:128], M_St1, axes=([1], [0]))
        self._Dels8 = np.tensordot(self.phis[:, 128:188], M_D1, axes=([1], [0]))

        # Verify exact 3-generation 48-Weyl (U(1)_B + CP-even projected) fermion-box closure in 60-coupling algebra:
        rng_f3 = np.random.default_rng(189903)
        rc3 = lambda: (rng_f3.normal(size=(3, 3)) + 1j * rng_f3.normal(size=(3, 3))) * 0.35
        f0_3 = rc3()
        _, self.f60_3gen_err = self.fermion_box_60_3gen(rc3(), rc3(), rc3(), rc3(), 0.5 * (f0_3 + f0_3.T))
        _check(self.f60_3gen_err < 1e-12, f"3-gen 60-coupling fermion-box closure err: {self.f60_3gen_err}")

        # Exact G_422-invariant manifestly positive-semidefinite UV SOS operators:
        #   1) O_det^(35, 1_R) = (1/4) ||(Delta_R Delta_R)_{(35bar, 1_R)}||^2 >= 0  (SINGLE irreducible G_422 rep!)
        #   2) O_BD_perp = ||Phi eps Delta_R||_F^2 + ||Sigma eps Delta_R||_F^2 >= 0
        #   3) O_diff(k=1) = (t_B - n_Delta)^2 >= 0  (EXACT INTEGER kappa_diff = 1!)
        eps2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
        vals_h1R = np.zeros(len(self.phis)); vals_BDp = np.zeros(len(self.phis)); vals_diff = np.zeros(len(self.phis))
        for n, p205 in enumerate(self.phis):
            Phi = np.tensordot(p205[:8], self.hess_eng.Ms, axes=([0], [0]))
            Sig = np.tensordot(p205[8:128].reshape(15, 8), self.hess_eng.Ms, axes=([1], [0]))
            Del = np.tensordot(p205[128:188], self.hess_eng.D_bas, axes=([0], [0]))
            S1R = np.einsum("ac,bd,ijab,klcd->ijkl", eps2, eps2, Del, Del)
            # Exact orthogonal projector onto totally symmetric 4-index SU(4)_C irrep 35bar:
            # S1R is symmetric in (0,1) and (2,3); summing identity + swap(1,2) + swap(1,3) gives exact 35bar!
            S35_1R = (S1R + np.transpose(S1R, (0, 2, 1, 3)) + np.transpose(S1R, (0, 3, 2, 1))) / 3.0
            vals_h1R[n] = 0.25 * float(np.real(np.vdot(S35_1R.ravel(), S35_1R.ravel())))
            T_PD = np.einsum("ax,xz,ijzy->aijy", Phi, eps2, Del)
            T_SD = np.einsum("Aax,xz,ijzy->Aaijy", Sig, eps2, Del)
            vals_BDp[n] = float(np.real(np.vdot(T_PD.ravel(), T_PD.ravel()) + np.vdot(T_SD.ravel(), T_SD.ravel())))
            tB = 0.5 * float(np.dot(p205[:128], p205[:128]))
            nD = 0.5 * float(np.dot(p205[128:188], p205[128:188]))
            vals_diff[n] = (tB - nD) ** 2
        self.c_holo1R = self.A_pinv @ vals_h1R
        self.c_BD_perp = self.A_pinv @ vals_BDp
        self.c_diff_k1 = self.A_pinv @ vals_diff
        for vec, vals in [(self.c_holo1R, vals_h1R), (self.c_BD_perp, vals_BDp), (self.c_diff_k1, vals_diff)]:
            _check(float(np.max(np.abs(self.A_f @ vec - vals)) / np.max(np.abs(vals))) < 1e-12)

        # Verify P_35 total symmetry, idempotence, orthogonality to 20', and EXACT SU(4)_C Casimirs
        # C2(35bar) = 12 and C2(20') = 6 on a random mixed-color Delta_R configuration:
        Del_chk = np.tensordot(self.phis[0][128:188], self.hess_eng.D_bas, axes=([0], [0]))
        S1R_c = np.einsum("ac,bd,ijab,klcd->ijkl", eps2, eps2, Del_chk, Del_chk)
        def _proj35(T):
            return (T + np.transpose(T, (0, 2, 1, 3)) + np.transpose(T, (0, 3, 2, 1))) / 3.0
        S35_c = _proj35(S1R_c)
        S20_c = S1R_c - S35_c
        _check(float(np.max(np.abs(S35_c - np.swapaxes(S35_c, 0, 1)))) < 1e-14)
        _check(float(np.max(np.abs(S35_c - np.swapaxes(S35_c, 1, 2)))) < 1e-14)
        _check(float(np.max(np.abs(S35_c - np.swapaxes(S35_c, 2, 3)))) < 1e-14)
        _check(float(np.max(np.abs(S35_c - np.swapaxes(S35_c, 1, 3)))) < 1e-14)
        _check(float(np.max(np.abs(_proj35(S35_c) - S35_c))) < 1e-14)
        _check(abs(float(np.real(np.vdot(S35_c.ravel(), S20_c.ravel())))) < 1e-13)
        # Apply SU(4)_C quadratic Casimir on (4bar)^4 tensor: T^a acts as -T^{a*} on each index:
        T4_list = [C / math.sqrt(2.0) for C in self.hess_eng.C4]
        def _su4_c2_4idx(T):
            out_T = np.zeros_like(T)
            for Ta in T4_list:
                Tc = -Ta.conj()
                dT = (np.einsum("ia,ajkl->ijkl", Tc, T) + np.einsum("ja,iakl->ijkl", Tc, T)
                      + np.einsum("ka,ijal->ijkl", Tc, T) + np.einsum("la,ijka->ijkl", Tc, T))
                d2T = (np.einsum("ia,ajkl->ijkl", Tc, dT) + np.einsum("ja,iakl->ijkl", Tc, dT)
                       + np.einsum("ka,ijal->ijkl", Tc, dT) + np.einsum("la,ijka->ijkl", Tc, dT))
                out_T += d2T
            return out_T
        c2_35_err = float(np.max(np.abs(_su4_c2_4idx(S35_c) - 12.0 * S35_c)) / np.max(np.abs(S35_c)))
        c2_20_err = float(np.max(np.abs(_su4_c2_4idx(S20_c) - 6.0 * S20_c)) / np.max(np.abs(S20_c)))
        _check(c2_35_err < 1e-13 and c2_20_err < 1e-13, f"SU(4) Casimir err: 35bar={c2_35_err}, 20'={c2_20_err}")
        self.proj35_casimir_err = max(c2_35_err, c2_20_err)

        # Extract exact (20', 1_R) projector coefficient vector (orthogonal to (35bar, 1_R)) to track 1-loop regeneration:
        v_20p = np.zeros(len(self.phis), dtype=np.float64)
        for n, p205 in enumerate(self.phis):
            Del = np.tensordot(p205[128:188], D_bas, axes=([0], [0]))
            S_1R = np.einsum("ijab,klcd,ac,bd->ijkl", Del, Del, eps2, eps2)
            S_35 = (S_1R + np.transpose(S_1R, (0, 2, 1, 3)) + np.transpose(S_1R, (0, 3, 2, 1))) / 3.0
            S_20 = S_1R - S_35
            v_20p[n] = 0.25 * float(np.real(np.sum(np.abs(S_20) ** 2)))
        self.c60_Odet_20p = self.A_pinv @ v_20p
        _check(float(np.max(np.abs(self.A_f @ self.c60_Odet_20p - v_20p)) / np.max(np.abs(v_20p))) < 1e-12)
        self._Odet_20p_unit = self.c60_Odet_20p / float(np.linalg.norm(self.c60_Odet_20p))

    def fermion_box_60_3gen(self, Y1: np.ndarray, Y2: np.ndarray, S1: np.ndarray, S2: np.ndarray, fR: np.ndarray) -> tuple[np.ndarray, float]:
        """Exact 3-generation 48-Weyl U(1)_B- and CP-even-projected fermion-box vector in the 60-coupling algebra."""
        n_pts = len(self.phis)
        vals = np.zeros(n_pts, dtype=np.float64)
        for k in range(4):
            ph = np.exp(1j * (k * math.pi / 4.0))
            phc = np.conj(ph)
            for conj_flag in (False, True):
                y1, y2, s1, s2, fr = (Y1.conj(), Y2.conj(), S1.conj(), S2.conj(), fR.conj()) if conj_flag else (Y1, Y2, S1, S2, fR)
                B = (np.einsum("nij,ab->niajb", self._Phis8, ph * y1)
                     + np.einsum("nij,ab->niajb", self._Phits8, phc * y2)
                     + np.einsum("nij,ab->niajb", self._Sigs8, ph * s1)
                     + np.einsum("nij,ab->niajb", self._Sigts8, phc * s2)).reshape(n_pts, 24, 24)
                D = np.einsum("nij,ab->niajb", self._Dels8, fr).reshape(n_pts, 24, 24)
                BdB = np.einsum("nji,njk->nik", B.conj(), B)
                DdD = np.einsum("nji,njk->nik", D.conj(), D)
                BdB_DdD = BdB + DdD
                tr1 = np.real(np.einsum("nij,nji->n", BdB, BdB))
                tr2 = np.real(np.einsum("nij,nji->n", BdB_DdD, BdB_DdD))
                BsD = np.einsum("nij,njk->nik", B.conj(), D)
                tr3 = 2.0 * np.real(np.einsum("nij,nij->n", BsD, BsD.conj()))
                vals -= 0.125 * (tr1 + tr2 + tr3)
        c60 = self.A_pinv @ vals
        err = float(np.max(np.abs(self.A_f @ c60 - vals)) / max(float(np.max(np.abs(vals))), 1e-30))
        return c60, err

    def mon9(self, y1: float, s1: float, fr: float) -> np.ndarray:
        return np.array([(y1 ** a) * (s1 ** b) * (fr ** c) for (a, b, c) in self.MONS_9], dtype=np.float64)

    def build_spectral_ic_205(
        self, y1: float, s1: float, fr: float, gX: float, Xi_entire: float, R_Z: float,
        lam_H1: float = 0.15, lam_H2: float = 0.10, lam_HP: float = 0.10,
        lam_sig: float = 0.25, lam_sigP: float = 0.04,
        rho_det: float = 0.0, lam_BD_perp: float = 0.0, lam_diff: float = 0.0,
    ) -> np.ndarray:
        """Exact canonical all-orders spectral-action UV boundary on 205 real scalars:
          V_4^can(M_X) = R_Z * [ V_{4,cl}^{flat}(g_X) - (Xi_entire g_X^2 / 24) ||phi_205||^4 ]
                       + V_H15 + V_sigma + rho_det O_det + lam_BD_perp O_BD_perp + lam_diff (t_B - n_Delta)^2.
        """
        y1s = (1.0 if y1 >= 0 else -1.0) * gX
        s1s = (1.0 if s1 >= 0 else -1.0) * 2.0 * gX
        frs = (1.0 if fr >= 0 else -1.0) * math.sqrt(8.0) * gX
        vals = np.zeros(len(self.phis), dtype=np.float64)
        for n, p205 in enumerate(self.phis):
            M = (y1s * np.tensordot(p205[:8], self.M_P_y, axes=([0], [0]))
                 + s1s * np.tensordot(p205[8:128], self.M_S_y, axes=([0], [0]))
                 + frs * np.tensordot(p205[128:188], self.M_D_y, axes=([0], [0])))
            MM = M.conj().T @ M
            v_cl = (R_Z / (8.0 * gX * gX)) * float(np.real(np.sum(MM * MM.T)))
            h = p205[188:203]
            Hm = np.tensordot(h, self.hess_eng.C4, axes=([0], [0]))
            trH2 = float(np.real(np.trace(Hm @ Hm)))
            trH4 = float(np.real(np.trace((Hm @ Hm) @ (Hm @ Hm))))
            n188_half = 0.5 * float(np.dot(p205[:188], p205[:188]))
            sig2 = 0.5 * float(np.dot(p205[203:205], p205[203:205]))
            v_h15 = lam_H1 * (trH2 ** 2) + lam_H2 * trH4 + lam_HP * trH2 * n188_half
            v_sig = lam_sig * (sig2 ** 2) + lam_sigP * sig2 * (n188_half + trH2)
            # Theorem 2.1 exact R_Z factorization on BOTH single-trace and double-trace terms:
            norm2_205 = float(np.dot(p205, p205))
            v_fd = -R_Z * (Xi_entire * gX * gX / 24.0) * (norm2_205 ** 2)
            vals[n] = v_cl + v_h15 + v_sig + v_fd
        c60 = self.A_pinv @ vals
        _check(float(np.max(np.abs(self.A_f @ c60 - vals)) / np.max(np.abs(vals))) < 1e-12)
        return c60 + rho_det * self.c_holo1R + lam_BD_perp * self.c_BD_perp + lam_diff * self.c_diff_k1


def build_sos_channels_205(h65: PureNumpyHessian65, p205: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Complete 63-block equivariant SOS channels on S^204 (5x5 singlet block + 54 G_422 blocks + 4 mixed sigma blocks)."""
    phi, h, s_pq = p205[:188], p205[188:203], p205[203:205]
    Phi = np.tensordot(phi[:8], h65.Ms, axes=([0], [0]))
    Sig_bid = np.tensordot(phi[8:128].reshape(15, 8), h65.Ms, axes=([1], [0]))
    Sig = np.tensordot(h65.C4, Sig_bid, axes=([0], [0]))
    Del = np.tensordot(phi[128:], h65.D_bas, axes=([0], [0]))
    H = np.tensordot(h, h65.C4, axes=([0], [0]))
    sig_c = complex(s_pq[0], s_pq[1]) / math.sqrt(2.0)
    sig2 = np.array([0.5 * float(np.dot(s_pq, s_pq))], dtype=np.complex128)
    Pc, Sd, Delc = Phi.conj(), np.swapaxes(Sig.conj(), 0, 1), Del.conj()
    I4, I2 = np.eye(4, dtype=np.complex128), np.eye(2, dtype=np.complex128)

    P_R = Pc.T @ Phi
    trP = np.array([np.real(np.trace(P_R))], dtype=np.complex128)
    P_L = np.einsum("cu,du->cd", Pc, Phi)
    P_LR = np.einsum("ax,by->axby", Pc, Phi)
    PP_u = np.einsum("ax,by->axby", Phi, Phi)
    nD = np.array([np.real(np.einsum("ijab,ijab->", Delc, Del))], dtype=np.complex128)
    C_D = np.einsum("ikab,jkab->ij", Delc, Del)
    R_D = np.einsum("ijac,ijbc->ab", Delc, Del)
    M_cr = np.einsum("ikac,jkbc->ijab", Delc, Del)
    M_cp = np.einsum("ijab,ijcd->abcd", Delc, Del)
    M_rp = np.einsum("ijab,klab->ijkl", Delc, Del)
    M_full_D = np.einsum("jlyv,ikxv->jlikxy", Delc, Del)
    trS = np.array([0.5 * float(np.dot(phi[8:128], phi[8:128]))], dtype=np.complex128)
    S_LR = np.einsum("Aax,Aby->axby", Sig_bid.conj(), Sig_bid)
    S_R = np.einsum("avau->vu", S_LR)
    S_L = np.einsum("dxcx->dc", S_LR)
    T_SS = np.einsum("Aax,Aby->axby", Sig_bid, Sig_bid)
    A12 = np.einsum("ikax,kjby->ijaxby", Sd, Sig)
    A12_00 = np.einsum("jiczcz->ji", A12)
    A12_R = np.einsum("jicxcz->jixz", A12)
    A12_L = np.einsum("jiazcz->jiac", A12)
    B_SS = np.einsum("ikax,kjby->ijaxby", Sig, Sig)

    PS_col = np.einsum("ax,ijax->ij", Pc, Sig)
    PS_col_H = 0.5 * (PS_col + PS_col.conj().T); PS_col_A = 0.5j * (PS_col - PS_col.conj().T)
    PS_full = np.einsum("ax,ijay->ijxy", Pc, Sig)
    PS_full_H = 0.5 * (PS_full + np.transpose(PS_full.conj(), (1, 0, 3, 2)))
    PS_full_A = 0.5j * (PS_full - np.transpose(PS_full.conj(), (1, 0, 3, 2)))
    PS_L = np.einsum("cx,ijax->ijca", Pc, Sig)
    PS_L_H = 0.5 * (PS_L + np.transpose(PS_L.conj(), (1, 0, 3, 2)))
    PS_L_A = 0.5j * (PS_L - np.transpose(PS_L.conj(), (1, 0, 3, 2)))
    PS_all = np.einsum("cz,ijax->ijczax", Pc, Sig)
    PS_all_H = 0.5 * (PS_all + np.transpose(PS_all.conj(), (1, 0, 4, 5, 2, 3)))
    PS_all_A = 0.5j * (PS_all - np.transpose(PS_all.conj(), (1, 0, 4, 5, 2, 3)))

    A_C1T = np.einsum("ijax,kiax->jk", Sd, Sig).T
    A_C1R_m = np.transpose(np.einsum("ijax,kiay->jkxy", Sd, Sig).conj(), (0, 1, 3, 2))
    SS_R0_al = np.transpose(np.einsum("ijax,klax->ijkl", Sd, Sig).conj(), (1, 3, 0, 2))
    SS_R1_al = np.transpose(np.einsum("ijax,klay->ijklxy", Sd, Sig).conj(), (1, 3, 0, 2, 4, 5))

    def trless4(M): return M - 0.25 * np.trace(M) * I4
    def trless4x2(T):
        ta = np.einsum("iixx->", T) / 8.0
        tR = np.einsum("iixy->xy", T) / 4.0 - ta * I2
        tC = np.einsum("ijxx->ij", T) / 2.0 - ta * I4
        return T - ta * np.einsum("ij,xy->ijxy", I4, I2) - np.einsum("ij,xy->ijxy", I4, tR) - np.einsum("ij,xy->ijxy", tC, I2)
    def trless2x2(T):
        ta = np.einsum("axax->", T) / 4.0
        tL = np.einsum("axbx->ab", T) / 2.0 - ta * I2
        tR = np.einsum("axay->xy", T) / 2.0 - ta * I2
        return T - ta * np.einsum("ab,xy->axby", I2, I2) - np.einsum("ab,xy->axby", tL, I2) - np.einsum("ab,xy->axby", I2, tR)
    def trless4x2x2(T):
        t0 = T - 0.25 * np.einsum("ij,kkaxby->ijaxby", I4, T)
        t1 = t0 - 0.5 * np.einsum("ab,ijcxcy->ijaxby", I2, t0)
        return t1 - 0.5 * np.einsum("xy,ijazbz->ijaxby", I2, t1)

    P_R0 = P_R - 0.5 * np.trace(P_R) * I2; S_R0 = S_R - 0.5 * np.trace(S_R) * I2; R_D0 = R_D - 0.5 * np.trace(R_D) * I2
    P_L0 = P_L - 0.5 * np.trace(P_L) * I2; S_L0 = S_L - 0.5 * np.trace(S_L) * I2
    C_D_0 = trless4(C_D)

    def split4(T):
        a = np.transpose(T, (2, 1, 0, 3)); b = np.transpose(T, (0, 3, 2, 1)); c = np.transpose(T, (2, 3, 0, 1))
        return 0.25 * (T + a + b + c), 0.25 * (T + a - b - c), 0.25 * (T - a + b - c), 0.25 * (T - a - b + c)
    pp_ss, pp_sa, pp_as, pp_aa = split4(PP_u); ts_ss, ts_sa, ts_as, ts_aa = split4(T_SS)
    def split6(T):
        a = np.transpose(T, (0, 1, 4, 3, 2, 5)); b = np.transpose(T, (0, 1, 2, 5, 4, 3)); c = np.transpose(T, (0, 1, 4, 5, 2, 3))
        return 0.25 * (T + a + b + c), 0.25 * (T + a - b - c), 0.25 * (T - a + b - c), 0.25 * (T - a - b + c)
    bs_ss, bs_sa, bs_as, bs_aa = split6(B_SS)

    P_sym2 = 0.5 * (np.einsum("ac,bd->abcd", I2, I2) + np.einsum("ad,bc->abcd", I2, I2))
    M_cp5 = (M_cp - (nD[0] / 3.0) * P_sym2) - 0.25 * (
        np.einsum("ac,bd->abcd", R_D0, I2) + np.einsum("ad,bc->abcd", R_D0, I2)
        + np.einsum("bc,ad->abcd", R_D0, I2) + np.einsum("bd,ac->abcd", R_D0, I2)
    )
    P_sym4 = 0.5 * (np.einsum("ik,jl->ijkl", I4, I4) + np.einsum("il,jk->ijkl", I4, I4))
    M_rp84 = (M_rp - (nD[0] / 10.0) * P_sym4) - (2.0 / 3.0) * 0.25 * (
        np.einsum("ik,jl->ijkl", C_D_0, I4) + np.einsum("il,jk->ijkl", C_D_0, I4)
        + np.einsum("jk,il->ijkl", C_D_0, I4) + np.einsum("jl,ik->ijkl", C_D_0, I4)
    )

    DD = np.einsum("ijab,klcd->ijklabcd", Del, Del)
    DD_pC = np.transpose(DD, (2, 3, 0, 1, 4, 5, 6, 7))
    DD_SS = 0.5 * (DD + DD_pC); DD_AA = 0.5 * (DD - DD_pC)
    DD_35_x = (DD_SS + np.transpose(DD_SS, (0, 2, 1, 3, 4, 5, 6, 7)) + np.transpose(DD_SS, (0, 3, 2, 1, 4, 5, 6, 7))) / 3.0
    DD_20_x = DD_SS - DD_35_x
    def spR51(T):
        T5 = (T + np.transpose(T, (0, 1, 2, 3, 4, 6, 5, 7)) + np.transpose(T, (0, 1, 2, 3, 4, 7, 6, 5))) / 3.0
        return T5, T - T5
    DD_35_5, DD_35_1 = spR51(DD_35_x); DD_20_5, DD_20_1 = spR51(DD_20_x)

    SigDel_CR = np.einsum("kicx,ilxw->klcw", Sig, Delc); PhiDel_R = np.einsum("cx,klxw->klcw", Phi, Delc)
    SigDel_C0 = np.einsum("kicx,ilzw->klcxzw", Sig, Delc); PhiDel_0 = np.einsum("cx,klzw->klcxzw", Phi, Delc)
    SigDel_10 = np.einsum("kiax,klzw->ilaxzw", Sig, Del)
    SD_u0 = np.einsum("ijax,klbc->ijklaxbc", Sig, Delc); SD_uR = np.einsum("ijax,klxb->ijklab", Sig, Delc)
    PS_u = np.einsum("ax,ijby->ijaxby", Phi, Sig)
    PS_R = np.einsum("ax,ijbx->ijab", Pc, Sig); PS_L2 = np.einsum("ax,ijay->ijxy", Pc, Sig)
    PSd_R = np.einsum("ax,ijbx->ijab", Phi, Sd); PSd_L = np.einsum("ax,ijay->ijxy", Phi, Sd)

    H2 = H @ H
    trH2 = np.array([np.real(np.trace(H2))], dtype=np.complex128)
    H2_0 = trless4(H2)
    Z_HS = np.einsum("ji,ijax->ax", H, Sig)
    P_15x15 = np.einsum("il,jk->ijkl", I4, I4) - 0.25 * np.einsum("ij,kl->ijkl", I4, I4)
    HH = np.einsum("ij,kl->ijkl", H, H)
    HH_ik = np.transpose(HH, (2, 1, 0, 3)); HH_jl = np.transpose(HH, (0, 3, 2, 1)); HH_bb = np.transpose(HH, (2, 3, 0, 1))

    chs = {
        "singlet_111": [trP, trS, nD, trH2, sig2],
        "R_113": [P_R0, S_R0, R_D0],
        "L_131": [P_L0, S_L0],
        "LR_133": [trless2x2(P_LR), trless2x2(S_LR)],
        "holo_SS": [pp_ss, ts_ss], "holo_SA": [pp_sa, ts_sa],
        "holo_AS": [pp_as, ts_as], "holo_AA": [pp_aa, ts_aa],
        "col_15_H": [trless4(PS_col_H), trless4(A12_00), trless4(A_C1T), C_D_0, H2_0],
        "col_15_A": [trless4(PS_col_A)],
        "colR_15_3_H": [trless4x2(PS_full_H), trless4x2(A12_R), trless4x2(A_C1R_m), trless4x2(M_cr)],
        "colR_15_3_A": [trless4x2(PS_full_A)],
        "colL_15_3_H": [trless4x2(PS_L_H), trless4x2(A12_L)], "colL_15_3_A": [trless4x2(PS_L_A)],
        "colLR_15_3_3_H": [trless4x2x2(PS_all_H), trless4x2x2(A12)], "colLR_15_3_3_A": [trless4x2x2(PS_all_A)],
        "M_cp5": [M_cp5], "M_rp84": [M_rp84],
        "col2_4": [SS_R0_al, M_rp], "col2_6": [SS_R1_al, M_full_D],
        "B_SS_ss": [bs_ss], "B_SS_sa": [bs_sa], "B_SS_as": [bs_as], "B_SS_aa": [bs_aa],
        "mix_BD_R": [PhiDel_R, SigDel_CR], "mix_BD_0": [PhiDel_0, SigDel_C0],
        "mix_SD_10": [SigDel_10], "mix_SD_u0": [SD_u0], "mix_SD_uR": [SD_uR],
        "mix_PS_u": [PS_u], "mix_PS_R": [PS_R], "mix_PS_L": [PS_L2], "mix_PSd_R": [PSd_R], "mix_PSd_L": [PSd_L],
        "holoD_35_5": [DD_35_5], "holoD_35_1": [DD_35_1], "holoD_20_5": [DD_20_5],
        "holoD_20_1": [DD_20_1], "holoD_45_3": [DD_AA],
        "mix_HP": [np.einsum("ij,ax->ijax", H, Phi)],
        "mix_HD_0": [np.einsum("ij,klab->ijklab", H, Del)],
        "mix_HD_pair": [np.einsum("ik,ijab->kjab", H, Del), np.einsum("klab,lj->kjab", Del, H)],
        "mix_HS_0": [np.einsum("ij,klax->ijklax", H, Sig) - (1.0 / 15.0) * np.einsum("ijkl,ax->ijklax", P_15x15, Z_HS)],
        "mix_HS_pair": [np.einsum("kjax,ji->kiax", Sig, H), np.einsum("kl,liax->kiax", H, Sig)],
        "mix_HS_tr": [Z_HS],
        "H_sym_pp": [0.25 * (HH + HH_ik + HH_jl + HH_bb)],
        "H_sym_mm": [0.25 * (HH - HH_ik - HH_jl + HH_bb)],
        # 4 manifestly G_422 x U(1)_PQ covariant mixed sigma bilinears:
        "mix_sig_Phi": [sig_c * Phi],
        "mix_sig_Sig": [sig_c * Sig_bid],
        "mix_sig_Del": [sig_c * Del],
        "mix_sig_H": [sig_c * H],
    }

    SS_h = np.einsum("ijax,klby->ijklaxby", Sig, Sig)
    t_ab = np.transpose(SS_h, (0, 1, 2, 3, 6, 5, 4, 7))
    t_xy = np.transpose(SS_h, (0, 1, 2, 3, 4, 7, 6, 5))
    t_bt = np.transpose(SS_h, (0, 1, 2, 3, 6, 7, 4, 5))
    for tag, T in [("ss", 0.25 * (SS_h + t_ab + t_xy + t_bt)), ("sa", 0.25 * (SS_h + t_ab - t_xy - t_bt)),
                   ("as", 0.25 * (SS_h - t_ab + t_xy - t_bt)), ("aa", 0.25 * (SS_h - t_ab - t_xy + t_bt))]:
        Tik = np.transpose(T, (2, 1, 0, 3, 4, 5, 6, 7))
        Tjl = np.transpose(T, (0, 3, 2, 1, 4, 5, 6, 7))
        Tbb = np.transpose(T, (2, 3, 0, 1, 4, 5, 6, 7))
        for sub, X in [("pp", 0.25 * (T + Tik + Tjl + Tbb)), ("pm", 0.25 * (T + Tik - Tjl - Tbb)),
                       ("mp", 0.25 * (T - Tik + Tjl - Tbb)), ("mm", 0.25 * (T - Tik - Tjl + Tbb))]:
            if np.linalg.norm(X) > 1e-12:
                chs[f"holoS_{tag}_{sub}"] = [X]
    T4s = np.einsum("ijax,klax->ijkl", Sd, Sig)
    Tik = np.transpose(T4s, (2, 1, 0, 3)); Tjl = np.transpose(T4s, (0, 3, 2, 1)); Tbb = np.transpose(T4s, (2, 3, 0, 1))
    for sub, X in [("pp", 0.25 * (T4s + Tik + Tjl + Tbb)), ("pm", 0.25 * (T4s + Tik - Tjl - Tbb)),
                   ("mp", 0.25 * (T4s - Tik + Tjl - Tbb)), ("mm", 0.25 * (T4s - Tik - Tjl + Tbb))]:
        chs[f"tS0_{sub}"] = [X]
    return chs


class EquivariantSOSCertifier205:
    """63-block symmetry-adapted equivariant SOS verifier on S^204 with exact-rational Sylvester pivots."""
    def __init__(self, alg: Exact205Algebra):
        self.K = 60
        h65 = alg.hess_eng
        rng = np.random.default_rng(20261804)
        n_pts = 110
        phis = rng.normal(size=(n_pts, 205))
        phis /= np.linalg.norm(phis, axis=1, keepdims=True)
        Phi_K = np.array([h65.eval_values_65(p)[alg.kept_idx] for p in phis])

        ch0 = build_sos_channels_205(h65, phis[0])
        self.ch_names = list(ch0.keys())
        self.dims = [len(ch0[nm]) for nm in self.ch_names]
        self.n_blocks = len(self.dims)
        self.n_gram = sum(d * (d + 1) // 2 for d in self.dims)
        _check(self.n_blocks == 63 and max(self.dims) == 5)

        G_eval = np.zeros((n_pts, self.n_gram), dtype=np.float64)
        for pi in range(n_pts):
            chs = build_sos_channels_205(h65, phis[pi])
            col = 0
            for nm in self.ch_names:
                Xs = chs[nm]; d = len(Xs)
                for a in range(d):
                    for b in range(a, d):
                        ip = float(np.real(np.vdot(Xs[a].ravel(), Xs[b].ravel())))
                        G_eval[pi, col] = ip if a == b else 2.0 * ip
                        col += 1

        self.A_mat, _, _, _ = np.linalg.lstsq(Phi_K, G_eval, rcond=None)
        self.identity_res = float(np.max(np.abs(Phi_K @ self.A_mat - G_eval)) / np.max(np.abs(G_eval)))
        _check(self.identity_res < 1e-12)
        self.c_norm4, _, _, _ = np.linalg.lstsq(Phi_K, np.ones(n_pts), rcond=None)
        _check(float(np.max(np.abs(Phi_K @ self.c_norm4 - 1.0))) < 1e-13)

        # 200-point independent out-of-sample cross-check on S^204:
        rng_val = np.random.default_rng(991818)
        phis_val = rng_val.normal(size=(200, 205))
        phis_val /= np.linalg.norm(phis_val, axis=1, keepdims=True)
        Phi_val = np.array([h65.eval_values_65(p)[alg.kept_idx] for p in phis_val])
        G_val = np.zeros((200, self.n_gram), dtype=np.float64)
        for pi in range(200):
            chs = build_sos_channels_205(h65, phis_val[pi])
            col = 0
            for nm in self.ch_names:
                Xs = chs[nm]; d = len(Xs)
                for a in range(d):
                    for b in range(a, d):
                        ip = float(np.real(np.vdot(Xs[a].ravel(), Xs[b].ravel())))
                        G_val[pi, col] = ip if a == b else 2.0 * ip
                        col += 1
        self.out_of_sample_id_res = float(np.max(np.abs(Phi_val @ self.A_mat - G_val)) / np.max(np.abs(G_val)))
        self.out_of_sample_norm_res = float(np.max(np.abs(Phi_val @ self.c_norm4 - 1.0)))
        _check(self.out_of_sample_id_res < 1e-12 and self.out_of_sample_norm_res < 1e-12)

        self.B_inv_bound = 4.0
        U, sv, Vt = np.linalg.svd(self.A_mat, full_matrices=True)
        r = int(np.sum(sv > 1e-10))
        _check(r == self.K)
        self.A_pinv = Vt[:r].T @ ((U[:, :r].T) / sv[:r, None])
        self.Null = Vt[r:].T
        self.q_n = self.A_pinv @ self.c_norm4

    def vec_to_blocks(self, q_vec: np.ndarray) -> list[np.ndarray]:
        blks = []; idx = 0
        for d in self.dims:
            M = np.zeros((d, d), dtype=np.float64)
            for a in range(d):
                for b in range(a, d):
                    M[a, b] = M[b, a] = q_vec[idx]; idx += 1
            blks.append(M)
        return blks

    def certify_slice(self, c_target: np.ndarray) -> dict:
        q_c = self.A_pinv @ c_target
        dims, Null = self.dims, self.Null

        def max_min_eig(gamma: float, z0: np.ndarray | None = None, betas=(10.0, 50.0, 250.0, 1500.0, 8000.0)):
            q0 = q_c - gamma * self.q_n
            z_cur = np.zeros(Null.shape[1]) if z0 is None else z0.copy()
            for beta in betas:
                def obj_grad(z):
                    q = q0 + Null @ z
                    blks = self.vec_to_blocks(q)
                    all_eigs, binfo = [], []
                    for M in blks:
                        w, V = np.linalg.eigh(M)
                        all_eigs.append(w); binfo.append((w, V))
                    ev = np.concatenate(all_eigs)
                    m_min = float(np.min(ev))
                    ex = np.exp(-beta * (ev - m_min))
                    s_ex = float(np.sum(ex))
                    val = -m_min + math.log(s_ex) / beta
                    gq = np.zeros_like(q)
                    idx = 0; offset = 0
                    for d, (_, V) in zip(dims, binfo):
                        p = ex[offset:offset + d] / s_ex
                        offset += d
                        dM = -(V * p[None, :]) @ V.T
                        for a in range(d):
                            for b in range(a, d):
                                gq[idx] = dM[a, a] if a == b else 2.0 * dM[a, b]
                                idx += 1
                    return val, Null.T @ gq
                res = minimize(obj_grad, z_cur, jac=True, method="L-BFGS-B",
                               options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 600})
                z_cur = res.x
            q_opt = q0 + Null @ z_cur
            lmin = min(float(np.min(np.linalg.eigvalsh(M))) for M in self.vec_to_blocks(q_opt))
            return lmin, z_cur, q_opt

        l0, z0, q0 = max_min_eig(0.0, None)
        if l0 <= 0.0:
            return {"numerically_verified_with_rational_gram": False, "gamma_numerical_margin": 0.0, "lmin_at_0": _num(l0, 5)}

        lo, hi = 0.0, 0.005
        z_cur, q_best = z0, q0
        warm_betas = (150.0, 1500.0, 8000.0)
        while hi < 0.25:
            lm, zt, qt = max_min_eig(hi, z_cur, betas=warm_betas)
            if lm > 1e-6:
                lo = hi; hi *= 2.0; z_cur = zt; q_best = qt
            else:
                break
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            lm, zt, qt = max_min_eig(mid, z_cur, betas=warm_betas)
            if lm > 1e-6:
                lo = mid; z_cur = zt; q_best = qt
            else:
                hi = mid

        q_rat_vec = [Fraction(float(x)).limit_denominator(10 ** 8) for x in q_best]
        idx = 0
        min_rat_piv: Fraction | None = None
        for d in dims:
            M_f = [[Fraction(0)] * d for _ in range(d)]
            for a in range(d):
                for b in range(a, d):
                    M_f[a][b] = M_f[b][a] = q_rat_vec[idx]; idx += 1
            ok_pd, mp = s2.exact_rational_sylvester_pd(M_f)
            _check(ok_pd, f"Exact rational Sylvester PD failed on block dim={d}, piv={float(mp)}")
            if min_rat_piv is None or mp < min_rat_piv:
                min_rat_piv = mp
        q_rat_fl = np.array([float(f) for f in q_rat_vec], dtype=np.float64)
        dc = c_target - lo * self.c_norm4 - self.A_mat @ q_rat_fl
        gram_cushion = self.out_of_sample_id_res * float(np.sum(np.abs(q_rat_fl))) * 10.0 + 1e-11
        norm_cushion = lo * self.out_of_sample_norm_res * 10.0
        eps_poly = self.B_inv_bound * (float(np.sum(np.abs(dc))) + gram_cushion) + norm_cushion
        gamma_cert_frac = Fraction(lo) - Fraction(eps_poly)
        _check(gamma_cert_frac > 0)
        return {
            "numerically_verified_with_rational_gram": True,
            "sos_method": "exact_rational_gram_blocks_with_numerical_gram_map",
            "gamma_raw": _num(lo, 6),
            "eps_poly_numerical_est": _num(eps_poly, 4),
            "gamma_numerical_margin": _frac_floor_decimal_float(gamma_cert_frac, 7),
            "min_rational_sylvester_pivot": _num(float(min_rat_piv), 5),
        }


def analyze_h15_orbit_vacuum(h65: PureNumpyHessian65, l1: float, l2: float, k3: float = 0.50, vC: float = 1.0) -> dict:
    """Exact Li (1974) orbit-space global minimum proof (modulo SU(4)_C conjugation) at matched M_C quartics."""
    mu2 = 4.0 * (l1 + (7.0 / 12.0) * l2) * (vC ** 2) - (k3 / math.sqrt(3.0)) * vC

    def V_eigs(ev):
        e = np.asarray(ev, dtype=np.float64)
        return -0.5 * mu2 * float(np.sum(e ** 2)) + (k3 / 3.0) * float(np.sum(e ** 3)) + l1 * (float(np.sum(e ** 2)) ** 2) + l2 * float(np.sum(e ** 4))

    A31, B31, C31 = 48.0 * l1 + 28.0 * l2, -2.0 * k3, -mu2
    disc31 = B31 * B31 - 4.0 * A31 * C31
    _check(disc31 > 0)
    a_pos = (-B31 + math.sqrt(disc31)) / (2.0 * A31)
    a_neg = (-B31 - math.sqrt(disc31)) / (2.0 * A31)
    V_3221_pos = V_eigs([a_pos, a_pos, a_pos, -3.0 * a_pos])
    V_3221_neg = V_eigs([a_neg, a_neg, a_neg, -3.0 * a_neg])
    V_221 = -((mu2 ** 2) / (16.0 * (l1 + 0.25 * l2))) if mu2 > 0 else 0.0
    c_211 = k3 / (4.0 * l2)
    u2_211 = (mu2 / (4.0 * l2) - (1.0 + 4.0 * l1 / l2) * (c_211 ** 2)) / (1.0 + 2.0 * l1 / l2)
    _check(u2_211 < 0.0 and V_3221_pos < min(V_221, V_3221_neg, 0.0) - 1e-3)

    m2_rad_an = 8.0 * (l1 + (7.0 / 12.0) * l2) * (vC ** 2) - (k3 / math.sqrt(3.0)) * vC
    m2_oct_an = (2.0 * k3 / math.sqrt(3.0)) * vC - (4.0 / 3.0) * l2 * (vC ** 2)
    h_vac = np.zeros(15); h_vac[14] = vC
    H0 = vC * h65.C4[14]; H0_2 = H0 @ H0; trH02 = float(np.real(np.trace(H0_2)))
    Hess = np.zeros((15, 15))
    for i in range(15):
        Ci = h65.C4[i]
        for j in range(i, 15):
            Cj = h65.C4[j]; anti = Ci @ Cj + Cj @ Ci
            val = (-mu2 * (1.0 if i == j else 0.0) + k3 * float(np.real(np.trace(H0 @ anti)))
                   + 4.0 * l1 * (trH02 * (1.0 if i == j else 0.0) + 2.0 * h_vac[i] * h_vac[j])
                   + 4.0 * l2 * float(np.real(np.trace(H0_2 @ anti) + np.trace(H0 @ Ci @ H0 @ Cj))))
            Hess[i, j] = Hess[j, i] = val
    eigs = np.linalg.eigvalsh(Hess)
    n_gold = int(np.sum(np.abs(eigs) < 1e-12))
    m2_rad = float(Hess[14, 14])
    massive = list(eigs[6:])
    idx_rad = int(np.argmin([abs(ev - m2_rad) for ev in massive]))
    oct_eigs = np.array([ev for k, ev in enumerate(massive) if k != idx_rad], dtype=np.float64)
    m2_oct = float(np.mean(oct_eigs))
    _check(n_gold == 6 and len(oct_eigs) == 8 and m2_rad > 0.1 and m2_oct > 0.1)
    _check(abs(m2_rad - m2_rad_an) < 1e-12 and abs(m2_oct - m2_oct_an) < 1e-12)
    _check(float(np.max(np.abs(oct_eigs - m2_oct))) < 1e-12)
    return {
        "lam_H1_at_MC": _num(l1, 6), "lam_H2_at_MC": _num(l2, 6), "kappa3_over_vC": k3,
        "n_goldstones": n_gold,
        "m2_radial_over_vC2": _num(m2_rad_an, 6),
        "m2_octet_over_vC2": _num(m2_oct_an, 6),
        "stratum_211_u2_vieta": _num(u2_211, 6),
        "V_3221_over_vC4": _num(V_3221_pos, 6),
        "V_221_over_vC4": _num(V_221, 6),
        "unique_global_vacuum_mod_SU4": True,
        "_raw_m2_radial_over_vC2": float(m2_rad),
    }


# ---------------------------------------------------------------------------
# 3. 3-Gen Flavor Reconstruction, Matrix Yukawa RGEs & Signed W_R Leptogenesis
# ---------------------------------------------------------------------------
def build_ckm_matrix() -> np.ndarray:
    s12, s23, s13 = CKM_S12, CKM_S23, CKM_S13
    c12, c23, c13 = math.sqrt(1 - s12 * s12), math.sqrt(1 - s23 * s23), math.sqrt(1 - s13 * s13)
    ed, ep = np.exp(-1j * CKM_DELTA), np.exp(1j * CKM_DELTA)
    return np.array([
        [c12 * c13, s12 * c13, s13 * ed],
        [-s12 * c23 - c12 * s23 * s13 * ep, c12 * c23 - s12 * s23 * s13 * ep, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * ep, -c12 * s23 - s12 * c23 * s13 * ep, c23 * c13],
    ], dtype=np.complex128)


def build_pmns_matrix() -> np.ndarray:
    t12, t23, t13, dcp = [math.radians(x) for x in (NUFIT6_TH12_DEG, NUFIT6_TH23_DEG, NUFIT6_TH13_DEG, NUFIT6_DCP_DEG)]
    s12, c12 = math.sin(t12), math.cos(t12); s23, c23 = math.sin(t23), math.cos(t23); s13, c13 = math.sin(t13), math.cos(t13)
    ed, ep = np.exp(-1j * dcp), np.exp(1j * dcp)
    return np.array([
        [c12 * c13, s12 * c13, s13 * ed],
        [-s12 * c23 - c12 * s23 * s13 * ep, c12 * c23 - s12 * s23 * s13 * ep, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * ep, -c12 * s23 - s12 * c23 * s13 * ep, c23 * c13],
    ], dtype=np.complex128)


def extract_ckm_and_masses(Mu: np.ndarray, Md: np.ndarray):
    Uu, su, _ = np.linalg.svd(Mu); Ud, sd, _ = np.linalg.svd(Md)
    iu = np.argsort(su); id_ = np.argsort(sd)
    su = su[iu]; Uu = Uu[:, iu]; sd = sd[id_]; Ud = Ud[:, id_]
    V = (Uu.conj().T @ Ud).copy()
    V[:, 0] *= np.exp(-1j * np.angle(V[0, 0]))
    V[:, 1] *= np.exp(-1j * np.angle(V[0, 1]))
    V[1, :] *= np.exp(-1j * np.angle(V[1, 1]))
    V[:, 2] *= np.exp(-1j * np.angle(V[1, 2]))
    V[2, :] *= np.exp(-1j * np.angle(V[2, 2]))
    return su, sd, V


def extract_pmns_and_mnu(Me: np.ndarray, Mnu: np.ndarray):
    Ue, se, _ = np.linalg.svd(Me)
    ie = np.argsort(se); se = se[ie]; Ue = Ue[:, ie]
    vals, Unu = np.linalg.eigh(Mnu.conj().T @ Mnu)
    mnu = np.sqrt(np.maximum(vals, 0.0))
    inu = np.argsort(mnu); mnu = mnu[inu]; Unu = Unu[:, inu]
    Unu = Unu * np.exp(-0.5j * np.angle(np.diag(Unu.T @ Mnu @ Unu)))[None, :]
    Upmns = Ue.conj().T @ Unu
    s13 = abs(Upmns[0, 2]); c13 = math.sqrt(max(0.0, 1.0 - s13 * s13))
    s12 = abs(Upmns[0, 1]) / c13; s23 = abs(Upmns[1, 2]) / c13
    J_cp = float(np.imag(Upmns[0, 0] * Upmns[1, 1] * Upmns[0, 1].conj() * Upmns[1, 0].conj()))
    J_max = c13 * c13 * s13 * s12 * math.sqrt(max(0.0, 1.0 - s12 * s12)) * s23 * math.sqrt(max(0.0, 1.0 - s23 * s23))
    return se, mnu, {"U_abs": np.abs(Upmns), "sin_dCP": J_cp / max(J_max, 1e-30), "J_CP": J_cp}


def run_sm_3x3_yukawas_to_MI(M_I: float, sol_sm_g, m_t: float = M_T_CEN, alpha_s: float = ALPHA_S_CEN):
    t0, t_mt, t1 = math.log(M_Z_CEN), math.log(m_t), math.log(M_I)
    alpha_em_mz, s2w_mz = 1.0 / 127.930, 0.23129
    g2_0 = math.sqrt(4.0 * math.pi * alpha_em_mz / s2w_mz)
    g1_0 = math.sqrt(5.0 / 3.0) * math.sqrt(4.0 * math.pi * alpha_em_mz / (1.0 - s2w_mz))
    g3_0 = math.sqrt(4.0 * math.pi * alpha_s)
    V0 = build_ckm_matrix()
    m_up_mz = MASS_MZ_QUARKS_UP.copy()
    m_up_mz[2] *= (m_t / M_T_CEN)
    Yu0 = np.diag(m_up_mz / V_HZ).astype(np.complex128)
    Yd0 = (V0 @ np.diag(MASS_MZ_QUARKS_DN / V_HZ)).astype(np.complex128)
    Ye0 = np.diag(MASS_MZ_LEPTONS / V_HZ).astype(np.complex128)

    def pack_sm(g, Yu, Yd, Ye):
        c = np.concatenate([Yu.ravel(), Yd.ravel(), Ye.ravel()])
        return np.concatenate([g, c.real, c.imag])
    def unpack_sm(v):
        c = v[3:30] + 1j * v[30:57]
        return v[:3], c[:9].reshape(3, 3), c[9:18].reshape(3, 3), c[18:27].reshape(3, 3)

    def rhs_lo(_t, v):
        g, Yu, Yd, Ye = unpack_sm(v)
        Hu, Hd, He = Yu @ Yu.conj().T, Yd @ Yd.conj().T, Ye @ Ye.conj().T
        T = float(np.real(3.0 * np.trace(Hu + Hd) + np.trace(He)))
        dg = K1 * (g ** 3) * B1_SM + K2 * (g ** 3) * (B2_SM @ (g * g) - CY_SM * float(np.real(np.trace(Hu))))
        qcd2 = -108.0 * (g[2] ** 4)
        dYu = K1 * ((1.5 * (Hu - Hd) + (T - 0.85 * g[0] ** 2 - 2.25 * g[1] ** 2 - 8.0 * g[2] ** 2) * np.eye(3)) @ Yu) + K2 * qcd2 * Yu
        dYd = K1 * ((1.5 * (Hd - Hu) + (T - 0.25 * g[0] ** 2 - 2.25 * g[1] ** 2 - 8.0 * g[2] ** 2) * np.eye(3)) @ Yd) + K2 * qcd2 * Yd
        dYe = K1 * ((1.5 * He + (T - 2.25 * g[0] ** 2 - 2.25 * g[1] ** 2) * np.eye(3)) @ Ye)
        return pack_sm(dg, dYu, dYd, dYe)

    sol_lo = solve_ivp(rhs_lo, [t0, t_mt], pack_sm(np.array([g1_0, g2_0, g3_0]), Yu0, Yd0, Ye0),
                       method="Radau", rtol=1e-10, atol=1e-13)
    _check(sol_lo.success)
    _, Yu_mt, Yd_mt, Ye_mt = unpack_sm(sol_lo.y[:, -1])

    def pack_y(Yu, Yd, Ye):
        c = np.concatenate([Yu.ravel(), Yd.ravel(), Ye.ravel()])
        return np.concatenate([c.real, c.imag])
    def unpack_y(v):
        c = v[:27] + 1j * v[27:]
        return c[:9].reshape(3, 3), c[9:18].reshape(3, 3), c[18:27].reshape(3, 3)

    def rhs_hi(t, v):
        Yu, Yd, Ye = unpack_y(v)
        g1v, g2v, g3v, _, _ = sol_sm_g.sol(t)
        Hu, Hd, He = Yu @ Yu.conj().T, Yd @ Yd.conj().T, Ye @ Ye.conj().T
        T = float(np.real(3.0 * np.trace(Hu + Hd) + np.trace(He)))
        qcd2 = -108.0 * (g3v ** 4)
        dYu = K1 * ((1.5 * (Hu - Hd) + (T - 0.85 * g1v ** 2 - 2.25 * g2v ** 2 - 8.0 * g3v ** 2) * np.eye(3)) @ Yu) + K2 * qcd2 * Yu
        dYd = K1 * ((1.5 * (Hd - Hu) + (T - 0.25 * g1v ** 2 - 2.25 * g2v ** 2 - 8.0 * g3v ** 2) * np.eye(3)) @ Yd) + K2 * qcd2 * Yd
        dYe = K1 * ((1.5 * He + (T - 2.25 * g1v ** 2 - 2.25 * g2v ** 2) * np.eye(3)) @ Ye)
        return pack_y(dYu, dYd, dYe)

    sol_hi = solve_ivp(rhs_hi, [t_mt, t1], pack_y(Yu_mt, Yd_mt, Ye_mt), method="Radau", rtol=1e-10, atol=1e-13)
    _check(sol_hi.success)
    Yu_I, Yd_I, Ye_I = unpack_y(sol_hi.y[:, -1])
    su, sd, V_I = extract_ckm_and_masses(Yu_I * V_H, Yd_I * V_H)
    _, se, _ = np.linalg.svd(Ye_I * V_H)
    return su, sd, np.sort(se), V_I


def yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR):
    T_BB = float(np.real(3.0 * np.trace(Yq.conj().T @ Yq + Ytq.conj().T @ Ytq)
                         + np.trace(Yl.conj().T @ Yl + Ytl.conj().T @ Ytl)))
    T_Bt = 2.0 * (3.0 * np.trace(Ytq.conj().T @ Yq) + np.trace(Ytl.conj().T @ Yl))
    T_tB = np.conj(T_Bt)
    AqL = Yq @ Yq.conj().T + Ytq @ Ytq.conj().T
    AqR = Yq.conj().T @ Yq + Ytq.conj().T @ Ytq
    AlL = Yl @ Yl.conj().T + Ytl @ Ytl.conj().T
    AlR_dir = Yl.conj().T @ Yl + Ytl.conj().T @ Ytl
    AlR = AlR_dir + 0.75 * (fR.conj().T @ fR)
    bYq = AqL @ Yq + Yq @ AqR - 2.0 * (Yq @ Ytq.conj().T @ Ytq + Ytq @ Ytq.conj().T @ Yq) + T_BB * Yq + T_Bt * Ytq
    bYtq = AqL @ Ytq + Ytq @ AqR - 2.0 * (Ytq @ Yq.conj().T @ Yq + Yq @ Yq.conj().T @ Ytq) + T_BB * Ytq + T_tB * Yq
    bYl = AlL @ Yl + Yl @ AlR - 2.0 * (Yl @ Ytl.conj().T @ Ytl + Ytl @ Ytl.conj().T @ Yl) + T_BB * Yl + T_Bt * Ytl
    bYtl = AlL @ Ytl + Ytl @ AlR - 2.0 * (Ytl @ Yl.conj().T @ Yl + Yl @ Yl.conj().T @ Ytl) + T_BB * Ytl + T_tB * Yl
    Tr_f = float(np.real(np.trace(fR.conj().T @ fR)))
    bfR = (fR @ AlR_dir + AlR_dir.T @ fR) + 1.5 * (fR @ fR.conj().T @ fR) + 0.5 * Tr_f * fR
    return bYq, bYtq, bYl, bYtl, bfR


def yukawa_beta_422_exact_mat(Y1, Y2, S1, S2, fR):
    T_11 = float(np.real(4.0 * np.trace(Y1.conj().T @ Y1 + Y2.conj().T @ Y2)))
    T_12 = 8.0 * np.trace(Y2.conj().T @ Y1); T_21 = np.conj(T_12)
    TS_11 = float(np.real(np.trace(S1.conj().T @ S1 + S2.conj().T @ S2)))
    TS_12 = 2.0 * np.trace(S2.conj().T @ S1); TS_21 = np.conj(TS_12)
    AL = (Y1 @ Y1.conj().T + Y2 @ Y2.conj().T) + 3.75 * (S1 @ S1.conj().T + S2 @ S2.conj().T)
    AR_dir = (Y1.conj().T @ Y1 + Y2.conj().T @ Y2) + 3.75 * (S1.conj().T @ S1 + S2.conj().T @ S2)
    AR = AR_dir + 1.875 * (fR.conj().T @ fR)
    bY1 = AL @ Y1 + Y1 @ AR - 2.0 * (Y1 @ Y2.conj().T @ Y2 + Y2 @ Y2.conj().T @ Y1) - 7.5 * (S1 @ Y2.conj().T @ S2 + S2 @ Y2.conj().T @ S1) + T_11 * Y1 + T_12 * Y2
    bY2 = AL @ Y2 + Y2 @ AR - 2.0 * (Y2 @ Y1.conj().T @ Y1 + Y1 @ Y1.conj().T @ Y2) - 7.5 * (S2 @ Y1.conj().T @ S1 + S1 @ Y1.conj().T @ S2) + T_11 * Y2 + T_21 * Y1
    bS1 = AL @ S1 + S1 @ AR - 2.0 * (Y1 @ S2.conj().T @ Y2 + Y2 @ S2.conj().T @ Y1) + 0.5 * (S1 @ S2.conj().T @ S2 + S2 @ S2.conj().T @ S1) + TS_11 * S1 + TS_12 * S2
    bS2 = AL @ S2 + S2 @ AR - 2.0 * (Y2 @ S1.conj().T @ Y1 + Y1 @ S1.conj().T @ Y2) + 0.5 * (S2 @ S1.conj().T @ S1 + S1 @ S1.conj().T @ S2) + TS_11 * S2 + TS_21 * S1
    Tr_f = float(np.real(np.trace(fR.conj().T @ fR)))
    bfR = (fR @ AR_dir + AR_dir.T @ fR) + 3.75 * (fR @ fR.conj().T @ fR) + 0.5 * Tr_f * fR
    return bY1, bY2, bS1, bS2, bfR


def solve_boltzmann_wr_2gen(M1: float, M2: float, K1_eff: float, K2_eff: float,
                            eps1: float, eps2: float, M_WR: float, g_R: float,
                            wr_scale: float = 1.0, z_max: float = 65.0,
                            z0: float = 0.05, zero_initial_N: bool = False) -> dict:
    r2 = M2 / M1
    H1 = 1.66 * math.sqrt(G_STAR) * (M1 ** 2) / M_PL
    gamma_wr_contact_z1 = wr_scale * (9.0 * 1.202056903159594 / (16.0 * (math.pi ** 3))) * (g_R ** 4) * (M1 ** 5 / (M_WR ** 4)) / H1

    def s_wr_fn(z: float) -> float:
        T_over_MWR = (M1 / z) / M_WR
        return (gamma_wr_contact_z1 / (z ** 4)) / ((1.0 + 9.0 * (T_over_MWR ** 2)) ** 2)

    def bessel_ratio(x: float) -> float:
        if x < 1e-4: return 0.5 * x
        if x > 100.0: return 1.0 - 1.5 / x
        return float(kn(1, x) / kn(2, x))

    def Neq(x: float) -> float:
        if x < 1e-4: return 1.0
        if x > 100.0: return 0.0
        return 0.5 * (x * x) * float(kn(2, x))

    def WID(K: float, r: float, z: float) -> float:
        x = r * z
        return 0.0 if x > 100.0 else 0.25 * K * (r ** 4) * (z ** 3) * float(kn(1, x))

    def rhs(z, y):
        n1, n2, nbl = y
        eq1, eq2 = Neq(z), Neq(r2 * z)
        D1 = K1_eff * z * bessel_ratio(z)
        D2 = K2_eff * (r2 ** 2) * z * bessel_ratio(r2 * z)
        S_wr = s_wr_fn(z)
        W1, W2 = WID(K1_eff, 1.0, z), WID(K2_eff, r2, z)
        W_wr = 0.5 * S_wr * (eq1 + eq2)
        return [-(D1 + S_wr) * (n1 - eq1), -(D2 + S_wr) * (n2 - eq2),
                -eps1 * D1 * (n1 - eq1) - eps2 * D2 * (n2 - eq2) - (W1 + W2 + W_wr) * nbl]

    y0 = [0.0, 0.0, 0.0] if zero_initial_N else [Neq(z0), Neq(r2 * z0), 0.0]
    sol = solve_ivp(rhs, [z0, z_max], y0, method="Radau", rtol=1e-9, atol=1e-13)
    _check(sol.success)
    nbl_f = float(sol.y[2, -1])
    return {"eta_B": ETA_B_PREFAC * nbl_f, "Gamma_WR_eff_over_H_z1": s_wr_fn(1.0)}


def compute_pilaftsis_underwood_eps(Ynu: np.ndarray, M1: float, M2: float):
    H = Ynu.conj().T @ Ynu
    h11, h22 = float(np.real(H[0, 0])), float(np.real(H[1, 1]))
    im_h12_sq = float(np.imag(H[0, 1] ** 2))
    Gam1, Gam2 = h11 * M1 / (8.0 * math.pi), h22 * M2 / (8.0 * math.pi)
    K1_eff = ((h11 * (V_H ** 2) / M1) * 1.0e9) / M_STAR_EV
    K2_eff = ((h22 * (V_H ** 2) / M2) * 1.0e9) / M_STAR_EV
    dM2 = M2 * M2 - M1 * M1
    eps1 = -(im_h12_sq / (h11 * h22)) * (M1 * dM2 * Gam2) / (dM2 * dM2 + (M1 * Gam2) ** 2)
    eps2 = -(im_h12_sq / (h11 * h22)) * (M2 * dM2 * Gam1) / (dM2 * dM2 + (M2 * Gam1) ** 2)
    _check(abs(eps1) <= 0.5 + 1e-12 and abs(eps2) <= 0.5 + 1e-12)
    return eps1, eps2, K1_eff, K2_eff, Gam1 / M1, Gam2 / M2


# ---------------------------------------------------------------------------
# 4. Exact Tree-Level Saxion Schur Decoupling & 14x14 Physical Mass Spectrum
# ---------------------------------------------------------------------------
def schur_decouple_saxion_17_to_12(c17: np.ndarray, alg16: dict) -> tuple[np.ndarray, float]:
    """Exact tree-level Schur-complement decoupling of radial saxion rho_sigma at mu = M_sigma:
      V_eff^(14)(B, D) = V^(16)(B, D, sigma=0) - (c7 tB + c8 nD + c12 Re det B + c16 Im det B)^2 / (4 c6).
    Verified on 100 random R^14 points to < 1e-14."""
    c = np.asarray(c17, dtype=np.float64).copy()
    c6, c7, c8, c12, c16 = float(c[6]), float(c[7]), float(c[8]), float(c[12]), float(c[16])
    _check(c6 > 0.0, f"Saxion quartic c6 must be positive for Schur decoupling: {c6}")
    c_out = c.copy()
    c_out[0] -= (c7 * c7 + 0.25 * (c12 * c12 + c16 * c16)) / (4.0 * c6)
    c_out[1] += (c12 * c12 + c16 * c16) / (16.0 * c6)
    c_out[2] -= (c8 * c8) / (4.0 * c6)
    c_out[4] -= (2.0 * c7 * c8) / (4.0 * c6)
    c_out[9] -= (2.0 * c7 * c12) / (4.0 * c6)
    c_out[10] -= (c12 * c12 - c16 * c16) / (8.0 * c6)
    c_out[11] -= (2.0 * c8 * c12) / (4.0 * c6)
    c_out[13] -= (2.0 * c7 * c16) / (4.0 * c6)
    c_out[14] -= (c12 * c16) / (4.0 * c6)
    c_out[15] -= (2.0 * c8 * c16) / (4.0 * c6)
    for idx_s in (6, 7, 8, 12, 16):
        c_out[idx_s] = 0.0

    # Verify exact algebraic identity on 100 random R^14 points:
    rng = np.random.default_rng(1877)
    eval_17 = alg16["eval_17"]
    max_err = 0.0
    for _ in range(100):
        p14 = rng.normal(size=14) * 0.8
        p16 = np.zeros(16); p16[:14] = p14
        ev = eval_17(p16)
        v_eff_direct = float(np.dot(c, ev)) - ((c7 * math.sqrt(max(0.0, ev[0])) + c8 * math.sqrt(max(0.0, ev[2]))
                                                + c12 * (ev[9] / max(math.sqrt(max(0.0, ev[0])), 1e-30))
                                                + c16 * (ev[13] / max(math.sqrt(max(0.0, ev[0])), 1e-30))) ** 2) / (4.0 * c6)
        v_eff_formula = float(np.dot(c_out, ev))
        max_err = max(max_err, abs(v_eff_direct - v_eff_formula) / max(1.0, abs(v_eff_direct)))
    _check(max_err < 1e-13, f"Saxion Schur decoupling identity err: {max_err}")
    return c_out, max_err


def verify_physical_14x14_hessian_at_MI(c17_I: np.ndarray, tb: float, alg16: dict) -> dict:
    """Direct 14x14 analytical Hessian diagonalization at (B=0, Delta_R^0 = v_R/sqrt(2))
    including ALL 12 general non-U(1)_B CPV couplings, verifying 0 tachyons & exact spectrum."""
    c = [float(x) for x in c17_I]
    sb = tb / math.sqrt(1.0 + tb * tb); cb = 1.0 / math.sqrt(1.0 + tb * tb)
    cos2b = cb * cb - sb * sb
    mB2 = 0.5 * c[5] * sb * sb / cos2b - 0.5 * c[4]
    a_re = -0.5 * c[11] - c[5] * sb * cb / cos2b
    a_im = -0.5 * c[15]
    p_vac = np.zeros(16); p_vac[8] = 1.0  # Delta_R^0 = v_R / sqrt(2) (units v_R = 1)
    Hs = alg16["hess_17"](p_vac)
    H14 = sum(c[k] * Hs[k][:14, :14] for k in range(17))
    H14[:8, :8] += mB2 * np.eye(8) + a_re * alg16["M_re"] + a_im * alg16["M_im"]
    H14[8:14, 8:14] += -(c[2] + c[3]) * np.eye(6)
    eigs = np.sort(np.linalg.eigvalsh(H14))
    n_zero = int(np.sum(np.abs(eigs) < 1e-12))
    m_perp2_an = c[5] / (2.0 * cos2b)
    m_pp2_an = -c[3]
    m_rad2_an = 2.0 * (c[2] + c[3])
    expected = np.sort(np.array([0.0] * 7 + [m_perp2_an] * 4 + [m_pp2_an] * 2 + [m_rad2_an]))
    spec_err = float(np.max(np.abs(eigs - expected)))
    eh_14 = np.zeros(14, dtype=np.float64); eh_14[0] = sb; eh_14[6] = cb
    eh_zero_err = float(np.linalg.norm(H14 @ eh_14))
    _check(n_zero == 7 and m_perp2_an > 0.0 and m_pp2_an > 0.0 and m_rad2_an > 0.0)
    _check(spec_err < 1e-12 and eh_zero_err < 1e-12, f"14x14 physical Hessian mismatch: spec={spec_err}, eh={eh_zero_err}")
    return {
        "n_zero_modes_4Higgs_plus_3Goldstones": n_zero,
        "m2_Hperp_4_over_vR2": _num(m_perp2_an, 6),
        "m2_DelPP_2_over_vR2": _num(m_pp2_an, 6),
        "m2_radial_1_over_vR2": _num(m_rad2_an, 6),
        "hessian_vs_analytic_max_err": _num(spec_err, 4),
        "eh_zero_mode_norm": _num(eh_zero_err, 4),
        "tachyon_free": True,
    }


# ---------------------------------------------------------------------------
# 5. Complete Single-Benchmark Pipeline (U1_PURE6SYM, U2_WH_DEFORM, Sensitivity)
# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    print("=== PAPER XVIII SCRIPT 3: UNIFIED 205-SCALAR + 10_F + NON-U(1)_B SINGLE BENCHMARK ===")
    _check(SCRIPT1_JSON.exists(), f"Run Script 1 first: missing {SCRIPT1_JSON}")
    s1_data = json.loads(SCRIPT1_JSON.read_text(encoding="utf-8"))
    anchors = s1_data["theorem_2_2_direct_wh_hmc_measurements"]["exported_first_principles_anchors"]

    # 1. Build Exact 205-Scalar 60-Coupling Algebra + 63-Block S^204 SOS + Exact 17-Coupling Algebra:
    alg205 = Exact205Algebra()
    sos205 = EquivariantSOSCertifier205(alg205)
    alg16 = s2.build_general_16_algebra()
    print(f"  [205-Sc 60-c Algebra] H65 FD={alg205.hess65_fd_err:.2e}, inv={alg205.gauge_inv_err:.2e}, "
          f"S60={alg205.S_closure:.2e}, G60={alg205.G_closure:.2e}, CW205={alg205.cw_205_err:.2e}")
    print(f"  [63-Block S^204 SOS] blocks={sos205.n_blocks}, gram_vars={sos205.n_gram}, "
          f"200pt oos_id={sos205.out_of_sample_id_res:.2e}, oos_norm={sos205.out_of_sample_norm_res:.2e}")

    # Unified single benchmark physical coordinates (ONE point for ALL sectors!):
    LG_MI = 9.430
    V_SIGMA = 9.0e11  # GeV (Decoupled-DM PQ scale: 100% cold DM at theta_i=1 in PDG 2024 Eq. 90.22 harmonic limit)
    M_SIGMA = V_SIGMA / math.sqrt(2.0)  # 6.36396e11 GeV
    TAN_BETA = 2.5
    ALPHA_DEG = 54.0
    M_R1 = 6.0e7
    M_R3 = 2.5e9
    LAM_H1_UV, LAM_H2_UV, LAM_HP_UV = 0.18, 0.10, 0.12
    LAM_SIG_UV, LAM_SIGP_UV = 0.28, 0.05
    RHO_DET_UV = 3.60
    LAM_DIFF_UV = 0.68

    # 2. Exact 2-Loop Gauge Unification & Coupled SO(10) 10_F Yukawa Splitting (M_6 > M_4):
    u_base = solve_unification_4scale(LG_MI, M_SIGMA)
    tI, tS, tC, tX, gX = u_base["tI"], math.log(M_SIGMA), u_base["tC"], u_base["tX"], u_base["gX"]
    sol_g4_b = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_422_205_10F + K2 * (g ** 3) * (B2_422_205_10F @ (g * g)),
                         [tX, tC], [gX, gX, gX], dense_output=True, rtol=1e-11, atol=1e-13)
    g4C, gLC, gRC = [float(x) for x in sol_g4_b.sol(tC)]
    sol_g3_hi_b = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_3221_10F + K2 * (g ** 3) * (B2_3221_10F @ (g * g)),
                            [tC, tS], [g4C, gLC, gRC, g4C], dense_output=True, rtol=1e-11, atol=1e-13)
    sol_g3_lo_b = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_3221_14 + K2 * (g ** 3) * (B2_3221_14 @ (g * g)),
                            [tS, tI], sol_g3_hi_b.y[:, -1], dense_output=True, rtol=1e-11, atol=1e-13)

    # Solve single SO(10) boundary y_sigma(M_X) -> exact split (y_sig6(M_sigma), y_sig4(M_sigma)) with geom mean = 1.0:
    def run_ysig_down(yX: float):
        def rhs_y4(t, y):
            y6, y4 = y
            g4, gL, gR = sol_g4_b.sol(t)
            return [K1 * y6 * (4.0 * y6 * y6 + 2.0 * y4 * y4 - 15.0 * g4 * g4),
                    K1 * y4 * (3.0 * y6 * y6 + 3.0 * y4 * y4 - 4.5 * (gL * gL + gR * gR))]
        s_y4 = solve_ivp(rhs_y4, [tX, tC], [yX, yX], dense_output=True, rtol=1e-11, atol=1e-13)
        def rhs_y3(t, y):
            y6, y4 = y
            g3, gL, gR, gBL = sol_g3_hi_b.sol(t)
            return [K1 * y6 * (4.0 * y6 * y6 + 2.0 * y4 * y4 - 8.0 * g3 * g3 - gBL * gBL),
                    K1 * y4 * (3.0 * y6 * y6 + 3.0 * y4 * y4 - 4.5 * (gL * gL + gR * gR))]
        s_y3 = solve_ivp(rhs_y3, [tC, tS], s_y4.y[:, -1], dense_output=True, rtol=1e-11, atol=1e-13)
        y6_S, y4_S = [float(x) for x in s_y3.y[:, -1]]
        return y6_S, y4_S, s_y4, s_y3

    y_sig_X_star = float(brentq(lambda yx: (run_ysig_down(yx)[0] ** 0.6) * (run_ysig_down(yx)[1] ** 0.4) - 1.0, 0.40, 2.20, xtol=1e-10))
    _check(y_sig_X_star < math.sqrt(4.0 * math.pi))
    y6_S, y4_S, sol_ysig_4, sol_ysig_3 = run_ysig_down(y_sig_X_star)
    M_6F_phys = y6_S * M_SIGMA
    M_4F_phys = y4_S * M_SIGMA
    _check(M_6F_phys > M_4F_phys > 4.0e11)  # QCD running automatically makes colored 6_F heavier than 4_F!
    u_split = solve_unification_4scale(LG_MI, M_4F_phys, M_6F_phys)
    split_MC_rel = abs(u_split["MC"] - u_base["MC"]) / u_base["MC"]
    split_MX_rel = abs(u_split["MX"] - u_base["MX"]) / u_base["MX"]
    print(f"  [Gauge + 10_F] M_I={u_base['MI']:.3e}, M_4F={M_4F_phys:.3e}, M_6F={M_6F_phys:.3e}, "
          f"M_C={u_base['MC']:.3e}, M_X={u_base['MX']:.3e}, tau_p/SK={u_base['tau_p_over_SK']:.1f}x "
          f"(split dMC={split_MC_rel:.2e}, dMX={split_MX_rel:.2e})")

    # 3. Exact 3-Gen 19-Observable Flavor Reconstruction + Matrix Yukawa RGEs + Signed W_R Leptogenesis:
    ca, sa = math.cos(math.radians(ALPHA_DEG)), math.sin(math.radians(ALPHA_DEG))
    sb = TAN_BETA / math.sqrt(1.0 + TAN_BETA * TAN_BETA); cb = 1.0 / math.sqrt(1.0 + TAN_BETA * TAN_BETA)
    det_b = sb * sb - cb * cb
    v_R_base = math.sqrt(2.0) * u_base["MI"] / u_base["gR_I"]
    mu_I, md_I, me_I, Vckm_I = run_sm_3x3_yukawas_to_MI(u_base["MI"], u_base["sol_sm"])
    Upmns_t = build_pmns_matrix()
    m1_eV = 0.0020
    mnu_t = np.array([m1_eV, math.sqrt(m1_eV ** 2 + NUFIT6_DM2_21), math.sqrt(m1_eV ** 2 + NUFIT6_DM2_31)]) * 1e-9

    def rot_c(i, j, z):
        R = np.eye(3, dtype=np.complex128); c, s = np.cos(z), np.sin(z)
        R[i, i] = c; R[j, j] = c; R[i, j] = s; R[j, i] = -s; return R
    R_ci = rot_c(0, 1, 0.55 - 0.30j) @ rot_c(1, 2, 0.20 - 0.05j)

    # First fit delta_res for exact Planck eta_B = +6.12e-10 (ZERO sign flip!), then plug that exact delta_res into MR_diag!
    def build_flavor_and_lepto(delta_res_val: float):
        MR_diag = np.array([M_R1, M_R1 * (1.0 + delta_res_val), M_R3], dtype=np.float64)
        MD_I = 1j * (Upmns_t.conj() @ np.diag(np.sqrt(mnu_t)) @ R_ci.T @ np.diag(np.sqrt(MR_diag)))
        return MR_diag, MD_I

    def eval_lepto_delta(lg_delta: float, wr_scale: float = 1.0, z0: float = 0.05, zero_N: bool = False):
        d_v = 10.0 ** lg_delta
        MR_d, MD_i = build_flavor_and_lepto(d_v)
        eps1, eps2, K1_e, K2_e, g1m, g2m = compute_pilaftsis_underwood_eps(MD_i / V_H, MR_d[0], MR_d[1])
        sol = solve_boltzmann_wr_2gen(MR_d[0], MR_d[1], K1_e, K2_e, eps1, eps2, u_base["MI"], u_base["gR_I"],
                                      wr_scale=wr_scale, z0=z0, zero_initial_N=zero_N)
        return sol["eta_B"], eps1, eps2, K1_e, K2_e, g1m, g2m, sol

    grid_ld = np.linspace(-8.0, -2.5, 25)
    vals_ld = [eval_lepto_delta(float(x))[0] - ETA_B_OBS for x in grid_ld]
    ld_star = None
    for i in range(len(grid_ld) - 2, -1, -1):
        if vals_ld[i] * vals_ld[i + 1] <= 0.0:
            ld_star = float(brentq(lambda x: eval_lepto_delta(x)[0] - ETA_B_OBS, grid_ld[i], grid_ld[i + 1], xtol=1e-10))
            break
    _check(ld_star is not None)
    delta_res_star = 10.0 ** ld_star
    eta_star, eps1_s, eps2_s, K1_s, K2_s, g1m_s, g2m_s, sol_lepto = eval_lepto_delta(ld_star)
    eta_nowr = eval_lepto_delta(ld_star, wr_scale=0.0)[0]
    eta_z1p2_zero = eval_lepto_delta(ld_star, z0=1.2, zero_N=True)[0]
    eta_TRH1e9_zero = eval_lepto_delta(ld_star, z0=0.06, zero_N=True)[0]
    _check(eps1_s < 0.0 and eps2_s < 0.0 and abs(eta_star - ETA_B_OBS) / ETA_B_OBS < 1e-6)

    MR_diag, MD_I = build_flavor_and_lepto(delta_res_star)
    fR_I = np.diag(MR_diag / (v_R_base / math.sqrt(2.0))).astype(np.complex128)
    Mu_I = np.diag(mu_I).astype(np.complex128); Md_I = Vckm_I @ np.diag(md_I); Me_I = np.diag(me_I).astype(np.complex128)
    Yq_I = (sb * Mu_I - cb * Md_I) / (V_H * det_b)
    Ytq_I = (-cb * Mu_I + sb * Md_I) / (V_H * det_b)
    Yl_I = (sb * MD_I - cb * Me_I) / (V_H * det_b)
    Ytl_I = (-cb * MD_I + sb * Me_I) / (V_H * det_b)

    # Verify all 19 observables reconstructed to < 1e-11:
    su_r, sd_r, V_r = extract_ckm_and_masses(V_H * (sb * Yq_I + cb * Ytq_I), V_H * (cb * Yq_I + sb * Ytq_I))
    MD_rec = V_H * (sb * Yl_I + cb * Ytl_I)
    se_r, mnu_r, pmns_r = extract_pmns_and_mnu(V_H * (cb * Yl_I + sb * Ytl_I), -(MD_rec @ np.diag(1.0 / MR_diag) @ MD_rec.T))
    max_mass_rel_err = max(
        float(np.max(np.abs(su_r - mu_I) / mu_I)),
        float(np.max(np.abs(sd_r - md_I) / md_I)),
        float(np.max(np.abs(se_r - me_I) / me_I)),
        float(np.max(np.abs(mnu_r - mnu_t) / mnu_t)),
    )
    def _jarlskog(V):
        return float(np.imag(V[0, 1] * V[1, 2] * V[0, 2].conj() * V[1, 1].conj()))
    ckm_J_err = abs(_jarlskog(V_r) - _jarlskog(Vckm_I))
    max_mix_abs_err = max(
        float(np.max(np.abs(np.abs(V_r) - np.abs(Vckm_I)))),
        ckm_J_err,
        float(np.max(np.abs(pmns_r["U_abs"] - np.abs(Upmns_t)))),
        abs(pmns_r["sin_dCP"] - math.sin(math.radians(NUFIT6_DCP_DEG))),
    )
    _check(max_mass_rel_err < 1e-11 and max_mix_abs_err < 1e-11)

    def pack5(M1, M2, M3, M4, M5):
        arr = np.concatenate([M.ravel() for M in (M1, M2, M3, M4, M5)])
        return np.concatenate([arr.real, arr.imag])
    def unpack5(v):
        c = v[:45] + 1j * v[45:]
        return tuple(c[9 * k:9 * (k + 1)].reshape(3, 3) for k in range(5))

    def g3_at_base(t):
        return sol_g3_hi_b.sol(t) if t >= tS else sol_g3_lo_b.sol(t)

    def rhs3_y(t, v):
        Yq, Ytq, Yl, Ytl, fR = unpack5(v)
        g3, gL, gR, gBL = g3_at_base(t)
        bYq, bYtq, bYl, bYtl, bfR = yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR)
        cg_q = 8.0 * g3 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2 + 0.25 * gBL ** 2
        cg_l = 2.25 * gL ** 2 + 2.25 * gR ** 2 + 2.25 * gBL ** 2
        cg_f = 4.5 * gR ** 2 + 2.25 * gBL ** 2
        return K1 * pack5(bYq - cg_q * Yq, bYtq - cg_q * Ytq, bYl - cg_l * Yl, bYtl - cg_l * Ytl, bfR - cg_f * fR)

    sy3 = solve_ivp(rhs3_y, [tI, tC], pack5(Yq_I, Ytq_I, Yl_I, Ytl_I, fR_I), method="Radau", dense_output=True, rtol=1e-10, atol=1e-13)
    _check(sy3.success)
    Yq_C, Ytq_C, Yl_C, Ytl_C, fR_C = unpack5(sy3.y[:, -1])
    Y1_C = 0.25 * (3.0 * Yq_C + Yl_C) / ca; S1_C = (0.5 * math.sqrt(3.0)) * (Yq_C - Yl_C) / sa
    Y2_C = 0.25 * (3.0 * Ytq_C + Ytl_C) / ca; S2_C = (0.5 * math.sqrt(3.0)) * (Ytq_C - Ytl_C) / sa

    def rhs4_y(t, v):
        Y1, Y2, S1, S2, fR = unpack5(v)
        g4, gL, gR = sol_g4_b.sol(t)
        bY1, bY2, bS1, bS2, bfR = yukawa_beta_422_exact_mat(Y1, Y2, S1, S2, fR)
        gY = 11.25 * g4 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2; gF = 11.25 * g4 ** 2 + 4.5 * gR ** 2
        return K1 * pack5(bY1 - gY * Y1, bY2 - gY * Y2, bS1 - gY * S1, bS2 - gY * S2, bfR - gF * fR)

    sy4 = solve_ivp(rhs4_y, [tC, tX], pack5(Y1_C, Y2_C, S1_C, S2_C, fR_C), method="Radau", dense_output=True, rtol=1e-10, atol=1e-13)
    _check(sy4.success)
    Y1_X, Y2_X, S1_X, S2_X, fR_X = unpack5(sy4.y[:, -1])

    traj_max_sv = 0.0
    for tv in np.linspace(tI, tC, 200):
        traj_max_sv = max(traj_max_sv, max(float(np.max(np.linalg.svd(M, compute_uv=False))) for M in unpack5(sy3.sol(float(tv)))))
    for tv in np.linspace(tC, tX, 200):
        traj_max_sv = max(traj_max_sv, max(float(np.max(np.linalg.svd(M, compute_uv=False))) for M in unpack5(sy4.sol(float(tv)))))
    _check(traj_max_sv < math.sqrt(4.0 * math.pi))
    print(f"  [Flavor + Lepto] 19-obs err={max(max_mass_rel_err, max_mix_abs_err):.2e}, "
          f"max_sv={traj_max_sv:.4f} < {math.sqrt(4*math.pi):.4f}, delta_res={delta_res_star:.4e}, eta_B={eta_star:+.3e}")

    # 4. Exact Linear Map M_60_to_17 (205-sc -> 16-sc at M_C) + Upper-Interval [M_C, M_X] Non-U(1)_B Drift:
    idx_phi = list(range(0, 8))
    idx_sig1 = list(range(8 + 14 * 8, 8 + 15 * 8))
    idx_del1 = list(range(128 + 54, 128 + 60))
    idx_pq = [203, 204]
    A_on_16 = np.zeros((len(alg16["pts"]), 60), dtype=np.float64)
    for n, p16 in enumerate(alg16["pts"]):
        p205 = np.zeros(205)
        p205[idx_phi] = ca * p16[:8]
        p205[idx_sig1] = sa * p16[:8]
        p205[idx_del1] = p16[8:14]
        p205[idx_pq] = p16[14:16]
        A_on_16[n] = alg205.hess_eng.eval_values_65(p205)[alg205.kept_idx]
    M_60_to_17 = alg16["A_pinv"] @ A_on_16
    m60_17_err = float(np.max(np.abs(alg16["A_f"] @ M_60_to_17 - A_on_16)) / np.max(np.abs(A_on_16)))
    _check(m60_17_err < 1e-13)
    # Verify exact single-irrep O_det^(35bar, 1_R) projection onto Delta_R^(1) is [0, 0, +1/2, -1/2, 0, ...]:
    proj_35 = M_60_to_17 @ alg205.c_holo1R
    exp_35 = np.zeros(17); exp_35[2] = 0.5; exp_35[3] = -0.5
    _check(float(np.max(np.abs(proj_35 - exp_35))) < 1e-13)

    # Exact tree-level H_15 radial Schur-complement threshold matching at M_C:
    p205_h1 = np.zeros(205, dtype=np.float64); p205_h1[202] = 1.0
    v60_h1 = alg205.hess_eng.eval_values_65(p205_h1)[alg205.kept_idx]
    A_on_16_h_portal = np.zeros((len(alg16["pts"]), 60), dtype=np.float64)
    for n, p16 in enumerate(alg16["pts"]):
        p205_p = np.zeros(205, dtype=np.float64)
        p205_p[idx_phi] = ca * p16[:8]
        p205_p[idx_sig1] = sa * p16[:8]
        p205_p[idx_del1] = p16[8:14]
        p205_p[idx_pq] = p16[14:16]
        p205_p[202] = 1.0
        vp = alg205.hess_eng.eval_values_65(p205_p)[alg205.kept_idx]
        p205_m = p205_p.copy(); p205_m[202] = -1.0
        vm = alg205.hess_eng.eval_values_65(p205_m)[alg205.kept_idx]
        _check(float(np.max(np.abs(vp - vm))) < 1e-13)
        A_on_16_h_portal[n] = vp - A_on_16[n] - v60_h1
    idx_H4_1_g = alg205.names.index("H4_1")
    idx_H4_2_g = alg205.names.index("H4_2")

    def compute_h15_radial_schur_shift(c60_C: np.ndarray, k3: float = 0.50) -> tuple[np.ndarray, dict, float]:
        h15_vac = analyze_h15_orbit_vacuum(alg205.hess_eng, float(c60_C[idx_H4_1_g]), float(c60_C[idx_H4_2_g]), k3)
        m2_rad_raw = float(h15_vac["_raw_m2_radial_over_vC2"])
        L_vals = A_on_16_h_portal @ c60_C
        dv_vals = -(2.0 / m2_rad_raw) * (L_vals ** 2)
        dc17_h15 = alg16["A_pinv"] @ dv_vals
        # Independent 100-point finite-difference check of -(dV_portal/dh)^2 / (2 d^2 V_H15 / dh^2) directly from eval_values_65:
        l1_c, l2_c = float(c60_C[idx_H4_1_g]), float(c60_C[idx_H4_2_g])
        mu2_c = 4.0 * (l1_c + (7.0 / 12.0) * l2_c) - k3 / math.sqrt(3.0)
        dh_2 = 1e-4
        dh = 1e-5
        def _V_h15_pure(hv: float) -> float:
            return -0.5 * mu2_c * (hv ** 2) - (k3 / (3.0 * math.sqrt(3.0))) * (hv ** 3) + (l1_c + (7.0 / 12.0) * l2_c) * (hv ** 4)
        d2V_fd = (_V_h15_pure(1.0 + dh_2) - 2.0 * _V_h15_pure(1.0) + _V_h15_pure(1.0 - dh_2)) / (dh_2 * dh_2)
        _check(abs(d2V_fd - m2_rad_raw) / m2_rad_raw < 1e-7)
        rng_h = np.random.default_rng(185515)
        max_fd_schur_err = 0.0
        for _ in range(100):
            p16 = rng_h.normal(size=16) * 0.45
            p205_0 = np.zeros(205, dtype=np.float64)
            p205_0[:8] = ca * p16[:8]; p205_0[8 + 14 * 8:8 + 15 * 8] = sa * p16[:8]
            p205_0[128 + 54:128 + 60] = p16[8:14]; p205_0[203:205] = p16[14:16]
            p205_p = p205_0.copy(); p205_p[202] = 1.0 + dh
            p205_m = p205_0.copy(); p205_m[202] = 1.0 - dh
            vp = float(alg205.hess_eng.eval_values_65(p205_p)[alg205.kept_idx] @ c60_C) - (l1_c + (7.0 / 12.0) * l2_c) * ((1.0 + dh) ** 4)
            vm = float(alg205.hess_eng.eval_values_65(p205_m)[alg205.kept_idx] @ c60_C) - (l1_c + (7.0 / 12.0) * l2_c) * ((1.0 - dh) ** 4)
            dV_portal_dh = (vp - vm) / (2.0 * dh)
            dv_fd = -(dV_portal_dh ** 2) / (2.0 * d2V_fd)
            dv_fit = float(np.dot(dc17_h15, alg16["eval_17"](p16)))
            max_fd_schur_err = max(max_fd_schur_err, abs(dv_fd - dv_fit) / max(1e-12, abs(dv_fd)))
        _check(max_fd_schur_err < 1e-7, f"H15 independent FD Schur err too large: {max_fd_schur_err}")
        h15_vac_pub = {k: v for k, v in h15_vac.items() if not k.startswith("_")}
        return dc17_h15, h15_vac_pub, max_fd_schur_err

    eps2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
    Ms = alg16["Ms"]; D3 = alg16["D3"]

    # Exact upper-theory separate Phi and Sigma off-diagonal wavefunction operators (60 -> 17):
    # In unbroken G_422 on [M_C, M_X], Phi(1,2,2) couples ONLY to (Y1, Y2) and Sigma(15,2,2) ONLY to (S1, S2)
    # (zero Phi-Sigma mixing by SU(4)_C Schur's lemma). Act on Phi and Sigma SEPARATELY before projecting to B!
    R_re = np.zeros((8, 8)); R_im = np.zeros((8, 8))
    for q_idx in range(8):
        Bt_q = eps2 @ Ms[q_idx].conj() @ eps2.T
        for p_idx in range(8):
            R_re[p_idx, q_idx] = 2.0 * float(np.real(np.vdot(Ms[p_idx].ravel(), Bt_q.ravel())))
            R_im[p_idx, q_idx] = 2.0 * float(np.real(np.vdot(Ms[p_idx].ravel(), (1j * Bt_q).ravel())))
    n_pts16 = len(alg16["pts"])
    L_re_Phi_v = np.zeros((n_pts16, 60), dtype=np.float64)
    L_im_Phi_v = np.zeros((n_pts16, 60), dtype=np.float64)
    L_re_Sig_v = np.zeros((n_pts16, 60), dtype=np.float64)
    L_im_Sig_v = np.zeros((n_pts16, 60), dtype=np.float64)
    for n, p16 in enumerate(alg16["pts"]):
        p205 = np.zeros(205, dtype=np.float64)
        p205[idx_phi] = ca * p16[:8]
        p205[idx_sig1] = sa * p16[:8]
        p205[idx_del1] = p16[8:14]
        p205[idx_pq] = p16[14:16]
        H60 = alg205.hess_eng.eval_hessians_65(p205, alg205.kept_idx)
        G60 = np.array([(H @ p205) / 3.0 for H in H60], dtype=np.float64)
        L_re_Phi_v[n] = G60[:, idx_phi] @ (R_re @ p205[idx_phi])
        L_im_Phi_v[n] = G60[:, idx_phi] @ (R_im @ p205[idx_phi])
        L_re_Sig_v[n] = G60[:, idx_sig1] @ (R_re @ p205[idx_sig1])
        L_im_Sig_v[n] = G60[:, idx_sig1] @ (R_im @ p205[idx_sig1])
    L_re_Phi_60to17 = alg16["A_pinv"] @ L_re_Phi_v
    L_im_Phi_60to17 = alg16["A_pinv"] @ L_im_Phi_v
    L_re_Sig_60to17 = alg16["A_pinv"] @ L_re_Sig_v
    L_im_Sig_60to17 = alg16["A_pinv"] @ L_im_Sig_v
    for mat_L, val_L in [(L_re_Phi_60to17, L_re_Phi_v), (L_im_Phi_60to17, L_im_Phi_v),
                         (L_re_Sig_60to17, L_re_Sig_v), (L_im_Sig_60to17, L_im_Sig_v)]:
        _check(float(np.max(np.abs(alg16["A_f"] @ mat_L - val_L)) / max(float(np.max(np.abs(val_L))), 1e-30)) < 1e-12)
    # Exact chain-rule sum identity: L_Phi + L_Sig == L_light @ M_60_to_17:
    sum_id_err = max(
        float(np.max(np.abs((L_re_Phi_60to17 + L_re_Sig_60to17) - alg16["L_re"] @ M_60_to_17))),
        float(np.max(np.abs((L_im_Phi_60to17 + L_im_Sig_60to17) - alg16["L_im"] @ M_60_to_17))),
    )
    _check(sum_id_err < 1e-12, f"Phi+Sig wavefunction sum identity failed: {sum_id_err}")
    # Exact zero-leakage counterexample assertions: pure-Phi quartics (deg_Sig==0) have zero Sigma drift, and vice versa!
    no_sig_mask = (alg205.degs[:, 1] == 0)
    no_phi_mask = (alg205.degs[:, 0] == 0)
    zero_leak_err = max(
        float(np.max(np.abs(L_re_Sig_60to17[:, no_sig_mask]))),
        float(np.max(np.abs(L_im_Sig_60to17[:, no_sig_mask]))),
        float(np.max(np.abs(L_re_Phi_60to17[:, no_phi_mask]))),
        float(np.max(np.abs(L_im_Phi_60to17[:, no_phi_mask]))),
    )
    _check(zero_leak_err < 1e-13, f"Phi/Sig zero-leakage counterexample failed: {zero_leak_err}")

    def compute_upper_nonu1b_drift(sy4_s, u_o, sc_up_sol=None):
        tC_o, tX_o, gX_o = u_o["tC"], u_o["tX"], u_o["gX"]
        t4_grid = np.linspace(tC_o, tX_o, 25)
        beta_nonu1b_4 = np.zeros((25, 17), dtype=np.float64)
        for idx_t, tv in enumerate(t4_grid):
            Y1, Y2, S1, S2, fR = unpack5(sy4_s.sol(float(tv)))
            Yq_e = ca * Y1 + (sa / (2.0 * math.sqrt(3.0))) * S1
            Ytq_e = ca * Y2 + (sa / (2.0 * math.sqrt(3.0))) * S2
            Yl_e = ca * Y1 - (0.5 * math.sqrt(3.0) * sa) * S1
            Ytl_e = ca * Y2 - (0.5 * math.sqrt(3.0) * sa) * S2
            fb_e, _ = alg16["fermion_box"](Yq_e, Ytq_e, Yl_e, Ytl_e, fR, 0.0)
            b_tot = fb_e.copy()
            if sc_up_sol is not None:
                c60_t = sc_up_sol(float(tv))
                tbt_Phi = 8.0 * np.trace(Y2.conj().T @ Y1)
                tbt_Sig = 2.0 * np.trace(S2.conj().T @ S1)
                b_tot += (float(tbt_Phi.real) * (L_re_Phi_60to17 @ c60_t)
                          - float(tbt_Phi.imag) * (L_im_Phi_60to17 @ c60_t)
                          + float(tbt_Sig.real) * (L_re_Sig_60to17 @ c60_t)
                          - float(tbt_Sig.imag) * (L_im_Sig_60to17 @ c60_t))
            beta_nonu1b_4[idx_t] = b_tot
        dc_rge = np.zeros(17, dtype=np.float64)
        dc_rge[9:] = -K1 * np.trapezoid(beta_nonu1b_4[:, 9:], t4_grid, axis=0)

        Y1Xo, Y2Xo, S1Xo, S2Xo, fRXo = unpack5(sy4_s.sol(float(tX_o)))
        Yq_X_eff = ca * Y1Xo + (sa / (2.0 * math.sqrt(3.0))) * S1Xo
        Ytq_X_eff = ca * Y2Xo + (sa / (2.0 * math.sqrt(3.0))) * S2Xo
        Yl_X_eff = ca * Y1Xo - (0.5 * math.sqrt(3.0) * sa) * S1Xo
        Ytl_X_eff = ca * Y2Xo - (0.5 * math.sqrt(3.0) * sa) * S2Xo
        Mq_X_b = [np.kron(Ms[a], Yq_X_eff) + np.kron(eps2 @ Ms[a].conj() @ eps2.T, Ytq_X_eff) for a in range(8)]
        Ml_X_b = [np.kron(Ms[a], Yl_X_eff) + np.kron(eps2 @ Ms[a].conj() @ eps2.T, Ytl_X_eff) for a in range(8)]
        G8_X = np.array([[float(np.real(6.0 * np.vdot(Mq_X_b[a].ravel(), Mq_X_b[b].ravel())
                                        + 2.0 * np.vdot(Ml_X_b[a].ravel(), Ml_X_b[b].ravel())))
                          for b in range(8)] for a in range(8)])
        wGX, VGX = np.linalg.eigh(G8_X)
        C_can_X = math.sqrt(8.0) * gX_o * (VGX @ np.diag(1.0 / np.sqrt(wGX)) @ VGX.T)
        fR_sc_X = math.sqrt(8.0) * gX_o / math.sqrt(float(np.real(np.trace(fRXo.conj().T @ fRXo))))
        v_sp_X = np.zeros(len(alg16["pts"]))
        for n, p16 in enumerate(alg16["pts"]):
            pBo = C_can_X @ p16[:8]
            B = np.tensordot(pBo, Ms, axes=([0], [0])); Bt = eps2 @ B.conj() @ eps2.T
            D = np.tensordot(p16[8:14], D3, axes=([0], [0]))
            Mq = np.kron(B, Yq_X_eff) + np.kron(Bt, Ytq_X_eff)
            Aq = Mq.conj().T @ Mq
            Ml = np.kron(B, Yl_X_eff) + np.kron(Bt, Ytl_X_eff)
            Md = np.kron(D, fR_sc_X * fRXo)
            Wl = np.zeros((12, 12), dtype=np.complex128); Wl[:6, 6:] = Ml; Wl[6:, :6] = Ml.T; Wl[6:, 6:] = Md
            Al = Wl.conj().T @ Wl
            v_sp_X[n] = (1.0 / (8.0 * gX_o * gX_o)) * (6.0 * float(np.real(np.sum(Aq * Aq.T))) + float(np.real(np.sum(Al * Al.T))))
        c_sp_X = alg16["A_pinv"] @ v_sp_X
        dc_bc = np.zeros(17, dtype=np.float64)
        dc_bc[9:] = c_sp_X[9:]
        return dc_bc, dc_rge

    def _rank1_dominance(M):
        H = M.conj().T @ M
        tr1 = float(np.real(np.trace(H)))
        tr2 = float(np.real(np.trace(H @ H)))
        return tr2 / max(tr1 * tr1, 1e-30)
    upper_rank1_dom = {
        "Y1_at_MX_tr2_over_tr1sq": _num(_rank1_dominance(Y1_X), 6),
        "S1_at_MX_tr2_over_tr1sq": _num(_rank1_dominance(S1_X), 6),
        "fR_at_MX_tr2_over_tr1sq": _num(_rank1_dominance(fR_X), 6),
    }

    dc_nonu1b_MX_bc, dc_nonu1b_MC_rge_base = compute_upper_nonu1b_drift(sy4, u_base, sc_up_sol=None)
    print(f"  [Upper Non-U(1)_B Drift] max|c9..16(M_X bc)|={float(np.max(np.abs(dc_nonu1b_MX_bc[9:]))):.3e}, "
          f"max|dc9..16([MC,MX] fbox)|={float(np.max(np.abs(dc_nonu1b_MC_rge_base[9:]))):.3e}")

    def build_upper_3gen_fbox_table(sy4_s, tC_v: float, tX_v: float):
        tg = np.linspace(tC_v, tX_v, 13)
        fb_tab = np.zeros((len(tg), 60), dtype=np.float64)
        for idx_t, tv in enumerate(tg):
            Y1, Y2, S1, S2, fR = unpack5(sy4_s.sol(float(tv)))
            fb_tab[idx_t], err_fb = alg205.fermion_box_60_3gen(Y1, Y2, S1, S2, fR)
            _check(err_fb < 1e-12)
        return tg, fb_tab

    up_fb_base = build_upper_3gen_fbox_table(sy4, tC, tX)

    # Precompute interpolated 48-Weyl fermion-box and Gamma_8 tables on [M_I, M_C] for fast 17-c RGE:
    nB17 = np.array([4, 4, 0, 0, 2, 2, 0, 2, 0, 4, 4, 2, 2, 4, 4, 2, 2], dtype=float)
    nD17 = np.array([0, 0, 4, 4, 2, 2, 0, 0, 2, 0, 0, 2, 0, 0, 0, 2, 0], dtype=float)
    nS17 = np.array([0, 0, 0, 0, 0, 0, 4, 2, 2, 0, 0, 0, 2, 0, 0, 0, 2], dtype=float)
    nP60, nS60, nD60, nH60, nQ60 = [alg205.degs[:, k].astype(float) for k in range(5)]

    def build_lower_tables(sy3_sol, tI_v, tS_v, tC_v):
        t_hi = np.linspace(tS_v, tC_v, 32)
        t_lo = np.linspace(tI_v, tS_v, 24)
        def _tab(tg):
            nt = len(tg)
            fb = np.zeros((nt, 17)); tbb = np.zeros(nt); tbt_r = np.zeros(nt); tbt_i = np.zeros(nt); trf = np.zeros(nt)
            for idx_t, tv in enumerate(tg):
                Yq, Ytq, Yl, Ytl, fR = unpack5(sy3_sol.sol(float(tv)))
                fb[idx_t], _ = alg16["fermion_box"](Yq, Ytq, Yl, Ytl, fR, 0.0)
                tbb[idx_t] = float(np.real(3.0 * np.trace(Yq.conj().T @ Yq + Ytq.conj().T @ Ytq)
                                           + np.trace(Yl.conj().T @ Yl + Ytl.conj().T @ Ytl)))
                tbt = 2.0 * (3.0 * np.trace(Ytq.conj().T @ Yq) + np.trace(Ytl.conj().T @ Yl))
                tbt_r[idx_t] = float(tbt.real); tbt_i[idx_t] = float(tbt.imag)
                trf[idx_t] = float(np.real(np.trace(fR.conj().T @ fR)))
            return tg, fb, tbb, tbt_r, tbt_i, trf
        return _tab(t_hi), _tab(t_lo)

    tab_hi_base, tab_lo_base = build_lower_tables(sy3, tI, tS, tC)
    y1_eff_X = math.sqrt(float(np.real(np.trace(Y1_X.conj().T @ Y1_X + Y2_X.conj().T @ Y2_X))))
    s1_eff_X = math.sqrt(float(np.real(np.trace(S1_X.conj().T @ S1_X + S2_X.conj().T @ S2_X))))
    fr_eff_X = math.sqrt(float(np.real(np.trace(fR_X.conj().T @ fR_X))))

    def eval_full_4scale_tower(
        Xi_val: float, R_Z_val: float, lBD_val: float,
        rho_val: float = RHO_DET_UV, ld_val: float = LAM_DIFF_UV,
        inject_upper_nonu1b: bool = True,
        include_h15_schur: bool = True,
        u_obj=u_base, sol_g4=sol_g4_b, sol_g3_hi=sol_g3_hi_b, sol_g3_lo=sol_g3_lo_b,
        sy4_sol=sy4, sol_ys4=sol_ysig_4, sol_ys3=sol_ysig_3,
        tab_hi=tab_hi_base, tab_lo=tab_lo_base,
        up_fb_tab=up_fb_base,
        y1X=y1_eff_X, s1X=s1_eff_X, frX=fr_eff_X,
        dc_bc_nonu1b=dc_nonu1b_MX_bc,
    ):
        tI_v, tS_v, tC_v, tX_v, gX_v = u_obj["tI"], math.log(M_SIGMA), u_obj["tC"], u_obj["tX"], u_obj["gX"]
        c0_up = alg205.build_spectral_ic_205(
            y1X, s1X, frX, gX_v, Xi_val, R_Z_val,
            lam_H1=LAM_H1_UV, lam_H2=LAM_H2_UV, lam_HP=LAM_HP_UV,
            lam_sig=LAM_SIG_UV, lam_sigP=LAM_SIGP_UV,
            rho_det=rho_val, lam_BD_perp=lBD_val, lam_diff=ld_val,
        )

        # Segment A: [M_X -> M_C] exact 60-coupling 205-scalar RGE using ACTUAL running 3x3 flavor matrices!
        tg_up, fb_up_arr = up_fb_tab
        def rhs_up(t, c):
            g4, gL, gR = sol_g4.sol(t)
            Y1, Y2, S1, S2, fR = unpack5(sy4_sol.sol(t))
            y1 = math.sqrt(float(np.real(np.trace(Y1.conj().T @ Y1 + Y2.conj().T @ Y2))))
            s1 = math.sqrt(float(np.real(np.trace(S1.conj().T @ S1 + S2.conj().T @ S2))))
            fr = math.sqrt(float(np.real(np.trace(fR.conj().T @ fR))))
            y6, y4 = sol_ys4.sol(t)
            gv = np.array([g4 ** 4, gL ** 4, gR ** 4, g4 ** 2 * gL ** 2, g4 ** 2 * gR ** 2, gL ** 2 * gR ** 2])
            gam = (nP60 * (4.0 * y1 * y1 - 2.25 * (gL * gL + gR * gR))
                   + nS60 * (s1 * s1 - 12.0 * g4 * g4 - 2.25 * (gL * gL + gR * gR))
                   + nD60 * (0.5 * fr * fr - 13.5 * g4 * g4 - 6.0 * gR * gR)
                   + nH60 * (-12.0 * g4 * g4)
                   + nQ60 * (3.0 * y6 * y6 + 2.0 * y4 * y4))
            u_idx = (t - tg_up[0]) / (tg_up[-1] - tg_up[0]) * (len(tg_up) - 1)
            i0 = max(0, min(len(tg_up) - 2, int(u_idx))); w = u_idx - i0
            fbox = ((1.0 - w) * fb_up_arr[i0] + w * fb_up_arr[i0 + 1]).copy()
            fbox[55] -= (6.0 * (y6 ** 4) + 4.0 * (y4 ** 4))  # index 55 is Sig4 = |sigma|^4!
            return K1 * (np.einsum("kij,i,j->k", alg205.S, c, c) + alg205.G @ gv + gam * c + fbox)

        sc_up = solve_ivp(rhs_up, [tX_v, tC_v], c0_up, method="RK45", dense_output=True, rtol=1e-9, atol=1e-11)
        _check(sc_up.success and abs(float(sc_up.t[-1]) - tC_v) < 1e-9)
        c60_C = sc_up.y[:, -1]

        # Match at M_C -> exact 17-coupling general non-U(1)_B CPV 16-scalar EFT:
        c17_C_raw = M_60_to_17 @ c60_C
        dc17_h15, h15_vac, h15_schur_err = compute_h15_radial_schur_shift(c60_C, k3=0.50)
        c17_C = c17_C_raw + (dc17_h15 if include_h15_schur else 0.0)
        if inject_upper_nonu1b:
            _, dc_rge_full = compute_upper_nonu1b_drift(sy4_sol, u_obj, sc_up_sol=sc_up.sol)
            c17_C = c17_C + R_Z_val * dc_bc_nonu1b + dc_rge_full
        else:
            dc_rge_full = np.zeros(17, dtype=np.float64)

        def _interp(tab, tv):
            tg, fb, tbb, tbt_r, tbt_i, trf = tab
            u_idx = (tv - tg[0]) / (tg[-1] - tg[0]) * (len(tg) - 1)
            i0 = max(0, min(len(tg) - 2, int(u_idx))); w = u_idx - i0
            return ((1.0 - w) * fb[i0] + w * fb[i0 + 1],
                    (1.0 - w) * tbb[i0] + w * tbb[i0 + 1],
                    (1.0 - w) * tbt_r[i0] + w * tbt_r[i0 + 1],
                    (1.0 - w) * tbt_i[i0] + w * tbt_i[i0 + 1],
                    (1.0 - w) * trf[i0] + w * trf[i0 + 1])

        # Segment B: [M_C -> M_sigma+] exact 17-coupling general non-U(1)_B CPV 16-scalar RGE (with 10_F):
        def rhs_17_hi(t, c):
            g3, gL, gR, gBL = sol_g3_hi.sol(t)
            fb, tbb, tbt_r, tbt_i, trf = _interp(tab_hi, t)
            y6, y4 = sol_ys3.sol(t)
            fb_tot = fb.copy(); fb_tot[6] -= (6.0 * (y6 ** 4) + 4.0 * (y4 ** 4))
            gv = np.array([gL ** 4, gR ** 4, gBL ** 4, gL ** 2 * gR ** 2, gL ** 2 * gBL ** 2, gR ** 2 * gBL ** 2])
            gam_diag = nB17 * (tbb - 2.25 * (gL * gL + gR * gR)) + nD17 * (0.5 * trf - 6.0 * gR * gR - 4.5 * gBL * gBL) + nS17 * (3.0 * y6 * y6 + 2.0 * y4 * y4)
            gam_off = tbt_r * (alg16["L_re"] @ c) - tbt_i * (alg16["L_im"] @ c)
            return K1 * (np.einsum("kij,i,j->k", alg16["S17"], c, c) + alg16["G17"] @ gv + gam_diag * c + gam_off + fb_tot)

        sc_hi = solve_ivp(rhs_17_hi, [tC_v, tS_v], c17_C, method="RK45", dense_output=True, rtol=1e-9, atol=1e-11)
        _check(sc_hi.success and abs(float(sc_hi.t[-1]) - tS_v) < 1e-9)
        c17_Sp = sc_hi.y[:, -1]

        # Exact tree-level Schur-complement saxion decoupling at mu = M_sigma:
        c12_Sm, schur_err = schur_decouple_saxion_17_to_12(c17_Sp, alg16)

        # Segment C: [M_sigma- -> M_I] exact 12-coupling general non-U(1)_B CPV 14-scalar RGE (sigma & 10_F decoupled):
        def rhs_12_lo(t, c):
            g3, gL, gR, gBL = sol_g3_lo.sol(t)
            fb, tbb, tbt_r, tbt_i, trf = _interp(tab_lo, t)
            gv = np.array([gL ** 4, gR ** 4, gBL ** 4, gL ** 2 * gR ** 2, gL ** 2 * gBL ** 2, gR ** 2 * gBL ** 2])
            gam_diag = nB17 * (tbb - 2.25 * (gL * gL + gR * gR)) + nD17 * (0.5 * trf - 6.0 * gR * gR - 4.5 * gBL * gBL)
            gam_off = tbt_r * (alg16["L_re"] @ c) - tbt_i * (alg16["L_im"] @ c)
            dc = K1 * (np.einsum("kij,i,j->k", alg16["S17"], c, c) + alg16["G17"] @ gv + gam_diag * c + gam_off + fb)
            # Closed 12-coupling subalgebra: exact zero on sigma indices (6, 7, 8, 12, 16)
            for idx_s in (6, 7, 8, 12, 16):
                dc[idx_s] = 0.0
            return dc

        sc_lo = solve_ivp(rhs_12_lo, [tS_v, tI_v], c12_Sm, method="RK45", dense_output=True, rtol=1e-9, atol=1e-11)
        _check(sc_lo.success and abs(float(sc_lo.t[-1]) - tI_v) < 1e-9)
        c12_I = sc_lo.y[:, -1]

        # Exact tree-level SM Higgs matching at M_I (including ALL non-U(1)_B CPV terms):
        eh = np.zeros(16); eh[0] = sb; eh[6] = cb
        eD0 = np.zeros(16); eD0[8] = 1.0
        lH = 4.0 * float(np.dot(c12_I, alg16["eval_17"](eh)))
        ls = 4.0 * float(np.dot(c12_I, alg16["eval_17"](eD0)))
        lp = 4.0 * float(np.dot(c12_I, alg16["eval_17"](eh + eD0))) - lH - ls
        lsm = lH - (lp * lp) / (4.0 * ls)
        return {
            "lam_SM_matched": lsm, "lam_H": lH, "lam_s": ls, "lam_p": lp,
            "c60_X": c0_up, "c60_mid": sc_up.sol(0.5 * (tX_v + tC_v)), "c60_C": c60_C,
            "c17_C": c17_C, "c17_mid": sc_hi.sol(0.5 * (tC_v + tS_v)), "c17_Sp": c17_Sp,
            "c12_Sm": c12_Sm, "c12_mid": sc_lo.sol(0.5 * (tS_v + tI_v)), "c12_I": c12_I,
            "sc_hi": sc_hi, "sc_lo": sc_lo,
            "h15_vac": h15_vac, "h15_schur_err": h15_schur_err,
            "h15_schur_max_abs_dc": float(np.max(np.abs(dc17_h15))),
            "dc_rge_upper_max_abs": float(np.max(np.abs(dc_rge_full[9:]))),
            "schur_identity_err": schur_err,
        }

    def certify_benchmark(name: str, anchor_tag: str, Xi_val: float, R_Z_val: float,
                          full_sos: bool = True, dense_q: bool = False, u_obj=u_base, **kwargs) -> dict:
        lbd_grid = np.linspace(0.70, 1.65, 39)
        grid_runs = [eval_full_4scale_tower(Xi_val, R_Z_val, float(x), u_obj=u_obj, **kwargs) for x in lbd_grid]
        lbd_star = None
        for i in range(len(lbd_grid) - 2, -1, -1):
            r0, r1 = grid_runs[i], grid_runs[i + 1]
            # Require physical branch (lam_s > 0.05, lam_p < 0, no pole crossing) at BOTH endpoints:
            if r0["lam_s"] <= 0.05 or r1["lam_s"] <= 0.05 or r0["lam_p"] >= 0.0 or r1["lam_p"] >= 0.0:
                continue
            f0, f1 = r0["lam_SM_matched"] - u_obj["lamI"], r1["lam_SM_matched"] - u_obj["lamI"]
            if f0 * f1 <= 0.0 and abs(f0) < 0.5 and abs(f1) < 0.5:
                lbd_star = float(brentq(
                    lambda x: eval_full_4scale_tower(Xi_val, R_Z_val, x, u_obj=u_obj, **kwargs)["lam_SM_matched"] - u_obj["lamI"],
                    float(lbd_grid[i]), float(lbd_grid[i + 1]), xtol=1e-10, rtol=1e-10,
                ))
                break
        _check(lbd_star is not None, f"{name}: failed to bracket physical negative-portal lam_SM root")
        run = eval_full_4scale_tower(Xi_val, R_Z_val, lbd_star, u_obj=u_obj, **kwargs)
        _check(abs(run["lam_SM_matched"] - u_obj["lamI"]) < 1e-7)
        _check(run["lam_s"] > 0.05 and run["lam_p"] < 0.0, f"{name}: fitted root violates physical branch")

        # Certify 63-block S^204 SOS at M_X, midpoint, M_C:
        sos_slices = {}
        scales_sos = [("M_X", run["c60_X"]), ("mid_MC_MX", run["c60_mid"]), ("M_C", run["c60_C"])] if full_sos else [("M_C", run["c60_C"])]
        for lbl, vec in scales_sos:
            res_s = sos205.certify_slice(vec)
            _check(res_s["numerically_verified_with_rational_gram"], f"{name} S^204 SOS failed at {lbl}")
            sos_slices[lbl] = res_s

        h15_vac = run["h15_vac"]

        # Certify exact-rational Q_glob^(7) > 0 on [M_sigma+, M_C]:
        q7_slices = {}
        for lbl, vec in [("M_C", run["c17_C"]), ("mid_Msig_MC", run["c17_mid"]), ("M_sigma_plus", run["c17_Sp"])]:
            c7 = s2.certify_exact_6x6_and_7x7_global(vec, TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0)
            _check(c7["Q7_exact_rational_pd"], f"{name} Q7 rational PD failed at {lbl}")
            q7_slices[lbl] = {
                "Q7_exact_rational_pd": True,
                "Q7_min_rational_pivot": c7["Q7_min_rational_pivot"],
                "S15_BFB_lower_bound": c7["S15_cauchy_schwarz_exact_lower_bound"],
                "best_eta": c7["eta_chosen"],
            }

        # Certify exact-rational Q_glob^(6) > 0 on [M_I, M_sigma-] (including M_I!):
        q6_slices = {}
        for lbl, vec in [("M_sigma_minus", run["c12_Sm"]), ("mid_MI_Msig", run["c12_mid"]), ("M_I", run["c12_I"])]:
            # Set dummy c6=1.0 only to reuse certify_exact_6x6_and_7x7_global cleanly; Q6 does not depend on sigma!
            vec_q = vec.copy(); vec_q[6] = 1.0
            c6 = s2.certify_exact_6x6_and_7x7_global(vec_q, TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0)
            _check(c6["Q6_exact_rational_pd"], f"{name} Q6 rational PD failed at {lbl}")
            q6_slices[lbl] = {
                "Q6_exact_rational_pd": True,
                "Q6_min_rational_pivot": c6["Q6_min_rational_pivot"],
                "S13_BFB_lower_bound": c6["S13_cauchy_schwarz_exact_lower_bound"],
                "best_eta": c6["eta_chosen"],
            }

        # Optional 21-slice dense exact-rational verification on BOTH [M_sigma+, M_C] and [M_I, M_sigma-]:
        dense_info = None
        if dense_q:
            tS_v = math.log(M_SIGMA)
            q7_min_21 = 1e9
            for tv in np.linspace(tS_v, u_obj["tC"], 21):
                c7d = s2.certify_exact_6x6_and_7x7_global(run["sc_hi"].sol(float(tv)), TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0)
                _check(c7d["Q7_exact_rational_pd"], f"{name} dense Q7 failed at t={tv}")
                q7_min_21 = min(q7_min_21, float(c7d["Q7_min_rational_pivot"]))
            q6_min_21 = 1e9
            for tv in np.linspace(u_obj["tI"], tS_v, 21):
                vq = run["sc_lo"].sol(float(tv)).copy(); vq[6] = 1.0
                c6d = s2.certify_exact_6x6_and_7x7_global(vq, TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0)
                _check(c6d["Q6_exact_rational_pd"], f"{name} dense Q6 failed at t={tv}")
                q6_min_21 = min(q6_min_21, float(c6d["Q6_min_rational_pivot"]))
            dense_info = {"n_slices_each": 21, "Q7_min_piv_21": _num(q7_min_21, 5), "Q6_min_piv_21": _num(q6_min_21, 5)}

        # Direct 14x14 tachyon-free physical Hessian at M_I:
        hess14 = verify_physical_14x14_hessian_at_MI(run["c12_I"], TAN_BETA, alg16)

        # Quantify magic-line diagnostic, m_B^2 + m_12^2 > 0, f'' > 0, and upper-interval non-U(1)_B drift shift:
        cI = run["c12_I"]
        ls_v = float(cI[2] + cI[3]); lp_v = float(run["lam_p"])
        c2b_v = cb * cb - sb * sb
        m_sum_MI = -0.5 * lp_v - float(cI[5]) * (2.0 * sb * cb) * (1.0 - 2.0 * sb * cb) / (4.0 * c2b_v)
        fpp_MI = 4.0 * float(cI[1]) - (float(cI[5]) ** 2) / (2.0 * ls_v)
        _check(m_sum_MI > 0.0 and fpp_MI > 0.0)
        magic_lhs = float(cI[5] * lp_v)
        magic_rhs = float(4.0 * ls_v * cI[1] * (sb * sb - cb * cb))
        max_nonu1b_MI = float(np.max(np.abs(cI[9:])))
        c6_at_Msig = float(run["c17_Sp"][6])
        m_saxion_GeV = math.sqrt(2.0 * c6_at_Msig) * V_SIGMA

        # Check drift sensitivity (turning off upper-interval [M_C, M_X] non-U(1)_B injection):
        run_no_inj = eval_full_4scale_tower(Xi_val, R_Z_val, lbd_star, inject_upper_nonu1b=False, u_obj=u_obj, **kwargs)
        dlam_upper_drift = abs(run["lam_SM_matched"] - run_no_inj["lam_SM_matched"])

        print(f"  [{name:18s}] Xi={Xi_val:.4f} RZ={R_Z_val:.4f} | lBD*={lbd_star:.5f} | "
              f"SOS(MC)={sos_slices['M_C']['gamma_numerical_margin']:.5f} | "
              f"Q7(Ms+)={q7_slices['M_sigma_plus']['Q7_min_rational_pivot']:.5f} | "
              f"Q6(MI)={q6_slices['M_I']['Q6_min_rational_pivot']:.5f} | "
              f"lp={lp_v:+.4f} | max|c9..15|={max_nonu1b_MI:.4f} | dlam_up={dlam_upper_drift:.2e}")

        return {
            "name": name,
            "gravity_anchor_tag": anchor_tag,
            "lam_BD_perp_mode": "rematched_to_Mh",
            "gravity_inputs": {"Xi_entire": _num(Xi_val, 6), "R_Z": _num(R_Z_val, 6)},
            "uv_sos_couplings": {
                "rho_det": RHO_DET_UV, "lam_diff_kappa1": LAM_DIFF_UV, "lam_BD_perp_fitted": _num(lbd_star, 6),
                "H15_quartics": [LAM_H1_UV, LAM_H2_UV, LAM_HP_UV],
                "sigma_quartics": [LAM_SIG_UV, LAM_SIGP_UV],
            },
            "matched_MI_quartics": {
                "lam_SM_matched": _num(run["lam_SM_matched"], 6),
                "lam_SM_target": _num(u_obj["lamI"], 6),
                "lam_H": _num(run["lam_H"], 6),
                "lam_s": _num(run["lam_s"], 6),
                "lam_p": _num(run["lam_p"], 6),
                "mB2_plus_m12_2_over_vR2": _num(m_sum_MI, 5),
                "fpp_convexity": _num(fpp_MI, 5),
                "c0_to_c5": [_num(x, 6) for x in cI[:6]],
                "nonu1b_c9_to_c15": {
                    "c9_tB_ReDet": _num(cI[9], 5), "c10_ReDet2": _num(cI[10], 5),
                    "c11_nD_ReDet": _num(cI[11], 5), "c13_tB_ImDet": _num(cI[13], 5),
                    "c14_ImDet2": _num(cI[14], 5), "c15_nD_ImDet": _num(cI[15], 5),
                    "max_abs_nonu1b": _num(max_nonu1b_MI, 5),
                },
                "magic_line_lhs_c5_lp": _num(magic_lhs, 5),
                "magic_line_rhs_4ls_c1_negcos2b": _num(magic_rhs, 5),
                "upper_interval_nonu1b_drift_dlam_SM": _num(dlam_upper_drift, 4),
                "upper_interval_nonu1b_max_rge_full": _num(run["dc_rge_upper_max_abs"], 4),
            },
            "h15_radial_schur_at_MC": {
                "max_abs_dc17_shift": _num(run["h15_schur_max_abs_dc"], 5),
                "schur_100pt_fd_check_err": _num(run["h15_schur_err"], 4),
            },
            "Odet_20prime_regenerated_at_MC_proj": _num(float(np.dot(run["c60_C"] - run["c60_X"], alg205._Odet_20p_unit)), 5),
            "_raw_lam_BD_perp_fitted": float(lbd_star),
            "saxion_decoupling_at_Msigma": {
                "c6_at_Msigma_plus": _num(c6_at_Msig, 6),
                "c7_at_Msigma_plus": _num(float(run["c17_Sp"][7]), 6),
                "c8_at_Msigma_plus": _num(float(run["c17_Sp"][8]), 6),
                "m_saxion_GeV": _num(m_saxion_GeV, 5),
                "schur_100pt_identity_err": _num(run["schur_identity_err"], 4),
            },
            "S204_63block_SOS_slices": sos_slices,
            "H15_matched_MC_Li1974_vacuum": h15_vac,
            "Q7_exact_rational_slices": q7_slices,
            "Q6_exact_rational_slices": q6_slices,
            "dense_21slice_Q7_Q6_check": dense_info,
            "physical_14x14_hessian_at_MI": hess14,
        }

    # 5. Evaluate BOTH Headline Unified Benchmarks + Gravity HMC Uncertainty / R_Z(IR) Cross-Checks:
    a_u1 = anchors["U1_PURE6SYM_N7_k0p30"]
    a_u2 = anchors["U2_WH_DEFORM_N7_gm03"]
    bm_u1 = certify_benchmark("U1_PURE6SYM", a_u1["source_tag"], a_u1["Xi_EXACT"], a_u1["R_Z_primary_avg_sq"], full_sos=True, dense_q=True)
    bm_u2 = certify_benchmark("U2_WH_DEFORM", a_u2["source_tag"], a_u2["Xi_EXACT"], a_u2["R_Z_primary_avg_sq"], full_sos=True, dense_q=True)
    bm_u1_rz_ir = certify_benchmark("U1_PURE6SYM_RZ_IR", a_u1["source_tag"], a_u1["Xi_EXACT"], a_u1["R_Z_IR_sq"], full_sos=True)
    bm_u1_xi_lo = certify_benchmark("U1_PURE6SYM_Xi_m1s", a_u1["source_tag"], a_u1["Xi_EXACT"] - a_u1["Xi_se"], a_u1["R_Z_primary_avg_sq"], full_sos=True)
    bm_u1_xi_hi = certify_benchmark("U1_PURE6SYM_Xi_p1s", a_u1["source_tag"], a_u1["Xi_EXACT"] + a_u1["Xi_se"], a_u1["R_Z_primary_avg_sq"], full_sos=True)

    # 6. 7-Point PDG 2024 +/- 1 sigma Scan on Headline U1_PURE6SYM (exact PDG 2024: m_t=172.57+/-0.29, alpha_s=0.1180+/-0.0009, M_h=125.20+/-0.11):
    #    Reports BOTH (A) separately rematched lam_BD_perp* AND (B) strictly fixed-UV (lam_BD_perp fixed at central)!
    print("  [PDG 2024 7-Point +/- 1 sigma Scan on U1_PURE6SYM (Rematched + Fixed lam_BD_perp)]")
    lbd_central_raw = float(bm_u1["_raw_lam_BD_perp_fitted"])
    pdg_rows = []
    pdg_fixed_lbd_rows = []
    for tag, dm_t, das, dm_h, lg_use in [
        ("central", 0.0, 0.0, 0.0, LG_MI),
        ("mt_m1sig", -0.29, 0.0, 0.0, 9.435),
        ("mt_p1sig", +0.29, 0.0, 0.0, 9.423),
        ("as_m1sig", 0.0, -0.0009, 0.0, 9.472),
        ("as_p1sig", 0.0, +0.0009, 0.0, 9.385),
        ("mh_m1sig", 0.0, 0.0, -0.11, LG_MI),
        ("mh_p1sig", 0.0, 0.0, +0.11, LG_MI),
    ]:
        mt_p = M_T_CEN + dm_t
        as_p = ALPHA_S_CEN + das
        mh_p = M_H_CEN + dm_h
        u_p = solve_unification_4scale(lg_use, M_SIGMA, m_t=mt_p, m_h=mh_p, alpha_s=as_p)
        _check(u_p["MC"] > 7.9e14 and u_p["tau_p_over_SK"] > 80.0 and u_p["min_lam_sm"] > 0.0)
        sg4_p = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_422_205_10F + K2 * (g ** 3) * (B2_422_205_10F @ (g * g)),
                          [u_p["tX"], u_p["tC"]], [u_p["gX"]] * 3, dense_output=True, rtol=1e-11, atol=1e-13)
        _check(sg4_p.success and abs(float(sg4_p.t[-1]) - u_p["tC"]) < 1e-9)
        g4Cp, gLCp, gRCp = [float(x) for x in sg4_p.sol(u_p["tC"])]
        sg3_hi_p = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_3221_10F + K2 * (g ** 3) * (B2_3221_10F @ (g * g)),
                             [u_p["tC"], math.log(M_SIGMA)], [g4Cp, gLCp, gRCp, g4Cp], dense_output=True, rtol=1e-11, atol=1e-13)
        _check(sg3_hi_p.success and abs(float(sg3_hi_p.t[-1]) - math.log(M_SIGMA)) < 1e-9)
        sg3_lo_p = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_3221_14 + K2 * (g ** 3) * (B2_3221_14 @ (g * g)),
                             [math.log(M_SIGMA), u_p["tI"]], sg3_hi_p.y[:, -1], dense_output=True, rtol=1e-11, atol=1e-13)
        _check(sg3_lo_p.success and abs(float(sg3_lo_p.t[-1]) - u_p["tI"]) < 1e-9)
        # Re-integrate 10_F Yukawas on exact [tX_p, tC_p, tS] domain (zero extrapolation):
        def rhs_y4p(t, y):
            y6, y4 = y; g4, gL, gR = sg4_p.sol(t)
            return [K1 * y6 * (4.0 * y6 * y6 + 2.0 * y4 * y4 - 15.0 * g4 * g4),
                    K1 * y4 * (3.0 * y6 * y6 + 3.0 * y4 * y4 - 4.5 * (gL * gL + gR * gR))]
        sys4_p = solve_ivp(rhs_y4p, [u_p["tX"], u_p["tC"]], [y_sig_X_star, y_sig_X_star], dense_output=True, rtol=1e-10)
        _check(sys4_p.success and abs(float(sys4_p.t[-1]) - u_p["tC"]) < 1e-9)
        def rhs_y3p(t, y):
            y6, y4 = y; g3, gL, gR, gBL = sg3_hi_p.sol(t)
            return [K1 * y6 * (4.0 * y6 * y6 + 2.0 * y4 * y4 - 8.0 * g3 * g3 - gBL * gBL),
                    K1 * y4 * (3.0 * y6 * y6 + 3.0 * y4 * y4 - 4.5 * (gL * gL + gR * gR))]
        sys3_p = solve_ivp(rhs_y3p, [u_p["tC"], math.log(M_SIGMA)], sys4_p.y[:, -1], dense_output=True, rtol=1e-10)
        _check(sys3_p.success and abs(float(sys3_p.t[-1]) - math.log(M_SIGMA)) < 1e-9)
        # Re-run exact 3-gen Yukawas on the shifted SM/gauge trajectory:
        mu_p, md_p, me_p, V_p = run_sm_3x3_yukawas_to_MI(u_p["MI"], u_p["sol_sm"], m_t=mt_p, alpha_s=as_p)
        vR_p = math.sqrt(2.0) * u_p["MI"] / u_p["gR_I"]
        fR_Ip = np.diag(MR_diag / (vR_p / math.sqrt(2.0))).astype(np.complex128)
        Mu_p = np.diag(mu_p).astype(np.complex128); Md_p = V_p @ np.diag(md_p); Me_p = np.diag(me_p).astype(np.complex128)
        Yq_p = (sb * Mu_p - cb * Md_p) / (V_H * det_b); Ytq_p = (-cb * Mu_p + sb * Md_p) / (V_H * det_b)
        Yl_p = (sb * MD_I - cb * Me_p) / (V_H * det_b); Ytl_p = (-cb * MD_I + sb * Me_p) / (V_H * det_b)
        def rhs3_p(t, v):
            Yq, Ytq, Yl, Ytl, fR = unpack5(v)
            g3, gL, gR, gBL = sg3_hi_p.sol(t) if t >= math.log(M_SIGMA) else sg3_lo_p.sol(t)
            bYq, bYtq, bYl, bYtl, bfR = yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR)
            cg_q = 8.0 * g3 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2 + 0.25 * gBL ** 2
            cg_l = 2.25 * gL ** 2 + 2.25 * gR ** 2 + 2.25 * gBL ** 2
            cg_f = 4.5 * gR ** 2 + 2.25 * gBL ** 2
            return K1 * pack5(bYq - cg_q * Yq, bYtq - cg_q * Ytq, bYl - cg_l * Yl, bYtl - cg_l * Ytl, bfR - cg_f * fR)
        sy3_p = solve_ivp(rhs3_p, [u_p["tI"], u_p["tC"]], pack5(Yq_p, Ytq_p, Yl_p, Ytl_p, fR_Ip), method="RK45", dense_output=True, rtol=1e-9, atol=1e-11)
        _check(sy3_p.success and abs(float(sy3_p.t[-1]) - u_p["tC"]) < 1e-9)
        YqCp, YtqCp, YlCp, YtlCp, fRCp = unpack5(sy3_p.y[:, -1])
        Y1Cp = 0.25 * (3.0 * YqCp + YlCp) / ca; S1Cp = (0.5 * math.sqrt(3.0)) * (YqCp - YlCp) / sa
        Y2Cp = 0.25 * (3.0 * YtqCp + YtlCp) / ca; S2Cp = (0.5 * math.sqrt(3.0)) * (YtqCp - YtlCp) / sa
        def rhs4_p(t, v):
            Y1, Y2, S1, S2, fR = unpack5(v)
            g4, gL, gR = sg4_p.sol(t)
            bY1, bY2, bS1, bS2, bfR = yukawa_beta_422_exact_mat(Y1, Y2, S1, S2, fR)
            gY = 11.25 * g4 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2; gF = 11.25 * g4 ** 2 + 4.5 * gR ** 2
            return K1 * pack5(bY1 - gY * Y1, bY2 - gY * Y2, bS1 - gY * S1, bS2 - gY * S2, bfR - gF * fR)
        sy4_p = solve_ivp(rhs4_p, [u_p["tC"], u_p["tX"]], pack5(Y1Cp, Y2Cp, S1Cp, S2Cp, fRCp), method="RK45", dense_output=True, rtol=1e-9, atol=1e-11)
        _check(sy4_p.success and abs(float(sy4_p.t[-1]) - u_p["tX"]) < 1e-9)
        Y1Xp, Y2Xp, S1Xp, S2Xp, fRXp = unpack5(sy4_p.y[:, -1])
        th_p, tl_p = build_lower_tables(sy3_p, u_p["tI"], math.log(M_SIGMA), u_p["tC"])
        up_fb_p = build_upper_3gen_fbox_table(sy4_p, u_p["tC"], u_p["tX"])
        y1Xp = math.sqrt(float(np.real(np.trace(Y1Xp.conj().T @ Y1Xp + Y2Xp.conj().T @ Y2Xp))))
        s1Xp = math.sqrt(float(np.real(np.trace(S1Xp.conj().T @ S1Xp + S2Xp.conj().T @ S2Xp))))
        frXp = math.sqrt(float(np.real(np.trace(fRXp.conj().T @ fRXp))))
        dc_bc_p, _ = compute_upper_nonu1b_drift(sy4_p, u_p, sc_up_sol=None)
        kw_p = dict(
            u_obj=u_p, sol_g4=sg4_p, sol_g3_hi=sg3_hi_p, sol_g3_lo=sg3_lo_p,
            sy4_sol=sy4_p, sol_ys4=sys4_p, sol_ys3=sys3_p, tab_hi=th_p, tab_lo=tl_p,
            up_fb_tab=up_fb_p,
            y1X=y1Xp, s1X=s1Xp, frX=frXp, dc_bc_nonu1b=dc_bc_p,
        )
        res_p = certify_benchmark(
            f"PDG_{tag}", a_u1["source_tag"], a_u1["Xi_EXACT"], a_u1["R_Z_primary_avg_sq"],
            full_sos=True, **kw_p,
        )
        pdg_rows.append({
            "tag": tag,
            "mode": "rematched_lam_BD_perp_to_exact_Mh",
            "log10_MI_used": lg_use,
            "m_t_GeV": _num(mt_p, 6), "alpha_s": _num(as_p, 5), "m_h_GeV": _num(mh_p, 6),
            "MC_GeV": _num(u_p["MC"], 5), "MX_GeV": _num(u_p["MX"], 5),
            "tau_p_over_SK": _num(u_p["tau_p_over_SK"], 5),
            "min_lam_SM": _num(u_p["min_lam_sm"], 5),
            "lam_BD_perp_fitted": res_p["uv_sos_couplings"]["lam_BD_perp_fitted"],
            "S204_SOS_verified_scales": list(res_p["S204_63block_SOS_slices"].keys()),
            "S204_SOS_MC_margin": res_p["S204_63block_SOS_slices"]["M_C"]["gamma_numerical_margin"],
            "Q7_Msigma_piv": res_p["Q7_exact_rational_slices"]["M_sigma_plus"]["Q7_min_rational_pivot"],
            "Q6_MI_piv": res_p["Q6_exact_rational_slices"]["M_I"]["Q6_min_rational_pivot"],
            "all_verified": True,
        })
        run_fx = eval_full_4scale_tower(a_u1["Xi_EXACT"], a_u1["R_Z_primary_avg_sq"], lbd_central_raw, **kw_p)
        sos_fx_mc = sos205.certify_slice(run_fx["c60_C"])
        c7_fx = s2.certify_exact_6x6_and_7x7_global(run_fx["c17_Sp"], TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0)
        vq_fx = run_fx["c12_I"].copy(); vq_fx[6] = 1.0
        c6_fx = s2.certify_exact_6x6_and_7x7_global(vq_fx, TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0)
        dlam_fx = float(run_fx["lam_SM_matched"] - u_p["lamI"])
        pdg_fixed_lbd_rows.append({
            "tag": tag,
            "mode": "fixed_lam_BD_perp_at_central_raw",
            "lam_BD_perp_fixed": _num(lbd_central_raw, 6),
            "lam_SM_matched": _num(run_fx["lam_SM_matched"], 6),
            "lam_SM_target": _num(u_p["lamI"], 6),
            "delta_lam_SM": _num(dlam_fx, 4),
            "SOS_MC_numerically_verified": bool(sos_fx_mc["numerically_verified_with_rational_gram"]),
            "SOS_MC_margin": sos_fx_mc["gamma_numerical_margin"],
            "Q7_Msigma_pd": bool(c7_fx["Q7_exact_rational_pd"]),
            "Q6_MI_pd": bool(c6_fx["Q6_exact_rational_pd"]),
        })

    out = {
        "schema_version": "paper18.script3.v1",
        "script": "verify_unified_205sc_10f_single_benchmark.py",
        "unified_single_benchmark_coordinates": {
            "log10_MI_GeV": LG_MI,
            "M_I_GeV": _num(u_base["MI"], 6),
            "v_R_GeV": _num(v_R_base, 6),
            "v_sigma_GeV": _num(V_SIGMA, 6),
            "f_a_GeV": _num(V_SIGMA, 6),
            "N_DW": 1,
            "E_over_N": _num(8.0 / 3.0, 6),
            "m_a_ueV": _num(5.691 * (1.0e12 / V_SIGMA), 5),
            "nu_a_GHz": _num(5.691 * (1.0e12 / V_SIGMA) * 0.2417989242, 5),
            "M_sigma_geom_mean_GeV": _num(M_SIGMA, 6),
            "M_4F_10F_phys_GeV": _num(M_4F_phys, 6),
            "M_6F_10F_phys_GeV": _num(M_6F_phys, 6),
            "y_sigma_SO10_at_MX": _num(y_sig_X_star, 6),
            "y_sigma6_at_Msigma": _num(y6_S, 6),
            "y_sigma4_at_Msigma": _num(y4_S, 6),
            "M_C_GeV": _num(u_base["MC"], 6),
            "M_X_GeV": _num(u_base["MX"], 6),
            "g_X": _num(u_base["gX"], 6),
            "g_R_at_MI": _num(u_base["gR_I"], 6),
            "alpha_s_2loop_at_M6F_uni": _num(float(sol_g3_hi_b.sol(math.log(M_6F_phys))[0]) ** 2 / (4.0 * math.pi), 6),
            "alpha_L_2loop_at_M4F_uni": _num(float(sol_g3_lo_b.sol(math.log(M_4F_phys))[1]) ** 2 / (4.0 * math.pi), 6),
            "alpha_R_2loop_at_M4F_uni": _num(float(sol_g3_lo_b.sol(math.log(M_4F_phys))[2]) ** 2 / (4.0 * math.pi), 6),
            "alpha_s_SM_2loop_at_M6_locked": _num(float(u_base["sol_sm"].sol(math.log(2.512e9))[2]) ** 2 / (4.0 * math.pi), 6),
            "tau_p_yr": _num(u_base["tau_p"], 5),
            "tau_p_over_SK": _num(u_base["tau_p_over_SK"], 5),
            "tau_p_over_HK_1t10y": _num(u_base["tau_p_over_HK"], 5),
            "min_lam_SM_below_MI": _num(u_base["min_lam_sm"], 5),
            "split_threshold_M4F_M6F_rel_shift": {"dMC_rel": _num(split_MC_rel, 4), "dMX_rel": _num(split_MX_rel, 4)},
            "tan_beta": TAN_BETA,
            "alpha_deg": ALPHA_DEG,
            "M_R1_GeV": M_R1,
            "M_R3_GeV": M_R3,
            "delta_res_fitted": _num(delta_res_star, 6),
        },
        "algebra_205sc_60c_and_sos_S204_diagnostics": {
            "n_real_scalars": 205,
            "n_invariants_G422_x_U1B_x_PQ": 60,
            "hess65_fd_max_err": _num(alg205.hess65_fd_err, 4),
            "G422_x_PQ_gauge_inv_err": _num(alg205.gauge_inv_err, 4),
            "S60_closure_err": _num(alg205.S_closure, 4),
            "S60_16x_integer_err": _num(alg205.S16_int_err, 4),
            "G60_closure_err": _num(alg205.G_closure, 4),
            "G60_8x_integer_err": _num(alg205.G8_int_err, 4),
            "direct_205x205_CW_err": _num(alg205.cw_205_err, 4),
            "fermion48_mon9_fit_err": _num(alg205.f60_mon_err, 4),
            "fermion48_3gen_60c_closure_err": _num(alg205.f60_3gen_err, 4),
            "M_60_to_17_projection_err": _num(m60_17_err, 4),
            "Odet_35bar_SU4_casimir_err": _num(alg205.proj35_casimir_err, 4),
            "upper_Phi_Sig_wavefunc_sum_id_err": _num(sum_id_err, 4),
            "upper_Phi_Sig_zero_leakage_err": _num(zero_leak_err, 4),
            "upper_3gen_rank1_dominance": upper_rank1_dom,
            "S204_SOS_n_blocks": sos205.n_blocks,
            "S204_SOS_max_block_dim": max(sos205.dims),
            "S204_SOS_n_gram_vars": sos205.n_gram,
            "S204_SOS_in_sample_id_res": _num(sos205.identity_res, 4),
            "S204_SOS_200pt_out_of_sample_id_res": _num(sos205.out_of_sample_id_res, 4),
            "S204_SOS_200pt_out_of_sample_norm_res": _num(sos205.out_of_sample_norm_res, 4),
        },
        "flavor_19obs_and_wr_leptogenesis_on_unified_point": {
            "max_mass_rel_err": _num(max_mass_rel_err, 4),
            "max_mixing_abs_err": _num(max_mix_abs_err, 4),
            "ckm_jarlskog_signed_err": _num(ckm_J_err, 4),
            "trajectory_max_sv_400pts": _num(traj_max_sv, 5),
            "perturbative_limit_sqrt4pi": _num(math.sqrt(4.0 * math.pi), 5),
            "upper_interval_nonu1b_max_MX_bc": _num(float(np.max(np.abs(dc_nonu1b_MX_bc[9:]))), 4),
            "upper_interval_nonu1b_max_rge_fbox_only": _num(float(np.max(np.abs(dc_nonu1b_MC_rge_base[9:]))), 4),
            "upper_interval_nonu1b_max_rge_full_U1": bm_u1["matched_MI_quartics"]["upper_interval_nonu1b_max_rge_full"],
            "signed_eps1": _num(eps1_s, 5),
            "signed_eps2": _num(eps2_s, 5),
            "K1_eff": _num(K1_s, 5),
            "K2_eff": _num(K2_s, 5),
            "delta_over_width_ratio": _num(delta_res_star / max(g1m_s, g2m_s), 5),
            "eta_B_with_WR": _num(eta_star, 6),
            "eta_B_no_WR": _num(eta_nowr, 6),
            "WR_washout_penalty_ratio": _num(eta_nowr / eta_star, 5),
            "eta_B_z0_1p2_T5e7_zeroN": _num(eta_z1p2_zero, 6),
            "eta_B_TRH_1e9_zeroN": _num(eta_TRH1e9_zero, 6),
        },
        "headline_unified_benchmarks": {
            "U1_PURE6SYM": {k: v for k, v in bm_u1.items() if not k.startswith("_")},
            "U2_WH_DEFORM": {k: v for k, v in bm_u2.items() if not k.startswith("_")},
        },
        "gravity_hmc_sensitivity_checks": {
            "U1_PURE6SYM_RZ_IR": {k: v for k, v in bm_u1_rz_ir.items() if not k.startswith("_")},
            "U1_PURE6SYM_Xi_m1s": {k: v for k, v in bm_u1_xi_lo.items() if not k.startswith("_")},
            "U1_PURE6SYM_Xi_p1s": {k: v for k, v in bm_u1_xi_hi.items() if not k.startswith("_")},
        },
        "pdg2024_7pt_robustness_on_U1_PURE6SYM": pdg_rows,
        "pdg2024_7pt_fixed_lam_BD_perp_on_U1_PURE6SYM": pdg_fixed_lbd_rows,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.1f} s. ALL ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
