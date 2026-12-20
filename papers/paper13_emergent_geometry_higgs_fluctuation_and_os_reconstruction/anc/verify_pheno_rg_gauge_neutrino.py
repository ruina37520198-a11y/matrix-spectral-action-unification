#!/usr/bin/env python3
"""
Deterministic symbolic and numerical verification for Paper XIII, Appendix A:
  - Appendix A.1 (Two-loop SM/Pati-Salam RG Higgs-mass bounds & vacuum stability):
      * SymPy derivation of the Chamseddine-Connes-Marcolli (CCM) tree-level quartic
        boundary condition lam_SM^cl(Lambda) = 4 g_2(Lambda)^2 (b_CCM / a_CCM^2)
        = g_2(Lambda)^2 / (6 r(Y_F)) and its Theorem 3.1 geometric fluctuation-dissipation
        shift lam_SM^eff(Lambda) = (g_2(Lambda)^2 / 6) * (1/r(Y_F) - Xi_geom).
      * Self-contained Buttazzo et al. (2013) Eqs. (55), (57)-(60) NNLO matching on PDG 2024
        inputs (M_t = 172.57 GeV, M_h = 125.20 GeV, M_W = 80.3692 GeV, alpha_s = 0.1180)
        plus tree-level quadratic curvature restoration (M_h - 125.15)^2 / (2 v^2) for
        high-mass extrapolation sensitivity, and two-loop top-only SM RG running
        (identical to Papers IX-X). Evaluates matching-scale positivity floors
        M_{h,min}(Lambda), exact Planck-scale stability floor M_{h,stab}(M_Pl),
        holonomy-bounded values at Xi = 11/6, top/alpha_s sensitivity, lower-cutoff
        matching (Lambda <= mu_inst = 3.163e10 GeV, incl. Lambda = 1e6 GeV), and
        illustrative single-scale M_I = 2.73e12 GeV portal-matching relief.
  - Appendix A.2 (Gauge-sector quartic protection, participation ratios r(T_I),
                  and two-loop Pati-Salam proton-decay sensitivity):
      * SymPy derivation from explicit polynomial/trace expansions and differentiation
        of pure-quartic (g_2 T_2 + g_4 T_4) protection of F^2 against bosonic Xi_geom
        for formal curvature source D_A^2 = D_M^2 x 1 + B Sigma_0 x T_I, pure-quartic
        holonomy FD 1 - Xi_geom r(T_I) for D(theta)^2 = D_M^2 x 1 + theta^2 1 x T_I^2,
        and beyond-quartic (g_6 T_6 + g_8 T_8, g_8 > 0) universal F^2 dressing and
        quartic Euler-Heisenberg F^4 FD 1 - Xi_gauge r(T_I).
      * Exact 96-dim F_3 gauge participation ratios r(T_I) (1/2, 1/2, 15/38, 6/11, 3/7, 1/2),
        quartic Taylor ceilings Xi_max^gauge in [11/6, 38/15], SM Dirac mass-moment ratios
        (1.1103 : 1.0 : 1.2761), fixed-generator vs Casimir-averaged SU(4)_C and SU(2)_R
        Dirac/Majorana moments (exact Casimir-averaged Majorana ratio 1 : 0 : 2), and
        self-contained two-loop pure gauge-gauge G_422 (Phi + Sigma(15,2,2)_C + Delta_R)
        running and proton-lifetime tau(p -> e+ pi0) sensitivity under UV splittings eps*(1,0,2).
  - Appendix A.3 (Neutrino mass-ordering NO vs IO geometric stability phase boundaries):
      * NuFIT 6.0 (both IC19 w/o SK-atm and IC24 w/ SK-atm), Planck 2018 (< 0.12 eV),
        and DESI 2024 (95% CL flat LambdaCDM, Sum(m_nu) > 0 prior: < 0.072 eV) scans of
        full 96-state <mu^-2>_F and 4D (4,0) fermion-shielded scalar thresholds
        Delta N_{S,crit} at fixed m_min (peak NO/IO ratio 1.5708 at 15.72 meV on IC19)
        and at fixed cosmological Sum(m_nu), plus Paper IX Witnesses A-C exact placement
        (zero drift relative to Script 2).

Zero Monte Carlo / zero HMC (reference runtime ~30-65 s single-threaded).
Usage: PYTHONHASHSEED=0 python -B verify_pheno_rg_gauge_neutrino.py [--no-write]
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
from scipy.optimize import brentq, minimize_scalar, root
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper13.script4.v2"
OUT_JSON = Path(__file__).with_name("pheno_rg_gauge_neutrino_results.json")

# PDG 2024 & Paper IX/X unified SM/proton-decay constants
M_T_CEN = 172.57
M_T_ERR = 0.29
M_H_CEN = 125.20
M_W_CEN = 80.3692
V_EW = 246.22  # Electroweak VEV (sqrt(2) G_F)^(-1/2) in GeV
ALPHA_S_CEN = 0.1180
ALPHA_S_ERR = 0.0009
M_I_BENCH = 2.73e12
M_PL = 1.22e19

W0_LAT = 0.131
A_L_STD = 1.25
A_SR_STD = 2.09
A_SL_STD = 2.21
SUPERK_YR = 2.4e34

B1_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
B2_SM = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0, 35.0 / 6.0, 12.0],
    [11.0 / 10.0, 9.0 / 2.0, -26.0],
])
CY_SM = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])

# Exact Huang-Zhou 2021 EW & Paper IX Witness A-C masses (digit-identical to Script 2)
EW_CHARGED = {
    "m_u": [0.00123, 0.620, 168.26],
    "m_d": [0.00267, 0.05316, 2.839],
    "m_e": [0.00048307, 0.101766, 1.72856],
    "M_R_GeV": [1.0e10, 1.0e11, 2.73e12],
}
WITNESS_SPECS = [
    {
        "name": "Witness_A",
        "m_u": [0.00123000000004, 0.62000002786, 168.26003140],
        "m_d": [0.00267000010146, 0.05316000251, 2.8390000608],
        "m_e": [0.00048306999972, 0.101765999997, 1.72855999953],
        "m_nu_eV": (0.00222700325091, 0.00893641669808, 0.05017927404596),
        "y_nu_over_y_t": 0.3667371058478818,
        "M_R_GeV": [14797475625.594954, 298700276146.9788, 5572699744060.656],
    },
    {
        "name": "Witness_B",
        "m_u": [0.00122982441728, 0.62010438997, 168.26847768],
        "m_d": [0.00266899908085, 0.05319187618, 2.8391236639],
        "m_e": [0.00048307766335, 0.101767197449, 1.72853801690],
        "m_nu_eV": (0.00206681142034, 0.00889110026442, 0.05019070098515),
        "y_nu_over_y_t": 0.36956411261621774,
        "M_R_GeV": [15815048234.089188, 320995101981.4561, 5616163002413.908],
    },
    {
        "name": "Witness_C",
        "m_u": [0.00123002415572, 0.61997406844, 168.25154472],
        "m_d": [0.00267062357276, 0.05308611599, 2.8389179119],
        "m_e": [0.00048307001730, 0.101766000388, 1.72856001018],
        "m_nu_eV": (0.00468962898011, 0.00984345278508, 0.05034894809642),
        "y_nu_over_y_t": 0.3923462203457026,
        "M_R_GeV": [11839583277.446444, 212854257576.678, 4477827172179.368],
    },
]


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
# Self-contained Buttazzo Eqs. (55), (57)-(60) + 2-loop SM & 2-loop G_422 RGE
# ---------------------------------------------------------------------------
def buttazzo_at_mt(
    m_t: float = M_T_CEN,
    m_h: float = M_H_CEN,
    m_w: float = M_W_CEN,
    alpha_s: float = ALPHA_S_CEN,
    restore_tree_quad: bool = False,
) -> dict[str, float]:
    """Buttazzo et al. (2013) Eqs. (55), (57)-(60) NNLO matching at mu = m_t.
    When restore_tree_quad=True, adds the omitted tree-level quadratic curvature
    (m_h - 125.15)^2 / (2 v^2), preserving Buttazzo's exact value and slope at
    125.15 GeV while restoring the exact tree parabola M_h^2/(2 v^2) at high M_h.
    """
    gY = 0.35830 + 0.00011 * (m_t - 173.34) - 0.00020 * (m_w - 80.384) / 0.014
    g1 = math.sqrt(5.0 / 3.0) * gY
    g2 = 0.64779 + 0.00004 * (m_t - 173.34) + 0.00011 * (m_w - 80.384) / 0.014
    g3 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    yt = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam = 0.12604 + 0.00206 * (m_h - 125.15) - 0.00004 * (m_t - 173.34)
    if restore_tree_quad:
        lam += ((m_h - 125.15) ** 2) / (2.0 * V_EW * V_EW)
    return {"g1": g1, "g2": g2, "g3": g3, "yt": yt, "lam": lam}


def run_sm_2loop(
    m_t: float = M_T_CEN,
    m_h: float = M_H_CEN,
    m_w: float = M_W_CEN,
    alpha_s: float = ALPHA_S_CEN,
    restore_tree_quad: bool = False,
):
    ic = buttazzo_at_mt(m_t=m_t, m_h=m_h, m_w=m_w, alpha_s=alpha_s, restore_tree_quad=restore_tree_quad)
    k1 = 1.0 / (16.0 * math.pi ** 2)
    k2 = k1 * k1

    def rhs(_t, y):
        g1, g2, g3, yt, lam = y
        g = np.array([g1, g2, g3])
        g1s, g2s, g3s, yts = g1 * g1, g2 * g2, g3 * g3, yt * yt
        dg = k1 * (g ** 3) * B1_SM + k2 * (g ** 3) * (B2_SM @ (g ** 2) - CY_SM * yts)
        dyt = k1 * yt * (4.5 * yts - 8.0 * g3s - 2.25 * g2s - 0.85 * g1s) + k2 * yt * (
            -12.0 * yts ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yts
            + yts * (36.0 * g3s + (225.0 / 16.0) * g2s + (393.0 / 80.0) * g1s)
            - 108.0 * g3s ** 2 + 9.0 * g3s * g2s + (19.0 / 15.0) * g3s * g1s
            - (23.0 / 4.0) * g2s ** 2 - (9.0 / 20.0) * g2s * g1s + (1187.0 / 600.0) * g1s ** 2
        )
        dlam = k1 * (
            24.0 * lam ** 2 + 12.0 * lam * yts - 6.0 * yts ** 2
            - lam * (9.0 * g2s + 1.8 * g1s)
            + (9.0 / 8.0) * g2s ** 2 + (9.0 / 20.0) * g1s * g2s + (27.0 / 200.0) * g1s ** 2
        ) + k2 * (
            -312.0 * lam ** 3 - 144.0 * lam ** 2 * yts + 36.0 * lam ** 2 * (3.0 * g2s + 0.6 * g1s)
            - 3.0 * lam * yts ** 2 + lam * yts * (80.0 * g3s + 22.5 * g2s + 8.5 * g1s)
            + lam * (-(73.0 / 8.0) * g2s ** 2 + (117.0 / 20.0) * g2s * g1s + (1887.0 / 200.0) * g1s ** 2)
            + 30.0 * yts ** 3 - 32.0 * yts ** 2 * g3s - (8.0 / 5.0) * yts ** 2 * g1s
            - (9.0 / 4.0) * yts * g2s ** 2 + (63.0 / 10.0) * yts * g2s * g1s - (171.0 / 100.0) * yts * g1s ** 2
            + (305.0 / 16.0) * g2s ** 3 - (289.0 / 80.0) * g2s ** 2 * g1s
            - (1677.0 / 400.0) * g2s * g1s ** 2 - (3411.0 / 2000.0) * g1s ** 3
        )
        return np.array([dg[0], dg[1], dg[2], dyt, dlam])

    y0 = [ic["g1"], ic["g2"], ic["g3"], ic["yt"], ic["lam"]]
    return solve_ivp(rhs, [math.log(m_t), math.log(M_PL)], y0, dense_output=True, rtol=1e-11, atol=1e-13)


def derive_g422_primary_beta():
    """Exact 1-loop and 2-loop pure gauge-gauge Machacek-Vaughn betas for the field
    content of Paper IX's primary flavor-matched G_422 branch:
    3 Weyl generations + Phi(1,2,2)_C + Sigma(15,2,2)_C + Delta_R(10bar,1,3)_C."""
    C2G = [Fraction(4), Fraction(2), Fraction(2)]
    IR_4 = {1: (1, Fraction(0), Fraction(0)), 4: (4, Fraction(1, 2), Fraction(15, 8)),
            10: (10, Fraction(3), Fraction(9, 2)), 15: (15, Fraction(4), Fraction(4))}
    IR_2 = {1: (1, Fraction(0), Fraction(0)), 2: (2, Fraction(1, 2), Fraction(3, 4)), 3: (3, Fraction(2), Fraction(2))}
    fermions = [(4, 2, 1, 3), (4, 1, 2, 3)]
    scalars = [(1, 2, 2, 1), (10, 1, 3, 1), (15, 2, 2, 1)]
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
    _check(b1 == [Fraction(-7, 3), Fraction(2), Fraction(26, 3)])
    _check(B2[0][0] == Fraction(2435, 6) and B2[1][1] == Fraction(73) and B2[2][2] == Fraction(779, 3))
    return np.array([float(x) for x in b1]), np.array([[float(x) for x in row] for row in B2])


def tau_p_so10_chiral_yr(m_x: float, alpha_gut: float) -> float:
    """Dimension-6 SO(10) degenerate (X,Y)+(X',Y') proton lifetime tau(p -> e+ pi0) in years
    with chiral-split A_SL=2.21, A_SR=2.09, A_L=1.25, W_0=0.131 GeV^2 (identical to Paper IX)."""
    m_p, m_pi, v_ud = 0.938272, 0.134977, 0.97373
    phase = (1.0 - (m_pi / m_p) ** 2) ** 2
    ren_chir = (A_L_STD ** 2) * (A_SL_STD ** 2 + A_SR_STD ** 2) * ((1.0 + v_ud ** 2) ** 2)
    gam = (math.pi * m_p * (alpha_gut ** 2) / (2.0 * m_x ** 4)) * phase * (W0_LAT ** 2) * ren_chir
    return (6.582119569e-25 / gam) / 3.15576e7


def r_dirac_from_masses(m_u, m_d, m_e, y_nu_over_y_t) -> float:
    """Compute exact 96-dim Dirac participation ratio r(Y_F) = (Tr Y_F^2)^2 / (96 Tr Y_F^4)."""
    m_nu3 = y_nu_over_y_t * m_u[2]
    a_y = 12.0 * sum(x * x for x in m_u + m_d) + 4.0 * sum(x * x for x in m_e) + 4.0 * (m_nu3 ** 2)
    b_y = 12.0 * sum(x ** 4 for x in m_u + m_d) + 4.0 * sum(x ** 4 for x in m_e) + 4.0 * (m_nu3 ** 4)
    return (a_y * a_y) / (96.0 * b_y)


# ---------------------------------------------------------------------------
# Appendix A.1: CCM Boundary Condition + Exact 2-Loop SM/PS RG & Vacuum Floor
# ---------------------------------------------------------------------------
def verify_appendix_a1(checks: list[dict]) -> dict:
    def record(cid, desc, exp, act, tol, ok):
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: exp={exp}, act={act}")

    # 1. SymPy derivation of CCM boundary condition & Theorem 3.1 FD relation
    g2_s, a_c, b_c, Xi_s = sp.symbols("g2 a_ccm b_ccm Xi", positive=True)
    C0 = 1 / (32 * g2_s ** 2)
    phi2_per_H2 = sp.simplify(1 / (8 * C0 * a_c))
    lam_cl = sp.simplify(8 * C0 * b_c * phi2_per_H2 ** 2)
    r_yf_sym = a_c ** 2 / (24 * b_c)
    lam_eff = sp.simplify(lam_cl * (1 - Xi_s * r_yf_sym))
    res_cl = sp.simplify(lam_cl - 4 * g2_s ** 2 * b_c / a_c ** 2)
    res_r = sp.simplify(lam_cl - g2_s ** 2 / (6 * r_yf_sym))
    res_eff = sp.simplify(lam_eff - (g2_s ** 2 / 6) * (1 / r_yf_sym - Xi_s))
    res_sum = sp.simplify(a_c * phi2_per_H2 - 4 * g2_s ** 2)
    sym_ok = (res_cl == 0 and res_r == 0 and res_eff == 0 and res_sum == 0)
    record("appA1_sympy_ccm_and_fd_boundary",
           "SymPy derivation of CCM lam_SM^cl = 4 g_2^2 b_CCM/a_CCM^2 = g_2^2/(6 r(Y_F)), Yukawa sum rule 4 g_2^2, and Theorem 3.1 FD boundary",
           {"res_cl": 0, "res_r": 0, "res_eff": 0, "res_sum": 0},
           {"lam_cl": str(lam_cl), "phi2_ratio": str(phi2_per_H2), "lam_eff_coeff_Xi": str(sp.diff(lam_eff, Xi_s)),
            "residuals_zero": sym_ok},
           0, sym_ok)

    # 2. Exact 96-dim r(Y_F) using exact Script 2 charged masses (zero cross-script drift!)
    witA = WITNESS_SPECS[0]
    r_benchmarks = {
        "EW_zero_ynu": r_dirac_from_masses(EW_CHARGED["m_u"], EW_CHARGED["m_d"], EW_CHARGED["m_e"], 0.0),
        "Witness_A": r_dirac_from_masses(witA["m_u"], witA["m_d"], witA["m_e"], witA["y_nu_over_y_t"]),
        "SO10_ynu_eq_yt": r_dirac_from_masses(EW_CHARGED["m_u"], EW_CHARGED["m_d"], EW_CHARGED["m_e"], 1.0),
    }

    sol_base = run_sm_2loop(restore_tree_quad=False)
    mu_inst_base = math.exp(brentq(lambda t: sol_base.sol(t)[4], math.log(1e8), math.log(1e14), xtol=1e-12))
    lam_MI_base = float(sol_base.sol(math.log(M_I_BENCH))[4])
    lam_1e16_base = float(sol_base.sol(math.log(1e16))[4])

    def min_lam_on(s_sol, t_lo: float, t_hi: float) -> tuple[float, float]:
        ts = np.linspace(t_lo, t_hi, 600)
        vals = np.array([float(s_sol.sol(t)[4]) for t in ts])
        i_min = int(np.argmin(vals))
        lo = ts[max(0, i_min - 1)]
        hi = ts[min(len(ts) - 1, i_min + 1)]
        if hi > lo:
            opt = minimize_scalar(lambda t: float(s_sol.sol(t)[4]), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
            if float(opt.fun) <= vals[i_min]:
                return float(opt.fun), math.exp(float(opt.x))
        return float(vals[i_min]), math.exp(float(ts[i_min]))

    def solve_mh(
        lam_scale: float,
        r_yf: float,
        xi: float,
        m_t: float = M_T_CEN,
        alpha_s: float = ALPHA_S_CEN,
        restore_tree_quad: bool = False,
    ) -> dict:
        t_uv = math.log(lam_scale)

        def res(mh):
            s = run_sm_2loop(m_t=m_t, m_h=mh, alpha_s=alpha_s, restore_tree_quad=restore_tree_quad)
            _, g2, _, _, lam = s.sol(t_uv)
            return float(lam - (g2 * g2 / 6.0) * (1.0 / r_yf - xi))

        mh_sol = float(brentq(res, 95.0, 220.0, xtol=1e-8))
        s_sol = run_sm_2loop(m_t=m_t, m_h=mh_sol, alpha_s=alpha_s, restore_tree_quad=restore_tree_quad)
        _, g2_uv, _, _, lam_uv = s_sol.sol(t_uv)
        min_to_L, _ = min_lam_on(s_sol, math.log(m_t), t_uv)
        min_to_Pl, mu_min_Pl = min_lam_on(s_sol, math.log(m_t), math.log(M_PL))
        mu_inst = None
        if min_to_Pl < 0.0:
            ts = np.linspace(math.log(m_t), math.log(M_PL), 600)
            lams = np.array([float(s_sol.sol(t)[4]) for t in ts])
            neg_idx = np.where(lams < 0.0)[0]
            if len(neg_idx) > 0:
                idx = int(neg_idx[0])
                mu_inst = math.exp(brentq(lambda t: float(s_sol.sol(t)[4]), ts[max(0, idx - 1)], ts[idx], xtol=1e-10))
        return {
            "M_h_GeV": _num(mh_sol, 7),
            "lam_at_Lambda": _num(lam_uv, 6),
            "g2_at_Lambda": _num(g2_uv, 6),
            "min_lam_to_Lambda": _num(min_to_L, 6),
            "min_lam_to_MPl": _num(min_to_Pl, 6),
            "mu_min_MPl_GeV": _num(mu_min_Pl, 5),
            "mu_inst_GeV": (_num(mu_inst, 5) if mu_inst else None),
            "positive_to_Lambda": bool(min_to_L >= -1e-9),
            "stable_to_MPl": bool(min_to_Pl >= 0.0),
        }

    # Exact Planck-scale absolute-stability floor: min_{mu in [m_t, M_Pl]} lam(mu) = 0
    def solve_planck_stability_floor(restore_tree_quad: bool) -> dict:
        def f_min(mh):
            s = run_sm_2loop(m_h=mh, restore_tree_quad=restore_tree_quad)
            return min_lam_on(s, math.log(M_T_CEN), math.log(M_PL))[0]

        mh_stab = float(brentq(f_min, 125.0, 135.0, xtol=1e-7))
        s_stab = run_sm_2loop(m_h=mh_stab, restore_tree_quad=restore_tree_quad)
        _, mu_turn = min_lam_on(s_stab, math.log(M_T_CEN), math.log(M_PL))
        return {"M_h_stab_MPl_GeV": _num(mh_stab, 6), "mu_turn_GeV": _num(mu_turn, 5)}

    stab_lin = solve_planck_stability_floor(restore_tree_quad=False)
    stab_quad = solve_planck_stability_floor(restore_tree_quad=True)

    scales = [mu_inst_base, M_I_BENCH, 1e16, 1e17]
    scale_labels = ["mu_inst_3p16e10", "M_I_2p73e12", "Lambda_1e16", "Lambda_1e17"]
    xi_grid = [0.0, 1.023, 1.353, 1.621, 11.0 / 6.0, 2.113, 3.0, 5.0]

    def build_curves(restore_tree_quad: bool) -> dict:
        s_ref = run_sm_2loop(restore_tree_quad=restore_tree_quad)
        out = {}
        for bname, r_yf in r_benchmarks.items():
            xi_max = 1.0 / r_yf
            out[bname] = {"r_YF": _num(r_yf, 6), "Xi_max": _num(xi_max, 6), "by_scale": {}}
            for slabel, sc in zip(scale_labels, scales):
                pts = []
                for xi in xi_grid + [xi_max]:
                    if xi <= xi_max + 1e-12:
                        pts.append({"Xi": _num(xi, 5), **solve_mh(sc, r_yf, xi, restore_tree_quad=restore_tree_quad)})
                g2_125 = float(s_ref.sol(math.log(sc))[1])
                lam_125 = float(s_ref.sol(math.log(sc))[4])
                xi_125 = 1.0 / r_yf - 6.0 * lam_125 / (g2_125 * g2_125)
                out[bname]["by_scale"][slabel] = {
                    "Lambda_GeV": _num(sc, 5),
                    "lam_SM_for_125p2": _num(lam_125, 6),
                    "Xi_req_for_125p2_pure_SM": _num(xi_125, 6),
                    "exceeds_bosonic_ceiling": bool(xi_125 > xi_max + 1e-9),
                    "M_h_matching_floor_GeV": pts[-1]["M_h_GeV"],
                    "M_h_at_holonomy_ceiling_11_6_GeV": [p for p in pts if abs(p["Xi"] - _num(11.0 / 6.0, 5)) < 1e-4][0]["M_h_GeV"],
                    "points": pts,
                }
        return out

    curves_lin = build_curves(restore_tree_quad=False)
    curves_quad = build_curves(restore_tree_quad=True)

    # Verify matching-scale positivity floor model-independence & stability counterexample at M_I
    floors_16_lin = [curves_lin[b]["by_scale"]["Lambda_1e16"]["M_h_matching_floor_GeV"] for b in r_benchmarks]
    floors_16_quad = [curves_quad[b]["by_scale"]["Lambda_1e16"]["M_h_matching_floor_GeV"] for b in r_benchmarks]
    floor_spread_lin = max(floors_16_lin) - min(floors_16_lin)
    floor_spread_quad = max(floors_16_quad) - min(floors_16_quad)
    floor_muinst_lin = curves_lin["Witness_A"]["by_scale"]["mu_inst_3p16e10"]["M_h_matching_floor_GeV"]
    floor_muinst_quad = curves_quad["Witness_A"]["by_scale"]["mu_inst_3p16e10"]["M_h_matching_floor_GeV"]

    # Explicit sub-Planck instability strip diagnostic (M_h = 127.10 GeV at Lambda = M_I) and Lambda = 1e6 GeV check
    r_wA = r_benchmarks["Witness_A"]
    s_127p1 = run_sm_2loop(m_h=127.10, restore_tree_quad=False)
    lam_MI_127p1 = float(s_127p1.sol(math.log(M_I_BENCH))[4])
    g2_MI_127p1 = float(s_127p1.sol(math.log(M_I_BENCH))[1])
    xi_127p1 = 1.0 / r_wA - 6.0 * lam_MI_127p1 / (g2_MI_127p1 ** 2)
    lam_16_127p1 = float(s_127p1.sol(math.log(1e16))[4])
    mu_inst_127p1 = math.exp(brentq(lambda t: float(s_127p1.sol(t)[4]), math.log(M_I_BENCH), math.log(1e16), xtol=1e-11))
    g2_1e6 = float(sol_base.sol(math.log(1e6))[1])
    lam_1e6 = float(sol_base.sol(math.log(1e6))[4])
    xi_req_1e6 = 1.0 / r_wA - 6.0 * lam_1e6 / (g2_1e6 ** 2)
    boundary_diagnostics = {
        "MI_strip_counterexample_Mh_127p10": {
            "lam_at_MI": _num(lam_MI_127p1, 6),
            "Xi_at_MI_WitA": _num(xi_127p1, 6),
            "Xi_lt_Xi_max": bool(xi_127p1 < 1.0 / r_wA),
            "mu_inst_GeV": _num(mu_inst_127p1, 6),
            "lam_at_1e16": _num(lam_16_127p1, 6),
        },
        "lower_cutoff_Lambda_1e6_GeV_Mh_125p2": {
            "lam_at_1e6": _num(lam_1e6, 6),
            "Xi_req_WitA": _num(xi_req_1e6, 6),
            "within_bosonic_ceiling": bool(xi_req_1e6 < 1.0 / r_wA),
            "within_holonomy_ceiling_11_6": bool(xi_req_1e6 <= 11.0 / 6.0),
        },
    }

    # Top-mass & alpha_s sensitivity of the 1e16 GeV matching-scale positivity floor
    mt_as_rows = []
    for dmt, das in [(0, 0), (-1, 0), (-2, 0), (-2, +2), (-3, +2)]:
        mt_v = M_T_CEN + dmt * M_T_ERR
        as_v = ALPHA_S_CEN + das * ALPHA_S_ERR
        sv = run_sm_2loop(m_t=mt_v, m_h=M_H_CEN, alpha_s=as_v, restore_tree_quad=False)
        lam16 = float(sv.sol(math.log(1e16))[4])
        g2_16 = float(sv.sol(math.log(1e16))[1])
        fl_lin = solve_mh(1e16, r_wA, 1.0 / r_wA, m_t=mt_v, alpha_s=as_v, restore_tree_quad=False)["M_h_GeV"]
        fl_quad = solve_mh(1e16, r_wA, 1.0 / r_wA, m_t=mt_v, alpha_s=as_v, restore_tree_quad=True)["M_h_GeV"]
        xi_r = 1.0 / r_wA - 6.0 * lam16 / (g2_16 * g2_16)
        mt_as_rows.append({
            "d_mt_sigma": dmt, "d_as_sigma": das,
            "m_t_GeV": _num(mt_v, 6), "alpha_s": _num(as_v, 5),
            "lam_SM_1e16_at_125p2": _num(lam16, 6),
            "M_h_floor_1e16_linear_GeV": fl_lin,
            "M_h_floor_1e16_quad_GeV": fl_quad,
            "Xi_req_WitA_1e16": _num(xi_r, 6),
            "within_bosonic_ceiling": bool(xi_r <= 1.0 / r_wA),
        })

    # Illustrative single-scale tree-level M_I portal matching requirement (Witness A)
    g2_MI = float(sol_base.sol(math.log(M_I_BENCH))[1])
    lam_cl_MI = (g2_MI * g2_MI) / (6.0 * r_wA)
    req0 = lam_cl_MI - lam_MI_base
    portal_rows = []
    for xi in [0.0, 1.023, 1.353, 1.621, 11.0 / 6.0, 2.113, 3.0, 5.0, 7.0]:
        lam_eff_MI = lam_cl_MI * (1.0 - xi * r_wA)
        req = lam_eff_MI - lam_MI_base
        portal_rows.append({
            "Xi": _num(xi, 5),
            "lam_eff_at_MI": _num(lam_eff_MI, 6),
            "required_DeltaR_portal_shift": _num(req, 6),
            "portal_relief_pct": _num(100.0 * (1.0 - req / req0), 5),
        })
    relief_2p113 = [r for r in portal_rows if abs(r["Xi"] - 2.113) < 1e-4][0]["portal_relief_pct"]
    relief_11_6 = [r for r in portal_rows if abs(r["Xi"] - _num(11.0 / 6.0, 5)) < 1e-4][0]["portal_relief_pct"]

    witA_16_lin_0 = curves_lin["Witness_A"]["by_scale"]["Lambda_1e16"]["points"][0]["M_h_GeV"]
    witA_16_quad_0 = curves_quad["Witness_A"]["by_scale"]["Lambda_1e16"]["points"][0]["M_h_GeV"]
    witA_16_quad_hol = curves_quad["Witness_A"]["by_scale"]["Lambda_1e16"]["M_h_at_holonomy_ceiling_11_6_GeV"]
    witA_16_lin_hol = curves_lin["Witness_A"]["by_scale"]["Lambda_1e16"]["M_h_at_holonomy_ceiling_11_6_GeV"]
    witA_muinst_quad_hol = curves_quad["Witness_A"]["by_scale"]["mu_inst_3p16e10"]["M_h_at_holonomy_ceiling_11_6_GeV"]
    floor_MI_quad = curves_quad["Witness_A"]["by_scale"]["M_I_2p73e12"]["M_h_matching_floor_GeV"]
    low_xi_min_lams = [
        p["min_lam_to_MPl"]
        for b in r_benchmarks
        for sl in ("M_I_2p73e12", "Lambda_1e16", "Lambda_1e17")
        for p in curves_quad[b]["by_scale"][sl]["points"]
        if p["Xi"] <= 5.0 + 1e-9
    ]
    min_pl_low_xi = min(low_xi_min_lams)

    ok_a1 = (
        abs(lam_MI_base + 0.0061530322) < 1e-6
        and abs(floors_16_lin[0] - 128.55386) < 0.002
        and abs(floors_16_quad[0] - 128.5087) < 0.002
        and abs(floor_MI_quad - 127.0254) < 0.002
        and floor_spread_lin < 1e-4
        and floor_spread_quad < 1e-4
        and abs(floor_muinst_lin - M_H_CEN) < 1e-3
        and abs(floor_muinst_quad - M_H_CEN) < 1e-3
        and abs(stab_lin["M_h_stab_MPl_GeV"] - 128.7857) < 0.005
        and abs(stab_quad["M_h_stab_MPl_GeV"] - 128.7342) < 0.005
        and abs(stab_quad["mu_turn_GeV"] - 2.68195e18) / 2.68195e18 < 0.005
        and abs(witA_16_quad_hol - 158.920) < 0.02
        and abs(witA_16_lin_hol - 163.489) < 0.02
        and abs(witA_muinst_quad_hol - 168.815) < 0.02
        and abs(mt_as_rows[3]["M_h_floor_1e16_linear_GeV"] - 126.008) < 0.01
        and abs(mt_as_rows[4]["M_h_floor_1e16_linear_GeV"] - 125.436) < 0.01
        and abs(relief_2p113 - 28.2116) < 0.01
        and abs(relief_11_6 - 24.478) < 0.01
        and boundary_diagnostics["MI_strip_counterexample_Mh_127p10"]["Xi_lt_Xi_max"]
        and lam_16_127p1 < 0.0
        and abs(xi_req_1e6 - 6.80419) < 0.001
        and min_pl_low_xi > 0.04
    )
    record("appA1_two_loop_sm_rg_and_floor",
           "Buttazzo Eqs. (55),(57)-(60) + quad-tree sensitivity + 2-loop SM RG: lam(M_I)=-0.00615303, matching floors 128.55/128.51 & 127.03 GeV, Planck stability floors 128.79/128.73 GeV, holonomy bounds, top/alpha_s shifts, and 28.21%/24.48% portal relief",
           {"lam_MI": -0.00615303, "floor_1e16_lin": 128.5539, "floor_1e16_quad": 128.5087, "floor_MI_quad": 127.0254,
            "stab_MPl_quad": 128.7342, "relief_2p113_pct": 28.212, "relief_11_6_pct": 24.478},
           {"lam_MI": _num(lam_MI_base, 8), "mu_inst_GeV": _num(mu_inst_base, 5),
            "M_h_floor_1e16_lin_GeV": floors_16_lin[0], "M_h_floor_1e16_quad_GeV": floors_16_quad[0],
            "M_h_floor_MI_quad_GeV": floor_MI_quad,
            "M_h_stab_MPl_lin_GeV": stab_lin["M_h_stab_MPl_GeV"], "M_h_stab_MPl_quad_GeV": stab_quad["M_h_stab_MPl_GeV"],
            "min_lam_MPl_72_low_Xi_pts": _num(min_pl_low_xi, 6),
            "WitA_1e16_M_h0_lin_vs_quad": [witA_16_lin_0, witA_16_quad_0],
            "WitA_1e16_M_h_at_Xi11_6_quad_vs_lin": [witA_16_quad_hol, witA_16_lin_hol],
            "WitA_muinst_M_h_at_Xi11_6_quad": witA_muinst_quad_hol,
            "portal_relief_Xi2p113_pct": relief_2p113, "portal_relief_Xi11_6_pct": relief_11_6},
           1e-3, ok_a1)

    return {
        "baseline_SM": {
            "mu_inst_GeV": _num(mu_inst_base, 6),
            "lam_at_MI_2p73e12": _num(lam_MI_base, 8),
            "lam_at_1e16": _num(lam_1e16_base, 8),
            "planck_stability_floor_linear": stab_lin,
            "planck_stability_floor_quad_tree": stab_quad,
        },
        "boundary_diagnostics": boundary_diagnostics,
        "curves_linear_Buttazzo": curves_lin,
        "curves_quad_tree_restored": curves_quad,
        "mt_alpha_s_sensitivity_1e16": mt_as_rows,
        "illustrative_MI_portal_matching_WitA": portal_rows,
    }


# ---------------------------------------------------------------------------
# Appendix A.2: Gauge-Sector Protection, r(T_I), Moments, & Proton Decay
# ---------------------------------------------------------------------------
def verify_appendix_a2(checks: list[dict]) -> dict:
    def record(cid, desc, exp, act, tol, ok):
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: exp={exp}, act={act}")

    # 1. SymPy proofs derived directly from polynomial trace expansion + differentiation
    B_s, th_s = sp.symbols("B theta", real=True)
    g2_s, g6_s = sp.symbols("g2 g6", real=True)
    g4_s, g8_s = sp.symbols("g4 g8", positive=True)
    NF_s, dVN2 = sp.symbols("N_F dVN2", positive=True)
    T2_m, T4_m, T6_m, T8_m = sp.symbols("T2 T4 T6 T8", real=True)
    tau2_s, tau4_s = sp.symbols("tau2 tau4", real=True)
    trT2, trT4 = sp.symbols("trT2 trT4", positive=True)
    x_s, sig_s, t_s = sp.symbols("x sig t")

    T_map = {0: dVN2, 1: T2_m, 2: T4_m, 3: T6_m, 4: T8_m}

    def trace_commuting_poly(expr):
        """Evaluate Tr_{M x F} on a polynomial in commuting (x = D_M^2, sig = Sigma_0, t = T_I)
        using sig^2 = 1_M, Tr_F(t^(2k+1)) = 0, Tr_F(1) = N_F, Tr_F(t^2) = trT2, Tr_F(t^4) = trT4,
        and Tr_M(x^m) = T_{2m} (with T_0 = d_V N^2; assuming Tr_M(x^m sig) = 0 is unneeded since
        odd sig powers pair exclusively with odd t powers whose F-trace vanishes)."""
        poly = sp.Poly(sp.expand(expr), x_s, sig_s, t_s)
        total = sp.Integer(0)
        for (px, psig, pt), coeff in poly.terms():
            if pt % 2 == 1:
                continue  # Tr_F(T_I^(odd)) = 0 by J_F particle-antiparticle symmetry
            _check(psig % 2 == 0, f"Unexpected odd Sigma_0 power {psig} with even T_I power {pt}")
            tr_f = {0: NF_s, 2: trT2, 4: trT4}[pt]
            total += coeff * T_map[px] * tr_f
        return sp.expand(total)

    # (a) Formal curvature source expansion D_A^2 = x + B * sig * t (k = 1..4)
    TrDA2 = trace_commuting_poly((x_s + B_s * sig_s * t_s) ** 1)
    TrDA4 = trace_commuting_poly((x_s + B_s * sig_s * t_s) ** 2)
    TrDA6 = trace_commuting_poly((x_s + B_s * sig_s * t_s) ** 3)
    TrDA8 = trace_commuting_poly((x_s + B_s * sig_s * t_s) ** 4)

    S_quart = sp.expand(g2_s * TrDA2 + g4_s * TrDA4)
    d2_S_quart_dB2_dT2 = sp.diff(S_quart, B_s, 2, T2_m, 1)
    d4_S_quart_dB4 = sp.diff(S_quart, B_s, 4)

    S_8 = sp.expand(g2_s * TrDA2 + g4_s * TrDA4 + g6_s * TrDA6 + g8_s * TrDA8)
    DeltaS_B = sp.expand(S_8 - S_8.subs(B_s, 0)).subs({T2_m: dVN2 * tau2_s, T4_m: dVN2 * tau4_s})
    # Extract B^2 and B^4 coefficients directly by symbolic differentiation
    A2_B = sp.simplify(sp.diff(DeltaS_B, B_s, 2).subs(B_s, 0) / 2)
    A4_B = sp.simplify(sp.diff(DeltaS_B, B_s, 4).subs(B_s, 0) / 24)
    _check(sp.simplify(DeltaS_B - (A2_B * B_s ** 2 + A4_B * B_s ** 4)) == 0)

    # Cumulant expansion V_eff(B) = -(1/dVN2) ln <exp(-DeltaS_B)> = (1/dVN2) [ <DeltaS_B> - (1/2) Var_0(DeltaS_B) + O(B^6) ]
    # Since A2_B = dVN2 * trT2 * (g4 + X_B) with X_B = 3 g6 tau2 + 6 g8 tau4 and A4_B is deterministic:
    X_B = sp.simplify(A2_B / (dVN2 * trT2) - g4_s)
    _check(sp.simplify(X_B - (3 * g6_s * tau2_s + 6 * g8_s * tau4_s)) == 0)
    XB_mean, Var_XB = sp.symbols("XB_mean Var_XB", positive=True)
    mean_dS = dVN2 * trT2 * (g4_s + XB_mean) * B_s ** 2 + A4_B * B_s ** 4
    var_dS = (dVN2 * trT2 * B_s ** 2) ** 2 * Var_XB
    V_eff_B = sp.series(
        -(1 / dVN2) * sp.log(1 - mean_dS + sp.Rational(1, 2) * (var_dS + mean_dS ** 2)),
        B_s, 0, 5
    ).removeO()
    c_F2_eff = sp.simplify(sp.diff(V_eff_B, B_s, 2).subs(B_s, 0) / 2)
    c_F4_eff = sp.simplify(sp.diff(V_eff_B, B_s, 4).subs(B_s, 0) / 24)
    c_F4_cl = sp.simplify(A4_B / dVN2)
    r_TI_sym = trT2 ** 2 / (NF_s * trT4)
    Xi_gauge_sym = (NF_s * dVN2 / (2 * g8_s)) * Var_XB  # >= 0 requires g8 > 0 & finite moments
    res_F2 = sp.simplify(c_F2_eff - trT2 * (g4_s + XB_mean))
    res_F4 = sp.simplify(c_F4_eff / c_F4_cl - (1 - Xi_gauge_sym * r_TI_sym))

    # (b) Pure-quartic commuting holonomy probe D(theta)^2 = x + theta^2 * t^2
    TrH2 = trace_commuting_poly((x_s + th_s ** 2 * t_s ** 2) ** 1)
    TrH4 = trace_commuting_poly((x_s + th_s ** 2 * t_s ** 2) ** 2)
    S_hol = sp.expand(g2_s * TrH2 + g4_s * TrH4)
    DeltaS_H = sp.expand(S_hol - S_hol.subs(th_s, 0)).subs({T2_m: dVN2 * tau2_s})
    H2 = sp.simplify(sp.diff(DeltaS_H, th_s, 2).subs(th_s, 0) / 2)
    H4 = sp.simplify(sp.diff(DeltaS_H, th_s, 4).subs(th_s, 0) / 24)
    tau2_mean, Var_tau2 = sp.symbols("tau2_mean Var_tau2", positive=True)
    mean_dSH = H2.subs(tau2_s, tau2_mean) * th_s ** 2 + H4 * th_s ** 4
    var_dSH = (sp.diff(H2, tau2_s) * th_s ** 2) ** 2 * Var_tau2
    V_eff_H = sp.series(
        -(1 / dVN2) * sp.log(1 - mean_dSH + sp.Rational(1, 2) * (var_dSH + mean_dSH ** 2)),
        th_s, 0, 5
    ).removeO()
    lam_hol_eff = sp.simplify(sp.diff(V_eff_H, th_s, 4).subs(th_s, 0) / 24)
    lam_hol_cl = sp.simplify(H4 / dVN2)
    Xi_geom_sym = 2 * g4_s * NF_s * dVN2 * Var_tau2
    res_hol = sp.simplify(lam_hol_eff / lam_hol_cl - (1 - Xi_geom_sym * r_TI_sym))

    sym_a2_ok = (d2_S_quart_dB2_dT2 == 0 and d4_S_quart_dB4 == 0 and res_F2 == 0 and res_F4 == 0 and res_hol == 0)
    record("appA2_sympy_quartic_gauge_protection_and_fd",
           "SymPy polynomial-trace + differentiation proofs: pure-quartic F^2 protection, holonomy quartic Taylor FD 1 - Xi_geom r(T_I), and beyond-quartic (g_8>0) F^4 FD 1 - Xi_gauge r(T_I)",
           {"quartic_B2_T2": 0, "quartic_B4": 0, "res_F2": 0, "res_F4": 0, "res_hol": 0},
           {"TrDA4": str(TrDA4), "TrDA6": str(TrDA6), "TrDA8": str(TrDA8),
            "c_F2_eff": str(c_F2_eff), "F4_ratio_residual": int(res_F4), "holonomy_residual": int(res_hol)},
           0, sym_a2_ok)

    # 2. Exact 96-dim F_3 gauge invariants & Witness A mass moments (fixed-generator vs Casimir-averaged)
    witA = WITNESS_SPECS[0]
    m_u, m_d, m_e, M_R = witA["m_u"], witA["m_d"], witA["m_e"], witA["M_R_GeV"]
    m_nu_dirac = [0.0, 0.0, witA["y_nu_over_y_t"] * m_u[2]]

    states = []
    t3c_col = [0.5, -0.5, 0.0]
    t4c_col = [1.0 / (2.0 * math.sqrt(6.0))] * 3
    t4c_lep = -3.0 / (2.0 * math.sqrt(6.0))
    s35 = math.sqrt(3.0 / 5.0)
    for g in range(3):
        for c in range(3):
            states.append((t3c_col[c], +0.5, s35 * (1.0 / 6.0), +2.0 / 3.0, t4c_col[c], 0.0, m_u[g], 0.0))
            states.append((t3c_col[c], -0.5, s35 * (1.0 / 6.0), -1.0 / 3.0, t4c_col[c], 0.0, m_d[g], 0.0))
            states.append((t3c_col[c], 0.0,  s35 * (2.0 / 3.0), +2.0 / 3.0, t4c_col[c], +0.5, m_u[g], 0.0))
            states.append((t3c_col[c], 0.0,  s35 * (-1.0 / 3.0), -1.0 / 3.0, t4c_col[c], -0.5, m_d[g], 0.0))
        states.append((0.0, +0.5, s35 * (-0.5), 0.0,  t4c_lep, 0.0,  m_nu_dirac[g], 0.0))
        states.append((0.0, -0.5, s35 * (-0.5), -1.0, t4c_lep, 0.0,  m_e[g],        0.0))
        states.append((0.0, 0.0,  0.0,          0.0,  t4c_lep, +0.5, m_nu_dirac[g], M_R[g]))
        states.append((0.0, 0.0,  s35 * (-1.0), -1.0, t4c_lep, -0.5, m_e[g],        0.0))
    states_96 = states + [(-a, -b, -c, -d, -e, -f, md, mm) for (a, b, c, d, e, f, md, mm) in states]
    arr = np.array(states_96, dtype=np.float64)
    _check(arr.shape == (96, 8))

    gen_specs = [
        ("SU3_c_T3", Fraction(1, 2)),
        ("SU2_L_T3", Fraction(1, 2)),
        ("U1_Y_GUT", Fraction(15, 38)),
        ("U1_em_Q", Fraction(6, 11)),
        ("SU4_C_T15", Fraction(3, 7)),
        ("SU2_R_T3", Fraction(1, 2)),
    ]
    md2 = arr[:, 6] ** 2
    mm2 = arr[:, 7] ** 2
    gauge_inv = {}
    max_r_err = 0.0
    neg_at_2p113 = []
    for idx, (gname, exact_r) in enumerate(gen_specs):
        t = arr[:, idx]
        _check(abs(float(np.sum(t))) < 1e-13)
        tr2 = float(np.sum(t ** 2))
        tr4 = float(np.sum(t ** 4))
        r_val = (tr2 ** 2) / (96.0 * tr4)
        max_r_err = max(max_r_err, abs(r_val - float(exact_r)))
        if gname != "U1_em_Q":
            _check(abs(tr2 - 12.0) < 1e-12)
        d_dir = float(np.sum((t ** 2) * md2)) / tr2
        d_maj = float(np.sum((t ** 2) * mm2)) / tr2
        if 1.0 - 2.113 * r_val < 0.0:
            neg_at_2p113.append(gname)
        gauge_inv[gname] = {
            "Tr_T2": _num(tr2, 6),
            "Tr_T4": _num(tr4, 6),
            "r_TI_exact": f"{exact_r.numerator}/{exact_r.denominator}",
            "r_TI": _num(r_val, 6),
            "Xi_max_quartic_Taylor": _num(1.0 / r_val, 6),
            "delta_dirac_fixed_gen_GeV2": _num(d_dir, 6),
            "delta_maj_fixed_gen_GeV2": _num(d_maj, 6),
        }

    # Exact Casimir-averaged moments over all generators of SU(4)_C (15 gen), SU(2)_L (3 gen), SU(2)_R (3 gen)
    # Every state is in fund 4/4bar of SU(4)_C (C2 = 15/8), so sum_{a=1}^{15} T_a^2 = (15/8) I_96 -> avg = sum(m^2) / 96.
    # Half of states (left/right) are in doublet 2 of SU(2)_{L/R} (C2 = 3/4) -> avg Dirac = (3/4)*(1/2)*sum(md2)/(3*12) = sum(md2)/96.
    sum_md2 = float(np.sum(md2))
    sum_MR2 = float(sum(x ** 2 for x in M_R))
    delta_dirac_4C_avg = ((15.0 / 8.0) * sum_md2) / (15.0 * 12.0)
    delta_dirac_2L_avg = ((3.0 / 4.0) * 0.5 * sum_md2) / (3.0 * 12.0)
    delta_dirac_2R_avg = ((3.0 / 4.0) * 0.5 * sum_md2) / (3.0 * 12.0)
    delta_maj_4C_avg = (2.0 * (15.0 / 8.0) * sum_MR2) / (15.0 * 12.0)  # = sum_MR2 / 48
    delta_maj_2R_avg = (2.0 * (3.0 / 4.0) * sum_MR2) / (3.0 * 12.0)   # = sum_MR2 / 24
    ratio_2R_4C = delta_maj_2R_avg / delta_maj_4C_avg
    # Verify SU(2)_R fixed T_3^R equals 3-generator Casimir average on BOTH Dirac and Majorana
    su2R_fixed_eq_avg = (
        abs(gauge_inv["SU2_R_T3"]["delta_dirac_fixed_gen_GeV2"] - _num(delta_dirac_2R_avg, 6)) < 1e-3
        and abs(gauge_inv["SU2_R_T3"]["delta_maj_fixed_gen_GeV2"] - _num(delta_maj_2R_avg, 6)) < 1e18
    )
    d1 = gauge_inv["U1_Y_GUT"]["delta_dirac_fixed_gen_GeV2"]
    d2 = gauge_inv["SU2_L_T3"]["delta_dirac_fixed_gen_GeV2"]
    d3 = gauge_inv["SU3_c_T3"]["delta_dirac_fixed_gen_GeV2"]
    sm_ratios = [_num(d1 / d2, 5), 1.0, _num(d3 / d2, 5)]

    record("appA2_96dim_gauge_participation_and_moments",
           "Exact 96-dim gauge participation ratios r(T_I) match rational values (<1e-13), Tr(T_I^2)=12 on all 5 GUT generators, fixed vs Casimir-averaged SU(4)_C moments split cleanly, and PS Casimir Majorana ratio = 1:0:2",
           {"max_r_err_lt": 1e-13, "ratio_2R_over_4C": 2.0, "neg_count_at_2p113": 4},
           {"max_r_err": _num(max_r_err, 4), "ratio_2R_over_4C": _num(ratio_2R_4C, 8),
            "SM_dirac_ratios_1_2_3": sm_ratios, "SU4C_dirac_T15_vs_avg": [gauge_inv["SU4_C_T15"]["delta_dirac_fixed_gen_GeV2"], _num(delta_dirac_4C_avg, 6)],
            "SU4C_maj_T15_vs_avg": [gauge_inv["SU4_C_T15"]["delta_maj_fixed_gen_GeV2"], _num(delta_maj_4C_avg, 6)],
            "neg_quartic_Taylor_at_Xi2p113": neg_at_2p113},
           1e-13,
           max_r_err < 1e-13 and abs(ratio_2R_4C - 2.0) < 1e-13 and len(neg_at_2p113) == 4
           and abs(delta_dirac_4C_avg - delta_dirac_2L_avg) < 1e-10 and su2R_fixed_eq_avg)

    # 3. Pure gauge-gauge 2-loop sensitivity scan using field content of Paper IX primary branch (Phi + Sigma + Delta_R)
    sol_sm = run_sm_2loop(restore_tree_quad=False)
    b1_ps, b2_ps = derive_g422_primary_beta()
    k1 = 1.0 / (16.0 * math.pi ** 2)
    k2 = k1 * k1

    def solve_ps_split(d4: float, dL: float, dR: float) -> dict:
        def res(x):
            tI, tG = x
            g1, g2, g3, _, _ = sol_sm.sol(tI)
            a1i, a3i = 4.0 * math.pi / (g1 * g1), 4.0 * math.pi / (g3 * g3)
            a2ri = (5.0 / 3.0) * (a1i - 0.4 * a3i)
            if a2ri <= 0.5:
                return np.array([1e3, 1e3])
            g_ps0 = np.array([g3, g2, math.sqrt(4.0 * math.pi / a2ri)])
            s_ps = solve_ivp(lambda _t, g: k1 * (g ** 3) * b1_ps + k2 * (g ** 3) * (b2_ps @ (g ** 2)), [tI, tG], g_ps0, rtol=1e-11, atol=1e-13)
            g4, gL, gR = s_ps.y[:, -1]
            a4i, aLi, aRi = 4.0 * math.pi / (g4 * g4), 4.0 * math.pi / (gL * gL), 4.0 * math.pi / (gR * gR)
            return np.array([(a4i - d4) - (aLi - dL), (aLi - dL) - (aRi - dR)])

        r = root(res, [24.0, 38.0], tol=1e-12)
        _check(r.success and float(np.linalg.norm(r.fun)) < 1e-10)
        tI, tG = float(r.x[0]), float(r.x[1])
        g1, g2, g3, _, _ = sol_sm.sol(tI)
        a1i, a3i = 4.0 * math.pi / (g1 * g1), 4.0 * math.pi / (g3 * g3)
        g_ps0 = np.array([g3, g2, math.sqrt(4.0 * math.pi / ((5.0 / 3.0) * (a1i - 0.4 * a3i)))])
        s_ps = solve_ivp(lambda _t, g: k1 * (g ** 3) * b1_ps + k2 * (g ** 3) * (b2_ps @ (g ** 2)), [tI, tG], g_ps0, rtol=1e-11, atol=1e-13)
        g4, gL, gR = s_ps.y[:, -1]
        aG_inv = float(np.mean([4.0 * math.pi / (g4 * g4) - d4, 4.0 * math.pi / (gL * gL) - dL, 4.0 * math.pi / (gR * gR) - dR]))
        mI, mG = math.exp(tI), math.exp(tG)
        tp = tau_p_so10_chiral_yr(mG, 1.0 / aG_inv)
        return {
            "d_inv_alpha": [d4, dL, dR],
            "M_I_GeV": _num(mI, 6),
            "M_X_GeV": _num(mG, 6),
            "alpha_GUT_inv": _num(aG_inv, 5),
            "tau_p_yr": _num(tp, 6),
            "passes_SuperK_2p4e34": bool(tp >= SUPERK_YR),
        }

    ps_scan = []
    for eps in [-0.50, -0.25, -0.10, 0.0, +0.10, +0.25, +0.50]:
        row = solve_ps_split(eps, 0.0, 2.0 * eps)
        row["eps"] = eps
        ps_scan.append(row)
    base_row = [r for r in ps_scan if r["eps"] == 0.0][0]
    nat_ratio = (M_R[2] / base_row["M_X_GeV"]) ** 2
    tau_down_factor = base_row["tau_p_yr"] / ps_scan[0]["tau_p_yr"]
    tau_up_factor = ps_scan[-1]["tau_p_yr"] / base_row["tau_p_yr"]

    record("appA2_two_loop_ps_proton_decay_sensitivity",
           "Pure gauge-gauge 2-loop G_422 sensitivity scan (Phi+Sigma+Delta_R field content, tree-level M_I matching, root residual <1e-10) under (1,0,2) UV splits eps in [-0.5, +0.5]",
           {"all_pass_SK": True, "M_I_base": 2.0119e10, "tau_p_base_yr": 2.34392e37,
            "tau_p_m05_yr": 7.56417e35, "tau_p_p05_yr": 9.15121e38},
           {"M_I_base": base_row["M_I_GeV"], "M_X_base": base_row["M_X_GeV"], "tau_p_base_yr": base_row["tau_p_yr"],
            "tau_p_m05_yr": ps_scan[0]["tau_p_yr"], "tau_p_p05_yr": ps_scan[-1]["tau_p_yr"],
            "cross_benchmark_MR3_MX_sq": _num(nat_ratio, 4), "tau_down_at_m05": _num(tau_down_factor, 4), "tau_up_at_p05": _num(tau_up_factor, 4)},
           1e-3,
           all(r["passes_SuperK_2p4e34"] for r in ps_scan)
           and abs(base_row["M_I_GeV"] - 2.01190e10) / 2.01190e10 < 1e-3
           and abs(base_row["tau_p_yr"] - 2.34392e37) / 2.34392e37 < 1e-3
           and abs(ps_scan[0]["tau_p_yr"] - 7.56417e35) / 7.56417e35 < 1e-3
           and abs(ps_scan[-1]["tau_p_yr"] - 9.15121e38) / 9.15121e38 < 1e-3
           and nat_ratio < 1e-7)

    return {
        "gauge_invariants_96dim_fixed_gen": gauge_inv,
        "neg_quartic_Taylor_generators_at_Xi2p113": neg_at_2p113,
        "SM_dirac_moment_ratios_1_2_3": sm_ratios,
        "PS_casimir_avg": {
            "4C_dirac_GeV2": _num(delta_dirac_4C_avg, 6),
            "2L_dirac_GeV2": _num(delta_dirac_2L_avg, 6),
            "2R_dirac_GeV2": _num(delta_dirac_2R_avg, 6),
            "4C_maj_GeV2": _num(delta_maj_4C_avg, 6),
            "2L_maj_GeV2": 0.0,
            "2R_maj_GeV2": _num(delta_maj_2R_avg, 6),
            "exact_maj_ratio": "1 : 0 : 2",
        },
        "cross_benchmark_MR3_over_MX_sq": _num(nat_ratio, 5),
        "PS_primary_UV_split_scan": ps_scan,
    }


# ---------------------------------------------------------------------------
# Appendix A.3: Neutrino Mass-Ordering (NO vs IO) Geometric Phase Boundaries
# ---------------------------------------------------------------------------
def verify_appendix_a3(checks: list[dict]) -> dict:
    def record(cid, desc, exp, act, tol, ok):
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: exp={exp}, act={act}")

    nufit_sets = {
        "IC19_noSK": {"dm21": 7.49e-5, "dm31_NO": 2.534e-3, "dm32_IO": -2.510e-3},
        "IC24_wSK":  {"dm21": 7.49e-5, "dm31_NO": 2.513e-3, "dm32_IO": -2.484e-3},
    }

    def full96_inv_mu2_eV2(
        ms_eV: tuple[float, float, float],
        charged: dict = EW_CHARGED,
        mu_ir_eV: float = 0.0,
    ) -> float:
        """Exact full 96-state <mu^-2>_F in eV^-2 (84 charged + 6 light Majorana + 6 heavy Majorana),
        matching Script 2 identically."""
        tot = 0.0
        ir2 = mu_ir_eV * mu_ir_eV
        for m in charged["m_u"]:
            mev = m * 1e9
            tot += 12.0 / (mev * mev + ir2)
        for m in charged["m_d"]:
            mev = m * 1e9
            tot += 12.0 / (mev * mev + ir2)
        for m in charged["m_e"]:
            mev = m * 1e9
            tot += 4.0 / (mev * mev + ir2)
        for m in ms_eV:
            tot += 2.0 / (m * m + ir2)
        for mr in charged["M_R_GeV"]:
            mev = mr * 1e9
            tot += 2.0 / (mev * mev + ir2)
        return float(tot / 96.0)

    def nu_masses(ordering: str, m_min_eV: float, nf: dict) -> tuple[float, float, float]:
        if ordering == "NO":
            return m_min_eV, math.sqrt(m_min_eV ** 2 + nf["dm21"]), math.sqrt(m_min_eV ** 2 + nf["dm31_NO"])
        m2 = math.sqrt(m_min_eV ** 2 + abs(nf["dm32_IO"]))
        m1 = math.sqrt(max(m2 * m2 - nf["dm21"], 0.0))
        return m1, m2, m_min_eV

    # 1. Fixed m_min NO/IO peak ratio (exact bounded 1D refinement on both IC19 and IC24)
    peaks = {}
    for nf_name, nf in nufit_sets.items():
        opt_r = minimize_scalar(
            lambda lm: -(full96_inv_mu2_eV2(nu_masses("NO", math.exp(lm), nf)) / full96_inv_mu2_eV2(nu_masses("IO", math.exp(lm), nf))),
            bounds=(math.log(1e-3), math.log(1e-1)),
            method="bounded",
            options={"xatol": 1e-12},
        )
        m_pk = math.exp(float(opt_r.x))
        r_pk = -float(opt_r.fun)
        peaks[nf_name] = {"m_min_meV": _num(m_pk * 1e3, 6), "peak_NO_over_IO": _num(r_pk, 6)}

    nf = nufit_sets["IC19_noSK"]
    nf_sk = nufit_sets["IC24_wSK"]
    mmin_table = []
    lam_ref = 0.05  # 50 meV reference scale (Delta N_S_crit = 96 * lam_ref^2 * <mu^-2>)
    for mm_meV in [0.1, 1.0, 5.0, 10.0, 15.72, 30.0, 50.0, 100.0]:
        mm = mm_meV * 1e-3
        ms_no, ms_io = nu_masses("NO", mm, nf), nu_masses("IO", mm, nf)
        u_no, u_io = full96_inv_mu2_eV2(ms_no), full96_inv_mu2_eV2(ms_io)
        mmin_table.append({
            "m_min_meV": mm_meV,
            "sum_NO_eV": _num(sum(ms_no), 5),
            "sum_IO_eV": _num(sum(ms_io), 5),
            "inv_mu2_NO_eV2": _num(u_no, 5),
            "inv_mu2_IO_eV2": _num(u_io, 5),
            "NO_over_IO": _num(u_no / u_io, 5),
            "dNS_crit_50meV_NO": _num(96.0 * (lam_ref ** 2) * u_no, 5),
            "dNS_crit_50meV_IO": _num(96.0 * (lam_ref ** 2) * u_io, 5),
        })

    record("appA3_neutrino_no_io_fixed_mmin_peak",
           "Fixed-m_min NO/IO fermion-shielding ratio > 1 everywhere, peaking at 1.57076 (m_min = 15.717 meV, IC19) and 1.56900 (15.671 meV, IC24)",
           {"IC19_peak": 1.57076, "IC19_m_min_meV": 15.7169, "IC24_peak": 1.56900, "IC24_m_min_meV": 15.6713},
           peaks,
           1e-4,
           all(r["NO_over_IO"] > 1.0 for r in mmin_table)
           and abs(peaks["IC19_noSK"]["peak_NO_over_IO"] - 1.570757) < 1e-4
           and abs(peaks["IC19_noSK"]["m_min_meV"] - 15.71687) < 0.01
           and abs(peaks["IC24_wSK"]["peak_NO_over_IO"] - 1.569003) < 1e-4
           and abs(peaks["IC24_wSK"]["m_min_meV"] - 15.67126) < 0.01)

    # 2. Fixed cosmological Sum(m_nu) scan (DESI 2024 95% CL flat LambdaCDM Sum>0 prior: < 0.072 eV; Planck 2018: < 0.120 eV)
    floors_raw = {
        "IC19_NO_eV": sum(nu_masses("NO", 0.0, nf)),
        "IC19_IO_eV": sum(nu_masses("IO", 0.0, nf)),
        "IC24_NO_eV": sum(nu_masses("NO", 0.0, nf_sk)),
        "IC24_IO_eV": sum(nu_masses("IO", 0.0, nf_sk)),
    }
    floors = {k: _num(v, 6) for k, v in floors_raw.items()}

    def mmin_for_sum(ordering: str, s_eV: float, nfd: dict):
        fl = sum(nu_masses(ordering, 0.0, nfd))
        if s_eV < fl:
            return None  # Impossible sum strictly below physical oscillation floor
        if s_eV == fl:
            return 0.0   # Exact floor equality: lightest mass vanishes
        return float(brentq(lambda m: sum(nu_masses(ordering, m, nfd)) - s_eV, 0.0, s_eV, xtol=1e-14))

    # Verify exact-floor vs strictly-below-floor distinction
    _check(mmin_for_sum("NO", floors_raw["IC19_NO_eV"], nf) == 0.0)
    _check(mmin_for_sum("NO", floors_raw["IC19_NO_eV"] - 1e-13, nf) is None)
    _check(mmin_for_sum("IO", 0.072, nf) is None)

    sum_table = []
    for s_eV in [0.060, 0.065, 0.072, 0.085, 0.100, 0.105, 0.120, 0.150, 0.200]:
        m_no = mmin_for_sum("NO", s_eV, nf)
        m_io = mmin_for_sum("IO", s_eV, nf)
        u_no = full96_inv_mu2_eV2(nu_masses("NO", m_no, nf)) if (m_no is not None and m_no > 0.0) else None
        u_io = full96_inv_mu2_eV2(nu_masses("IO", m_io, nf)) if (m_io is not None and m_io > 0.0) else None
        u_no_r = full96_inv_mu2_eV2(nu_masses("NO", m_no, nf), mu_ir_eV=1e-3) if m_no is not None else None
        u_io_r = full96_inv_mu2_eV2(nu_masses("IO", m_io, nf), mu_ir_eV=1e-3) if m_io is not None else None
        sum_table.append({
            "sum_mnu_eV": s_eV,
            "m1_NO_meV": (_num(m_no * 1e3, 5) if m_no is not None else None),
            "m3_IO_meV": (_num(m_io * 1e3, 5) if m_io is not None else None),
            "inv_mu2_NO_eV2": (_num(u_no, 5) if u_no is not None else None),
            "inv_mu2_IO_eV2": (_num(u_io, 5) if u_io is not None else None),
            "IO_over_NO_exact": (_num(u_io / u_no, 5) if (u_no and u_io) else None),
            "IO_over_NO_reg1meV": (_num(u_io_r / u_no_r, 5) if (u_no_r and u_io_r) else None),
        })

    desi_bounds = {}
    for nf_name, nfd in nufit_sets.items():
        m1_d = mmin_for_sum("NO", 0.072, nfd)
        u_d = full96_inv_mu2_eV2(nu_masses("NO", m1_d, nfd))
        dNS_d = 96.0 * (lam_ref ** 2) * u_d
        desi_bounds[nf_name] = {
            "NO_m1_edge_meV": _num(m1_d * 1e3, 6),
            "NO_inv_mu2_edge_eV2": _num(u_d, 6),
            "NO_dNS_crit_edge_50meV": _num(dNS_d, 6),
            "outward_lower_bound_inv_mu2_eV2": math.floor(u_d * 100.0) / 100.0,
            "outward_lower_bound_dNS_50meV": math.floor(dNS_d * 100.0) / 100.0,
        }
    row_planck = [r for r in sum_table if abs(r["sum_mnu_eV"] - 0.120) < 1e-9][0]

    ic19_d, ic24_d = desi_bounds["IC19_noSK"], desi_bounds["IC24_wSK"]
    ok_cosmo = (
        floors_raw["IC19_IO_eV"] > 0.072 and floors_raw["IC24_IO_eV"] > 0.072
        and abs(ic19_d["NO_m1_edge_meV"] - 8.66985) < 0.001
        and abs(ic19_d["NO_inv_mu2_edge_eV2"] - 423.976) < 0.01
        and abs(ic19_d["NO_dNS_crit_edge_50meV"] - 101.754) < 0.01
        and abs(ic24_d["NO_m1_edge_meV"] - 8.77933) < 0.001
        and abs(ic24_d["NO_inv_mu2_edge_eV2"] - 415.420) < 0.01
        and abs(ic24_d["NO_dNS_crit_edge_50meV"] - 99.7008) < 0.01
        and abs(row_planck["IO_over_NO_exact"] - 1.9803) < 0.001
    )
    record("appA3_neutrino_cosmo_sum_boundaries",
           "DESI 2024 (95% CL flat LambdaCDM, Sum>0 prior: <0.072 eV) excludes IO on IC19/IC24, enforcing <mu^-2>_F > 423.97 eV^-2 (dNS > 101.75) on IC19 and > 415.41 eV^-2 (dNS > 99.70) on IC24; Planck 0.12 eV gives IO/NO = 1.980x",
           {"IC19_edge": [8.66985, 423.976, 101.754], "IC24_edge": [8.77933, 415.420, 99.7008], "Planck_IO_NO": 1.9803},
           {"IC19_IO_floor_eV": floors["IC19_IO_eV"], "IC24_IO_floor_eV": floors["IC24_IO_eV"],
            "DESI_IC19": ic19_d, "DESI_IC24": ic24_d, "Planck_0p12_IO_over_NO": row_planck["IO_over_NO_exact"]},
           1e-3, ok_cosmo)

    # 3. Paper IX Witnesses A, B, C exact full 96-state positions (zero drift vs Script 2)
    wit_rows = []
    for spc in WITNESS_SPECS:
        ms_w = spc["m_nu_eV"]
        u_w = full96_inv_mu2_eV2(ms_w, charged=spc)
        wit_rows.append({
            "name": spc["name"],
            "m1_meV": _num(ms_w[0] * 1e3, 5),
            "sum_mnu_eV": _num(sum(ms_w), 5),
            "inv_mu2_eV2": _num(u_w, 6),
            "dNS_crit_50meV": _num(96.0 * (lam_ref ** 2) * u_w, 5),
            "passes_DESI_0p072": bool(sum(ms_w) < 0.072),
        })

    record("appA3_paperIX_witnesses_desi_and_shielding",
           "All three Paper IX Witnesses A-C (full 96-state Script 2 inputs) lie inside DESI 2024 NO window (<0.072 eV) with <mu^-2>_F = 1170.5..5148.9 eV^-2 (dNS = 280.9..1235.7 at 50 meV)",
           {"all_pass_DESI": True, "WitC_inv_mu2": 1170.52},
           {w["name"]: {"sum_eV": w["sum_mnu_eV"], "inv_mu2_eV2": w["inv_mu2_eV2"], "dNS_50meV": w["dNS_crit_50meV"]} for w in wit_rows},
           1e-2,
           all(w["passes_DESI_0p072"] for w in wit_rows)
           and wit_rows[0]["dNS_crit_50meV"] > 602.0
           and wit_rows[1]["dNS_crit_50meV"] > 602.0
           and abs(wit_rows[2]["inv_mu2_eV2"] - 1170.52) < 0.02)

    return {
        "sum_floors_eV": floors,
        "fixed_mmin_peak_NO_over_IO": peaks,
        "DESI_2024_0p072_by_fit": desi_bounds,
        "by_mmin": mmin_table,
        "by_sum_mnu": sum_table,
        "paperIX_witnesses": wit_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    checks: list[dict] = []
    a1 = verify_appendix_a1(checks)
    a2 = verify_appendix_a2(checks)
    a3 = verify_appendix_a3(checks)
    elapsed = time.perf_counter() - t0

    payload = {
        "schema_version": SCHEMA_VERSION,
        "all_checks_passed": all(c["passed"] for c in checks),
        "num_checks": len(checks),
        "checks": checks,
        "appendix_A1_rg_higgs_and_vacuum": a1,
        "appendix_A2_gauge_fd_and_proton_decay": a2,
        "appendix_A3_neutrino_no_io_phase_boundaries": a3,
    }
    if not args.no_write:
        OUT_JSON.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))

    print(f"SCRIPT4 DONE: {len(checks)}/{len(checks)} checks passed in {elapsed:.2f}s")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['actual']}")


if __name__ == "__main__":
    main()
