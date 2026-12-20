"""Paper XVI Script 3: Peccei-Quinn Axion Structural Dichotomy & SO(10) 10_F KSVZ-GUT
Completion (N_DW = 1, E/N = 8/3), 16-Scalar Exact-Rational KKT Positivity at M_I,
Full 3-Generation Non-PQ 19-Observable Algebraic Flavor Reconstruction (with Exact
Machacek-Vaughn Verified 1-Loop Matrix Yukawa RGEs on the Consistent PQ-10F Gauge
Trajectory), and Signed W_R-Included Boltzmann Leptogenesis Benchmarks.

Standalone pure 7-bit ASCII, zero PyTorch (numpy + scipy only), deterministic.
Imports dynamical H_15 unification utilities from sibling Script 2 and loads Script 2 JSON.
"""
import os


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
from scipy.special import kn

ANC_DIR = Path(__file__).resolve().parent
if str(ANC_DIR) not in sys.path:
    sys.path.insert(0, str(ANC_DIR))

import verify_dynamical_h15_203sc_rge_and_sos_cert as s2

# ---------------------------------------------------------------------------
# Physical Constants (Huang & Zhou 2020 Table 2, PDG 2024, NuFIT 6.0 IC24 w/ SK,
# Planck 2018, DESI 2024)
# ---------------------------------------------------------------------------
V_EW = 246.21965             # GeV (Fermi constant v_F = (sqrt(2) G_F)^(-1/2))
V_H = V_EW / math.sqrt(2.0)  # 174.1036 GeV
V_HZ = 246.0 / math.sqrt(2.0)  # 173.9483 GeV (Huang & Zhou 2020/2021 Table 2 v=246 GeV convention)
ALPHA_EM = 1.0 / 137.035999084
M_PL = 1.22089e19            # GeV (unreduced Planck mass)
G_STAR = 106.75              # SM relativistic degrees of freedom
G_STAR_S0 = 43.0 / 11.0
C_SPH = 28.0 / 79.0
ETA_B_PREFAC = C_SPH * (3.0 / 4.0) * (G_STAR_S0 / G_STAR)  # 0.0097312...
ETA_B_OBS = 6.12e-10         # Planck 2018 (6.12 +/- 0.04)e-10
M_STAR_EV = 1.08e-3          # eV (equilibrium neutrino mass scale m_*)
K1 = 1.0 / (16.0 * math.pi * math.pi)
K2 = K1 * K1

# Running MS-bar fermion masses at mu = M_Z (GeV) verbatim from Huang & Zhou (2020, arXiv:2009.04851, Table 2):
MASS_MZ_QUARKS_UP = np.array([1.23e-3, 0.620, 168.26], dtype=np.float64)        # u, c, t at M_Z
MASS_MZ_QUARKS_DN = np.array([2.67e-3, 53.16e-3, 2.839], dtype=np.float64)      # d, s, b at M_Z
MASS_MZ_LEPTONS = np.array([0.48307e-3, 0.101766, 1.72856], dtype=np.float64)   # e, mu, tau at M_Z

# PDG 2024 CKM standard parameters at M_Z:
CKM_S12 = 0.22501
CKM_S23 = 0.04183
CKM_S13 = 0.003732
CKM_DELTA = 1.147  # rad (65.7 deg)

# NuFIT 6.0 (2024, arXiv:2410.05380) Normal Ordering, single consistent column: IC24 with SK-atm!
NUFIT6_DM2_21 = 7.49e-5       # eV^2
NUFIT6_DM2_31 = 2.513e-3      # eV^2
NUFIT6_TH12_DEG = 33.68
NUFIT6_TH23_DEG = 43.3
NUFIT6_TH13_DEG = 8.56
NUFIT6_DCP_DEG = 212.0


def _num(x: float, sig: int = 8) -> float:
    if x == 0.0:
        return 0.0
    return float(f"{float(x):.{sig}g}")


def _frac_floor_decimal_float(f: Fraction, decimals: int = 7) -> float:
    scale = 10 ** decimals
    q = (f.numerator * scale) // f.denominator
    val = q / scale
    if Fraction.from_float(val) > f:
        val = math.nextafter(val, -math.inf)
    return val


# ---------------------------------------------------------------------------
# 1. Exact-Rational 31-Face KKT Positivity on S^15 at M_I (14-Scalar + sigma)
# ---------------------------------------------------------------------------
def exact_minV_16_frac(c6: np.ndarray, lam_sig: float, lam_sB: float, lam_sD: float) -> Fraction:
    """Exact rational minimum of the 16-real-scalar G_3221 x U(1)_PQ quartic potential on S^15
    at a fixed RG slice (M_I):
      V_16 = V_14(B, Delta_R) + lam_sig |sigma|^4 + lam_sB |sigma|^2 Tr(B^dag B) + lam_sD |sigma|^2 Tr(D^dag D).
    Using simplex variables u = 2*(x1, x2, y1, y2, z) with sum u_i = 1, u_i >= 0, V_16(u) = (1/4) u^T M u
    is minimized exactly over all 2^5 - 1 = 31 nonempty simplicial faces in exact Fraction arithmetic.
    """
    c = [Fraction.from_float(float(v)) for v in c6]
    ls = Fraction.from_float(float(lam_sig))
    lsB = Fraction.from_float(float(lam_sB))
    lsD = Fraction.from_float(float(lam_sD))
    z0 = Fraction(0)
    h = Fraction(1, 2)
    M = [[z0] * 5 for _ in range(5)]
    M[0][0] = c[0] + c[1]; M[1][1] = c[0] + c[1]
    M[0][1] = M[1][0] = c[0]
    M[2][2] = c[2] + c[3]; M[3][3] = c[2] + c[3]
    M[2][3] = M[3][2] = c[2]
    M[0][2] = M[2][0] = h * (c[4] + c[5])
    M[1][3] = M[3][1] = h * (c[4] + c[5])
    M[0][3] = M[3][0] = h * c[4]
    M[1][2] = M[2][1] = h * c[4]
    M[4][4] = ls
    M[0][4] = M[4][0] = h * lsB
    M[1][4] = M[4][1] = h * lsB
    M[2][4] = M[4][2] = h * lsD
    M[3][4] = M[4][3] = h * lsD

    def solve_rat_linear(A_mat, b_vec):
        n = len(b_vec)
        aug = [row[:] + [b_vec[i]] for i, row in enumerate(A_mat)]
        for col in range(n):
            piv = None
            for r in range(col, n):
                if aug[r][col] != 0:
                    piv = r
                    break
            if piv is None:
                return None
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for c_i in range(col, n + 1):
                aug[col][c_i] /= pv
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    for c_i in range(col, n + 1):
                        aug[r][c_i] -= fac * aug[col][c_i]
        return [aug[i][n] for i in range(n)]

    best = None
    for mask in range(1, 32):
        idx = [i for i in range(5) if (mask >> i) & 1]
        k = len(idx)
        if k == 1:
            i0 = idx[0]
            val = M[i0][i0] / 4
            if best is None or val < best:
                best = val
            continue
        A = [[z0] * (k + 1) for _ in range(k + 1)]
        for r_i, ir in enumerate(idx):
            for c_i, ic in enumerate(idx):
                A[r_i][c_i] = M[ir][ic]
            A[r_i][k] = Fraction(1)
            A[k][r_i] = Fraction(1)
        b = [z0] * k + [Fraction(1)]
        sol = solve_rat_linear(A, b)
        if sol is None:
            continue
        u_sub = sol[:k]
        if all(x >= 0 for x in u_sub):
            qval = z0
            for r_i, ir in enumerate(idx):
                for c_i, ic in enumerate(idx):
                    qval += u_sub[r_i] * M[ir][ic] * u_sub[c_i]
            val = qval / 4
            if best is None or val < best:
                best = val
    _check(best is not None)
    return best


def verify_kkt16_against_monte_carlo(c6: np.ndarray, lam_sig: float, lam_sB: float, lam_sD: float) -> dict:
    min_frac = exact_minV_16_frac(c6, lam_sig, lam_sB, lam_sD)
    min_down = _frac_floor_decimal_float(min_frac, 7)
    _check(min_frac > 0 and min_down > 0.0)

    rng = np.random.default_rng(160416)
    mc_min = 1e9
    for _ in range(4000):
        v = rng.normal(size=16)
        v /= np.linalg.norm(v)
        B = (v[:4] + 1j * v[4:8]).reshape(2, 2) / math.sqrt(2.0)
        d0, d1, d2 = (v[8] + 1j * v[9]) / math.sqrt(2.0), (v[10] + 1j * v[11]) / math.sqrt(2.0), (v[12] + 1j * v[13]) / math.sqrt(2.0)
        D = np.array([[d0, d1 / math.sqrt(2.0)], [d1 / math.sqrt(2.0), d2]], dtype=np.complex128)
        sig2 = 0.5 * (v[14] ** 2 + v[15] ** 2)
        BB = B.conj().T @ B
        DD = D.conj().T @ D
        tB = float(np.real(np.trace(BB)))
        tD = float(np.real(np.trace(DD)))
        tBB2 = float(np.real(np.trace(BB @ BB)))
        tDD2 = float(np.real(np.trace(DD @ DD)))
        tBD = float(np.real(np.trace(BB @ DD)))
        _check(abs(tB + tD + sig2 - 0.5) < 1e-13)
        val = (c6[0] * tB * tB + c6[1] * tBB2 + c6[2] * tD * tD + c6[3] * tDD2
               + c6[4] * tB * tD + c6[5] * tBD
               + lam_sig * (sig2 ** 2) + lam_sB * sig2 * tB + lam_sD * sig2 * tD)
        if val < mc_min:
            mc_min = val
    _check(mc_min >= float(min_frac) - 1e-12)
    return {
        "evaluated_scale": "M_I_slice_only",
        "portal_inputs": {"lam_sig": lam_sig, "lam_sB": lam_sB, "lam_sD": lam_sD},
        "exact_rational_minV_16_floor": min_down,
        "exact_rational_minV_16_float": _num(float(min_frac), 8),
        "mc_4000_minV_16": _num(mc_min, 7),
        "mc_geq_kkt_verified": True,
    }


# ---------------------------------------------------------------------------
# 2. Theorem 4.1: Constructive PQ-CKM-Seesaw Dichotomy & 10_F KSVZ-GUT
# ---------------------------------------------------------------------------
def build_ckm_matrix() -> np.ndarray:
    s12, s23, s13 = CKM_S12, CKM_S23, CKM_S13
    c12, c23, c13 = math.sqrt(1 - s12 * s12), math.sqrt(1 - s23 * s23), math.sqrt(1 - s13 * s13)
    ed = np.exp(-1j * CKM_DELTA)
    ep = np.exp(1j * CKM_DELTA)
    V = np.array([
        [c12 * c13, s12 * c13, s13 * ed],
        [-s12 * c23 - c12 * s23 * s13 * ep, c12 * c23 - s12 * s23 * s13 * ep, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * ep, -c12 * s23 - s12 * c23 * s13 * ep, c23 * c13],
    ], dtype=np.complex128)
    _check(float(np.max(np.abs(V.conj().T @ V - np.eye(3)))) < 1e-14)
    return V


def build_pmns_matrix() -> np.ndarray:
    t12 = math.radians(NUFIT6_TH12_DEG)
    t23 = math.radians(NUFIT6_TH23_DEG)
    t13 = math.radians(NUFIT6_TH13_DEG)
    dcp = math.radians(NUFIT6_DCP_DEG)
    s12, c12 = math.sin(t12), math.cos(t12)
    s23, c23 = math.sin(t23), math.cos(t23)
    s13, c13 = math.sin(t13), math.cos(t13)
    ed = np.exp(-1j * dcp)
    ep = np.exp(1j * dcp)
    U = np.array([
        [c12 * c13, s12 * c13, s13 * ed],
        [-s12 * c23 - c12 * s23 * s13 * ep, c12 * c23 - s12 * s23 * s13 * ep, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * ep, -c12 * s23 - s12 * c23 * s13 * ep, c23 * c13],
    ], dtype=np.complex128)
    _check(float(np.max(np.abs(U.conj().T @ U - np.eye(3)))) < 1e-14)
    return U


def solve_10F_unification_with_threshold(lgMI: float, M_10F: float | None = None, at_MC: bool = False) -> dict:
    """Exact 2-loop pure-gauge unification for the dynamical-H_15 + 1-Weyl SO(10) 10_F model,
    activating 10_F at its physical mass threshold M_10F >= M_I (or exactly at M_10F = M_C when at_MC=True)."""
    MI = 10.0 ** lgMI
    tI = math.log(MI)
    if not at_MC:
        _check(M_10F is not None and M_10F >= MI * (1.0 - 1e-12))
    sol_sm = s2.run_sm_2loop()
    g1I, g2I, g3I, _, _ = [float(x) for x in sol_sm.sol(tI)]
    min_lam_sm = float(np.min(sol_sm.sol(np.linspace(math.log(s2.M_T_CEN), tI, 300))[4]))
    gRI_grid = np.linspace(0.45, 0.72, 240)
    b1_3_0 = s2.B1_3221_14.copy(); B2_3_0 = s2.B2_3221_14.copy()
    b1_4_0 = s2.B1_422_203.copy(); B2_4_0 = s2.B2_422_203.copy()
    dB2_3_10F = np.zeros((4, 4))
    dB2_3_10F[0, 0] = 38.0 / 3.0; dB2_3_10F[1, 1] = 49.0 / 6.0; dB2_3_10F[2, 2] = 49.0 / 6.0; dB2_3_10F[3, 3] = 1.0 / 3.0
    dB2_3_10F[0, 3] = 1.0 / 3.0; dB2_3_10F[3, 0] = 8.0 / 3.0; dB2_3_10F[1, 2] = 1.5; dB2_3_10F[2, 1] = 1.5
    dB2_4_10F = np.zeros((3, 3))
    dB2_4_10F[0, 0] = 55.0 / 3.0; dB2_4_10F[1, 1] = 49.0 / 6.0; dB2_4_10F[2, 2] = 49.0 / 6.0
    dB2_4_10F[1, 2] = 1.5; dB2_4_10F[2, 1] = 1.5

    b1_3_10 = b1_3_0 + 2.0 / 3.0; B2_3_10 = B2_3_0 + dB2_3_10F
    b1_4_10 = b1_4_0 + 2.0 / 3.0; B2_4_10 = B2_4_0 + dB2_4_10F
    tMax = math.log(1.0e19)
    t10 = tMax if at_MC else math.log(max(MI, float(M_10F)))

    def eval_gR(gR_I: float):
        # 1/alpha_Y = (3/5)/alpha_R + (2/5)/alpha_BL => 1/gBL^2 = (5/2)*(1/g1^2 - (3/5)/gR^2)
        inv_gBL2 = 2.5 * (1.0 / (g1I * g1I) - 0.6 / (gR_I * gR_I))
        if inv_gBL2 <= 0.0:
            return None
        gBL_I = 1.0 / math.sqrt(inv_gBL2)
        if gBL_I >= g3I:
            return None
        g_cur = np.array([g3I, g2I, gR_I, gBL_I], dtype=np.float64)
        def ev_mc(_t, g):
            return g[0] - g[3]
        ev_mc.terminal = True; ev_mc.direction = -1
        tC = None; g4C = gLC = gRC = None
        # Segment 1: [M_I, min(M_10F, M_C)] without 10_F (if M_10F > M_I or at_MC):
        if at_MC or t10 > tI + 1e-12:
            s_lo = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_3_0 + K2 * (g ** 3) * (B2_3_0 @ (g * g)),
                             [tI, t10], g_cur, method="Radau", events=ev_mc, rtol=1e-11, atol=1e-13)
            if not s_lo.success:
                return None
            if len(s_lo.t_events[0]) > 0:
                tC = float(s_lo.t_events[0][0])
                g4C, gLC, gRC, _ = [float(x) for x in s_lo.y_events[0][0]]
            else:
                g_cur = s_lo.y[:, -1]
        # Segment 2: [M_10F, M_C] with 10_F until g3 = gBL (if not already crossed in Segment 1):
        if tC is None:
            if at_MC:
                return None
            s_hi = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_3_10 + K2 * (g ** 3) * (B2_3_10 @ (g * g)),
                             [t10, tMax], g_cur, method="Radau", events=ev_mc, rtol=1e-11, atol=1e-13)
            if not s_hi.success or len(s_hi.t_events[0]) == 0:
                return None
            tC = float(s_hi.t_events[0][0])
            g4C, gLC, gRC, _ = [float(x) for x in s_hi.y_events[0][0]]
        # Segment 3: [M_C, M_X] in G_422 with H_15 + 10_F (activating 10_F at M_C if at_MC else max(M_C, M_10F)):
        def ev_mx(_t, g):
            return g[0] - g[1]
        ev_mx.terminal = True
        g4_start = [g4C, gLC, gRC]
        t4_start = tC
        if (not at_MC) and (t10 > tC + 1e-12):
            s4_pre = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_4_0 + K2 * (g ** 3) * (B2_4_0 @ (g * g)),
                               [tC, t10], g4_start, method="Radau", events=ev_mx, rtol=1e-11, atol=1e-13)
            if not s4_pre.success:
                return None
            if len(s4_pre.t_events[0]) > 0:
                tX = float(s4_pre.t_events[0][0])
                g4X, gLX, gRX = [float(x) for x in s4_pre.y_events[0][0]]
                return (gRX - gLX, tC, tX, g4X, gBL_I, g4C, gLC, gRC)
            g4_start = [float(x) for x in s4_pre.y[:, -1]]
            t4_start = t10
        s4 = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_4_10 + K2 * (g ** 3) * (B2_4_10 @ (g * g)),
                       [t4_start, tMax], g4_start, method="Radau", events=ev_mx, rtol=1e-11, atol=1e-13)
        if not s4.success or len(s4.t_events[0]) == 0:
            return None
        tX = float(s4.t_events[0][0])
        g4X, gLX, gRX = [float(x) for x in s4.y_events[0][0]]
        return (gRX - gLX, tC, tX, g4X, gBL_I, g4C, gLC, gRC)

    prev = None
    root_gR = None
    for gR in gRI_grid:
        res = eval_gR(float(gR))
        if res is None:
            continue
        if prev is not None and prev[1] * res[0] <= 0.0:
            root_gR = float(brentq(lambda x: eval_gR(x)[0], prev[0], float(gR), xtol=1e-11))
            break
        prev = (float(gR), res[0])
    _check(root_gR is not None, f"Failed to unify 10_F at lgMI={lgMI}, M_10F={M_10F}, at_MC={at_MC}")
    diff, tC, tX, gX, gBL_I, g4C, gLC, gRC = eval_gR(root_gR)
    _check(abs(diff) < 1e-9)
    MC, MX = math.exp(tC), math.exp(tX)
    tau_p = s2.calibrated_tau_p(MX, gX)
    return {
        "MI": MI, "M_10F": MC if at_MC else max(MI, float(M_10F)), "MC": MC, "MX": MX,
        "gX": gX, "g3I": g3I, "g2I": g2I, "gR_I": root_gR, "gBL_I": gBL_I,
        "g4C": g4C, "gLC": gLC, "gRC": gRC,
        "tau_p": tau_p, "min_lam_sm": min_lam_sm,
        "b1_3221_10F": b1_3_10, "B2_3221_10F": B2_3_10,
        "b1_422_10F": b1_4_10, "B2_422_10F": B2_4_10,
    }


def analyze_pq_axion_dichotomy(d1_info: dict, c14_I_d1: np.ndarray) -> tuple[dict, dict]:
    """Verifies Theorem 4.1 constructively:
    (a) Generation-universal single-bidoublet DFSZ-CKM no-go (numerical check |V_CKM - I| < 1e-15);
    (b) Consistent two-bidoublet DFSZ-I charge assignment (X(Q_L)=X(L_L)=0, X(Q_R)=X(L_R)=-1/2,
        X(Phi)=+1/2, X(Sigma_15)=-1/2, X(Delta_R)=+1, X(S)=+1 -> Y_1 Phi + S_2 tilde(Sigma_15)),
        explicit anomaly sum N_DW=3 (modulo SU(2)_R center identification), E/N=8/3, 2-loop
        unification, and scanned continuous relaxation of tree-level M_I 3-gen seesaw tension;
    (c) 1-Weyl SO(10) 10_F KSVZ-GUT completion (exact gauge anomaly cancellation, N_DW=1, E/N=8/3,
        exact threshold-matched 2-loop unification for locked v_R and decoupled DM v_sigma);
    (d) Exact-rational 31-face KKT positivity on S^15 at M_I using matching portals (0.12, 0.05, 0.05).
    """
    # (a) Constructive check of generation-universal 1-bidoublet DFSZ-CKM obstruction:
    rng_ckm = np.random.default_rng(1641)
    Yq_test = rng_ckm.normal(size=(3, 3)) + 1j * rng_ckm.normal(size=(3, 3))
    sb_t, cb_t = 0.9, math.sqrt(1.0 - 0.81)
    _, _, V_no_ytilde = extract_ckm_and_masses(V_H * sb_t * Yq_test, V_H * cb_t * Yq_test)
    # Up to diagonal phase redefinition of quarks, |V_ij| must equal I_3:
    vckm_dev_ytilde0 = float(np.max(np.abs(np.abs(V_no_ytilde) - np.eye(3))))
    _check(vckm_dev_ytilde0 < 1e-14)

    # (b) Two-bidoublet DFSZ-I with ONE unambiguous charge convention and physical PQ period 2 pi:
    #   X(Q_L)=X(L_L)=0, X(Q_R)=X(L_R)=-1/2, X(Phi)=+1/2, X(Sigma_15)=-1/2, X(Delta_R)=+1, X(S)=+1,
    #   with phase-locking trilinear mu_S S Tr(Phi^dag Sigma_15) [X = +1 - 1/2 - 1/2 = 0] and
    #   allowed Yukawas -L_Y = Q_L_bar (Y_1 Phi + S_2 tilde(Sigma_15)) Q_R + L_L_bar (Y_1 Phi - 3 S_2 tilde(Sigma_15)) L_R
    #   + (1/2) L_R^T C f_R Delta_R L_R + h.c.
    #   Because X(S) = +1, <S> -> e^{i theta} <S> has fundamental period 2 pi.
    #   Over 3 generations of Weyl (u_R^c, d_R^c, e_R^c) with X(f_R^c) = -X(f_R) = +1/2:
    X_fRc_dfsz = 0.5
    X_S_dfsz = 1.0
    N_qcd_dfsz = 3.0 * (X_fRc_dfsz * 0.5 + X_fRc_dfsz * 0.5)  # 3 gens x (u_R^c + d_R^c) = 3/2
    E_em_dfsz = 3.0 * X_fRc_dfsz * (3.0 * (4.0 / 9.0) + 3.0 * (1.0 / 9.0) + 1.0)  # 3 * (1/2) * (8/3) = 4
    E_over_N_dfsz = E_em_dfsz / N_qcd_dfsz
    N_DW_dfsz = int(round(abs(2.0 * N_qcd_dfsz / X_S_dfsz)))
    _check(abs(E_over_N_dfsz - 8.0 / 3.0) < 1e-15 and N_DW_dfsz == 3)

    b1_3_orig = s2.B1_3221_14.copy(); B2_3_orig = s2.B2_3221_14.copy()
    dB2_3_2b = np.zeros((4, 4))
    dB2_3_2b[1, 1] = 13.0 / 3.0; dB2_3_2b[2, 2] = 13.0 / 3.0; dB2_3_2b[1, 2] = 3.0; dB2_3_2b[2, 1] = 3.0
    s2.B1_3221_14 = b1_3_orig + np.array([0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0])
    s2.B2_3221_14 = B2_3_orig + dB2_3_2b
    u_2bid = s2.solve_two_stage_unification(10.05, include_H15=True)
    _check(u_2bid is not None and u_2bid["MC"] > 7.9e14 and u_2bid["min_lam_sm"] > 0.0)
    s2.B1_3221_14 = b1_3_orig; s2.B2_3221_14 = B2_3_orig

    # Scanned 3-generation U_R-independent relaxation of the tree-level SU(4)_C Clebsch mass relation
    # evaluated at M_I (illustrative low-scale texture estimate; neglects M_C -> M_I quark-lepton RG splitting):
    #   M_u = A M_d + B M_e,   M_D = 3 B M_d + (A - 2 B) M_e  =>  B M_D = (A - 2 B) M_u - (A + B)(A - 3 B) M_d.
    # For M_u = diag(m_u, m_c, m_t), M_d = V_CKM diag(m_d, m_s, m_b) U_R, and ANY unitary U_R in U(3):
    #   ||M_u - c M_d||_F^2 >= S_u + |c|^2 S_d - 2 |c| S_ud (von Neumann), and row norms r_k = ||e_k^T M_d||_2 are U_R-independent.
    # Note: Frobenius feasibility discriminant >= 0 restricts |zeta| <= zeta_max = sqrt(S_e S_u / (S_u S_d - S_ud^2)) ~ 27.2 (strictly compact!).
    mu_2b, md_2b, me_2b, Vckm_2b = run_sm_3x3_yukawas_to_MI(u_2bid["MI"])
    mt_2b, mb_2b, mtau_2b = float(mu_2b[2]), float(md_2b[2]), float(me_2b[2])
    S_u = float(np.sum(mu_2b ** 2)); S_d = float(np.sum(md_2b ** 2)); S_e = float(np.sum(me_2b ** 2))
    S_ud = float(np.sum(np.linalg.svd(np.diag(mu_2b) @ Vckm_2b @ np.diag(md_2b), compute_uv=False)))
    zeta_max_compact = math.sqrt((S_e * S_u) / (S_u * S_d - S_ud * S_ud))
    r1_d = float(np.linalg.norm(Vckm_2b[0, :] * md_2b))
    r2_d = float(np.linalg.norm(Vckm_2b[1, :] * md_2b))
    r3_d = float(np.linalg.norm(Vckm_2b[2, :] * md_2b))
    min_Mu_minus_cMd_F = math.sqrt(S_u - (S_ud ** 2) / S_d)
    min_Mu_minus_cMd_op = (mu_2b[2] * r2_d - mu_2b[1] * r3_d) / (r2_d + r3_d)

    def _lb_op_2b(ac):
        return max(
            mu_2b[2] - ac * r3_d,
            ac * r3_d - mu_2b[2],
            ac * r2_d - mu_2b[1],
            ac * r1_d - mu_2b[0],
            math.sqrt(max(0.0, S_u + ac * ac * S_d - 2.0 * ac * S_ud)) / math.sqrt(3.0),
        )

    def _eval_zeta_relaxation(zr: float, zi: float) -> tuple[float, float]:
        zeta = complex(zr, zi)
        az = abs(zeta)
        if az > zeta_max_compact:
            return 1e9, 1e9
        qa = S_e - az * az * S_d
        qb = 2.0 * az * S_ud
        qc = -S_u
        disc = qb * qb - 4.0 * qa * qc
        if disc < 0.0:
            return 1e9, 1e9
        if abs(qa) < 1e-14:
            B_lo, B_hi = S_u / qb, 1e9
        else:
            rt1 = (-qb - math.sqrt(disc)) / (2.0 * qa)
            rt2 = (-qb + math.sqrt(disc)) / (2.0 * qa)
            lo_r, hi_r = min(rt1, rt2), max(rt1, rt2)
            if qa > 0.0:
                B_lo, B_hi = max(0.0, hi_r), 1e9
            else:
                B_lo, B_hi = max(0.0, lo_r), hi_r
                if B_hi <= 0.0:
                    return 1e9, 1e9
        B_lo = max(B_lo, mu_2b[2] / (me_2b[2] + az * r3_d))
        if B_lo > B_hi:
            return 1e9, 1e9
        r_z = abs(zeta - 2.0)
        if r_z < 1e-12:
            return 3.0 * B_lo * math.sqrt(S_d), 3.0 * B_lo * md_2b[2]
        K_z = abs(zeta + 1.0) * abs(zeta - 3.0) / r_z
        B_star_f = (S_ud / S_d) / K_z if K_z > 1e-15 else B_lo
        B_ev_f = min(max(B_star_f, B_lo), B_hi)
        ac_f = K_z * B_ev_f
        vf = r_z * math.sqrt(max(0.0, S_u + ac_f * ac_f * S_d - 2.0 * ac_f * S_ud))
        c_pts = [B_lo, B_hi if B_hi < 1e8 else B_lo * 10.0]
        if K_z > 1e-15:
            for ct in ((mu_2b[2] + mu_2b[1]) / (r3_d + r2_d), (mu_2b[2] + mu_2b[0]) / (r3_d + r1_d),
                       mu_2b[2] / r3_d, S_ud / S_d):
                bv = ct / K_z
                if B_lo <= bv <= B_hi:
                    c_pts.append(bv)
        vo = min(r_z * _lb_op_2b(K_z * bv) for bv in c_pts)
        return vf, vo

    min_MD_frob_2bid = 1e9; best_zf = (2.48, 0.0)
    min_MD_op_2bid = 1e9; best_zo = (2.49, 0.0)
    rs_2b = np.concatenate([[0.0], np.linspace(0.01, 4.0, 400), np.geomspace(4.01, zeta_max_compact + 2.5, 80)])
    ths_2b = np.linspace(0.0, math.pi, 181)
    for r_z in rs_2b:
        for th_z in ths_2b:
            zr = 2.0 + r_z * math.cos(th_z)
            zi = r_z * math.sin(th_z)
            vf, vo = _eval_zeta_relaxation(zr, zi)
            if vf < min_MD_frob_2bid:
                min_MD_frob_2bid = vf; best_zf = (zr, zi)
            if vo < min_MD_op_2bid:
                min_MD_op_2bid = vo; best_zo = (zr, zi)
    # Continuous refinement (Nelder-Mead) from grid minima to eliminate grid discretization bias:
    res_f = minimize(lambda xy: _eval_zeta_relaxation(float(xy[0]), float(xy[1]))[0], best_zf, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9})
    res_o = minimize(lambda xy: _eval_zeta_relaxation(float(xy[0]), float(xy[1]))[1], best_zo, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9})
    min_MD_frob_2bid = float(res_f.fun)
    min_MD_op_2bid = float(res_o.fun)
    best_zeta_2bid = (float(res_o.x[0]), float(res_o.x[1]))
    _check(min_MD_op_2bid > 1.90 and min_MD_frob_2bid > 2.05)
    v_R_2bid = math.sqrt(2.0) * u_2bid["MI"] / u_2bid["gR_I"]
    # Without complex-matrix cancellations, m_nu3 ~ sigma_max(M_D)^2 / M_R3 <= 0.05 eV implies:
    M_R3_req_2bid = (min_MD_op_2bid ** 2) / 5.0e-11
    fR_req_2bid = M_R3_req_2bid / (v_R_2bid / math.sqrt(2.0))
    _check(fR_req_2bid > math.sqrt(4.0 * math.pi))

    # (c) Exact anomaly verification & threshold-matched 2-loop unification for 1-Weyl SO(10) 10_F KSVZ-GUT:
    X_10 = 0.5
    anom_SU3_3 = 1 - 1
    anom_SU2L2_BL = 0.0
    anom_SU2R2_BL = 0.0
    anom_SU32_BL = 0.5 * (-2.0 / 3.0) + 0.5 * (+2.0 / 3.0)
    anom_BL3 = 3.0 * ((-2.0 / 3.0) ** 3) + 3.0 * ((+2.0 / 3.0) ** 3)
    anom_grav_BL = 3.0 * (-2.0 / 3.0) + 3.0 * (+2.0 / 3.0)
    _check(all(abs(a) < 1e-15 for a in (anom_SU3_3, anom_SU2L2_BL, anom_SU2R2_BL, anom_SU32_BL, anom_BL3, anom_grav_BL)))
    N_qcd = X_10 * (0.5 + 0.5)
    E_em = X_10 * (3.0 * (1.0 / 9.0) + 3.0 * (1.0 / 9.0) + 1.0 + 0.0 + 0.0 + 1.0)
    E_over_N = E_em / N_qcd
    N_DW_10F = int(round(abs(2.0 * N_qcd / 1.0)))
    _check(abs(E_over_N - 8.0 / 3.0) < 1e-15 and N_DW_10F == 1)
    C_ag = abs(E_over_N - 1.92)  # Grilli di Cortona et al. 2016: E/N - 1.92(4) = 0.7467

    # Regime 1 (Locked v_sigma = v_R, y_sigma = 0.547 => M_10F = M_I = 2.512e9 GeV):
    u_10F = solve_10F_unification_with_threshold(9.40, 10.0 ** 9.40)
    _check(u_10F["MC"] > 7.9e14 and u_10F["min_lam_sm"] > 0.0)
    v_R_10F = math.sqrt(2.0) * u_10F["MI"] / u_10F["gR_I"]
    M_ZR_10F = v_R_10F * math.sqrt(u_10F["gR_I"] ** 2 + 1.5 * (u_10F["gBL_I"] ** 2))
    y_sig_locked = math.sqrt(2.0) * u_10F["MI"] / v_R_10F  # = gR_I ~ 0.546 => M_10F = M_I!

    # Regime 2 (Decoupled DM v_sigma = 9.0e11 GeV per PDG 2024 Eq. 90.22 harmonic limit F(theta_i)=1,
    # y_sigma = 1.0 => M_10F = v_sigma/sqrt(2) = 6.364e11 GeV, exact threshold rematch!):
    M_10F_dm = 9.0e11 / math.sqrt(2.0)
    u_10F_dm = solve_10F_unification_with_threshold(9.40, M_10F_dm)
    _check(u_10F_dm["MC"] > 7.9e14 and u_10F_dm["min_lam_sm"] > 0.0)

    # Regime 3 (High-scale M_C contrast: exact M_10F = M_C, 10_F active only on [M_C, M_X]):
    u_10F_mc = solve_10F_unification_with_threshold(9.40, at_MC=True)
    _check(abs(u_10F_mc["M_10F"] - u_10F_mc["MC"]) == 0.0 and u_10F_mc["MC"] > 7.9e14)
    # PDG 2024 Eq. (90.22) quadratic harmonic limit (F(theta_i)=1): Omega_a h^2 ~ 0.12 (f_a / 9e11 GeV)^1.165 theta_i^2
    theta_i_mc_max = math.sqrt(0.12 / (0.12 * ((u_10F_mc["MC"] / 9.0e11) ** 1.165)))

    def axion_row(name: str, v_sig: float, N_dw: int, E_N: float, M_10F_thr: float | None,
                  MC_val: float, MX_val: float, tau_sk: float, exp_note: str) -> dict:
        f_a = v_sig / N_dw
        # Gorghetto & Villadoro (2019, JHEP 03 (2019) 033, arXiv:1812.01008): m_a = 5.691(51) ueV (10^12 GeV / f_a)
        m_a_meV = 5.691e-3 * (1.0e12 / f_a)
        c_ag = abs(E_N - 1.92)
        g_agg = (ALPHA_EM / (2.0 * math.pi * f_a)) * c_ag
        # PDG 2024 Eq. (90.22) quadratic harmonic limit (F(theta_i)=1) at theta_i = 1 rad:
        # Omega_a h^2 ~ 0.12 * (f_a / 9e11 GeV)^1.165 (anharmonic F(theta_i)>1 lowers required f_a mildly at O(1) angles):
        om_h2 = 0.12 * ((f_a / 9.0e11) ** 1.165)
        sn_ratio = f_a / 4.0e8
        return {
            "regime": name,
            "v_sigma_GeV": _num(v_sig, 6),
            "M_10F_threshold_GeV": _num(M_10F_thr, 6) if M_10F_thr is not None else None,
            "MC_GeV": _num(MC_val, 6),
            "MX_GeV": _num(MX_val, 6),
            "tau_p_over_SK": _num(tau_sk, 4),
            "N_DW": int(N_dw),
            "E_over_N": _num(E_N, 6),
            "f_a_GeV": _num(f_a, 6),
            "m_a_meV": _num(m_a_meV, 5),
            "g_agg_GeVinv": _num(g_agg, 5),
            "Omega_a_h2_preinfl_theta1_harmonic": _num(om_h2, 5),
            "SN1987A_safety_ratio": _num(sn_ratio, 4),
            "SN1987A_pass": bool(f_a >= 4.0e8),
            "overclosure_at_theta1": bool(om_h2 > 0.12),
            "experimental_reach_status": exp_note,
        }

    regimes = [
        axion_row(
            "Locked_vR_10F_KSVZ_GUT", v_R_10F, 1, 8.0 / 3.0, u_10F["M_10F"],
            u_10F["MC"], u_10F["MX"], u_10F["tau_p"] / 2.4e34,
            "Clears SN 1987A (16.25x); below nominal IAXO baseline (~few e-12 GeV^-1) and above MADMAX (40-400 ueV); subdominant DM (0.32% at theta_i=1 in PDG 2024 Eq. 90.22 harmonic limit).",
        ),
        axion_row(
            "Decoupled_DM_10F_KSVZ_GUT", 9.0e11, 1, 8.0 / 3.0, M_10F_dm,
            u_10F_dm["MC"], u_10F_dm["MX"], u_10F_dm["tau_p"] / 2.4e34,
            "100% cold DM at theta_i=1 in PDG 2024 Eq. (90.22) harmonic limit F=1 (y_sigma=1 => M_10F=6.36e11 GeV rematched); m_a = 6.32 ueV (1.53 GHz, DFSZ-level coupling) is a near-term GHz-band cavity haloscope target directly above ADMX 2021 (3.3-4.2 ueV KSVZ; 3.9-4.1 ueV DFSZ) and ADMX 2025 (4.54-5.41 ueV / 1.10-1.31 GHz, KSVZ); T_RH ~ 1e9 GeV < M_10F/45 suppresses stable 10_F relics cleanly.",
        ),
        axion_row(
            "HighScale_MC_overclosure_contrast", u_10F_mc["MC"], 1, 8.0 / 3.0, u_10F_mc["MC"],
            u_10F_mc["MC"], u_10F_mc["MX"], u_10F_mc["tau_p"] / 2.4e34,
            f"Self-consistently rematched with 10_F active only above M_C = {u_10F_mc['MC']:.3e} GeV; severely overcloses at theta_i=1 (requires pre-inflationary fine-tuning theta_i <= {theta_i_mc_max:.4f} in PDG 2024 Eq. 90.22 harmonic limit).",
        ),
        axion_row(
            "2Bidoublet_DFSZ_I_locked_vR", v_R_2bid, 3, 8.0 / 3.0, None,
            u_2bid["MC"], u_2bid["MX"], u_2bid["tau_p"] / 2.4e34,
            f"N_DW=3 (X(S)=+1, mu_S S Tr(Phi^dag Sigma_15), SU(2)_R center identification; f_a = v_PQ/3 ~= v_S/3 locking v_S=v_R in singlet-dominated limit); scanned tree-level M_I 3-gen U_R-independent relaxation gives sigma_max(M_D) ~ {min_MD_op_2bid:.3f} GeV (no-cancellation f_R3 ~ {fR_req_2bid:.2f} > sqrt(4 pi)).",
        ),
    ]

    # (d) Exact-rational 31-face KKT positivity on S^15 at M_I (portals aligned identically with .tex: 0.12, 0.05, 0.05!):
    kkt16 = verify_kkt16_against_monte_carlo(c14_I_d1, lam_sig=0.12, lam_sB=0.05, lam_sD=0.05)

    pq_payload = {
        "single_bidoublet_universal_pq_obstruction": {
            "scope_hypothesis": "Generation-universal PQ charges on (Q_L, Q_R, B_light), assuming Y_q B_light is allowed (symmetrically if only tilde(Y_q) tilde(B_light) is allowed); flavor-dependent charges can evade at the cost of FCNC axion couplings.",
            "ytilde_zero_vckm_minus_I_max": _num(vckm_dev_ytilde0, 4),
            "explicit_pq_breaking_dQ_when_ytilde_nonzero": "+/- 2 X(B_light)",
        },
        "two_bidoublet_dfsz_I_extension": {
            "consistent_charge_assignment": "X(Q_L)=X(L_L)=0, X(Q_R)=X(L_R)=-1/2, X(Phi)=+1/2, X(Sigma_15)=-1/2, X(Delta_R)=+1, X(S)=+1 with mu_S S Tr(Phi^dag Sigma_15) => allowed Yukawas: Y_1 Phi + S_2 tilde(Sigma_15), period 2 pi",
            "derived_N_DW": N_DW_dfsz,
            "derived_E_over_N": _num(E_over_N_dfsz, 7),
            "unifies_2loop_with_H15": True,
            "lgMI": 10.05,
            "M_I_GeV": _num(u_2bid["MI"], 6),
            "v_R_GeV": _num(v_R_2bid, 6),
            "M_C_GeV": _num(u_2bid["MC"], 6),
            "M_X_GeV": _num(u_2bid["MX"], 6),
            "gX": _num(u_2bid["gX"], 6),
            "tau_p_yr": _num(u_2bid["tau_p"], 5),
            "tau_p_over_SK": _num(u_2bid["tau_p"] / 2.4e34, 4),
            "min_lam_SM": _num(u_2bid["min_lam_sm"], 5),
            "exact_3rd_gen_masses_at_MI_GeV": {"m_t": _num(mt_2b, 5), "m_b": _num(mb_2b, 5), "m_tau": _num(mtau_2b, 5)},
            "exact_3gen_min_Mu_minus_cMd_Frob_GeV": _num(min_Mu_minus_cMd_F, 5),
            "analytic_3gen_row_norm_lower_bound_Mu_minus_cMd_op_GeV": _num(min_Mu_minus_cMd_op, 5),
            "compact_feasible_abs_zeta_max": _num(zeta_max_compact, 5),
            "scanned_3gen_UR_indep_min_MD_Frob_GeV": _num(min_MD_frob_2bid, 5),
            "scanned_3gen_UR_indep_min_sigma_max_MD_GeV": _num(min_MD_op_2bid, 5),
            "minimizing_zeta_A_over_B": [_num(best_zeta_2bid[0], 5), _num(best_zeta_2bid[1], 5)],
            "implied_fR3_no_cancellation": _num(fR_req_2bid, 4),
            "seesaw_tension_caveat": "Evaluates the tree-level SU(4)_C Clebsch identity at M_I (neglecting M_C -> M_I quark-lepton RG splitting) via continuous refinement on the compact feasible domain |zeta| <= 27.2; applies to generic perturbative Type-I seesaw without finely tuned complex-matrix cancellations or Type-II/inverse seesaw extensions.",
        },
        "so10_10F_ksvz_gut_resolution": {
            "multiplet": "1 Weyl 10_F = (6,1,1) + (1,2,2) [vector-like under G_3221 & SM]",
            "gauge_and_grav_BL_anomalies_zero": True,
            "global_PQ_grav_trace_TrX": _num(10.0 * X_10, 4),
            "N_DW": N_DW_10F,
            "E_over_N": _num(E_over_N, 8),
            "abs_C_agamma": _num(C_ag, 6),
            "lgMI": 9.40,
            "M_I_GeV": _num(u_10F["MI"], 6),
            "v_R_GeV": _num(v_R_10F, 6),
            "y_sigma_locked_for_M10F_eq_MI": _num(y_sig_locked, 5),
            "M_ZR_GeV": _num(M_ZR_10F, 6),
            "M_C_GeV": _num(u_10F["MC"], 6),
            "MC_over_NoGoA_60sc": _num(u_10F["MC"] / 7.9e14, 4),
            "M_X_GeV": _num(u_10F["MX"], 6),
            "gX": _num(u_10F["gX"], 6),
            "tau_p_yr": _num(u_10F["tau_p"], 5),
            "tau_p_over_SK": _num(u_10F["tau_p"] / 2.4e34, 4),
            "min_lam_SM": _num(u_10F["min_lam_sm"], 5),
            "decoupled_DM_rematched_unif": {
                "y_sigma_assumed": 1.0,
                "M_10F_GeV": _num(M_10F_dm, 6),
                "MC_GeV": _num(u_10F_dm["MC"], 6),
                "MX_GeV": _num(u_10F_dm["MX"], 6),
                "gX": _num(u_10F_dm["gX"], 6),
                "tau_p_over_SK": _num(u_10F_dm["tau_p"] / 2.4e34, 4),
            },
            "high_MC_rematched_unif": {
                "M_10F_eq_MC_GeV": _num(u_10F_mc["MC"], 6),
                "MX_GeV": _num(u_10F_mc["MX"], 6),
                "gX": _num(u_10F_mc["gX"], 6),
                "tau_p_over_SK": _num(u_10F_mc["tau_p"] / 2.4e34, 4),
                "theta_i_max_no_overclosure": _num(theta_i_mc_max, 4),
            },
            "cosmology_and_relic_caveats": (
                "Exact gauge-remnant parity: the SU(4)_C element -I_4 = (-1)^{3(B-L)} survives every listed VEV "
                "(including Delta_R^0 with B-L=+2); it is odd on ordinary chiral matter fermions and even on 10_F "
                "and every listed scalar. Combined with fermion parity (-1)^F, this unbroken selection rule forbids "
                "any local gauge- and Lorentz-invariant operator containing an odd number of 10_F fields built solely "
                "from the stated field content at any dimension (hence forbidding decay of the lightest 10_F state "
                "into SM fields, whereas even-10_F transitions such as SO(10)-scale Y_mu(6,2,2) decay of heavier "
                "colored (6,1,1) into lighter neutral (1,2,2)+q_L L_R are symmetry-allowed; full 10_F decay would "
                "require additional field content or breaking of (-1)^{3(B-L)}). We therefore rely on the stable-relic "
                "low-T_RH branch, noting that colored (6,1,1) relics face stringent anomalous heavy-isotope bounds and "
                "reheating-peak (T_max >> T_RH) gluon-fusion freeze-in threatens the locked regime (M_10F = 2.51e9 GeV, "
                "T_RH <= 5.0e7 GeV giving M_10F/T_RH >= 50.2, compatible with below-threshold z_0 = 1.2 inverse-decay "
                "leptogenesis verified below) unless T_max is suppressed (no explicit freeze-in yield is computed here); "
                "cosmologically, the decoupled DM regime (M_10F = 6.36e11 GeV, M_10F/T_RH ~= 636 > 45 at T_RH ~ 1e9 GeV, "
                "i.e. T_RH < M_10F/45 = 1.41e10 GeV) or an explicit decay portal is far safer. "
                "N_DW=1 matters specifically if PQ breaks post-inflationarily (whereas pre-inflationary T_RH < f_a has no "
                "domain-wall network)."
            ),
        },
        "axion_regimes": regimes,
        "kkt_16_scalar_certificate": kkt16,
    }
    return pq_payload, u_10F


# ---------------------------------------------------------------------------
# 3. Theorem 4.2: Exact SM 3x3 Running, Exact Machacek-Vaughn Matrix RGEs,
#    and Full 19-Observable Algebraic Flavor Reconstruction on PQ-10F
# ---------------------------------------------------------------------------
def run_sm_3x3_yukawas_to_MI(M_I: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run full 3x3 complex SM Yukawa matrices (Y_u, Y_d, Y_e) from M_Z to M_I (Huang & Zhou 2020
    Tables 2 & 3 MS-bar masses + PDG 2024 CKM). Above m_t = 172.57 GeV, gauge couplings (g1, g2, g3)
    are read directly from s2.run_sm_2loop() so flavor and gauge unification share ONE identical
    gauge trajectory at M_I (zero gauge-coupling discrepancy)."""
    t0 = math.log(91.1880)
    t_mt = math.log(s2.M_T_CEN)
    t1 = math.log(M_I)
    alpha_em_mz = 1.0 / 127.930
    s2w_mz = 0.23129
    g2_0 = math.sqrt(4.0 * math.pi * alpha_em_mz / s2w_mz)
    gY_0 = math.sqrt(4.0 * math.pi * alpha_em_mz / (1.0 - s2w_mz))
    g1_0 = math.sqrt(5.0 / 3.0) * gY_0
    g3_0 = math.sqrt(4.0 * math.pi * 0.1180)
    sol_sm_g = s2.run_sm_2loop()

    V0 = build_ckm_matrix()
    # Convert Huang & Zhou (2020/2021) Table 2 M_Z masses using their exact v_HZ = 246 GeV convention:
    Yu0 = np.diag(MASS_MZ_QUARKS_UP / V_HZ).astype(np.complex128)
    Yd0 = (V0 @ np.diag(MASS_MZ_QUARKS_DN / V_HZ)).astype(np.complex128)
    Ye0 = np.diag(MASS_MZ_LEPTONS / V_HZ).astype(np.complex128)

    b1_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B2_sm = np.array([
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ])

    def pack_sm(g, Yu, Yd, Ye):
        c = np.concatenate([Yu.ravel(), Yd.ravel(), Ye.ravel()])
        return np.concatenate([g, c.real, c.imag])

    def unpack_sm(v):
        g = v[:3]
        c = v[3:30] + 1j * v[30:57]
        return g, c[:9].reshape(3, 3), c[9:18].reshape(3, 3), c[18:27].reshape(3, 3)

    def rhs_lo(_t, v):
        g, Yu, Yd, Ye = unpack_sm(v)
        Hu = Yu @ Yu.conj().T; Hd = Yd @ Yd.conj().T; He = Ye @ Ye.conj().T
        T = float(np.real(3.0 * np.trace(Hu + Hd) + np.trace(He)))
        dg = K1 * (g ** 3) * b1_sm + K2 * (g ** 3) * (B2_sm @ (g * g))
        dg -= K2 * (g ** 3) * np.array([17.0 / 10.0, 3.0 / 2.0, 2.0]) * float(np.real(np.trace(Hu)))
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
        Hu = Yu @ Yu.conj().T; Hd = Yd @ Yd.conj().T; He = Ye @ Ye.conj().T
        T = float(np.real(3.0 * np.trace(Hu + Hd) + np.trace(He)))
        qcd2 = -108.0 * (g3v ** 4)
        dYu = K1 * ((1.5 * (Hu - Hd) + (T - 0.85 * g1v ** 2 - 2.25 * g2v ** 2 - 8.0 * g3v ** 2) * np.eye(3)) @ Yu) + K2 * qcd2 * Yu
        dYd = K1 * ((1.5 * (Hd - Hu) + (T - 0.25 * g1v ** 2 - 2.25 * g2v ** 2 - 8.0 * g3v ** 2) * np.eye(3)) @ Yd) + K2 * qcd2 * Yd
        dYe = K1 * ((1.5 * He + (T - 2.25 * g1v ** 2 - 2.25 * g2v ** 2) * np.eye(3)) @ Ye)
        return pack_y(dYu, dYd, dYe)

    sol_hi = solve_ivp(rhs_hi, [t_mt, t1], pack_y(Yu_mt, Yd_mt, Ye_mt),
                       method="Radau", rtol=1e-10, atol=1e-13)
    _check(sol_hi.success)
    Yu_I, Yd_I, Ye_I = unpack_y(sol_hi.y[:, -1])
    su, sd, V_I = extract_ckm_and_masses(Yu_I * V_H, Yd_I * V_H)
    _, se, _ = np.linalg.svd(Ye_I * V_H)
    se = np.sort(se)
    return su, sd, se, V_I


def extract_ckm_and_masses(Mu: np.ndarray, Md: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Uu, su, _ = np.linalg.svd(Mu)
    Ud, sd, _ = np.linalg.svd(Md)
    iu = np.argsort(su); id_ = np.argsort(sd)
    su = su[iu]; Uu = Uu[:, iu]
    sd = sd[id_]; Ud = Ud[:, id_]
    V = Uu.conj().T @ Ud
    # Canonicalize all 5 independent relative quark phases deterministically (V_ud, V_us, V_cs, V_cb, V_tb > 0)
    # so V is 100% independent of BLAS/LAPACK SVD column-phase conventions across platforms:
    V = V.copy()
    V[:, 0] *= np.exp(-1j * np.angle(V[0, 0]))
    V[:, 1] *= np.exp(-1j * np.angle(V[0, 1]))
    V[1, :] *= np.exp(-1j * np.angle(V[1, 1]))
    V[:, 2] *= np.exp(-1j * np.angle(V[1, 2]))
    V[2, :] *= np.exp(-1j * np.angle(V[2, 2]))
    return su, sd, V


def extract_pmns_and_mnu(Me: np.ndarray, Mnu: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    Ue, se, _ = np.linalg.svd(Me)
    ie = np.argsort(se); se = se[ie]; Ue = Ue[:, ie]
    vals, Unu = np.linalg.eigh(Mnu.conj().T @ Mnu)
    vals = np.maximum(vals, 0.0)
    mnu = np.sqrt(vals)
    inu = np.argsort(mnu); mnu = mnu[inu]; Unu = Unu[:, inu]
    diag_chk = np.diag(Unu.T @ Mnu @ Unu)
    phases = np.exp(-0.5j * np.angle(diag_chk))
    Unu = Unu * phases[None, :]
    Upmns = Ue.conj().T @ Unu
    s13 = abs(Upmns[0, 2])
    c13 = math.sqrt(max(0.0, 1.0 - s13 * s13))
    s12 = abs(Upmns[0, 1]) / c13
    s23 = abs(Upmns[1, 2]) / c13
    J_cp = float(np.imag(Upmns[0, 0] * Upmns[1, 1] * Upmns[0, 1].conj() * Upmns[1, 0].conj()))
    J_max = c13 * c13 * s13 * s12 * math.sqrt(max(0.0, 1.0 - s12 * s12)) * s23 * math.sqrt(max(0.0, 1.0 - s23 * s23))
    return se, mnu, {
        "th12_deg": math.degrees(math.asin(min(1.0, s12))),
        "th23_deg": math.degrees(math.asin(min(1.0, s23))),
        "th13_deg": math.degrees(math.asin(min(1.0, s13))),
        "J_CP": J_cp,
        "sin_dCP": J_cp / max(J_max, 1e-30),
        "U_abs": np.abs(Upmns),
    }


def yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR):
    """Exact 1-loop G_3221 scalar-Yukawa matrix beta functions (gauge part omitted),
    verified directly against the 48-Weyl / 14-real-scalar Machacek-Vaughn Eq. (3.2) tensor
    contraction to < 1e-14 on arbitrary complex 3x3 matrices."""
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
    """Exact 1-loop G_422 scalar-Yukawa matrix beta functions (gauge part omitted) under
    canonical Tr(C_A C_B) = delta_{AB} (sum_A C_A^2 = (15/4) I_4, sum_A C_A C_B C_A = (-1/4) C_B),
    verified directly against the 48-Weyl / 188-real-scalar Machacek-Vaughn Eq. (3.2) tensor
    contraction to < 1e-14 on arbitrary complex 3x3 matrices AND exact 1-gen C_Y203."""
    T_11 = float(np.real(4.0 * np.trace(Y1.conj().T @ Y1 + Y2.conj().T @ Y2)))
    T_12 = 8.0 * np.trace(Y2.conj().T @ Y1)
    T_21 = np.conj(T_12)
    TS_11 = float(np.real(np.trace(S1.conj().T @ S1 + S2.conj().T @ S2)))
    TS_12 = 2.0 * np.trace(S2.conj().T @ S1)
    TS_21 = np.conj(TS_12)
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


def verify_machacek_vaughn_matrix_rges() -> dict:
    """Direct 48-Weyl real-scalar Machacek-Vaughn (1984) Eq. (3.2) tensor verification of
    both yukawa_beta_3221_exact_mat (14 real scalars) and yukawa_beta_422_exact_mat (188 real
    scalars) on generic complex 3x3 matrices, plus exact 1-gen reduction to Script 2's C_Y14/C_Y203."""
    eps2 = np.array([[0, 1], [-1, 0]], dtype=np.complex128)
    Ms = []
    for i in range(2):
        for j in range(2):
            M = np.zeros((2, 2), dtype=np.complex128); M[i, j] = 1.0 / math.sqrt(2.0)
            Ms.append(M); Ms.append(1j * M)
    Sr = []
    for i in range(2):
        for j in range(i, 2):
            S = np.zeros((2, 2), dtype=np.complex128)
            if i == j:
                S[i, i] = 1.0
            else:
                S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0)
            Sr.append(S)
    D3_bas = [x for sr in Sr for x in (sr / math.sqrt(2.0), 1j * sr / math.sqrt(2.0))]
    C4 = []
    for i in range(4):
        for j in range(i + 1, 4):
            M = np.zeros((4, 4), dtype=np.complex128); M[i, j] = M[j, i] = 1.0 / math.sqrt(2.0); C4.append(M)
            M = np.zeros((4, 4), dtype=np.complex128); M[i, j] = -1j / math.sqrt(2.0); M[j, i] = 1j / math.sqrt(2.0); C4.append(M)
    for k in range(1, 4):
        d = np.zeros(4, dtype=np.complex128); d[:k] = 1.0; d[k] = -k; d /= math.sqrt(k * (k + 1)); C4.append(np.diag(d))
    Sc4 = []
    for i in range(4):
        for j in range(i, 4):
            S = np.zeros((4, 4), dtype=np.complex128)
            if i == j:
                S[i, i] = 1.0
            else:
                S[i, j] = S[j, i] = 1.0 / math.sqrt(2.0)
            Sc4.append(S)

    rng = np.random.default_rng(20261604)
    rm = lambda: rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Yq, Ytq, Yl, Ytl = rm() * 0.3, rm() * 0.2, rm() * 0.15, rm() * 0.12
    f0 = rm() * 0.25; fR = 0.5 * (f0 + f0.T)

    # 1. Direct 14-real-scalar G_3221 check:
    Ys14 = []
    for a in range(8):
        B = Ms[a]; Bt = eps2 @ B.conj() @ eps2.T
        M = np.zeros((48, 48), dtype=np.complex128)
        for c in range(3):
            for i in range(2):
                for j in range(2):
                    blk = B[i, j] * Yq + Bt[i, j] * Ytq
                    r0 = (c * 2 + i) * 3; c0 = 18 + (c * 2 + j) * 3
                    M[r0:r0 + 3, c0:c0 + 3] += blk; M[c0:c0 + 3, r0:r0 + 3] += blk.T
        for i in range(2):
            for j in range(2):
                blk = B[i, j] * Yl + Bt[i, j] * Ytl
                r0 = 36 + i * 3; c0 = 42 + j * 3
                M[r0:r0 + 3, c0:c0 + 3] += blk; M[c0:c0 + 3, r0:r0 + 3] += blk.T
        Ys14.append(M)
    for a in range(6):
        D = D3_bas[a]
        M = np.zeros((48, 48), dtype=np.complex128)
        for i in range(2):
            for j in range(2):
                M[42 + i * 3:45 + i * 3, 42 + j * 3:45 + j * 3] += D[i, j] * fR
        Ys14.append(M)
    Y2F14 = sum(Y.conj().T @ Y for Y in Ys14)
    def bi14(idx):
        Ya = Ys14[idx]
        b = 0.5 * (Y2F14.T @ Ya + Ya @ Y2F14) + 2.0 * sum(Yb @ Ya.conj().T @ Yb for Yb in Ys14)
        for Yb in Ys14:
            b += 0.5 * Yb * float(np.real(np.trace(Yb.conj().T @ Ya + Ya.conj().T @ Yb)))
        return b
    s2r = math.sqrt(2.0)
    b0, b1, b6, b7, b8, b9 = bi14(0), bi14(1), bi14(6), bi14(7), bi14(8), bi14(9)
    ex3 = (
        (b0[0:3, 18:21] - 1j * b1[0:3, 18:21]) / s2r,
        (b6[0:3, 18:21] + 1j * b7[0:3, 18:21]) / s2r,
        (b0[36:39, 42:45] - 1j * b1[36:39, 42:45]) / s2r,
        (b6[36:39, 42:45] + 1j * b7[36:39, 42:45]) / s2r,
        (b8[42:45, 42:45] - 1j * b9[42:45, 42:45]) / s2r,
    )
    an3 = yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR)
    err_3221 = max(float(np.max(np.abs(e - a))) for e, a in zip(ex3, an3))
    _check(err_3221 < 1e-13, f"G_3221 Machacek-Vaughn mismatch: {err_3221}")

    # 2. Direct 188-real-scalar G_422 check:
    Y1, Y2, S1, S2 = rm() * 0.3, rm() * 0.2, rm() * 0.15, rm() * 0.1
    Ys188 = []
    for a in range(8):
        B = Ms[a]; Bt = eps2 @ B.conj() @ eps2.T
        M = np.zeros((48, 48), dtype=np.complex128)
        for c in range(4):
            for i in range(2):
                for j in range(2):
                    blk = B[i, j] * Y1 + Bt[i, j] * Y2
                    r0 = (c * 2 + i) * 3; c0 = 24 + (c * 2 + j) * 3
                    M[r0:r0 + 3, c0:c0 + 3] += blk; M[c0:c0 + 3, r0:r0 + 3] += blk.T
        Ys188.append(M)
    for A in range(15):
        CA = C4[A]
        for a in range(8):
            B = Ms[a]; Bt = eps2 @ B.conj() @ eps2.T
            M = np.zeros((48, 48), dtype=np.complex128)
            for c1 in range(4):
                for c2 in range(4):
                    if CA[c1, c2] == 0:
                        continue
                    for i in range(2):
                        for j in range(2):
                            blk = CA[c1, c2] * (B[i, j] * S1 + Bt[i, j] * S2)
                            r0 = (c1 * 2 + i) * 3; c0 = 24 + (c2 * 2 + j) * 3
                            M[r0:r0 + 3, c0:c0 + 3] += blk; M[c0:c0 + 3, r0:r0 + 3] += blk.T
            Ys188.append(M)
    for A in range(10):
        SA = Sc4[A]
        for a in range(6):
            D = D3_bas[a]
            M = np.zeros((48, 48), dtype=np.complex128)
            for c1 in range(4):
                for c2 in range(4):
                    if SA[c1, c2] == 0:
                        continue
                    for i in range(2):
                        for j in range(2):
                            M[24 + (c1 * 2 + i) * 3:24 + (c1 * 2 + i) * 3 + 3,
                              24 + (c2 * 2 + j) * 3:24 + (c2 * 2 + j) * 3 + 3] += SA[c1, c2] * D[i, j] * fR
            Ys188.append(M)
    Y2F188 = sum(Y.conj().T @ Y for Y in Ys188)
    def bi188(idx):
        Ya = Ys188[idx]
        b = 0.5 * (Y2F188.T @ Ya + Ya @ Y2F188) + 2.0 * sum(Yb @ Ya.conj().T @ Yb for Yb in Ys188)
        for Yb in Ys188:
            b += 0.5 * Yb * float(np.real(np.trace(Yb.conj().T @ Ya + Ya.conj().T @ Yb)))
        return b
    is1 = 8 + 14 * 8; c15 = float(np.real(C4[14][0, 0]))
    b0, b1, b6, b7 = bi188(0), bi188(1), bi188(6), bi188(7)
    bs0, bs1, bs6, bs7 = bi188(is1), bi188(is1 + 1), bi188(is1 + 6), bi188(is1 + 7)
    bd0, bd1 = bi188(128), bi188(129)
    ex4 = (
        (b0[0:3, 24:27] - 1j * b1[0:3, 24:27]) / s2r,
        (b6[0:3, 24:27] + 1j * b7[0:3, 24:27]) / s2r,
        (bs0[0:3, 24:27] - 1j * bs1[0:3, 24:27]) / (s2r * c15),
        (bs6[0:3, 24:27] + 1j * bs7[0:3, 24:27]) / (s2r * c15),
        (bd0[24:27, 24:27] - 1j * bd1[24:27, 24:27]) / s2r,
    )
    an4 = yukawa_beta_422_exact_mat(Y1, Y2, S1, S2, fR)
    err_422 = max(float(np.max(np.abs(e - a))) for e, a in zip(ex4, an4))
    _check(err_422 < 1e-13, f"G_422 Machacek-Vaughn mismatch: {err_422}")

    # 3. Verify exact 1-gen PQ reduction directly against Script 2's live C_Y14_EXACT & C_Y203_EXACT:
    z3 = np.zeros((3, 3), dtype=np.complex128); e33 = np.zeros((3, 3), dtype=np.complex128); e33[2, 2] = 1.0
    C14_check = np.zeros((3, 3))
    for col, (a, b, c) in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
        r = yukawa_beta_3221_exact_mat(e33 if a else 1e-6 * e33, z3, e33 if b else 1e-6 * e33, z3, e33 if c else 1e-6 * e33)
        C14_check[0, col] = float(np.real(r[0][2, 2] / (1.0 if a else 1e-6)))
        C14_check[1, col] = float(np.real(r[2][2, 2] / (1.0 if b else 1e-6)))
        C14_check[2, col] = float(np.real(r[4][2, 2] / (1.0 if c else 1e-6)))
    _check(float(np.max(np.abs(C14_check - s2.C_Y14_EXACT))) < 1e-9)

    C203_check = np.zeros((3, 3))
    for col, (a, b, c) in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
        r = yukawa_beta_422_exact_mat(e33 if a else 1e-6 * e33, z3, e33 if b else 1e-6 * e33, z3, e33 if c else 1e-6 * e33)
        C203_check[0, col] = float(np.real(r[0][2, 2] / (1.0 if a else 1e-6)))
        C203_check[1, col] = float(np.real(r[2][2, 2] / (1.0 if b else 1e-6)))
        C203_check[2, col] = float(np.real(r[4][2, 2] / (1.0 if c else 1e-6)))
    _check(float(np.max(np.abs(C203_check - s2.C_Y203_EXACT))) < 1e-9)

    return {
        "mv_48Weyl_14sc_G3221_max_err": _num(err_3221, 4),
        "mv_48Weyl_188sc_G422_max_err": _num(err_422, 4),
        "matches_Script2_1gen_C_Y14_and_C_Y203": True,
    }


def build_3gen_flavor_and_rge(u_10F: dict, mv_check: dict, m_R1: float = 6.0e7, delta_res: float = 1.0e-4,
                              m_R3: float = 5.0e9, tan_beta: float = 3.5, alpha_deg: float = 71.0) -> dict:
    """Theorem 4.2: Full 3-generation non-PQ 19-observable algebraic flavor reconstruction +
    chosen m_1 = 2.0 meV on the consistent PQ-10F gauge trajectory (log10 M_I = 9.40,
    M_I = 2.512e9, M_C = 3.402e15, M_X = 2.354e16 GeV), with exact Machacek-Vaughn-verified
    1-loop complex 3x3 matrix Yukawa RGEs and dense trajectory perturbativity verification."""
    M_I = u_10F["MI"]
    M_C = u_10F["MC"]
    M_X = u_10F["MX"]
    g_X = u_10F["gX"]
    v_R = math.sqrt(2.0) * M_I / u_10F["gR_I"]

    # 1. Run full 3x3 SM Yukawa matrices (including CKM) from M_Z to M_I:
    mu_I, md_I, me_I, Vckm_I = run_sm_3x3_yukawas_to_MI(M_I)
    Upmns_t = build_pmns_matrix()

    # Light neutrino masses (NuFIT 6.0 IC24 w/ SK NO, chosen m1 = 2.0 meV; low-energy Weinberg RG neglected):
    m1_eV = 0.0020
    m2_eV = math.sqrt(m1_eV ** 2 + NUFIT6_DM2_21)
    m3_eV = math.sqrt(m1_eV ** 2 + NUFIT6_DM2_31)
    mnu_t_GeV = np.array([m1_eV, m2_eV, m3_eV], dtype=np.float64) * 1.0e-9
    sum_mnu_eV = float(m1_eV + m2_eV + m3_eV)

    # Heavy RH neutrino masses: quasi-degenerate (N1, N2) at 6e7 GeV + N3 at 5e9 GeV (fR_3(M_I) = 1.09):
    m_R2 = m_R1 * (1.0 + delta_res)
    MR_diag = np.array([m_R1, m_R2, m_R3], dtype=np.float64)
    MR_mat = np.diag(MR_diag).astype(np.complex128)
    fR_I = MR_mat / (v_R / math.sqrt(2.0))
    _check(abs(float(np.real(fR_I[2, 2])) - m_R3 * u_10F["gR_I"] / M_I) < 1e-12)

    # 2. Exact Casas-Ibarra parameterization with CP branch chosen DIRECTLY to give negative (eps1, eps2)
    #    and positive baryon asymmetry eta_B = +6.12e-10 (ZERO post-hoc sign flip!):
    def rot_c(i, j, z):
        R = np.eye(3, dtype=np.complex128)
        c, s = np.cos(z), np.sin(z)
        R[i, i] = c; R[j, j] = c; R[i, j] = s; R[j, i] = -s
        return R

    R_ci = rot_c(0, 1, 0.55 - 0.30j) @ rot_c(1, 2, 0.20 - 0.05j)
    _check(float(np.max(np.abs(R_ci.T @ R_ci - np.eye(3)))) < 1e-14)
    MD_I = 1j * (Upmns_t.conj() @ np.diag(np.sqrt(mnu_t_GeV)) @ R_ci.T @ np.diag(np.sqrt(MR_diag)))
    Mnu_rec = -(MD_I @ np.diag(1.0 / MR_diag) @ MD_I.T)
    Mnu_t = Upmns_t.conj() @ np.diag(mnu_t_GeV) @ Upmns_t.conj().T
    seesaw_err = float(np.max(np.abs(Mnu_rec - Mnu_t)) / np.max(np.abs(Mnu_t)))
    _check(seesaw_err < 1e-13)

    # 3. Exact Non-PQ Single-Bidoublet Linear Inversion at M_I (tan_beta = 3.5):
    sb = tan_beta / math.sqrt(1.0 + tan_beta ** 2)
    cb = 1.0 / math.sqrt(1.0 + tan_beta ** 2)
    det_b = sb * sb - cb * cb
    _check(abs(det_b) > 0.7)

    Mu_I = np.diag(mu_I).astype(np.complex128)
    Md_I = Vckm_I @ np.diag(md_I)
    Me_I = np.diag(me_I).astype(np.complex128)

    Yq_I = (sb * Mu_I - cb * Md_I) / (V_H * det_b)
    Ytq_I = (-cb * Mu_I + sb * Md_I) / (V_H * det_b)
    Yl_I = (sb * MD_I - cb * Me_I) / (V_H * det_b)
    Ytl_I = (-cb * MD_I + sb * Me_I) / (V_H * det_b)

    # Verify end-to-end algebraic reconstruction of all 19 measured inputs + chosen m1 directly from inverted (Yq, Ytq, Yl, Ytl):
    su_r, sd_r, V_r = extract_ckm_and_masses(V_H * (sb * Yq_I + cb * Ytq_I), V_H * (cb * Yq_I + sb * Ytq_I))
    MD_rec_e2e = V_H * (sb * Yl_I + cb * Ytl_I)
    Mnu_rec_e2e = -(MD_rec_e2e @ np.diag(1.0 / MR_diag) @ MD_rec_e2e.T)
    se_r, mnu_r, pmns_r = extract_pmns_and_mnu(V_H * (cb * Yl_I + sb * Ytl_I), Mnu_rec_e2e)
    J_ckm_t = float(np.imag(Vckm_I[0, 0] * Vckm_I[1, 1] * Vckm_I[0, 1].conj() * Vckm_I[1, 0].conj()))
    J_ckm_r = float(np.imag(V_r[0, 0] * V_r[1, 1] * V_r[0, 1].conj() * V_r[1, 0].conj()))
    mass_rel_errs = {
        "quarks_up_max_rel": float(np.max(np.abs(su_r - mu_I) / mu_I)),
        "quarks_dn_max_rel": float(np.max(np.abs(sd_r - md_I) / md_I)),
        "leptons_max_rel": float(np.max(np.abs(se_r - me_I) / me_I)),
        "mnu_max_rel": float(np.max(np.abs(mnu_r - mnu_t_GeV) / mnu_t_GeV)),
        "ckm_J_rel": abs(J_ckm_r - J_ckm_t) / abs(J_ckm_t),
    }
    mixing_abs_errs = {
        "ckm_abs_max_err": float(np.max(np.abs(np.abs(V_r) - np.abs(Vckm_I)))),
        "pmns_abs_max_err": float(np.max(np.abs(pmns_r["U_abs"] - np.abs(Upmns_t)))),
        "pmns_dCP_sin_err": abs(pmns_r["sin_dCP"] - math.sin(math.radians(NUFIT6_DCP_DEG))),
    }
    max_mass_rel_err = max(mass_rel_errs.values())
    max_mix_abs_err = max(mixing_abs_errs.values())
    _check(max_mass_rel_err < 1e-11 and max_mix_abs_err < 1e-11)

    # 4. Exact 1-Loop Complex 3x3 Matrix Yukawa RGE on the CONSISTENT PQ-10F Gauge Trajectory:
    tI, tC, tX = math.log(M_I), math.log(M_C), math.log(M_X)
    b1_4 = u_10F["b1_422_10F"]; B2_4 = u_10F["B2_422_10F"]
    b1_3 = u_10F["b1_3221_10F"]; B2_3 = u_10F["B2_3221_10F"]
    sol_g4 = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_4 + K2 * (g ** 3) * (B2_4 @ (g * g)),
                       [tX, tC], [g_X, g_X, g_X], dense_output=True, rtol=1e-12)
    g4C, gLC, gRC = [float(x) for x in sol_g4.sol(tC)]
    sol_g3 = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_3 + K2 * (g ** 3) * (B2_3 @ (g * g)),
                       [tC, tI], [g4C, gLC, gRC, g4C], dense_output=True, rtol=1e-12)

    def pack5(M1, M2, M3, M4, M5):
        arr = np.concatenate([M.ravel() for M in (M1, M2, M3, M4, M5)])
        return np.concatenate([arr.real, arr.imag])

    def unpack5(v):
        n = 45
        c = v[:n] + 1j * v[n:]
        return tuple(c[9 * k:9 * (k + 1)].reshape(3, 3) for k in range(5))

    def rhs_yuk_3221(t, v):
        Yq, Ytq, Yl, Ytl, fR = unpack5(v)
        g3, gL, gR, gBL = sol_g3.sol(t)
        bYq, bYtq, bYl, bYtl, bfR = yukawa_beta_3221_exact_mat(Yq, Ytq, Yl, Ytl, fR)
        cg_q = 8.0 * g3 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2 + 0.25 * gBL ** 2
        cg_l = 2.25 * gL ** 2 + 2.25 * gR ** 2 + 2.25 * gBL ** 2
        cg_f = 4.5 * gR ** 2 + 2.25 * gBL ** 2
        return K1 * pack5(bYq - cg_q * Yq, bYtq - cg_q * Ytq, bYl - cg_l * Yl, bYtl - cg_l * Ytl, bfR - cg_f * fR)

    sy3 = solve_ivp(rhs_yuk_3221, [tI, tC], pack5(Yq_I, Ytq_I, Yl_I, Ytl_I, fR_I),
                    method="Radau", dense_output=True, rtol=1e-10, atol=1e-13)
    _check(sy3.success)
    Yq_C, Ytq_C, Yl_C, Ytl_C, fR_C = unpack5(sy3.y[:, -1])

    # Exact matching at M_C under canonical Tr(C_15^2) = 1, C_15 = diag(1,1,1,-3)/(2 sqrt(3)):
    ca = math.cos(math.radians(alpha_deg))
    sa = math.sin(math.radians(alpha_deg))
    Y1_C = 0.25 * (3.0 * Yq_C + Yl_C) / ca
    S1_C = (0.5 * math.sqrt(3.0)) * (Yq_C - Yl_C) / sa
    Y2_C = 0.25 * (3.0 * Ytq_C + Ytl_C) / ca
    S2_C = (0.5 * math.sqrt(3.0)) * (Ytq_C - Ytl_C) / sa
    _check(float(np.max(np.abs((ca * Y1_C + (sa / (2.0 * math.sqrt(3.0))) * S1_C) - Yq_C))) < 1e-14)
    _check(float(np.max(np.abs((ca * Y1_C - (0.5 * math.sqrt(3.0)) * sa * S1_C) - Yl_C))) < 1e-14)
    _check(float(np.max(np.abs((ca * Y2_C + (sa / (2.0 * math.sqrt(3.0))) * S2_C) - Ytq_C))) < 1e-14)
    _check(float(np.max(np.abs((ca * Y2_C - (0.5 * math.sqrt(3.0)) * sa * S2_C) - Ytl_C))) < 1e-14)

    def rhs_yuk_422(t, v):
        Y1, Y2, S1, S2, fR = unpack5(v)
        g4, gL, gR = sol_g4.sol(t)
        bY1, bY2, bS1, bS2, bfR = yukawa_beta_422_exact_mat(Y1, Y2, S1, S2, fR)
        gY = 11.25 * g4 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2
        gF = 11.25 * g4 ** 2 + 4.5 * gR ** 2
        return K1 * pack5(bY1 - gY * Y1, bY2 - gY * Y2, bS1 - gY * S1, bS2 - gY * S2, bfR - gF * fR)

    sy4 = solve_ivp(rhs_yuk_422, [tC, tX], pack5(Y1_C, Y2_C, S1_C, S2_C, fR_C),
                    method="Radau", dense_output=True, rtol=1e-10, atol=1e-13)
    _check(sy4.success)
    Y1_X, Y2_X, S1_X, S2_X, fR_X = unpack5(sy4.y[:, -1])

    # Track TRUE trajectory maximum singular value over 400 dense points across [M_I, M_C] and [M_C, M_X]:
    traj_max_3221 = 0.0
    for tv in np.linspace(tI, tC, 200):
        mats = unpack5(sy3.sol(float(tv)))
        traj_max_3221 = max(traj_max_3221, max(float(np.max(np.linalg.svd(M, compute_uv=False))) for M in mats))
    traj_max_422 = 0.0
    for tv in np.linspace(tC, tX, 200):
        mats = unpack5(sy4.sol(float(tv)))
        traj_max_422 = max(traj_max_422, max(float(np.max(np.linalg.svd(M, compute_uv=False))) for M in mats))
    traj_max_all = max(traj_max_3221, traj_max_422)
    _check(traj_max_all < math.sqrt(4.0 * math.pi))

    sv_I = {nm: float(np.max(np.linalg.svd(M, compute_uv=False)))
            for nm, M in [("Yq", Yq_I), ("Ytq", Ytq_I), ("Yl", Yl_I), ("Ytl", Ytl_I), ("fR", fR_I)]}
    sv_C = {nm: float(np.max(np.linalg.svd(M, compute_uv=False)))
            for nm, M in [("Y1", Y1_C), ("Y2", Y2_C), ("S1", S1_C), ("S2", S2_C), ("fR", fR_C)]}
    sv_X = {nm: float(np.max(np.linalg.svd(M, compute_uv=False)))
            for nm, M in [("Y1", Y1_X), ("Y2", Y2_X), ("S1", S1_X), ("S2", S2_X), ("fR", fR_X)]}

    # Quantify the Clebsch-Gordan destructive cancellation between cos(a) Y_1 and (sqrt(3)/2) sin(a) S_1 at M_C:
    yt_I_val = float(np.max(np.linalg.svd(sb * Yq_I + cb * Ytq_I, compute_uv=False)))
    ynu_I_val = float(np.max(np.linalg.svd(sb * Yl_I + cb * Ytl_I, compute_uv=False)))
    ynu_over_yt_I = ynu_I_val / yt_I_val
    c_phi_C = float(np.max(np.linalg.svd(ca * Y1_C, compute_uv=False)))
    c_sig_C = float(np.max(np.linalg.svd(0.5 * math.sqrt(3.0) * sa * S1_C, compute_uv=False)))
    y_l_C_max = float(np.max(np.linalg.svd(Yl_C, compute_uv=False)))
    # Also compute the exact cancellation ratio at M_C itself: max(c_phi_C, c_sig_C) / y_l_C_max:
    cg_cancel_at_MC = max(c_phi_C, c_sig_C) / y_l_C_max

    return {
        "benchmark_gauge_trajectory": "PQ_10F_lgMI_9p40 (consistent with Theorem 4.1(c) & Theorem 4.3)",
        "inputs_citation": "Huang & Zhou (2020) Tables 2 & 3 MS-bar M_Z masses + PDG 2024 CKM + NuFIT 6.0 IC24 w/ SK-atm NO + chosen m_1 = 2.0 meV (low-energy Weinberg-op RG below M_I neglected); above m_t, SM gauge couplings (g1, g2, g3) come identically from s2.run_sm_2loop()",
        "svd_phase_note": "extract_ckm_and_masses explicitly canonicalizes all 5 relative CKM phases (V_ud, V_us, V_cs, V_cb, V_tb > 0) for cross-platform determinism. Setting M_d(M_I) = V_CKM^canon diag(m_d) fixes the unmeasured right-handed quark alignment as part of the benchmark data: multiplying V_CKM on the right by diagonal phases preserves all fitted low-energy CKM invariants while selecting a physically distinct UV texture (shifting UV sigma_max(Y1(M_X)) and CG cancellation by O(1%)).",
        "tan_beta": tan_beta,
        "abs_cos2beta": _num(abs(det_b), 6),
        "alpha_deg": alpha_deg,
        "machacek_vaughn_rge_self_test": mv_check,
        "masses_at_MI_GeV": {
            "up": [_num(x, 6) for x in mu_I],
            "down": [_num(x, 6) for x in md_I],
            "leptons": [_num(x, 6) for x in me_I],
            "m_nu_eV": [_num(x * 1e9, 5) for x in mnu_t_GeV],
            "sum_m_nu_eV": _num(sum_mnu_eV, 5),
            "M_R_GeV": [_num(x, 7) for x in MR_diag],
        },
        "algebraic_reconstruction_residuals_19obs_plus_m1": {
            "n_measured_inputs": 19,
            "enumeration": "6 quark masses + 4 CKM + 3 charged-lepton masses + 2 neutrino dm^2 + 4 PMNS (3 angles + d_CP); plus chosen m_1 = 2.0 meV",
            "mass_and_J_rel_errs": {k: _num(v, 4) for k, v in mass_rel_errs.items()},
            "mixing_abs_errs": {k: _num(v, 4) for k, v in mixing_abs_errs.items()},
            "max_mass_rel_err": _num(max_mass_rel_err, 4),
            "max_mixing_abs_err": _num(max_mix_abs_err, 4),
        },
        "trajectory_singular_values": {
            "at_M_I": {k: _num(v, 5) for k, v in sv_I.items()},
            "at_M_C": {k: _num(v, 5) for k, v in sv_C.items()},
            "at_M_X": {k: _num(v, 5) for k, v in sv_X.items()},
            "trajectory_max_sv_3221_200pts": _num(traj_max_3221, 5),
            "trajectory_max_sv_422_200pts": _num(traj_max_422, 5),
            "trajectory_max_sv_full_400pts": _num(traj_max_all, 5),
            "perturbative_limit_sqrt4pi": _num(math.sqrt(4.0 * math.pi), 5),
            "all_perturbative": bool(traj_max_all < math.sqrt(4.0 * math.pi)),
        },
        "cg_cancellation_and_ynu_over_yt": {
            "SU4_singlet_Phi_ratio_at_MX": 1.0,
            "cos_alpha_Y1_at_MC": _num(c_phi_C, 5),
            "half_sqrt3_sin_alpha_S1_at_MC": _num(c_sig_C, 5),
            "cancelled_Yl_at_MC": _num(y_l_C_max, 5),
            "cg_cancellation_factor_at_MC": _num(cg_cancel_at_MC, 4),
            "yt_at_MI": _num(yt_I_val, 5),
            "ynu_max_at_MI": _num(ynu_I_val, 5),
            "ynu_over_yt_at_MI": _num(ynu_over_yt_I, 5),
            "singlet_to_light_ratio_1_over_ynu_over_yt": _num(1.0 / ynu_over_yt_I, 4),
        },
        "_internal_Ynu_I": MD_I / V_H,
        "_internal_MR_diag": MR_diag,
    }


# ---------------------------------------------------------------------------
# 4. Theorem 4.3: Signed W_R-Included Unflavored Boltzmann Benchmarks on PQ-10F
# ---------------------------------------------------------------------------
def solve_boltzmann_wr_2gen(M1: float, M2: float, K1_eff: float, K2_eff: float,
                            eps1: float, eps2: float, M_WR: float, g_R: float,
                            wr_scale: float = 1.0, z_max: float = 65.0,
                            z0: float = 0.05, zero_initial_N: bool = False) -> dict:
    """Coupled (N_{N1}, N_{N2}, N_{B-L}) unflavored Radau Boltzmann rate model including
    propagator-regulated W_R Delta L = 1 scattering (Frere-Hambye-Vertongen 2008).
    Reports BOTH contact prefactor and actual propagator-suppressed z=1 rate & z_fo (None if never equilibrated)."""
    r2 = M2 / M1
    H1 = 1.66 * math.sqrt(G_STAR) * (M1 ** 2) / M_PL
    gamma_wr_contact_z1 = wr_scale * (9.0 * 1.202056903159594 / (16.0 * (math.pi ** 3))) * (g_R ** 4) * (M1 ** 5 / (M_WR ** 4)) / H1

    def s_wr_fn(z: float) -> float:
        T_over_MWR = (M1 / z) / M_WR
        prop_supp = 1.0 / ((1.0 + 9.0 * (T_over_MWR ** 2)) ** 2)
        return (gamma_wr_contact_z1 / (z ** 4)) * prop_supp

    # Actual propagator-suppressed rate at z=1 (Gamma_eff / H = z * S_wr(z) at z=1):
    gamma_wr_eff_z1 = s_wr_fn(1.0)
    # Actual freeze-out z_fo where Gamma_WR^eff(z) / H(z) = z * S_wr(z) = c * z / (z^2 + b)^2 = 1:
    # Exact analytic peak is at z_peak = sqrt(b/3) = sqrt(3) * M1 / M_WR (never misses narrow peaks!).
    if gamma_wr_contact_z1 <= 0.0:
        z_fo_eff = None
    else:
        z_peak = math.sqrt(3.0) * M1 / M_WR
        peak_val = z_peak * s_wr_fn(z_peak)
        if peak_val < 1.0:
            z_fo_eff = None
        else:
            z_hi = max(1e4, 10.0 * z_peak)
            while z_hi * s_wr_fn(z_hi) >= 1.0:
                z_hi *= 10.0
            z_fo_eff = float(brentq(lambda zv: zv * s_wr_fn(zv) - 1.0, z_peak, z_hi))

    def bessel_ratio(x: float) -> float:
        if x < 1e-4:
            return 0.5 * x
        if x > 100.0:
            return 1.0 - 1.5 / x
        return float(kn(1, x) / kn(2, x))

    def Neq(x: float) -> float:
        if x < 1e-4:
            return 1.0
        if x > 100.0:
            return 0.0
        return 0.5 * (x * x) * float(kn(2, x))

    def WID(K: float, r: float, z: float) -> float:
        x = r * z
        if x > 100.0:
            return 0.0
        return 0.25 * K * (r ** 4) * (z ** 3) * float(kn(1, x))

    def rhs(z, y):
        n1, n2, nbl = y
        eq1 = Neq(z)
        eq2 = Neq(r2 * z)
        D1 = K1_eff * z * bessel_ratio(z)
        D2 = K2_eff * (r2 ** 2) * z * bessel_ratio(r2 * z)
        S_wr = s_wr_fn(z)
        W1 = WID(K1_eff, 1.0, z)
        W2 = WID(K2_eff, r2, z)
        W_wr = 0.5 * S_wr * (eq1 + eq2)
        dn1 = -(D1 + S_wr) * (n1 - eq1)
        dn2 = -(D2 + S_wr) * (n2 - eq2)
        dnbl = -eps1 * D1 * (n1 - eq1) - eps2 * D2 * (n2 - eq2) - (W1 + W2 + W_wr) * nbl
        return [dn1, dn2, dnbl]

    y0 = [0.0, 0.0, 0.0] if zero_initial_N else [Neq(z0), Neq(r2 * z0), 0.0]
    sol = solve_ivp(rhs, [z0, z_max], y0, method="Radau", rtol=1e-9, atol=1e-13)
    _check(sol.success)
    nbl_f = float(sol.y[2, -1])
    eta_B = ETA_B_PREFAC * nbl_f
    return {
        "eta_B": eta_B,
        "N_BL_final": nbl_f,
        "Gamma_WR_contact_over_H_z1": gamma_wr_contact_z1,
        "Gamma_WR_eff_over_H_z1": gamma_wr_eff_z1,
        "z_fo_WR_eff": z_fo_eff,
    }


def compute_pilaftsis_underwood_eps(Ynu: np.ndarray, M1: float, M2: float) -> tuple[float, float, float, float, float, float]:
    """Exact dimensionless Pilaftsis-Underwood (2004, hep-ph/0309342) two-state self-energy CP
    asymmetries (note |eps_i| <= 1/2 by Cauchy-Schwarz + AM-GM; eps1 and eps2 add constructively)."""
    H = Ynu.conj().T @ Ynu
    h11 = float(np.real(H[0, 0]))
    h22 = float(np.real(H[1, 1]))
    im_h12_sq = float(np.imag(H[0, 1] ** 2))
    Gam1 = h11 * M1 / (8.0 * math.pi)
    Gam2 = h22 * M2 / (8.0 * math.pi)
    mt1_eV = (h11 * (V_H ** 2) / M1) * 1.0e9
    mt2_eV = (h22 * (V_H ** 2) / M2) * 1.0e9
    K1_eff = mt1_eV / M_STAR_EV
    K2_eff = mt2_eV / M_STAR_EV
    dM2 = M2 * M2 - M1 * M1
    eps1 = -(im_h12_sq / (h11 * h22)) * (M1 * dM2 * Gam2) / (dM2 * dM2 + (M1 * Gam2) ** 2)
    eps2 = -(im_h12_sq / (h11 * h22)) * (M2 * dM2 * Gam1) / (dM2 * dM2 + (M2 * Gam1) ** 2)
    _check(abs(eps1) <= 0.5 + 1e-12 and abs(eps2) <= 0.5 + 1e-12)
    return eps1, eps2, K1_eff, K2_eff, Gam1 / M1, Gam2 / M2


def analyze_wr_leptogenesis(u_10F: dict, flavor_res: dict) -> dict:
    """Theorem 4.3: Signed W_R-included unflavored Boltzmann benchmarks on the consistent
    PQ-10F gauge trajectory (M_WR = M_I = 2.512e9 GeV, g_R = 0.5461):
    (a) Disfavored hierarchical Davidson-Ibarra benchmark (using exact m_3 - m_1 bound);
    (b) Signed flavor-matched separated quasi-degenerate (N_1, N_2) benchmark with ZERO
        artificial sign flip, fitting exact Planck eta_B = +6.12e-10 via delta_res."""
    M_WR = u_10F["MI"]
    g_R = u_10F["gR_I"]

    # (a) Hierarchical Davidson-Ibarra benchmark (exact DI bound with m_3 - m_1!):
    m1_GeV = 0.0020e-9
    m3_GeV = math.sqrt(0.0020 ** 2 + NUFIT6_DM2_31) * 1.0e-9
    M1_h = 1.0e9
    eps_DI = (3.0 / (16.0 * math.pi)) * (M1_h * (m3_GeV - m1_GeV)) / (V_H ** 2)
    res_h_wr = solve_boltzmann_wr_2gen(M1_h, 5.0 * M1_h, 10.0, 10.0, -eps_DI, 0.0, M_WR, g_R)
    res_h_nowr = solve_boltzmann_wr_2gen(M1_h, 5.0 * M1_h, 10.0, 10.0, -eps_DI, 0.0, 1.0e20, g_R)
    _check(res_h_wr["eta_B"] > 0.0 and res_h_nowr["eta_B"] > 0.0)
    wr_washout_factor = res_h_nowr["eta_B"] / res_h_wr["eta_B"]
    shortfall_no_wr = ETA_B_OBS / res_h_nowr["eta_B"]
    shortfall_with_wr = ETA_B_OBS / res_h_wr["eta_B"]
    _check(shortfall_with_wr > 10.0)

    # (b) Signed flavor-matched quasi-degenerate (N_1, N_2) benchmark (ZERO sign flip!):
    Ynu_base = flavor_res["_internal_Ynu_I"]
    M1_r = float(flavor_res["_internal_MR_diag"][0])
    M2_base = float(flavor_res["_internal_MR_diag"][1])

    def eval_delta(log10_delta: float, wr_scale: float = 1.0, z0: float = 0.05, zero_initial_N: bool = False):
        delta = 10.0 ** log10_delta
        M2_r = M1_r * (1.0 + delta)
        Ynu_cur = Ynu_base.copy()
        Ynu_cur[:, 1] *= math.sqrt(M2_r / M2_base)
        eps1, eps2, K1_e, K2_e, g1m, g2m = compute_pilaftsis_underwood_eps(Ynu_cur, M1_r, M2_r)
        sol = solve_boltzmann_wr_2gen(M1_r, M2_r, K1_e, K2_e, eps1, eps2, M_WR, g_R,
                                      wr_scale=wr_scale, z0=z0, zero_initial_N=zero_initial_N)
        return sol["eta_B"], eps1, eps2, K1_e, K2_e, g1m, g2m, sol

    grid_ld = np.linspace(-9.5, -2.0, 31)
    vals_ld = [eval_delta(float(x))[0] - ETA_B_OBS for x in grid_ld]
    ld_star = None
    for i in range(len(grid_ld) - 2, -1, -1):
        if vals_ld[i] * vals_ld[i + 1] <= 0.0:
            ld_star = float(brentq(lambda x: eval_delta(x)[0] - ETA_B_OBS, grid_ld[i], grid_ld[i + 1], xtol=1e-10))
            break
    _check(ld_star is not None, f"Failed to bracket +Planck eta_B: min={min(vals_ld)}, max={max(vals_ld)}")
    delta_star = 10.0 ** ld_star
    eta_star, eps1_s, eps2_s, K1_s, K2_s, g1m_s, g2m_s, sol_star = eval_delta(ld_star, wr_scale=1.0)
    eta_nowr, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=0.0)
    eta_wr2x, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=2.0)
    eta_wr05x, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=0.5)
    # Strong-washout initial-condition sensitivity at T_RH = 6e7 GeV (z0 = 1.0, thermal & zero initial N)
    # and below-threshold T_RH = 5.0e7 GeV (z0 = 1.2, M_10F/T_0 = 50.24 > 45, zero initial N):
    eta_z1_th, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=1.0, z0=1.0, zero_initial_N=False)
    eta_z1_zero, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=1.0, z0=1.0, zero_initial_N=True)
    eta_z1p2_zero, _, _, _, _, _, _, _ = eval_delta(ld_star, wr_scale=1.0, z0=1.2, zero_initial_N=True)

    _check(eps1_s < 0.0 and eps2_s < 0.0)
    _check(abs(eta_star - ETA_B_OBS) / ETA_B_OBS < 1e-6)
    _check(delta_star > 100.0 * max(g1m_s, g2m_s))

    return {
        "benchmark_gauge_trajectory": "PQ_10F_lgMI_9p40",
        "model_caveat": "Unflavored single-(B-L) illustrative Boltzmann rate model with propagator-regulated W_R scattering (tau/mu flavor effects at M_1=6e7 GeV and gauge-mediated 3-body decays are refinements for future work).",
        "M_WR_GeV": _num(M_WR, 6),
        "g_R": _num(g_R, 6),
        "hierarchical_upper_envelope_run": {
            "scope_note": "Upper-envelope transport run using unrestricted DI ceiling with fixed K1=10 and formal z0=0.05 (T0=2e10 GeV > M_WR, above broken-phase domain), not a correlated Casas-Ibarra witness.",
            "M_R1_GeV": _num(M1_h, 5),
            "K1": 10.0,
            "eps_DI_max_m3_minus_m1": _num(eps_DI, 5),
            "Gamma_WR_contact_over_H_z1": _num(res_h_wr["Gamma_WR_contact_over_H_z1"], 5),
            "Gamma_WR_eff_over_H_z1": _num(res_h_wr["Gamma_WR_eff_over_H_z1"], 5),
            "z_fo_WR_eff": _num(res_h_wr["z_fo_WR_eff"], 4) if res_h_wr["z_fo_WR_eff"] is not None else None,
            "eta_B_no_WR": _num(res_h_nowr["eta_B"], 5),
            "eta_B_with_WR": _num(res_h_wr["eta_B"], 5),
            "shortfall_no_WR_DI_plus_washout": _num(shortfall_no_wr, 4),
            "incremental_WR_washout_factor": _num(wr_washout_factor, 4),
            "total_shortfall_below_Planck": _num(shortfall_with_wr, 4),
        },
        "flavor_matched_quasidegenerate_N1_N2": {
            "regime_note": "Separated quasi-degenerate self-energy enhancement (delta_res >> Gamma/M, two-state Pilaftsis-Underwood formula), not width-scale resonance delta ~ Gamma/M.",
            "M_R1_GeV": _num(M1_r, 6),
            "delta_res_fitted": _num(delta_star, 6),
            "Gamma1_over_M1": _num(g1m_s, 4),
            "Gamma2_over_M2": _num(g2m_s, 4),
            "delta_over_width_ratio": _num(delta_star / max(g1m_s, g2m_s), 5),
            "K1_eff": _num(K1_s, 5),
            "K2_eff": _num(K2_s, 5),
            "signed_eps1_res": _num(eps1_s, 5),
            "signed_eps2_res": _num(eps2_s, 5),
            "Gamma_WR_contact_over_H_z1": _num(sol_star["Gamma_WR_contact_over_H_z1"], 5),
            "Gamma_WR_eff_over_H_z1": _num(sol_star["Gamma_WR_eff_over_H_z1"], 5),
            "z_fo_WR_eff": _num(sol_star["z_fo_WR_eff"], 4) if sol_star["z_fo_WR_eff"] is not None else None,
            "eta_B_with_WR": _num(eta_star, 6),
            "eta_B_Planck_target": ETA_B_OBS,
            "eta_B_no_WR": _num(eta_nowr, 6),
            "WR_washout_penalty_ratio": _num(eta_nowr / eta_star, 5),
            "sensitivity_WR_0p5x_eta_B": _num(eta_wr05x, 6),
            "sensitivity_WR_2p0x_eta_B": _num(eta_wr2x, 6),
            "sensitivity_z0_1p0_thermal_eta_B": _num(eta_z1_th, 6),
            "sensitivity_z0_1p0_zeroN_eta_B": _num(eta_z1_zero, 6),
            "sensitivity_z0_1p2_T5e7_zeroN_eta_B": _num(eta_z1p2_zero, 6),
        },
    }


def main():
    print("=== PAPER XVI SCRIPT 3: PQ AXION DICHOTOMY, 3-GEN FLAVOR & SIGNED W_R LEPTOGENESIS ===")
    s2_json_path = ANC_DIR / "dynamical_h15_203sc_sos_results.json"
    _check(s2_json_path.exists(), f"Run Script 2 first to produce {s2_json_path}")
    s2_data = json.loads(s2_json_path.read_text(encoding="utf-8"))
    d1_row = [r for r in s2_data["paper16_203sc_dynamical_H15_SOS_benchmarks"] if r["label"].startswith("D1")][0]
    c14_I_d1 = np.array(d1_row["c14_at_MI"], dtype=np.float64)
    d1_info = {
        "label": d1_row["label"],
        "M_I_GeV": d1_row["scales"]["MI_GeV"],
        "M_C_GeV": d1_row["scales"]["MC_GeV"],
        "M_X_GeV": d1_row["scales"]["MX_GeV"],
        "gX": d1_row["scales"]["gX"],
        "gR_I": d1_row["scales"]["gR_I"],
    }

    # Exact 48-Weyl Machacek-Vaughn tensor self-test before running matrix RGEs:
    mv_chk = verify_machacek_vaughn_matrix_rges()
    print(f"  [MV Self-Test] G_3221 err={mv_chk['mv_48Weyl_14sc_G3221_max_err']:.2e}, "
          f"G_422 err={mv_chk['mv_48Weyl_188sc_G422_max_err']:.2e} (1-gen C_Y14/C_Y203 EXACT!)")

    # Theorem 4.1: Constructive PQ Dichotomy + 10_F KSVZ-GUT + 16-Scalar KKT at M_I:
    pq_res, u_10F = analyze_pq_axion_dichotomy(d1_info, c14_I_d1)
    r0 = pq_res["axion_regimes"][0]
    print(f"  [Thm 4.1 10_F KSVZ-GUT] N_DW={r0['N_DW']}, E/N={r0['E_over_N']:.4f}, f_a={r0['f_a_GeV']:.2e} GeV "
          f"({r0['SN1987A_safety_ratio']:.2f}x SN87A), m_a={r0['m_a_meV']:.3f} meV, g_agg={r0['g_agg_GeVinv']:.2e} GeV^-1")
    print(f"  [Thm 4.1 2-bi DFSZ-I]   derived N_DW=3, E/N=8/3, scanned 3-gen min sigma_max(M_D)~{pq_res['two_bidoublet_dfsz_I_extension']['scanned_3gen_UR_indep_min_sigma_max_MD_GeV']:.3f} GeV (f_R3~{pq_res['two_bidoublet_dfsz_I_extension']['implied_fR3_no_cancellation']:.2f})")
    print(f"  [Thm 4.1 16-sc KKT@M_I] exact floor={pq_res['kkt_16_scalar_certificate']['exact_rational_minV_16_floor']:+.7f} "
          f"<= MC_4000={pq_res['kkt_16_scalar_certificate']['mc_4000_minV_16']:+.7f} (portals 0.12/0.05/0.05)")

    # Theorems 4.2 & 4.3 on ONE shared consistent PQ-10F gauge trajectory (log10 M_I = 9.40):
    fl_init = build_3gen_flavor_and_rge(u_10F, mv_chk)
    lep_res = analyze_wr_leptogenesis(u_10F, fl_init)
    delta_fit = lep_res["flavor_matched_quasidegenerate_N1_N2"]["delta_res_fitted"]
    fl_res = build_3gen_flavor_and_rge(u_10F, mv_chk, delta_res=delta_fit)

    # Direct SIGNED cross-check (ZERO sign flip!):
    eps1_c, eps2_c, K1_c, K2_c, _, _ = compute_pilaftsis_underwood_eps(
        fl_res["_internal_Ynu_I"], float(fl_res["_internal_MR_diag"][0]), float(fl_res["_internal_MR_diag"][1])
    )
    _check(eps1_c < 0.0 and eps2_c < 0.0)
    sol_c = solve_boltzmann_wr_2gen(
        float(fl_res["_internal_MR_diag"][0]), float(fl_res["_internal_MR_diag"][1]),
        K1_c, K2_c, eps1_c, eps2_c, u_10F["MI"], u_10F["gR_I"]
    )
    _check(abs(sol_c["eta_B"] - ETA_B_OBS) / ETA_B_OBS < 1e-5)

    print(f"  [Thm 4.2 3-Gen PQ-10F]  mass_err={fl_res['algebraic_reconstruction_residuals_19obs_plus_m1']['max_mass_rel_err']:.2e}, "
          f"mix_err={fl_res['algebraic_reconstruction_residuals_19obs_plus_m1']['max_mixing_abs_err']:.2e}, "
          f"traj_max_sv={fl_res['trajectory_singular_values']['trajectory_max_sv_full_400pts']:.4f} < 3.545, "
          f"y_nu/y_t(M_I)={fl_res['cg_cancellation_and_ynu_over_yt']['ynu_over_yt_at_MI']:.4e} "
          f"(CG@MC={fl_res['cg_cancellation_and_ynu_over_yt']['cg_cancellation_factor_at_MC']:.1f}x)")
    h_r = lep_res["hierarchical_upper_envelope_run"]
    r_r = lep_res["flavor_matched_quasidegenerate_N1_N2"]
    print(f"  [Thm 4.3 Hierarchical]  M1={h_r['M_R1_GeV']:.1e}, Gamma_WR_eff/H={h_r['Gamma_WR_eff_over_H_z1']:.2e} "
          f"(contact={h_r['Gamma_WR_contact_over_H_z1']:.2e}), eta_B={h_r['eta_B_with_WR']:.2e} "
          f"({h_r['shortfall_no_WR_DI_plus_washout']:.1f}x DI x {h_r['incremental_WR_washout_factor']:.2f}x WR = {h_r['total_shortfall_below_Planck']:.1f}x low)")
    print(f"  [Thm 4.3 Quasi-Degen]   M1={r_r['M_R1_GeV']:.1e}, delta={r_r['delta_res_fitted']:.2e} "
          f"({r_r['delta_over_width_ratio']:.1e}x width), signed eps=({r_r['signed_eps1_res']:.2e},{r_r['signed_eps2_res']:.2e}), "
          f"WR_pen={r_r['WR_washout_penalty_ratio']:.4f}x, eta_B={r_r['eta_B_with_WR']:+.4e} "
          f"(z0=1 th:{r_r['sensitivity_z0_1p0_thermal_eta_B']:+.3e}, zeroN:{r_r['sensitivity_z0_1p0_zeroN_eta_B']:+.3e})")

    fl_json = {k: v for k, v in fl_res.items() if not k.startswith("_internal_")}
    out = {
        "schema_version": "paper16_script3_v3",
        "benchmark_separation_note": (
            "Section 3's D1-D3 benchmarks test the U(1)_B bidoublet-phase-symmetric 203-scalar potential (rank-1 Yukawas, "
            "tan_beta=1.12, no 10_F/sigma). Section 4's Theorems 4.1(c), 4.2, and 4.3 share ONE consistent "
            "non-PQ-Yukawa PQ-10F gauge-Yukawa benchmark (log10 M_I=9.40, 1-Weyl 10_F active above M_I, tan_beta=3.5, "
            "using s2.run_sm_2loop() gauge couplings identically above m_t)."
        ),
        "pq_10F_shared_gauge_benchmark": {
            "log10_MI": 9.40,
            "M_I_GeV": _num(u_10F["MI"], 6),
            "M_C_GeV": _num(u_10F["MC"], 6),
            "M_X_GeV": _num(u_10F["MX"], 6),
            "gX": _num(u_10F["gX"], 6),
            "gR_I": _num(u_10F["gR_I"], 6),
            "gBL_I": _num(u_10F["gBL_I"], 6),
        },
        "theorem_4_1_pq_axion_dichotomy_and_10F_ksvz_gut": pq_res,
        "theorem_4_2_3gen_nonpq_19obs_flavor_and_cg_suppression": fl_json,
        "theorem_4_3_wr_boltzmann_leptogenesis_benchmarks": lep_res,
        "all_green": True,
    }
    out_path = ANC_DIR / "pq_axion_3gen_flavor_leptogenesis_results.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
