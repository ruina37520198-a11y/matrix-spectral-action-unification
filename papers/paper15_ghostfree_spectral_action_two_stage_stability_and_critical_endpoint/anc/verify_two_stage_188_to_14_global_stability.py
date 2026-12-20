#!/usr/bin/env python3
"""
Paper XV (Part II, Paper 5) -- Standalone Verification Script 2:
Exact Two-Stage SO(10) -> G_422 (188 sc, 43 couplings) --(M_C)--> G_3221 (14 sc, 6 couplings)
--(M_I)--> SM Stability (Exact-Rational 15-Face KKT V_14 + 7-Slice Empirical V_188 Bound, 6/6 PQ Gates).

100% standalone, pure 7-bit ASCII, deterministic, zero PyTorch (NumPy/SciPy).
Outputs: anc/two_stage_188_to_14_global_stability_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
from fractions import Fraction
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, qr
from scipy.optimize import brentq, minimize


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "two_stage_188_to_14_global_stability_results.json"

# PDG 2024 & calibrated Paper IX / XIV constants
M_Z = 91.1876
M_T_CEN = 172.57
M_H_CEN = 125.20
M_W_CEN = 80.3692
V_EW = 246.22
ALPHA_S_CEN = 0.1180
M_NU3_NUFIT6 = 5.0129831e-11  # sqrt(Delta m^2_31 = 2.513e-3 eV^2) in GeV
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
    return float(f"{xf:.{sig}g}") if math.isfinite(xf) else None


def _num_down(x: float, sig: int = 8):
    """Outward (downward) decimal rounding for certified lower bounds so serialization never rounds up."""
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    exp = math.floor(math.log10(abs(x)))
    scale = 10.0 ** (sig - 1 - exp)
    floored = math.floor(x * scale) / scale
    if floored > x:
        floored = math.nextafter(floored, -math.inf)
    return float(f"{floored:.{sig}g}")


# ---------------------------------------------------------------------------
# 1. Exact 2-Loop SM, G_3221, and G_422 Gauge Beta Functions
# ---------------------------------------------------------------------------
def compute_b2_machacek_vaughn(C2G, weyls, cplx_scalars) -> np.ndarray:
    n = len(C2G)
    M = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        M[a, a] = -(34.0 / 3.0) * (C2G[a] ** 2)
    for mult, dims, Ts, C2s in weyls:
        tot_d = math.prod(dims)
        for a in range(n):
            Sa = mult * (tot_d / dims[a]) * Ts[a]
            M[a, a] += Sa * (2.0 * C2s[a] + (10.0 / 3.0) * C2G[a])
            for b in range(n):
                if b != a:
                    M[a, b] += 2.0 * Sa * C2s[b]
    for mult, dims, Ts, C2s in cplx_scalars:
        tot_d = math.prod(dims)
        for a in range(n):
            Sa = mult * (tot_d / dims[a]) * Ts[a]
            M[a, a] += Sa * (4.0 * C2s[a] + (2.0 / 3.0) * C2G[a])
            for b in range(n):
                if b != a:
                    M[a, b] += 4.0 * Sa * C2s[b]
    return M


def derive_g3221_betas(n_bi: int = 1, n_delR: int = 1) -> tuple[np.ndarray, np.ndarray]:
    # Self-check Machacek-Vaughn engine against exact SM B2_SM first
    sm_weyl = [
        (3, (1, 2, 3), (0.6 / 36.0, 0.5, 0.5), (0.6 / 36.0, 0.75, 4.0 / 3.0)),
        (3, (1, 1, 3), (0.6 * 4.0 / 9.0, 0.0, 0.5), (0.6 * 4.0 / 9.0, 0.0, 4.0 / 3.0)),
        (3, (1, 1, 3), (0.6 / 9.0, 0.0, 0.5), (0.6 / 9.0, 0.0, 4.0 / 3.0)),
        (3, (1, 2, 1), (0.6 * 0.25, 0.5, 0.0), (0.6 * 0.25, 0.75, 0.0)),
        (3, (1, 1, 1), (0.6, 0.0, 0.0), (0.6, 0.0, 0.0)),
    ]
    sm_scal = [(1, (1, 2, 1), (0.6 * 0.25, 0.5, 0.0), (0.6 * 0.25, 0.75, 0.0))]
    _check(np.max(np.abs(compute_b2_machacek_vaughn(np.array([0.0, 2.0, 3.0]), sm_weyl, sm_scal) - B2_SM)) < 1e-12)

    B1 = np.array([
        -7.0,
        -10.0 / 3.0 + (1.0 / 3.0) * n_bi,
        -10.0 / 3.0 + (1.0 / 3.0) * n_bi + (2.0 / 3.0) * n_delR,
        4.0 + 1.5 * n_delR,
    ], dtype=np.float64)
    weyls = [
        (3, (3, 2, 1, 1), (0.5, 0.5, 0.0, 1.0 / 24.0), (4.0 / 3.0, 0.75, 0.0, 1.0 / 24.0)),
        (3, (3, 1, 2, 1), (0.5, 0.0, 0.5, 1.0 / 24.0), (4.0 / 3.0, 0.0, 0.75, 1.0 / 24.0)),
        (3, (1, 2, 1, 1), (0.0, 0.5, 0.0, 3.0 / 8.0), (0.0, 0.75, 0.0, 3.0 / 8.0)),
        (3, (1, 1, 2, 1), (0.0, 0.0, 0.5, 3.0 / 8.0), (0.0, 0.0, 0.75, 3.0 / 8.0)),
    ]
    scals = [
        (n_bi, (1, 2, 2, 1), (0.0, 0.5, 0.5, 0.0), (0.0, 0.75, 0.75, 0.0)),
        (n_delR, (1, 1, 3, 1), (0.0, 0.0, 2.0, 1.5), (0.0, 0.0, 2.0, 1.5)),
    ]
    B2 = compute_b2_machacek_vaughn(np.array([3.0, 2.0, 2.0, 0.0]), weyls, scals)
    return B1, B2


def derive_g422_betas(include_sigma15: bool = True) -> tuple[np.ndarray, np.ndarray]:
    C2G = np.array([4.0, 2.0, 2.0])
    weyls = [
        (3, (4, 2, 1), (0.5, 0.5, 0.0), (15.0 / 8.0, 0.75, 0.0)),
        (3, (4, 1, 2), (0.5, 0.0, 0.5), (15.0 / 8.0, 0.0, 0.75)),
    ]
    scals = [
        (1.0, (1, 2, 2), (0.0, 0.5, 0.5), (0.0, 0.75, 0.75)),
        (1.0, (10, 1, 3), (3.0, 0.0, 2.0), (4.5, 0.0, 2.0)),
    ]
    if include_sigma15:
        scals.append((1.0, (15, 2, 2), (4.0, 0.5, 0.5), (4.0, 0.75, 0.75)))
    B1 = np.array([
        -44.0 / 3.0 + 4.0 + (1.0 / 3.0) * (3.0 * 3.0 + (4.0 * 4.0 if include_sigma15 else 0.0)),
        -22.0 / 3.0 + 4.0 + (1.0 / 3.0) * (1.0 + (15.0 if include_sigma15 else 0.0)),
        -22.0 / 3.0 + 4.0 + (1.0 / 3.0) * (1.0 + 20.0 + (15.0 if include_sigma15 else 0.0)),
    ], dtype=np.float64)
    B2 = compute_b2_machacek_vaughn(C2G, weyls, scals)
    return B1, B2


B1_3221_14, B2_3221_14 = derive_g3221_betas(1, 1)
B1_422_188, B2_422_188 = derive_g422_betas(True)


def run_sm_2loop(m_t: float = M_T_CEN, m_h: float = M_H_CEN, m_w: float = M_W_CEN, alpha_s: float = ALPHA_S_CEN):
    """Buttazzo et al. (2013) 2-loop SM RGEs with exact tree-level quadratic M_h term."""
    gY = 0.35830 + 0.00011 * (m_t - 173.34) - 0.00020 * (m_w - 80.384) / 0.014
    g1 = math.sqrt(5.0 / 3.0) * gY
    g2 = 0.64779 + 0.00004 * (m_t - 173.34) + 0.00011 * (m_w - 80.384) / 0.014
    g3 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    yt = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam = 0.12604 + 0.00206 * (m_h - 125.15) - 0.00004 * (m_t - 173.34) + ((m_h - 125.15) ** 2) / (2.0 * V_EW * V_EW)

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

    return solve_ivp(rhs, [math.log(m_t), math.log(1.22e19)], [g1, g2, g3, yt, lam],
                     dense_output=True, rtol=1e-11, atol=1e-13)


def calibrated_tau_p(mx_gev: float, g_x: float) -> float:
    """Calibrated Paper IX / XIV proton lifetime tau(p -> e+ pi0) in years."""
    return 4.2745e34 * ((mx_gev / 6.8797e15) ** 4) * ((0.58943 / g_x) ** 4)


def solve_two_stage_unification(lgMI: float, m_t: float = M_T_CEN, alpha_s: float = ALPHA_S_CEN, m_h: float = M_H_CEN):
    MI = 10.0 ** lgMI
    tI = math.log(MI)
    sol_sm = run_sm_2loop(m_t=m_t, m_h=m_h, alpha_s=alpha_s)
    _check(sol_sm.success and sol_sm.t[0] <= tI <= sol_sm.t[-1], "SM 2-loop ODE did not reach M_I")
    g1I, g2I, g3I, ytI, lamI = [float(x) for x in sol_sm.sol(tI)]
    min_lam_sm = float(np.min(sol_sm.sol(np.linspace(math.log(m_t), tI, 300))[4]))

    def eval_u(gR_I: float):
        inv_gBL2 = 0.5 * (5.0 / (g1I ** 2) - 3.0 / (gR_I ** 2))
        if inv_gBL2 <= 0.1:
            return None
        gBL_I = 1.0 / math.sqrt(inv_gBL2)
        if gBL_I >= g3I:
            return None
        def rhs3(_t, g):
            return K1 * (g ** 3) * B1_3221_14 + K2 * (g ** 3) * (B2_3221_14 @ (g * g))
        def ev_MC(_t, g):
            return g[0] - g[3]
        ev_MC.terminal = True
        ev_MC.direction = -1
        sol3 = solve_ivp(rhs3, [tI, math.log(1e19)], [g3I, g2I, gR_I, gBL_I], events=[ev_MC], rtol=1e-11, atol=1e-13)
        if len(sol3.t_events[0]) == 0:
            return None
        tC = float(sol3.t_events[0][0])
        gC = sol3.y_events[0][0]
        def rhs4(_t, g):
            return K1 * (g ** 3) * B1_422_188 + K2 * (g ** 3) * (B2_422_188 @ (g * g))
        def ev_MX(_t, g):
            return g[0] - g[1]
        ev_MX.terminal = True
        sol4 = solve_ivp(rhs4, [tC, math.log(1e19)], [float(gC[0]), float(gC[1]), float(gC[2])], events=[ev_MX], rtol=1e-11, atol=1e-13)
        if len(sol4.t_events[0]) == 0:
            return None
        tX = float(sol4.t_events[0][0])
        gX_v = sol4.y_events[0][0]
        return dict(
            lgMI=lgMI, MI=MI, MC=math.exp(tC), MX=math.exp(tX), tI=tI, tC=tC, tX=tX,
            g3I=g3I, g2I=g2I, gR_I=gR_I, gBL_I=gBL_I, ytI=ytI, lamI=lamI, min_lam_sm=min_lam_sm,
            gC=gC, gX=float(gX_v[0]), diff_RL=float(gX_v[2] - gX_v[1]),
        )

    prev = None
    for gr in np.linspace(0.42, 0.72, 48):
        r = eval_u(float(gr))
        if r is not None and prev is not None and prev["diff_RL"] * r["diff_RL"] <= 0.0:
            gr_s = float(brentq(lambda x: eval_u(x)["diff_RL"], prev["gR_I"], r["gR_I"], xtol=1e-11))
            rs = eval_u(gr_s)
            rs["tau_p"] = calibrated_tau_p(rs["MX"], rs["gX"])
            return rs
        prev = r
    return None


# ---------------------------------------------------------------------------
# 2. Exact 188-Scalar (43-Coupling) G_422 Algebra (Standalone Pure NumPy)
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
        self.DMrp_bas = np.einsum("pijab,qklab->pqijkl", Dc, D)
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

    def eval_val_and_grad(self, phi: np.ndarray, c48: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact reverse-mode analytical value and gradient of V(phi) = sum_k c48[k] I_k(phi).
        300x faster than forming 48 dense 188x188 Hessians; verified to < 1e-13 against (1/3) H(phi) phi."""
        w = c48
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
        Sig_bid_c = Sig_bid.conj()
        S_LR = np.einsum("Aax,Aby->axby", Sig_bid_c, Sig_bid)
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
        val = float(np.dot(w, [float(np.real(x)) for x in v_c]))

        # Reverse-mode adjoint accumulation (dV = Re sum g_X * dX)
        g_trP = 2.0 * w[0] * trP + w[10] * nD + w[14] * trS
        g_nD = 2.0 * w[2] * nD + w[10] * trP + w[24] * trS
        g_trS = 2.0 * w[32] * trS + w[14] * trP + w[24] * nD

        g_P_R = 2.0 * w[1] * P_R.T + w[11] * R_D.T + w[15] * S_R.T
        g_P_L = w[16] * S_L.T
        g_P_LR = w[17] * np.transpose(S_LR, (2, 3, 0, 1))
        g_PP_c = 2.0 * w[18] * T_SS + 2.0 * w[19] * np.transpose(T_SS, (0, 3, 2, 1))

        g_C_D = (2.0 * (w[3] + w[8]) * C_D.T + 2.0 * w[12] * PS_col.T
                 + w[26] * A_C1 + w[28] * A12_00.T)
        g_R_D = 2.0 * (w[4] + w[9]) * R_D.T + w[11] * P_R.T + w[25] * S_R.T
        g_M_cr = (2.0 * w[5] * np.transpose(M_cr, (1, 0, 3, 2))
                  + 2.0 * w[13] * np.transpose(PS_full, (1, 0, 3, 2))
                  + w[27] * np.transpose(A_C1R, (0, 1, 3, 2))
                  + w[29] * np.transpose(A12_R, (1, 0, 3, 2)))
        g_M_rp = 2.0 * w[6] * np.transpose(M_rp, (2, 3, 0, 1)) + w[30] * np.transpose(SS_R0, (1, 3, 0, 2))
        g_M_cp = 2.0 * w[7] * np.transpose(M_cp, (2, 3, 0, 1))
        g_M_full_D = w[31] * np.transpose(SS_R1, (1, 3, 0, 2, 4, 5))

        g_S_R = w[15] * P_R.T + w[25] * R_D.T + 2.0 * w[33] * S_R.T
        g_S_L = w[16] * P_L.T + 2.0 * w[34] * S_L.T
        g_S_LR = w[17] * np.transpose(P_LR, (2, 3, 0, 1)) + 2.0 * w[35] * np.transpose(S_LR, (2, 3, 0, 1))
        g_T_SS = (2.0 * w[18] * PP_c + 2.0 * w[19] * np.transpose(PP_c, (0, 3, 2, 1))
                  + w[36] * T_SdSd + w[37] * np.transpose(T_SdSd, (0, 3, 2, 1))
                  + w[38] * np.transpose(T_SdSd, (2, 1, 0, 3)) + w[39] * np.transpose(T_SdSd, (2, 3, 0, 1)))
        g_T_SdSd = (w[36] * T_SS + w[37] * np.transpose(T_SS, (0, 3, 2, 1))
                    + w[38] * np.transpose(T_SS, (2, 1, 0, 3)) + w[39] * np.transpose(T_SS, (2, 3, 0, 1)))
        g_T_SS = g_T_SS + g_T_SdSd.conj()

        g_PS_col = 2.0 * w[12] * C_D.T + 2.0 * w[20] * A12_00.T
        g_PS_full = 2.0 * w[13] * np.transpose(M_cr, (1, 0, 3, 2)) + 2.0 * w[21] * np.transpose(A12_R, (1, 0, 3, 2))
        g_PS_L = 2.0 * w[22] * np.transpose(A12_L, (1, 0, 3, 2))
        g_PS_all = 2.0 * w[23] * np.transpose(A12, (1, 0, 4, 5, 2, 3))

        g_A12_00 = 2.0 * w[20] * PS_col.T + w[28] * C_D.T + 2.0 * w[40] * A12_00.T
        g_A12_R = 2.0 * w[21] * np.transpose(PS_full, (1, 0, 3, 2)) + w[29] * np.transpose(M_cr, (1, 0, 3, 2)) + 2.0 * w[41] * np.transpose(A12_R, (1, 0, 3, 2))
        g_A12_L = 2.0 * w[22] * np.transpose(PS_L, (1, 0, 3, 2)) + 2.0 * w[42] * np.transpose(A12_L, (1, 0, 3, 2))
        g_A12 = 2.0 * w[23] * np.transpose(PS_all, (1, 0, 4, 5, 2, 3)) + 2.0 * w[43] * np.transpose(A12, (1, 0, 4, 5, 2, 3))
        # Backprop A12_00, A12_R, A12_L into A12:
        I2 = np.eye(2, dtype=np.complex128)
        g_A12 = g_A12 + np.einsum("ji,ac,bd->jiabcd", g_A12_00, I2, I2)
        g_A12 = g_A12 + np.einsum("jixz,ac->jiacxz", g_A12_R, I2).transpose(0, 1, 2, 4, 3, 5)
        g_A12 = g_A12 + np.einsum("jiac,bd->jiabcd", g_A12_L, I2)

        g_B_SS = (w[44] * np.transpose(B_SdSd, (1, 0, 4, 5, 2, 3))
                  + w[45] * np.transpose(B_SdSd, (1, 0, 4, 3, 2, 5))
                  + w[46] * np.transpose(B_SdSd, (1, 0, 2, 5, 4, 3))
                  + w[47] * np.transpose(B_SdSd, (1, 0, 2, 3, 4, 5)))
        g_B_SdSd = (w[44] * np.transpose(B_SS, (1, 0, 4, 5, 2, 3))
                    + w[45] * np.transpose(B_SS, (1, 0, 4, 3, 2, 5))
                    + w[46] * np.transpose(B_SS, (1, 0, 2, 5, 4, 3))
                    + w[47] * np.transpose(B_SS, (1, 0, 2, 3, 4, 5)))
        g_B_SS = g_B_SS + np.transpose(g_B_SdSd.conj(), (1, 0, 4, 5, 2, 3))

        g_A_C1 = w[26] * C_D
        g_A_C1R = w[27] * np.transpose(M_cr, (0, 1, 3, 2))
        g_SS_R0 = w[30] * np.transpose(M_rp, (2, 0, 3, 1))
        g_SS_R1 = w[31] * np.transpose(M_full_D, (2, 0, 3, 1, 4, 5))

        # Backprop S_R, S_L into S_LR:
        g_S_LR = g_S_LR + np.einsum("vu,ab->avbu", g_S_R, I2) + np.einsum("dc,xy->dxcy", g_S_L, I2)

        # Backprop to Phi / Pc:
        g_Pc = (Phi @ g_P_R.T
                + np.einsum("cd,du->cu", g_P_L, Phi)
                + np.einsum("axby,by->ax", g_P_LR, Phi)
                + np.einsum("axby,by->ax", g_PP_c, Pc) + np.einsum("byax,by->ax", g_PP_c, Pc)
                + np.einsum("ij,ijax->ax", g_PS_col, Sig)
                + np.einsum("ijxy,ijay->ax", g_PS_full, Sig)
                + np.einsum("ijca,ijax->cx", g_PS_L, Sig)
                + np.einsum("ijczax,ijax->cz", g_PS_all, Sig))
        g_Phi = (Pc @ g_P_R
                 + np.einsum("cd,cu->du", g_P_L, Pc)
                 + np.einsum("axby,ax->by", g_P_LR, Pc)
                 + g_Pc.conj())

        # Backprop to Sig / Sd / Sig_bid:
        g_Sd = (np.einsum("ijaxby,kjby->ikax", g_A12, Sig)
                + np.einsum("jk,kiax->ijax", g_A_C1, Sig)
                + np.einsum("jkxy,kiay->ijax", g_A_C1R, Sig)
                + np.einsum("ijkl,klax->ijax", g_SS_R0, Sig)
                + np.einsum("ijklxy,klay->ijax", g_SS_R1, Sig))
        g_Sig = (np.einsum("ijaxby,ikax->kjby", g_A12, Sd)
                 + np.einsum("ijaxby,kjby->ikax", g_B_SS, Sig) + np.einsum("ijaxby,ikax->kjby", g_B_SS, Sig)
                 + np.einsum("ij,ax->ijax", g_PS_col, Pc)
                 + np.einsum("ijxy,ax->ijay", g_PS_full, Pc)
                 + np.einsum("ijca,cx->ijax", g_PS_L, Pc)
                 + np.einsum("ijczax,cz->ijax", g_PS_all, Pc)
                 + np.einsum("jk,ijax->kiax", g_A_C1, Sd)
                 + np.einsum("jkxy,ijax->kiay", g_A_C1R, Sd)
                 + np.einsum("ijkl,ijax->klax", g_SS_R0, Sd)
                 + np.einsum("ijklxy,ijax->klay", g_SS_R1, Sd)
                 + np.swapaxes(g_Sd.conj(), 0, 1))
        g_Sig_bid_c = np.einsum("axby,Aby->Aax", g_S_LR, Sig_bid)
        g_Sig_bid = (np.einsum("axby,Aax->Aby", g_S_LR, Sig_bid_c)
                     + np.einsum("axby,Aby->Aax", g_T_SS, Sig_bid) + np.einsum("axby,Aax->Aby", g_T_SS, Sig_bid)
                     + np.einsum("ijax,Aij->Aax", g_Sig, self.C4)
                     + g_Sig_bid_c.conj())

        # Backprop to Del / Delc:
        g_Delc = (np.einsum("ij,jkab->ikab", g_C_D, Del)
                  + np.einsum("ab,ijbc->ijac", g_R_D, Del)
                  + np.einsum("ijab,jkbc->ikac", g_M_cr, Del)
                  + np.einsum("abcd,ijcd->ijab", g_M_cp, Del)
                  + np.einsum("ijkl,klab->ijab", g_M_rp, Del)
                  + np.einsum("jlikxy,ikxv->jlyv", g_M_full_D, Del))
        g_Del = (np.einsum("ij,ikab->jkab", g_C_D, Delc)
                 + np.einsum("ab,ijac->ijbc", g_R_D, Delc)
                 + np.einsum("ijab,ikac->jkbc", g_M_cr, Delc)
                 + np.einsum("abcd,ijab->ijcd", g_M_cp, Delc)
                 + np.einsum("ijkl,ijab->klab", g_M_rp, Delc)
                 + np.einsum("jlikxy,jlyv->ikxv", g_M_full_D, Delc)
                 + g_Delc.conj())

        grad = np.empty(188, dtype=np.float64)
        grad[:8] = np.real(np.einsum("ax,pax->p", g_Phi, self.Ms)) + g_trP * phi[:8]
        grad[8:128] = np.real(np.einsum("Aax,pax->Ap", g_Sig_bid, self.Ms)).reshape(120) + g_trS * phi[8:128]
        grad[128:] = np.real(np.einsum("ijab,pijab->p", g_Del, self.D_bas)) + g_nD * phi[128:]
        return val, grad

    def eval_hessians_48(self, phi: np.ndarray) -> np.ndarray:
        Ms, Mc, C4, D, Dc = self.Ms, self.Mc, self.C4, self.D_bas, self.Dc
        slP, slS, slD, slPS = slice(0, 8), slice(8, 128), slice(128, 188), slice(0, 128)
        I15, PL_bas, m_PS = self.I15, self.PL_bas, self.m_PS
        Phi = np.tensordot(phi[:8], Ms, axes=([0], [0]))
        Sig_bid = np.tensordot(phi[8:128].reshape(15, 8), Ms, axes=([1], [0]))
        Sig_bid_c = Sig_bid.conj()
        Sig = np.tensordot(C4, Sig_bid, axes=([0], [0]))
        Del = np.tensordot(phi[128:], D, axes=([0], [0]))
        Pc, Sd, Delc = Phi.conj(), np.swapaxes(Sig.conj(), 0, 1), Del.conj()
        P_R = Pc.T @ Phi; trP = float(np.real(np.trace(P_R)))
        JP_R = np.einsum("pax,ay->pxy", Mc, Phi) + np.einsum("ax,pay->pxy", Pc, Ms); JtrP = phi[:8]
        P_L = np.einsum("cu,du->cd", Pc, Phi)
        JP_L = np.einsum("pcu,du->pcd", Mc, Phi) + np.einsum("cu,pdu->pcd", Pc, Ms)
        P_LR = np.einsum("ax,by->axby", Pc, Phi)
        JP_LR = np.einsum("pax,by->paxby", Mc, Phi) + np.einsum("ax,pby->paxby", Pc, Ms)
        PP_c = np.einsum("ax,by->axby", Pc, Pc)
        JPP_c = np.einsum("pax,by->paxby", Mc, Pc) + np.einsum("ax,pby->paxby", Pc, Mc)
        nD = float(np.real(np.einsum("ijab,ijab->", Delc, Del))); JnD = phi[128:]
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
        trS = 0.5 * float(np.dot(phi[8:128], phi[8:128])); JtrS = phi[8:128]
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
        Hs = []
        HP1 = np.zeros((188, 188)); HP1[slP, slP] = 2.0 * trP * np.eye(8) + 2.0 * np.outer(JtrP, JtrP)
        Hs.append(HP1)
        Hs.append(self._H_pair(slP, JP_R, slP, np.swapaxes(JP_R, 1, 2), [(slP, slP, 2.0 * self._sym(np.einsum("pqxy,yx->pq", self.PR_bas, P_R)))]))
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
        Hs.append(self._H_pair(slP, JtrP[:, None], slD, JnD[:, None], [(slP, slP, nD * np.eye(8)), (slD, slD, trP * np.eye(60))]))
        Hs.append(self._H_pair(slP, JP_R, slD, np.swapaxes(JR_D, 1, 2),
                               [(slP, slP, self._sym(np.einsum("pqab,ba->pq", self.PR_bas, R_D))),
                                (slD, slD, self._sym(np.einsum("pqab,ba->pq", self.DR_bas, P_R)))]))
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


class Exact188Algebra:
    def __init__(self):
        self.hess_eng = PureNumpyHessian48()
        self.G4, self.GL, self.GR = build_g422_generators_188()
        names_48 = [x[0] for x in CANDIDATE_DEGREES_48]
        degs_48 = np.array([x[1] for x in CANDIDATE_DEGREES_48], dtype=np.int64)
        rng = np.random.default_rng(20260414)
        n_pts = 56
        self.phis = rng.normal(size=(n_pts, 188)) * 0.35
        M_all = np.array([self.hess_eng.eval_values_48(p) for p in self.phis])

        R_rand = sum(rng.normal() * M for M in self.G4 + self.GL + self.GR)
        v0 = M_all[0]
        v1 = self.hess_eng.eval_values_48(expm(0.15 * R_rand) @ self.phis[0])
        self.gauge_inv_err = float(np.max(np.abs(v1 - v0) / (np.abs(v0) + 1.0)))
        _check(self.gauge_inv_err < 1e-12)

        _, sv, _ = np.linalg.svd(M_all, full_matrices=False)
        rank = int(np.sum(sv > 1e-10 * sv[0]))
        _check(rank == 43)
        kept = [0, 1]
        rem = [i for i in range(48) if i not in kept]
        Q0, _ = np.linalg.qr(M_all[:, kept])
        M_rem = M_all[:, rem] - Q0 @ (Q0.T @ M_all[:, rem])
        _, _, piv = qr(M_rem, pivoting=True)
        kept += [rem[p] for p in piv[:rank - len(kept)]]
        self.kept_idx = np.array(kept, dtype=np.int64)
        self.names = [names_48[i] for i in self.kept_idx]
        self.degs = degs_48[self.kept_idx]
        self.A_bas = M_all[:, self.kept_idx]
        self.A_pinv = np.linalg.pinv(self.A_bas)

        T_gram = np.zeros((n_pts, rank, rank), dtype=np.float64)
        for m in range(n_pts):
            Hf = self.hess_eng.eval_hessians_48(self.phis[m])[self.kept_idx].reshape(rank, -1)
            T_gram[m] = 0.5 * (Hf @ Hf.T)
        T_flat = T_gram.reshape(n_pts, rank * rank)
        S_flat = self.A_pinv @ T_flat
        res_S = self.A_bas @ S_flat - T_flat
        norms_T = np.linalg.norm(T_flat, axis=0)
        nz = norms_T > 1e-8
        self.S_closure = float(np.max(np.linalg.norm(res_S, axis=0)[nz] / norms_T[nz]))
        self.S = S_flat.reshape(rank, rank, rank)
        self.S16_err = float(np.max(np.abs(16.0 * self.S - np.round(16.0 * self.S))))
        _check(self.S_closure < 1e-10 and self.S16_err < 1e-8)

        def gbox(g4, gL, gR):
            out = np.zeros(n_pts)
            for m in range(n_pts):
                p = self.phis[m]
                Vm = np.array([g4 * (R @ p) for R in self.G4] + [gL * (R @ p) for R in self.GL] + [gR * (R @ p) for R in self.GR])
                MG2 = Vm @ Vm.T
                out[m] = 1.5 * float(np.sum(MG2 * MG2))
            return out
        gb4, gbL, gbR = gbox(1, 0, 0), gbox(0, 1, 0), gbox(0, 0, 1)
        G_pts = np.column_stack([gb4, gbL, gbR, gbox(1, 1, 0) - gb4 - gbL, gbox(1, 0, 1) - gb4 - gbR, gbox(0, 1, 1) - gbL - gbR])
        self.G = self.A_pinv @ G_pts
        self.G_closure = float(np.max(np.linalg.norm(self.A_bas @ self.G - G_pts, axis=0) / np.maximum(np.linalg.norm(G_pts, axis=0), 1e-12)))
        self.G8_err = float(np.max(np.abs(8.0 * self.G - np.round(8.0 * self.G))))
        _check(self.G_closure < 1e-11 and self.G8_err < 1e-9)

    def build_spectral_ic(self, Y1X, Y2X, S1X, S2X, fRX, gX: float, xi: float, R_Z: float = 1.0):
        Y_phys = build_188_yukawas(Y1X, Y2X, S1X, S2X, fRX)
        trP = float(np.real(np.trace(Y1X.conj().T @ Y1X + Y2X.conj().T @ Y2X)))
        trS = float(np.real(np.trace(S1X.conj().T @ S1X + S2X.conj().T @ S2X)))
        trD = float(np.real(np.trace(fRX.conj().T @ fRX)))
        Y_use = np.concatenate([
            Y_phys[:8] * (gX / math.sqrt(trP)),
            Y_phys[8:128] * (2.0 * gX / math.sqrt(trS)),
            Y_phys[128:] * (math.sqrt(8.0) * gX / math.sqrt(trD)),
        ], axis=0)
        M = np.tensordot(self.phis, Y_use, axes=([1], [0]))
        A = np.matmul(np.conj(np.swapaxes(M, 1, 2)), M)
        V_cl = R_Z * np.real(np.einsum("mij,mji->m", A, A)) / (8.0 * gX ** 2)
        V_fd = -(gX ** 2 / 24.0) * xi * (np.sum(self.phis ** 2, axis=1) ** 2)
        V = V_cl + V_fd
        c = self.A_pinv @ V
        res = float(np.linalg.norm(self.A_bas @ c - V) / (np.linalg.norm(V) + 1e-30))
        _check(res < 1e-12)
        return c, res


# ---------------------------------------------------------------------------
# 3. Exact 14-Scalar (6-Coupling) G_3221 Algebra & Exact Copositivity
# ---------------------------------------------------------------------------
def build_14_algebra():
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    T2 = [0.5 * s1, 0.5 * s2, 0.5 * s3]
    Ms = []
    for a in range(2):
        for b in range(2):
            for im in (False, True):
                M = np.zeros((2, 2), dtype=np.complex128)
                M[a, b] = (1j if im else 1.0) / math.sqrt(2.0)
                Ms.append(M)
    Ms = np.array(Ms)
    sr_mats = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0]), np.array([[0.0, 1.0], [1.0, 0.0]]) / math.sqrt(2.0)]
    Ds = np.array([((1j if im else 1.0) / math.sqrt(2.0)) * Sr.astype(np.complex128) for Sr in sr_mats for im in (False, True)])

    def extract_gen(fn):
        R = np.zeros((14, 14), dtype=np.float64)
        for j in range(14):
            e = np.zeros(14); e[j] = 1.0
            B = np.tensordot(e[:8], Ms, axes=([0], [0]))
            D = np.tensordot(e[8:], Ds, axes=([0], [0]))
            dB, dD = fn(B, D)
            for i in range(8): R[i, j] = 2.0 * float(np.real(np.sum(Ms[i].conj() * dB)))
            for i in range(6): R[8 + i, j] = 2.0 * float(np.real(np.sum(Ds[i].conj() * dD)))
        _check(np.max(np.abs(R + R.T)) < 1e-13)
        return R
    GL = [extract_gen(lambda B, D, T=T: (1j * (T @ B), np.zeros_like(D))) for T in T2]
    GR = [extract_gen(lambda B, D, T=T: (-1j * (B @ T), -1j * (T.T @ D + D @ T))) for T in T2]
    qBL = math.sqrt(1.5)
    GBL = [extract_gen(lambda B, D: (np.zeros_like(B), 1j * qBL * D))]

    def invs6(p):
        B = np.tensordot(p[:8], Ms, axes=([0], [0]))
        D = np.tensordot(p[8:], Ds, axes=([0], [0]))
        M = B.conj().T @ B
        DD = D.conj().T @ D
        tB = float(np.real(np.trace(M)))
        tD = float(np.real(np.trace(DD)))
        return np.array([
            tB * tB, float(np.real(np.trace(M @ M))),
            tD * tD, float(np.real(np.trace(DD @ DD))),
            tB * tD, float(np.real(np.trace(M @ DD))),
        ], dtype=np.float64)

    rng = np.random.default_rng(1514)
    pts = rng.normal(size=(24, 14))
    v0 = invs6(pts[0])
    max_g_err = 0.0
    for R in GL + GR + GBL:
        v1 = invs6(expm(0.21 * R) @ pts[0])
        max_g_err = max(max_g_err, float(np.max(np.abs(v1 - v0)) / (np.max(np.abs(v0)) + 1e-12)))
    _check(max_g_err < 1e-13)

    def exact_hess_14(p):
        h1, h2 = 0.2, 0.1
        def H_raw(h):
            H = np.zeros((6, 14, 14))
            vc = invs6(p)
            for i in range(14):
                pp = p.copy(); pp[i] += h; pm = p.copy(); pm[i] -= h
                H[:, i, i] = (invs6(pp) - 2.0 * vc + invs6(pm)) / (h * h)
                for j in range(i + 1, 14):
                    p1 = p.copy(); p1[i] += h; p1[j] += h
                    p2 = p.copy(); p2[i] += h; p2[j] -= h
                    p3 = p.copy(); p3[i] -= h; p3[j] += h
                    p4 = p.copy(); p4[i] -= h; p4[j] -= h
                    val = (invs6(p1) - invs6(p2) - invs6(p3) + invs6(p4)) / (4.0 * h * h)
                    H[:, i, j] = H[:, j, i] = val
            return H
        return (4.0 * H_raw(h2) - H_raw(h1)) / 3.0

    A_f = np.array([invs6(p) for p in pts])
    A_pinv = np.linalg.pinv(A_f)
    Hs = np.array([exact_hess_14(p) for p in pts]).reshape(len(pts), 6, -1)
    T = 0.5 * np.einsum("nia,nja->nij", Hs, Hs)
    S = np.einsum("kn,nij->kij", A_pinv, T)
    T_rec = np.einsum("nk,kij->nij", A_f, S)
    norms = np.linalg.norm(T, axis=0); nz = norms > 1e-8
    s_err = float(np.max(np.linalg.norm(T - T_rec, axis=0)[nz] / norms[nz]))
    s16_err = float(np.max(np.abs(16.0 * S - np.round(16.0 * S))))

    def gbox(gL, gR, gBL):
        out = np.zeros(len(pts))
        for n, p in enumerate(pts):
            Vm = np.array([gL * (R @ p) for R in GL] + [gR * (R @ p) for R in GR] + [gBL * (R @ p) for R in GBL])
            MG2 = Vm @ Vm.T
            out[n] = 1.5 * float(np.sum(MG2 * MG2))
        return out
    g_raw = np.column_stack([
        gbox(1, 0, 0), gbox(0, 1, 0), gbox(0, 0, 1),
        gbox(1, 1, 0) - gbox(1, 0, 0) - gbox(0, 1, 0),
        gbox(1, 0, 1) - gbox(1, 0, 0) - gbox(0, 0, 1),
        gbox(0, 1, 1) - gbox(0, 1, 0) - gbox(0, 0, 1),
    ])
    G = A_pinv @ g_raw
    gn = np.linalg.norm(g_raw, axis=0); nzg = gn > 1e-8
    g_err = float(np.max(np.linalg.norm(g_raw - A_f @ G, axis=0)[nzg] / gn[nzg]))
    g8_err = float(np.max(np.abs(8.0 * G - np.round(8.0 * G))))
    _check(s_err < 1e-11 and g_err < 1e-12 and s16_err < 1e-8 and g8_err < 1e-10)

    def exact_minV_14_frac(c) -> Fraction:
        """Exact analytical global minimum of V_14 on S^13 as an exact fractions.Fraction via 15-face KKT simplex QP.
        By von Neumann's trace inequality for 2x2 PSD matrices B^dag B (eigs b1,b2) and
        Delta^dag Delta (eigs d1,d2), min_{S^13} V_14 == min_{x>=0, sum x = 1/2} x^T Q(c) x.
        Every KKT null vector (v, delta) has v != 0, 1^T v = 0, Q_S v = delta 1 => v^T Q_S v = 0,
        so moving along x + t v hits a strictly lower-dimensional face at the exact same objective
        value (and stays KKT on that subface). Solving all 15 faces in exact fractions.Fraction
        arithmetic eliminates binary64 rank-cutoff false positives on near-singular indefinite Q."""
        cF = [Fraction.from_float(float(z)) for z in c]
        c0, c1, c2, c3, c4, c5 = cF
        HALF = Fraction(1, 2)
        QUARTER = Fraction(1, 4)
        ZERO = Fraction(0)
        ONE = Fraction(1)
        Q = [
            [c0 + c1, c0, HALF * (c4 + c5), HALF * c4],
            [c0, c0 + c1, HALF * c4, HALF * (c4 + c5)],
            [HALF * (c4 + c5), HALF * c4, c2 + c3, c2],
            [HALF * c4, HALF * (c4 + c5), c2, c2 + c3],
        ]

        def _solve_exact_full_rank(M, rhs):
            n = len(rhs)
            A = [row[:] + [rhs[i]] for i, row in enumerate(M)]
            for col in range(n):
                piv = None
                for r in range(col, n):
                    if A[r][col] != ZERO:
                        piv = r
                        break
                if piv is None:
                    return None
                if piv != col:
                    A[col], A[piv] = A[piv], A[col]
                pv = A[col][col]
                A[col] = [val / pv for val in A[col]]
                for r in range(n):
                    if r != col and A[r][col] != ZERO:
                        fac = A[r][col]
                        A[r] = [A[r][j] - fac * A[col][j] for j in range(n + 1)]
            return [A[i][n] for i in range(n)]

        best_frac = None
        for k in range(1, 5):
            combs = ((0,), (1,), (2,), (3,)) if k == 1 else (
                ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)) if k == 2 else (
                    ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)) if k == 3 else ((0, 1, 2, 3),)
                )
            )
            for idx in combs:
                if k == 1:
                    val = QUARTER * Q[idx[0]][idx[0]]
                    if best_frac is None or val < best_frac:
                        best_frac = val
                    continue
                M = []
                for i in idx:
                    M.append([Q[i][j] for j in idx] + [-ONE])
                M.append([ONE] * k + [ZERO])
                rhs = [ZERO] * k + [HALF]
                sol = _solve_exact_full_rank(M, rhs)
                if sol is None:
                    continue
                xs = sol[:k]
                if all(xj >= ZERO for xj in xs):
                    val = ZERO
                    for a_i, i in enumerate(idx):
                        for b_i, j in enumerate(idx):
                            val += xs[a_i] * Q[i][j] * xs[b_i]
                    if best_frac is None or val < best_frac:
                        best_frac = val

        _check(best_frac is not None)
        return best_frac

    def exact_minV_14(c) -> float:
        best_frac = exact_minV_14_frac(c)
        out_val = float(best_frac)
        # Strict outward (downward) rounding to IEEE-754 float64 so certified lower bound is never overestimated
        if Fraction.from_float(out_val) > best_frac:
            out_val = math.nextafter(out_val, -math.inf)
        return out_val

    # Built-in counterexample regression tests:
    # (1) Discrete-grid trap (exact minimum = -2.5e-5)
    c_cex_test = np.array([0.0, 18.0, 26.0, -16.0, -12.0, -12.0]) - 1e-4 * np.array([1.0, 0.0, 1.0, 0.0, 2.0, 0.0])
    _check(abs(exact_minV_14(c_cex_test) - (-2.5e-5)) < 1e-12)
    # (2) Near-singular binary64 rank-cutoff trap (e = 2^-44; feasible q = (3,3,1,1)/16 gives -6.661e-16 < 0)
    eps_cex = 2.0 ** (-44)
    c_cex_near_sing = np.array([eps_cex - 1.0, 2.0, 9.0 * eps_cex - 1.0, 2.0, -6.25 * eps_cex, 0.0])
    v_cex_ns = exact_minV_14(c_cex_near_sing)
    _check(v_cex_ns < 0.0 and v_cex_ns <= -6.66e-16, f"Near-singular counterexample failed: {v_cex_ns}")
    # (3) Subnormal positive rational remains strictly positive under exact_minV_14_frac (> 0)
    _check(exact_minV_14_frac(np.array([2.0 ** (-1074), 0.0, 2.0 ** (-1074), 0.0, 2.0 ** (-1073), 0.0])) > 0)

    return dict(
        invs6=invs6, S=S, G=G, pts=pts, A_f=A_f, A_pinv=A_pinv,
        exact_minV_14=exact_minV_14, exact_minV_14_frac=exact_minV_14_frac,
        degs=np.array([(4, 0), (4, 0), (0, 4), (0, 4), (2, 2), (2, 2)], dtype=np.float64),
        gauge_inv_err=max_g_err, S_closure=s_err, S16_err=s16_err, G_closure=g_err, G8_err=g8_err,
        GR=GR,
    )


def minV_188_multistart(alg188: Exact188Algebra, c43: np.ndarray, seed: int = 1599) -> tuple[float, float, bool]:
    """Multi-start analytical-gradient L-BFGS-B empirical upper bound on min_{S^187} V_188.
    Uses exact reverse-mode analytical gradient from eval_val_and_grad (cross-checked against (1/3) H(u) u)."""
    H48, kept43 = alg188.hess_eng, alg188.kept_idx
    rng = np.random.default_rng(seed)
    cands = []
    v_r4 = np.zeros(188)
    for sc_i in (0, 4, 7, 9):
        for sr_i in (0, 1):
            v_r4[128 + (sc_i * 3 + sr_i) * 2] = 1.0
    cands.append(v_r4 / np.linalg.norm(v_r4))
    for ic in range(0, 188, 2):
        e = np.zeros(188); e[ic] = 1.0; cands.append(e)
    R = rng.normal(size=(1000, 188))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    all_v = np.vstack([np.array(cands), R])
    vals = np.array([float(np.dot(c43, H48.eval_values_48(v)[kept43])) for v in all_v])
    order = np.argsort(vals)
    min_sampled = float(vals[order[0]])
    best_val = min_sampled

    c48_full = np.zeros(48, dtype=np.float64)
    c48_full[kept43] = c43

    def obj_and_grad(x):
        nrm = float(np.linalg.norm(x))
        if nrm < 1e-12:
            return 1e9, np.zeros_like(x)
        u = x / nrm
        val, g_u = H48.eval_val_and_grad(u, c48_full)
        g_x = (g_u - 4.0 * val * u) / nrm
        return val, g_x

    # Distinct starts: 7 lowest candidates + rank-4 structured vector (deduplicated)
    starts = []
    seen = set()
    for idx in list(order[:7]) + [0]:
        ii = int(idx)
        if ii not in seen:
            seen.add(ii)
            starts.append(all_v[ii])

    all_ok = True
    for x0 in starts:
        res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-7})
        if not res.success:
            all_ok = False
        if float(res.fun) < best_val:
            best_val = float(res.fun)
    return best_val, min_sampled, all_ok


class TwoStageContext:
    """Shared exact 188-scalar (43-coupling) -> 14-scalar (6-coupling) evaluator used by Scripts 2 & 4."""

    def __init__(self):
        self.alg188 = Exact188Algebra()
        self.alg14 = build_14_algebra()
        Z3 = np.zeros((3, 3), dtype=np.complex128)
        I1 = np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
        self.Z3, self.I1 = Z3, I1
        Y188_p = build_188_yukawas(I1, Z3, Z3, Z3, Z3)
        Y188_s = build_188_yukawas(Z3, Z3, I1, Z3, Z3)
        Y188_f = build_188_yukawas(Z3, Z3, Z3, Z3, I1)
        act4 = [i for i in range(48)
                if np.max(np.abs(Y188_p[:, i, :])) + np.max(np.abs(Y188_s[:, i, :])) + np.max(np.abs(Y188_f[:, i, :])) > 1e-12]
        Y188_pa = Y188_p[:, act4, :][:, :, act4]
        Y188_sa = Y188_s[:, act4, :][:, :, act4]
        Y188_fa = Y188_f[:, act4, :][:, :, act4]
        Mp43 = np.tensordot(self.alg188.phis, Y188_pa, axes=([1], [0]))
        Ms43 = np.tensordot(self.alg188.phis, Y188_sa, axes=([1], [0]))
        Mf43 = np.tensordot(self.alg188.phis, Y188_fa, axes=([1], [0]))

        self.idx_phi = list(range(0, 8))
        self.idx_sig1 = list(range(8 + 14 * 8, 8 + 15 * 8))
        self.idx_del1 = list(range(128 + 9 * 6, 128 + 10 * 6))
        q_mask = np.zeros((48, 48))
        for r in list(range(0, 18)) + list(range(24, 42)):
            for c in list(range(0, 18)) + list(range(24, 42)):
                q_mask[r, c] = 1.0
        l_mask = 1.0 - q_mask
        Y14q = np.zeros((14, len(act4), len(act4)), complex); Y14q[:8] = (Y188_p[self.idx_phi] * q_mask)[:, act4, :][:, :, act4]
        Y14l = np.zeros((14, len(act4), len(act4)), complex); Y14l[:8] = (Y188_p[self.idx_phi] * l_mask)[:, act4, :][:, :, act4]
        Y14f = np.zeros((14, len(act4), len(act4)), complex); Y14f[8:] = Y188_f[self.idx_del1][:, act4, :][:, :, act4]
        M14q = np.tensordot(self.alg14["pts"], Y14q, axes=([1], [0]))
        M14l = np.tensordot(self.alg14["pts"], Y14l, axes=([1], [0]))
        M14f = np.tensordot(self.alg14["pts"], Y14f, axes=([1], [0]))

        # 1. Verify T^15 quark/lepton ratio = -3
        q_el = np.argwhere(np.abs(Y188_p[self.idx_phi[0]] * q_mask) > 1e-10)[0]
        l_el = np.argwhere(np.abs(Y188_p[self.idx_phi[0]] * l_mask) > 1e-10)[0]
        rq = float(np.real(Y188_s[self.idx_sig1[0]][tuple(q_el)] / Y188_p[self.idx_phi[0]][tuple(q_el)]))
        rl = float(np.real(Y188_s[self.idx_sig1[0]][tuple(l_el)] / Y188_p[self.idx_phi[0]][tuple(l_el)]))
        _check(abs(rq - 1.0 / math.sqrt(12.0)) < 1e-13 and abs(rl + math.sqrt(3.0) / 2.0) < 1e-13)

        # 2. Verify exact invariant mass ratio M_R3 / M_WR == f_R / g_R from GR & Y14f at real triplet VEV e_8
        p_vev = np.zeros(14); p_vev[8] = 1.0
        Vm_R = np.array([R @ p_vev for R in self.alg14["GR"]])
        m_wr_unit = math.sqrt(float(np.min(np.linalg.eigvalsh(Vm_R @ Vm_R.T)[np.linalg.eigvalsh(Vm_R @ Vm_R.T) > 1e-10])))
        # Mass matrix M_Maj = Y14f[8] * v_Delta has nonzero singular value 1/sqrt(2) * f_R * v_Delta:
        sv_f = np.linalg.svd(Y14f[8], compute_uv=False)
        m_r3_unit = float(np.max(sv_f))
        self.mr3_over_mwr_unit_err = abs(m_r3_unit / m_wr_unit - 1.0)
        _check(self.mr3_over_mwr_unit_err < 1e-13, f"M_R3/M_WR ratio mismatch: {m_r3_unit}/{m_wr_unit}")

        # 3. Derive BOTH G_3221 (14-sc) AND G_422 (188-sc) 1-loop Yukawa cubic matrices directly from tensors!
        nq = float(np.real(np.sum(Y14q[0].conj() * Y14q[0])))
        nl = float(np.real(np.sum(Y14l[0].conj() * Y14l[0])))
        nf = float(np.real(np.sum(Y14f[8].conj() * Y14f[8])))
        def beta_y14_direct(yq, yl, fr):
            Y = yq * Y14q + yl * Y14l + fr * Y14f
            G_ab = np.real(np.einsum("aij,bij->ab", Y.conj(), Y))
            LF = np.einsum("bij,bkj->ik", Y, Y.conj())
            def bm(a):
                Ya = Y[a]
                return (2.0 * np.einsum("bij,jk,bkl->il", Y, Ya.conj(), Y, optimize=True)
                        + 0.5 * (LF @ Ya + Ya @ LF.T) + np.tensordot(G_ab[a], Y, ([0], [0])))
            b0, b8 = bm(0), bm(8)
            return np.array([
                float(np.real(np.sum(Y14q[0].conj() * b0))) / nq,
                float(np.real(np.sum(Y14l[0].conj() * b0))) / nl,
                float(np.real(np.sum(Y14f[8].conj() * b8))) / nf,
            ])

        np188 = float(np.real(np.sum(Y188_pa[0].conj() * Y188_pa[0])))
        ns188 = float(np.real(np.sum(Y188_sa[8].conj() * Y188_sa[8])))
        nf188 = float(np.real(np.sum(Y188_fa[128].conj() * Y188_fa[128])))
        def beta_y188_direct(y1, s1, fr):
            Y = y1 * Y188_pa + s1 * Y188_sa + fr * Y188_fa
            G_ab = np.real(np.einsum("aij,bij->ab", Y.conj(), Y))
            LF = np.einsum("bij,bkj->ik", Y, Y.conj())
            def bm(a):
                Ya = Y[a]
                return (2.0 * np.einsum("bij,jk,bkl->il", Y, Ya.conj(), Y, optimize=True)
                        + 0.5 * (LF @ Ya + Ya @ LF.T) + np.tensordot(G_ab[a], Y, ([0], [0])))
            b0, b8, b128 = bm(0), bm(8), bm(128)
            return np.array([
                float(np.real(np.sum(Y188_pa[0].conj() * b0))) / np188,
                float(np.real(np.sum(Y188_sa[8].conj() * b8))) / ns188,
                float(np.real(np.sum(Y188_fa[128].conj() * b128))) / nf188,
            ])

        ys3 = np.array([[1.0, 0.3, 0.7], [0.4, 1.1, 0.2], [0.6, 0.5, 1.3], [1.2, 0.9, 0.4]])
        A3 = np.array([[y[0] ** 2, y[1] ** 2, y[2] ** 2] for y in ys3])
        C_Y14 = np.linalg.lstsq(A3, np.array([beta_y14_direct(*y) / y for y in ys3]), rcond=None)[0].T
        C_Y188 = np.linalg.lstsq(A3, np.array([beta_y188_direct(*y) / y for y in ys3]), rcond=None)[0].T
        self.C_Y14_exact = np.array([[5.0, 1.0, 0.0], [3.0, 3.0, 0.75], [0.0, 2.0, 2.0]])
        self.C_Y188_exact = np.array([[6.0, 7.5, 1.875], [2.0, 8.5, 1.875], [2.0, 7.5, 4.25]])
        self.y14_mat_err = float(np.max(np.abs(C_Y14 - self.C_Y14_exact)))
        self.y188_mat_err = float(np.max(np.abs(C_Y188 - self.C_Y188_exact)))
        _check(self.y14_mat_err < 1e-12 and self.y188_mat_err < 1e-12)

        # 4. Exact degree-4 fermion-box polynomial tensors
        self.MONS = [(a, b, c) for a in range(5) for b in range(5 - a) for c in [4 - a - b]]
        rng_m = np.random.default_rng(1599)
        ys_sam = rng_m.normal(size=(25, 3))
        V_mon = np.array([[y[0] ** a * y[1] ** b * y[2] ** c for a, b, c in self.MONS] for y in ys_sam])
        F43_sam = np.zeros((25, 43))
        F14_sam = np.zeros((25, 6))
        for i, (y1, s1, fr) in enumerate(ys_sam):
            M = y1 * Mp43 + s1 * Ms43 + fr * Mf43; A = np.einsum("nji,njk->nik", M.conj(), M)
            F43_sam[i] = self.alg188.A_pinv @ (-np.real(np.einsum("nij,nji->n", A, A)))
            M14 = y1 * M14q + s1 * M14l + fr * M14f; A14 = np.einsum("nji,njk->nik", M14.conj(), M14)
            F14_sam[i] = self.alg14["A_pinv"] @ (-np.real(np.einsum("nij,nji->n", A14, A14)))
        self.C_F43_mon = np.linalg.lstsq(V_mon, F43_sam, rcond=None)[0].T
        self.C_F14_mon = np.linalg.lstsq(V_mon, F14_sam, rcond=None)[0].T
        self.f43_poly_err = float(np.max(np.abs(V_mon @ self.C_F43_mon.T - F43_sam)))
        self.f14_poly_err = float(np.max(np.abs(V_mon @ self.C_F14_mon.T - F14_sam)))
        _check(self.f43_poly_err < 1e-11 and self.f14_poly_err < 1e-11)

        self.nP43 = self.alg188.degs[:, 0].astype(float)
        self.nS43 = self.alg188.degs[:, 1].astype(float)
        self.nD43 = self.alg188.degs[:, 2].astype(float)
        self.nB14, self.nD14 = self.alg14["degs"][:, 0], self.alg14["degs"][:, 1]

        # 5. Verify reverse-mode eval_val_and_grad against BOTH (1/3) H(u)u AND central FD (< 1e-8)
        rng_g = np.random.default_rng(1577)
        c_test = rng_g.normal(size=43)
        c48_test = np.zeros(48, dtype=np.float64); c48_test[self.alg188.kept_idx] = c_test
        x_test = rng_g.normal(size=188); x_test /= np.linalg.norm(x_test)
        d_test = rng_g.normal(size=188); d_test /= np.linalg.norm(d_test)
        H48, kept43 = self.alg188.hess_eng, self.alg188.kept_idx
        val0, g_u_adj = H48.eval_val_and_grad(x_test, c48_test)
        H_tot = np.tensordot(c_test, H48.eval_hessians_48(x_test)[kept43], axes=([0], [0]))
        g_u_hess = (1.0 / 3.0) * (H_tot @ x_test)
        _check(float(np.max(np.abs(g_u_adj - g_u_hess))) < 1e-12)
        g_an = g_u_adj - 4.0 * val0 * x_test
        eps_g = 1e-6
        xp = (x_test + eps_g * d_test); xp /= np.linalg.norm(xp)
        xm = (x_test - eps_g * d_test); xm /= np.linalg.norm(xm)
        fd_g = (float(np.dot(c_test, H48.eval_values_48(xp)[kept43])) - float(np.dot(c_test, H48.eval_values_48(xm)[kept43]))) / (2.0 * eps_g)
        self.minv188_grad_fd_err = abs(fd_g - float(np.dot(g_an, d_test))) / (abs(fd_g) + 1e-30)
        _check(self.minv188_grad_fd_err < 1e-8)

    def mon4(self, x, y, z):
        return np.array([x ** a * y ** b * z ** c for a, b, c in self.MONS])

    def evaluate_benchmark(
        self,
        label: str,
        lgMI: float,
        al: float,
        tb: float,
        R_Z: float,
        fR_I: float,
        xi_bracket=(0.05, 1.60),
        m_t: float = M_T_CEN,
        alpha_s: float = ALPHA_S_CEN,
        m_h: float = M_H_CEN,
        n_slices_188: int = 7,
        n_slices_14: int = 30,
        assert_all_green: bool = True,
    ) -> dict:
        u = solve_two_stage_unification(lgMI, m_t=m_t, alpha_s=alpha_s, m_h=m_h)
        _check(u is not None, f"Unification failed for {label}")
        tI, tC, tX, gX = u["tI"], u["tC"], u["tX"], u["gX"]
        sol_g4 = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_422_188 + K2 * (g ** 3) * (B2_422_188 @ (g * g)),
                           [tX, tC], [gX, gX, gX], dense_output=True, rtol=1e-12)
        _check(sol_g4.success and abs(sol_g4.t[-1] - tC) < 1e-6)
        g4C, gLC, gRC = [float(x) for x in sol_g4.sol(tC)]
        sol_g3 = solve_ivp(lambda _t, g: K1 * (g ** 3) * B1_3221_14 + K2 * (g ** 3) * (B2_3221_14 @ (g * g)),
                           [tC, tI], [g4C, gLC, gRC, g4C], dense_output=True, rtol=1e-12)
        _check(sol_g3.success and abs(sol_g3.t[-1] - tI) < 1e-6)
        ca, sa = math.cos(math.radians(al)), math.sin(math.radians(al))
        A188_on_14 = np.zeros((len(self.alg14["pts"]), 43))
        for n, p14 in enumerate(self.alg14["pts"]):
            p188 = np.zeros(188)
            p188[self.idx_phi] = ca * p14[:8]
            p188[self.idx_sig1] = sa * p14[:8]
            p188[self.idx_del1] = p14[8:]
            A188_on_14[n] = self.alg188.hess_eng.eval_values_48(p188)[self.alg188.kept_idx]
        M_43_to_14 = self.alg14["A_pinv"] @ A188_on_14
        proj_res = float(np.max(np.abs(self.alg14["A_f"] @ M_43_to_14 - A188_on_14)) / (np.max(np.abs(A188_on_14)) + 1e-30))
        _check(proj_res < 1e-12)

        sb = tb / math.sqrt(1.0 + tb ** 2)
        cb = 1.0 / math.sqrt(1.0 + tb ** 2)
        yqI = u["ytI"] / sb
        ylI = 0.008 * yqI
        # Exact G_3221 fermion gauge Casimir weights 3*(C2(f_L) + C2(f_R)):
        #   q_L=(3,2,1,1/3), q_R=(3,1,2,1/3): C2_3=4/3, C2_L/R=3/4, C2_BL=(3/2)*(1/6)^2=1/24 -> 3*(2/24)=1/4
        #   l_L=(1,2,1,-1),  l_R=(1,1,2,-1):  C2_3=0,   C2_L/R=3/4, C2_BL=(3/2)*(1/2)^2=3/8  -> 3*(6/8)=9/4
        #   f_R couples l_R l_R Delta_R:      C2_R=3/4 each -> 3*(3/2)=9/2, C2_BL=3/8 each   -> 3*(6/8)=9/4
        c_g_q = (3.0 * (4.0 / 3.0 + 4.0 / 3.0), 3.0 * 0.75, 3.0 * 0.75, 3.0 * (1.0 / 24.0 + 1.0 / 24.0))
        c_g_l = (0.0, 3.0 * 0.75, 3.0 * 0.75, 3.0 * (3.0 / 8.0 + 3.0 / 8.0))
        c_g_f = (0.0, 0.0, 3.0 * (0.75 + 0.75), 3.0 * (3.0 / 8.0 + 3.0 / 8.0))
        _check(c_g_q == (8.0, 2.25, 2.25, 0.25) and c_g_l == (0.0, 2.25, 2.25, 2.25) and c_g_f == (0.0, 0.0, 4.5, 2.25))
        def ry3(t, y):
            g3, gL, gR, gBL = sol_g3.sol(t)
            dy = (self.C_Y14_exact @ (y * y)) * y
            dy[0] -= (c_g_q[0] * g3 ** 2 + c_g_q[1] * gL ** 2 + c_g_q[2] * gR ** 2 + c_g_q[3] * gBL ** 2) * y[0]
            dy[1] -= (c_g_l[1] * gL ** 2 + c_g_l[2] * gR ** 2 + c_g_l[3] * gBL ** 2) * y[1]
            dy[2] -= (c_g_f[2] * gR ** 2 + c_g_f[3] * gBL ** 2) * y[2]
            return K1 * dy
        sy3 = solve_ivp(ry3, [tI, tC], [yqI, ylI, fR_I], dense_output=True, rtol=1e-12)
        _check(sy3.success and abs(sy3.t[-1] - tC) < 1e-6)
        yqC, ylC, frC = [float(x) for x in sy3.sol(tC)]
        Y1C = 0.25 * (3.0 * yqC + ylC) / ca
        S1C = (0.5 * math.sqrt(3.0)) * (yqC - ylC) / sa
        def ry4(t, y):
            g4, gL, gR = sol_g4.sol(t)
            dy = (self.C_Y188_exact @ (y * y)) * y
            gY = 11.25 * g4 ** 2 + 2.25 * gL ** 2 + 2.25 * gR ** 2
            gF = 11.25 * g4 ** 2 + 4.5 * gR ** 2
            dy[0] -= gY * y[0]
            dy[1] -= gY * y[1]
            dy[2] -= gF * y[2]
            return K1 * dy
        sy4 = solve_ivp(ry4, [tC, tX], [Y1C, S1C, frC], dense_output=True, rtol=1e-12)
        _check(sy4.success and abs(sy4.t[-1] - tX) < 1e-6)
        Y1X, S1X, fRX = [float(v) for v in sy4.y[:, -1]]
        c43_cl, _ = self.alg188.build_spectral_ic(Y1X * self.I1, self.Z3, S1X * self.I1, self.Z3, fRX * self.I1, gX, xi=0.0, R_Z=R_Z)
        c43_tot, _ = self.alg188.build_spectral_ic(Y1X * self.I1, self.Z3, S1X * self.I1, self.Z3, fRX * self.I1, gX, xi=1.0, R_Z=R_Z)
        c43_fd = c43_tot - c43_cl

        def run_xi(xi: float):
            c43_0 = c43_cl + xi * c43_fd
            def rc43(t, c):
                g4, gL, gR = sol_g4.sol(t); y1, s1, fr = sy4.sol(t)
                gv = np.array([g4 ** 4, gL ** 4, gR ** 4, g4 ** 2 * gL ** 2, g4 ** 2 * gR ** 2, gL ** 2 * gR ** 2])
                return K1 * (
                    np.einsum("kij,i,j->k", self.alg188.S, c, c) + self.alg188.G @ gv
                    + (self.nP43 * (4.0 * y1 ** 2 - 2.25 * (gL ** 2 + gR ** 2))
                       + self.nS43 * (s1 ** 2 - 12.0 * g4 ** 2 - 2.25 * (gL ** 2 + gR ** 2))
                       + self.nD43 * (0.5 * fr ** 2 - 13.5 * g4 ** 2 - 6.0 * gR ** 2)) * c
                    + self.C_F43_mon @ self.mon4(y1, s1, fr)
                )
            sc43 = solve_ivp(rc43, [tX, tC], c43_0, method="Radau", dense_output=True, rtol=1e-10, atol=1e-12)
            _check(sc43.success and abs(sc43.t[-1] - tC) < 1e-6)
            c14_C = M_43_to_14 @ sc43.y[:, -1]
            def rc14(t, c):
                g3, gL, gR, gBL = sol_g3.sol(t); yq, yl, fr = sy3.sol(t)
                gv = np.array([gL ** 4, gR ** 4, gBL ** 4, gL ** 2 * gR ** 2, gL ** 2 * gBL ** 2, gR ** 2 * gBL ** 2])
                return K1 * (
                    np.einsum("kij,i,j->k", self.alg14["S"], c, c) + self.alg14["G"] @ gv
                    + (self.nB14 * (3.0 * yq ** 2 + yl ** 2 - 2.25 * (gL ** 2 + gR ** 2))
                       + self.nD14 * (0.5 * fr ** 2 - 6.0 * gR ** 2 - 4.5 * gBL ** 2)) * c
                    + self.C_F14_mon @ self.mon4(yq, yl, fr)
                )
            sc14 = solve_ivp(rc14, [tC, tI], c14_C, method="Radau", dense_output=True, rtol=1e-10, atol=1e-12)
            _check(sc14.success and abs(sc14.t[-1] - tI) < 1e-6)
            cI = sc14.y[:, -1]
            eh = np.zeros(14); eh[0] = sb; eh[6] = cb
            es = np.zeros(14); es[8] = 1.0
            lH = 4.0 * float(np.dot(cI, self.alg14["invs6"](eh)))
            lS = 4.0 * float(np.dot(cI, self.alg14["invs6"](es)))
            lP = 4.0 * float(np.dot(cI, self.alg14["invs6"](eh + es))) - lH - lS
            _check(lS > 0.0)
            lSM = lH - (lP ** 2) / (4.0 * lS)
            return sc43, sc14, lH, lP, lS, lSM

        xi_star = float(brentq(lambda x: run_xi(x)[5] - u["lamI"], xi_bracket[0], xi_bracket[1], xtol=1e-9))
        sc43, sc14, lH, lP, lS, lSM = run_xi(xi_star)
        m14_frac = min(self.alg14["exact_minV_14_frac"](sc14.sol(ts)) for ts in np.linspace(tC, tI, n_slices_14))
        m14 = float(m14_frac)
        if Fraction.from_float(m14) > m14_frac:
            m14 = math.nextafter(m14, -math.inf)
        m14_pos_exact = bool(m14_frac > 0)
        rng14 = np.random.default_rng(1544)
        R14 = rng14.normal(size=(2000, 14)); R14 /= np.linalg.norm(R14, axis=1, keepdims=True)
        m14_mc_I = min(float(np.dot(sc14.y[:, -1], self.alg14["invs6"](v))) for v in R14)
        _check(self.alg14["exact_minV_14"](sc14.y[:, -1]) <= m14_mc_I + 1e-12)

        st_list = [minV_188_multistart(self.alg188, sc43.sol(ts), seed=1600 + k)
                   for k, ts in enumerate(np.linspace(tX, tC, n_slices_188))]
        m188_opt = min(x[0] for x in st_list)
        m188_sampled = min(x[1] for x in st_list)
        m188_all_conv = all(x[2] for x in st_list)

        # Exact VEV-independent Majorana mass M_R3 = (f_R / g_R) * M_WR (with M_I = M_WR, verified to 1e-13!)
        mR3 = fR_I * (u["MI"] / u["gR_I"])
        m_nuD3 = ylI * sb * V_EW / math.sqrt(2.0)
        ss_ratio = ((m_nuD3 ** 2) / M_NU3_NUFIT6) / mR3

        cos2b = abs(sb ** 2 - cb ** 2)
        yq_nonpq = u["ytI"] * sb / cos2b if cos2b > 1e-9 else float("inf")
        ytilde_nonpq = u["ytI"] * cb / cos2b if cos2b > 1e-9 else float("inf")

        all_green = bool(
            m188_opt > 0.0 and m188_all_conv and m14_pos_exact and u["min_lam_sm"] > 0.0
            and abs(lSM - u["lamI"]) < 1e-6 and 0.0 < xi_star < 11.0 / 6.0
            and lP > 0.0 and u["tau_p"] > 2.4e34 and ss_ratio <= 1.0
        )
        if assert_all_green:
            _check(all_green, (f"{label} failed 6/6: m188={m188_opt:.5f} conv={m188_all_conv} m14={m14:.5f} "
                               f"min_lSM={u['min_lam_sm']:.5f} xi={xi_star:.4f} lP={lP:.4f} ss={ss_ratio:.3f}"))

        rec = {
            "label": label,
            "inputs": {"log10_MI": lgMI, "alpha_deg": al, "tan_beta": tb, "R_Z": R_Z, "fR_MI": fR_I,
                       "m_t_GeV": m_t, "alpha_s_MZ": alpha_s, "M_h_GeV": m_h},
            "scales": {"MI_GeV": _num(u["MI"]), "MC_GeV": _num(u["MC"]), "MX_GeV": _num(u["MX"]), "gX": _num(u["gX"]), "gR_I": _num(u["gR_I"])},
            "yukawas_MX": {"Y1_MX": _num(Y1X), "S1_MX": _num(S1X), "fR_MX": _num(fRX)},
            "nonpq_1bi_reference_MI": {"yq_nonpq": _num(yq_nonpq), "ytilde_q_nonpq": _num(ytilde_nonpq)},
            "Xi_star": _num(xi_star),
            "Xi_star_raw": xi_star,
            "M_h_GeV": m_h,
            "quartics_MI": {"lam_H": _num(lH), "lam_p": _num(lP), "lam_s": _num(lS), "lam_SM": _num(lSM), "lam_SM_target": _num(u["lamI"])},
            "stability_checks": {
                "minV_188_multistart_analytic_grad": _num(m188_opt),
                "minV_188_multistart_all_converged": m188_all_conv,
                "minV_188_sampled_1000": _num(m188_sampled),
                "v188_min_found_positive": bool(m188_opt > 0.0 and m188_all_conv),
                "minV_14_exact_kkt": _num_down(m14),
                "minV_14_exact_positive": m14_pos_exact,
                "min_lam_SM_mt_to_MI": _num(u["min_lam_sm"]),
                "all_three_regimes_no_neg_found": bool(m188_opt > 0.0 and m188_all_conv and m14_pos_exact and u["min_lam_sm"] > 0.0),
            },
            "pheno_gates": {
                "tau_p_yr": _num(u["tau_p"]),
                "tau_p_over_SK": _num(u["tau_p"] / 2.4e34),
                "M_R3_GeV": _num(mR3),
                "seesaw_ratio_NuFIT6": _num(ss_ratio),
                "all_6_of_6_gates_green": all_green,
            },
            "proj_43_to_14_rel_err": _num(proj_res),
            "_raw": {"xi_star": xi_star, "m188": m188_opt, "m14": m14, "lP": lP},
        }
        print(f"  [{label}] Xi*={xi_star:.4f} | Y_X=({Y1X:.2f},{S1X:.2f},{fRX:.2f}) | "
              f"m188={m188_opt:+.5f} m14={m14:+.5f} min_lSM={u['min_lam_sm']:+.5f} | "
              f"lP={lP:+.4f} tau_p={u['tau_p']:.2e} ss={ss_ratio:.3f}x [{'6/6 GREEN' if all_green else 'FAIL'}]", flush=True)
        return rec


def _strip_raw(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("_raw", "Xi_star_raw")}


def main():
    t0 = time.perf_counter()
    print("=== PAPER XV SCRIPT 2: TWO-STAGE G_422(188) -> G_3221(14) -> SM GLOBAL STABILITY ===", flush=True)
    ctx = TwoStageContext()
    print(f"  [Alg 188] rank=43, gauge_inv={ctx.alg188.gauge_inv_err:.2e}, S_cl={ctx.alg188.S_closure:.2e}, 16S={ctx.alg188.S16_err:.2e}, G_cl={ctx.alg188.G_closure:.2e}, Y188_err={ctx.y188_mat_err:.2e}", flush=True)
    print(f"  [Alg 14 ] rank= 6, gauge_inv={ctx.alg14['gauge_inv_err']:.2e}, S_cl={ctx.alg14['S_closure']:.2e}, 16S={ctx.alg14['S16_err']:.2e}, G_cl={ctx.alg14['G_closure']:.2e}, Y14_err={ctx.y14_mat_err:.2e}, MR3/MWR_err={ctx.mr3_over_mwr_unit_err:.2e}", flush=True)

    # Unification scan table (lgMI in [9.55, 9.62, 9.65, 9.75, 10.00])
    unif_table = []
    for lgMI in (9.55, 9.62, 9.65, 9.75, 10.00):
        u = solve_two_stage_unification(lgMI)
        _check(u is not None)
        unif_table.append({
            "log10_MI": lgMI, "MI_GeV": _num(u["MI"]), "MC_GeV": _num(u["MC"]), "MX_GeV": _num(u["MX"]),
            "gX": _num(u["gX"]), "gR_I": _num(u["gR_I"]), "tau_p_yr": _num(u["tau_p"]),
            "tau_p_over_SK": _num(u["tau_p"] / 2.4e34), "min_lam_SM_mt_to_MI": _num(u["min_lam_sm"]),
        })
        print(f"  [Unif] lgMI={lgMI:.2f}: MC={u['MC']:.2e} MX={u['MX']:.2e} gX={u['gX']:.4f} tau_p={u['tau_p']:.2e} ({u['tau_p']/2.4e34:.0f}x SK) min_lamSM={u['min_lam_sm']:+.5f}", flush=True)

    # Exact Z2 sign-consistency check on UNROUNDED (Xi_star, minV_188, minV_14, lam_p) (+71 vs -71 deg)!
    g1 = ctx.evaluate_benchmark("G1_GF_RZ0.67_tb1.25",   9.62, +71.0, 1.25, 0.67, 1.54, (0.01, 1.40))
    g1_neg = ctx.evaluate_benchmark("Z2_check_neg71",    9.62, -71.0, 1.25, 0.67, 1.54, (0.01, 1.40))
    z2_xi_diff = abs(g1["_raw"]["xi_star"] - g1_neg["_raw"]["xi_star"])
    z2_m14_diff = abs(g1["_raw"]["m14"] - g1_neg["_raw"]["m14"])
    z2_lp_diff = abs(g1["_raw"]["lP"] - g1_neg["_raw"]["lP"])
    z2_m188_diff = abs(g1["_raw"]["m188"] - g1_neg["_raw"]["m188"])
    _check(z2_xi_diff < 1e-8 and z2_m14_diff < 1e-10 and z2_lp_diff < 1e-9 and z2_m188_diff < 1e-9)
    print(f"  [Z2 check] unrounded diffs (+71 vs -71): dXi={z2_xi_diff:.2e}, dm14={z2_m14_diff:.2e}, dlP={z2_lp_diff:.2e}, dm188={z2_m188_diff:.2e}", flush=True)

    g2 = ctx.evaluate_benchmark("G2_Flat_RZ1.00_tb1.10", 9.64,  68.0, 1.10, 1.00, 1.48, (0.01, 1.40))
    g3 = ctx.evaluate_benchmark("G3_GF_RZ0.67_tb1.30",   9.63,  72.0, 1.30, 0.67, 1.50, (0.01, 1.40))
    g4 = ctx.evaluate_benchmark("G4_Flat_RZ1.00_tb1.15", 9.62,  71.0, 1.15, 1.00, 1.52, (0.01, 1.40))

    out = {
        "script": "verify_two_stage_188_to_14_global_stability.py",
        "algebra_checks": {
            "G422_188sc_rank": 43,
            "G422_gauge_inv_err": _num(ctx.alg188.gauge_inv_err),
            "G422_S_closure": _num(ctx.alg188.S_closure),
            "G422_16S_int_err": _num(ctx.alg188.S16_err),
            "G422_G_closure": _num(ctx.alg188.G_closure),
            "G422_8G_int_err": _num(ctx.alg188.G8_err),
            "G422_yukawa_matrix_err": _num(ctx.y188_mat_err),
            "G3221_14sc_rank": 6,
            "G3221_gauge_inv_err": _num(ctx.alg14["gauge_inv_err"]),
            "G3221_S_closure": _num(ctx.alg14["S_closure"]),
            "G3221_16S_int_err": _num(ctx.alg14["S16_err"]),
            "G3221_G_closure": _num(ctx.alg14["G_closure"]),
            "G3221_8G_int_err": _num(ctx.alg14["G8_err"]),
            "G3221_yukawa_matrix_err": _num(ctx.y14_mat_err),
            "MR3_over_MWR_unit_err": _num(ctx.mr3_over_mwr_unit_err),
            "minV188_analytic_grad_fd_err": _num(ctx.minv188_grad_fd_err),
            "F43_monomial_err": _num(ctx.f43_poly_err),
            "F14_monomial_err": _num(ctx.f14_poly_err),
            "Z2_unrounded_xi_diff": _num(z2_xi_diff),
            "Z2_unrounded_m14_diff": _num(z2_m14_diff),
            "Z2_unrounded_lp_diff": _num(z2_lp_diff),
            "Z2_unrounded_m188_diff": _num(z2_m188_diff),
        },
        "two_stage_unification_table": unif_table,
        "golden_benchmarks": [_strip_raw(g) for g in (g1, g2, g3, g4)],
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.2f} s. ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
