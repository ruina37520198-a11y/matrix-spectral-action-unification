"""Flagship Master Paper Standalone Verification Script:
An Entire-Function Spectral Action for Ghost-Free Quantum Gravity and Certified
Pati-Salam Unification: S[D, Psi] = Tr(D^2 exp(alpha D^2 / Lambda^2)) + (1/2) <J Psi, D Psi>.

100% standalone inside anc/, pure 7-bit ASCII, zero PyTorch (numpy + scipy + sympy only),
deterministic single-threaded BLAS, explicit LF output, no elapsed_sec in hashed JSON.
Independently verifies the five local quantitative pillars (A-E) tabulated in the Flagship
manuscript (multi-hundred-scalar SOS certificates, 7-point PDG scan, 19-observable flavor
matrix RGEs, and Casas-Ibarra leptogenesis are computed in companion Paper XVI).
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import erf, kn

ANC_DIR = Path(__file__).resolve().parent
OUT_JSON = ANC_DIR / "flagship_master_action_pillars_results.json"

K1 = 1.0 / (16.0 * math.pi * math.pi)
K2 = K1 * K1
V_EW = 246.21965
V_H = V_EW / math.sqrt(2.0)
ALPHA_EM = 1.0 / 137.035999084
M_PL = 1.22089e19
G_STAR = 106.75
ETA_B_PREFAC = (28.0 / 79.0) * (3.0 / 4.0) * ((43.0 / 11.0) / G_STAR)
ETA_B_OBS = 6.12e-10
SUPERK_YR = 2.4e34
HYPERK_1T10Y_YR = 7.8e34


def _check(cond: bool, msg: str) -> None:
    """Always-on verification check (does not vanish under python -O)."""
    if not cond:
        raise RuntimeError(f"Verification failed: {msg}")


def _num(x: float, sig: int = 7) -> float:
    if x == 0.0:
        return 0.0
    return float(f"{float(x):.{sig}g}")


# ---------------------------------------------------------------------------
# Pillar A: Master Kernel Consistency, 4D Barnes-Rivers BGKM-WH Spin-2 & Core
# ---------------------------------------------------------------------------
def verify_pillar_A_master_kernel_and_spin2(mx_d1_gev: float) -> dict:
    # 1. SymPy consistency check of F_WH(z) = z exp(alpha z) boundary derivatives & contour winding:
    z, s = sp.symbols("z s", positive=True)
    f_wh_sym = z * sp.exp(s * z)
    _check(sp.simplify(f_wh_sym.subs(z, 0)) == 0, "F(0) != 0")
    _check(sp.simplify(sp.diff(f_wh_sym, z).subs(z, 0) - 1) == 0, "F'(0) != 1")
    _check(sp.simplify(sp.diff(f_wh_sym, z, 2).subs(z, 0) - 2 * s) == 0, "F''(0) != 2s")

    def winding_number(fn, dfn, R: float, n_pts: int = 4096) -> float:
        th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        dth = 2.0 * math.pi / n_pts
        zc = R * np.exp(1j * th)
        dz = 1j * zc * dth
        val = np.sum((dfn(zc) / fn(zc)) * dz) / (2.0j * math.pi)
        return float(np.real(val))

    s_val = 0.5
    w_wh_20 = winding_number(lambda w: w * np.exp(s_val * w), lambda w: (1.0 + s_val * w) * np.exp(s_val * w), 20.0)
    w_wh_50 = winding_number(lambda w: w * np.exp(s_val * w), lambda w: (1.0 + s_val * w) * np.exp(s_val * w), 50.0)
    w_exp_20 = winding_number(lambda w: np.exp(s_val * w) - 1.0, lambda w: s_val * np.exp(s_val * w), 20.0)
    _check(abs(w_wh_20 - 1.0) < 1e-11 and abs(w_wh_50 - 1.0) < 1e-11, "WH winding != 1")
    _check(abs(w_exp_20 - 3.0) < 1e-11, "Lee-Wick winding != 3")

    # 2. Non-tautological 4D Barnes-Rivers spin-projector algebra, diffeo invariance,
    #    and exact SymPy matching directly using F_k = (e^{a k^2} - 1) / (-k^2) in (-+++):
    #    L_EH^(2) = -(1/4) k^2 (P2 - 2 P0s), (C^2)^(2) = +(1/2) k^4 P2, (R^2)^(2) = +3 k^4 P0s.
    cW, cR, k2, a = sp.symbols("cW cR k2 a", real=True)
    E_fac = sp.exp(a * k2)
    F_k = (E_fac - 1) / (-k2)  # Box -> -k^2
    op_P2 = -sp.Rational(1, 4) * k2 + cW * sp.Rational(1, 2) * (k2 ** 2) * F_k
    op_P0s = sp.Rational(1, 2) * k2 + cR * 3 * (k2 ** 2) * F_k
    sol = sp.solve([
        sp.simplify(op_P2 - (-sp.Rational(1, 4) * k2 * E_fac)),
        sp.simplify(op_P0s - (sp.Rational(1, 2) * k2 * E_fac)),
    ], [cW, cR])
    _check(sol[cW] == sp.Rational(1, 2) and sol[cR] == sp.Rational(-1, 6), "BGKM-WH coeffs wrong")

    # Explicit 4D numerical 4x4x4x4 Barnes-Rivers projectors on well-conditioned generic 4-momentum k in (-+++):
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    k = np.array([0.4, 1.3, -0.7, 0.9], dtype=np.float64)
    k_dn = eta @ k
    k_sq = float(k_dn @ k)
    omega = np.outer(k_dn, k_dn) / k_sq
    theta = eta - omega
    # Build projectors on the 10-dim symmetric 2-tensor space via 4-index tensors:
    I_sym = np.zeros((4, 4, 4, 4))
    P2 = np.zeros((4, 4, 4, 4))
    P1 = np.zeros((4, 4, 4, 4))
    P0s = np.zeros((4, 4, 4, 4))
    P0w = np.zeros((4, 4, 4, 4))
    for m in range(4):
        for n in range(4):
            for r in range(4):
                for s_i in range(4):
                    I_sym[m, n, r, s_i] = 0.5 * (eta[m, r] * eta[n, s_i] + eta[m, s_i] * eta[n, r])
                    P2[m, n, r, s_i] = 0.5 * (theta[m, r] * theta[n, s_i] + theta[m, s_i] * theta[n, r]) - (1.0 / 3.0) * theta[m, n] * theta[r, s_i]
                    P1[m, n, r, s_i] = 0.5 * (theta[m, r] * omega[n, s_i] + theta[m, s_i] * omega[n, r] + theta[n, r] * omega[m, s_i] + theta[n, s_i] * omega[m, r])
                    P0s[m, n, r, s_i] = (1.0 / 3.0) * theta[m, n] * theta[r, s_i]
                    P0w[m, n, r, s_i] = omega[m, n] * omega[r, s_i]

    def op_mul(A, B):
        return np.einsum("mnab,ac,bd,cdrs->mnrs", A, eta, eta, B)

    def op_tr(A):
        return float(np.einsum("mnrs,mr,ns->", A, eta, eta))

    comp_err = float(np.max(np.abs((P2 + P1 + P0s + P0w) - I_sym)))
    idemp_err = max(float(np.max(np.abs(op_mul(P, P) - P))) for P in (P2, P1, P0s, P0w))
    traces = [round(op_tr(P)) for P in (P2, P1, P0s, P0w)]
    # Check exact linearized diffeomorphism invariance k^mu O_{mu nu rho sigma} = 0 on O = P2 - 2 P0s:
    O_wh = P2 - 2.0 * P0s
    diffeo_err = float(np.max(np.abs(np.einsum("m,mnrs->nrs", k, O_wh))))
    # Check massless GR conserved-source exchange T*(P2 - (1/2) P0s)*T = T.T - (1/2) T^2:
    rng = np.random.default_rng(1701)
    M_raw = rng.normal(size=(4, 4)); M_sym = 0.5 * (M_raw + M_raw.T)
    T_cons = np.einsum("ma,nb,ab->mn", theta @ eta, theta @ eta, M_sym)  # satisfies k^mu T_{mu nu} = 0
    _check(float(np.max(np.abs(k @ T_cons))) < 1e-14, "T not conserved")
    exch_proj = float(np.einsum("mn,ma,nb,abrs,rc,sd,cd->", T_cons, eta, eta, P2 - 0.5 * P0s, eta, eta, T_cons))
    T_up = eta @ T_cons @ eta
    trT = float(np.einsum("mn,mn->", eta, T_cons))
    exch_gr = float(np.einsum("mn,mn->", T_cons, T_up)) - 0.5 * (trT ** 2)
    gr_exch_err = abs(exch_proj - exch_gr) / abs(exch_gr)
    _check(comp_err < 1e-14 and idemp_err < 1e-14 and traces == [5, 3, 1, 1], "Barnes-Rivers failed")
    _check(diffeo_err < 1e-14 and gr_exch_err < 1e-13, "Diffeo or GR exchange failed")

    # 3. Exact Newtonian potential V(r) = -(GM/r) erf(r/(2 sqrt(a))) vs Fourier integral & Lee et al. (2020):
    max_erf_err = 0.0
    for r in (0.1, 0.5, 1.0, 2.0, 5.0):
        val_num, _ = quad(lambda kv: (2.0 / math.pi) * (math.sin(kv * r) / (kv * r)) * math.exp(-kv * kv),
                          0.0, 12.0, epsabs=1e-13, epsrel=1e-13)
        val_ex = erf(r / 2.0) / r
        max_erf_err = max(max_erf_err, abs(val_num - val_ex) / abs(val_ex))
    _check(max_erf_err < 1e-14, "Newtonian erf quadrature failed")
    # Lee et al. (2020, PRL 124, 101101) 95% CL Yukawa bound lambda < 38.6 um:
    hbar_c_eV_um = 0.1973269804
    lam_ew_eV = hbar_c_eV_um / 38.6
    gut_length_ratio = (mx_d1_gev * 1.0e9) / lam_ew_eV

    return {
        "f_WH_winding_R20": _num(w_wh_20, 12),
        "f_WH_winding_R50": _num(w_wh_50, 12),
        "f_exp_winding_R20_lee_wick": _num(w_exp_20, 12),
        "BGKM_WH_cW": "1/2",
        "BGKM_WH_cR": "-1/6",
        "barnes_rivers_traces": traces,
        "barnes_rivers_comp_err": _num(comp_err, 4),
        "diffeo_invariance_err": _num(diffeo_err, 4),
        "gr_conserved_source_exchange_rel_err": _num(gr_exch_err, 4),
        "newtonian_erf_max_rel_err": _num(max_erf_err, 4),
        "newtonian_core_V0_over_GM_lWHinv": _num(-1.0 / math.sqrt(math.pi), 6),
        "eot_wash_yukawa_38p6um_scale_eV": _num(lam_ew_eV, 5),
        "eot_wash_GUT_length_scale_ratio": _num(gut_length_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Pillar B: Fuzzy-Horizon (1+1) x S^2_N 2D -> 4D Plateau -> 2D Flow
# ---------------------------------------------------------------------------
def verify_pillar_B_fuzzy_horizon_uv2d() -> dict:
    rows = []
    for N in (10, 20, 50, 100, 200):
        ls = np.arange(N, dtype=np.float64)
        deg = 2.0 * ls + 1.0
        eig = ls * (ls + 1.0)
        mean_ex = 0.5 * (N * N - 1.0)
        _check(abs(float(np.sum(deg * eig) / np.sum(deg)) - mean_ex) < 1e-11, "S^2_N mean eig")

        def ds(sig: float) -> float:
            w = deg * np.exp(-sig * eig)
            return 2.0 + 2.0 * sig * float(np.sum(w * eig) / np.sum(w))

        sigs = np.logspace(-6, 1.5, 400)
        vals = [ds(float(sv)) for sv in sigs]
        ipk = int(np.argmax(vals))
        lo_l = math.log(sigs[max(0, ipk - 2)])
        hi_l = math.log(sigs[min(len(sigs) - 1, ipk + 2)])
        opt = minimize_scalar(lambda lsv: -ds(math.exp(lsv)), bounds=(lo_l, hi_l), method="bounded", options={"xatol": 1e-12})
        ds_peak = float(-opt.fun)
        rows.append({
            "N": N,
            "dim_S2N": N * N,
            "ds_UV_1e-7": _num(ds(1e-7), 6),
            "ds_4D_plateau_peak": _num(ds_peak, 6),
            "ds_deep_IR": _num(ds(31.6), 6),
        })
    _check(rows[-1]["ds_4D_plateau_peak"] > 3.999, "4D plateau peak")
    return {"fuzzy_horizon_ds_flow": rows}


# ---------------------------------------------------------------------------
# Pillar C: Dynamical H_15 Li (1974) Global Vacuum & 2-Loop Unification
# ---------------------------------------------------------------------------
def _compute_b2_mv(C2G: np.ndarray, weyls: list, scals: list) -> np.ndarray:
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


def solve_2loop_203_unification(lgMI: float, add_10F: bool = False) -> dict:
    # Verbatim Buttazzo et al. (2013, arXiv:1307.3536) Eqs. (55)-(60) NNLO matching at mu = m_t (PDG 2024):
    m_t, alpha_s, M_h, m_w = 172.57, 0.1180, 125.20, 80.3692
    gY_0 = 0.35830 + 0.00011 * (m_t - 173.34) - 0.00020 * (m_w - 80.384) / 0.014
    g1_0 = math.sqrt(5.0 / 3.0) * gY_0
    g2_0 = 0.64779 + 0.00004 * (m_t - 173.34) + 0.00011 * (m_w - 80.384) / 0.014
    g3_0 = 1.1666 + 0.00314 * (alpha_s - 0.1184) / 0.0007 - 0.00046 * (m_t - 173.34)
    yt_0 = 0.93690 + 0.00556 * (m_t - 173.34) - 0.00042 * (alpha_s - 0.1184) / 0.0007
    lam_0 = 0.12604 + 0.00206 * (M_h - 125.15) - 0.00004 * (m_t - 173.34)

    b1_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B2_sm = np.array([[199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0], [9.0 / 10.0, 35.0 / 6.0, 12.0], [11.0 / 10.0, 9.0 / 2.0, -26.0]])

    def rhs_sm(_t, y):
        g1, g2, g3, yt, lam = y
        g = np.array([g1, g2, g3])
        dg = K1 * (g ** 3) * b1_sm + K2 * (g ** 3) * (B2_sm @ (g * g) - np.array([17.0 / 10.0, 1.5, 2.0]) * (yt * yt))
        dyt = K1 * yt * (4.5 * yt * yt - (17.0 / 20.0) * g1 * g1 - 2.25 * g2 * g2 - 8.0 * g3 * g3) + K2 * yt * (
            -12.0 * yt ** 4 + yt * yt * ((393.0 / 80.0) * g1 * g1 + (225.0 / 16.0) * g2 * g2 + 36.0 * g3 * g3)
            + (1187.0 / 600.0) * g1 ** 4 - (9.0 / 20.0) * g1 * g1 * g2 * g2 + (19.0 / 15.0) * g1 * g1 * g3 * g3
            - (23.0 / 4.0) * g2 ** 4 + 9.0 * g2 * g2 * g3 * g3 - 108.0 * g3 ** 4 + 6.0 * lam * lam - 12.0 * lam * yt * yt
        )
        g1s, g2s, g3s, yts, lv = g1 * g1, g2 * g2, g3 * g3, yt * yt, lam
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

    t0, tI = math.log(m_t), math.log(10.0 ** lgMI)
    sol_sm = solve_ivp(rhs_sm, [t0, tI], [g1_0, g2_0, g3_0, yt_0, lam_0], method="Radau", rtol=1e-11, atol=1e-13, dense_output=True)
    _check(sol_sm.success, "SM RGE failed")
    g1I, g2I, g3I = float(sol_sm.y[0, -1]), float(sol_sm.y[1, -1]), float(sol_sm.y[2, -1])
    min_lam_sm = min(float(sol_sm.sol(ts)[4]) for ts in np.linspace(t0, tI, 200))

    w3 = [
        (3, (3, 2, 1, 1), (0.5, 0.5, 0.0, 1.0 / 24.0), (4.0 / 3.0, 0.75, 0.0, 1.0 / 24.0)),
        (3, (3, 1, 2, 1), (0.5, 0.0, 0.5, 1.0 / 24.0), (4.0 / 3.0, 0.0, 0.75, 1.0 / 24.0)),
        (3, (1, 2, 1, 1), (0.0, 0.5, 0.0, 3.0 / 8.0), (0.0, 0.75, 0.0, 3.0 / 8.0)),
        (3, (1, 1, 2, 1), (0.0, 0.0, 0.5, 3.0 / 8.0), (0.0, 0.0, 0.75, 3.0 / 8.0)),
    ]
    sc3 = [
        (1.0, (1, 2, 2, 1), (0.0, 0.5, 0.5, 0.0), (0.0, 0.75, 0.75, 0.0)),
        (1.0, (1, 1, 3, 1), (0.0, 0.0, 2.0, 1.5), (0.0, 0.0, 2.0, 1.5)),
    ]
    b1_3 = np.array([-7.0, -3.0, -7.0 / 3.0, 5.5])
    B2_3 = _compute_b2_mv(np.array([3.0, 2.0, 2.0, 0.0]), w3, sc3)

    w4 = [
        (3, (4, 2, 1), (0.5, 0.5, 0.0), (15.0 / 8.0, 0.75, 0.0)),
        (3, (4, 1, 2), (0.5, 0.0, 0.5), (15.0 / 8.0, 0.0, 0.75)),
    ]
    sc4 = [
        (1.0, (1, 2, 2), (0.0, 0.5, 0.5), (0.0, 0.75, 0.75)),
        (1.0, (10, 1, 3), (3.0, 0.0, 2.0), (4.5, 0.0, 2.0)),
        (1.0, (15, 2, 2), (4.0, 0.5, 0.5), (4.0, 0.75, 0.75)),
        (0.5, (15, 1, 1), (4.0, 0.0, 0.0), (4.0, 0.0, 0.0)),
    ]
    b1_4 = np.array([-5.0 / 3.0, 2.0, 26.0 / 3.0])
    B2_4 = _compute_b2_mv(np.array([4.0, 2.0, 2.0]), w4, sc4)
    if add_10F:
        dB2_3 = np.zeros((4, 4))
        dB2_3[0, 0] = 38.0 / 3.0; dB2_3[1, 1] = 49.0 / 6.0; dB2_3[2, 2] = 49.0 / 6.0; dB2_3[3, 3] = 1.0 / 3.0
        dB2_3[0, 3] = 1.0 / 3.0; dB2_3[3, 0] = 8.0 / 3.0; dB2_3[1, 2] = 1.5; dB2_3[2, 1] = 1.5
        dB2_4 = np.zeros((3, 3))
        dB2_4[0, 0] = 55.0 / 3.0; dB2_4[1, 1] = 49.0 / 6.0; dB2_4[2, 2] = 49.0 / 6.0; dB2_4[1, 2] = 1.5; dB2_4[2, 1] = 1.5
        b1_3 = b1_3 + 2.0 / 3.0; B2_3 = B2_3 + dB2_3
        b1_4 = b1_4 + 2.0 / 3.0; B2_4 = B2_4 + dB2_4

    def shoot(gR_I: float):
        inv_gBL2 = 2.5 * (1.0 / (g1I * g1I) - 0.6 / (gR_I * gR_I))
        if inv_gBL2 <= 0.0:
            return None
        gBL_I = 1.0 / math.sqrt(inv_gBL2)
        ev_c = lambda _t, g: g[0] - g[3]
        ev_c.terminal = True
        sol3 = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_3 + K2 * (g ** 3) * (B2_3 @ (g * g)),
                         [tI, math.log(1e19)], [g3I, g2I, gR_I, gBL_I], events=ev_c, rtol=1e-11, atol=1e-13)
        if len(sol3.t_events[0]) == 0:
            return None
        tC = float(sol3.t_events[0][0])
        g4C, gLC, gRC, _ = [float(x) for x in sol3.y_events[0][0]]
        ev_x = lambda _t, g: g[0] - g[1]
        ev_x.terminal = True
        sol4 = solve_ivp(lambda _t, g: K1 * (g ** 3) * b1_4 + K2 * (g ** 3) * (B2_4 @ (g * g)),
                         [tC, math.log(1e19)], [g4C, gLC, gRC], events=ev_x, rtol=1e-11, atol=1e-13)
        if len(sol4.t_events[0]) == 0:
            return None
        tX = float(sol4.t_events[0][0])
        g4X, gLX, gRX = [float(x) for x in sol4.y_events[0][0]]
        return tC, tX, g4X, gRX - gLX, gR_I, gBL_I

    grid = np.linspace(0.42, 0.72, 60)
    prev = None
    for gr in grid:
        cur = shoot(float(gr))
        if cur is not None and prev is not None and prev[1][3] * cur[3] <= 0.0:
            def root_fn(x: float) -> float:
                res = shoot(x)
                _check(res is not None, "shoot returned None inside bracket")
                return res[3]
            gr_star = brentq(root_fn, prev[0], float(gr), xtol=1e-11)
            res_star = shoot(gr_star)
            _check(res_star is not None, "shoot failed at root")
            tC, tX, gX, _, gR_I, gBL_I = res_star
            MI, MC, MX = math.exp(tI), math.exp(tC), math.exp(tX)
            # Inherited calibrated dim-6 proton lifetime scaling (Paper IX/XV reference M_X=6.8797e15, g_X=0.58535):
            tau_p_yr = 4.275e34 * ((MX / 6.8797e15) ** 4) * ((0.58535 / gX) ** 4)
            return {
                "log10_MI": lgMI,
                "MI_GeV": _num(MI, 6),
                "v_R_GeV": _num(math.sqrt(2.0) * MI / gR_I, 6),
                "MC_GeV": _num(MC, 6),
                "MX_GeV": _num(MX, 6),
                "gX": _num(gX, 6),
                "gR_I": _num(gR_I, 6),
                "min_lam_SM": _num(min_lam_sm, 6),
                "tau_p_yr_calibrated": _num(tau_p_yr, 6),
                "tau_p_over_SK": _num(tau_p_yr / SUPERK_YR, 5),
                "tau_p_over_HK10": _num(tau_p_yr / HYPERK_1T10Y_YR, 5),
            }
        if cur is not None:
            prev = (float(gr), cur)
    raise RuntimeError("No 2-loop unification found")


def verify_pillar_C_dynamical_h15_and_unification() -> dict:
    # Exact Li (1974) Vieta orbit-space global minimum proof + exact analytic 15x15 Hessian for H_15:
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

    l1, l2, k3 = 0.06, 0.04, 0.50
    mu2 = 4.0 * (l1 + (7.0 / 12.0) * l2) - (k3 / math.sqrt(3.0))
    def V_eigs(ev):
        e = np.asarray(ev, dtype=np.float64)
        t2, t3, t4 = float(np.sum(e ** 2)), float(np.sum(e ** 3)), float(np.sum(e ** 4))
        return -0.5 * mu2 * t2 + (k3 / 3.0) * t3 + l1 * (t2 ** 2) + l2 * t4

    # Complete stationary eigenvalue strata of coercive V(H_15): (4), (3,1), (2,2), (2,1,1):
    A31, B31, C31 = 48.0 * l1 + 28.0 * l2, -2.0 * k3, -mu2
    disc31 = B31 * B31 - 4.0 * A31 * C31
    a_pos = (-B31 + math.sqrt(disc31)) / (2.0 * A31)
    a_neg = (-B31 - math.sqrt(disc31)) / (2.0 * A31)
    v_3221_pos = V_eigs([a_pos, a_pos, a_pos, -3.0 * a_pos])
    v_3221_neg = V_eigs([a_neg, a_neg, a_neg, -3.0 * a_neg])
    v_221 = -((mu2 ** 2) / (16.0 * (l1 + 0.25 * l2)))
    c_211 = k3 / (4.0 * l2)
    u2_211 = (mu2 / (4.0 * l2) - (1.0 + 4.0 * l1 / l2) * (c_211 ** 2)) / (1.0 + 2.0 * l1 / l2)
    _check(u2_211 < 0.0 and v_3221_pos < min(v_221, v_3221_neg, 0.0), "Stratum comparison global vacuum failed")

    # Independent 3D multi-start numerical global minimization over traceless SU(4)_C eigenvalues
    # (e_1, e_2, e_3, -(e_1+e_2+e_3)) confirming no lower minimum exists outside the G_3221^+ stratum:
    rng_h15 = np.random.default_rng(1715)
    best_num_v = 0.0
    for _ in range(40):
        x0 = rng_h15.normal(scale=1.5, size=3)
        opt_h15 = minimize(lambda x: V_eigs([x[0], x[1], x[2], -(x[0] + x[1] + x[2])]), x0, method="BFGS", options={"gtol": 1e-12})
        if opt_h15.fun < best_num_v:
            best_num_v = float(opt_h15.fun)
    _check(abs(best_num_v - v_3221_pos) < 1e-10, f"3D numerical global min {best_num_v} != analytic {v_3221_pos}")

    # Exact analytic 15x15 Hessian at H_0 = C4[14]:
    H0 = C4[14]; H0_2 = H0 @ H0; h_vac = np.zeros(15); h_vac[14] = 1.0
    Hess = np.zeros((15, 15))
    for i in range(15):
        Ci = C4[i]
        for j in range(i, 15):
            Cj = C4[j]
            anti = Ci @ Cj + Cj @ Ci
            val = (-mu2 * (1.0 if i == j else 0.0)
                   + k3 * float(np.real(np.trace(H0 @ anti)))
                   + 4.0 * l1 * ((1.0 if i == j else 0.0) + 2.0 * h_vac[i] * h_vac[j])
                   + 4.0 * l2 * float(np.real(np.trace(H0_2 @ anti) + np.trace(H0 @ Ci @ H0 @ Cj))))
            Hess[i, j] = Hess[j, i] = val
    ev = np.sort(np.linalg.eigvalsh(Hess))
    n_gold = int(np.sum(np.abs(ev) < 1e-12))
    m2_rad_an = 8.0 * (l1 + (7.0 / 12.0) * l2) - (k3 / math.sqrt(3.0))
    m2_oct_an = (2.0 * k3 / math.sqrt(3.0)) - (4.0 / 3.0) * l2
    _check(n_gold == 6 and abs(ev[6] - m2_rad_an) < 1e-12 and abs(ev[7] - m2_oct_an) < 1e-12 and abs(ev[-1] - ev[7]) < 1e-12, "Analytic Hessian mismatch")

    u_D1 = solve_2loop_203_unification(9.45, add_10F=False)
    u_D3 = solve_2loop_203_unification(9.44, add_10F=False)
    u_10F = solve_2loop_203_unification(9.40, add_10F=True)
    return {
        "H15_T15_vacuum": {
            "n_goldstones": n_gold,
            "m2_radial": _num(m2_rad_an, 6),
            "m2_color_octet_8comp": _num(m2_oct_an, 6),
            "V_G3221_pos": _num(v_3221_pos, 6),
            "V_SU2xSU2xU1": _num(v_221, 6),
            "V_G3221_neg": _num(v_3221_neg, 6),
            "stratum_211_u2_vieta": _num(u2_211, 6),
            "numerical_3d_multistart_min_V": _num(best_num_v, 6),
            "numerical_3d_matches_G3221_pos": bool(abs(best_num_v - v_3221_pos) < 1e-10),
        },
        "unif_D1_lg9p45": u_D1,
        "unif_D3_lg9p44": u_D3,
        "unif_10F_KSVZ_lg9p40": u_10F,
    }


# ---------------------------------------------------------------------------
# Pillar D: Quartic-Truncation 1D Geometric FD Toy Check & 2x2 Sylvester Demo
# ---------------------------------------------------------------------------
def verify_pillar_D_geom_fd_and_rational_demo() -> dict:
    # 1D quartic-truncation cumulant toy check (Papers XIII-XIV; NOT the full exponential kernel),
    # conditional on Witness A's normalized participation ratio r(Y_F) = (Tr Y_F^2)^2 / (96 Tr Y_F^4) = 0.13573:
    # S(x, v) = g2*(x^2 + v^2) + g4*(x^4 + 2 x^2 v^2 + (1/r_YF) v^4)
    # => lam_eff / lam_cl = 1 - Xi_geom * r(Y_F), with Xi_geom = 2 g4 Var_0(x^2)!
    g2, g4, r_YF, d_pow = -1.5, 1.0, 0.13573, 3.0
    Z0, _ = quad(lambda x: (x ** d_pow) * math.exp(-(g2 * x * x + g4 * x ** 4)), 0.0, 10.0, epsabs=1e-13, epsrel=1e-13)
    m2, _ = quad(lambda x: (x ** (d_pow + 2.0)) * math.exp(-(g2 * x * x + g4 * x ** 4)), 0.0, 10.0, epsabs=1e-13, epsrel=1e-13)
    m4, _ = quad(lambda x: (x ** (d_pow + 4.0)) * math.exp(-(g2 * x * x + g4 * x ** 4)), 0.0, 10.0, epsabs=1e-13, epsrel=1e-13)
    ex2 = m2 / Z0
    var_x2 = m4 / Z0 - ex2 * ex2
    mu2_th = g2 + 2.0 * g4 * ex2
    lam_cl = g4 / r_YF
    Xi_geom = 2.0 * g4 * var_x2
    lam_th = lam_cl * (1.0 - Xi_geom * r_YF)
    ratio_th = 1.0 - Xi_geom * r_YF

    def V_eff(u: float) -> float:
        Zu, _ = quad(lambda x: (x ** d_pow) * math.exp(-(g2 * (x * x + u) + g4 * (x ** 4 + 2.0 * x * x * u + (u * u) / r_YF))),
                     0.0, 10.0, epsabs=1e-13, epsrel=1e-13)
        return -math.log(Zu / Z0)

    h = 1e-4
    V_p1, V_m1 = V_eff(h), V_eff(-h)
    V_p2, V_m2 = V_eff(2.0 * h), V_eff(-2.0 * h)
    mu2_num = (-V_p2 + 8.0 * V_p1 - 8.0 * V_m1 + V_m2) / (12.0 * h)
    lam_num = 0.5 * (-V_p2 + 16.0 * V_p1 + 16.0 * V_m1 - V_m2) / (12.0 * h * h)
    err_mu2 = abs(mu2_num - mu2_th) / abs(mu2_th)
    err_lam = abs(lam_num - lam_th) / abs(lam_th)
    _check(err_mu2 < 1e-10 and err_lam < 1e-7, "Quartic FD quadrature check failed")

    # Illustrative 2x2 exact Fraction Sylvester-minor LDL^T demo (full S^187/S^202 blocks in Paper XVI):
    M_f = [[Fraction(5, 100), Fraction(1, 100)], [Fraction(1, 100), Fraction(4, 100)]]
    d0 = M_f[0][0]
    d1 = M_f[1][1] - (M_f[1][0] ** 2) / d0
    _check(d0 > 0 and d1 == Fraction(19, 500) > 0, "2x2 Sylvester demo failed")

    return {
        "model_scope": "1D quartic-truncation cumulant toy check conditional on Witness A r(Y_F)=(Tr Y_F^2)^2/(96 Tr Y_F^4)=0.13573 (Papers XIII-XIV) + 2x2 illustrative Fraction Sylvester demo",
        "r_YF_WitnessA": r_YF,
        "geom_FD_Xi_geom": _num(Xi_geom, 6),
        "geom_FD_lam_ratio": _num(ratio_th, 6),
        "geom_FD_mu2_rel_err": _num(err_mu2, 4),
        "geom_FD_lam_rel_err": _num(err_lam, 4),
        "illustrative_2x2_sylvester_pivots": [float(d0), float(d1)],
    }


# ---------------------------------------------------------------------------
# Pillar E: Consistent PQ-10F Axion & W_R Unflavored Boltzmann Benchmarks
# ---------------------------------------------------------------------------
def verify_pillar_E_axion_and_leptogenesis(u_10F: dict) -> dict:
    # Both axion and leptogenesis run on ONE shared PQ-10F gauge benchmark (log10 M_I = 9.40)!
    X_10 = 0.5
    N_qcd = X_10 * (0.5 + 0.5)
    E_em = X_10 * (3.0 * (1.0 / 9.0) + 3.0 * (1.0 / 9.0) + 1.0 + 1.0)
    E_over_N = E_em / N_qcd
    N_DW = int(round(2.0 * N_qcd))
    _check(abs(E_over_N - 8.0 / 3.0) < 1e-15 and N_DW == 1, "10_F anomaly check failed")
    f_a = u_10F["v_R_GeV"] / N_DW
    # Gorghetto & Villadoro (2019, JHEP 03 (2019) 033, arXiv:1812.01008): m_a = 5.691(51) ueV (10^12 GeV / f_a)
    m_a_meV = 5.691e-3 * (1.0e12 / f_a)
    g_agg = (ALPHA_EM / (2.0 * math.pi * f_a)) * abs(E_over_N - 1.92)
    # PDG 2024 Eq. (90.22) quadratic harmonic limit (F(theta_i)=1) at theta_i = 1 rad:
    om_h2 = 0.12 * ((f_a / 9.0e11) ** 1.165)

    M_WR = u_10F["MI_GeV"]
    g_R = u_10F["gR_I"]

    def run_boltz(M1: float, M2: float, K1e: float, K2e: float, eps1: float, eps2: float, wr_scale: float = 1.0):
        r2 = M2 / M1
        H1 = 1.66 * math.sqrt(G_STAR) * (M1 * M1) / M_PL
        g_wr_contact = wr_scale * (9.0 * 1.202056903159594 / (16.0 * (math.pi ** 3))) * (g_R ** 4) * (M1 ** 5 / (M_WR ** 4)) / H1
        g_wr_eff_z1 = g_wr_contact / ((1.0 + 9.0 * ((M1 / M_WR) ** 2)) ** 2)

        def br(x):
            return 0.5 * x if x < 1e-4 else (1.0 - 1.5 / x if x > 100.0 else float(kn(1, x) / kn(2, x)))
        def neq(x):
            return 1.0 if x < 1e-4 else (0.0 if x > 100.0 else 0.5 * x * x * float(kn(2, x)))
        def wid(K, r, z):
            x = r * z
            return 0.0 if x > 100.0 else 0.25 * K * (r ** 4) * (z ** 3) * float(kn(1, x))

        def rhs(z, y):
            n1, n2, nbl = y
            e1, e2 = neq(z), neq(r2 * z)
            D1, D2 = K1e * z * br(z), K2e * (r2 ** 2) * z * br(r2 * z)
            Swr = (g_wr_contact / (z ** 4)) / ((1.0 + 9.0 * ((M1 / (z * M_WR)) ** 2)) ** 2)
            Wtot = wid(K1e, 1.0, z) + wid(K2e, r2, z) + 0.5 * Swr * (e1 + e2)
            return [-(D1 + Swr) * (n1 - e1), -(D2 + Swr) * (n2 - e2), -eps1 * D1 * (n1 - e1) - eps2 * D2 * (n2 - e2) - Wtot * nbl]

        sol = solve_ivp(rhs, [0.05, 65.0], [neq(0.05), neq(0.05 * r2), 0.0], method="Radau", rtol=1e-9, atol=1e-13)
        _check(sol.success, "Boltzmann ODE failed")
        return ETA_B_PREFAC * float(sol.y[2, -1]), g_wr_contact, g_wr_eff_z1

    # Hierarchical benchmark with exact DI bound using m_3 - m_1 = (0.05017 - 0.00200) eV:
    m3_minus_m1_GeV = (math.sqrt(0.0020 ** 2 + 2.513e-3) - 0.0020) * 1.0e-9
    eps_DI = (3.0 / (16.0 * math.pi)) * (1.0e9 * m3_minus_m1_GeV) / (V_H ** 2)
    eta_h, wr_h_c, wr_h_eff = run_boltz(1.0e9, 5.0e9, 10.0, 10.0, -eps_DI, 0.0, wr_scale=1.0)
    eta_h_nowr, _, _ = run_boltz(1.0e9, 5.0e9, 10.0, 10.0, -eps_DI, 0.0, wr_scale=0.0)
    # Symmetric quasi-degenerate check at M1 = 6e7 GeV (K1 = K2 = 15, delta = 1.18e-4):
    eta_unit, wr_r_c, wr_r_eff = run_boltz(6.0e7, 6.0e7 * (1.0 + 1.18e-4), 15.0, 15.0, -1.0, -1.0, wr_scale=1.0)
    eta_unit_nowr, _, _ = run_boltz(6.0e7, 6.0e7 * (1.0 + 1.18e-4), 15.0, 15.0, -1.0, -1.0, wr_scale=0.0)
    eps_req = ETA_B_OBS / eta_unit
    _check(ETA_B_OBS / eta_h > 10.0 and abs(eta_unit_nowr / eta_unit - 1.0) < 0.01, "Leptogenesis check failed")

    return {
        "shared_gauge_benchmark": "PQ_10F_lgMI_9p40",
        "axion_10F_KSVZ_GUT": {
            "N_DW": N_DW,
            "E_over_N": _num(E_over_N, 8),
            "f_a_GeV": _num(f_a, 6),
            "SN1987A_safety_ratio": _num(f_a / 4.0e8, 4),
            "m_a_meV": _num(m_a_meV, 6),
            "g_agg_GeVinv": _num(g_agg, 5),
            "Omega_a_h2_preinfl_theta1_harmonic": _num(om_h2, 5),
        },
        "leptogenesis_WR_unflavored_benchmarks": {
            "M_WR_GeV": _num(M_WR, 6),
            "g_R": _num(g_R, 6),
            "hierarchical_M1_1e9_eta_B_with_WR": _num(eta_h, 5),
            "hierarchical_M1_1e9_eta_B_no_WR": _num(eta_h_nowr, 5),
            "hierarchical_Gamma_WR_contact_over_H_z1": _num(wr_h_c, 5),
            "hierarchical_Gamma_WR_eff_over_H_z1": _num(wr_h_eff, 5),
            "hierarchical_shortfall_no_WR": _num(ETA_B_OBS / eta_h_nowr, 4),
            "hierarchical_incremental_WR_factor": _num(eta_h_nowr / eta_h, 4),
            "hierarchical_total_shortfall_vs_Planck": _num(ETA_B_OBS / eta_h, 4),
            "quasidegen_M1_6e7_Gamma_WR_contact_over_H_z1": _num(wr_r_c, 5),
            "quasidegen_M1_6e7_Gamma_WR_eff_over_H_z1": _num(wr_r_eff, 5),
            "quasidegen_WR_penalty": _num(eta_unit_nowr / eta_unit, 5),
            "quasidegen_symmetric_eps_req_for_Planck": _num(eps_req, 5),
        },
    }


def main():
    print("=== FLAGSHIP MASTER PAPER STANDALONE VERIFICATION ===")
    pC = verify_pillar_C_dynamical_h15_and_unification()
    pA = verify_pillar_A_master_kernel_and_spin2(pC["unif_D1_lg9p45"]["MX_GeV"])
    print(f"  [Pillar A] winding={pA['f_WH_winding_R50']:.12f}, cW={pA['BGKM_WH_cW']}, cR={pA['BGKM_WH_cR']}, "
          f"diffeo={pA['diffeo_invariance_err']:.2e}, GR_exch={pA['gr_conserved_source_exchange_rel_err']:.2e}, "
          f"erf_err={pA['newtonian_erf_max_rel_err']:.2e}, EW_ratio={pA['eot_wash_GUT_length_scale_ratio']:.2e}x")
    pB = verify_pillar_B_fuzzy_horizon_uv2d()
    print(f"  [Pillar B] (1+1)xS^2_N d_s: N=10 peak={pB['fuzzy_horizon_ds_flow'][0]['ds_4D_plateau_peak']:.5f} -> "
          f"N=200 peak={pB['fuzzy_horizon_ds_flow'][-1]['ds_4D_plateau_peak']:.5f}")
    print(f"  [Pillar C] H_15 Li(1974) global vac: Goldstones={pC['H15_T15_vacuum']['n_goldstones']}, "
          f"u2_211={pC['H15_T15_vacuum']['stratum_211_u2_vieta']:.2f}, "
          f"D1: MC={pC['unif_D1_lg9p45']['MC_GeV']:.2e}, MX={pC['unif_D1_lg9p45']['MX_GeV']:.2e}, "
          f"tau_p={pC['unif_D1_lg9p45']['tau_p_over_SK']:.1f}x SK / {pC['unif_D1_lg9p45']['tau_p_over_HK10']:.1f}x HK10, "
          f"min_lSM={pC['unif_D1_lg9p45']['min_lam_SM']:+.5f}")
    pD = verify_pillar_D_geom_fd_and_rational_demo()
    print(f"  [Pillar D] Quartic FD toy mu2_err={pD['geom_FD_mu2_rel_err']:.2e}, lam_err={pD['geom_FD_lam_rel_err']:.2e}, "
          f"Xi={pD['geom_FD_Xi_geom']:.4f}")
    pE = verify_pillar_E_axion_and_leptogenesis(pC["unif_10F_KSVZ_lg9p40"])
    ax = pE["axion_10F_KSVZ_GUT"]; lp = pE["leptogenesis_WR_unflavored_benchmarks"]
    print(f"  [Pillar E] PQ-10F Axion: N_DW={ax['N_DW']}, E/N={ax['E_over_N']:.4f}, f_a={ax['f_a_GeV']:.2e} ({ax['SN1987A_safety_ratio']:.2f}x SN87A), "
          f"m_a={ax['m_a_meV']:.3f} meV | Lepto: hier {lp['hierarchical_shortfall_no_WR']:.1f}x DI x {lp['hierarchical_incremental_WR_factor']:.2f}x WR = "
          f"{lp['hierarchical_total_shortfall_vs_Planck']:.1f}x low vs QD WR_pen={lp['quasidegen_WR_penalty']:.4f}x")

    payload = {
        "schema_version": "flagship_master_v2",
        "pillar_A_master_kernel_and_spin2": pA,
        "pillar_B_fuzzy_horizon_uv2d": pB,
        "pillar_C_dynamical_h15_and_unification": pC,
        "pillar_D_geom_fd_and_rational_demo": pD,
        "pillar_E_axion_and_leptogenesis": pE,
        "all_checks_passed": True,
    }
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
