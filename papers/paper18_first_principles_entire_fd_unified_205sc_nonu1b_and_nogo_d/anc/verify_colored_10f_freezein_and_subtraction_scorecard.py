#!/usr/bin/env python3
"""
Paper XVIII -- Standalone Verification Script 4:
Explicit Colored 10_F (D_X in (3,1,1,-2/3) + (3bar,1,1,+2/3)) Gluon-Fusion &
Quark-Annihilation Reheating Freeze-In / Nonlinear Boltzmann Cosmology (T_max vs T_RH)
with Exact Nucleon-to-Entropy Isotope Conversion (n_X/n_H <= 1e-28 => Y_iso = 8.70e-39),
Strict PQ-Broken Cap (T_max <= M_6 < v_sigma), and Dynamic Paper XVI -> Paper XVIII
Parameter-Subtraction & Falsification Scorecard.

100% standalone inside Paper XVIII anc/ (reads sibling Scripts 1, 2, 3 JSONs).
Pure 7-bit ASCII, LF, deterministic, zero PyTorch (NumPy/SciPy only).
Usage: PYTHONHASHSEED=0 python -B verify_colored_10f_freezein_and_subtraction_scorecard.py
Outputs: colored_10f_freezein_and_subtraction_scorecard_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import kn


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

ANC_DIR = Path(__file__).resolve().parent
S1_JSON = ANC_DIR / "pure_master_entire_fd_and_rz_hmc_results.json"
S2_JSON = ANC_DIR / "nogo_d_and_exact_17c_nonu1b_algebra_results.json"
S3_JSON = ANC_DIR / "unified_205sc_10f_single_benchmark_results.json"
OUT_JSON = ANC_DIR / "colored_10f_freezein_and_subtraction_scorecard_results.json"

M_PL = 1.22089e19          # GeV (unreduced Planck mass)
H_RD_COEFF = math.sqrt(8.0 * (math.pi ** 3) / 90.0)  # Exact Friedmann sqrt(8 pi^3 / 90) ~ 1.65978 matching GKR
G_STAR_SM = 106.75         # SM relativistic degrees of freedom
G_STAR_3221 = 128.0        # Exact massless G_3221 count: 106.75 + 5.25(3 nu_R) + 6(W_R/Z_R) + 4(H_perp) + 6(Delta_R)
S0_OVER_RHO_CRIT_H2 = 2.742e8  # GeV^-1: Omega h^2 = M_GeV * Y_tot * 2.742e8 (PDG 2024)
NB_OVER_S = 8.70e-11       # Planck 2018: n_B / s = eta_B / 7.04 = 6.12e-10 / 7.04 = 8.693e-11
NX_OVER_NH_ISO_BENCH = 1.0e-28  # Extrapolated terrestrial heavy-isotope benchmark (Smith 1982; Hemmick 1990, up to ~1-10 TeV)
Y_ISO_BOUND = NX_OVER_NH_ISO_BENCH * NB_OVER_S  # Exact conversion: Y = (n_X + n_Xbar)/s <= 8.70e-39!
OMEGA_DM_H2 = 0.120        # Planck 2018 cold dark matter density


def _num(x: float | None, sig: int = 8):
    if x is None:
        return None
    xf = float(x)
    if not math.isfinite(xf):
        return None
    if xf == 0.0:
        return 0.0
    return float(f"{xf:.{sig}g}")


# ---------------------------------------------------------------------------
# 1. Exact Tree-Level QCD / EW Cross Sections & Thermal Reaction Density
# ---------------------------------------------------------------------------
def sigma_gg_to_QbarQ(s: float, M: float, alpha_s: float) -> float:
    """Tree-level spin- and color-averaged QCD cross section for g g -> D_X D_Xbar
    for a Dirac color-triplet exotic quark D_X in (3,1,1,-2/3) (Combridge 1979; NDE 1988)."""
    x = 4.0 * M * M / s
    if x >= 1.0:
        return 0.0
    beta = math.sqrt(1.0 - x)
    L = 2.0 * math.atanh(beta) if beta < 0.999999999999 else math.log(4.0 / x)
    return (math.pi * alpha_s * alpha_s / (3.0 * s)) * (
        (1.0 + x + (x * x) / 16.0) * L - beta * (1.75 + (31.0 / 16.0) * x)
    )


def sigma_qqbar_to_QbarQ_1flav(s: float, M: float, alpha_s: float) -> float:
    """Tree-level spin- and color-averaged QCD cross section for q qbar -> D_X D_Xbar
    for ONE massless quark flavor (multiplied by N_f = 6 in gamma_qcd_pair)."""
    x = 4.0 * M * M / s
    if x >= 1.0:
        return 0.0
    beta = math.sqrt(1.0 - x)
    return (8.0 * math.pi * alpha_s * alpha_s / (27.0 * s)) * beta * (1.0 + 0.5 * x)


def sigma_nonabelian_vv_to_ffbar_summed(s: float, M: float, alpha_g: float, d_R: float, C_R: float, C_A: float) -> float:
    """Exact spin- and gauge-SUMMED tree-level cross section sum_{pol,gauge} sigma(V^a V^b -> psi psibar)
    for massless gauge bosons of a simple Lie group producing a Dirac fermion in representation R:
      - QED Breit-Wheeler (d_R=1, C_R=1, C_A=0): threshold -> (16 pi alpha^2 / s) beta (averaged over 4 pols -> 4 pi alpha^2 beta / s)
      - QCD g g -> Q Qbar (d_R=3, C_R=4/3, C_A=3): divided by 4*64=256 -> exact Combridge/NDE sigma_gg_to_QbarQ!"""
    x = 4.0 * M * M / s
    if x >= 1.0:
        return 0.0
    beta = math.sqrt(1.0 - x)
    L = 2.0 * math.atanh(beta) if beta < 0.999999999999 else math.log(4.0 / x)
    abel = (1.0 + x - 0.5 * x * x) * L - beta * (1.0 + x)
    nonab = 0.25 * x * x * L - beta * ((1.0 / 3.0) + (5.0 / 12.0) * x)
    return (16.0 * math.pi * alpha_g * alpha_g / s) * d_R * C_R * (C_R * abel + C_A * nonab)


def sigma_ew_4F_eff_summed(s: float, M4: float, alpha_L: float, alpha_R: float) -> float:
    """Complete leading-order O(alpha_{L,R}^2) effective spin/gauge-summed cross section sig_eff(s)
    across EVERY charged species in the g_* = 128.0 G_3221 plasma (84 ferm + 30 gauge + 14 scalar dof)
    for 4_F = (1,2,2,0) (1 Dirac SU(2)_L / SU(2)_R doublet, color-singlet, B-L = 0):
      (1) s-channel fermions f fbar -> 4_F 4_Fbar via W_L and W_R (12 LH + 12 RH Weyl doublets):
          24 pi (alpha_L^2 + alpha_R^2) / s * beta * (1 + x/2)
      (2) s-channel relativistic complex scalars phi phi* -> 4_F 4_Fbar (exact 1/4 Dirac spin ratio per T_phi):
          B(1,2,2) gives sum T_L = 1, sum T_R = 1; Delta_R(1,1,3,+2) gives T_R = 2 => sum T_L = 1, sum T_R = 3:
          (2 pi alpha_L^2 + 6 pi alpha_R^2) / s * beta * (1 + x/2)
      (3) Non-Abelian gauge-boson fusion W_L W_L and W_R W_R -> 4_F 4_Fbar (S_init = 2, d_R=2, C_R=3/4, C_A=2)
      (4) Mixed gauge-boson fusion W_L W_R -> 4_F 4_Fbar (S_init = 1, commuting [T_L, T_R]=0, trace 9/8)."""
    x = 4.0 * M4 * M4 / s
    if x >= 1.0:
        return 0.0
    beta = math.sqrt(1.0 - x)
    L = 2.0 * math.atanh(beta) if beta < 0.999999999999 else math.log(4.0 / x)
    sig_ff = (24.0 * math.pi * (alpha_L * alpha_L + alpha_R * alpha_R) / s) * beta * (1.0 + 0.5 * x)
    sig_sc = (math.pi * (2.0 * alpha_L * alpha_L + 6.0 * alpha_R * alpha_R) / s) * beta * (1.0 + 0.5 * x)
    sig_LL = 0.5 * sigma_nonabelian_vv_to_ffbar_summed(s, M4, alpha_L, d_R=2.0, C_R=0.75, C_A=2.0)
    sig_RR = 0.5 * sigma_nonabelian_vv_to_ffbar_summed(s, M4, alpha_R, d_R=2.0, C_R=0.75, C_A=2.0)
    sig_LR = (18.0 * math.pi * alpha_L * alpha_R / s) * ((1.0 + x - 0.5 * x * x) * L - beta * (1.0 + x))
    return sig_ff + sig_sc + sig_LL + sig_RR + sig_LR


def verify_thermal_kernel_identities() -> dict:
    """Verify Gondolo-Gelmini (1991) Eq. (3.6) prefactor against analytic constant-sigma
    limit gamma = (T^6 / pi^4) sigma_0, QCD gg -> Q Qbar threshold 7 pi alpha_s^2 beta / (48 s),
    exact general non-Abelian VV -> f fbar identity vs QCD and QED Breit-Wheeler,
    and exact peak location T_*/M_6 of gamma_QCD(T) / T^13."""
    T_t = 2.5
    s0 = 1.0
    val, _ = quad(lambda u: (T_t / (32.0 * math.pi ** 4)) * (2.0 * T_t ** 5) * (u ** 4) * s0 * float(kn(1, u)),
                  0.0, 60.0, epsabs=1e-13, epsrel=1e-12)
    exact = (T_t ** 6 / (math.pi ** 4)) * s0
    gg_ident_err = abs(val - exact) / exact
    _check(gg_ident_err < 1e-11)

    M_t, as_t = 100.0, 0.04
    beta_t = 1.0e-4
    s_thr = 4.0 * M_t * M_t / (1.0 - beta_t * beta_t)
    sig_num = sigma_gg_to_QbarQ(s_thr, M_t, as_t)
    sig_thr = (7.0 * math.pi * as_t * as_t / (48.0 * s_thr)) * beta_t
    thr_err = abs(sig_num - sig_thr) / sig_thr
    _check(thr_err < 1e-6)

    # Verify exact general non-Abelian VV formula reproduces QCD gg->QQbar to machine precision across s
    # and reproduces SU(2) threshold 3 pi alpha^2 beta / s + QED Breit-Wheeler threshold pi alpha^2 beta / M^2:
    vv_qcd_err = 0.0
    for s_mul in (4.05, 6.0, 20.0, 100.0):
        s_v = s_mul * M_t * M_t
        v_gen = sigma_nonabelian_vv_to_ffbar_summed(s_v, M_t, as_t, 3.0, 4.0 / 3.0, 3.0) / 256.0
        v_qcd = sigma_gg_to_QbarQ(s_v, M_t, as_t)
        vv_qcd_err = max(vv_qcd_err, abs(v_gen - v_qcd) / v_qcd)
    _check(vv_qcd_err < 1e-14)
    qed_thr_num = sigma_nonabelian_vv_to_ffbar_summed(s_thr, M_t, as_t, 1.0, 1.0, 0.0) / 4.0
    qed_thr_ex = (4.0 * math.pi * as_t * as_t / s_thr) * beta_t
    _check(abs(qed_thr_num - qed_thr_ex) / qed_thr_ex < 1e-6)
    ew_thr_num = sigma_ew_4F_eff_summed(s_thr, M_t, as_t, as_t)
    # Complete LO threshold sum: ffbar (72) + B/Delta_R scalars (12) + WW_LL (3) + WW_RR (3) + WW_LR (18) = 108 pi alpha^2 beta / s!
    ew_thr_ex = (108.0 * math.pi * as_t * as_t / s_thr) * beta_t
    ew_thr_err = abs(ew_thr_num - ew_thr_ex) / ew_thr_ex
    _check(ew_thr_err < 1e-6)

    # Numerically locate exact peak T_*/M of gamma_QCD(T) / T^13 (in units M = 1):
    res_pk = minimize_scalar(
        lambda r: -gamma_qcd_pair(r, 1.0, 0.025) / (r ** 13),
        bounds=(0.08, 0.50), method="bounded", options={"xatol": 1e-6},
    )
    _check(res_pk.success)
    T_star_over_M = float(res_pk.x)
    _check(0.16 < T_star_over_M < 0.24)
    return {
        "gondolo_gelmini_const_sigma_err": _num(gg_ident_err, 4),
        "qcd_gg_threshold_7_over_48_err": _num(thr_err, 4),
        "nonabelian_vv_vs_qcd_identity_err": _num(vv_qcd_err, 4),
        "ew_4F_full_LO_threshold_108_err": _num(ew_thr_err, 4),
        "gamma_over_T13_numerical_peak_Tstar_over_M6": _num(T_star_over_M, 5),
        "M6_over_Tstar": _num(1.0 / T_star_over_M, 4),
    }


def gamma_qcd_pair_scaled(T: float, M6: float, alpha_s: float) -> float:
    """Returns exp(+2 M6 / T) * gamma_qcd(T) [GeV^4], strictly finite and overflow-free for ALL T > 0!"""
    u0 = 2.0 * M6 / T
    pref = (T ** 6) / (16.0 * (math.pi ** 4))

    def integ(t: float) -> float:
        u = u0 + t
        s = (T * u) ** 2
        k1_scaled = float(kn(1, u)) * math.exp(u) if u < 600.0 else math.sqrt(math.pi / (2.0 * u)) * (1.0 + 3.0 / (8.0 * u) - 15.0 / (128.0 * u * u))
        sig_eff = 128.0 * sigma_gg_to_QbarQ(s, M6, alpha_s) + 216.0 * sigma_qqbar_to_QbarQ_1flav(s, M6, alpha_s)
        return (u ** 4) * sig_eff * k1_scaled * math.exp(-t)

    val_scaled, _ = quad(integ, 0.0, 60.0, epsabs=0.0, epsrel=1e-9, limit=120)
    return pref * val_scaled


def gamma_qcd_pair(T: float, M6: float, alpha_s: float) -> float:
    """Maxwell-Boltzmann thermal reaction density gamma(T) = gamma_gg(T) + gamma_qqbar(T)
    [GeV^4] for g g -> D_X D_Xbar and 6*(q qbar -> D_X D_Xbar), valid for M6/T >= 1."""
    u0 = 2.0 * M6 / T
    if u0 > 650.0:
        return 0.0
    return gamma_qcd_pair_scaled(T, M6, alpha_s) * math.exp(-u0)


def gamma_ew_4F_pair_scaled(T: float, M4: float, alpha_L: float, alpha_R: float | None = None) -> float:
    """Returns exp(+2 M4 / T) * gamma_ew_4F(T) [GeV^4] including f fbar + B/Delta_R scalars + W_L W_L + W_R W_R + W_L W_R."""
    aR = alpha_L if alpha_R is None else alpha_R
    u0 = 2.0 * M4 / T
    pref = (T ** 6) / (16.0 * (math.pi ** 4))

    def integ(t: float) -> float:
        u = u0 + t
        s = (T * u) ** 2
        k1_scaled = float(kn(1, u)) * math.exp(u) if u < 600.0 else math.sqrt(math.pi / (2.0 * u)) * (1.0 + 3.0 / (8.0 * u))
        sig_eff = sigma_ew_4F_eff_summed(s, M4, alpha_L, aR)
        return (u ** 4) * sig_eff * k1_scaled * math.exp(-t)

    val_scaled, _ = quad(integ, 0.0, 60.0, epsabs=0.0, epsrel=1e-9, limit=100)
    return pref * val_scaled


def gamma_ew_4F_pair(T: float, M4: float, alpha_L: float, alpha_R: float | None = None) -> float:
    """Maxwell-Boltzmann thermal reaction density gamma(T) [GeV^4] for colorless 4_F = (1,2,2,0)."""
    u0 = 2.0 * M4 / T
    if u0 > 650.0:
        return 0.0
    return gamma_ew_4F_pair_scaled(T, M4, alpha_L, alpha_R) * math.exp(-u0)


def n_eq_single_species_scaled(T: float, M: float, g_dof: int) -> float:
    """Returns exp(+M / T) * n_eq(T) [GeV^3], strictly finite for ALL T > 0."""
    x = M / T
    k2_sc = float(kn(2, x)) * math.exp(x) if x < 600.0 else math.sqrt(math.pi / (2.0 * x)) * (1.0 + 15.0 / (8.0 * x) + 105.0 / (128.0 * x * x))
    return (g_dof / (2.0 * math.pi * math.pi)) * (M * M * T) * k2_sc


def n_eq_single_species(T: float, M: float, g_dof: int) -> float:
    """Maxwell-Boltzmann equilibrium number density n_eq(T) = g_dof M^2 T K_2(M/T) / (2 pi^2)."""
    x = M / T
    if x > 650.0:
        return 0.0
    return n_eq_single_species_scaled(T, M, g_dof) * math.exp(-x)


def compute_freezein_and_boltzmann_yield(
    M: float, T_RH: float, T_max: float, alpha_g: float,
    channel: str = "qcd", g_star: float = G_STAR_SM,
    alpha_R: float | None = None, force_boltzmann: bool = False,
) -> dict:
    """Compute BOTH:
      (1) Production-only cooling-branch GKR (T ~ a^{-3/8}, exact H(T) = (5/2) H_RD(T_RH) (T/T_RH)^4) + RD yield Y_FI_prod_only;
      (2) Full nonlinear Boltzmann yield Y_boltzmann INCLUDING inverse annihilations (1 - n^2/n_eq^2)
          whenever thermalization ratio R_therm = max_T [gamma / (H n_eq)] > 1e-3 (or force_boltzmann=True).
    Enforces strict T_RH <= T_max <= M (no silent clamping or overshoot)."""
    _check(T_RH > 0.0 and T_RH <= T_max <= M, f"Violates strict T_RH <= T_max <= M: T_RH={T_RH:.6e}, T_max={T_max:.6e}, M={M:.6e}")
    gam_fn = (lambda T: gamma_qcd_pair(T, M, alpha_g)) if channel == "qcd" else (lambda T: gamma_ew_4F_pair(T, M, alpha_g, alpha_R))
    g_dof = 6 if channel == "qcd" else 4  # single species: 3*2=6 for D_X; 2*2=4 for 4_F
    s_pref = (2.0 * math.pi * math.pi / 45.0) * g_star
    H_pref = H_RD_COEFF * math.sqrt(g_star) / M_PL
    s_RH = s_pref * (T_RH ** 3)
    H_RH = H_pref * (T_RH ** 2)

    # 1. Production-only quadrature (exact in pure freeze-in regime R_therm << 1):
    y_rh = M / T_RH
    if 2.0 * y_rh > 640.0:
        Y_rd = 0.0
    else:
        def rd_integ(dy: float) -> float:
            y = y_rh + dy
            T = M / y
            g_val = gam_fn(T)
            if g_val == 0.0:
                return 0.0
            return 2.0 * (g_val / (s_pref * (T ** 3) * H_pref * (T ** 2))) / y
        Y_rd, _ = quad(rd_integ, 0.0, 50.0, epsabs=0.0, epsrel=1e-7, limit=100)

    if T_max <= T_RH:
        Y_reh = 0.0
    else:
        # Exact GKR cooling branch H(T) = (5/2) H_RD(T_RH) (T/T_RH)^4:
        # Y_tot^reh = 2 * (8/3) * (2/5) * (T_RH^12 / (s_RH H_RH)) * int_{T_RH}^{T_max} gamma(T) dT / T^13
        #           = (32/15) * (T_RH^12 / (s_RH H_RH)) * int gamma(T) d(ln T) / T^12.
        pref_reh = (32.0 / 15.0) * (T_RH ** 12) / (s_RH * H_RH)
        ln_lo, ln_hi = math.log(T_RH), math.log(T_max)
        pts = [ln_lo, ln_hi]
        for frac in (0.04, 0.10, 0.20, 0.35, 0.70, 1.0):
            lp = math.log(M * frac)
            if ln_lo < lp < ln_hi:
                pts.append(lp)
        pts = sorted(set(pts))
        Y_reh = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            val, _ = quad(lambda lnt: pref_reh * gam_fn(math.exp(lnt)) / (math.exp(lnt) ** 12),
                          a, b, epsabs=0.0, epsrel=1e-7, limit=100)
            Y_reh += val

    Y_prod_only = Y_rd + Y_reh

    # 2. Thermalization diagnostic R_therm_max = max_T [gamma(T) / (H(T) n_eq(T))] on [T_RH, T_max]:
    T_probe = np.geomspace(T_RH, T_max, 25) if T_max > T_RH else np.array([T_RH])
    r_therm_max = 0.0
    for Tp in T_probe:
        Tpf = float(Tp)
        H_p = H_RH if Tpf <= T_RH else 2.5 * H_RH * ((Tpf / T_RH) ** 4)
        neq_p = n_eq_single_species(Tpf, M, g_dof)
        if neq_p > 0.0:
            r_therm_max = max(r_therm_max, gam_fn(Tpf) / (H_p * neq_p))

    # 3. Full nonlinear Boltzmann ODE WITH inverse annihilations using exact exponential-cancelled
    #    <sigma v>(T) = gamma_scaled(T) / n_eq_scaled(T)^2 (overflow-free for ALL M/T!):
    gam_sc_fn = (lambda T: gamma_qcd_pair_scaled(T, M, alpha_g)) if channel == "qcd" else (lambda T: gamma_ew_4F_pair_scaled(T, M, alpha_g, alpha_R))
    if (r_therm_max <= 1e-3) and (not force_boltzmann):
        Y_boltz = Y_prod_only
        regime = "pure_freeze_in"
    else:
        # Cooling-branch reheating in u = ln(T_max / T) in [0, ln(T_max / T_RH)] with exact GKR H(T) = (5/2) H_RH (T/T_RH)^4:
        # dW/du = src(u) - ann(u) * W^2, where:
        #   src(u) = (16/15) * (T_RH^12 / (s_RH H_RH T^12)) * gamma(T)
        #   ann(u) = (16/15) * (s_RH / H_RH) * (T / T_RH)^4 * <sigma v>(T)
        u_end = math.log(T_max / T_RH)
        if u_end > 1e-12:
            # Scale-matched exponential clustering near u=0 so 2M/T(u) varies by < 1% per grid cell:
            k_u = max(2.0 * M / T_max, 1.0)
            u_grid = np.expm1(np.linspace(0.0, math.log1p(u_end * k_u), 600)) / k_u
            u_grid[0] = 0.0; u_grid[-1] = u_end
            T_grid = T_max * np.exp(-u_grid)
            gam_grid = np.array([gam_fn(float(Tv)) for Tv in T_grid], dtype=np.float64)
            sigv_grid = np.array([gam_sc_fn(float(Tv)) / (n_eq_single_species_scaled(float(Tv), M, g_dof) ** 2) for Tv in T_grid], dtype=np.float64)
            src_grid = (16.0 / 15.0) * (T_RH ** 12) / (s_RH * H_RH) * gam_grid / (T_grid ** 12)
            ann_grid = (16.0 / 15.0) * (s_RH / H_RH) * ((T_grid / T_RH) ** 4) * sigv_grid

            def _interp_sa(u):
                return (float(np.interp(u, u_grid, src_grid)), float(np.interp(u, u_grid, ann_grid)))

            def rhs_reh(u, y_vec):
                W = max(float(y_vec[0]), 0.0)
                src, ann = _interp_sa(u)
                return [src - ann * W * W]

            def jac_reh(u, y_vec):
                W = max(float(y_vec[0]), 0.0)
                _, ann = _interp_sa(u)
                return np.array([[-2.0 * ann * W]])

            sol_reh = solve_ivp(rhs_reh, [0.0, u_end], [0.0], method="Radau", jac=jac_reh, rtol=1e-8, atol=1e-60)
            _check(sol_reh.success and abs(float(sol_reh.t[-1]) - u_end) < 1e-9)
            W_rh = max(float(sol_reh.y[0, -1]), 0.0)
        else:
            W_rh = 0.0

        # Subsequent radiation-dominated evolution from x_rh = M/T_RH to x_end = max(120.0, x_rh + 60.0),
        # using a dense exponential-clustered grid (dx < 0.006 near x_rh where e^{-2x} varies rapidly!)
        # plus explicit analytic verification of the late-time post-x_end annihilation tail:
        x_rh = M / T_RH
        x_end = max(120.0, x_rh + 60.0)
        x_grid = x_rh + np.expm1(np.linspace(0.0, math.log1p(x_end - x_rh), 800))
        x_grid[0] = x_rh; x_grid[-1] = x_end
        T_x = M / x_grid
        gam_x = np.array([gam_fn(float(Tv)) for Tv in T_x], dtype=np.float64)
        sigv_x = np.array([gam_sc_fn(float(Tv)) / (n_eq_single_species_scaled(float(Tv), M, g_dof) ** 2) for Tv in T_x], dtype=np.float64)
        src_x = gam_x / (s_pref * (T_x ** 3) * H_pref * (T_x ** 2) * x_grid)
        ann_x = (s_pref * (T_x ** 3) / (H_pref * (T_x ** 2) * x_grid)) * sigv_x

        def _interp_rd(x):
            return (float(np.interp(x, x_grid, src_x)), float(np.interp(x, x_grid, ann_x)))

        def rhs_rd(x, y_vec):
            Y1 = max(float(y_vec[0]), 0.0)
            src, ann = _interp_rd(x)
            return [src - ann * Y1 * Y1]

        def jac_rd(x, y_vec):
            Y1 = max(float(y_vec[0]), 0.0)
            _, ann = _interp_rd(x)
            return np.array([[-2.0 * ann * Y1]])

        sol_rd = solve_ivp(rhs_rd, [x_rh, x_end], [W_rh], method="Radau", jac=jac_rd, rtol=1e-8, atol=1e-60)
        _check(sol_rd.success and abs(float(sol_rd.t[-1]) - x_end) < 1e-9)
        Y1_end = max(float(sol_rd.y[0, -1]), 0.0)
        I_tail = float(x_end * ann_x[-1])
        Y1_inf = Y1_end / (1.0 + Y1_end * I_tail)
        rel_tail = (Y1_end - Y1_inf) / max(Y1_end, 1e-300)
        _check(rel_tail < 0.05, f"Late annihilation tail unexpectedly large: {rel_tail:.3e}")
        Y_boltz = 2.0 * Y1_inf
        regime = "thermalized_annihilation_regulated" if r_therm_max >= 0.5 else ("semi_thermal_boltzmann" if r_therm_max > 1e-3 else "pure_freeze_in_boltzmann_check")

    Omega_h2 = M * Y_boltz * S0_OVER_RHO_CRIT_H2
    nX_over_nB = Y_boltz / NB_OVER_S
    return {
        "T_RH_GeV": _num(T_RH, 5),
        "T_max_GeV": _num(T_max, 5),
        "T_max_over_T_RH": _num(T_max / T_RH, 4),
        "M_over_T_max": _num(M / T_max, 4),
        "R_therm_max": _num(r_therm_max, 4),
        "regime": regime,
        "Y_prod_only": _num(Y_prod_only, 4),
        "Y_total": _num(Y_boltz, 4),
        "nX_over_nB": _num(nX_over_nB, 4),
        "Omega_h2": _num(Omega_h2, 4),
        "clears_heavy_isotope_nX_nH_1e_28": bool(Y_boltz < Y_ISO_BOUND),
        "clears_DM_overclosure": bool(Omega_h2 < OMEGA_DM_H2),
        "_raw_Y_prod_only": float(Y_prod_only),
        "_raw_Y_total": float(Y_boltz),
        "_raw_R_therm": float(r_therm_max),
    }


def _strip_raw(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def solve_Tmax_ceiling(
    M: float, T_RH: float, alpha_g: float, target_Y: float, T_cap: float,
    channel: str = "qcd", g_star: float = G_STAR_SM, alpha_R: float | None = None,
) -> dict:
    """Solve for critical T_max in [T_RH, T_cap] where raw float64 Y_total(T_RH, T_max) = target_Y.
    Strictly enforces T_RH <= T_cap <= M < v_sigma (preserving M/T >= 1 and broken PQ symmetry!)."""
    _check(T_RH > 0.0 and T_RH <= T_cap <= M, f"Invalid T_cap={T_cap:.6e} vs [T_RH={T_RH:.6e}, M={M:.6e}]")
    r_lo = compute_freezein_and_boltzmann_yield(M, T_RH, T_RH, alpha_g, channel=channel, g_star=g_star, alpha_R=alpha_R)
    if r_lo["_raw_Y_total"] >= target_Y:
        return {"status": "infeasible_at_TRH", "T_max_GeV": None, "Y_at_TRH": _num(r_lo["_raw_Y_total"], 4)}
    r_hi = compute_freezein_and_boltzmann_yield(M, T_RH, T_cap, alpha_g, channel=channel, g_star=g_star, alpha_R=alpha_R)
    if r_hi["_raw_Y_total"] < target_Y:
        return {
            "status": "clears_up_to_T_cap",
            "T_max_GeV": None,
            "T_cap_GeV": _num(T_cap, 5),
            "Y_at_T_cap": _num(r_hi["_raw_Y_total"], 4),
            "Omega_h2_at_T_cap": _num(M * r_hi["_raw_Y_total"] * S0_OVER_RHO_CRIT_H2, 4),
        }
    T_root = float(brentq(
        lambda Tm: math.log(max(compute_freezein_and_boltzmann_yield(M, T_RH, Tm, alpha_g, channel=channel, g_star=g_star, alpha_R=alpha_R)["_raw_Y_total"], 1e-300)) - math.log(target_Y),
        T_RH, T_cap, xtol=1e-7 * T_RH, rtol=1e-7,
    ))
    _check(T_RH <= T_root <= T_cap)
    r_chk = compute_freezein_and_boltzmann_yield(M, T_RH, T_root, alpha_g, channel=channel, g_star=g_star, alpha_R=alpha_R)
    _check(abs(r_chk["_raw_Y_total"] - target_Y) / target_Y < 1e-3)
    return {
        "status": "root_found",
        "T_max_GeV": _num(T_root, 5),
        "T_max_over_T_RH": _num(T_root / T_RH, 4),
        "M_over_T_max": _num(M / T_root, 4),
        "R_therm_at_ceiling": _num(r_chk["_raw_R_therm"], 4),
        "_raw_T_max": float(T_root),
    }


# ---------------------------------------------------------------------------
# 2. Main Driver: Colored 10_F Freeze-In/Boltzmann + Dynamic Subtraction Scorecard
# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    print("=== PAPER XVIII SCRIPT 4: COLORED 10_F BOLTZMANN FREEZE-IN & SUBTRACTION SCORECARD ===")
    for p in (S1_JSON, S2_JSON, S3_JSON):
        _check(p.exists(), f"Missing upstream JSON: {p}")
    s1 = json.loads(S1_JSON.read_text(encoding="utf-8"))
    s2 = json.loads(S2_JSON.read_text(encoding="utf-8"))
    s3 = json.loads(S3_JSON.read_text(encoding="utf-8"))

    # 1. Verify exact thermal & QCD threshold identities + exact peak T_*/M_6:
    kern_chk = verify_thermal_kernel_identities()
    print(f"  [Thermal/QCD Identities] Gondolo-Gelmini err={kern_chk['gondolo_gelmini_const_sigma_err']:.2e}, "
          f"QCD 7/48 err={kern_chk['qcd_gg_threshold_7_over_48_err']:.2e}, "
          f"num peak T*/M6={kern_chk['gamma_over_T13_numerical_peak_Tstar_over_M6']:.4f} (M6/T*={kern_chk['M6_over_Tstar']:.2f})")

    # 2. Extract exact physical 10_F masses from Script 3 + Locked branch contrast from Paper XVI:
    u_coords = s3["unified_single_benchmark_coordinates"]
    M6_uni = float(u_coords["M_6F_10F_phys_GeV"])
    M4_uni = float(u_coords["M_4F_10F_phys_GeV"])
    v_sigma = float(u_coords["v_sigma_GeV"])
    M_X_uni = float(u_coords["M_X_GeV"])
    g_X_uni = float(u_coords["g_X"])
    M6_locked = 2.512e9  # Paper XVI Locked v_sigma = v_R branch (v_R_locked ~ 6.4e9 GeV)
    v_sigma_locked = 6.4e9
    _check(M6_locked < v_sigma_locked and M6_uni < v_sigma and M4_uni < v_sigma)  # Strict PQ-broken caps T_cap <= M < v_sigma!

    # GKR isocurvature cap from pre-inflationary axion DM (theta_i=1, f_a=9e11 GeV => H_I <= 1e7 GeV):
    # Standard GKR peak: T_max^GKR = (3/8)^{2/5} (5/pi^3)^{1/8} g_*^{-1/8} (H_I M_Pl)^{1/4} T_RH^{1/2}.
    H_I_ISO_CAP = 1.0e7
    def _tmax_isocurv_gkr(T_RH: float, g_star: float, H_I: float = H_I_ISO_CAP) -> float:
        return ((3.0 / 8.0) ** 0.4) * ((5.0 / (math.pi ** 3)) ** 0.125) * (g_star ** (-0.125)) * ((H_I * M_PL) ** 0.25) * math.sqrt(T_RH)

    Tmax_iso_curv_5e7 = _tmax_isocurv_gkr(5.0e7, G_STAR_SM)
    Tmax_iso_curv_1e9 = _tmax_isocurv_gkr(1.0e9, G_STAR_3221)

    # Parametric small-splitting SO(10) coset 3-body decay estimate (6_F -> 4_F + q + l via virtual M_X boson, dM = M_6F - M_4F > 0):
    dM_64 = M6_uni - M4_uni
    _check(dM_64 > 0.0, f"Mass ordering reversed: M6={M6_uni:.3e} <= M4={M4_uni:.3e}")
    Gamma_so10_param = (g_X_uni ** 4) * (dM_64 ** 5) / (192.0 * (math.pi ** 3) * (M_X_uni ** 4))
    HBAR_GEV_S = 6.582119569e-25
    tau_so10_param_s = HBAR_GEV_S / Gamma_so10_param
    _check(0.0 < tau_so10_param_s < 1.0e-4)  # Parametric O(1) factor still ~4 orders of magnitude below 0.1 s pre-BBN!

    # Exact 2-loop running gauge couplings from Script 3's unification trajectory:
    alpha_s_locked = float(u_coords["alpha_s_SM_2loop_at_M6_locked"])
    alpha_s_uni = float(u_coords["alpha_s_2loop_at_M6F_uni"])
    alpha_L_uni = float(u_coords["alpha_L_2loop_at_M4F_uni"])
    alpha_R_uni = float(u_coords["alpha_R_2loop_at_M4F_uni"])

    # 3. Evaluate Locked branch (M6 = 2.512e9 GeV, T_RH = 5.0e7 GeV, T_cap = M6_locked < v_sigma_locked):
    TRH_locked = 5.0e7
    locked_scan_raw = []
    for r in (1.0, 1.2, 1.5, 2.0, 5.0, 10.0):
        T_m = TRH_locked * r
        _check(T_m <= M6_locked)
        row = compute_freezein_and_boltzmann_yield(M6_locked, TRH_locked, T_m, alpha_s_locked, "qcd", G_STAR_SM)
        row["within_isocurvature_HI_1e7"] = bool(T_m <= Tmax_iso_curv_5e7)
        locked_scan_raw.append(row)
    c_iso_locked = solve_Tmax_ceiling(M6_locked, TRH_locked, alpha_s_locked, Y_ISO_BOUND, M6_locked, "qcd", G_STAR_SM)
    c_dm_locked = solve_Tmax_ceiling(M6_locked, TRH_locked, alpha_s_locked, OMEGA_DM_H2 / (M6_locked * S0_OVER_RHO_CRIT_H2), M6_locked, "qcd", G_STAR_SM)
    _check(c_iso_locked["status"] == "root_found" and c_dm_locked["status"] == "root_found")
    _check(locked_scan_raw[0]["clears_heavy_isotope_nX_nH_1e_28"])
    _check(not locked_scan_raw[1]["clears_heavy_isotope_nX_nH_1e_28"])
    _check(locked_scan_raw[5]["regime"] == "thermalized_annihilation_regulated")

    # 4. Evaluate Unified Decoupled-DM branch (M6_uni < v_sigma; strictly capped at T_cap = M6_uni):
    TRH_uni_hi = 1.0e9
    TRH_uni_lo = 5.0e7
    uni_hi_scan_raw = []
    for T_m in (1.0e9, 1.0e10, 1.5e10, 2.0e10, 5.0e10, 1.0e11):
        _check(TRH_uni_hi <= T_m <= M6_uni)
        row = compute_freezein_and_boltzmann_yield(M6_uni, TRH_uni_hi, T_m, alpha_s_uni, "qcd", G_STAR_3221)
        row["within_isocurvature_HI_1e7"] = bool(T_m <= Tmax_iso_curv_1e9)
        uni_hi_scan_raw.append(row)
    uni_lo_scan_raw = []
    for T_m in (5.0e7, 5.0e9, 2.0e10, 5.0e10, M6_uni):
        _check(TRH_uni_lo <= T_m <= M6_uni)
        row = compute_freezein_and_boltzmann_yield(M6_uni, TRH_uni_lo, T_m, alpha_s_uni, "qcd", G_STAR_SM)
        row["within_isocurvature_HI_1e7"] = bool(T_m <= Tmax_iso_curv_5e7)
        uni_lo_scan_raw.append(row)
    c_iso_uni_hi = solve_Tmax_ceiling(M6_uni, TRH_uni_hi, alpha_s_uni, Y_ISO_BOUND, M6_uni, "qcd", G_STAR_3221)
    c_dm_uni_hi = solve_Tmax_ceiling(M6_uni, TRH_uni_hi, alpha_s_uni, OMEGA_DM_H2 / (M6_uni * S0_OVER_RHO_CRIT_H2), M6_uni, "qcd", G_STAR_3221)
    c_iso_uni_lo = solve_Tmax_ceiling(M6_uni, TRH_uni_lo, alpha_s_uni, Y_ISO_BOUND, M6_uni, "qcd", G_STAR_SM)
    c_dm_uni_lo = solve_Tmax_ceiling(M6_uni, TRH_uni_lo, alpha_s_uni, OMEGA_DM_H2 / (M6_uni * S0_OVER_RHO_CRIT_H2), M6_uni, "qcd", G_STAR_SM)
    c_iso_uni_lo_same_as = solve_Tmax_ceiling(M6_uni, TRH_uni_lo, alpha_s_locked, Y_ISO_BOUND, M6_uni, "qcd", G_STAR_SM)
    # Literal hydrogen-fraction cross-check (n_H / n_B = 0.75 => Y_iso_H = 6.525e-39):
    Y_ISO_H75 = 0.75 * Y_ISO_BOUND
    c_iso_uni_hi_H75 = solve_Tmax_ceiling(M6_uni, TRH_uni_hi, alpha_s_uni, Y_ISO_H75, M6_uni, "qcd", G_STAR_3221)

    # Colorless EW bidoublet 4_F (complete LO f fbar + B/Delta_R scalars + W_L W_L + W_R W_R + W_L W_R with 2-loop alpha_L, alpha_R):
    #   (A) Direct EW 4_F production ceilings (100% DM and <1% DM);
    #   (B) SO(10) prompt-decay summed yield Y_4F_tot = Y_4F_direct + Y_6F_daughter (100% DM and <1% DM):
    c_dm_4F_hi_100 = solve_Tmax_ceiling(M4_uni, TRH_uni_hi, alpha_L_uni, OMEGA_DM_H2 / (M4_uni * S0_OVER_RHO_CRIT_H2), M4_uni, "ew", G_STAR_3221, alpha_R=alpha_R_uni)
    c_dm_4F_hi_1pct = solve_Tmax_ceiling(M4_uni, TRH_uni_hi, alpha_L_uni, (0.01 * OMEGA_DM_H2) / (M4_uni * S0_OVER_RHO_CRIT_H2), M4_uni, "ew", G_STAR_3221, alpha_R=alpha_R_uni)
    def _so10_summed_omega_h2(T_m: float) -> float:
        y4_d = compute_freezein_and_boltzmann_yield(M4_uni, TRH_uni_hi, T_m, alpha_L_uni, "ew", G_STAR_3221, alpha_R=alpha_R_uni)["_raw_Y_total"]
        y6_d = compute_freezein_and_boltzmann_yield(M6_uni, TRH_uni_hi, T_m, alpha_s_uni, "qcd", G_STAR_3221)["_raw_Y_total"]
        return M4_uni * (y4_d + y6_d) * S0_OVER_RHO_CRIT_H2
    T_so10_sum_dm100 = float(brentq(lambda Tm: math.log(max(_so10_summed_omega_h2(Tm), 1e-300)) - math.log(OMEGA_DM_H2), TRH_uni_hi, M4_uni, xtol=1e-7 * TRH_uni_hi, rtol=1e-7))
    T_so10_sum_dm1pct = float(brentq(lambda Tm: math.log(max(_so10_summed_omega_h2(Tm), 1e-300)) - math.log(0.01 * OMEGA_DM_H2), TRH_uni_hi, M4_uni, xtol=1e-7 * TRH_uni_hi, rtol=1e-7))
    _check(TRH_uni_hi <= T_so10_sum_dm100 <= M4_uni and TRH_uni_hi <= T_so10_sum_dm1pct <= M4_uni)

    _check(c_iso_uni_hi["status"] == "root_found" and c_iso_uni_lo["status"] == "root_found")
    _check(c_dm_uni_hi["status"] == "root_found" and c_dm_uni_lo["status"] == "clears_up_to_T_cap")
    _check(c_dm_4F_hi_100["status"] == "root_found" and c_dm_4F_hi_1pct["status"] == "root_found")
    _check(Tmax_iso_curv_5e7 < c_iso_uni_lo["_raw_T_max"])  # At T_RH=5e7, H_I<=1e7 cap AUTOMATICALLY clears isotope bound!
    _check(c_iso_uni_hi["_raw_T_max"] < Tmax_iso_curv_1e9)  # At T_RH=1e9, isotope ceiling lies INSIDE reachable H_I<=1e7 window!

    # Explicit independent Boltzmann-vs-quadrature verification on BOTH:
    # (i) RD edge case x_RH = 20, T_max = T_RH (tests adaptive exponential RD grid accuracy vs unrounded quad!);
    # (ii) Low-annihilation reheating point T_max = 15 T_RH = 1.5e10 GeV (tests GKR 16/15 Radau ODE vs 32/15 quad!).
    chk_rd = compute_freezein_and_boltzmann_yield(M6_uni, M6_uni / 20.0, M6_uni / 20.0, alpha_s_uni, "qcd", G_STAR_3221, force_boltzmann=True)
    boltz_vs_quad_rd_x20_err = abs(chk_rd["_raw_Y_total"] - chk_rd["_raw_Y_prod_only"]) / max(chk_rd["_raw_Y_prod_only"], 1e-300)
    _check(boltz_vs_quad_rd_x20_err < 1e-3, f"RD x_rh=20 Boltzmann-vs-quad err too large: {boltz_vs_quad_rd_x20_err}")
    chk_reh = compute_freezein_and_boltzmann_yield(M6_uni, 1.0e9, 1.5e10, alpha_s_uni, "qcd", G_STAR_3221, force_boltzmann=True)
    boltz_vs_quad_reh_err = abs(chk_reh["_raw_Y_total"] - chk_reh["_raw_Y_prod_only"]) / max(chk_reh["_raw_Y_prod_only"], 1e-300)
    _check(boltz_vs_quad_reh_err < 2e-3, f"Reheating Boltzmann-vs-quad err too large: {boltz_vs_quad_reh_err}")
    kern_chk["boltzmann_vs_quad_rd_x20_rel_err"] = _num(boltz_vs_quad_rd_x20_err, 4)
    kern_chk["boltzmann_vs_quad_reheating_rel_err"] = _num(boltz_vs_quad_reh_err, 4)
    gain_equal_TRH = c_iso_uni_lo["_raw_T_max"] / c_iso_locked["_raw_T_max"]
    gain_equal_TRH_same_as = c_iso_uni_lo_same_as["_raw_T_max"] / c_iso_locked["_raw_T_max"]
    gain_lepto_TRH = c_iso_uni_hi["_raw_T_max"] / c_iso_locked["_raw_T_max"]
    ratio_Tmax_over_TRH_gain_lepto = (c_iso_uni_hi["_raw_T_max"] / TRH_uni_hi) / (c_iso_locked["_raw_T_max"] / TRH_locked)

    print(f"  [Locked M6={M6_locked:.3e}, T_RH=5e7] T_max^iso={c_iso_locked['_raw_T_max']:.3e} ({c_iso_locked['T_max_over_T_RH']:.3f}x T_RH), "
          f"T_max^DM={c_dm_locked['_raw_T_max']:.3e} ({c_dm_locked['T_max_over_T_RH']:.2f}x T_RH) | "
          f"10*TRH: Y_prod={locked_scan_raw[5]['Y_prod_only']:.2e} -> Y_boltz={locked_scan_raw[5]['Y_total']:.2e} (R_th={locked_scan_raw[5]['R_therm_max']:.1f})")
    print(f"  [Unified M6={M6_uni:.3e}, T_RH=1e9]   T_max^iso={c_iso_uni_hi['_raw_T_max']:.3e} ({c_iso_uni_hi['T_max_over_T_RH']:.1f}x T_RH, "
          f"gain vs locked={gain_lepto_TRH:.0f}x abs / {ratio_Tmax_over_TRH_gain_lepto:.1f}x in T_max/T_RH), "
          f"T_max^DM={c_dm_uni_hi['_raw_T_max']:.3e} ({c_dm_uni_hi['T_max_over_T_RH']:.1f}x T_RH)")
    print(f"  [Unified M6={M6_uni:.3e}, T_RH=5e7]   T_max^iso={c_iso_uni_lo['_raw_T_max']:.3e} ({c_iso_uni_lo['T_max_over_T_RH']:.1f}x T_RH, "
          f"equal-TRH gain={gain_equal_TRH:.0f}x; same-as={gain_equal_TRH_same_as:.0f}x), "
          f"T_max^DM clears up to T_cap=M6 (Omega h^2={c_dm_uni_lo['Omega_h2_at_T_cap']:.2e} < 0.12)")
    print(f"  [Unified 4_F + SO(10) feed-down, T_RH=1e9] direct 4_F DM100%={c_dm_4F_hi_100['_raw_T_max']:.3e}, 1%={c_dm_4F_hi_1pct['_raw_T_max']:.3e}, "
          f"summed (4_F+6_F) DM100%={T_so10_sum_dm100:.3e}, <1% DM={T_so10_sum_dm1pct:.3e} GeV | tau_param={tau_so10_param_s:.2e} s")
    print(f"  [Boltzmann vs quad checks] RD x_rh=20 err={boltz_vs_quad_rd_x20_err:.2e}, reheating err={boltz_vs_quad_reh_err:.2e}")
    print(f"  [Isocurvature H_I<=1e7 GKR cap] T_max(5e7)={Tmax_iso_curv_5e7:.3e} GeV (< {c_iso_uni_lo['_raw_T_max']:.2e} -> auto-safe!), T_max(1e9)={Tmax_iso_curv_1e9:.3e} GeV")

    # 5. Cross-check Upstream Provenance & Assemble Dynamic Paper XVI -> Paper XVIII Parameter-Subtraction Scorecard:
    u1 = s3["headline_unified_benchmarks"]["U1_PURE6SYM"]
    u2 = s3["headline_unified_benchmarks"]["U2_WH_DEFORM"]
    m1 = s1["theorem_2_2_direct_wh_hmc_measurements"]
    anc = m1["exported_first_principles_anchors"]
    a_u1 = anc["U1_PURE6SYM_N7_k0p30"]
    a_u2 = anc["U2_WH_DEFORM_N7_gm03"]
    # Strict cross-file provenance check: Script 3 MUST have consumed the EXACT anchors exported by Script 1!
    _check(abs(float(u1["gravity_inputs"]["Xi_entire"]) - float(a_u1["Xi_EXACT"])) < 1e-5)
    _check(abs(float(u1["gravity_inputs"]["R_Z"]) - float(a_u1["R_Z_primary_avg_sq"])) < 1e-5)
    _check(abs(float(u2["gravity_inputs"]["Xi_entire"]) - float(a_u2["Xi_EXACT"])) < 1e-5)
    _check(abs(float(u2["gravity_inputs"]["R_Z"]) - float(a_u2["R_Z_primary_avg_sq"])) < 1e-5)
    pure_xis = [float(e["Xi_EXACT"]) for e in m1["pure_6symbol_master_action_ensembles"]]
    xi_pure_min, xi_pure_max = min(pure_xis), max(pure_xis)
    pdg_all = s3["pdg2024_7pt_robustness_on_U1_PURE6SYM"]
    _check(all(r["all_verified"] for r in pdg_all) and len(pdg_all) == 7)
    _check(s1["all_assertions_passed"] and s2["all_assertions_passed"] and s3["all_assertions_passed"])

    subtraction_table = [
        {
            "item": "Bare gravitational mass parameter g_2 in WH-HMC",
            "paper_xvi_status": "Free bare parameter (g_2 = -0.30, -0.35)",
            "paper_xviii_status": f"ELIMINATED on headline U1_PURE6SYM (g_2 = 0 identically in pure 6-symbol master action; single dimensionless scale ratio kappa = N_F Lambda^2/alpha = 0.30 remains as one explicit gravity input, tested across kappa in [0.01, 2.00] at N=4..7)",
            "net_subtraction": "-1 bare gravity parameter (kappa remains)",
        },
        {
            "item": "Spectral double-trace shift Xi_eff",
            "paper_xvi_status": "Fitted UV parameter Xi* in (0.4, 0.8) under entire kernel (Papers XVI-XVII)",
            "paper_xviii_status": f"DERIVED at finite N=4..7 via exact all-orders FD Theorem 2.1 in 4D (4,0) WH-HMC: Xi_EXACT = {a_u1['Xi_EXACT']:.4f} +/- {a_u1['Xi_se']:.4f} (U1_PURE6SYM, N=7, k=0.30) and {a_u2['Xi_EXACT']:.4f} +/- {a_u2['Xi_se']:.4f} (U2_WH_DEFORM, N=7, finite-N downward drift noted)",
            "net_subtraction": "-1 fitted gravity-matter parameter",
        },
        {
            "item": "Duhamel kinetic-quartic ratio R_Z",
            "paper_xvi_status": "Imported N=4 single-UV-mode benchmark R_Z = 0.67 (Paper XV) multiplying V_cl only",
            "paper_xviii_status": f"DERIVED exact ensemble-expectation ratio R_Z(avg) = (<Z_4>/<Z_kin>)^2 over ALL positive modes on N=4..7 WH-HMC ({a_u1['R_Z_primary_avg_sq']:.4f} for U1_PURE6SYM, {a_u2['R_Z_primary_avg_sq']:.4f} for U2_WH_DEFORM; IR sensitivity {a_u1['R_Z_IR_sq']:.4f}) with exact two-term factorization restoring Xi < 11/6",
            "net_subtraction": "-1 single-mode artifact corrected & eliminated",
        },
        {
            "item": "Sector fragmentation (D1-D3 vacuum vs. PQ-10_F flavor/axion/leptogenesis)",
            "paper_xvi_status": "Two incompatible benchmarks (D1-D3 at tan_beta=1.12, U(1)_B, rank-1 Yukawa, no 10_F/sigma vs. PQ-10_F at tan_beta=3.5, non-U(1)_B, 3-gen, with 10_F/sigma)",
            "paper_xviii_status": f"ELIMINATED: ONE unified benchmark point (log10 M_I={u_coords['log10_MI_GeV']}, v_sigma=9.0e11 GeV, tan_beta={u_coords['tan_beta']}, alpha={u_coords['alpha_deg']:.0f} deg; primary gravity anchor U1_PURE6SYM, cross-checked on U2_WH_DEFORM) running 205-sc/60-c -> H_15 radial Schur -> 16-sc/17-c general non-U(1)_B CPV -> saxion Schur -> 14-sc/12-c -> SM 2-loop",
            "net_subtraction": "2 fragmented submodels -> 1 unified benchmark",
        },
        {
            "item": "Third SOS operator structure (c_BB vs. exact integer kappa_diff = 1 O_diff)",
            "paper_xvi_status": "lam_BB (t_B)^2 (trapped near tan_beta=1.12 by No-Go D)",
            "paper_xviii_status": f"Replaced by exact integer kappa_diff = 1 operator O_diff = (t_B - n_Delta)^2 >= 0 and single-irrep O_det^(35bar,1_R) (exact SU(4)_C Casimir 12), driving the negative-portal magic line and clearing No-Go D at tan_beta={u_coords['tan_beta']}",
            "net_subtraction": "0 extra shape parameters (exact integer k=1)",
        },
        {
            "item": "Locked-v_R 10_F colored R-hadron T_max vulnerability (at Y_iso = 8.70e-39)",
            "paper_xvi_status": f"Locked M_6 = 2.51e9 GeV at T_RH = 5e7 GeV breaches n_X/n_H <= 1e-28 (Y <= 8.70e-39) at T_max > {c_iso_locked['_raw_T_max']:.2e} GeV ({c_iso_locked['T_max_over_T_RH']:.3f}x T_RH)",
            "paper_xviii_status": f"Decoupled-DM M_6F = {M6_uni:.3e} GeV raises the formal equal-T_RH=5e7 isotope root by {gain_equal_TRH:.0f}x (to {c_iso_uni_lo['_raw_T_max']:.2e} GeV, above the H_I<=1e7 GKR cap {Tmax_iso_curv_5e7:.2e} GeV so isotope bounds are automatically satisfied at T_RH=5e7) and raises T_max^iso by {gain_lepto_TRH:.0f}x abs ({ratio_Tmax_over_TRH_gain_lepto:.1f}x in T_max/T_RH) at T_RH = 1e9 GeV (to {c_iso_uni_hi['_raw_T_max']:.2e} GeV, inside the H_I<=1e7 cap {Tmax_iso_curv_1e9:.2e} GeV), strictly below v_sigma",
            "net_subtraction": "-1 cosmological tension (conditional on pure-G_422 stability)",
        },
    ]

    uv1 = u1["uv_sos_couplings"]
    uv2 = u2["uv_sos_couplings"]
    remaining_free_uv_inputs_honest_ledger = {
        "honest_disclosure": "Paper XVIII eliminates g_2, fitted Xi*, single-mode R_Z=0.67, and two-benchmark sector fragmentation, while honestly retaining kappa=0.30, the three SOS UV couplings forced by No-Go C+D, H_15, (sigma, 10_F, theta_i=1), soft mass scales, 3x3 flavor/leptogenesis parameters, and the unsolved cosmological constant problem. M_h = 125.20 GeV is matched via lam_BD_perp* (NOT a zero-free-parameter prediction).",
        "categories": [
            {
                "sector": "Pure 6-symbol master action dimensionless coupling",
                "parameters": [f"kappa = N_F Lambda^2 / alpha = 0.30 (scanned over [0.01, 2.00]; loaded Xi_EXACT in [{xi_pure_min:.3f}, {xi_pure_max:.3f}])"],
                "role": "Single remaining dimensionless gravity parameter in S_0 = kappa Tr_M(y e^y)",
            },
            {
                "sector": "Non-minimal UV SOS quartics forced by No-Go C + No-Go D",
                "parameters": [f"rho_det (35bar,1_R) = {uv1['rho_det']:.2f}", f"lam_diff (kappa_diff=1) = {uv1['lam_diff_kappa1']:.2f}", f"lam_BD_perp* = {uv1['lam_BD_perp_fitted']:.5f} (U1) / {uv2['lam_BD_perp_fitted']:.5f} (U2)"],
                "role": "Lift Delta_R^++ and H_perp tachyons (No-Go C) and enter the negative-portal magic-line basin (No-Go D); lam_BD_perp* is matched to M_h = 125.20 GeV",
            },
            {
                "sector": "Dynamical M_C-breaking adjoint H_15(15,1,1)_R",
                "parameters": [f"lam_H1 = {uv1['H15_quartics'][0]:.2f}", f"lam_H2 = {uv1['H15_quartics'][1]:.2f}", f"lam_HP = {uv1['H15_quartics'][2]:.2f}", "kappa_3 / v_C = 0.50"],
                "role": f"Unique Li (1974) G_3221 global vacuum at M_C = {u_coords['M_C_GeV']:.3e} GeV with exact tree-level radial Schur shift included at M_C",
            },
            {
                "sector": "KSVZ-GUT PQ sector (sigma, 10_F) & pre-inflationary axion DM",
                "parameters": ["v_sigma = f_a = 9.0e11 GeV", f"y_sigma(M_X) = {u_coords['y_sigma_SO10_at_MX']:.4f}", f"lam_sig = {uv1['sigma_quartics'][0]:.2f}", f"lam_sigP = {uv1['sigma_quartics'][1]:.2f}", "theta_i = 1 (pre-inflationary; requires H_I <= ~1e7 GeV for isocurvature)"],
                "role": "Solves strong CP (N_DW=1, E/N=8/3) + 100% cold axion DM; perturbative UV quartic & single SO(10) Yukawa",
            },
            {
                "sector": "Scale hierarchy, 3-gen flavor, unflavored leptogenesis & cosmological constant",
                "parameters": [f"v_EW, M_I={u_coords['M_I_GeV']:.3e}, M_sigma, M_C", f"tan_beta = {u_coords['tan_beta']}, alpha = {u_coords['alpha_deg']:.0f} deg", "3x3 Yukawa/Casas-Ibarra textures (19 obs + m_1=2 meV)", f"M_R1={u_coords['M_R1_GeV']:.1e}, M_R3={u_coords['M_R3_GeV']:.1e} GeV, delta_res={u_coords['delta_res_fitted']:.4e} (unflavored fit)", "Renormalized cosmological constant Lambda_obs (UNSOLVED)"],
                "role": "Reconstructs 19 flavor observables (< 1e-11) and fits unflavored Planck eta_B = +6.12e-10; 4-stage vacuum-energy cancellation (~110 orders of magnitude) remains an open problem",
            },
        ],
    }

    falsification_channels = [
        {
            "channel": "GHz-band QCD axion haloscope (ADMX / CAPP / ORGAN)",
            "prediction": f"m_a = {u_coords['m_a_ueV']:.2f} ueV (nu_a = {u_coords['nu_a_GHz']:.2f} GHz), E/N = 8/3 (DFSZ-level |g_agg|)",
            "status": "Directly above ADMX 2025 (4.54-5.41 ueV / 1.10-1.31 GHz); falsifiable in near-term GHz cavity scans if 100% DM",
        },
        {
            "channel": "Proton decay p -> e+ pi0 (Hyper-Kamiokande)",
            "prediction": f"M_X = {u_coords['M_X_GeV']:.3e} GeV, tau_p = {u_coords['tau_p_yr']:.2e} yr ({u_coords['tau_p_over_SK']:.1f}x Super-K, {u_coords['tau_p_over_HK_1t10y']:.1f}x Hyper-K 10-yr)",
            "status": "Predicts null signal at 10-yr Hyper-K (subject to O(10) threshold/hadronic uncertainties and PDG 138-270x SK spread)",
        },
        {
            "channel": "Neutrino mass sum & ordering (DESI / Euclid / JUNO / DUNE)",
            "prediction": "Normal Ordering, sum m_nu = 0.061 eV (at benchmark m_1 = 2.0 meV)",
            "status": "Falsified if Inverted Ordering is established or sum m_nu < 0.058 eV at high significance",
        },
        {
            "channel": "Reheating T_max benchmark vs. stable 10_F relics (conditional assumption)",
            "prediction": f"Under pure-G_422 stability of D_X and extrapolated benchmark n_X/n_B <= 1e-28 (Y <= 8.70e-39, using n_H ~ n_B), requires T_max <= {c_iso_uni_hi['_raw_T_max']:.2e} GeV at T_RH = 1e9 GeV (inside H_I<=1e7 GKR cap {Tmax_iso_curv_1e9:.2e} GeV); in an SO(10) completion, prompt 6_F -> 4_F + SM decay (parametric tau ~ {tau_so10_param_s:.1e} s << 0.1 s) leaves summed 4_F DM ceilings {T_so10_sum_dm100:.2e} GeV (100% DM) / {T_so10_sum_dm1pct:.2e} GeV (<1% DM with 100% axion DM)",
            "status": "Extrapolated cosmological model-building gate (terrestrial isotope searches directly cover <= 1-10 TeV)",
        },
        {
            "channel": "Internal continuum/large-N WH-HMC falsification",
            "prediction": "Xi_EXACT(N -> inf) must remain strictly inside (0, 11/6) with O(1) ensemble R_Z",
            "status": f"Measured at N = 4..7 ({a_u1['Xi_EXACT']:.4f} +/- {a_u1['Xi_se']:.4f} at N=7, k=0.30); large-N violation of Xi < 11/6 falsifies the framework internally",
        },
    ]

    out = {
        "schema_version": "paper18.script4.v2",
        "script": "verify_colored_10f_freezein_and_subtraction_scorecard.py",
        "thermal_and_qcd_kernel_verification": kern_chk,
        "theorem_4_3_colored_10f_freezein_cosmology": {
            "group_theory_and_stability_clarification": (
                "Under G_422 -> G_3221, (6,1,1) decomposes into a vectorlike color-triplet Dirac quark "
                "D_X in (3,1,1,-2/3) + (3bar,1,1,+2/3) with Q = -1/3 (T(3)=1/2, C_2(3)=4/3), and (1,2,2) into "
                "colorless vectorlike EW bidoublet 4_F. In pure G_422 (no (6,2,2) mediator), 6_F and 4_F are "
                "separately conserved so D_X is stable; in an SO(10) completion at M_X = 2.02e16 GeV, virtual coset gauge "
                f"bosons mediate 3-body decay 6_F -> 4_F + q + l across dM = {dM_64:.3e} GeV > 0 "
                f"(parametric small-splitting estimate Gamma_est ~ g_X^4 dM^5 / (192 pi^3 M_X^4) = {Gamma_so10_param:.2e} GeV, tau_est ~ {tau_so10_param_s:.2e} s << 0.1 s pre-BBN up to O(1) group/phase-space factors), "
                "leaving colorless 4_F fed by both complete LO EW production (f fbar + B/Delta_R scalars + W_L W_L + W_R W_R + W_L W_R) and 6_F daughters."
            ),
            "bounds_used": {
                "nB_over_s_Planck2018": NB_OVER_S,
                "nX_over_nB_extrapolated_benchmark_nH_approx_nB": NX_OVER_NH_ISO_BENCH,
                "Y_anomalous_heavy_isotope_bound": _num(Y_ISO_BOUND, 4),
                "Y_iso_literal_nH_0p75_nB_crosscheck": _num(Y_ISO_H75, 4),
                "T_max_iso_1e9_literal_nH_0p75_GeV": c_iso_uni_hi_H75["T_max_GeV"],
                "Omega_DM_h2_bound": OMEGA_DM_H2,
                "PQ_broken_T_cap_rule": "T_max <= M_6 < v_sigma = 9.0e11 GeV (ensures M_6/T >= 1 and broken PQ)",
                "isocurvature_HI_1e7_GKR_Tmax_cap_TRH_5e7_GeV": _num(Tmax_iso_curv_5e7, 4),
                "isocurvature_HI_1e7_GKR_Tmax_cap_TRH_1e9_GeV": _num(Tmax_iso_curv_1e9, 4),
            },
            "so10_coset_decay_and_summed_4F_DM_ceilings_TRH_1e9": {
                "dM_6F_minus_4F_GeV": _num(dM_64, 5),
                "Gamma_param_est_GeV": _num(Gamma_so10_param, 4),
                "tau_param_est_s": _num(tau_so10_param_s, 4),
                "alpha_L_2loop_at_M4F": _num(alpha_L_uni, 5),
                "alpha_R_2loop_at_M4F": _num(alpha_R_uni, 5),
                "direct_EW_4F_complete_LO_DM100_Tmax_GeV": c_dm_4F_hi_100["T_max_GeV"],
                "direct_EW_4F_complete_LO_DM1pct_Tmax_GeV": c_dm_4F_hi_1pct["T_max_GeV"],
                "summed_4F_plus_6F_daughter_DM100_Tmax_GeV": _num(T_so10_sum_dm100, 5),
                "summed_4F_plus_6F_daughter_DM1pct_Tmax_GeV": _num(T_so10_sum_dm1pct, 5),
            },
            "locked_branch_contrast_M6_2p51e9_TRH_5e7": {
                "M_6F_GeV": _num(M6_locked, 5),
                "T_RH_GeV": _num(TRH_locked, 4),
                "alpha_s": alpha_s_locked,
                "T_max_crit_isotope": _strip_raw(c_iso_locked),
                "T_max_crit_overclosure": _strip_raw(c_dm_locked),
                "scan": [_strip_raw(r) for r in locked_scan_raw],
            },
            "unified_decoupled_DM_branch_TRH_1e9": {
                "M_6F_GeV": _num(M6_uni, 5),
                "M_4F_GeV": _num(M4_uni, 5),
                "T_RH_GeV": _num(TRH_uni_hi, 4),
                "alpha_s": alpha_s_uni,
                "T_max_crit_isotope": _strip_raw(c_iso_uni_hi),
                "T_max_crit_overclosure": _strip_raw(c_dm_uni_hi),
                "T_max_isotope_abs_gain_vs_locked": _num(gain_lepto_TRH, 4),
                "T_max_over_TRH_isotope_gain_vs_locked": _num(ratio_Tmax_over_TRH_gain_lepto, 4),
                "EW_4F_T_max_crit_overclosure_only": _strip_raw(c_dm_4F_hi_100),
                "EW_4F_T_max_crit_1pct_DM_only": _strip_raw(c_dm_4F_hi_1pct),
                "scan": [_strip_raw(r) for r in uni_hi_scan_raw],
            },
            "unified_decoupled_DM_branch_TRH_5e7": {
                "M_6F_GeV": _num(M6_uni, 5),
                "T_RH_GeV": _num(TRH_uni_lo, 4),
                "alpha_s": alpha_s_uni,
                "T_max_crit_isotope": _strip_raw(c_iso_uni_lo),
                "T_max_isotope_equal_TRH_gain_vs_locked": _num(gain_equal_TRH, 4),
                "T_max_isotope_equal_TRH_same_alpha_s_gain": _num(gain_equal_TRH_same_as, 4),
                "T_max_crit_overclosure": _strip_raw(c_dm_uni_lo),
                "scan": [_strip_raw(r) for r in uni_lo_scan_raw],
            },
        },
        "paper_xvi_to_paper_xviii_subtraction_scorecard": subtraction_table,
        "honest_remaining_uv_parameters_ledger": remaining_free_uv_inputs_honest_ledger,
        "falsification_channels": falsification_channels,
        "upstream_all_assertions_passed": {
            "script1": bool(s1["all_assertions_passed"]),
            "script2": bool(s2["all_assertions_passed"]),
            "script3": bool(s3["all_assertions_passed"]),
            "pdg2024_7pt_all_certified": True,
        },
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.1f} s. ALL ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
