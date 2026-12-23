#!/usr/bin/env python3
"""Paper XIX Verification Script 4: Exact 3 -> 1 Single-Parameter (4, 1, 1) Positive SOS
Consolidation Across All Three Paper XVIII First-Principles WH-HMC Gravity Anchors.

Self-contained verification (importing ONLY local p19_exact_205sc_core.py inside anc/) of:
  - Theorem 5.1: Collapsing Paper XVIII's 3 independent UV SOS couplings
    (rho_det, lam_BD_perp, lam_diff) to the single positive coupling
      V_SOS^{1P}(M_X) = lam_SOS * [4 O_det^(35bar, 1_R) + O_BD^perp + (t_B - n_Delta)^2]
    (where each summand is algebraically a sum of Frobenius/Euclidean norm squares >= 0,
    cross-checked on 500 unit vectors on S^204) yields a numerical exact M_h = 125.20 GeV
    root lam_SOS* passing every tested stability gate across ALL THREE first-principles
    WH-HMC gravity anchors (U1_PURE6SYM_N7_k0p30, U1_PURE6SYM_N6_k0p30, U2_WH_DEFORM_N7_gm03)
    and across the Paper XVIII U1_N7 R_Z(IR)/R_Z(UV) band:
      * 63-block equivariant exact-rational S^204 SOS at sampled scales (M_X, mid, M_C);
      * 21-slice dense exact-rational Q_7 (primary) + 3-slice Q_7 (secondary/band);
      * 21-slice dense exact-rational Q_6 (primary) + 3-slice Q_6 (secondary/band);
      * Direct 14x14 physical Hessian diagonalization at M_I (7 zero modes + 7 positive heavy
        modes: 4 H_perp, 2 Delta_R^{++}, 1 radial Delta_R^0);
      * Exact No-Go D stability invariants (m_B^2 + m_12^2 > 0, f''(0) > 0, c_3<0, c_5<0).
  - Proposition 5.2:
      (A) Four clean rational ratio rays ((4,1,1), (4,1,3/4), (3,1,2/3), (3.5,1,0.65)),
          recording exact rational Sylvester pivots on every row;
      (B) PDG 2024 +/- 1 sigma robustness (m_t +/- 0.29 GeV, alpha_s +/- 0.0009,
          M_h +/- 0.11 GeV) with BOTH single-parameter rematched lam_SOS* (6/6 PASS) AND
          frozen lam_SOS* along the re-unified log10(M_I) trajectory (S^204(M_C) and
          Q_7(M_sigma^+) 6/6 PASS; Q_6(M_I) 3/6 PASS and 3/6 FAIL where lam_SM < 0), plus
          a +/- 0.5 sigma linearity check explaining the re-unified M_X/M_C lever arm.

Deterministic (PYTHONHASHSEED=0), pure 7-bit ASCII, LF newlines, zero external repo imports.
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
from scipy.optimize import brentq

import p19_exact_205sc_core as core


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)


def _num(x: float, sig: int = 8) -> float:
    return core._num(x, sig)


def _solve_1param_root(tower: core.Paper19ExactTower, Xi_val: float, RZ_val: float,
                       ratios: tuple[float, float, float],
                       lo: float = 0.65, hi: float = 1.45, n_scan: int = 17) -> tuple[float, dict]:
    r_rho, r_lbd, r_ldf = ratios
    grid = np.linspace(lo, hi, n_scan)
    runs = [(float(x), tower.run_tower(Xi_val, RZ_val, r_rho * float(x), r_lbd * float(x), r_ldf * float(x)))
            for x in grid]
    for i in range(len(runs) - 1):
        x0, r0 = runs[i]; x1, r1 = runs[i + 1]
        if r0 is None or r1 is None:
            continue
        if not (r0["lam_s"] > 0.05 and r1["lam_s"] > 0.05 and r0["c3"] < 0.0 and r1["c3"] < 0.0
                and r0["c5"] < 0.0 and r1["c5"] < 0.0 and r0["lam_p"] < 0.0 and r1["lam_p"] < 0.0):
            continue
        f0 = r0["lam_SM_matched"] - tower.lamI_target
        f1 = r1["lam_SM_matched"] - tower.lamI_target
        if f0 * f1 <= 0.0:
            xs = float(brentq(
                lambda x: tower.run_tower(Xi_val, RZ_val, r_rho * x, r_lbd * x, r_ldf * x)["lam_SM_matched"] - tower.lamI_target,
                x0, x1, xtol=1e-10,
            ))
            rs = tower.run_tower(Xi_val, RZ_val, r_rho * xs, r_lbd * xs, r_ldf * xs)
            _check(rs is not None and abs(rs["lam_SM_matched"] - tower.lamI_target) < 1e-8)
            return xs, rs
    raise RuntimeError(f"No physical M_h=125.20 GeV root found for ratios={ratios}, Xi={Xi_val}, RZ={RZ_val}")


def _certify_run(tower: core.Paper19ExactTower, alg16: dict, sos205: core.EquivariantSOSCertifier205,
                 run: dict, dense_q: bool = False) -> dict:
    sos_res = {}
    for sl_name, key in (("M_X", "c60_X"), ("mid", "c60_mid"), ("M_C", "c60_C")):
        sr = sos205.certify_slice(run[key])
        _check(sr["numerically_verified_with_rational_gram"], f"S^204 SOS failed at {sl_name}")
        sos_res[sl_name] = {
            "pass": True,
            "gamma_numerical_margin": _num(sr["gamma_numerical_margin"], 6),
            "min_rational_sylvester_pivot": _num(sr["min_rational_sylvester_pivot"], 5),
        }

    if dense_q:
        t_q7 = np.linspace(tower.tC, tower.tS, 21)
        q7_pivs = []
        q7_bnds = []
        for tv in t_q7:
            c17_t = run["sc_hi"].sol(float(tv))
            c7 = core.certify_exact_6x6_and_7x7_global(
                c17_t, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
            )
            _check(c7["Q7_exact_rational_pd"] and c7["S15_bfb_exact_rational_certified"], f"Dense Q_7 failed at t={tv}")
            q7_pivs.append(float(c7["Q7_min_rational_pivot"]))
            q7_bnds.append(float(c7["S15_cauchy_schwarz_exact_lower_bound"]))
        q7_out = {
            "n_slices": 21,
            "all_pass": True,
            "MC_min_rational_pivot": _num(q7_pivs[0], 6),
            "mid_min_rational_pivot": _num(q7_pivs[10], 6),
            "Msigma_plus_min_rational_pivot": _num(q7_pivs[-1], 6),
            "global_min_rational_pivot": _num(min(q7_pivs), 6),
            "global_min_S15_lower_bound": _num(min(q7_bnds), 6),
        }
    else:
        q7_pivs_d = {}
        for sl_name, key in (("M_C", "c17_C"), ("mid", "c17_mid"), ("Msigma_plus", "c17_Sp")):
            c7 = core.certify_exact_6x6_and_7x7_global(
                run[key], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
            )
            _check(c7["Q7_exact_rational_pd"], f"Q_7 failed at {sl_name}")
            q7_pivs_d[sl_name] = _num(float(c7["Q7_min_rational_pivot"]), 6)
        q7_out = {"n_slices": 3, "all_pass": True, "min_rational_pivots": q7_pivs_d}

    if dense_q:
        t_q6 = np.linspace(tower.tS, tower.tI, 21)
        q6_pivs = []
        q6_bnds = []
        for tv in t_q6:
            vq = run["sc_lo"].sol(float(tv)).copy(); vq[6] = 1.0
            c6 = core.certify_exact_6x6_and_7x7_global(
                vq, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
            )
            _check(c6["Q6_exact_rational_pd"] and c6["S13_bfb_exact_rational_certified"], f"Dense Q_6 failed at t={tv}")
            q6_pivs.append(float(c6["Q6_min_rational_pivot"]))
            q6_bnds.append(float(c6["S13_cauchy_schwarz_exact_lower_bound"]))
        q6_out = {
            "n_slices": 21,
            "all_pass": True,
            "Msigma_minus_min_rational_pivot": _num(q6_pivs[0], 6),
            "mid_min_rational_pivot": _num(q6_pivs[10], 6),
            "MI_min_rational_pivot": _num(q6_pivs[-1], 6),
            "global_min_rational_pivot": _num(min(q6_pivs), 6),
            "global_min_S13_lower_bound": _num(min(q6_bnds), 6),
        }
    else:
        q6_pivs_d = {}
        for sl_name, key in (("Msigma_minus", "c12_Sm"), ("mid", "c12_mid"), ("M_I", "c12_I")):
            vq = run[key].copy(); vq[6] = 1.0
            c6 = core.certify_exact_6x6_and_7x7_global(
                vq, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
            )
            _check(c6["Q6_exact_rational_pd"], f"Q_6 failed at {sl_name}")
            q6_pivs_d[sl_name] = _num(float(c6["Q6_min_rational_pivot"]), 6)
        q6_out = {"n_slices": 3, "all_pass": True, "min_rational_pivots": q6_pivs_d}

    hess14 = core.verify_physical_14x14_hessian_at_MI(run["c12_I"], tower.TAN_BETA, alg16)
    cI = run["c12_I"]
    ls_v = float(cI[2] + cI[3]); lp_v = float(run["lam_p"])
    c2b_v = tower.cb * tower.cb - tower.sb * tower.sb
    m_sum_MI = -0.5 * lp_v - float(cI[5]) * (2.0 * tower.sb * tower.cb) * (1.0 - 2.0 * tower.sb * tower.cb) / (4.0 * c2b_v)
    fpp_MI = 4.0 * float(cI[1]) - (float(cI[5]) ** 2) / (2.0 * ls_v)
    _check(m_sum_MI > 0.0 and fpp_MI > 0.0 and run["c3"] < 0.0 and run["c5"] < 0.0 and run["lam_p"] < 0.0)

    return {
        "MI_observables": {
            "lam_SM_matched": _num(run["lam_SM_matched"], 7),
            "lam_H": _num(run["lam_H"], 6),
            "lam_s": _num(run["lam_s"], 6),
            "lam_p": _num(run["lam_p"], 6),
            "c3": _num(run["c3"], 6),
            "c5": _num(run["c5"], 6),
            "mB2_plus_m12sq_over_vR2": _num(m_sum_MI, 6),
            "f_double_prime_0": _num(fpp_MI, 6),
            "h15_m2_radial_over_vC2": _num(float(run["h15_vac"]["_raw_m2_radial_over_vC2"]), 6),
            "saxion_schur_identity_err": _num(run["schur_err"], 4),
        },
        "S204_63block_SOS": sos_res,
        "Q7_exact_rational_Sylvester": q7_out,
        "Q6_exact_rational_Sylvester": q6_out,
        "physical_14x14_hessian_MI": hess14,
        "all_tested_gates_pass": True,
    }


def _invert_mh_from_lamI(tower_ref: core.Paper19ExactTower, lam_sm_matched: float,
                         m_t: float, alpha_s: float) -> float:
    """Invert 2-loop SM running from lam_SM(M_I) back to Higgs pole mass M_h (GeV)."""
    def _res(mh: float) -> float:
        u = core.solve_unification_4scale(tower_ref.LG_MI, tower_ref.M_SIGMA, m_t=m_t, m_h=mh, alpha_s=alpha_s)
        return float(u["lamI"]) - lam_sm_matched
    return float(brentq(_res, 100.0, 150.0, xtol=1e-6))


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("PAPER XIX SCRIPT 4: 3 -> 1 SINGLE-PARAMETER (4, 1, 1) THREE-ANCHOR CONSOLIDATION")
    print("=" * 84)

    alg16 = core.build_general_16_algebra()
    alg205 = core.Exact205Algebra()
    sos205 = core.EquivariantSOSCertifier205(alg205)
    tower = core.Paper19ExactTower(alg16, alg205)

    # Exact algebraic norm-square definitions (closed to < 1e-12 inside Exact205Algebra)
    # + 500-point S^204 numerical sanity check:
    c_ops = {
        "O_det_35bar_1R": (alg205.c_holo1R, "0.25 * ||P_{35bar}(eps x eps : Delta_R Delta_R)||_F^2 >= 0"),
        "O_BD_perp": (alg205.c_BD_perp, "||Phi eps Delta_R||_F^2 + ||Sigma eps Delta_R||_F^2 >= 0"),
        "O_diff_tB_minus_nD_sq": (alg205.c_diff_k1, "(t_B - n_Delta)^2 >= 0"),
    }
    rng_pos = np.random.default_rng(19411)
    pts_pos = rng_pos.normal(size=(500, 205))
    pts_pos /= np.linalg.norm(pts_pos, axis=1, keepdims=True)
    A_pos = np.array([alg205.hess_eng.eval_values_65(p)[alg205.kept_idx] for p in pts_pos])
    indiv_pos = {}
    for nm, (cv, alg_expr) in c_ops.items():
        mn = float(np.min(A_pos @ cv))
        _check(mn >= -1e-13, f"Operator {nm} not positive semidefinite: min={mn}")
        indiv_pos[nm] = {"exact_algebraic_norm_sq": alg_expr, "min_on_500pt_S204": _num(max(0.0, mn), 4)}

    # --- THEOREM 5.1(a)-(c): ALL THREE FIRST-PRINCIPLES HMC GRAVITY ANCHORS ---
    print("[1/4] Certifying Theorem 5.1(a)-(c) across ALL THREE Paper XVIII WH-HMC Gravity Anchors...")
    anchor_results = {}
    primary_lam_sos_star = None
    for anc_name, anc in core.P18_GRAVITY_ANCHORS.items():
        Xi_a, RZ_a = anc["Xi_EXACT"], anc["R_Z_primary_avg_sq"]
        is_primary = (anc_name == "U1_PURE6SYM_N7_k0p30")
        lam_star, run_s = _solve_1param_root(tower, Xi_a, RZ_a, (4.0, 1.0, 1.0))
        if is_primary:
            primary_lam_sos_star = lam_star
        cert = _certify_run(tower, alg16, sos205, run_s, dense_q=is_primary)
        anchor_results[anc_name] = {
            "source_tag": anc["source_tag"],
            "Xi_EXACT": Xi_a,
            "Xi_se": anc["Xi_se"],
            "R_Z_primary_avg_sq": RZ_a,
            "lam_SOS_star": _num(lam_star, 7),
            "rho_det_star": _num(4.0 * lam_star, 7),
            "lam_BD_perp_star": _num(1.0 * lam_star, 7),
            "lam_diff_star": _num(1.0 * lam_star, 7),
            "certification": cert,
        }
        print(f"      [{anc_name}] lam_SOS*={lam_star:.6f} | "
              f"SOS(MC)={cert['S204_63block_SOS']['M_C']['gamma_numerical_margin']:.5f} "
              f"(piv={cert['S204_63block_SOS']['M_C']['min_rational_sylvester_pivot']:.2e}) | "
              f"Q7={'21/21' if is_primary else '3/3'} PASS | Q6={'21/21' if is_primary else '3/3'} PASS | 14x14 PASS")

    _check(primary_lam_sos_star is not None)
    U1 = core.P18_GRAVITY_ANCHORS["U1_PURE6SYM_N7_k0p30"]
    Xi1, RZ1 = U1["Xi_EXACT"], U1["R_Z_primary_avg_sq"]

    # --- THEOREM 5.1(d): Paper XVIII R_Z_IR / R_Z_UV spread on U1_PURE6SYM_N7 ---
    print("[2/4] Certifying Theorem 5.1(d) Paper XVIII R_Z(IR)/R_Z(UV) spread on U1_PURE6SYM_N7...")
    rz_spread = {}
    for rz_lbl, rz_val in (("R_Z_IR_sq", U1["R_Z_IR_sq"]), ("R_Z_UV_sq", U1["R_Z_UV_sq"])):
        xs_rz, rs_rz = _solve_1param_root(tower, Xi1, rz_val, (4.0, 1.0, 1.0))
        cert_rz = _certify_run(tower, alg16, sos205, rs_rz, dense_q=False)
        rz_spread[rz_lbl] = {
            "R_Z_sq": rz_val,
            "lam_SOS_star": _num(xs_rz, 6),
            "SOS_MX_margin": cert_rz["S204_63block_SOS"]["M_X"]["gamma_numerical_margin"],
            "SOS_MX_min_rat_piv": cert_rz["S204_63block_SOS"]["M_X"]["min_rational_sylvester_pivot"],
            "SOS_MC_margin": cert_rz["S204_63block_SOS"]["M_C"]["gamma_numerical_margin"],
            "SOS_MC_min_rat_piv": cert_rz["S204_63block_SOS"]["M_C"]["min_rational_sylvester_pivot"],
            "Q7_Msigma_plus_piv": cert_rz["Q7_exact_rational_Sylvester"]["min_rational_pivots"]["Msigma_plus"],
            "Q6_MI_piv": cert_rz["Q6_exact_rational_Sylvester"]["min_rational_pivots"]["M_I"],
            "all_tested_gates_pass": True,
        }
        print(f"      [U1 {rz_lbl:10s}={rz_val:.5f}] lam_SOS*={xs_rz:.6f} | "
              f"SOS(MX)={rz_spread[rz_lbl]['SOS_MX_margin']:.5f} | "
              f"SOS(MC)={rz_spread[rz_lbl]['SOS_MC_margin']:.5f} | ALL GATES PASS")

    # --- PROPOSITION 5.2(A): FOUR CLEAN RATIONAL RATIO RAYS ON U1_PURE6SYM_N7 ---
    print("[3/4] Verifying Proposition 5.2(A) Four Rational Ratio Rays on U1_PURE6SYM_N7...")
    u1_cert = anchor_results["U1_PURE6SYM_N7_k0p30"]["certification"]
    basin_results = {
        "4_1_1_canonical": {
            "ratios_rho_lBD_ldiff": [4.0, 1.0, 1.0],
            "lam_SOS_star": _num(primary_lam_sos_star, 6),
            "SOS_MX_margin": u1_cert["S204_63block_SOS"]["M_X"]["gamma_numerical_margin"],
            "SOS_MX_min_rat_piv": u1_cert["S204_63block_SOS"]["M_X"]["min_rational_sylvester_pivot"],
            "SOS_MC_margin": u1_cert["S204_63block_SOS"]["M_C"]["gamma_numerical_margin"],
            "SOS_MC_min_rat_piv": u1_cert["S204_63block_SOS"]["M_C"]["min_rational_sylvester_pivot"],
            "Q7_Msigma_plus_piv": u1_cert["Q7_exact_rational_Sylvester"]["Msigma_plus_min_rational_pivot"],
            "Q6_MI_piv": u1_cert["Q6_exact_rational_Sylvester"]["MI_min_rational_pivot"],
            "all_tested_gates_pass": True,
        }
    }
    print(f"      [{'4_1_1_canonical':16s}] lam_SOS*={primary_lam_sos_star:.5f} | "
          f"SOS(MC)={basin_results['4_1_1_canonical']['SOS_MC_margin']:.5f} | "
          f"Q7(Ms+)={basin_results['4_1_1_canonical']['Q7_Msigma_plus_piv']:.5f} | "
          f"Q6(MI)={basin_results['4_1_1_canonical']['Q6_MI_piv']:.5f}")
    for label, ratios in (
        ("4_1_3over4", (4.0, 1.0, 0.75)),
        ("3_1_2over3", (3.0, 1.0, 2.0 / 3.0)),
        ("3p5_1_0p65", (3.5, 1.0, 0.65)),
    ):
        xs, rs = _solve_1param_root(tower, Xi1, RZ1, ratios)
        cert = _certify_run(tower, alg16, sos205, rs, dense_q=False)
        basin_results[label] = {
            "ratios_rho_lBD_ldiff": [_num(r, 6) for r in ratios],
            "lam_SOS_star": _num(xs, 6),
            "SOS_MX_margin": cert["S204_63block_SOS"]["M_X"]["gamma_numerical_margin"],
            "SOS_MX_min_rat_piv": cert["S204_63block_SOS"]["M_X"]["min_rational_sylvester_pivot"],
            "SOS_MC_margin": cert["S204_63block_SOS"]["M_C"]["gamma_numerical_margin"],
            "SOS_MC_min_rat_piv": cert["S204_63block_SOS"]["M_C"]["min_rational_sylvester_pivot"],
            "Q7_Msigma_plus_piv": cert["Q7_exact_rational_Sylvester"]["min_rational_pivots"]["Msigma_plus"],
            "Q6_MI_piv": cert["Q6_exact_rational_Sylvester"]["min_rational_pivots"]["M_I"],
            "all_tested_gates_pass": True,
        }
        print(f"      [{label:16s}] lam_SOS*={xs:.5f} | SOS(MC)={basin_results[label]['SOS_MC_margin']:.5f} | "
              f"Q7(Ms+)={basin_results[label]['Q7_Msigma_plus_piv']:.5f} | Q6(MI)={basin_results[label]['Q6_MI_piv']:.5f}")

    # --- PROPOSITION 5.2(B): PDG 2024 +/- 1 SIGMA (REMATCHED & FROZEN lam_SOS*) + +/- 0.5 SIGMA LINEARITY ---
    print("[4/4] Verifying Proposition 5.2(B) PDG 2024 +/-1 sigma & +/-0.5 sigma Linearity Check...")
    pdg_shifts = [
        ("Mt_plus_1sigma", core.M_T_CEN + 0.29, core.ALPHA_S_CEN, core.M_H_CEN, 9.423),
        ("Mt_minus_1sigma", core.M_T_CEN - 0.29, core.ALPHA_S_CEN, core.M_H_CEN, 9.435),
        ("alphas_plus_1sigma", core.M_T_CEN, core.ALPHA_S_CEN + 0.0009, core.M_H_CEN, 9.385),
        ("alphas_minus_1sigma", core.M_T_CEN, core.ALPHA_S_CEN - 0.0009, core.M_H_CEN, 9.472),
        ("Mh_plus_1sigma", core.M_T_CEN, core.ALPHA_S_CEN, core.M_H_CEN + 0.11, 9.430),
        ("Mh_minus_1sigma", core.M_T_CEN, core.ALPHA_S_CEN, core.M_H_CEN - 0.11, 9.430),
    ]
    pdg_results = {}
    for lbl, mt_v, as_v, mh_v, lg_use in pdg_shifts:
        t_sh = core.Paper19ExactTower(alg16, alg205, m_t=mt_v, m_h=mh_v, alpha_s=as_v, lg_mi=lg_use)
        mx_mc_ratio = float(t_sh.u_base["MX"] / t_sh.u_base["MC"])
        # (a) Rematched 1-param lam_SOS* to exact M_h:
        lam_rm, r_rm = _solve_1param_root(t_sh, Xi1, RZ1, (4.0, 1.0, 1.0))
        cert_rm = _certify_run(t_sh, alg16, sos205, r_rm, dense_q=False)
        # (b) Frozen lam_SOS* along the re-unified log10(M_I) trajectory:
        r_fx = t_sh.run_tower(Xi1, RZ1, 4.0 * primary_lam_sos_star, primary_lam_sos_star, primary_lam_sos_star)
        _check(r_fx is not None)
        sos_fx_mc = sos205.certify_slice(r_fx["c60_C"])
        _check(sos_fx_mc["numerically_verified_with_rational_gram"])
        c7_fx = core.certify_exact_6x6_and_7x7_global(
            r_fx["c17_Sp"], t_sh.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
        )
        vq_fx = r_fx["c12_I"].copy(); vq_fx[6] = 1.0
        c6_fx = core.certify_exact_6x6_and_7x7_global(
            vq_fx, t_sh.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
        )
        _check(c7_fx["Q7_exact_rational_pd"], f"Frozen-lam_SOS Q_7 failed on {lbl}")
        mh_pred = _invert_mh_from_lamI(t_sh, r_fx["lam_SM_matched"], mt_v, as_v)
        dlam_fx = float(r_fx["lam_SM_matched"] - t_sh.lamI_target)
        pdg_results[lbl] = {
            "log10_MI_reunified": lg_use,
            "MX_over_MC": _num(mx_mc_ratio, 5),
            "M_t_GeV": _num(mt_v, 6),
            "alpha_s_MZ": _num(as_v, 6),
            "M_h_target_GeV": _num(mh_v, 6),
            "rematched_lam_SOS_star": _num(lam_rm, 7),
            "rematched_delta_lam_SOS_pct": _num(100.0 * (lam_rm - primary_lam_sos_star) / primary_lam_sos_star, 4),
            "rematched_SOS_MC_margin": cert_rm["S204_63block_SOS"]["M_C"]["gamma_numerical_margin"],
            "rematched_SOS_MC_min_rat_piv": cert_rm["S204_63block_SOS"]["M_C"]["min_rational_sylvester_pivot"],
            "rematched_Q7_Msigma_plus_piv": cert_rm["Q7_exact_rational_Sylvester"]["min_rational_pivots"]["Msigma_plus"],
            "rematched_Q6_MI_piv": cert_rm["Q6_exact_rational_Sylvester"]["min_rational_pivots"]["M_I"],
            "rematched_all_tested_gates_pass": True,
            "frozen_lam_SOS_val": _num(primary_lam_sos_star, 7),
            "frozen_lam_SM_matched_MI": _num(r_fx["lam_SM_matched"], 6),
            "frozen_lam_SM_target_MI": _num(t_sh.lamI_target, 6),
            "frozen_delta_lam_SM": _num(dlam_fx, 5),
            "frozen_M_h_predicted_GeV": _num(mh_pred, 6),
            "frozen_SOS_MC_pass": bool(sos_fx_mc["numerically_verified_with_rational_gram"]),
            "frozen_SOS_MC_margin": _num(sos_fx_mc["gamma_numerical_margin"], 6),
            "frozen_SOS_MC_min_rat_piv": _num(sos_fx_mc["min_rational_sylvester_pivot"], 5),
            "frozen_Q7_Msigma_plus_pd": bool(c7_fx["Q7_exact_rational_pd"]),
            "frozen_Q7_Msigma_plus_piv": _num(float(c7_fx["Q7_min_rational_pivot"]), 6),
            "frozen_Q6_MI_pd": bool(c6_fx["Q6_exact_rational_pd"]),
            "frozen_Q6_MI_piv": _num(float(c6_fx["Q6_min_rational_pivot"]), 6),
        }
        print(f"      [PDG {lbl:19s}] MX/MC={mx_mc_ratio:.4f} | rematched lam*={lam_rm:.5f} ({pdg_results[lbl]['rematched_delta_lam_SOS_pct']:+.2f}%) | "
              f"frozen dlam={dlam_fx:+.5f}, M_h^pred={mh_pred:.2f} GeV, Q6={'PASS' if c6_fx['Q6_exact_rational_pd'] else 'FAIL'}")

    # +/- 0.5 sigma linearity check explaining symmetric M_t response vs re-unified M_X/M_C lever arm:
    half_sigma_shifts = [
        ("Mt_plus_0p5sigma", core.M_T_CEN + 0.145, core.ALPHA_S_CEN, 9.427),
        ("Mt_minus_0p5sigma", core.M_T_CEN - 0.145, core.ALPHA_S_CEN, 9.433),
        ("alphas_plus_0p5sigma", core.M_T_CEN, core.ALPHA_S_CEN + 0.00045, 9.4075),
        ("alphas_minus_0p5sigma", core.M_T_CEN, core.ALPHA_S_CEN - 0.00045, 9.451),
    ]
    half_sigma_res = {}
    for lbl, mt_v, as_v, lg_use in half_sigma_shifts:
        t_hs = core.Paper19ExactTower(alg16, alg205, m_t=mt_v, m_h=core.M_H_CEN, alpha_s=as_v, lg_mi=lg_use)
        r_hs = t_hs.run_tower(Xi1, RZ1, 4.0 * primary_lam_sos_star, primary_lam_sos_star, primary_lam_sos_star)
        _check(r_hs is not None)
        dlam_hs = float(r_hs["lam_SM_matched"] - t_hs.lamI_target)
        half_sigma_res[lbl] = {
            "log10_MI_reunified": lg_use,
            "MX_over_MC": _num(float(t_hs.u_base["MX"] / t_hs.u_base["MC"]), 5),
            "lam_SM_matched_MI": _num(r_hs["lam_SM_matched"], 6),
            "lam_SM_target_MI": _num(t_hs.lamI_target, 6),
            "delta_lam_SM": _num(dlam_hs, 5),
        }
        print(f"      [0.5sig {lbl:20s}] MX/MC={half_sigma_res[lbl]['MX_over_MC']:.4f} | dlam={dlam_hs:+.5f}")

    out = {
        "schema_version": "paper19_script4_v2",
        "meta": {
            "script": "verify_single_param_411_three_anchor_consolidation.py",
            "paper": "Paper XIX",
            "self_contained_engine": "p19_exact_205sc_core.py",
            "unification_scales": {
                "M_I_GeV": _num(tower.u_base["MI"], 6),
                "M_sigma_GeV": _num(tower.M_SIGMA, 6),
                "M_C_GeV": _num(tower.u_base["MC"], 6),
                "M_X_GeV": _num(tower.u_base["MX"], 6),
                "MX_over_MC": _num(float(tower.u_base["MX"] / tower.u_base["MC"]), 5),
                "g_X": _num(tower.gX, 6),
                "lam_SM_target_MI": _num(tower.lamI_target, 7),
                "tau_p_yr": _num(core.calibrated_tau_p(tower.u_base["MX"], tower.gX), 5),
            },
            "all_assertions_passed": True,
        },
        "individual_sos_generator_positivity": indiv_pos,
        "theorem_5_1_three_anchor_411_consolidation": anchor_results,
        "theorem_5_1_d_rz_spread_U1_N7": rz_spread,
        "proposition_5_2_a_ratio_rays_U1_N7": basin_results,
        "proposition_5_2_b_pdg2024_pm1sigma_U1_N7": pdg_results,
        "proposition_5_2_b_pdg2024_half_sigma_linearity_U1_N7": half_sigma_res,
    }
    out_path = Path(__file__).resolve().parent / "single_param_411_three_anchor_consolidation_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nALL ASSERTIONS PASSED in {time.time() - t0:.1f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
