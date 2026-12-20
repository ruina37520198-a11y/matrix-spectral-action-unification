"""Paper XVI Script 4: Unified Real-Data Confrontation (PDG 2024, Huang & Zhou 2020,
NuFIT 6.0 IC24 w/ SK, Planck 2018, DESI 2024, Super-K, Hyper-K, SN 1987A/ADMX, Lee et al. 2020),
7-Point One-at-a-Time Retuned PDG 2024 +/-1sigma Dynamical-H_15 SOS Sensitivity Scan,
and Aligned Paper XIV -> XV -> XVI UV-Completeness Scorecard.

Standalone pure 7-bit ASCII, zero PyTorch (numpy + scipy only), deterministic.
Imports Dynamical203Context from sibling Script 2 with zero duplicated RGE/SOS code,
and dynamically loads and asserts Scripts 1, 2, and 3 JSON outputs.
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

ANC_DIR = Path(__file__).resolve().parent
if str(ANC_DIR) not in sys.path:
    sys.path.insert(0, str(ANC_DIR))

import verify_dynamical_h15_203sc_rge_and_sos_cert as s2

# Experimental Reference Values (PDG 2024, NuFIT 6.0 IC24 w/ SK, Planck 2018, DESI 2024, SK/HK, Lee et al. 2020)
PDG2024 = {
    "m_t_GeV": (172.57, 0.29),
    "alpha_s_MZ": (0.1180, 0.0009),
    "M_h_GeV": (125.20, 0.11),
    "M_Z_GeV": (91.1880, 0.0020),
}
SUPERK_TAU_P_YR = 2.4e34
HYPERK_1T10Y_YR = 7.8e34       # arXiv:1805.04163 (1-tank 10-yr 90% CL)
PLANCK18_SUM_MNU_EV = 0.12     # 95% CL flat LCDM + BAO
DESI24_SUM_MNU_0_EV = 0.072    # 95% CL flat LCDM + CMB (sum >= 0 prior)
DESI24_SUM_MNU_NO_EV = 0.113   # 95% CL flat LCDM + CMB (sum >= 0.059 eV NO prior)
PLANCK18_ETA_B = (6.12e-10, 0.04e-10)
SN1987A_FA_MIN_GEV = 4.0e8


def _num(x: float, sig: int = 7) -> float:
    if x == 0.0:
        return 0.0
    return float(f"{float(x):.{sig}g}")


def _floor_dec(x: float, dec: int) -> float:
    f = Fraction(float(x)) * (10 ** dec)
    return float(Fraction(f.numerator // f.denominator, 10 ** dec))


def _ceil_dec(x: float, dec: int) -> float:
    f = Fraction(float(x)) * (10 ** dec)
    q = -((-f.numerator) // f.denominator)
    return float(Fraction(q, 10 ** dec))


def _ceil_sci(x: float, sig: int = 3) -> str:
    if x == 0.0:
        return f"{0.0:.{sig-1}f}e+00"
    f = Fraction(abs(float(x)))
    exp = math.floor(math.log10(abs(float(x))))
    while f < Fraction(10) ** exp:
        exp -= 1
    while f >= Fraction(10) ** (exp + 1):
        exp += 1
    scale = Fraction(10) ** (sig - 1 - exp)
    scaled = f * scale
    q = -((-scaled.numerator) // scaled.denominator)
    if q >= 10 ** sig:
        q = -((-q) // 10)
        exp += 1
    m = q / (10.0 ** (sig - 1))
    return f"{m:.{sig-1}f}e{exp:+03d}"


def main():
    print("=== PAPER XVI SCRIPT 4: UNIFIED REAL-DATA CONFRONTATION & UV SCORECARD ===", flush=True)

    # 1. Dynamically load & assert Scripts 1, 2, 3 JSONs:
    p1 = ANC_DIR / "fuzzy_horizon_wh_graviton_results.json"
    p2 = ANC_DIR / "dynamical_h15_203sc_sos_results.json"
    p3 = ANC_DIR / "pq_axion_3gen_flavor_leptogenesis_results.json"
    for p in (p1, p2, p3):
        _check(p.exists(), f"Missing prerequisite JSON: {p}")

    j1 = json.loads(p1.read_text(encoding="utf-8"))
    j2 = json.loads(p2.read_text(encoding="utf-8"))
    j3 = json.loads(p3.read_text(encoding="utf-8"))

    _check(j1["all_assertions_passed"] is True)
    _check(j2["all_assertions_passed"] is True)
    _check(j3["all_green"] is True)

    # Cross-check Script 1 Pillar 1 headlines:
    g_wh = j1["theorem_2_1_covariant_bgkm_wh_graviton"]
    _check(g_wh["symbolic_barnes_rivers"]["BGKM_WH_Weyl2_coeff_mostly_plus"] == "1/2")
    _check(g_wh["symbolic_barnes_rivers"]["BGKM_WH_R2_coeff_mostly_plus"] == "-1/6")
    _check(abs(g_wh["complex_plane_pole_freedom"]["f_WH_winding_R50_s05"] - 1.0) < 1e-11)
    eot_ratio = g_wh["newtonian_potential_and_eotwash"]["GUT_1p837e16GeV_length_scale_ratio"]
    _check(eot_ratio > 1e27)

    fh = j1["theorem_2_2_fuzzy_horizon_uv2d_ir4d_bridge"]
    n200_row = [r for r in fh["spectral_dimension_2d_4d_plateau_2d"] if r["N"] == 200][0]
    _check(abs(n200_row["ds_UV_at_1e-7"] - 2.0) < 0.01)
    _check(n200_row["ds_4D_plateau_peak"] > 3.99)
    _check(len(fh["shifted_scalar_kk_kernel_pole_freedom_N10"]) == 10)

    # Cross-check Script 2 Pillar 2 & 4 headlines:
    _check(len(j2["paper15_188sc_block_pd_sos_benchmarks"]) == 3)
    for row in j2["paper15_188sc_block_pd_sos_benchmarks"]:
        _check(row["block_pd_sos_and_kkt_stability"]["evaluated_slices_passed"] is True)
        _check(row["block_pd_sos_and_kkt_stability"]["min_gamma_SOS_numerical_margin"] > 0.0)
        # Unmodified Paper XV minimal-CCvS baselines confirm BOTH No-Go C tachyons (c3 > 0 & m_perp^2 < 0):
        _check(row["neutral_DeltaR_vacuum_check"]["neutral_rank1_strict_global_min_of_VD"] is False)
        _check(row["neutral_DeltaR_vacuum_check"]["orthogonal_bidoublet_tachyon_free"] is False)
        _check(row["neutral_DeltaR_vacuum_check"]["full_14D_exact_rational_global_min_certified"] is False)
    _check(len(j2["paper16_203sc_dynamical_H15_SOS_benchmarks"]) == 3)
    for row in j2["paper16_203sc_dynamical_H15_SOS_benchmarks"]:
        _check(row["block_pd_sos_and_kkt_stability"]["evaluated_slices_passed"] is True)
        _check(row["block_pd_sos_and_kkt_stability"]["min_gamma_SOS_numerical_margin"] > 0.0)
        _check(row["matched_MC_H15_vacuum_proof"]["G3221_unique_global_vacuum_mod_SU4"] is True)
        _check(row["neutral_DeltaR_vacuum_check"]["neutral_rank1_strict_global_min_of_VD"] is True)
        _check(row["neutral_DeltaR_vacuum_check"]["m2_doubly_charged_over_vR2"] > 0.0)
        _check(row["neutral_DeltaR_vacuum_check"]["orthogonal_bidoublet_tachyon_free"] is True)
        _check(row["neutral_DeltaR_vacuum_check"]["m2_orthogonal_bidoublet_over_vR2"] > 0.0)
        _check(row["neutral_DeltaR_vacuum_check"]["full_14x14_vacuum_tachyon_free"] is True)
        _check(row["neutral_DeltaR_vacuum_check"]["full_14D_exact_rational_global_min_certified"] is True)
        _check(row["neutral_DeltaR_vacuum_check"]["V_bI2_minus_V_neutral_over_vR4"] > 0.0)
    vac = j2["dynamical_H15_T15_vacuum_and_decoupling"]
    _check(vac["n_goldstones_eaten_by_Xmu"] == 6)
    _check(vac["G3221_unique_global_vacuum_mod_SU4"] is True)
    _check(vac["D3_PDG_quartics_0p15_0p10_check"]["G3221_unique_global_vacuum_mod_SU4"] is True)

    # Cross-check Script 3 Pillar 3 headlines:
    pq = j3["theorem_4_1_pq_axion_dichotomy_and_10F_ksvz_gut"]
    _check(pq["so10_10F_ksvz_gut_resolution"]["N_DW"] == 1)
    _check(abs(pq["so10_10F_ksvz_gut_resolution"]["E_over_N"] - 8.0 / 3.0) < 1e-6)
    _check(pq["kkt_16_scalar_certificate"]["exact_rational_minV_16_floor"] > 0.0)
    fl = j3["theorem_4_2_3gen_nonpq_19obs_flavor_and_cg_suppression"]
    _check(fl["algebraic_reconstruction_residuals_19obs_plus_m1"]["max_mass_rel_err"] < 1e-11)
    _check(fl["algebraic_reconstruction_residuals_19obs_plus_m1"]["max_mixing_abs_err"] < 1e-11)
    _check(fl["trajectory_singular_values"]["all_perturbative"] is True)
    _check(fl["masses_at_MI_GeV"]["sum_m_nu_eV"] < DESI24_SUM_MNU_0_EV)
    lep = j3["theorem_4_3_wr_boltzmann_leptogenesis_benchmarks"]
    _check(lep["hierarchical_upper_envelope_run"]["total_shortfall_below_Planck"] > 10.0)
    lep_r = lep["flavor_matched_quasidegenerate_N1_N2"]
    _check(lep_r["signed_eps1_res"] < 0.0 and lep_r["signed_eps2_res"] < 0.0)
    _check(abs(lep_r["eta_B_with_WR"] - PLANCK18_ETA_B[0]) / PLANCK18_ETA_B[0] < 1e-5)

    # 2. 7-Point One-at-a-Time Retuned PDG 2024 +/-1sigma Exact-Rational Full-14D Global-Minimum Dynamical-H_15 SOS Scan
    # (U(1)_B-symmetric 203-sc sector; R_Z=0.67, tan_beta=1.12, f_R(M_I)=0.50, H_15=(0.15,0.10,0.10),
    #  three positive-semidefinite SOS UV operators rho_det=2.4, lam_BD_perp=0.52, lam_BB=0.035;
    #  retuning alpha by +1 deg for m_t + 1sig and log10(M_I) by ~+/-0.04 dex for alpha_s +/- 1sig):
    print("  Running 7-point one-at-a-time PDG 2024 +/-1sigma full-14D global-min SOS sensitivity scan...", flush=True)
    ctx = s2.Dynamical203Context()
    pdg_anchor = {
        "R_Z": 0.67,
        "tan_beta": 1.12,
        "fR_MI": 0.50,
        "lam_H1": 0.15,
        "lam_H2": 0.10,
        "lam_HP": 0.10,
        "rho_det_holo1R": 2.4,
        "lam_BD_perp": 0.52,
        "lam_BB": 0.035,
    }
    mt0, dmt = PDG2024["m_t_GeV"]
    as0, das = PDG2024["alpha_s_MZ"]
    mh0, dmh = PDG2024["M_h_GeV"]
    pdg_cases = [
        ("PDG_central",        9.450, 54.0, mt0,       as0,       mh0),
        ("m_t_minus_1sig",     9.450, 54.0, mt0 - dmt, as0,       mh0),
        ("m_t_plus_1sig",      9.450, 55.0, mt0 + dmt, as0,       mh0),
        ("alpha_s_minus_1sig", 9.492, 54.0, mt0,       as0 - das, mh0),
        ("alpha_s_plus_1sig",  9.405, 54.0, mt0,       as0 + das, mh0),
        ("M_h_minus_1sig",     9.450, 54.0, mt0,       as0,       mh0 - dmh),
        ("M_h_plus_1sig",      9.450, 54.0, mt0,       as0,       mh0 + dmh),
    ]
    pdg_scan = []
    for tag, lg_mi, al_deg, mt, als, mh in pdg_cases:
        r = ctx.evaluate_two_stage(
            label=f"D_PDG_{tag}",
            lgMI=lg_mi,
            al=al_deg,
            tb=pdg_anchor["tan_beta"],
            R_Z=pdg_anchor["R_Z"],
            fR_I=pdg_anchor["fR_MI"],
            include_H15=True,
            lam_H1=pdg_anchor["lam_H1"],
            lam_H2=pdg_anchor["lam_H2"],
            lam_HP=pdg_anchor["lam_HP"],
            rho_det=pdg_anchor["rho_det_holo1R"],
            lam_BD_perp=pdg_anchor["lam_BD_perp"],
            lam_BB=pdg_anchor["lam_BB"],
            require_neutral_min=True,
            m_t=mt,
            alpha_s=als,
            m_h=mh,
            n_sos_slices=3,
            n_kkt_slices=20,
        )
        cs = r["block_pd_sos_and_kkt_stability"]
        nv = r["neutral_DeltaR_vacuum_check"]
        _check(cs["evaluated_slices_passed"] is True)
        _check((nv["neutral_rank1_strict_global_min_of_VD"] is True
                and nv["m2_doubly_charged_over_vR2"] > 0.0
                and nv["orthogonal_bidoublet_tachyon_free"] is True
                and nv["m2_orthogonal_bidoublet_over_vR2"] > 0.0
                and nv["full_14x14_vacuum_tachyon_free"] is True
                and nv["full_14D_exact_rational_global_min_certified"] is True
                and nv["V_bI2_minus_V_neutral_over_vR4"] > 0.0))
        _check(r["scales"]["MC_GeV"] > 7.9e14)
        _check(r["quartics_MI"]["lam_p"] > 0.0)
        _check(0.0 < r["Xi_star"] < 11.0 / 6.0)
        _check(r["pheno"]["tau_p_over_SK"] > 50.0)
        row = {
            "case": tag,
            "log10_MI": lg_mi,
            "alpha_deg": al_deg,
            "m_t_GeV": mt,
            "alpha_s_MZ": als,
            "M_h_GeV": mh,
            "MC_GeV": r["scales"]["MC_GeV"],
            "MX_GeV": r["scales"]["MX_GeV"],
            "gX": r["scales"]["gX"],
            "Xi_star": r["Xi_star"],
            "c3_MI": nv["c3_MI"],
            "c5_MI": nv["c5_MI"],
            "m2_doubly_charged_over_vR2": nv["m2_doubly_charged_over_vR2"],
            "m2_orthogonal_bidoublet_over_vR2": nv["m2_orthogonal_bidoublet_over_vR2"],
            "hess14_full_vs_analytic_err": nv["hess14_full_vs_analytic_err"],
            "V_bI2_minus_V_neutral_over_vR4": nv["V_bI2_minus_V_neutral_over_vR4"],
            "Q4_global14_min_rational_pivot": nv["Q4_global14_min_rational_pivot"],
            "lam_p_MI": r["quartics_MI"]["lam_p"],
            "min_gamma_SOS_S202_3slices": cs["min_gamma_SOS_numerical_margin"],
            "minV_14_KKT_20slices": cs["minV_14_exact_rational_kkt"],
            "min_lam_SM": cs["min_lam_SM_mt_to_MI"],
            "tau_p_yr_calibrated": r["pheno"]["tau_p_yr"],
            "tau_p_over_SK": r["pheno"]["tau_p_over_SK"],
            "tau_p_over_HyperK_1t10y": r["pheno"]["tau_p_over_HyperK_1tank_10yr"],
            "neutral_rank1_strict_global_min_of_VD": True,
            "full_14x14_vacuum_tachyon_free": True,
            "full_14D_exact_rational_global_min_certified": True,
            "evaluated_slices_block_pd_and_kkt_passed": True,
        }
        pdg_scan.append(row)
        print(f"    [{tag:18s}] MC={row['MC_GeV']:.2e} MX={row['MX_GeV']:.2e} Xi*={row['Xi_star']:.4f} "
              f"m2++={row['m2_doubly_charged_over_vR2']:+.4f} m2_perp={row['m2_orthogonal_bidoublet_over_vR2']:+.4f} "
              f"Q4_piv={row['Q4_global14_min_rational_pivot']:.5f} SOS_est={row['min_gamma_SOS_S202_3slices']:+.6f} "
              f"KKT14={row['minV_14_KKT_20slices']:+.6f} lSM={row['min_lam_SM']:+.5f} SK={row['tau_p_over_SK']:.0f}x [ALL PASS]", flush=True)

    pdg_summary = {
        "scan_type": "One-at-a-time +/-1sigma retuned sensitivity scan (3 SOS slices on [M_C,M_X], 20 KKT slices on [M_I,M_C], exact full 14x14 Hessian + exact-rational 4x4 Q_glob global-14D minimum certificate)",
        "anchor_inputs": pdg_anchor,
        "n_passed": len(pdg_scan),
        "n_total": len(pdg_cases),
        "log10_MI_range": [min(x["log10_MI"] for x in pdg_scan), max(x["log10_MI"] for x in pdg_scan)],
        "alpha_deg_range": [min(x["alpha_deg"] for x in pdg_scan), max(x["alpha_deg"] for x in pdg_scan)],
        "MC_range_GeV": [min(x["MC_GeV"] for x in pdg_scan), max(x["MC_GeV"] for x in pdg_scan)],
        "MX_range_GeV": [min(x["MX_GeV"] for x in pdg_scan), max(x["MX_GeV"] for x in pdg_scan)],
        "Xi_star_range": [min(x["Xi_star"] for x in pdg_scan), max(x["Xi_star"] for x in pdg_scan)],
        "m2_doubly_charged_over_vR2_range": [min(x["m2_doubly_charged_over_vR2"] for x in pdg_scan), max(x["m2_doubly_charged_over_vR2"] for x in pdg_scan)],
        "m2_orthogonal_bidoublet_over_vR2_range": [min(x["m2_orthogonal_bidoublet_over_vR2"] for x in pdg_scan), max(x["m2_orthogonal_bidoublet_over_vR2"] for x in pdg_scan)],
        "max_hess14_full_err": max(x["hess14_full_vs_analytic_err"] for x in pdg_scan),
        "min_V_bI2_minus_V_neutral_over_vR4": min(x["V_bI2_minus_V_neutral_over_vR4"] for x in pdg_scan),
        "min_Q4_global14_rational_pivot": min(x["Q4_global14_min_rational_pivot"] for x in pdg_scan),
        "min_gamma_SOS_S202_floor_outward": _floor_dec(min(x["min_gamma_SOS_S202_3slices"] for x in pdg_scan), 6),
        "minV_14_KKT_floor_outward": _floor_dec(min(x["minV_14_KKT_20slices"] for x in pdg_scan), 6),
        "min_lam_SM_floor_outward": _floor_dec(min(x["min_lam_SM"] for x in pdg_scan), 5),
        "tau_p_range_yr": [min(x["tau_p_yr_calibrated"] for x in pdg_scan), max(x["tau_p_yr_calibrated"] for x in pdg_scan)],
        "tau_p_over_SK_range": [min(x["tau_p_over_SK"] for x in pdg_scan), max(x["tau_p_over_SK"] for x in pdg_scan)],
        "tau_p_over_HyperK_range": [min(x["tau_p_over_HyperK_1t10y"] for x in pdg_scan), max(x["tau_p_over_HyperK_1t10y"] for x in pdg_scan)],
    }

    # 3. Unified 7-Channel Real-Data Confrontation Table (Appendix A):
    d1 = j2["paper16_203sc_dynamical_H15_SOS_benchmarks"][0]
    ax0 = pq["axion_regimes"][0]
    ax1 = pq["axion_regimes"][1]
    fl_rec = fl["algebraic_reconstruction_residuals_19obs_plus_m1"]
    fl_sv = fl["trajectory_singular_values"]
    fl_cg = fl["cg_cancellation_and_ynu_over_yt"]
    lep_h = lep["hierarchical_upper_envelope_run"]
    real_data_confrontation = [
        {
            "sector": "EW / Higgs mass & stability (PDG 2024; U(1)_B-symmetric 203sc sector)",
            "experiment": "M_h = 125.20 +/- 0.11 GeV, m_t = 172.57 +/- 0.29 GeV, alpha_s = 0.1180 +/- 0.0009",
            "prediction": (f"7/7 one-at-a-time retuned PDG +/-1sig (fitted Xi* in [{_floor_dec(pdg_summary['Xi_star_range'][0], 4):.4f}, "
                           f"{_ceil_dec(pdg_summary['Xi_star_range'][1], 4):.4f}] < 11/6, exact-rational 4x4 certified unique strict global 14D neutral Delta_R^0 min with "
                           f"m^2_++/v_R^2 in [{_floor_dec(pdg_summary['m2_doubly_charged_over_vR2_range'][0], 4):.4f}, {_ceil_dec(pdg_summary['m2_doubly_charged_over_vR2_range'][1], 4):.4f}], "
                           f"m^2_perp/v_R^2 in [{_floor_dec(pdg_summary['m2_orthogonal_bidoublet_over_vR2_range'][0], 4):.4f}, {_ceil_dec(pdg_summary['m2_orthogonal_bidoublet_over_vR2_range'][1], 4):.4f}], "
                           f"Q4_piv >= {_floor_dec(pdg_summary['min_Q4_global14_rational_pivot'], 5):.5f}): "
                           f"block-PD SOS est(S^202) >= +{pdg_summary['min_gamma_SOS_S202_floor_outward']:.6f} "
                           f"(3 slices), exact KKT14 >= +{pdg_summary['minV_14_KKT_floor_outward']:.6f}, min lam_SM >= +{pdg_summary['min_lam_SM_floor_outward']:.5f}"),
            "status": "Fitted Xi* + exact global 14D min + SOS/KKT",
        },
        {
            "sector": "3-Gen Quarks, CKM & Charged Leptons (Huang & Zhou 2020 Tables 2-3 / PDG 2024; PQ-10F)",
            "experiment": "6 quark masses, 4 CKM parameters, 3 charged-lepton masses",
            "prediction": (f"Non-PQ-Yukawa algebraic inversion (tan_beta=3.5): mass/J rel err <= {_ceil_sci(fl_rec['max_mass_rel_err'], 3)}, "
                           f"end-to-end mixing abs err <= {_ceil_sci(fl_rec['max_mixing_abs_err'], 3)}, 400-pt sampled max sv = {fl_sv['trajectory_max_sv_full_400pts']:.3f} < 3.545"),
            "status": "Exact algebraic reconstruction (perturbative)",
        },
        {
            "sector": "Neutrinos & Sum of Masses (NuFIT 6.0 IC24 w/ SK / Planck / DESI 2024; PQ-10F)",
            "experiment": "NuFIT 6.0 IC24 NO (2 dm^2 + 4 PMNS); Planck <0.12 eV; DESI 2024 <0.072 eV (>=0 prior)",
            "prediction": (f"Casas-Ibarra Type-I seesaw (chosen m_1=2.0 meV): sum m_nu = {fl['masses_at_MI_GeV']['sum_m_nu_eV']:.4f} eV (<0.072 eV); "
                           f"y_nu/y_t(M_I) = {fl_cg['ynu_over_yt_at_MI']:.3e} (CG@M_C cancellation {fl_cg['cg_cancellation_factor_at_MC']:.1f}x)"),
            "status": "Reconstructed (DESI-safe; chosen m_1)",
        },
        {
            "sector": "Baryon Asymmetry (Planck 2018; PQ-10F unflavored rate model)",
            "experiment": "eta_B = (6.12 +/- 0.04)e-10",
            "prediction": (f"Hierarchical upper-envelope run disfavored ({lep_h['shortfall_no_WR_DI_plus_washout']:.1f}x DI x {lep_h['incremental_WR_washout_factor']:.2f}x WR = "
                           f"{lep_h['total_shortfall_below_Planck']:.1f}x low); signed quasi-degenerate N1~N2 (M1=6.0e7 GeV, fitted delta={lep_r['delta_res_fitted']:.2e}) gives exact +{lep_r['eta_B_with_WR']:.2e}"),
            "status": "Fitted delta_res (unflavored model)",
        },
        {
            "sector": "Strong CP & QCD Axion (SN 1987A / GHz-band haloscopes / IAXO; PQ-10F)",
            "experiment": "f_a >= 4e8 GeV (SN 1987A); Omega_a h^2 <= 0.12",
            "prediction": (f"1-Weyl 10_F KSVZ-GUT (N_DW=1, E/N=8/3, -I_4=(-1)^{{3(B-L)}} stable 10_F): locked v_R gives f_a={ax0['f_a_GeV']:.2e} GeV "
                           f"({ax0['SN1987A_safety_ratio']:.2f}x SN87A, m_a={ax0['m_a_meV']:.3f} meV, below nominal IAXO, low-T_RH<=5e7 GeV compatible w/ z0=1.2 lepto); "
                           f"decoupled v_sig=9e11 gives 100% DM (PDG Eq. 90.22 harmonic) at {ax1['m_a_meV']*1e3:.2f} ueV (1.53 GHz, directly above ADMX 2021/2025; T_RH~1e9 GeV < M_10F/45)"),
            "status": "Consistent (SN 1987A safe; low-T_RH branch)",
        },
        {
            "sector": "Proton Decay p -> e+ pi0 (Super-K / Hyper-K; calibrated extrapolation)",
            "experiment": "tau_p > 2.4e34 yr (Super-K 90% CL); Hyper-K 1-tank 10-yr ~ 7.8e34 yr",
            "prediction": (f"Calibrated M_X^4/g_X^4 scaling: D1 = {d1['pheno']['tau_p_yr']:.2e} yr ({d1['pheno']['tau_p_over_SK']:.1f}x SK, {d1['pheno']['tau_p_over_HyperK_1tank_10yr']:.1f}x HK10); "
                           f"7/7 PDG [{_floor_dec(pdg_summary['tau_p_over_SK_range'][0], 1):.1f}, {_ceil_dec(pdg_summary['tau_p_over_SK_range'][1], 1):.1f}]x SK ([{_floor_dec(pdg_summary['tau_p_over_HyperK_range'][0], 1):.1f}, {_ceil_dec(pdg_summary['tau_p_over_HyperK_range'][1], 1):.1f}]x HK10); PQ-10F {pq['so10_10F_ksvz_gut_resolution']['tau_p_over_SK']:.1f}x SK"),
            "status": "Safe beyond Super-K & 10-yr Hyper-K",
        },
        {
            "sector": "Short-Range Gravity / Ghost-Freedom (Lee et al. 2020 Eot-Wash)",
            "experiment": "Yukawa lambda < 38.6 um (95% CL -> 5.112e-3 eV characteristic scale)",
            "prediction": (f"Flat-background BGKM-WH spin-2 (+1/2, -1/6): winding=1.000000000000, GR conserved-source exchange, "
                           f"erf core; GUT M_X / Lambda_EotWash length ratio = {eot_ratio:.2e}x"),
            "status": "Pass (flat quadratic; non-pert. open)",
        },
    ]

    # 4. Aligned 10-Row Paper XIV -> Paper XV -> Paper XVI UV-Completeness Scorecard:
    scorecard = [
        {"item": "1. Fuzzy Horizon & Covariant Spin-2 Quadratic Action",
         "paper14": "Scalar 2D->4D only (no spin-2)",
         "paper15": "Scalar WH master eq (no spin-2 / fuzzy horizon)",
         "paper16": "CLOSED (flat quadratic / scalar bridge): BGKM-WH (+1/2,-1/6, GR exchange, winding=1) + (1+1)xS^2_N scalar d_s=2->3.99974->2 + shifted scalar KK l=0..9",
         "status": "Closed (flat quad./scalar)"},
        {"item": "2. Ghost-Free Entire Action (Order <= 1)",
         "paper14": "Polynomial T_6 (4 complex ghosts)",
         "paper15": "Scalar f_WH(z)=z exp(a z/t2) + HMC",
         "paper16": "CLOSED (quadratic): Extended to covariant flat-background spin-2 BGKM-WH + shifted scalar KK l=0..9 (all winding=1.000000000000)",
         "status": "Closed (quadratic)"},
        {"item": "3. Dynamical Pati-Salam Breaking Scale M_C",
         "paper14": "Imposed EFT cutoff (no Higgs)",
         "paper15": "Imposed M_C (188 scalars lack G_3221 singlet)",
         "paper16": f"CLOSED (dynamical): Real H_15(15,1,1)_R (203 sc., 55=43+12 quartics), Li (1974) global T^15 vacuum verified at matched M_C quartics, 2-loop pure-gauge unif (No-Go-A cut {j2['no_go_A_exact_pure_gauge_boundaries']['lgMI_MC_eq_7p90e14_pure60sc']:.3f}; sampled safe [9.40,9.45])",
         "status": "Closed (dynamical)"},
        {"item": "4. Equivariant Block-PD SOS, Exact KKT & Full 14x14 Neutral Vacuum (No-Go C)",
         "paper14": "Empirical 188-sc L-BFGS-B upper bound only",
         "paper15": "Exact KKT on S^13; L-BFGS-B on S^187 (No-Go C c3>0 saddle)",
         "paper16": "ADDRESSED (evaluated slices, U(1)_B sector): Exposes minimal-CCvS No-Go C double tachyon (c3>0 & m^2_perp<0) on G1/G3/G4 and resolves it on D1-D3 & 7/7 PDG via three positive-semidefinite SOS UV terms in the 55-coupling basis (holo-1R, BD-perp, BB) with exact-rational 4x4 Sylvester-minor proof of unique strict global 14D neutral Delta_R^0 minimality (m^2_++>0, m^2_perp>0, Q_glob>0), exact-rational block-PD SOS (200-pt map <=1.28e-14) on S^187/S^202, plus exact S^13 & M_I-slice S^15 KKT",
         "status": "Exact global 14D min + SOS/KKT"},
        {"item": "5. Strong CP Problem & Peccei-Quinn Axion",
         "paper14": "Unaddressed",
         "paper15": "Bidoublet U(1)_B symmetry only (no axion field)",
         "paper16": f"CLOSED (anomaly-free, low-T_RH stable-relic branch): Constructive universal 1-bi no-go & 2-bi DFSZ-I scanned M_I 3-gen seesaw tension (sigma_max(M_D)~{pq['two_bidoublet_dfsz_I_extension']['scanned_3gen_UR_indep_min_sigma_max_MD_GeV']:.3f} GeV, f_R3~{pq['two_bidoublet_dfsz_I_extension']['implied_fR3_no_cancellation']:.2f}); 1-Weyl SO(10) 10_F KSVZ-GUT (N_DW=1, E/N=8/3, threshold-matched unif; -I_4-stable low-T_RH branch, PDG Eq. 90.22 DM at 9e11 GeV / 6.32 ueV)",
         "status": "Closed (KSVZ-GUT)"},
        {"item": "6. Full 3-Generation Non-PQ-Yukawa Flavor & CG y_nu/y_t Suppression",
         "paper14": "1-generation (3rd gen only)",
         "paper15": "1-generation (3rd gen only)",
         "paper16": f"CLOSED (PQ-10F gauge-Yukawa benchmark): Exact 19-obs + m_1 end-to-end algebraic inversion (mass err {fl_rec['max_mass_rel_err']:.2e}), MV-verified 1-loop matrix RGEs (400-pt sampled max sv {fl_sv['trajectory_max_sv_full_400pts']:.3f} < 3.545), CG@M_C cancellation {fl_cg['cg_cancellation_factor_at_MC']:.1f}x",
         "status": "Closed (3-gen flavor)"},
        {"item": "7. Thermal Leptogenesis with W_R Scattering",
         "paper14": "Not evaluated",
         "paper15": "Untested (M_R3 only)",
         "paper16": f"CLOSED (PQ-10F unflavored rate model): Hierarchical upper-envelope run disfavored ({lep_h['total_shortfall_below_Planck']:.1f}x low); signed quasi-degenerate N1~N2 (delta={lep_r['delta_res_fitted']:.2e}) matches exact Planck +6.12e-10",
         "status": "Closed (quasi-degen.)"},
        {"item": "8. Non-Perturbative 4D Matrix-Geometry Continuum Limit & Spin-2 Graviton",
         "paper14": "4D N=8..15 HMC (first-order barrier)",
         "paper15": "96-chain N=8..15 HMC + deformed WH HMC",
         "paper16": "OPEN: Non-perturbative dynamical emergence of massless spin-2 graviton, curved tensor KK modes, & continuum limit beyond finite-N HMC",
         "status": "Open (next frontier)"},
        {"item": "9. All-Loop Unitarity, Exact Symbolic SOS Map & Combined Non-U(1)_B + sigma + 10_F SOS/Vacuum",
         "paper14": "Open",
         "paper15": "Open",
         "paper16": "OPEN: Non-perturbative Cutkosky/Anselmi unitarity, exact symbolic Gram-map & interval ODE enclosures, and full non-U(1)_B (bidoublet-phase-breaking) + sigma + 10_F quartic SOS plus vacuum charge preservation & orthogonal-bidoublet positivity on PQ-10F",
         "status": "Open (next frontier)"},
        {"item": "10. Dynamical Origin of M_I/M_C Hierarchy, PQ Quality & Flavor/delta_res",
         "paper14": "Open",
         "paper15": "Open",
         "paper16": f"OPEN: Natural radiative/flavor-symmetry origin for v_EW << M_I << M_C, Planck-scale PQ quality (plus extra fields/(-1)^{{3(B-L)}} breaking if decaying 10_F desired), reheating-peak relic yield, flavored washout, and quasi-degenerate delta_res = {lep_r['delta_res_fitted']:.2e}",
         "status": "Open (model-building)"},
    ]

    payload = {
        "schema_version": "paper16_script4_v3",
        "prerequisites_verified": {
            "script1_all_passed": True,
            "script2_all_passed": True,
            "script3_all_green": True,
        },
        "pdg2024_7pt_dynamical_h15_sos_scan": pdg_scan,
        "pdg2024_7pt_summary": pdg_summary,
        "unified_real_data_confrontation": real_data_confrontation,
        "uv_completeness_scorecard_p14_p15_p16": scorecard,
        "all_assertions_passed": True,
    }
    out_path = ANC_DIR / "paper16_pheno_scorecard_results.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Saved: {out_path} (7/7 PDG 2024 +/-1sigma SOS sensitivity scan PASS!)", flush=True)


if __name__ == "__main__":
    main()
