#!/usr/bin/env python3
"""
Paper XV (Part II, Paper 5) -- Standalone Verification Script 4 (Permanent Real-Data Appendix A):
PDG 2024 7-Point Retuned 1D Feasibility Checks on Benchmark G1 (via shared Script 2 TwoStageContext),
External NuFIT 6.0 / Planck 2018 / DESI 2024 Kinematic Neutrino Mass-Sum Inversions,
Super-Kamiokande / Hyper-Kamiokande Proton-Decay Comparison, Rank-1 Leptogenesis Scope Audit,
and Dynamically Derived 7-Row Paper XIV -> Paper XV UV-Completeness Scorecard.

100% standalone inside anc/, pure 7-bit ASCII, deterministic, zero PyTorch (NumPy/SciPy).
Outputs: anc/pheno_real_data_2stage_scorecard_results.json (LF, timing-free for deterministic SHA-256).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
from pathlib import Path
import sys
import time

from scipy.optimize import brentq


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

ANC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ANC_DIR))
import verify_two_stage_188_to_14_global_stability as s2

OUT_JSON = ANC_DIR / "pheno_real_data_2stage_scorecard_results.json"
S1_JSON = ANC_DIR / "ghostfree_entire_action_results.json"
S2_JSON = ANC_DIR / "two_stage_188_to_14_global_stability_results.json"
HMC_JSON = ANC_DIR / "4d_hmc_phase_diagram_and_endpoint_results.json"

# Empirical 2024-2025 observational benchmarks
PDG2024 = {
    "M_Z_GeV": 91.1880, "M_Z_err": 0.0020,
    "M_W_GeV": 80.3692,
    "M_h_GeV": 125.20, "M_h_err": 0.11,
    "m_t_GeV": 172.57, "m_t_err": 0.29,
    "alpha_s_MZ": 0.1180, "alpha_s_err": 0.0009,
    "v_EW_GeV": 246.22,
}
NUFIT6 = {
    "dm2_21_eV2": 7.49e-5,
    "dm2_31_NO_eV2": 2.513e-3,
    "dm2_32_IO_eV2": -2.484e-3,
}
COSMO_AND_PROTON = {
    "Planck2018_sum_mnu_eV": 0.12,
    "Planck2018_provenance": "Planck 2018 TT,TE,EE+lowE+lensing+BAO, 95% CL, flat LCDM (arXiv:1807.06209)",
    "DESI2024_sum_mnu_eV": 0.072,
    "DESI2024_provenance": "DESI 2024 BAO + CMB, 95% CL, flat LCDM, sum(m_nu) >= 0 prior (0.113 eV under sum(m_nu) >= 0.059 eV prior; arXiv:2404.03002)",
    "DESI2024_sum_mnu_ge0p059_prior_eV": 0.113,
    "SuperK2020_tau_p_yr": 2.4e34,
    "HyperK_1tank_10yr_90CL_sensitivity_yr": 7.8e34,
    "HyperK_provenance": "Hyper-Kamiokande Design Report (arXiv:1805.04163), 1-tank 10-yr 90% CL sensitivity for p -> e+ pi0",
    "Davidson_Ibarra_MR1_min_GeV": 1.0e9,
}


def _num(x, sig: int = 8):
    return s2._num(x, sig)


def main():
    t0 = time.perf_counter()
    print("=== PAPER XV SCRIPT 4: REAL-DATA APPENDIX A (SHARED SCRIPT 2 CONTEXT) ===", flush=True)

    # Single source of truth: reuse Script 2's exact 188->14 context (zero duplicated RGEs!)
    ctx = s2.TwoStageContext()

    # 1. Seven retuned 1D PDG 2024 +-1 sigma feasibility checks at FIXED Benchmark G1
    #    (log10_MI = 9.62, alpha = 71 deg, tan_beta = 1.25, R_Z = 0.67, f_R(M_I) = 1.54).
    #    Each row shifts one input at a time while refitting Xi* to M_h and holding M_I fixed.
    G1_LGMI, G1_AL, G1_TB, G1_RZ, G1_FR = 9.62, 71.0, 1.25, 0.67, 1.54
    pdg_rows = []
    for tag, mt, as_, mh in [
        ("Central", 172.57, 0.1180, 125.20),
        ("mt+1sig", 172.86, 0.1180, 125.20),
        ("mt-1sig", 172.28, 0.1180, 125.20),
        ("as+1sig", 172.57, 0.1189, 125.20),
        ("as-1sig", 172.57, 0.1171, 125.20),
        ("Mh+1sig", 172.57, 0.1180, 125.31),
        ("Mh-1sig", 172.57, 0.1180, 125.09),
    ]:
        rec = ctx.evaluate_benchmark(
            f"PDG_{tag}", G1_LGMI, G1_AL, G1_TB, G1_RZ, G1_FR,
            xi_bracket=(0.01, 1.40), m_t=mt, alpha_s=as_, m_h=mh,
            n_slices_188=7, n_slices_14=30, assert_all_green=True,
        )
        g_stab = rec["stability_checks"]
        p_gate = rec["pheno_gates"]
        lP = rec["quartics_MI"]["lam_p"]
        tau_p = p_gate["tau_p_yr"]
        _check(lP > 0.0 and g_stab["minV_188_multistart_all_converged"] and p_gate["all_6_of_6_gates_green"])
        pdg_rows.append({
            "tag": tag,
            "check_type": "retuned_1D_PDG_feasibility_fixed_MI",
            "log10_MI": G1_LGMI,
            "m_t_GeV": mt,
            "alpha_s_MZ": as_,
            "M_h_GeV": mh,
            "MI_GeV": rec["scales"]["MI_GeV"],
            "MC_GeV": rec["scales"]["MC_GeV"],
            "MX_GeV": rec["scales"]["MX_GeV"],
            "Xi_star": rec["Xi_star"],
            "minV_188_multistart_analytic_grad": g_stab["minV_188_multistart_analytic_grad"],
            "minV_188_multistart_all_converged": g_stab["minV_188_multistart_all_converged"],
            "minV_14_exact_kkt": g_stab["minV_14_exact_kkt"],
            "min_lam_SM_mt_to_MI": g_stab["min_lam_SM_mt_to_MI"],
            "lam_p_MI": lP,
            "tau_p_yr": tau_p,
            "tau_p_over_SK": p_gate["tau_p_over_SK"],
            "tau_p_over_HyperK_1tank_10yr": _num(tau_p / COSMO_AND_PROTON["HyperK_1tank_10yr_90CL_sensitivity_yr"]),
            "M_R3_GeV": p_gate["M_R3_GeV"],
            "seesaw_ratio_NuFIT6": p_gate["seesaw_ratio_NuFIT6"],
            "all_6_of_6_green": p_gate["all_6_of_6_gates_green"],
        })

    # 2. External kinematic NuFIT 6.0 NO & IO mass-sum inversions + rank-1 leptogenesis scope
    m1_NO = 0.0
    m2_NO = math.sqrt(NUFIT6["dm2_21_eV2"])
    m3_NO = math.sqrt(NUFIT6["dm2_31_NO_eV2"])
    sum_NO_min = m1_NO + m2_NO + m3_NO

    m3_IO = 0.0
    m2_IO = math.sqrt(abs(NUFIT6["dm2_32_IO_eV2"]))
    m1_IO = math.sqrt(abs(NUFIT6["dm2_32_IO_eV2"]) - NUFIT6["dm2_21_eV2"])
    sum_IO_min = m1_IO + m2_IO + m3_IO

    m1_planck_max = float(brentq(
        lambda x: x + math.sqrt(x ** 2 + NUFIT6["dm2_21_eV2"]) + math.sqrt(x ** 2 + NUFIT6["dm2_31_NO_eV2"]) - 0.12,
        0.0, 0.05,
    ))
    m1_desi_max = float(brentq(
        lambda x: x + math.sqrt(x ** 2 + NUFIT6["dm2_21_eV2"]) + math.sqrt(x ** 2 + NUFIT6["dm2_31_NO_eV2"]) - 0.072,
        0.0, 0.05,
    ))
    neutrino_and_lepto = {
        "note": "External kinematic inversions of NuFIT 6.0 oscillation splittings against Planck 2018 / DESI 2024; rank-1 truncation computes M_R3 only and does NOT test thermal leptogenesis (Davidson-Ibarra bounds M_R1).",
        "NO_min_sum_eV": _num(sum_NO_min, 5),
        "IO_min_sum_eV": _num(sum_IO_min, 5),
        "NO_passes_Planck2018_0.12eV": bool(sum_NO_min < 0.12),
        "NO_passes_DESI2024_0.072eV": bool(sum_NO_min < 0.072),
        "IO_passes_Planck2018_0.12eV": bool(sum_IO_min < 0.12),
        "IO_passes_DESI2024_0.072eV": bool(sum_IO_min < 0.072),
        "NO_m1_max_Planck2018_eV": _num(m1_planck_max, 5),
        "NO_m1_max_DESI2024_eV": _num(m1_desi_max, 5),
        "G1_M_R3_GeV": pdg_rows[0]["M_R3_GeV"],
        "Davidson_Ibarra_MR1_min_GeV": COSMO_AND_PROTON["Davidson_Ibarra_MR1_min_GeV"],
        "rank1_leptogenesis_status": f"UNTESTED_IN_RANK1 (only M_R3 = {pdg_rows[0]['M_R3_GeV']:.2e} GeV is nonzero; M_R1 and CP phases require 3-gen flavor completion)",
    }
    print(f"  [NuFIT 6.0 kinematic] NO min={sum_NO_min:.4f} eV (<Planck & <DESI), IO min={sum_IO_min:.4f} eV (<Planck, >DESI); "
          f"G1 M_R3={pdg_rows[0]['M_R3_GeV']:.2e} GeV (leptogenesis UNTESTED in rank-1)", flush=True)

    # 3. Dynamically read & verify Scripts 1, 2, and 3 JSONs (never emit unverified status if missing!)
    _check(S1_JSON.exists(), f"Missing prerequisite Script 1 output: {S1_JSON}")
    _check(S2_JSON.exists(), f"Missing prerequisite Script 2 output: {S2_JSON}")
    _check(HMC_JSON.exists(), f"Missing prerequisite Script 3 output: {HMC_JSON}")
    s1 = json.loads(S1_JSON.read_text(encoding="ascii"))
    s2_res = json.loads(S2_JSON.read_text(encoding="ascii"))
    hmc = json.loads(HMC_JSON.read_text(encoding="ascii"))
    _check(s1.get("all_assertions_passed") is True and s2_res.get("all_assertions_passed") is True and hmc.get("all_assertions_passed") is True)

    g_benches = s2_res["golden_benchmarks"]
    n_g_green = sum(1 for b in g_benches if b["pheno_gates"]["all_6_of_6_gates_green"])
    _check(n_g_green == len(g_benches) == 4)
    wh_wind = s1["theorem_3_1_complex_ghost_freedom"]["f_WH_master_cutoff"]["winding_f_R20_s05"]
    wh_uv_sq = [r["modes"]["UV"]["R_Z_sq"] for r in s1["theorem_3_2_nonflat_duhamel_rz"]["cutoffs"]["f_WH"]]
    tb_s = hmc["trackB_peak_scaling"]
    max_vz = max(abs(r["virial_z"]) for r in hmc["rows"])
    unres = [r["row_id"] for r in hmc["rows"] if r.get("phase_status") == "single_branch_unresolved"]
    trA_n15 = [r for r in hmc["rows"] if r["track"] == "TrackA" and r["N"] == 15]
    last_nonmix_g2 = max(r["g2"] for r in trA_n15 if r["mixing_status"] == "non_mixing")
    first_unim_g2 = min(r["g2"] for r in trA_n15 if r["phase_status"] == "unimodal_on_sampled_trajectories")
    hmc_summary = (
        f"Track A indicative crossover region in g_2 in [{last_nonmix_g2:.2f},{first_unim_g2:.2f}] at N=15 "
        f"(unresolved single-branch flagged: {unres}); "
        f"Track B finite-size coexistence evidence at c_adj=0: Xi_pool="
        f"{tb_s['N8']['Xi_max_pool']:.2f}->{tb_s['N10']['Xi_max_pool']:.2f}->{tb_s['N15']['Xi_max_pool']:.2f} "
        f"(N=10 peak U_4={tb_s['N10']['U4_binder_at_peak']:.3f}; max pooled |virZ|={max_vz:.2f})"
    )

    # 4. Aligned 7-row Paper XIV -> Paper XV UV-Completeness Scorecard (matches Table 7 1-to-1)
    c0 = pdg_rows[0]
    scorecard = [
        {
            "row": 1,
            "gate": "1. Finite-N / scalar spectral kernel pole-freedom",
            "paper14": "OPEN (T6 polynomial has Ostrogradsky poles)",
            "paper15": f"SCOPED PASS (f_WH(z)=z*exp(s*z) winding={wh_wind:.6f}, sole simple zero at z=0 in C for scalar kernel; continuum gauge-fixed spin-2 graviton remains open)",
        },
        {
            "row": 2,
            "gate": "2. Non-flat dynamical quartic softening R_Z < 1",
            "paper14": "PARTIAL (polynomial T6 only, Z4>0 & R_Z<1 with poles)",
            "paper15": f"CLOSED (f_WH achieves Z4>0 & squared UV R_Z={min(wh_uv_sq):.3f}..{max(wh_uv_sq):.3f} with single-zero scalar kernel; f_exp also softens but has complex poles)",
        },
        {
            "row": 3,
            "gate": "3. Full 188-sc G_422 positivity (multi-start upper bound)",
            "paper14": "OBSTRUCTED (No-Go A: rank-4 I4xI2 < 0 below 7.90e14 GeV)",
            "paper15": f"EMPIRICAL PASS (imposed M_C={c0['MC_GeV']:.2e} GeV EFT threshold decouples 166 colored + 8 heavy singlet modes; 7-slice analytic-grad L-BFGS-B min_found={c0['minV_188_multistart_analytic_grad']:+.5f} > 0 on G1, not an SOS global certificate)",
        },
        {
            "row": 4,
            "gate": "4. Intermediate G_3221 exact 14-sc positivity min V_14 > 0",
            "paper14": "N/A (single-stage G_422 -> SM)",
            "paper15": f"CERTIFIED PASS (exact 14-sc 6-coupling algebra + exact-rational 15-face KKT simplex QP across 30 slices: min V_14={c0['minV_14_exact_kkt']:+.5f} > 0 on G1, PQ benchmark)",
        },
        {
            "row": 5,
            "gate": "5. Absolute SM EW vacuum stability min lam_SM[m_t, M_I] > 0",
            "paper14": "METASTABLE (M_I=2.73e12 > SM instability ~1e10 GeV)",
            "paper15": f"CLOSED (M_I={c0['MI_GeV']:.2e} GeV < instability scale; min lam_SM={c0['min_lam_SM_mt_to_MI']:+.5f} > 0 on G1; positive across all 7 PDG 1D checks)",
        },
        {
            "row": 6,
            "gate": "6. Fitted Xi*<11/6 (M_h=125.20), SK/HK tau_p, NuFIT 6.0, leptogenesis",
            "paper14": "OBSTRUCTED in 188-sc (No-Go B: lam_H<0 at R_Z=1)",
            "paper15": f"SCOPED PASS ({n_g_green}/{len(g_benches)} G1..G4 + {len(pdg_rows)}/7 retuned 1D PDG checks at fixed M_I: Xi*={c0['Xi_star']:.4f}, lP={c0['lam_p_MI']:+.4f}, tau_p={c0['tau_p_yr']:.2e} yr={c0['tau_p_over_SK']:.0f}x SK / {c0['tau_p_over_HyperK_1tank_10yr']:.1f}x HK10; rank-1 seesaw<=1, leptogenesis UNTESTED)",
        },
        {
            "row": 7,
            "gate": "7. 4D (4,0) HMC 2D phase diagram & open UV frontier",
            "paper14": "1st-order coexistence at c_adj=1800, g2=-1",
            "paper15": f"MAPPED / OPEN ({hmc_summary}; open: dynamical (15,1,1) M_C breaking, non-PQ 3-gen flavor/leptogenesis, SOS V_188 proof, continuum spin-2 graviton)",
        },
    ]

    out = {
        "script": "verify_pheno_real_data_2stage_scorecard.py",
        "pdg2024_inputs": PDG2024,
        "nufit6_inputs": NUFIT6,
        "cosmo_and_proton_bounds": COSMO_AND_PROTON,
        "pdg2024_7point_retuned_1D_checks": pdg_rows,
        "neutrino_kinematics_and_leptogenesis_scope": neutrino_and_lepto,
        "uv_completeness_scorecard_7row": scorecard,
        "all_7_of_7_pdg_checks_green": all(r["all_6_of_6_green"] for r in pdg_rows),
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.2f} s. ALL 7/7 PDG 1D CHECKS 6/6 GREEN!", flush=True)


if __name__ == "__main__":
    main()
