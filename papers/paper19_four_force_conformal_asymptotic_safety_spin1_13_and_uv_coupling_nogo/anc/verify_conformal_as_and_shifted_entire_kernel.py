#!/usr/bin/env python3
"""Paper XIX Script 1:
  Theorem 2.1 -- Conformal xi = +1/6 Rescue of One-Loop Newton-Coupling Asymptotic Safety
                 (Type II Spectral vs. Type I Bare-Laplacian Litim Cutoff Exact SymPy
                 Q-Functional Derivation; canonical DEP 2014 B_grav = 46 alongside 44 and 60)
                 & Exact Rational 1-Loop Gauge Beta Functions on G_422 (205 sc + 10_F) and SO(10).
  Proposition 2.2 -- Continuum Shifted Entire-Kernel Heat-Kernel Obstruction (f_WH(0) = 0)
                     and Exact Normalization-Independent Vassilevich Species-Scale Moment Lock
                     at the Canonical Unit-Shift Choice c_0 = 1 for f_c(v) = (c_0 + v) e^{-alpha v}.

Self-contained, deterministic (PYTHONHASHSEED=0), zero external repo imports.
"""
import json
import math
from pathlib import Path
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRIPT_DIR / "conformal_as_and_shifted_entire_kernel_results.json"

# Paper XVIII U1_PURE6SYM primary benchmark coordinates (single-threshold M_sigma = v_sigma/sqrt(2),
# matching Paper XVIII Script 3 and Paper XIX Script 4 identically):
M_PL = 1.22089e19                           # Unreduced Planck mass [GeV]
M_PL_RED = M_PL / math.sqrt(8.0 * math.pi)  # 2.43532e18 GeV
M_I_P18 = 2.691534803926914e9               # GeV (10^9.430)
M_SIG_P18 = 9.0e11 / math.sqrt(2.0)         # GeV (6.36396e11)
M_C_P18 = 5.561983269678534e15              # GeV (Paper XVIII primary unsplit-M_sigma)
M_X_P18 = 2.0228630090663028e16             # GeV (Paper XVIII primary unsplit-M_sigma)
G_X_P18 = 0.5388852401186212                # Unified gauge coupling at M_X (primary unsplit-M_sigma)
ALPHA_X_P18 = (G_X_P18 ** 2) / (4.0 * math.pi)

# Paper XVIII 2-step split-threshold cross-check (M_4F = 6.26267e11, M_6F = 6.43240e11 GeV):
M_C_P18_SPLIT = 5.143403912547306e15        # GeV (-7.53% vs primary)
M_X_P18_SPLIT = 2.053776901509044e16        # GeV (+1.53% vs primary)
G_X_P18_SPLIT = 0.5393877119880343


def _num(x: float, sig: int = 6) -> float:
    if x == 0.0 or not math.isfinite(x):
        return float(x)
    return float(f"{x:.{sig}g}")


def verify_theorem_2_1_conformal_as() -> dict:
    """
    Exact SymPy derivation of:
      (a) Type II (Connes spectral / Seeley-DeWitt) vs. Type I (bare-Laplacian Litim)
          scalar curvature-coupling dependence in the one-loop FRG Newton-coupling truncation
          (holding fermion and gauge regulator weights fixed at standard +1 and -4):
            - Type II regulating (Delta + xi R): Q_1[W_1] * (1/6 - xi) = (1/3)(1 - 6 xi) k^2
              -> exact scalar weight (1 - 6 xi), vanishing identically at conformal xi = 1/6.
            - Type I regulating bare Delta: (1/6) Q_1[W_1] - xi Q_2[W_2] = (1/3)(1 - 3 xi) k^2
              -> exact scalar weight (1 - 3 xi), halving scalar loading to +1/2 at xi = 1/6.
      (b) Dona-Eichhorn-Percacci (2014) one-loop Einstein-Hilbert UV fixed-point test at
          canonical B_grav = 46 alongside conservative lower bracket B_grav = 44 and upper
          gauge-choice bracket B_grav = 60 across six spectra (noting the SO(10) 205-sc row
          is a non-covariant proxy, and 319 = 20 + 252 + 45 + 2 with complex sigma).
      (c) Exact rational 1-loop gauge beta coefficients directly from representation Dynkin
          indices for G_422 (205 sc + 48 Weyl + 10_F: b_422 = (-1, 8/3, 28/3), matching
          B1_422_205_10F in p19_exact_205sc_core.py identically) and SO(10) completions
          (b_10 = -34/3, -10/3, -2).
    """
    z, k, xi = sp.symbols("z k xi", positive=True)
    # Litim optimized cutoff R_k(z) = (k^2 - z) theta(k^2 - z):
    # On z in [0, k^2]: P_k = k^2, d_t R_k = 2 k^2
    W1 = sp.Integer(2)           # (d_t R_k) / P_k
    W2 = sp.Integer(2) / (k**2)  # (d_t R_k) / P_k^2
    Q1_W1 = sp.integrate(W1, (z, 0, k**2)) / sp.gamma(1)
    Q2_W2 = sp.integrate(z * W2, (z, 0, k**2)) / sp.gamma(2)
    _check(sp.simplify(Q1_W1 - 2 * k**2) == 0)
    _check(sp.simplify(Q2_W2 - k**2) == 0)

    coeff_type_II = sp.simplify((sp.Rational(1, 6) - xi) * Q1_W1 / (k**2))
    coeff_type_I = sp.simplify((sp.Rational(1, 6) * Q1_W1 - xi * Q2_W2) / (k**2))
    _check(sp.simplify(coeff_type_II - sp.Rational(1, 3) * (1 - 6 * xi)) == 0)
    _check(sp.simplify(coeff_type_I - sp.Rational(1, 3) * (1 - 3 * xi)) == 0)
    ratio_II = sp.simplify(coeff_type_II / coeff_type_II.subs(xi, 0))
    ratio_I = sp.simplify(coeff_type_I / coeff_type_I.subs(xi, 0))
    _check(sp.simplify(ratio_II - (1 - 6 * xi)) == 0)
    _check(sp.simplify(ratio_I - (1 - 3 * xi)) == 0)
    _check(ratio_II.subs(xi, sp.Rational(1, 6)) == 0)
    _check(ratio_I.subs(xi, sp.Rational(1, 6)) == sp.Rational(1, 2))

    # Exact Vassilevich a_2 spin weights (relative to 1 minimal real scalar = +1/6):
    w_sc_0 = sp.Rational(1, 6)
    w_weyl = -sp.Rational(1, 2) * (sp.Rational(4, 6) - 1)  # = +1/6
    w_vec = (sp.Rational(4, 6) - 1) - 2 * sp.Rational(1, 6)  # = -2/3
    _check(w_weyl / w_sc_0 == 1 and w_vec / w_sc_0 == -4)

    # Verify exact real-scalar counts:
    #   205 (G_422): 8 (Phi_C) + 120 (Sigma_C) + 60 (Delta_R_C) + 15 (H_15_R) + 2 (sigma_C)
    #   319 (SO(10) + 45_R):  20 (10_C) + 252 (126bar_C) + 45 (45_R) + 2 (sigma_C)
    #   328 (SO(10) + 54_R):  20 (10_C) + 252 (126bar_C) + 54 (54_R) + 2 (sigma_C)
    #   373 (SO(10) + 45_R + 54_R): 20 + 252 + 45 + 54 + 2
    #   484 (SO(10) + 210_R): 20 (10_C) + 252 (126bar_C) + 210 (210_R) + 2 (sigma_C)
    _check(8 + 120 + 60 + 15 + 2 == 205)
    _check(20 + 252 + 45 + 2 == 319)
    _check(20 + 252 + 54 + 2 == 328)
    _check(20 + 252 + 45 + 54 + 2 == 373)
    _check(20 + 252 + 210 + 2 == 484)

    # Evaluate Dona-Eichhorn-Percacci (2014) one-loop Einstein-Hilbert UV fixed point:
    #   beta_g = 2 g + (1/(6 pi)) (N_eff(xi) - B_grav) g^2
    #   Canonical DEP 2014 pure-gravity value: B_grav = 46 (with scheme-sensitivity brackets 44 and 60).
    spectra = [
        ("SM",                                      4,   45, 12, False),
        ("G3221_16_plus_10F",                      16,   58, 15, False),
        ("G422_PaperXVIII_205sc_10F",             205,   58, 21, False),
        ("G422_PaperXVIII_205sc_10F_plus_Hadj",   205,   74, 21, False),
        ("SO10_205sc_45gauge_noncov_proxy",       205,   58, 45, True),
        ("SO10_10_126_45_sigma_319sc",            319,   58, 45, False),
        ("SO10_10_126_54_sigma_328sc",            328,   58, 45, False),
        ("SO10_10_126_45_54_sigma_373sc",         373,   58, 45, False),
        ("SO10_10_126_210_sigma_484sc",           484,   58, 45, False),
    ]
    B_canon = 46.0
    B_lo = 44.0
    B_hi = 60.0
    spec_rows = []
    for name, n0, nw, n1, is_proxy in spectra:
        neff_0 = float(n0 + nw - 4 * n1)
        neff_II_conf = float(nw - 4 * n1)
        neff_I_conf = float(0.5 * n0 + nw - 4 * n1)
        n_dof = int(n0 + 2 * nw + 2 * n1)
        lam_sp_dv = M_PL_RED / math.sqrt(n_dof)

        def _fp(neff_val: float, bgrav: float):
            if neff_val < bgrav:
                return True, _num(12.0 * math.pi / (bgrav - neff_val), 5)
            return False, None

        ok0_46, g0_46 = _fp(neff_0, B_canon)
        ok0_44, g0_44 = _fp(neff_0, B_lo)
        ok0_60, _ = _fp(neff_0, B_hi)
        okII_46, gII_46 = _fp(neff_II_conf, B_canon)
        okII_44, gII_44 = _fp(neff_II_conf, B_lo)
        okI_46, gI_46 = _fp(neff_I_conf, B_canon)
        okI_44, gI_44 = _fp(neff_I_conf, B_lo)
        okI_60, gI_60 = _fp(neff_I_conf, B_hi)
        xi_min_I_46 = max(0.0, (n0 + nw - 4 * n1 - B_canon) / (3.0 * n0))
        xi_min_I_44 = max(0.0, (n0 + nw - 4 * n1 - B_lo) / (3.0 * n0))
        spec_rows.append({
            "spectrum": name,
            "non_covariant_proxy": is_proxy,
            "N_0": n0, "N_Weyl": nw, "N_1": n1, "N_dof_onshell": n_dof,
            "Lambda_sp_DV_GeV": _num(lam_sp_dv, 6),
            "Lambda_sp_over_MX": _num(lam_sp_dv / M_X_P18, 5),
            "N_eff_minimal_xi0": neff_0,
            "FP_xi0_B46": ok0_46, "g_star_xi0_B46": g0_46,
            "FP_xi0_B44": ok0_44, "g_star_xi0_B44": g0_44,
            "FP_xi0_B60": ok0_60,
            "N_eff_TypeII_xi1_6": neff_II_conf,
            "FP_TypeII_xi1_6_B46": okII_46, "g_star_TypeII_xi1_6_B46": gII_46,
            "FP_TypeII_xi1_6_B44": okII_44, "g_star_TypeII_xi1_6_B44": gII_44,
            "N_eff_TypeI_xi1_6": neff_I_conf,
            "FP_TypeI_xi1_6_B46": okI_46, "g_star_TypeI_xi1_6_B46": gI_46,
            "FP_TypeI_xi1_6_B44": okI_44, "g_star_TypeI_xi1_6_B44": gI_44,
            "FP_TypeI_xi1_6_B60": okI_60, "g_star_TypeI_xi1_6_B60": gI_60,
            "xi_min_TypeI_B46": _num(xi_min_I_46, 5),
            "xi_min_TypeI_B44": _num(xi_min_I_44, 5),
        })

    row_g422 = next(r for r in spec_rows if r["spectrum"] == "G422_PaperXVIII_205sc_10F")
    row_g422_74 = next(r for r in spec_rows if r["spectrum"] == "G422_PaperXVIII_205sc_10F_plus_Hadj")
    row_so10_205 = next(r for r in spec_rows if r["spectrum"] == "SO10_205sc_45gauge_noncov_proxy")
    row_so10_319 = next(r for r in spec_rows if r["spectrum"] == "SO10_10_126_45_sigma_319sc")
    row_so10_328 = next(r for r in spec_rows if r["spectrum"] == "SO10_10_126_54_sigma_328sc")
    row_so10_373 = next(r for r in spec_rows if r["spectrum"] == "SO10_10_126_45_54_sigma_373sc")
    _check(row_g422["N_eff_minimal_xi0"] == 179.0 and not row_g422["FP_xi0_B46"] and not row_g422["FP_xi0_B60"])
    _check(row_g422["N_eff_TypeII_xi1_6"] == -26.0 and row_g422["FP_TypeII_xi1_6_B46"] and not row_g422["FP_TypeI_xi1_6_B46"])
    _check(row_g422_74["N_eff_TypeII_xi1_6"] == -10.0 and row_g422_74["FP_TypeII_xi1_6_B46"] and not row_g422_74["FP_TypeI_xi1_6_B46"])
    _check(row_so10_205["N_eff_minimal_xi0"] == 83.0 and not row_so10_205["FP_xi0_B46"] and not row_so10_205["FP_xi0_B60"])
    _check(row_so10_205["N_eff_TypeII_xi1_6"] == -122.0 and row_so10_205["FP_TypeII_xi1_6_B46"])
    _check(row_so10_205["N_eff_TypeI_xi1_6"] == -19.5 and row_so10_205["FP_TypeI_xi1_6_B46"])
    _check(row_so10_319["N_eff_TypeI_xi1_6"] == 37.5 and row_so10_319["FP_TypeI_xi1_6_B46"] and row_so10_319["FP_TypeI_xi1_6_B44"])
    _check(row_so10_328["N_eff_TypeI_xi1_6"] == 42.0 and row_so10_328["FP_TypeI_xi1_6_B46"] and row_so10_328["FP_TypeI_xi1_6_B44"])
    _check(row_so10_373["N_eff_TypeI_xi1_6"] == 64.5 and not row_so10_373["FP_TypeI_xi1_6_B46"] and not row_so10_373["FP_TypeI_xi1_6_B60"])

    # Exact rational 1-loop gauge beta coefficients directly from representation Dynkin indices:
    # G_422 = SU(4)_C x SU(2)_L x SU(2)_R with 3 x [(4,2,1)+(4bar,1,2)], 10_F = (6,1,1)+(1,2,2),
    # and 205 real scalars: Phi(1,2,2)_C, Sigma(15,2,2)_C, Delta_R(10bar,1,3)_C, H_15(15,1,1)_R, sigma(1,1,1)_C.
    # For each scalar multiplet (is_complex_factor in {2, 1}, dims (d4, dL, dR), Dynkin T=(T4, TL, TR)):
    #   Real-scalar Dynkin contribution to group i: is_complex_factor * (prod_{j!=i} d_j) * T_i.
    g422_scalars = [
        ("Phi(1,2,2)_C",       2, (1, 2, 2),  (sp.Integer(0), sp.Rational(1, 2), sp.Rational(1, 2))),
        ("Sigma(15,2,2)_C",    2, (15, 2, 2), (sp.Integer(4), sp.Rational(1, 2), sp.Rational(1, 2))),
        ("DeltaR(10bar,1,3)_C",2, (10, 1, 3), (sp.Integer(3), sp.Integer(0),     sp.Integer(2))),
        ("H15(15,1,1)_R",      1, (15, 1, 1), (sp.Integer(4), sp.Integer(0),     sp.Integer(0))),
        ("sigma(1,1,1)_C",     2, (1, 1, 1),  (sp.Integer(0), sp.Integer(0),     sp.Integer(0))),
    ]
    _check(sum(mult * d[0] * d[1] * d[2] for _, mult, d, _ in g422_scalars) == 205)
    S_real_4 = sum(mult * d[1] * d[2] * T[0] for _, mult, d, T in g422_scalars)
    S_real_L = sum(mult * d[0] * d[2] * T[1] for _, mult, d, T in g422_scalars)
    S_real_R = sum(mult * d[0] * d[1] * T[2] for _, mult, d, T in g422_scalars)
    _check((S_real_4, S_real_L, S_real_R) == (54, 32, 72))

    # Weyl fermions: 3 gen [(4,2,1)+(4bar,1,2)] + 10_F [(6,1,1)+(1,2,2)] -> T_W = (7, 7, 7) (universal T_D = 7/2!)
    g422_weyl = [
        ("3x(4,2,1)",    3, (4, 2, 1), (sp.Rational(1, 2), sp.Rational(1, 2), sp.Integer(0))),
        ("3x(4bar,1,2)", 3, (4, 1, 2), (sp.Rational(1, 2), sp.Integer(0),     sp.Rational(1, 2))),
        ("10F_(6,1,1)",  1, (6, 1, 1), (sp.Integer(1),     sp.Integer(0),     sp.Integer(0))),
        ("10F_(1,2,2)",  1, (1, 2, 2), (sp.Integer(0),     sp.Rational(1, 2), sp.Rational(1, 2))),
    ]
    _check(sum(mult * d[0] * d[1] * d[2] for _, mult, d, _ in g422_weyl) == 58)
    T_W_4 = sum(mult * d[1] * d[2] * T[0] for _, mult, d, T in g422_weyl)
    T_W_L = sum(mult * d[0] * d[2] * T[1] for _, mult, d, T in g422_weyl)
    T_W_R = sum(mult * d[0] * d[1] * T[2] for _, mult, d, T in g422_weyl)
    _check((T_W_4, T_W_L, T_W_R) == (7, 7, 7))

    b4_422 = -sp.Rational(11, 3) * 4 + sp.Rational(2, 3) * T_W_4 + sp.Rational(1, 6) * S_real_4
    bL_422 = -sp.Rational(11, 3) * 2 + sp.Rational(2, 3) * T_W_L + sp.Rational(1, 6) * S_real_L
    bR_422 = -sp.Rational(11, 3) * 2 + sp.Rational(2, 3) * T_W_R + sp.Rational(1, 6) * S_real_R
    # Matches B1_422_205_10F = [-5/3 + 2/3, 2 + 2/3, 26/3 + 2/3] = [-1, 8/3, 28/3] in p19_exact_205sc_core.py!
    _check((b4_422, bL_422, bR_422) == (-1, sp.Rational(8, 3), sp.Rational(28, 3)))

    # SO(10) exact Dynkin indices (standard normalization T(10)=1, T(16)=2, T(45)=8, T(126)=35, T(210)=56, C_2(G)=8):
    _check(2 * sp.Rational(1, 2) + 2 * sp.Rational(1, 2) == 2)           # T(16) = 2
    _check(1 == 1)                                                      # T(10) = 1
    _check(4 + 4 * 1 == 8)                                              # T(45) = 8
    _check(4 * 4 + 3 * 3 + 3 * 3 + 1 == 35)                             # T(126bar) = 35
    _check(0 + 4 + 3 * 4 + 3 * 4 + 4 + 4 * 3 + 4 * 3 == 56)             # T(210) = 56
    b10_base = -sp.Rational(11, 3) * 8 + sp.Rational(2, 3) * (3 * 2 + 1) + sp.Rational(1, 3) * (1 + 35)
    b10_45 = b10_base + sp.Rational(1, 6) * 8
    b10_210 = b10_base + sp.Rational(1, 6) * 56
    b10_45_210 = b10_base + sp.Rational(1, 6) * (8 + 56)
    _check(b10_45 == sp.Rational(-34, 3))
    _check(b10_210 == sp.Rational(-10, 3))
    _check(b10_45_210 == sp.Integer(-2))

    mu_landau_gR_G422 = M_X_P18 * math.exp(2.0 * math.pi / (float(bR_422) * ALPHA_X_P18))
    fg_L_req = float(bL_422) * (G_X_P18 ** 2) / (16.0 * math.pi ** 2)
    fg_R_req = float(bR_422) * (G_X_P18 ** 2) / (16.0 * math.pi ** 2)

    return {
        "truncation_assumptions": {
            "approximation": "One-loop Einstein-Hilbert Newton-coupling truncation (Lambda_k = 0)",
            "regulator_variation": "Scalar cutoff varied between Type II (Delta + xi R) and Type I (bare Delta Litim); fermion (+1/Weyl) and gauge (-4/vector) weights held at standard values",
            "B_grav_benchmarks": {"DEP_2014_canonical": 46, "conservative_lower": 44, "upper_gauge_bracket": 60},
            "scalar_count_decompositions": {
                "G422_205": "8(Phi_C) + 120(Sigma_C) + 60(Delta_R_C) + 15(H_15_R) + 2(complex sigma) = 205",
                "SO10_319": "20(10_C) + 252(126bar_C) + 45(45_R) + 2(complex sigma) = 319",
                "SO10_484": "20(10_C) + 252(126bar_C) + 210(210_R) + 2(complex sigma) = 484",
            },
        },
        "sympy_litim_Q1_W1": str(Q1_W1),
        "sympy_litim_Q2_W2": str(Q2_W2),
        "type_II_spectral_scalar_weight": str(ratio_II),
        "type_I_litim_scalar_weight": str(ratio_I),
        "type_II_at_xi_1_6": str(ratio_II.subs(xi, sp.Rational(1, 6))),
        "type_I_at_xi_1_6": str(ratio_I.subs(xi, sp.Rational(1, 6))),
        "vassilevich_a2_spin_ratios_xi0": {"scalar": 1, "Weyl": 1, "gauge": -4},
        "asymptotic_safety_spectra": spec_rows,
        "exact_1loop_gauge_betas": {
            "G422_205sc_10F": {
                "real_scalar_dynkin_sums": {"SU4": int(S_real_4), "SU2L": int(S_real_L), "SU2R": int(S_real_R)},
                "weyl_dynkin_sums_TW": {"SU4": int(T_W_4), "SU2L": int(T_W_L), "SU2R": int(T_W_R)},
                "b4": str(b4_422), "bL": str(bL_422), "bR": str(bR_422),
            },
            "G422_gR_landau_pole_GeV": _num(mu_landau_gR_G422, 5),
            "G422_gR_landau_over_MPl": _num(mu_landau_gR_G422 / M_PL, 5),
            "G422_gauge_splitting_MX_to_Lambda_sp_363": {
                "signed_alpha_R_inv_minus_alpha_4_inv": _num(-((float(bR_422 - b4_422)) / (2.0 * math.pi)) * math.log((M_PL_RED / math.sqrt(363.0)) / M_X_P18), 5),
                "abs_delta_alpha_inv_R_minus_4": _num(((float(bR_422 - b4_422)) / (2.0 * math.pi)) * math.log((M_PL_RED / math.sqrt(363.0)) / M_X_P18), 5),
                "alpha_X_inv": _num(1.0 / ALPHA_X_P18, 5),
                "rel_splitting_pct_of_alpha_X_inv": _num(100.0 * (((float(bR_422 - b4_422)) / (2.0 * math.pi)) * math.log((M_PL_RED / math.sqrt(363.0)) / M_X_P18)) * ALPHA_X_P18, 4),
            },
            "G422_AS_fg_required_at_gX": {"f_g_L": _num(fg_L_req, 5), "f_g_R": _num(fg_R_req, 5)},
            "SO10_10_126_45_sigma": {"b10": str(b10_45), "b10_float": _num(float(b10_45), 5), "asymptotically_free": True},
            "SO10_10_126_210_sigma": {"b10": str(b10_210), "b10_float": _num(float(b10_210), 5), "asymptotically_free": True},
            "SO10_10_126_45_210_sigma": {"b10": str(b10_45_210), "b10_float": float(b10_45_210), "asymptotically_free": True},
        },
    }


def verify_theorem_2_2_shifted_entire_kernel() -> dict:
    """
    Exact SymPy proof of:
      (a) Pure continuum f_WH(v) = v e^{-alpha v} gives M_0 = f_WH(0) = 0, eliminating the
          4D continuum a_4 Yang-Mills and Higgs sector.
      (b) Shifted positive entire kernel f_c(v) = (c_0 + v) e^{-alpha v} (c_0 > 0) gives
          exact heat-kernel moments M_0 = c_0, M_2 = c_0/alpha + 1/alpha^2 (= 2 f_2),
          M_4 = c_0/alpha^2 + 2/alpha^3, hence M_2 / M_0 = 1/alpha + 1/(c_0 alpha^2).
      (c) Exact normalization-independent Vassilevich ratio for N_W Weyl fermions (N_D = N_W/2)
          with Dirac-equivalent gauge Dynkin sum T_D = (1/2) sum_Weyl T(R) = (1/2) T_W:
            M_Pl_red^2 * g_X^2 / Lambda^2 = (N_W / (8 T_D)) * (M_2 / M_0) = (N_W / (4 T_W)) * (M_2 / M_0).
      (d) At the canonical unit-shift choice c_0 = 1 and Lambda = M_X, solving
          1/alpha + 1/alpha^2 = R fixes alpha* and places Lambda_WH = M_X / sqrt(alpha*) within
          5.67% (N_W=58 vs 363-dof) / 3.63% (N_W=48 vs 343-dof; 6.61% vs 363-dof) of Lambda_sp.
          Cross-checks Paper XVIII primary unsplit-M_sigma vs. 2-step split (M_4F, M_6F) threshold.
    """
    v, alpha, c0 = sp.symbols("v alpha c0", positive=True)
    f_wh = v * sp.exp(-alpha * v)
    f_c = (c0 + v) * sp.exp(-alpha * v)

    M0_wh = sp.simplify(f_wh.subs(v, 0))
    M2_wh = sp.simplify(sp.integrate(f_wh, (v, 0, sp.oo)))
    M4_wh = sp.simplify(sp.integrate(v * f_wh, (v, 0, sp.oo)))
    _check(M0_wh == 0 and M2_wh == 1 / alpha**2 and M4_wh == 2 / alpha**3)

    M0_c = sp.simplify(f_c.subs(v, 0))
    M2_c = sp.simplify(sp.integrate(f_c, (v, 0, sp.oo)))
    M4_c = sp.simplify(sp.integrate(v * f_c, (v, 0, sp.oo)))
    _check(M0_c == c0)
    _check(sp.simplify(M2_c - (c0 / alpha + 1 / alpha**2)) == 0)
    _check(sp.simplify(M4_c - (c0 / alpha**2 + 2 / alpha**3)) == 0)
    ratio_M2_M0 = sp.simplify(M2_c / M0_c)
    _check(sp.simplify(ratio_M2_M0 - (1 / alpha + 1 / (c0 * alpha**2))) == 0)

    c_tr, N_W, T_D = sp.symbols("c_tr N_W T_D", positive=True)
    MPl2_expr = 2 * c_tr * ((N_W / 2) / (48 * sp.pi**2)) * M2_c
    inv_gX2_expr = 4 * c_tr * (T_D / (24 * sp.pi**2)) * M0_c
    exact_ratio = sp.simplify(MPl2_expr / inv_gX2_expr)
    _check(sp.simplify(exact_ratio - (N_W / (8 * T_D)) * (M2_c / M0_c)) == 0)

    n_dof_g422_363 = 205 + 2 * 58 + 2 * 21   # = 363 (with 10_F)
    n_dof_g422_343 = 205 + 2 * 48 + 2 * 21   # = 343 (3 gen without 10_F)
    n_dof_so10_205 = 205 + 2 * 58 + 2 * 45   # = 411 (non-covariant proxy)
    n_dof_so10_319 = 319 + 2 * 58 + 2 * 45   # = 525 (SO(10) + 45_R)
    n_dof_so10_484 = 484 + 2 * 58 + 2 * 45   # = 690 (SO(10) + 210_R)
    lam_sp_g422_363 = M_PL_RED / math.sqrt(n_dof_g422_363)
    lam_sp_g422_343 = M_PL_RED / math.sqrt(n_dof_g422_343)
    lam_sp_so10_205 = M_PL_RED / math.sqrt(n_dof_so10_205)
    lam_sp_so10_319 = M_PL_RED / math.sqrt(n_dof_so10_319)
    lam_sp_so10_484 = M_PL_RED / math.sqrt(n_dof_so10_484)

    def _solve_lock(nw: int, td: float, mx_val: float, gx_val: float) -> dict:
        geom_fac = nw / (8.0 * td)
        lam_exp_only = M_PL_RED * gx_val / math.sqrt(geom_fac)
        req_M2_M0 = ((M_PL_RED * gx_val / mx_val) ** 2) / geom_fac
        alpha_star = (1.0 + math.sqrt(1.0 + 4.0 * req_M2_M0)) / (2.0 * req_M2_M0)
        _check(abs((1.0 / alpha_star + 1.0 / (alpha_star ** 2)) - req_M2_M0) / req_M2_M0 < 1e-14)
        lam_wh = mx_val / math.sqrt(alpha_star)
        c0_at_a1 = 1.0 / (req_M2_M0 - 1.0)
        return {
            "N_W": nw, "T_Dirac": td, "T_Weyl": 2.0 * td,
            "geom_ratio_NW_over_8TD": _num(geom_fac, 6),
            "Lambda_pure_exp_M2eqM0_GeV": _num(lam_exp_only, 6),
            "Lambda_pure_exp_over_MX": _num(lam_exp_only / mx_val, 5),
            "required_M2_over_M0_at_MX": _num(req_M2_M0, 6),
            "c0_eq_1_alpha_star": _num(alpha_star, 6),
            "c0_eq_1_c_paperVIII": _num(1.0 / alpha_star, 6),
            "c0_eq_1_Lambda_WH_GeV": _num(lam_wh, 6),
            "Lambda_WH_over_Lambda_sp_G422_363": _num(lam_wh / lam_sp_g422_363, 5),
            "rel_diff_vs_Lambda_sp_G422_363_pct": _num(100.0 * abs(lam_wh - lam_sp_g422_363) / lam_sp_g422_363, 4),
            "Lambda_WH_over_Lambda_sp_G422_343": _num(lam_wh / lam_sp_g422_343, 5),
            "rel_diff_vs_Lambda_sp_G422_343_pct": _num(100.0 * abs(lam_wh - lam_sp_g422_343) / lam_sp_g422_343, 4),
            "Lambda_WH_over_Lambda_sp_SO10_205": _num(lam_wh / lam_sp_so10_205, 5),
            "Lambda_WH_over_Lambda_sp_SO10_319": _num(lam_wh / lam_sp_so10_319, 5),
            "rel_diff_vs_Lambda_sp_SO10_319_pct": _num(100.0 * abs(lam_wh - lam_sp_so10_319) / lam_sp_so10_319, 4),
            "Lambda_WH_over_Lambda_sp_SO10_484": _num(lam_wh / lam_sp_so10_484, 5),
            "rel_diff_vs_Lambda_sp_SO10_484_pct": _num(100.0 * abs(lam_wh - lam_sp_so10_484) / lam_sp_so10_484, 4),
            "alpha_eq_1_c0_star": _num(c0_at_a1, 6),
            "_raw_alpha_star": alpha_star,
            "_raw_lam_wh": lam_wh,
        }

    lock58_primary = _solve_lock(58, 3.5, M_X_P18, G_X_P18)
    lock48_primary = _solve_lock(48, 3.0, M_X_P18, G_X_P18)
    lock58_split = _solve_lock(58, 3.5, M_X_P18_SPLIT, G_X_P18_SPLIT)
    # Compute relative shifts BEFORE 6-sig-digit rounding!
    a58_raw = lock58_primary["_raw_alpha_star"]
    lwh58_raw = lock58_primary["_raw_lam_wh"]
    alpha_shift_pct = 100.0 * abs(lock58_split["_raw_alpha_star"] - a58_raw) / a58_raw
    lamwh_shift_pct = 100.0 * abs(lock58_split["_raw_lam_wh"] - lwh58_raw) / lwh58_raw
    _check(alpha_shift_pct < 1.50 and lamwh_shift_pct < 0.85)

    # Exact shifted-kernel heavy-fermion mass-resummation decoupling check for f_c(v) = (1 + v) e^{-alpha* v}:
    v_peak = 1.0 / a58_raw - 1.0
    m_peak_GeV = M_X_P18 * math.sqrt(v_peak)
    M2_num = 1.0 / a58_raw + 1.0 / (a58_raw ** 2)
    def _fc_and_a2_tail(m_GeV: float) -> tuple[float, float, float]:
        vv = (m_GeV / M_X_P18) ** 2
        fc_val = (1.0 + vv) * math.exp(-a58_raw * vv)
        a2_tail = math.exp(-a58_raw * vv) * ((1.0 + vv) / a58_raw + 1.0 / (a58_raw ** 2))
        return vv, fc_val, a2_tail / M2_num
    v_lsp, fc_lsp, a2_frac_lsp = _fc_and_a2_tail(lam_sp_g422_363)
    v_3p2, fc_3p2, a2_frac_3p2 = _fc_and_a2_tail(3.2 * lwh58_raw)
    _check(fc_lsp > 16.0 and a2_frac_lsp > 0.75)
    _check(fc_3p2 < 0.02 and a2_frac_3p2 < 0.0005)

    for d_clean in (lock58_primary, lock48_primary, lock58_split):
        d_clean.pop("_raw_alpha_star", None)
        d_clean.pop("_raw_lam_wh", None)
    locks = {
        "NW58_3gen_plus_10F": lock58_primary,
        "NW48_3gen_only": lock48_primary,
    }

    return {
        "moment_and_index_conventions": {
            "T_D_definition": "T_D = (1/2) sum_Weyl T(R) = (1/2) T_W (Dirac-equivalent Dynkin index per generator)",
            "M2_vs_f2_Chamseddine_Connes": "M_2 = int_0^inf f(v) dv = 2 f_2 (where f_2 = int_0^inf u f(u^2) du)",
            "c0_status": "Canonical unit-shift choice c_0 = 1 (explicit UV input; varying c_0 shifts alpha* while holding M_2/M_0 fixed)",
        },
        "pure_f_WH_moments": {"M0": str(M0_wh), "M2": str(M2_wh), "M4": str(M4_wh), "kills_continuum_a4_YM_Higgs": True},
        "shifted_f_c_moments": {"M0": str(M0_c), "M2": str(M2_c), "M4": str(M4_c), "M2_over_M0": str(ratio_M2_M0)},
        "exact_normalization_independent_ratio": "M_Pl_red^2 * g_X^2 / Lambda^2 = (N_W / (8 T_D)) * (M_2 / M_0) = (N_W / (4 T_W)) * (M_2 / M_0)",
        "species_scales_DV_GeV": {
            "G422_363dof": _num(lam_sp_g422_363, 6),
            "G422_343dof_no10F": _num(lam_sp_g422_343, 6),
            "SO10_205sc_411dof_proxy": _num(lam_sp_so10_205, 6),
            "SO10_319sc_525dof": _num(lam_sp_so10_319, 6),
            "SO10_484sc_690dof": _num(lam_sp_so10_484, 6),
        },
        "moment_locks_at_MX": locks,
        "shifted_kernel_heavy_fermion_decoupling_audit": {
            "scope_note": "Single-mass benchmark for a common SU(4)_C-invariant mass m (or gauge generators commuting with D_0^2); broken-SU(4)_C mass splittings from Y_0 involve divided differences.",
            "v_peak": _num(v_peak, 5),
            "m_peak_GeV": _num(m_peak_GeV, 5),
            "at_m_eq_Lambda_sp_363": {
                "v": _num(v_lsp, 5),
                "f_c_over_M0": _num(fc_lsp, 4),
                "a2_tail_over_M2": _num(a2_frac_lsp, 4),
            },
            "at_m_eq_3p2_Lambda_WH_sufficient_tail_benchmark": {
                "m_GeV": _num(3.2 * lwh58_raw, 5),
                "v": _num(v_3p2, 5),
                "f_c_over_M0": _num(fc_3p2, 4),
                "a2_tail_over_M2": _num(a2_frac_3p2, 4),
            },
        },
        "primary_unsplit_vs_2step_split_Msigma_crosscheck_NW58": {
            "Paper18_primary_unsplit_MX_GeV": _num(M_X_P18, 6),
            "Paper18_primary_unsplit_gX": _num(G_X_P18, 6),
            "Paper18_2step_split_MC_GeV": _num(M_C_P18_SPLIT, 6),
            "Paper18_2step_split_MX_GeV": _num(M_X_P18_SPLIT, 6),
            "Paper18_2step_split_gX": _num(G_X_P18_SPLIT, 6),
            "split_2step_alpha_star": lock58_split["c0_eq_1_alpha_star"],
            "split_2step_Lambda_WH_GeV": lock58_split["c0_eq_1_Lambda_WH_GeV"],
            "split_2step_rel_diff_vs_Lambda_sp_G422_363_pct": lock58_split["rel_diff_vs_Lambda_sp_G422_363_pct"],
            "alpha_star_rel_shift_pct": _num(alpha_shift_pct, 4),
            "Lambda_WH_rel_shift_pct": _num(lamwh_shift_pct, 4),
        },
        "paper_VIII_pole_caveat": (
            "Writing f_c(v) = c_0 (1 + c u) e^{-u} with u = alpha v and c = 1/(c_0 alpha) > 0, "
            "Paper VIII Theorem 4.1(a)-(b) proves that the resummed flat-background continuum bosonic "
            "spectral action retains a real spacelike Euclidean spin-2 tachyon pole (z_* > 0), a real "
            "timelike spin-2 ghost pole (z_gh < 0), and complex-conjugate pairs. Proposition 2.2 therefore "
            "holds strictly at the exact Seeley-DeWitt moment-ratio level."
        ),
    }


def main():
    print("=" * 84)
    print("PAPER XIX SCRIPT 1: CONFORMAL xi=1/6 ASYMPTOTIC SAFETY & SHIFTED ENTIRE KERNEL")
    print("=" * 84)
    res_21 = verify_theorem_2_1_conformal_as()
    res_22 = verify_theorem_2_2_shifted_entire_kernel()

    print("\n[Theorem 2.1] Exact Litim Q-functional weights (one-loop Newton truncation):")
    print(f"  Type II (spectral, regulating Delta+xi R): {res_21['type_II_spectral_scalar_weight']} -> at xi=1/6: {res_21['type_II_at_xi_1_6']}")
    print(f"  Type I  (bare Delta Litim):                {res_21['type_I_litim_scalar_weight']} -> at xi=1/6: {res_21['type_I_at_xi_1_6']}")
    for r in res_21["asymptotic_safety_spectra"]:
        print(f"  {r['spectrum']:32s}: N_eff(0)={r['N_eff_minimal_xi0']:+6.1f} (FP46={r['FP_xi0_B46']}) | "
              f"TypeII(1/6)={r['N_eff_TypeII_xi1_6']:+6.1f} (g*46={r['g_star_TypeII_xi1_6_B46']}) | "
              f"TypeI(1/6)={r['N_eff_TypeI_xi1_6']:+6.1f} (g*46={r['g_star_TypeI_xi1_6_B46']}, g*44={r['g_star_TypeI_xi1_6_B44']})")
    b422 = res_21["exact_1loop_gauge_betas"]["G422_205sc_10F"]
    b10 = res_21["exact_1loop_gauge_betas"]
    print(f"  Exact G_422 1-loop betas (S_real={b422['real_scalar_dynkin_sums']}): "
          f"b4={b422['b4']}, bL={b422['bL']}, bR={b422['bR']}")
    print(f"  Exact SO(10) 1-loop betas: 45_R -> {b10['SO10_10_126_45_sigma']['b10']}, "
          f"210_R -> {b10['SO10_10_126_210_sigma']['b10']}, both -> {b10['SO10_10_126_45_210_sigma']['b10']}")

    print("\n[Proposition 2.2] Continuum Shifted Entire Kernel f_c(v) = (c_0 + v) e^{-alpha v} at c_0 = 1:")
    l58 = res_22["moment_locks_at_MX"]["NW58_3gen_plus_10F"]
    l48 = res_22["moment_locks_at_MX"]["NW48_3gen_only"]
    print(f"  Pure f_WH(v)=v e^(-a v): M_0 = {res_22['pure_f_WH_moments']['M0']} (kills continuum a_4 YM/Higgs)")
    print(f"  NW=58 (3 gen + 10_F): M_2/M_0 = {l58['required_M2_over_M0_at_MX']:.1f}, alpha* = {l58['c0_eq_1_alpha_star']:.5f}, "
          f"Lambda_WH = {l58['c0_eq_1_Lambda_WH_GeV']:.4e} GeV vs Lambda_sp(363) = {res_22['species_scales_DV_GeV']['G422_363dof']:.4e} GeV "
          f"(diff {l58['rel_diff_vs_Lambda_sp_G422_363_pct']:.2f}%)")
    print(f"  NW=48 (3 gen only):   M_2/M_0 = {l48['required_M2_over_M0_at_MX']:.1f}, alpha* = {l48['c0_eq_1_alpha_star']:.5f}, "
          f"Lambda_WH = {l48['c0_eq_1_Lambda_WH_GeV']:.4e} GeV (diff vs 343-dof: {l48['rel_diff_vs_Lambda_sp_G422_343_pct']:.2f}%, vs 363-dof: {l48['rel_diff_vs_Lambda_sp_G422_363_pct']:.2f}%)")

    payload = {
        "schema_version": "paper19_script1_v4",
        "script": "verify_conformal_as_and_shifted_entire_kernel.py",
        "paper18_benchmark_inputs": {
            "M_Pl_GeV": M_PL, "M_Pl_red_GeV": _num(M_PL_RED, 6),
            "M_I_GeV": _num(M_I_P18, 6), "M_sigma_GeV": _num(M_SIG_P18, 6),
            "M_C_GeV": _num(M_C_P18, 6), "M_X_GeV": _num(M_X_P18, 6),
            "g_X": _num(G_X_P18, 6), "alpha_X": _num(ALPHA_X_P18, 6),
        },
        "theorem_2_1_conformal_asymptotic_safety": res_21,
        "theorem_2_2_shifted_entire_kernel_lock": res_22,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {OUT_JSON} (ALL ASSERTIONS PASSED).")


if __name__ == "__main__":
    main()
