#!/usr/bin/env python3
"""Paper XVI Script 1: Covariant BGKM-Weierstrass-Hadamard Ghost-Free Spin-2 Graviton
and Part I Bridge ((1+1) x S^2_N Fuzzy-Horizon 2D -> 4D Plateau -> 2D Flow).

Standalone zero-PyTorch verification script (Python 3, NumPy, SciPy, SymPy; pure 7-bit ASCII, LF).
Verifies:
  - Theorem 2.1: Exact 4D covariant linearized curvature decomposition (Einstein-Hilbert,
    Weyl-tensor C F C, Ricci-scalar R F R) in Barnes-Rivers spin projectors (P^(2), P^(1),
    P^(0-s), P^(0-w)), exact diffeomorphism invariance on generic 4-momentum, unique BGKM-WH
    coefficients (+1/2 for Weyl, -1/6 for Ricci-scalar in mostly-plus signature within the
    displayed quadratic basis), Argument-Principle single-pole contour winding (1.000000000000
    on |z|=20 and |z|=50 vs Lee-Wick 3.000000000000), massless GR conserved-source exchange
    structure T.T - (1/2) T^2, and nonsingular Newtonian erf potential vs Lee et al. (2020)
    38.6 um Yukawa characteristic length scale.
  - Theorem 2.2: Part I fuzzy-horizon scalar product-geometry bridge on M_{1+1} x S^2_N
    (Berezin-Toeplitz truncation l = 0..N-1, dim = N^2): exact SymPy mean eigenvalue
    <l(l+1)> = (N^2 - 1)/2 giving UV-2D scaling d_s(sigma) = 2 + sigma*(N^2 - 1)/r_0^2 -> 2,
    intermediate 4D plateau climbing to 3.99974 at N = 200 (1D-optimized exact peak), deep-IR
    1+1D throat -> 2, shifted scalarized WH KK kernel winding = 1.000000000000 for ALL 10 modes
    l = 0..9 at N = 10, and finite 2D-area-density 1-loop heat trace convergence.

Usage: PYTHONHASHSEED=0 python -B verify_fuzzy_horizon_wh_graviton_and_uv2d.py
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
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erf, erfc
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "fuzzy_horizon_wh_graviton_results.json"


def _num(x: float, sig: int = 8) -> float:
    return float(f"{float(x):.{sig}g}")


def contour_winding(f_fn, fp_fn, radius: float, n_pts: int = 4096) -> float:
    """Exact Argument Principle (1/(2 pi i)) oint_{|z|=R} (f'(z)/f(z)) dz via periodic trapezoid."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    zs = radius * np.exp(1j * thetas)
    dz = 1j * zs * (2.0 * math.pi / n_pts)
    integrand = (fp_fn(zs) / f_fn(zs)) * dz
    val = np.sum(integrand) / (2.0j * math.pi)
    _check(abs(val.imag) < 1e-10, f"Non-negligible imaginary winding part: {val}")
    return float(val.real)


def verify_theorem_2_1_covariant_spin2_wh() -> dict:
    """Theorem 2.1: Exact 4D symbolic Barnes-Rivers decomposition of EH, C^2, R^2,
    BGKM-WH ghost-free propagator, zero vDVZ, contour winding, and non-singular erf potential."""
    # Part A: Exact symbolic derivation on generic 4-momentum k = (k0, 0, 0, k3) (all timelike/spacelike by SO(3))
    k0, k3 = sp.symbols("k0 k3", real=True)
    eta = sp.diag(-1, 1, 1, 1)
    eta_inv = sp.diag(-1, 1, 1, 1)
    k = [k0, sp.Integer(0), sp.Integer(0), k3]
    k2 = sum(eta_inv[m, m] * k[m] ** 2 for m in range(4))

    h_syms = {}
    h = sp.zeros(4, 4)
    for m in range(4):
        for n in range(m, 4):
            s = sp.Symbol(f"h{m}{n}", real=True)
            h_syms[(m, n)] = s
            h[m, n] = s
            h[n, m] = s

    def Riem1(m, r, n, s):
        return sp.Rational(-1, 2) * (
            k[r] * k[n] * h[m, s] + k[m] * k[s] * h[r, n]
            - k[m] * k[n] * h[r, s] - k[r] * k[s] * h[m, n]
        )

    Ric1 = sp.zeros(4, 4)
    for m in range(4):
        for n in range(4):
            Ric1[m, n] = sum(eta_inv[r, r] * Riem1(r, m, r, n) for r in range(4))
    R1 = sp.simplify(sum(eta_inv[m, m] * Ric1[m, m] for m in range(4)))

    C2_quad = sp.Integer(0)
    for m in range(4):
        for r in range(4):
            for n in range(4):
                for s in range(4):
                    c_val = (
                        Riem1(m, r, n, s)
                        - sp.Rational(1, 2) * (
                            eta[m, n] * Ric1[r, s] - eta[m, s] * Ric1[r, n]
                            - eta[r, n] * Ric1[m, s] + eta[r, s] * Ric1[m, n]
                        )
                        + sp.Rational(1, 6) * R1 * (eta[m, n] * eta[r, s] - eta[m, s] * eta[r, n])
                    )
                    sign = eta_inv[m, m] * eta_inv[r, r] * eta_inv[n, n] * eta_inv[s, s]
                    C2_quad += sign * c_val ** 2
    C2_quad = sp.expand(C2_quad)
    R2_quad = sp.expand(R1 ** 2)

    EH_quad = sp.Integer(0)
    for m in range(4):
        for n in range(4):
            G1_mn = Ric1[m, n] - sp.Rational(1, 2) * eta[m, n] * R1
            EH_quad += sp.Rational(-1, 2) * eta_inv[m, m] * eta_inv[n, n] * h[m, n] * G1_mn
    EH_quad = sp.expand(EH_quad)

    # Barnes-Rivers projectors on symmetric 4x4 tensors:
    th = sp.Matrix(4, 4, lambda m, n: eta[m, n] - k[m] * k[n] / k2)
    th_h = sp.zeros(4, 4)
    for m in range(4):
        for n in range(4):
            th_h[m, n] = sum(eta_inv[r, r] * th[m, r] * h[r, n] for r in range(4))
    tr_th_h = sum(eta_inv[m, m] * th_h[m, m] for m in range(4))
    tr_th_h_sq = sum(eta_inv[m, m] * eta_inv[n, n] * th_h[m, n] * th_h[n, m] for m in range(4) for n in range(4))
    hP0s_h = sp.together(sp.Rational(1, 3) * tr_th_h ** 2)
    hP2_h = sp.together(tr_th_h_sq - hP0s_h)

    res_EH = sp.simplify(EH_quad - (sp.Rational(-1, 4) * k2 * (hP2_h - 2 * hP0s_h)))
    c_C2 = sp.simplify(C2_quad / (k2 ** 2 * hP2_h))
    c_R2 = sp.simplify(R2_quad / (k2 ** 2 * hP0s_h))
    _check(res_EH == 0, f"EH projector residual nonzero: {res_EH}")
    _check(c_C2 == sp.Rational(1, 2), f"Unexpected C^2 coeff: {c_C2}")
    _check(c_R2 == sp.Integer(3), f"Unexpected R^2 coeff: {c_R2}")

    coeff_C = sp.Rational(1, 4) / c_C2   # = +1/2
    coeff_R = sp.Rational(-1, 2) / c_R2  # = -1/6
    _check(coeff_C == sp.Rational(1, 2) and coeff_R == sp.Rational(-1, 6))

    # Exact linearized diffeomorphism invariance h_{mn} = k_m xi_n + k_n xi_m:
    xi = sp.symbols("xi0 xi1 xi2 xi3")
    subs_diff = {h_syms[(m, n)]: k[m] * xi[n] + k[n] * xi[m] for m in range(4) for n in range(m, 4)}
    _check(sp.simplify(EH_quad.subs(subs_diff)) == 0)
    _check(sp.simplify(C2_quad.subs(subs_diff)) == 0)
    _check(sp.simplify(R2_quad.subs(subs_diff)) == 0)

    # Part B: Full 4-component generic momentum k = (5, 2, 3, 7) numerical Barnes-Rivers algebra
    # and saturated source-exchange (zero vDVZ discontinuity) check in 10-dim symmetric tensor basis!
    k_gen = np.array([5.0, 2.0, 3.0, 7.0], dtype=np.float64)
    eta_n = np.diag([-1.0, 1.0, 1.0, 1.0])
    k2_n = float(k_gen @ eta_n @ k_gen)  # -25 + 4 + 9 + 49 = +37 > 0 (spacelike)
    th_n = eta_n - np.outer(k_gen, k_gen) / k2_n
    om_n = np.outer(k_gen, k_gen) / k2_n
    # Build 10-dim symmetric basis B_a (with Frobenius-Minkowski metric raising/lowering):
    pairs = [(m, n) for m in range(4) for n in range(m, 4)]
    def sym_P(expr_fn):
        # Returns 10x10 matrix representing operator acting on symmetric tensors h_{mn}
        M = np.zeros((10, 10), dtype=np.float64)
        for j, (r, s) in enumerate(pairs):
            # Basis tensor E^{(rs)}_{pq} = (1/2)(d_{pr} d_{qs} + d_{ps} d_{qr}) (or 1 if r==s)
            H_in = np.zeros((4, 4), dtype=np.float64)
            H_in[r, s] = 1.0; H_in[s, r] = 1.0
            H_out = expr_fn(H_in)
            for i, (m, n) in enumerate(pairs):
                M[i, j] = H_out[m, n]
        return M

    def apply_proj(H_in, mode):
        # Raise indices on H_in: H^{rs} = eta^{ra} eta^{sb} H_{ab}
        Hu = eta_n @ H_in @ eta_n
        if mode == "P0s":
            tr = float(np.sum(th_n * Hu))
            return (1.0 / 3.0) * tr * th_n
        if mode == "P0w":
            tr = float(np.sum(om_n * Hu))
            return tr * om_n
        if mode == "P2":
            # th_{mr} th_{ns} H^{rs} - (1/3) th_{mn} (th_{rs} H^{rs})
            A = th_n @ Hu @ th_n
            tr = float(np.sum(th_n * Hu))
            return A - (1.0 / 3.0) * tr * th_n
        if mode == "P1":
            # (1/2)(th_{mr} om_{ns} + th_{ms} om_{nr} + th_{nr} om_{ms} + th_{ns} om_{mr}) H^{rs}
            A = th_n @ Hu @ om_n
            return A + A.T
        raise ValueError(mode)

    P2_m = sym_P(lambda H: apply_proj(H, "P2"))
    P1_m = sym_P(lambda H: apply_proj(H, "P1"))
    P0s_m = sym_P(lambda H: apply_proj(H, "P0s"))
    P0w_m = sym_P(lambda H: apply_proj(H, "P0w"))
    I10 = np.eye(10)
    proj_completeness_err = float(np.max(np.abs(P2_m + P1_m + P0s_m + P0w_m - I10)))
    proj_idemp_err = max(
        float(np.max(np.abs(P @ P - P))) for P in (P2_m, P1_m, P0s_m, P0w_m)
    )
    proj_orth_err = max(
        float(np.max(np.abs(Pa @ Pb)))
        for i, Pa in enumerate((P2_m, P1_m, P0s_m, P0w_m))
        for j, Pb in enumerate((P2_m, P1_m, P0s_m, P0w_m)) if i != j
    )
    _check(proj_completeness_err < 1e-14 and proj_idemp_err < 1e-14 and proj_orth_err < 1e-14)
    # Verify exact traces (physical spin multiplicities: 5, 3, 1, 1 -> sum 10!):
    tr_projs = [float(np.trace(P)) for P in (P2_m, P1_m, P0s_m, P0w_m)]
    _check(np.allclose(tr_projs, [5.0, 3.0, 1.0, 1.0], atol=1e-13))

    # Verify saturated conserved source exchange T^{mn} (P^(2) - (1/2) P^(0-s)) T_{mn} == T^{mn} T_{mn} - (1/2) T^2 (ZERO vDVZ!):
    rng = np.random.default_rng(1601)
    max_vdvz_err = 0.0
    for _ in range(20):
        # Construct conserved symmetric T_{mn} obeying k^m T_{mn} = 0 by projecting random symmetric S via th_n S th_n:
        S_r = rng.normal(size=(4, 4)); S_r = 0.5 * (S_r + S_r.T)
        T_mn = th_n @ (eta_n @ S_r @ eta_n) @ th_n
        _check(np.max(np.abs(k_gen @ eta_n @ T_mn)) < 1e-12)
        T_up = eta_n @ T_mn @ eta_n
        # Evaluate T^{mn} [ (P2 - 0.5 P0s) T ]_{mn}:
        PT = apply_proj(T_mn, "P2") - 0.5 * apply_proj(T_mn, "P0s")
        lhs = float(np.sum(T_up * PT))
        rhs = float(np.sum(T_up * T_mn) - 0.5 * (float(np.sum(eta_n * T_up)) ** 2))
        max_vdvz_err = max(max_vdvz_err, abs(lhs - rhs) / max(abs(rhs), 1.0))
    _check(max_vdvz_err < 1e-14, f"vDVZ check failed: {max_vdvz_err}")

    # Verify generic-k numerical C^2 and R^2 coefficients match exact 1/2 and 3!
    S_h = rng.normal(size=(4, 4)); h_n = 0.5 * (S_h + S_h.T)
    hu_n = eta_n @ h_n @ eta_n
    def Riem_n(m, r, n, s):
        return -0.5 * (k_gen[r]*k_gen[n]*h_n[m, s] + k_gen[m]*k_gen[s]*h_n[r, n]
                       - k_gen[m]*k_gen[n]*h_n[r, s] - k_gen[r]*k_gen[s]*h_n[m, n])
    Ric_n = np.array([[sum(eta_n[r, r] * Riem_n(r, m, r, n) for r in range(4)) for n in range(4)] for m in range(4)])
    R_n = float(np.sum(eta_n * Ric_n))
    C2_n = 0.0
    for m in range(4):
        for r in range(4):
            for n in range(4):
                for s in range(4):
                    cv = (Riem_n(m, r, n, s)
                          - 0.5 * (eta_n[m, n]*Ric_n[r, s] - eta_n[m, s]*Ric_n[r, n]
                                   - eta_n[r, n]*Ric_n[m, s] + eta_n[r, s]*Ric_n[m, n])
                          + (1.0 / 6.0) * R_n * (eta_n[m, n]*eta_n[r, s] - eta_n[m, s]*eta_n[r, n]))
                    C2_n += eta_n[m, m] * eta_n[r, r] * eta_n[n, n] * eta_n[s, s] * cv * cv
    hP2h_n = float(np.sum(hu_n * apply_proj(h_n, "P2")))
    hP0sh_n = float(np.sum(hu_n * apply_proj(h_n, "P0s")))
    gen_k_c2_err = abs(C2_n / (k2_n**2 * hP2h_n) - 0.5)
    gen_k_r2_err = abs((R_n**2) / (k2_n**2 * hP0sh_n) - 3.0)
    _check(gen_k_c2_err < 1e-13 and gen_k_r2_err < 1e-13)

    # Part C: Complex-plane Argument-Principle pole-freedom check for spin-2 inverse propagator
    # f_WH(z) = z * exp(s * z) vs Paper VIII decaying cutoff Pi_2^{exp}(z) = 1 + c2 * z * F_2(z)
    # Note: for f_WH(z) = z * exp(s * z), f'/f = 1/z + s -> exact winding = 1 on EVERY circle |z|=R!
    s_val = 0.5
    w_wh_20 = contour_winding(lambda z: z * np.exp(s_val * z), lambda z: (1.0 + s_val * z) * np.exp(s_val * z), 20.0)
    w_wh_50 = contour_winding(lambda z: z * np.exp(s_val * z), lambda z: (1.0 + s_val * z) * np.exp(s_val * z), 50.0)
    _check(abs(w_wh_20 - 1.0) < 1e-12 and abs(w_wh_50 - 1.0) < 1e-12)
    # Contrast with Paper VIII Theorem 4.1's decaying heat-kernel exponential spin-2 form factor
    # Pi_2(z) = z * (1 + c_W * z * F_C(z)) (5 zeros inside |z| <= 60); here also verify simple
    # f_exp(z) = (e^{s z} - 1) / s has winding = 3 on |z|=20 at s=0.5 due to imaginary Lee-Wick poles z = +/- 4 pi i:
    w_exp_20 = contour_winding(lambda z: (np.exp(s_val * z) - 1.0) / s_val, lambda z: np.exp(s_val * z), 20.0)
    _check(abs(w_exp_20 - 3.0) < 1e-11)

    # Part D: Non-singular Newtonian potential V_N(r) = -(G_N M / r) * erf(r / (2 l_WH))
    # Direct 3D Fourier transform: (2/pi) int_0^inf dk (sin(k r)/(k r)) e^{-l^2 k^2} = erf(r/(2 l)) / r
    newton_rows = []
    max_newton_err = 0.0
    l_wh = 0.5  # dimensionless units l_WH = sqrt(alpha) / Lambda
    for r_val in (0.01, 0.25, 0.50, 1.00, 2.00, 5.00):
        I_num, _ = quad(
            lambda kv: (2.0 / math.pi) * (math.sin(kv * r_val) / (kv * r_val)) * math.exp(-(l_wh * kv) ** 2),
            0.0, 40.0 / l_wh, epsabs=1e-13, epsrel=1e-13, limit=200,
        )
        I_exact = float(erf(r_val / (2.0 * l_wh)) / r_val)
        err = abs(I_num - I_exact) / max(abs(I_exact), 1e-12)
        max_newton_err = max(max_newton_err, err)
        newton_rows.append({
            "r_over_lWH": _num(r_val / l_wh, 5),
            "V_over_GM_lWH_inv": _num(-I_exact * l_wh, 6),
            "rel_dev_from_GR_erfc": _num(float(erfc(r_val / (2.0 * l_wh))), 5),
            "quad_rel_err": _num(err, 4),
        })
    _check(max_newton_err < 1e-12)
    # Eot-Wash sub-millimeter torsion-balance Yukawa bound (Lee et al. 2020, PRL 124, 101101:
    # lambda < 38.6 um at 95% CL for |alpha_Yuk| = 1). Note: WH modifies gravity via -erfc(r/(2 sqrt(a)))
    # rather than a Yukawa exponential; the ratio below is a characteristic-length comparison under
    # GUT-scale identification Lambda/sqrt(alpha) ~ M_X = 1.8369e16 GeV, not a recast torsion likelihood.
    hbar_c_GeV_um = 1.9732698e-10
    eot_wash_um = 38.6
    lambda_min_eV = (hbar_c_GeV_um / eot_wash_um) * 1e9  # eV
    gut_ratio = 1.8369155e16 / (lambda_min_eV * 1e-9)

    return {
        "symbolic_barnes_rivers": {
            "EH_vs_minus1over4_k2_P2_minus_2P0s_residual": 0,
            "Weyl2_over_k4_P2_coeff": "1/2",
            "R2_over_k4_P0s_coeff": "3",
            "BGKM_WH_Weyl2_coeff_mostly_plus": "1/2",
            "BGKM_WH_R2_coeff_mostly_plus": "-1/6",
            "exact_diffeo_invariance_EH_C2_R2": True,
            "generic_k_C2_rel_err": _num(gen_k_c2_err, 4),
            "generic_k_R2_rel_err": _num(gen_k_r2_err, 4),
        },
        "projector_algebra_and_vdvz": {
            "completeness_err": _num(proj_completeness_err, 4),
            "idempotency_err": _num(proj_idemp_err, 4),
            "orthogonality_err": _num(proj_orth_err, 4),
            "spin_multiplicities_tr": [5, 3, 1, 1],
            "zero_vDVZ_saturated_exchange_rel_err": _num(max_vdvz_err, 4),
        },
        "complex_plane_pole_freedom": {
            "f_WH_winding_R20_s05": round(w_wh_20, 12),
            "f_WH_winding_R50_s05": round(w_wh_50, 12),
            "f_exp_winding_R20_s05_lee_wick_contrast": round(w_exp_20, 12),
            "sole_simple_pole_at_k2_0": True,
        },
        "newtonian_potential_and_eotwash": {
            "core_value_V0_over_GM_lWH_inv": _num(-1.0 / math.sqrt(math.pi), 6),
            "max_fourier_quad_rel_err": _num(max_newton_err, 4),
            "eot_wash_yukawa_bound_um": eot_wash_um,
            "eot_wash_characteristic_scale_eV": _num(lambda_min_eV, 5),
            "GUT_1p837e16GeV_length_scale_ratio": _num(gut_ratio, 4),
            "comparison_caveat": "Characteristic length-scale comparison against Lee et al. (2020) 38.6 um 95% CL Yukawa bound; not a direct torsion-balance likelihood recast for the erfc potential.",
            "radial_profile": newton_rows,
        },
    }


def verify_theorem_2_2_fuzzy_horizon_bridge() -> dict:
    """Theorem 2.2: Part I Bridge on M_{1+1} x S^2_N (Berezin-Toeplitz fuzzy horizon l=0..N-1).
    Computes the ordinary scalar product-geometry 2D -> 4D plateau -> 2D spectral dimension,
    shifted scalarized WH KK kernel winding for all l = 0..9 (N=10), and finite-N longitudinal
    area-density heat-trace convergence against the converged N=500 reference sum."""
    # Exact SymPy proof of average angular Laplacian eigenvalue on S^2_N (dim = N^2):
    N_sym, l_sym = sp.symbols("N l", integer=True, positive=True)
    sum_deg = sp.simplify(sp.summation(2 * l_sym + 1, (l_sym, 0, N_sym - 1)))
    sum_eig = sp.simplify(sp.summation((2 * l_sym + 1) * l_sym * (l_sym + 1), (l_sym, 0, N_sym - 1)))
    mean_eig = sp.simplify(sum_eig / sum_deg)
    _check(sum_deg == N_sym ** 2, f"Expected N^2, got {sum_deg}")
    _check(mean_eig == (N_sym ** 2 - 1) / 2, f"Expected (N^2-1)/2, got {mean_eig}")
    # Therefore as sigma -> 0: P_{S^2_N}(sigma) = N^2 * (1 - sigma * (N^2-1)/(2 r_0^2) + O(sigma^2)),
    # giving d_s^{tot}(sigma) = 2 - 2 sigma d/dsigma ln P_{S^2_N}(sigma) = 2 + sigma*(N^2-1)/r_0^2 + O(sigma^2) -> 2!

    # Numerical scan across N in {10, 15, 20, 50, 100, 200} (r_0 = 1):
    sigs = np.logspace(-7, 1.5, 1600)
    ds_rows = []
    for N in (10, 15, 20, 50, 100, 200):
        ls = np.arange(N, dtype=np.float64)
        deg = 2.0 * ls + 1.0
        eigs = ls * (ls + 1.0)
        # Verify exact small-sigma UV slope against SymPy formula (N^2 - 1):
        s_uv = 1e-7
        w_uv = deg * np.exp(-s_uv * eigs)
        ds_s2_uv = -2.0 * s_uv * (-np.sum(w_uv * eigs) / np.sum(w_uv))
        ds_uv_exact_lin = s_uv * (N * N - 1.0)
        uv_slope_rel_err = abs(ds_s2_uv - ds_uv_exact_lin) / ds_uv_exact_lin
        _check(uv_slope_rel_err < 1e-2, f"UV slope mismatch at N={N}: {uv_slope_rel_err}")

        # Full diffusion curve (standard product Laplacian on M_{1+1} x S^2_N, independent of F_WH):
        w_mat = deg[None, :] * np.exp(-sigs[:, None] * eigs[None, :])
        P_s2 = np.sum(w_mat, axis=1)
        dP_s2 = -np.sum(w_mat * eigs[None, :], axis=1)
        ds_tot = 2.0 - 2.0 * sigs * (dP_s2 / P_s2)
        idx_pk = int(np.argmax(ds_tot))
        # Refine peak via exact 1D scalar optimization on log(sigma) around grid argmax:
        lo_l = math.log(sigs[max(0, idx_pk - 2)])
        hi_l = math.log(sigs[min(len(sigs) - 1, idx_pk + 2)])
        def neg_ds(lsig: float) -> float:
            sv = math.exp(lsig)
            ww = deg * np.exp(-sv * eigs)
            return -(2.0 + 2.0 * sv * float(np.sum(ww * eigs) / np.sum(ww)))
        opt = minimize_scalar(neg_ds, bounds=(lo_l, hi_l), method="bounded", options={"xatol": 1e-12})
        sig_pk = float(math.exp(opt.x))
        ds_pk = float(-opt.fun)
        # Compute exact plateau width (decades where d_s >= 3.80 via brentq root crossings):
        idx_38 = np.where(ds_tot >= 3.80)[0]
        if len(idx_38) >= 2 and idx_38[0] > 0 and idx_38[-1] < len(sigs) - 1:
            def ds_minus_38(lsig: float) -> float:
                sv = math.exp(lsig)
                ww = deg * np.exp(-sv * eigs)
                return (2.0 + 2.0 * sv * float(np.sum(ww * eigs) / np.sum(ww))) - 3.80
            l_lo = float(brentq(ds_minus_38, math.log(sigs[idx_38[0] - 1]), math.log(sigs[idx_38[0]]), xtol=1e-13))
            l_hi = float(brentq(ds_minus_38, math.log(sigs[idx_38[-1]]), math.log(sigs[idx_38[-1] + 1]), xtol=1e-13))
            width_dec = (l_hi - l_lo) / math.log(10.0)
        else:
            width_dec = 0.0
        ds_rows.append({
            "N": int(N),
            "dim_S2N": int(N * N),
            "mean_eig_exact": _num(0.5 * (N * N - 1.0), 6),
            "ds_UV_at_1e-7": _num(float(ds_tot[0]), 6),
            "uv_slope_rel_err": _num(uv_slope_rel_err, 4),
            "ds_4D_plateau_peak": _num(ds_pk, 6),
            "sigma_peak": _num(sig_pk, 5),
            "plateau_ge_3p8_decades": _num(width_dec, 4),
            "ds_deep_IR_at_31p6": _num(float(ds_tot[-1]), 6),
        })
    # Verify monotone convergence of intermediate 4D plateau peak to 4.0:
    peaks = [r["ds_4D_plateau_peak"] for r in ds_rows]
    _check(all(peaks[i] < peaks[i + 1] for i in range(len(peaks) - 1)) and peaks[-1] > 3.999)

    # Shifted scalarized WH KK kernel pole-freedom on M_{1+1} x S^2_N for ALL 10 multipoles l = 0..9 (N=10, r_0=1, s=0.05):
    # Note: checks the scalarized shifted kernel (q^2 + mu_l^2) exp(s*(q^2 + mu_l^2)); curved-background
    # tensor harmonics and massive Fierz-Pauli/Stueckelberg modes on M_{1+1} x S^2_N are not derived here.
    s_kk = 0.05
    kk_checks = []
    for l_val in range(10):
        mu2 = float(l_val * (l_val + 1))
        R_cnt = mu2 + 20.0
        w_l = contour_winding(
            lambda z, m2=mu2: (z + m2) * np.exp(s_kk * (z + m2)),
            lambda z, m2=mu2: (1.0 + s_kk * (z + m2)) * np.exp(s_kk * (z + m2)),
            R_cnt,
        )
        _check(abs(w_l - 1.0) < 1e-11, f"KK winding failed at l={l_val}: {w_l}")
        kk_checks.append({
            "l": int(l_val), "degeneracy_2l_plus_1": int(2 * l_val + 1),
            "mu_l_sq": _num(mu2, 6), "contour_radius": _num(R_cnt, 5),
            "winding_number": round(w_l, 12), "sole_physical_pole_residue": 1.0,
        })

    # Finite 1-loop heat trace per unit 2D longitudinal area on M_{1+1} x S^2_N:
    #   S_N(beta_r)      = sum_{l=0}^{N-1} (2l+1) exp(-beta_r l(l+1))          (pure angular sum -> 100.33400)
    #   I_N^area(beta_r) = (1/(4 pi beta_r)) * S_N(beta_r)                     (2D area density  -> 798.4326)
    beta_r = 0.01  # i.e. Lambda * r_0 / sqrt(alpha) = 10
    trace_rows = []
    ls_ref = np.arange(500, dtype=np.float64)
    S_ref = float(np.sum((2.0 * ls_ref + 1.0) * np.exp(-beta_r * ls_ref * (ls_ref + 1.0))))
    I_ref = S_ref / (4.0 * math.pi * beta_r)
    # Euler-Maclaurin asymptotic expansion (1/(4 pi beta_r^2)) * (1 + beta_r/3 + beta_r^2/15):
    I_em = (1.0 + beta_r / 3.0 + (beta_r ** 2) / 15.0) / (4.0 * math.pi * (beta_r ** 2))
    _check(abs(I_ref - I_em) / I_ref < 1e-4)
    for N in (10, 15, 20, 30, 50, 100, 200):
        ls = np.arange(N, dtype=np.float64)
        S_N = float(np.sum((2.0 * ls + 1.0) * np.exp(-beta_r * ls * (ls + 1.0))))
        I_N = S_N / (4.0 * math.pi * beta_r)
        trace_rows.append({
            "N": int(N),
            "S_N_angular_sum": _num(S_N, 7),
            "I_N_area_density": _num(I_N, 7),
            "rel_diff_from_ref_N500": _num(abs(I_N - I_ref) / I_ref, 5),
        })
    _check(trace_rows[-1]["rel_diff_from_ref_N500"] < 1e-15)

    return {
        "sympy_exact_S2N_identities": {
            "dim_S2N": str(sum_deg),
            "mean_laplacian_eig": str(mean_eig),
            "UV_leading_ds_formula": "2 + sigma*(N^2 - 1)/r_0^2",
        },
        "spectral_dimension_2d_4d_plateau_2d": ds_rows,
        "shifted_scalar_kk_kernel_pole_freedom_N10": kk_checks,
        "regulated_1loop_heat_trace_beta0p01": {
            "beta_r": beta_r,
            "S_angular_ref_N500": _num(S_ref, 7),
            "I_area_density_ref_N500": _num(I_ref, 7),
            "I_area_euler_maclaurin_approx": _num(I_em, 7),
            "em_vs_ref_rel_diff": _num(abs(I_ref - I_em) / I_ref, 5),
            "finite_N_convergence": trace_rows,
        },
        "scope_boundary": (
            "Constructs the flat-background quadratic nonlocal curvature action and the scalar "
            "product-geometry heat-trace bridge on M_{1+1} x S^2_N (ordinary Laplacian, independent "
            "of F_WH), plus shifted scalarized WH KK kernel winding checks for l = 0..9. Curved-background "
            "tensor harmonics, massive KK Fierz-Pauli/Stueckelberg modes, and non-perturbative continuum "
            "spin-2 emergence from finite-N Barrett matrix integrals remain open."
        ),
    }


def main():
    t0 = time.perf_counter()
    print("=== PAPER XVI SCRIPT 1: FUZZY-HORIZON WH SPIN-2 GRAVITON & UV-2D -> IR-4D ===", flush=True)
    t21 = verify_theorem_2_1_covariant_spin2_wh()
    print(f"  [Thm 2.1] Exact BGKM-WH coeffs: C^2={t21['symbolic_barnes_rivers']['BGKM_WH_Weyl2_coeff_mostly_plus']}, "
          f"R^2={t21['symbolic_barnes_rivers']['BGKM_WH_R2_coeff_mostly_plus']} | diffeo=0 | "
          f"vDVZ_err={t21['projector_algebra_and_vdvz']['zero_vDVZ_saturated_exchange_rel_err']:.2e} | "
          f"winding(R=20/50)={t21['complex_plane_pole_freedom']['f_WH_winding_R20_s05']:.12f}/"
          f"{t21['complex_plane_pole_freedom']['f_WH_winding_R50_s05']:.12f}", flush=True)
    print(f"  [Thm 2.1] Newtonian erf max err={t21['newtonian_potential_and_eotwash']['max_fourier_quad_rel_err']:.2e} | "
          f"Eot-Wash 38.6um scale={t21['newtonian_potential_and_eotwash']['eot_wash_characteristic_scale_eV']:.3e} eV "
          f"(GUT length ratio={t21['newtonian_potential_and_eotwash']['GUT_1p837e16GeV_length_scale_ratio']:.2e}x)", flush=True)

    t22 = verify_theorem_2_2_fuzzy_horizon_bridge()
    peaks_str = " -> ".join(f"N={r['N']}:{r['ds_4D_plateau_peak']:.5f}" for r in t22["spectral_dimension_2d_4d_plateau_2d"])
    print(f"  [Thm 2.2] M_(1+1) x S^2_N d_s: UV=2.000 -> 4D plateau peaks [{peaks_str}] -> deep-IR=2.000", flush=True)
    print(f"  [Thm 2.2] Shifted scalar KK windings (all 10 modes l=0..9): ALL 1.000000000000 | "
          f"1-loop area trace N=200 vs N=500 ref err={t22['regulated_1loop_heat_trace_beta0p01']['finite_N_convergence'][-1]['rel_diff_from_ref_N500']:.2e}", flush=True)

    payload = {
        "script": "verify_fuzzy_horizon_wh_graviton_and_uv2d.py",
        "theorem_2_1_covariant_bgkm_wh_graviton": t21,
        "theorem_2_2_fuzzy_horizon_uv2d_ir4d_bridge": t22,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.2f} s. ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
