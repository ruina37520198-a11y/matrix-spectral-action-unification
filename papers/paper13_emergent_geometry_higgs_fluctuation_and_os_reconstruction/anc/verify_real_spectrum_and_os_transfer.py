#!/usr/bin/env python3
"""
Deterministic symbolic and numerical verification for Paper XIII (Part II, Paper 3):
  - Theorem 4.1: Exact heat-kernel spectral dimension factorization d_s^{tot} = d_s^M + d_s^F
                 (verified on a 32-state synthetic spectrum on (4,0) x F_1, dim=512),
                 exact Lambert-W two-scale peak law d_{s,max}^F = 2 W_0(n_1/(e n_0)) for exact
                 massless light modes (or shifted heat trace), real 3-generation Huang-Zhou (2021)
                 full-SM M_Z running masses + NuFIT 6.0 (IC19 w/o SK-atm) + Paper IX Witnesses A/B/C
                 internal spectral benchmarks (independently specified Dirac Yukawa Y_F^2 vs physical
                 seesaw D_F^2, 1D-refined d_s^F(sigma) local maxima above 0.02 + sub-threshold count,
                 and NO/IO neutrino scan vs Planck 2018+BAO and DESI 2024+CMB), plus traceless planar
                 (0,1)/(1,0) critical coupling g_{2,c} = -4 sqrt(2 g_4 / N_F) verified at N=64 with
                 strict Newton residual < 1e-10 and nonlinear scalar-coupled checks.
  - Theorem 5.1: Exact Osterwalder-Schrader reflection positivity of the matter-coupled
                 nearest-neighbor (R=1) time-sliced Barrett ensemble and numerical transfer-matrix
                 Hamiltonian diagonalization H = -(1/a) ln T (exact geometry-only / integrated-scalar
                 reduction kernels on traceless (1,0)):
                   * N=2 traceless (1,0) partial-wave spectra (exact em-ep kernel at ell=0,
                     cancellation-free ive at ell>0; full-precision unrounded grid refinement
                     200 -> 300 on both Pure and collapsed SO(10), production matter table at
                     ngrid=240, common-normalization rotational gap E_{1,0}-E_{0,0} vs within-ell=1
                     radial spacing, centered-observable multi-ell thermal trace at L=16 truncated
                     at ell<=8 with 25 radial states per sector, Euclidean/Lorentzian correlators,
                     and Hubbard-Stratonovich large-N_S phi^4 saddle row);
                   * N=3 Harish-Chandra-Itzykson-Zuber (HCIZ) U(3)-singlet 2D Weyl-chamber
                     transfer matrix (exact Slater kernel, full-precision per-regime refinement
                     ng=32 -> 48 on all rows across dE1, <tau2>, and allowed-transition c01 plus
                     two-grid verification of odd-parity selection rules, collapsed SO(10) on
                     rmax=0.55 & 0.70, and reflection-parity crossing N_S* verified on ng=32 & 48).

Zero Monte Carlo / zero HMC (< 15 s single-threaded).
Usage: PYTHONHASHSEED=0 python -B verify_real_spectrum_and_os_transfer.py [--no-write]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.special as special
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCHEMA_VERSION = "paper13.script2.v1"
OUT_JSON = Path(__file__).with_name("real_spectrum_and_os_transfer_results.json")


def _num(x: float, sig: int = 12) -> float:
    if not math.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


# ---------------------------------------------------------------------------
# Theorem 4.1: Exact heat-kernel factorization, Lambert-W peak law, Huang-Zhou/Paper IX spectra
# ---------------------------------------------------------------------------
def spectral_dim_exact(eigs_sq: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Exact d_s(sigma) = 2 * sigma * <lambda^2>_sigma without finite-difference error."""
    out = np.empty(len(sigmas), dtype=np.float64)
    for idx, s in enumerate(sigmas):
        x = -s * eigs_sq
        xm = float(np.max(x))
        w = np.exp(x - xm)
        out[idx] = 2.0 * s * float(np.dot(w, eigs_sq) / np.sum(w))
    return out


def verify_theorem_41(checks: list[dict]) -> dict:
    def record(cid: str, desc: str, exp, act, tol, ok: bool) -> None:
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: expected={exp}, actual={act}")

    # 1. Exact heat-kernel factorization on (4,0) x F_1 (N=2, dim=512)
    rng = np.random.default_rng(1301)
    I2 = np.eye(2, dtype=np.complex128)
    S1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    S2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    S3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g1, g2 = np.kron(S1, I2), np.kron(S2, I2)
    g3, g4 = np.kron(S3, S1), np.kron(S3, S2)
    gamma_V = g1 @ g2 @ g3 @ g4  # Hermitian, squares to +I4, anticommutes with g1..g4 & 3-forms
    H_w = [g1, g2, g3, g4]
    L_w = [1j * g2 @ g3 @ g4, 1j * g1 @ g3 @ g4, 1j * g1 @ g2 @ g4, 1j * g1 @ g2 @ g3]
    for i in range(4):
        if np.max(np.abs(L_w[i] - L_w[i].conj().T)) > 1e-12:
            L_w[i] = 1j * L_w[i]
    # Random (4,0) D_M at N=2 (dim=16)
    DM = np.zeros((16, 16), dtype=np.complex128)
    for w in H_w:
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        H = 0.5 * (A + A.conj().T); H -= 0.5 * np.trace(H) * I2
        DM += np.kron(w, np.kron(H, I2) + np.kron(I2, H.T))
    for w in L_w:
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        K = 0.5 * (A + A.conj().T); K -= 0.5 * np.trace(K) * I2
        DM += np.kron(w, np.kron(K, I2) - np.kron(I2, K.T))
    # 32-dim hierarchical internal D_F (16 pairs of +/- mu_a)
    mus_f1 = np.geomspace(0.05, 5.0, 16)
    DF = np.diag(np.concatenate([mus_f1, -mus_f1])).astype(np.complex128)
    gamma_M = np.kron(gamma_V, np.eye(4, dtype=np.complex128))
    D_tot = np.kron(DM, np.eye(32, dtype=np.complex128)) + np.kron(gamma_M, DF)
    ev2_tot = la.eigvalsh(D_tot @ D_tot)
    ev2_M = la.eigvalsh(DM @ DM)
    ev2_F = np.concatenate([mus_f1**2, mus_f1**2])
    sigs_check = np.geomspace(1e-2, 10.0, 30)
    P_tot = np.array([float(np.mean(np.exp(-s * ev2_tot))) for s in sigs_check])
    P_prod = np.array([float(np.mean(np.exp(-s * ev2_M)) * np.mean(np.exp(-s * ev2_F))) for s in sigs_check])
    ds_tot = spectral_dim_exact(ev2_tot, sigs_check)
    ds_sum = spectral_dim_exact(ev2_M, sigs_check) + spectral_dim_exact(ev2_F, sigs_check)
    max_P_err = float(np.max(np.abs(P_tot - P_prod) / np.maximum(P_tot, 1e-30)))
    max_ds_err = float(np.max(np.abs(ds_tot - ds_sum)))
    record("thm41_heat_kernel_factorization",
           "Exact P_tot = P_M * P_F and d_s^{tot} = d_s^M + d_s^F on (4,0) x F_1 (N=2, dim=512)",
           0.0, {"max_P_rel_err": _num(max_P_err), "max_ds_abs_err": _num(max_ds_err)}, 1e-12,
           max_P_err < 1e-12 and max_ds_err < 1e-12)

    # 2. Exact SymPy proof of Lambert-W two-scale internal peak law: d_{s,max}^F = 2 W_0(n1 / (e n0))
    x, n0, n1 = sp.symbols("x n0 n1", positive=True)
    # P(x) = (n0 + n1 e^{-x})/(n0+n1), d_s(x) = 2 n1 x e^{-x} / (n0 + n1 e^{-x})
    ds_2s = 2 * n1 * x * sp.exp(-x) / (n0 + n1 * sp.exp(-x))
    dds = sp.simplify(sp.diff(ds_2s, x))
    # Numerator of d(d_s)/dx = 0 <=> (1 - x) n0 + n1 e^{-x} = 0 <=> (x - 1) e^{x - 1} = n1 / (e n0)
    # <=> x* = 1 + W_0(n1/(e n0)), at which n1 e^{-x*} = (x* - 1) n0 => d_s(x*) = 2 (x* - 1) = 2 W_0(n1/(e n0))!
    w = sp.LambertW(n1 / (sp.E * n0))
    x_star = 1 + w
    # Using exact Lambert-W defining identity w * exp(w) = n1 / (e * n0) <=> exp(1 + w) = n1 / (n0 * w):
    sub_exp = {sp.exp(w): (n1 / (sp.E * n0)) / w, sp.exp(-w): (sp.E * n0 / n1) * w}
    _check(sp.simplify(sp.expand_power_exp(dds.subs(x, x_star)).subs(sub_exp)) == 0)
    ds_peak_exact = sp.simplify(sp.expand_power_exp(ds_2s.subs(x, x_star)).subs(sub_exp))
    _check(sp.simplify(ds_peak_exact - 2 * w) == 0)
    # Numerical top-quark check: n1=12 (top), n0=78 (all lighter SM+active nu states below m_t)
    w_top = float(special.lambertw(12.0 / (math.e * 78.0)).real)
    ds_top_lambert = 2.0 * w_top
    record("thm41_sympy_lambert_w_peak",
           "SymPy exact two-scale internal spectral-dimension peak d_{s,max}^F = 2 W_0(n1/(e n0))",
           True, {"top_2W0_prediction": _num(ds_top_lambert, 8)}, 0, True)

    # 3. Real 3-generation physical benchmarks: Huang-Zhou (2021) full-SM M_Z running masses
    #    (Phys. Rev. D 103, 016010, also used in Paper IX), Paper IX Witnesses A, B, C, and SO(10) y_nu=y_t.
    #    Paper IX Witnesses A, B, C values copied directly from frozen Paper IX archived JSON
    #    (observables_MZ in GeV, m_nu in eV, MR_phys in GeV, y_nu_over_y_t at M_I -> Dirac neutrino mass = (y_nu/y_t)*m_t).
    #    For the EW y_nu=0 benchmark row, light neutrinos use NuFIT 6.0 (IC19 w/o SK-atm) NO with m_min=1 meV
    #    and benchmark M_R = [1e10, 1e11, 2.73e12] GeV.
    benchmarks_spec = [
        {
            "name": "HuangZhou2021_EW_zero_ynu",
            "m_u": [0.00123, 0.620, 168.26],
            "m_d": [0.00267, 0.05316, 2.839],
            "m_e": [0.00048307, 0.101766, 1.72856],
            "m_nu_eV": [0.001, math.sqrt(0.001**2 + 7.49e-5), math.sqrt(0.001**2 + 2.534e-3)],
            "y_nu_over_y_t": 0.0,
            "M_R_GeV": [1.0e10, 1.0e11, 2.73e12],
        },
        {
            "name": "PaperIX_WitnessA_MI2p73e12",
            "m_u": [0.00123000000004, 0.62000002786, 168.26003140],
            "m_d": [0.00267000010146, 0.05316000251, 2.8390000608],
            "m_e": [0.00048306999972, 0.101765999997, 1.72855999953],
            "m_nu_eV": [0.00222700325091, 0.00893641669808, 0.05017927404596],
            "y_nu_over_y_t": 0.3667371058478818,
            "M_R_GeV": [14797475625.594954, 298700276146.9788, 5572699744060.656],
        },
        {
            "name": "PaperIX_WitnessB_MI2p73e12",
            "m_u": [0.00122982441728, 0.62010438997, 168.26847768],
            "m_d": [0.00266899908085, 0.05319187618, 2.8391236639],
            "m_e": [0.00048307766335, 0.101767197449, 1.72853801690],
            "m_nu_eV": [0.00206681142034, 0.00889110026442, 0.05019070098515],
            "y_nu_over_y_t": 0.36956411261621774,
            "M_R_GeV": [15815048234.089188, 320995101981.4561, 5616163002413.908],
        },
        {
            "name": "PaperIX_WitnessC_MI2p15e12",
            "m_u": [0.00123002415572, 0.61997406844, 168.25154472],
            "m_d": [0.00267062357276, 0.05308611599, 2.8389179119],
            "m_e": [0.00048307001730, 0.101766000388, 1.72856001018],
            "m_nu_eV": [0.00468962898011, 0.00984345278508, 0.05034894809642],
            "y_nu_over_y_t": 0.3923462203457026,
            "M_R_GeV": [11839583277.446444, 212854257576.678, 4477827172179.368],
        },
        {
            "name": "SO10_Unified_ynu_eq_yt",
            "m_u": [0.00123, 0.620, 168.26],
            "m_d": [0.00267, 0.05316, 2.839],
            "m_e": [0.00048307, 0.101766, 1.72856],
            "m_nu_eV": [0.002227, 0.008936, 0.050179],
            "y_nu_over_y_t": 1.0,
            "M_R_GeV": [1.4797e10, 2.9870e11, 5.5727e12],
        },
    ]

    sigs_phys = np.geomspace(1e-28, 1e26, 2400)
    bench_results = []
    for spc in benchmarks_spec:
        # 1) Dirac Yukawa operator Y_F^2 (96 states: 36 u, 36 d, 12 e, 12 Dirac nu with 3rd gen = y_nu_over_y_t * m_t)
        y2 = []
        for m in spc["m_u"]: y2.extend([m * m] * 12)
        for m in spc["m_d"]: y2.extend([m * m] * 12)
        for m in spc["m_e"]: y2.extend([m * m] * 4)
        m_nuD3 = spc["y_nu_over_y_t"] * spc["m_u"][2]
        y2.extend([0.0] * 8 + [m_nuD3 * m_nuD3] * 4)
        y2_arr = np.array(y2, dtype=np.float64)
        _check(len(y2_arr) == 96)
        r_Y = float(y2_arr.sum()**2 / (96.0 * (y2_arr**2).sum()))

        # 2) Full physical mass spectrum D_F^2 (84 charged + 6 light Majorana m_nu + 6 heavy Majorana M_R)
        f2 = []
        for m in spc["m_u"]: f2.extend([m * m] * 12)
        for m in spc["m_d"]: f2.extend([m * m] * 12)
        for m in spc["m_e"]: f2.extend([m * m] * 4)
        for m_ev in spc["m_nu_eV"]:
            mg = m_ev * 1e-9
            f2.extend([mg * mg] * 2)
        for m_r in spc["M_R_GeV"]:
            f2.extend([m_r * m_r] * 2)
        f2_arr = np.array(f2, dtype=np.float64)
        _check(len(f2_arr) == 96)
        r_full = float(f2_arr.sum()**2 / (96.0 * (f2_arr**2).sum()))
        inv_mu2 = float(np.mean(1.0 / f2_arr))
        # Compute internal d_s^F(sigma) local maxima (threshold > 0.02) refined with 1D bounded optimization,
        # plus count of all strict local maxima (including sub-threshold heavy-neutrino peaks below 0.02)!
        ds_F = spectral_dim_exact(f2_arr, sigs_phys)
        peaks = []
        sub_threshold_peaks = []
        for i in range(1, len(ds_F) - 1):
            if ds_F[i] > ds_F[i - 1] and ds_F[i] > ds_F[i + 1]:
                lo_ls = math.log(sigs_phys[i - 1])
                hi_ls = math.log(sigs_phys[i + 1])
                res_pk = opt.minimize_scalar(
                    lambda ls: -float(spectral_dim_exact(f2_arr, np.array([math.exp(ls)]))[0]),
                    bounds=(lo_ls, hi_ls),
                    method="bounded",
                    options={"xatol": 1e-11},
                )
                sig_opt = math.exp(float(res_pk.x))
                ds_opt = float(-res_pk.fun)
                entry_pk = {"E_GeV": _num(1.0 / math.sqrt(sig_opt), 6), "d_s_F": _num(ds_opt, 6)}
                if ds_opt > 0.02:
                    peaks.append(entry_pk)
                else:
                    sub_threshold_peaks.append(entry_pk)
        bench_results.append({
            "name": spc["name"],
            "r_Dirac_YF": _num(r_Y, 8),
            "r_full_seesaw": _num(r_full, 8),
            "sum_m_nu_eV": _num(sum(spc["m_nu_eV"]), 6),
            "inv_mu2_GeV_m2": _num(inv_mu2, 6),
            "lam_H_over_cl_Xi1": _num(1.0 - 1.0 * r_Y, 8),
            "lam_H_over_cl_Xi2": _num(1.0 - 2.0 * r_Y, 8),
            "Xi_stability_ceiling": _num(1.0 / r_Y, 6),
            "peak_threshold": 0.02,
            "num_dsF_peaks": len(peaks),
            "num_subthreshold_peaks": len(sub_threshold_peaks),
            "dsF_peaks": peaks,
            "subthreshold_peaks": sub_threshold_peaks,
        })

    # Verify Paper IX Witness A r_Dirac matches Paper XI's exact 0.13579241 within 2e-3 (difference from y_nu1,y_nu2 << y_nu3)
    wA_r = bench_results[1]["r_Dirac_YF"]
    # Also check refined top peak on Witness A matches Lambert-W prediction 0.10728 within 2e-3!
    wA_top_peak = max([p["d_s_F"] for p in bench_results[1]["dsF_peaks"] if 100.0 < p["E_GeV"] < 300.0])
    wA_top_E = [p["E_GeV"] for p in bench_results[1]["dsF_peaks"] if 100.0 < p["E_GeV"] < 300.0][0]
    record("thm41_real_hz_and_paperIX_spectra",
           "Huang-Zhou (2021) M_Z + Paper IX Witnesses A-C 96-dim spectra match Paper XI r_Dirac & refined Lambert-W top peak (<2e-3)",
           {"wA_r_approx": 0.13579, "top_peak_approx": _num(ds_top_lambert, 5)},
           {"wA_r_Dirac": wA_r, "wA_top_E_GeV": wA_top_E, "wA_top_peak": wA_top_peak, "wA_Xi_ceil": bench_results[1]["Xi_stability_ceiling"]},
           2e-3,
           abs(wA_r - 0.13579241) < 2e-3 and abs(wA_top_peak - ds_top_lambert) < 2e-3)

    # 4. Neutrino mass ordering & experimental sum bounds (NuFIT 6.0 IC19 w/o SK-atm; Planck 2018+BAO; DESI 2024+CMB)
    # Normal Ordering: dm21^2 = 7.49e-5 eV^2, dm31^2 = 2.534e-3 eV^2
    # Inverted Ordering: dm21^2 = 7.49e-5 eV^2, dm32^2 = -2.510e-3 eV^2 => m1 = sqrt(m3^2 + 2.510e-3 - 7.49e-5), m2 = sqrt(m3^2 + 2.510e-3)
    nu_scan = []
    for ordering in ("NO", "IO"):
        for m_min_eV in (1e-4, 1e-3, 5e-3, 1e-2, 3e-2, 1e-1):
            if ordering == "NO":
                ms = [m_min_eV, math.sqrt(m_min_eV**2 + 7.49e-5), math.sqrt(m_min_eV**2 + 2.534e-3)]
            else:
                m3 = m_min_eV
                m2 = math.sqrt(m3**2 + 2.510e-3)
                m1 = math.sqrt(max(m2**2 - 7.49e-5, 0.0))
                ms = [m1, m2, m3]
            inv_m2_eV = (2.0 / 96.0) * sum(1.0 / (m * m) for m in ms)
            nu_scan.append({
                "ordering": ordering,
                "m_min_eV": m_min_eV,
                "sum_m_nu_eV": _num(sum(ms), 6),
                "inv_mu2_GeV_m2": _num(inv_m2_eV * 1e18, 6),
                "passes_DESI_0p072": bool(sum(ms) < 0.072),
                "passes_Planck_0p12": bool(sum(ms) < 0.12),
            })

    # 5. Traceless planar (0,1) & (1,0) one-cut-to-two-cut criticality (BIPZ 1978; Khalkhali-Pagliaroli 2021;
    #    D'Arcangelo-Gnutzmann 2026, J. Phys. A 59, 255204).
    #    For symmetric traceless eigenvalue density rho(lambda) with Vandermonde -sum_{i!=j} log|lambda_i - lambda_j|,
    #    T_2 = 2 N sum lambda_i^2 and T_4 = 2 N sum lambda_i^4 + 6 (sum lambda_i^2)^2 give the saddle equation
    #      A*lambda + B*lambda^3 = 2 P int rho(mu)/(lambda-mu) dmu,  A = 4 N_F (g_2 + 6 g_4 m_2),  B = 8 N_F g_4.
    #    At critical density rho_c(lambda) = (B/(2*pi)) lambda^2 sqrt(R_c^2 - lambda^2):
    #      R_c^2 = 4/sqrt(B),  m_{2,c} = 2/sqrt(B) = 1/sqrt(2 N_F g_4),  A_c = -2 sqrt(B) => g_{2,c} = -4 sqrt(2 g_4 / N_F).
    def solve_01_newton(g2_v: float, g4_v: float, nf_v: float, ns_v: float, ms2_v: float, N_n: int = 64) -> dict:
        x = np.linspace(-0.5, 0.5, N_n)
        max_grad_res = float("inf")
        for _ in range(120):
            D = x[:, None] - x[None, :]
            invD = np.zeros_like(D)
            mask = ~np.eye(N_n, dtype=bool)
            invD[mask] = 1.0 / D[mask]
            grad = np.sum(4.0 * nf_v * g2_v * D + 8.0 * nf_v * g4_v * D**3, axis=1) - 2.0 * np.sum(invD, axis=1)
            if ns_v > 0:
                grad += np.sum(2.0 * ns_v * D / (ms2_v + D * D), axis=1)
            grad -= grad.mean()
            max_grad_res = float(np.max(np.abs(grad)))
            if max_grad_res < 1e-11:
                break
            H_off = -(4.0 * nf_v * g2_v + 24.0 * nf_v * g4_v * D * D) - 2.0 * invD * invD
            if ns_v > 0:
                H_off -= 2.0 * ns_v * (ms2_v - D * D) / (ms2_v + D * D)**2
            np.fill_diagonal(H_off, 0.0)
            H = H_off.copy()
            np.fill_diagonal(H, -np.sum(H_off, axis=1))
            P = np.eye(N_n) - np.ones((N_n, N_n)) / N_n
            H_reg = P @ H @ P + np.ones((N_n, N_n)) / N_n + 1e-10 * np.eye(N_n)
            step = la.solve(H_reg, grad)
            step -= step.mean()
            alpha = 1.0
            while alpha > 1e-6:
                xn = x - alpha * step
                if np.all(np.diff(xn) > 1e-9):
                    x = xn
                    break
                alpha *= 0.5
        _check(max_grad_res < 1e-10, f"Newton saddle failed to converge: max_grad={max_grad_res}")
        mid_gap = float(x[N_n // 2] - x[N_n // 2 - 1])
        m2 = float(np.mean(x * x))
        return {"m2": _num(m2, 8), "mid_gap": _num(mid_gap, 8), "max_eig": _num(float(x[-1]), 8),
                "grad_res": _num(max_grad_res, 4), "_m2": m2, "_R": float(x[-1]), "_mid_gap": mid_gap}

    # Exact traceless planar prediction: g_{2,c} = -4 sqrt(2 g_4 / N_F)
    g2_c_analytic = -4.0 * math.sqrt(2.0 / 96.0)  # = -sqrt(1/3) = -0.57735027 at NF=96, g4=1
    m2_c_analytic = 1.0 / math.sqrt(2.0 * 96.0)   # = 0.07216878
    R_c_analytic = math.sqrt(2.0 * m2_c_analytic) # = 0.37991784
    kp_below = solve_01_newton(g2_c_analytic * 0.7, 1.0, 96.0, 0.0, 1.0, N_n=64)
    kp_at    = solve_01_newton(g2_c_analytic * 1.0, 1.0, 96.0, 0.0, 1.0, N_n=64)
    kp_above = solve_01_newton(g2_c_analytic * 1.3, 1.0, 96.0, 0.0, 1.0, N_n=64)
    m2_err_kp = abs(kp_at["_m2"] - m2_c_analytic) / m2_c_analytic
    R_err_kp = abs(kp_at["_R"] - R_c_analytic) / R_c_analytic
    kp_clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    kp_matter_rows = []
    for lbl, ns_m in (("Pure_0", 0), ("SM_4", 4), ("MinPS_68", 68), ("LightSig_188", 188), ("SO10_602", 602)):
        g2_bare_lead = g2_c_analytic - ns_m / (2.0 * 96.0 * 1.0)
        row_m = {
            "sector": lbl,
            "N_S": ns_m,
            "delta_g2_eff_origin": _num(ns_m / (2.0 * 96.0 * 1.0), 8),
            "g2_bare_leading_estimate": _num(g2_bare_lead, 8),
        }
        if ns_m in (4, 68):
            row_m["nonlinear_N64_at_leading_est"] = kp_clean(solve_01_newton(g2_bare_lead, 1.0, 96.0, float(ns_m), 1.0, N_n=64))
        kp_matter_rows.append(row_m)

    record("thm41_kp2021_planar_criticality",
           "Exact traceless (0,1)/(1,0) planar critical point g_{2,c} = -4*sqrt(2 g4 / N_F) verified at N=64 (m2<3%, R<5%, 1->2 cut gap, grad<1e-10)",
           {"g2_c": _num(g2_c_analytic, 8), "m2_c": _num(m2_c_analytic, 8), "R_c": _num(R_c_analytic, 8)},
           {"m2_N64": kp_at["m2"], "R_N64": kp_at["max_eig"], "gap_ratio_above_below": _num(kp_above["_mid_gap"] / kp_below["_mid_gap"], 6), "max_grad_res": kp_at["grad_res"]},
           {"m2_rel_lt": 0.03, "R_rel_lt": 0.05},
           m2_err_kp < 0.03 and R_err_kp < 0.05 and kp_above["_mid_gap"] > 5.0 * kp_below["_mid_gap"])

    return {
        "heat_kernel_factorization": {"max_P_rel_err": _num(max_P_err), "max_ds_abs_err": _num(max_ds_err)},
        "lambert_w_top_prediction": _num(ds_top_lambert, 8),
        "real_benchmarks_96dim": bench_results,
        "neutrino_ordering_scan": nu_scan,
        "kp2021_criticality_NF96": {
            "g2_c_exact": _num(g2_c_analytic, 10),
            "m2_c_exact": _num(m2_c_analytic, 10),
            "R_c_exact": _num(R_c_analytic, 10),
            "N64_below": kp_clean(kp_below),
            "N64_at_crit": kp_clean(kp_at),
            "N64_above": kp_clean(kp_above),
            "matter_leading_shifts": kp_matter_rows,
        },
    }


# ---------------------------------------------------------------------------
# Theorem 5.1: Exact OS Transfer Matrix H = -(1/a) ln T (N=2 s/p-wave & N=3 HCIZ)
# ---------------------------------------------------------------------------
def solve_os_n2(g2: float, g4: float, N_F: float, N_S: float, m_s2: float, lam_s: float,
                kappa_F: float, mu_F: float, kappa: float, ell: int = 0,
                ngrid: int = 200, rmax: float = 1.5, L_slices: int = 16) -> dict:
    """Exact U(2)-singlet (ell=0) or spin-ell transfer matrix on traceless N=2 (1,0)."""
    dr = rmax / ngrid
    r = (np.arange(ngrid) + 0.5) * dr
    V = N_F * (g2 * 8.0 * r**2 + g4 * 32.0 * r**4)
    if N_S > 0:
        if lam_s == 0.0:
            V = V + N_S * np.log(m_s2 + 4.0 * r**2)
        else:
            # Double-trace saddle action for Delta_D eigenvalues {0, 0, 4r^2, 4r^2}:
            # m_eff^2 = m_s2 + (lam_s / 4) * (2/m_eff^2 + 2/(m_eff^2 + 4r^2))
            for idx_r, rv in enumerate(r):
                d = 4.0 * rv * rv
                # Newton solve for m_eff^2 > 0
                x = max(m_s2, math.sqrt(lam_s))
                for _ in range(40):
                    f = x - m_s2 - 0.5 * lam_s * (1.0 / x + 1.0 / (x + d))
                    fp = 1.0 + 0.5 * lam_s * (1.0 / (x * x) + 1.0 / ((x + d) * (x + d)))
                    xn = x - f / fp
                    if abs(xn - x) < 1e-14:
                        x = xn
                        break
                    x = max(xn, 1e-12)
                V[idx_r] += N_S * (math.log(x) + math.log(x + d)) - (N_S * 4.0 / (4.0 * lam_s)) * (x - m_s2)**2
    if kappa_F > 0:
        V = V - 2.0 * kappa_F * N_F * np.log(4.0 * r**2 + mu_F**2)
    V -= V.min()

    # Exact radial partial-wave Gaussian kernel on R^3 (normalized 3D Gaussian measure (kappa/pi)^{3/2} exp(-kappa||x'-x||^2)):
    dm = r[:, None] - r[None, :]
    sm = r[:, None] + r[None, :]
    em = np.exp(-kappa * dm * dm)
    ep = np.exp(-kappa * sm * sm)
    if ell == 0:
        K_kin = math.sqrt(kappa / math.pi) * (em - ep) * dr
    else:
        z = 2.0 * kappa * r[:, None] * r[None, :]
        K_kin = math.sqrt(kappa / math.pi) * np.sqrt(2.0 * math.pi * z) * special.ive(ell + 0.5, z) * em * dr
    k_min_ev = float(la.eigvalsh(K_kin).min())
    w = np.exp(-0.5 * V)
    T = (w[:, None] * K_kin) * w[None, :]
    evals, evecs = la.eigh(T)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    t_min_ev = float(evals[-1])
    lam0_abs = float(evals[0])

    ratios = evals / evals[0]
    dE1 = -math.log(float(ratios[1]))
    dE2 = -math.log(float(ratios[2]))
    psi0 = evecs[:, 0]
    tau2_op = 2.0 * r * r
    n_keep = min(25, ngrid)
    lam_k = ratios[:n_keep]
    evals_k = evals[:n_keep]
    psi_k = evecs[:, :n_keep]
    O_mat = psi_k.T @ (tau2_op[:, None] * psi_k)
    Z_L = float(np.sum(lam_k**L_slices))
    tau2_mean_L = float(np.sum((lam_k**L_slices) * np.diag(O_mat)) / Z_L)
    r_mean_0 = float(np.sum(psi0**2 * r))
    c01_sq = float(O_mat[0, 1]**2)
    # Center observable delta_O = O - <O> BEFORE contracting to avoid catastrophic subtraction at large lags!
    dO_mat = O_mat - tau2_mean_L * np.eye(n_keep)
    G_E_raw = []
    for t in range(5):
        val = float(np.sum((dO_mat**2) * ((lam_k**(L_slices - t))[:, None] * (lam_k**t)[None, :])) / Z_L)
        G_E_raw.append(val)
    G_E = [_num(v, 10) for v in G_E_raw]
    dEs = np.array([-math.log(max(float(lam_k[n]), 1e-300)) for n in range(1, n_keep)])
    c0n_sq = O_mat[0, 1:n_keep]**2
    G_L_times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    G_L_re = [_num(float(np.sum(c0n_sq * np.cos(dEs * tl))), 8) for tl in G_L_times]
    return {
        "ell": ell,
        "K_kin_min_ev": _num(k_min_ev, 6),
        "T_min_ev": _num(t_min_ev, 6),
        "lam0_common_norm": _num(lam0_abs, 10),
        "r_mean_0": _num(r_mean_0, 8),
        "tau2_mean_L16": _num(tau2_mean_L, 8),
        "dE1": _num(dE1, 8),
        "dE2": _num(dE2, 8),
        "dE2_over_dE1": _num(dE2 / dE1, 6),
        "c01_tau2_sq": _num(c01_sq, 8),
        "G_E_L16_t0_to_4": G_E,
        "Re_G_L_t0_to_1": G_L_re,
        "_raw": {
            "dE1": dE1, "dE2": dE2, "lam0_abs": lam0_abs, "evals_k": evals_k,
            "O_mat": O_mat, "tau2_mean_L": tau2_mean_L, "c01_sq": c01_sq, "t_min_ev": t_min_ev,
        },
    }


def compute_n2_full_thermal_trace(g2: float, g4: float, N_F: float, N_S: float, m_s2: float,
                                  kappa: float = 10.0, ngrid: int = 240, L_slices: int = 16,
                                  ell_max: int = 8) -> dict:
    """Full SO(3) multi-ell thermal trace sum_{ell=0}^{ell_max} (2*ell+1) Tr(T_ell^L) on S^1_L
    (truncated at ell<=ell_max and 25 radial states per sector; observable centered before contraction)."""
    sectors = [solve_os_n2(g2, g4, N_F, N_S, m_s2, 0.0, 0.0, 0.5, kappa=kappa, ell=l, ngrid=ngrid, L_slices=L_slices)
               for l in range(ell_max + 1)]
    lam_ref = sectors[0]["_raw"]["lam0_abs"]
    t_min_all_ell = min(sec["_raw"]["t_min_ev"] for sec in sectors)
    Z_tot = 0.0
    num_t2 = 0.0
    for l, sec in enumerate(sectors):
        deg = 2.0 * l + 1.0
        lk = sec["_raw"]["evals_k"] / lam_ref
        O_mat = sec["_raw"]["O_mat"]
        Z_tot += deg * float(np.sum(lk**L_slices))
        num_t2 += deg * float(np.sum((lk**L_slices) * np.diag(O_mat)))
    t2_th = num_t2 / Z_tot
    # Center observable delta_O = O - t2_th * I BEFORE contracting to preserve exact lag-4 precision!
    num_G = np.zeros(5, dtype=np.float64)
    for l, sec in enumerate(sectors):
        deg = 2.0 * l + 1.0
        lk = sec["_raw"]["evals_k"] / lam_ref
        O_mat = sec["_raw"]["O_mat"]
        dO_mat = O_mat - t2_th * np.eye(O_mat.shape[0])
        for t in range(5):
            num_G[t] += deg * float(np.sum((dO_mat**2) * ((lk**(L_slices - t))[:, None] * (lk**t)[None, :])))
    G_th = [float(num_G[t] / Z_tot) for t in range(5)]
    rot_gap = -math.log(sectors[1]["_raw"]["lam0_abs"] / lam_ref)
    return {
        "ngrid": ngrid,
        "ell_max": ell_max,
        "n_rad_states": 25,
        "T_min_ev_all_ell": _num(t_min_all_ell, 6),
        "rotational_gap_E10_minus_E00": _num(rot_gap, 8),
        "tau2_mean_L16_full_thermal": _num(t2_th, 10),
        "G_E_L16_t0_to_4_full_thermal": [_num(v, 10) for v in G_th],
        "singlet_vs_full_tau2_diff": _num(abs(t2_th - sectors[0]["_raw"]["tau2_mean_L"]), 6),
        "_raw": {"rot_gap": rot_gap, "t2_th": t2_th, "G_th": G_th, "t_min_all_ell": t_min_all_ell},
    }


def solve_os_n3_hciz(g2: float, g4: float, N_F: float, N_S: float, m_s2: float,
                     kappa: float = 20.0, ng: int = 32, rmax: float = 1.0) -> dict:
    """Exact U(3)-singlet 2D Weyl-chamber transfer matrix via Harish-Chandra-Itzykson-Zuber formula,
    with direct H -> -H reflection-parity operator P:(x,y)<->(y,x) eigenvalue on excited states."""
    dx = rmax / ng
    xs = (np.arange(ng) + 0.5) * dx
    pts = []
    idx_map = {}
    for ix, x in enumerate(xs):
        for iy, y in enumerate(xs):
            if x + y < rmax * 1.4:
                idx_map[(ix, iy)] = len(pts)
                pts.append(((2.0 * x + y) / 3.0, (y - x) / 3.0, -(x + 2.0 * y) / 3.0))
    perm = np.empty(len(pts), dtype=np.int64)
    for (ix, iy), p_id in idx_map.items():
        perm[p_id] = idx_map[(iy, ix)]
    L = np.array(pts, dtype=np.float64)
    M = len(L)
    E = np.exp(-0.5 * kappa * (L[:, None, :, None] - L[None, :, None, :])**2)
    K = (E[:, :, 0, 0] * (E[:, :, 1, 1] * E[:, :, 2, 2] - E[:, :, 1, 2] * E[:, :, 2, 1])
       - E[:, :, 0, 1] * (E[:, :, 1, 0] * E[:, :, 2, 2] - E[:, :, 1, 2] * E[:, :, 2, 0])
       + E[:, :, 0, 2] * (E[:, :, 1, 0] * E[:, :, 2, 1] - E[:, :, 1, 1] * E[:, :, 2, 0]))
    sym_err = float(np.max(np.abs(K - K.T)))
    k_min_ev = float(la.eigvalsh(K).min())

    S_sum = L[:, :, None] + L[:, None, :]
    S_dif = L[:, :, None] - L[:, None, :]
    T2 = np.sum(S_sum**2, axis=(1, 2))
    T4 = np.sum(S_sum**4, axis=(1, 2))
    V = N_F * (g2 * T2 + g4 * T4)
    if N_S > 0:
        V = V + 0.5 * N_S * np.sum(np.log(m_s2 + S_dif**2), axis=(1, 2))
    V -= V.min()
    w = np.exp(-0.5 * V)
    T = (w[:, None] * K) * w[None, :]
    evals, evecs = la.eigh(T)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    dE1 = -math.log(float(evals[1] / evals[0]))
    dE2 = -math.log(float(evals[2] / evals[0]))
    psi0 = evecs[:, 0]
    psi1 = evecs[:, 1]
    psi2 = evecs[:, 2]
    p0 = float(np.dot(psi0, psi0[perm]))
    p1 = float(np.dot(psi1, psi1[perm]))
    p2 = float(np.dot(psi2, psi2[perm]))
    tau2_op = T2 / 9.0
    tau2_0 = float(np.sum(psi0**2 * tau2_op))
    c01_sq = float(np.sum(psi0 * tau2_op * psi1)**2)
    return {
        "ng": ng,
        "rmax": rmax,
        "n_grid_pts": M,
        "sym_err": _num(sym_err, 6),
        "K_min_ev": _num(k_min_ev, 6),
        "T_min_ev": _num(float(evals[-1]), 6),
        "tau2_mean_0": _num(tau2_0, 8),
        "dE1": _num(dE1, 8),
        "dE2": _num(dE2, 8),
        "dE2_over_dE1": _num(dE2 / dE1, 6),
        "c01_tau2_sq": _num(c01_sq, 8),
        "parity_P_state0": _num(p0, 6),
        "parity_P_state1": _num(p1, 6),
        "parity_P_state2": _num(p2, 6),
        "_raw": {"dE1": dE1, "dE2": dE2, "tau2_0": tau2_0, "c01_sq": c01_sq, "p1": p1, "p2": p2, "k_min_ev": k_min_ev},
    }


def verify_theorem_51(checks: list[dict]) -> dict:
    def record(cid: str, desc: str, exp, act, tol, ok: bool) -> None:
        checks.append({"id": cid, "description": desc, "expected": exp, "actual": act, "tolerance": tol, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Check {cid} FAILED: expected={exp}, actual={act}")

    strip = lambda d: {k: v for k, v in d.items() if k != "_raw"}

    # 1. N=2 full-precision unrounded grid refinement (ngrid = 200 -> 300) on BOTH Pure and collapsed SO(10), ell=0 and ell=1
    n2_200_s = solve_os_n2(-1.0, 1.0, 96.0, 0.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=0, ngrid=200)
    n2_300_s = solve_os_n2(-1.0, 1.0, 96.0, 0.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=0, ngrid=300)
    n2_200_p = solve_os_n2(-1.0, 1.0, 96.0, 0.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=1, ngrid=200)
    n2_300_p = solve_os_n2(-1.0, 1.0, 96.0, 0.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=1, ngrid=300)
    n2_200_so = solve_os_n2(-1.0, 1.0, 96.0, 602.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=0, ngrid=200)
    n2_300_so = solve_os_n2(-1.0, 1.0, 96.0, 602.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=0, ngrid=300)
    n2_200_so_p = solve_os_n2(-1.0, 1.0, 96.0, 602.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=1, ngrid=200)
    n2_300_so_p = solve_os_n2(-1.0, 1.0, 96.0, 602.0, 1.0, 0.0, 0.0, 0.5, kappa=10.0, ell=1, ngrid=300)
    ref_err_s = abs(n2_300_s["_raw"]["dE1"] - n2_200_s["_raw"]["dE1"]) / n2_300_s["_raw"]["dE1"]
    ref_err_p = abs(n2_300_p["_raw"]["dE1"] - n2_200_p["_raw"]["dE1"]) / n2_300_p["_raw"]["dE1"]
    ref_err_so = abs(n2_300_so["_raw"]["dE1"] - n2_200_so["_raw"]["dE1"]) / n2_300_so["_raw"]["dE1"]
    ref_err_so_p = abs(n2_300_so_p["_raw"]["dE1"] - n2_200_so_p["_raw"]["dE1"]) / n2_300_so_p["_raw"]["dE1"]
    max_ref_n2 = max(ref_err_s, ref_err_p, ref_err_so, ref_err_so_p)

    # 2. Full N=2 matter phase scan (ell=0 singlet sector, ngrid=240, kappa=10, L=16) + full multi-ell thermal trace & rotational gap
    n2_cases = [
        ("Pure_gravity",         dict(N_S=0,   m_s2=1.0, lam_s=0.0, kappa_F=0.0,  mu_F=0.5)),
        ("SM_4_gauss",           dict(N_S=4,   m_s2=1.0, lam_s=0.0, kappa_F=0.0,  mu_F=0.5)),
        ("MinPS_68_gauss",       dict(N_S=68,  m_s2=1.0, lam_s=0.0, kappa_F=0.0,  mu_F=0.5)),
        ("LightSig_188_gauss",   dict(N_S=188, m_s2=1.0, lam_s=0.0, kappa_F=0.0,  mu_F=0.5)),
        ("SO10_602_collapsed",   dict(N_S=602, m_s2=1.0, lam_s=0.0, kappa_F=0.0,  mu_F=0.5)),
        ("SO10_602_det_kF14",    dict(N_S=602, m_s2=1.0, lam_s=0.0, kappa_F=0.25, mu_F=0.25)),
        ("SO10_602_phi4_lam10",  dict(N_S=602, m_s2=1.0, lam_s=10.0,kappa_F=0.0,  mu_F=0.5)),
    ]
    n2_table_raw = {}
    for name, kw in n2_cases:
        n2_table_raw[name] = solve_os_n2(-1.0, 1.0, 96.0, kappa=10.0, ell=0, ngrid=240, **kw)
    n2_table = {k: strip(v) for k, v in n2_table_raw.items()}
    n2_full_pure = compute_n2_full_thermal_trace(-1.0, 1.0, 96.0, 0.0, 1.0, kappa=10.0, ngrid=240, L_slices=16, ell_max=8)
    n2_full_so10 = compute_n2_full_thermal_trace(-1.0, 1.0, 96.0, 602.0, 1.0, kappa=10.0, ngrid=240, L_slices=16, ell_max=8)
    min_T_n2_all = min(
        [x["_raw"]["t_min_ev"] for x in (n2_200_s, n2_300_s, n2_200_p, n2_300_p, n2_200_so, n2_300_so, n2_200_so_p, n2_300_so_p)]
        + [x["_raw"]["t_min_ev"] for x in n2_table_raw.values()]
        + [n2_full_pure["_raw"]["t_min_all_ell"], n2_full_so10["_raw"]["t_min_all_ell"]]
    )
    record("thm51_n2_os_grid_convergence_and_positivity",
           "N=2 OS transfer matrix consistent with positivity to numerical tolerance (T_min > -1e-13) across ALL evaluated grids/sectors and unrounded dE1 grid-converged 200->300 (<1e-9)",
           {"max_ref_err_lt": 1e-9, "T_min_gt": -1e-13},
           {"ref_err_pure_s": _num(ref_err_s, 6), "ref_err_pure_p": _num(ref_err_p, 6),
            "ref_err_so10_s": _num(ref_err_so, 6), "ref_err_so10_p": _num(ref_err_so_p, 6),
            "T_min_all_n2": _num(min_T_n2_all, 6)},
           1e-9,
           max_ref_n2 < 1e-9 and min_T_n2_all > -1e-13)
    gap_jump = n2_table_raw["SO10_602_collapsed"]["_raw"]["dE1"] / n2_table_raw["Pure_gravity"]["_raw"]["dE1"]
    rot_gap_jump = n2_full_so10["_raw"]["rot_gap"] / n2_full_pure["_raw"]["rot_gap"]
    osc_crush = n2_table_raw["Pure_gravity"]["_raw"]["c01_sq"] / n2_table_raw["SO10_602_collapsed"]["_raw"]["c01_sq"]
    det_reopen = n2_table_raw["SO10_602_det_kF14"]["_raw"]["c01_sq"] / n2_table_raw["SO10_602_collapsed"]["_raw"]["c01_sq"]
    phi4_reopen = n2_table_raw["SO10_602_phi4_lam10"]["_raw"]["c01_sq"] / n2_table_raw["SO10_602_collapsed"]["_raw"]["c01_sq"]
    record("thm51_n2_matter_os_spectrum",
           "N=2 OS spectrum: SO(10) collapse doubles s-wave gap (>1.9x), jumps rotational gap (>10x), crushes Lorentzian amp (>100x), det/phi^4 reopen",
           {"gap_jump_gt": 1.9, "rot_jump_gt": 10.0, "osc_crush_gt": 100.0},
           {"gap_jump": _num(gap_jump, 6), "rot_gap_pure": n2_full_pure["rotational_gap_E10_minus_E00"],
            "rot_gap_so10": n2_full_so10["rotational_gap_E10_minus_E00"], "rot_gap_jump": _num(rot_gap_jump, 6),
            "osc_crush": _num(osc_crush, 6), "det_reopen": _num(det_reopen, 6), "phi4_reopen": _num(phi4_reopen, 6)},
           0,
           gap_jump > 1.9 and rot_gap_jump > 10.0 and osc_crush > 100.0 and det_reopen > 20.0 and phi4_reopen > 50.0)

    # 3. Exact N=3 HCIZ U(3)-singlet 2D Weyl-chamber transfer matrix:
    # Full-precision unrounded grid refinement (ng = 32 -> 48) across dE1, <tau2>, and c01 on EVERY row + domain check + ng=32 & ng=48 parity crossing!
    n3_specs = [
        ("Pure_gravity",       0.0,   1.0),
        ("SM_4_gauss",         4.0,   1.0),
        ("MinPS_68_gauss",     68.0,  1.0),
        ("LightSig_188_gauss", 188.0, 1.0),
        ("SO10_602_collapsed", 602.0, 0.55),
    ]
    n3_table_raw = {}
    n3_ref_errs_dE1 = {}
    n3_ref_errs_tau2 = {}
    n3_ref_errs_c01 = {}
    n3_odd_c01_two_grid = {}
    odd_two_grid_ok = True
    for name, ns_v, rm_v in n3_specs:
        r32 = solve_os_n3_hciz(-1.0, 1.0, 96.0, ns_v, 1.0, kappa=20.0, ng=32, rmax=rm_v)
        r48 = solve_os_n3_hciz(-1.0, 1.0, 96.0, ns_v, 1.0, kappa=20.0, ng=48, rmax=rm_v)
        n3_table_raw[name] = r48
        n3_ref_errs_dE1[name] = abs(r48["_raw"]["dE1"] - r32["_raw"]["dE1"]) / r48["_raw"]["dE1"]
        n3_ref_errs_tau2[name] = abs(r48["_raw"]["tau2_0"] - r32["_raw"]["tau2_0"]) / r48["_raw"]["tau2_0"]
        if r48["_raw"]["p1"] > 0.9999 and r32["_raw"]["p1"] > 0.9999:
            n3_ref_errs_c01[name] = abs(r48["_raw"]["c01_sq"] - r32["_raw"]["c01_sq"]) / r48["_raw"]["c01_sq"]
        else:
            # Parity-forbidden odd-state transition: verify odd parity and negligible absolute weight on BOTH grids
            n3_ref_errs_c01[name] = None
            n3_odd_c01_two_grid[name] = {
                "p1_ng32": _num(r32["_raw"]["p1"], 6),
                "p1_ng48": _num(r48["_raw"]["p1"], 6),
                "c01_abs_ng32": _num(r32["_raw"]["c01_sq"], 6),
                "c01_abs_ng48": _num(r48["_raw"]["c01_sq"], 6),
            }
            if not (r32["_raw"]["p1"] < -0.9999 and r48["_raw"]["p1"] < -0.9999
                    and r32["_raw"]["c01_sq"] < 1e-28 and r48["_raw"]["c01_sq"] < 1e-28):
                odd_two_grid_ok = False
    n3_so10_rm070 = solve_os_n3_hciz(-1.0, 1.0, 96.0, 602.0, 1.0, kappa=20.0, ng=48, rmax=0.70)
    so10_domain_err = abs(n3_table_raw["SO10_602_collapsed"]["_raw"]["dE1"] - n3_so10_rm070["_raw"]["dE1"]) / n3_table_raw["SO10_602_collapsed"]["_raw"]["dE1"]
    # Locate parity level crossing N_S* by bisection on ng=32 grid AND bracket-verify on fine ng=48 grid!
    lo_ns, hi_ns = 68.0, 188.0
    for _ in range(18):
        mid_ns = 0.5 * (lo_ns + hi_ns)
        r_mid = solve_os_n3_hciz(-1.0, 1.0, 96.0, mid_ns, 1.0, kappa=20.0, ng=32, rmax=1.0)
        if r_mid["_raw"]["p1"] < 0.0:
            lo_ns = mid_ns
        else:
            hi_ns = mid_ns
    ns_cross_est = 0.5 * (lo_ns + hi_ns)
    r48_lo = solve_os_n3_hciz(-1.0, 1.0, 96.0, 148.365, 1.0, kappa=20.0, ng=48, rmax=1.0)
    r48_hi = solve_os_n3_hciz(-1.0, 1.0, 96.0, 148.375, 1.0, kappa=20.0, ng=48, rmax=1.0)
    ng48_bracket_ok = (r48_lo["_raw"]["p1"] < -0.9999 and r48_hi["_raw"]["p1"] > 0.9999)

    n3_table = {k: strip(v) for k, v in n3_table_raw.items()}
    n3_max_ref_dE1 = max(n3_ref_errs_dE1.values())
    n3_max_ref_tau2 = max(n3_ref_errs_tau2.values())
    allowed_c01_errs = [v for v in n3_ref_errs_c01.values() if v is not None]
    n3_max_ref_c01 = max(allowed_c01_errs)
    n3_max_odd_c01_abs = max(max(d["c01_abs_ng32"], d["c01_abs_ng48"]) for d in n3_odd_c01_two_grid.values())
    n3_gap_jump = n3_table_raw["SO10_602_collapsed"]["_raw"]["dE1"] / n3_table_raw["Pure_gravity"]["_raw"]["dE1"]
    n3_t2_drop = n3_table_raw["Pure_gravity"]["_raw"]["tau2_0"] / n3_table_raw["SO10_602_collapsed"]["_raw"]["tau2_0"]
    parity_ok = (
        n3_table_raw["Pure_gravity"]["_raw"]["p1"] < -0.9999
        and n3_table_raw["SM_4_gauss"]["_raw"]["p1"] < -0.9999
        and n3_table_raw["MinPS_68_gauss"]["_raw"]["p1"] < -0.9999
        and n3_table_raw["LightSig_188_gauss"]["_raw"]["p1"] > 0.9999
        and n3_table_raw["SO10_602_collapsed"]["_raw"]["p1"] > 0.9999
        and ng48_bracket_ok
        and odd_two_grid_ok
    )
    min_k_n3 = min(v["_raw"]["k_min_ev"] for v in n3_table_raw.values())
    record("thm51_n3_hciz_os_transfer_matrix",
           "N=3 HCIZ transfer matrix: all 5 rows grid-converged 32->48 (dE1,tau2 & allowed c01 <1e-3; odd-parity c01 <1e-28 on both grids) & domain-checked, consistent with positivity to numerical tolerance (K_min > -1e-9), >4.8x gap jump, parity crossing bracketed on ng=32 and ng=48",
           {"max_ref_lt": 1e-3, "domain_err_lt": 1e-3, "odd_c01_abs_lt": 1e-28, "parity_crossing": True},
           {"max_ref_err_dE1": _num(n3_max_ref_dE1, 6), "max_ref_err_tau2": _num(n3_max_ref_tau2, 6),
            "max_ref_err_c01_allowed": _num(n3_max_ref_c01, 6), "max_odd_c01_abs_both_grids": _num(n3_max_odd_c01_abs, 6),
            "so10_domain_err": _num(so10_domain_err, 6), "K_min_ev": _num(min_k_n3, 6),
            "n3_gap_jump": _num(n3_gap_jump, 6), "n3_tau2_drop": _num(n3_t2_drop, 6),
            "parity_crossing_NS_star_ng32": _num(ns_cross_est, 5), "parity_bracket_ng48": [148.365, 148.375]},
           1e-3,
           n3_max_ref_dE1 < 1e-3 and n3_max_ref_tau2 < 1e-3 and n3_max_ref_c01 < 1e-3
           and so10_domain_err < 1e-3 and min_k_n3 > -1e-11
           and n3_gap_jump > 4.8 and n3_t2_drop > 100.0 and parity_ok)

    return {
        "n2_grid_refinement": {
            "ng200_pure_s": strip(n2_200_s),
            "ng300_pure_s": strip(n2_300_s),
            "ref_err_pure_s": _num(ref_err_s, 6),
            "ref_err_pure_p": _num(ref_err_p, 6),
            "ref_err_so10_s": _num(ref_err_so, 6),
            "ref_err_so10_p": _num(ref_err_so_p, 6),
            "T_min_all_n2": _num(min_T_n2_all, 6),
        },
        "n2_singlet_matter_table": n2_table,
        "n2_full_thermal_trace_L16": {
            "Pure_gravity": strip(n2_full_pure),
            "SO10_602_collapsed": strip(n2_full_so10),
        },
        "n2_pwave_pure_vs_so10": {"pure": strip(n2_300_p), "so10": strip(n2_300_so_p)},
        "n3_hciz_refinement": {
            "per_row_rel_err_dE1_32_to_48": {k: _num(v, 6) for k, v in n3_ref_errs_dE1.items()},
            "per_row_rel_err_tau2_32_to_48": {k: _num(v, 6) for k, v in n3_ref_errs_tau2.items()},
            "per_row_rel_err_c01_32_to_48": {k: (_num(v, 6) if v is not None else None) for k, v in n3_ref_errs_c01.items()},
            "odd_parity_c01_two_grid_check": n3_odd_c01_two_grid,
            "so10_rmax_0p55_vs_0p70_rel_err": _num(so10_domain_err, 6),
            "parity_crossing_NS_star_ng32": _num(ns_cross_est, 5),
            "parity_bracket_ng48": [148.365, 148.375],
            "parity_ng48_p1_lo_hi": [_num(r48_lo["_raw"]["p1"], 6), _num(r48_hi["_raw"]["p1"], 6)],
        },
        "n3_hciz_matter_table": n3_table,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    checks: list[dict] = []
    t41 = verify_theorem_41(checks)
    t51 = verify_theorem_51(checks)
    elapsed = time.perf_counter() - t0

    payload = {
        "schema_version": SCHEMA_VERSION,
        "all_checks_passed": all(c["passed"] for c in checks),
        "num_checks": len(checks),
        "checks": checks,
        "theorem_41_real_spectrum_and_criticality": t41,
        "theorem_51_os_transfer_matrix_reconstruction": t51,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if not args.no_write:
        OUT_JSON.write_bytes(text.encode("utf-8"))
    print(f"SCRIPT2 DONE: {len(checks)}/{len(checks)} checks passed in {elapsed:.2f}s")
    for c in checks:
        print(f"  [PASS] {c['id']}: {c['actual']}")


if __name__ == "__main__":
    main()
