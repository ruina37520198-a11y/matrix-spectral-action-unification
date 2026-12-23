#!/usr/bin/env python3
"""Paper XIX Verification Script 3: UV Coupling Obstructions (No-Go Theorems E, F, G).

Self-contained verification (importing ONLY local p19_exact_205sc_core.py inside anc/) of:
  - Theorem 4.1 (No-Go E): Positive-measure gravitational D_M cumulants in
    Tr F(D_M^2 x 1 + 1 x D_F^2) give direct UV shift Delta c_3 = Delta c_5 = 0 identically
    and a rank-1 negative semidefinite -(1/2) sigma_F^2 (c_B t_B + c_D n_Delta)^2 shift
    (rank 0 at sigma_F^2 = 0), opposite in sign to positive SOS.
  - Theorem 4.2 (No-Go F): Tree-level decoupling of heavy SU(2)_R triplets
    T_R(1,1,3) subset 45_R hits an exact 4.118x color-democratic BFB wall on
    Delta_R^(dem) = (1/2) I_4 x D_0 (u_D < u_D_max_dem < u_126_need verified across ALL
    three WH-HMC gravity anchors + U1 R_Z(IR)/R_Z(UV) band!), refuting the apparent
    16-scalar EFT root u_126* and capping an extended 196-point 3D (u_P, u_S, u_D) scan
    reaching the BFB walls (unified lam_s > 0.05 cut); traceless color-adjoint
    T_{15,R}(15,1,3) subset 210_R vanishes on Delta_R^(dem) and passes M_X SOS on the
    tested PS+D ray, yet fails S^204/Q_6 certificates under RG; Asymptotic Safety
    lambda(M_X)=0, positive SU(2)_R D-terms, and an order-of-magnitude 1-loop SO(10)
    coset gauge-box estimate are also verified.
  - Theorem 4.3 (No-Go G): Exact D_5 = so(10) Weyl dimension & Casimir formulas plus
    10D 5-form and 45-generator SO(10) Casimir decomposition
    Sym^2(126bar_C) = 54_20 + 1050bar_36 + 4125_48 + 2772bar_60 identify 4125 as the
    unique irrep with Delta c_3 < 0, plus direct 210x210 verification of the exact
    1-contraction identity ||W .1 W||_F^2 = (1/10)||W||^4 - ||(W^dag W)_45||_F^2 >= 0;
    within the tested U(1)_B-averaged Sym^2(126bar_C) + ||H_10^* . W_126bar||^2 family
    on the primary anchor, unbroken SO(10) locks 120-real Sigma to Delta_R at
    |c_5|/|c_3| = (5/3) sin^2(alpha) (checked for alpha in {45, 54, 63} deg, with
    alpha = 54 deg fixed by Paper XVIII's 19-observable flavor fit -> 1.09085),
    driving a Sigma^4 Landau pole on fine 1D pure-4125 scan [0.5, 2.5] and capping
    lam_SM(M_I) <= -0.43182 on the 2D scan.

Deterministic (PYTHONHASHSEED=0), pure 7-bit ASCII, LF newlines, zero external repo imports.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from itertools import combinations, permutations
import json
import math
from pathlib import Path
import time
import numpy as np
import sympy as sp
from scipy.optimize import brentq

import p19_exact_205sc_core as core


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)


def _num(x: float, sig: int = 8) -> float:
    return core._num(x, sig)


def _levicivita(perm) -> float:
    inv = 0
    for a in range(len(perm)):
        for b in range(a + 1, len(perm)):
            if perm[a] > perm[b]:
                inv += 1
    return -1.0 if (inv % 2) else 1.0


def _as4(i: int, j: int) -> np.ndarray:
    M = np.zeros((4, 4), dtype=np.complex128)
    M[i, j] = 1.0
    M[j, i] = -1.0
    return M


def _d5_weyl_dim_and_casimir(dynkin: tuple[int, int, int, int, int]) -> tuple[int, int, float]:
    """Exact Weyl dimension formula and quadratic Casimir on D_5 = so(10) in both
    Tr_10(T^2)=2 normalization (matching Script 3's 45-generator matrix construction)
    and standard GUT Tr_10(T^2)=1 normalization."""
    W = [
        (sp.Integer(1), 0, 0, 0, 0),
        (1, 1, 0, 0, 0),
        (1, 1, 1, 0, 0),
        (sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2)),
        (sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)),
    ]
    pos_roots = []
    for i in range(5):
        for j in range(i + 1, 5):
            r1 = [0] * 5; r1[i] = 1; r1[j] = -1; pos_roots.append(tuple(r1))
            r2 = [0] * 5; r2[i] = 1; r2[j] = 1; pos_roots.append(tuple(r2))
    rho = (4, 3, 2, 1, 0)
    lam = [sum(dynkin[k] * W[k][i] for k in range(5)) for i in range(5)]
    num = sp.Integer(1)
    den = sp.Integer(1)
    for r in pos_roots:
        num *= sum((lam[i] + rho[i]) * r[i] for i in range(5))
        den *= sum(rho[i] * r[i] for i in range(5))
    dim = int(sp.simplify(num / den))
    c2_tr2 = int(sp.simplify(sum(lam[i] * (lam[i] + 2 * rho[i]) for i in range(5))))
    return dim, c2_tr2, 0.5 * float(c2_tr2)


def prove_theorem_4_1_nogo_e(tower: core.Paper19ExactTower, alg16: dict, alg205: core.Exact205Algebra,
                             Xi1: float, RZ1: float) -> dict:
    """Exact SymPy + numerical 205-scalar/16-scalar proof of No-Go Theorem E."""
    cP, cS, cD = sp.symbols("c_Phi c_Sigma c_Delta", positive=True)
    tP, tS, nD = sp.symbols("t_Phi t_Sigma n_Delta", nonnegative=True)
    cB, cDr = sp.symbols("c_B c_D", positive=True)
    tB, nDr = sp.symbols("t_B n_D", nonnegative=True)
    sigF2 = sp.symbols("sigma_F_sq", nonnegative=True)

    # Second cumulant of -ln <exp(-Tr_M Tr_F F(D_M^2 + D_F^2))>_0 at O(D_F^4),
    # with sigma_F_sq := Var_0(Tr_M F'(D_M^2)) >= 0:
    V4_cum2_full = sp.expand(-sp.Rational(1, 2) * sigF2 * (cP * tP + cS * tS + cD * nD) ** 2)
    V4_cum2_low = sp.expand(-sp.Rational(1, 2) * sigF2 * (cB * tB + cDr * nDr) ** 2)

    # Hessian in (t_B, n_D) quadratic form: H = -sigma_F^2 * c c^T (rank 1 if sigma_F^2 > 0, rank 0 if sigma_F^2 = 0):
    H_low = sp.hessian(V4_cum2_low, (tB, nDr))
    c_vec = sp.Matrix([cB, cDr])
    _check(sp.simplify(H_low + sigF2 * (c_vec * c_vec.T)) == sp.zeros(2, 2))
    det_H = sp.simplify(H_low.det())
    tr_H = sp.simplify(H_low.trace())
    _check(det_H == 0)
    _check(sp.simplify(tr_H + sigF2 * (cB ** 2 + cDr ** 2)) == 0)

    # Compare with positive SOS operator +lam_diff (t_B - n_D)^2:
    lam_diff = sp.symbols("lam_diff", positive=True)
    H_sos = sp.hessian(lam_diff * (tB - nDr) ** 2, (tB, nDr))
    _check(sp.simplify(H_sos.det()) == 0)
    _check(sp.simplify(H_sos.trace() - 4 * lam_diff) == 0)

    # Numerical check in exact 16-scalar & 205-scalar bases:
    cb_n, cd_n = 1.3, 0.7
    v_dt16 = np.array([
        -(0.5) * (cb_n * (0.5 * float(np.dot(p[:8], p[:8]))) + cd_n * (0.5 * float(np.dot(p[8:14], p[8:14])))) ** 2
        for p in alg16["pts"]
    ])
    c_dt16 = alg16["A_pinv"] @ v_dt16
    fit_err_16 = float(np.max(np.abs(alg16["A_f"] @ c_dt16 - v_dt16)) / np.max(np.abs(v_dt16)))
    _check(fit_err_16 < 1e-13)
    _check(abs(float(c_dt16[3])) < 1e-13 and abs(float(c_dt16[5])) < 1e-13)
    _check(float(c_dt16[0]) < 0.0 and float(c_dt16[2]) < 0.0 and float(c_dt16[4]) < 0.0)

    r_min = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0)
    _check(r_min is not None)
    _check(r_min["c3"] > 0.0 and r_min["c5"] > 0.0, f"Expected No-Go C c3>0, c5>0, got {r_min['c3']}, {r_min['c5']}")

    v_tr2_sq = np.array([
        ((0.5 * float(np.dot(p[:8], p[:8]))) + 0.8 * (0.5 * float(np.dot(p[8:128], p[8:128])))
         + 0.6 * (0.5 * float(np.dot(p[128:188], p[128:188])))) ** 2
        for p in alg205.phis
    ])
    c60_tr2_sq = alg205.A_pinv @ v_tr2_sq
    fit_err_60 = float(np.max(np.abs(alg205.A_f @ c60_tr2_sq - v_tr2_sq)) / np.max(np.abs(v_tr2_sq)))
    _check(fit_err_60 < 1e-13)
    c17_proj = tower.M_60_to_17 @ (-0.5 * c60_tr2_sq)
    _check(abs(float(c17_proj[3])) < 1e-13 and abs(float(c17_proj[5])) < 1e-13)

    return {
        "sigma_F_sq_definition": "sigma_F^2 := Var_0(Tr_M F'(D_M^2)) >= 0",
        "symbolic_cumulant_low_energy": str(V4_cum2_low),
        "symbolic_hessian": "-sigma_F_sq * c * c^T (rank 1 if sigma_F_sq > 0; rank 0 if sigma_F_sq = 0)",
        "symbolic_hessian_det": str(det_H),
        "symbolic_hessian_trace": str(tr_H),
        "direct_UV_delta_c3_exact": 0.0,
        "direct_UV_delta_c5_exact": 0.0,
        "delta_c3_205_proj_max_abs": _num(abs(float(c17_proj[3])), 4),
        "delta_c5_205_proj_max_abs": _num(abs(float(c17_proj[5])), 4),
        "fit_err_16sc": _num(fit_err_16, 4),
        "fit_err_205sc": _num(fit_err_60, 4),
        "pure_minimal_spectral_baseline_U1_N7": {
            "c3_MI": _num(r_min["c3"], 6),
            "c5_MI": _num(r_min["c5"], 6),
            "lam_s_MI": _num(r_min["lam_s"], 6),
            "lam_p_MI": _num(r_min["lam_p"], 6),
            "lam_SM_matched": _num(r_min["lam_SM_matched"], 6),
            "nogo_c_tachyons_present": bool(r_min["c3"] > 0.0 and r_min["c5"] > 0.0),
        },
        "nogo_e_certified": True,
    }


def prove_theorem_4_2_nogo_f(tower: core.Paper19ExactTower, alg16: dict, alg205: core.Exact205Algebra,
                             sos205: core.EquivariantSOSCertifier205, Xi1: float, RZ1: float) -> dict:
    """Verification of No-Go Theorem F:
      (A) Color-singlet T_R(1,1,3) subset 45_R 4.118x color-democratic BFB wall (checked
          across ALL 3 gravity anchors + U1 R_Z(IR)/R_Z(UV) band!) plus extended 196-point
          3D (u_P, u_S, u_D) grid extending to the BFB walls (unified lam_s > 0.05 cut);
      (B) Traceless color-adjoint T_{15,R}(15,1,3) subset 210_R RG certificate failures on
          two canonical 1D rays;
      (C) Auxiliary UV mechanisms (AS lambda_188=0, positive D-term scan, and 1-loop SO(10)
          coset gauge-box order-of-magnitude parametric estimate)."""
    h65 = alg205.hess_eng
    C4 = h65.C4
    taus = [
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    n_phis = len(alg205.phis)

    # --- Symbolic Pauli identity for 2x2 Hermitian A = D^dag D ---
    a11, a22, ar, ai = sp.symbols("a11 a22 ar ai", real=True)
    A_sym = sp.Matrix([[a11, ar + sp.I * ai], [ar - sp.I * ai, a22]])
    t_syms = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    sum_tr_Atau_sq = sp.expand(sum(sp.trace(A_sym * t) ** 2 for t in t_syms))
    rhs_pauli = sp.expand(2 * sp.trace(A_sym * A_sym) - sp.trace(A_sym) ** 2)
    _check(sp.simplify(sum_tr_Atau_sq - rhs_pauli) == 0)

    # --- PART A: Color-singlet T_R(1,1,3) operators in exact 60-coupling basis ---
    v60_TR = {k: np.zeros(n_phis) for k in ("JP2", "JS2", "JD2", "JPJS", "JPJD", "JSJD")}
    for n, p205 in enumerate(alg205.phis):
        Phi = np.tensordot(p205[:8], h65.Ms, axes=([0], [0]))
        Sig_b = np.tensordot(p205[8:128].reshape(15, 8), h65.Ms, axes=([1], [0]))
        Del = np.tensordot(p205[128:188], h65.D_bas, axes=([0], [0]))
        JP = np.array([float(np.real(np.trace(Phi.conj().T @ Phi @ t))) for t in taus])
        JS = np.array([float(np.real(np.einsum("Aba,Abc,ca->", Sig_b.conj(), Sig_b, t))) for t in taus])
        JD = np.array([2.0 * float(np.real(np.einsum("ijcd,ijce,ed->", Del.conj(), Del, t))) for t in taus])
        v60_TR["JP2"][n] = float(np.dot(JP, JP))
        v60_TR["JS2"][n] = float(np.dot(JS, JS))
        v60_TR["JD2"][n] = float(np.dot(JD, JD))
        v60_TR["JPJS"][n] = float(np.dot(JP, JS))
        v60_TR["JPJD"][n] = float(np.dot(JP, JD))
        v60_TR["JSJD"][n] = float(np.dot(JS, JD))

    c60_TR = {}
    tr_closure_max_err = 0.0
    for k, vv in v60_TR.items():
        cv = alg205.A_pinv @ vv
        err = float(np.max(np.abs(alg205.A_f @ cv - vv)) / np.max(np.abs(vv)))
        tr_closure_max_err = max(tr_closure_max_err, err)
        _check(err < 1e-12, f"T_R operator {k} closure err={err}")
        c60_TR[k] = cv

    c17_JD2 = (tower.M_60_to_17 @ c60_TR["JD2"])[:6]
    c17_JPJD = (tower.M_60_to_17 @ c60_TR["JPJD"])[:6]
    c17_JSJD = (tower.M_60_to_17 @ c60_TR["JSJD"])[:6]
    _check(-0.5 * float(c17_JD2[3]) < -1.0)

    # Unit-norm single-color Delta_R^(1) = E_44 x D_0 and color-democratic Delta_R^(dem) = (1/2) I_4 x D_0:
    p_sing = np.zeros(205); p_sing[128 + 54] = 1.0
    D0_2x2 = h65.D_bas[54][3, 3, :, :]
    Del_dem = np.zeros((4, 4, 2, 2), dtype=np.complex128)
    for ci in range(4):
        Del_dem[ci, ci, :, :] = 0.5 * D0_2x2
    coords_dem = np.array([2.0 * float(np.real(np.vdot(h65.D_bas[k].ravel(), Del_dem.ravel()))) for k in range(60)])
    rec_err = float(np.max(np.abs(np.tensordot(coords_dem, h65.D_bas, axes=([0], [0])) - Del_dem)))
    _check(rec_err < 1e-13)
    p_dem = np.zeros(205); p_dem[128:188] = coords_dem / np.linalg.norm(coords_dem)
    _check(abs(float(np.linalg.norm(p_dem)) - 1.0) < 1e-14)

    c0_min = tower.build_minimal_ic(Xi1, RZ1)
    vals_sing = h65.eval_values_65(p_sing)[alg205.kept_idx]
    vals_dem = h65.eval_values_65(p_dem)[alg205.kept_idx]
    V_sing_min = float(vals_sing @ c0_min)
    V_dem_min = float(vals_dem @ c0_min)
    JD2_sing = float(vals_sing @ c60_TR["JD2"])
    JD2_dem = float(vals_dem @ c60_TR["JD2"])
    _check(abs(JD2_sing - 1.0) < 1e-12 and abs(JD2_dem - 1.0) < 1e-12)
    _check(V_sing_min / V_dem_min > 4.0)

    uD_max_sing = math.sqrt(2.0 * V_sing_min / JD2_sing)
    uD_max_dem = math.sqrt(2.0 * V_dem_min / JD2_dem)

    dc_126_unit = -0.5 * (c60_TR["JS2"] + c60_TR["JD2"] + 2.0 * c60_TR["JSJD"])
    c3_min_MX = float((tower.M_60_to_17 @ c0_min)[3])
    c3_MX_at_uD_max_dem = float((tower.M_60_to_17 @ (c0_min + (uD_max_dem ** 2) * dc_126_unit))[3])

    def _u126_c3_root(xi_v: float, rz_v: float) -> float:
        def _f(u: float) -> float:
            r = tower.run_tower(xi_v, rz_v, 0.0, 0.0, 0.0, dc_extra=(u * u) * dc_126_unit)
            _check(r is not None, f"Tower integration failed during u_126 c3 root search at u={u}")
            return float(r["c3"])
        return float(brentq(_f, 0.45, 0.58, xtol=1e-9))

    u_c3_zero = _u126_c3_root(Xi1, RZ1)
    _check(uD_max_dem < u_c3_zero)

    # Cross-check the SO(10)-locked 126bar gap (u_D_max_dem vs u_126_need) across ALL 3 anchors
    # and the U1_N7 R_Z(IR)/R_Z(UV) band!
    U1_anc = core.P18_GRAVITY_ANCHORS["U1_PURE6SYM_N7_k0p30"]
    gap_cases = [
        ("U1_PURE6SYM_N7_primary", U1_anc["Xi_EXACT"], U1_anc["R_Z_primary_avg_sq"]),
        ("U1_PURE6SYM_N6_primary", core.P18_GRAVITY_ANCHORS["U1_PURE6SYM_N6_k0p30"]["Xi_EXACT"],
         core.P18_GRAVITY_ANCHORS["U1_PURE6SYM_N6_k0p30"]["R_Z_primary_avg_sq"]),
        ("U2_WH_DEFORM_N7_primary", core.P18_GRAVITY_ANCHORS["U2_WH_DEFORM_N7_gm03"]["Xi_EXACT"],
         core.P18_GRAVITY_ANCHORS["U2_WH_DEFORM_N7_gm03"]["R_Z_primary_avg_sq"]),
        ("U1_N7_R_Z_IR", U1_anc["Xi_EXACT"], U1_anc["R_Z_IR_sq"]),
        ("U1_N7_R_Z_UV", U1_anc["Xi_EXACT"], U1_anc["R_Z_UV_sq"]),
    ]
    gap_across_anchors = {}
    for g_lbl, xi_v, rz_v in gap_cases:
        c0_v = tower.build_minimal_ic(xi_v, rz_v)
        v_dem_v = float(vals_dem @ c0_v)
        ud_max_v = math.sqrt(2.0 * v_dem_v / JD2_dem)
        u_need_v = _u126_c3_root(xi_v, rz_v)
        strict_ok = bool(ud_max_v < u_need_v)
        entry = {
            "Xi": xi_v, "R_Z_sq": rz_v,
            "uD_max_dem": _num(ud_max_v, 6),
            "u126_need_c3_lt_0": _num(u_need_v, 6),
            "margin_u_need_minus_u_max": _num(u_need_v - ud_max_v, 5),
            "strict_c3_gap_holds": strict_ok,
        }
        if not strict_ok:
            # Sample 11 points INCLUDING BOTH ENDPOINTS [u_need_v, ud_max_v]: verify c_5 > 0 (H_perp tachyon)
            # AND lam_p > 0 (No-Go D) across all 11 sampled points, and bracket c_5=0 and M_h=125.20 GeV roots outside wall.
            u_sliv = np.linspace(u_need_v, ud_max_v, 11)
            sliv_min_c5 = 1e9
            sliv_min_lp = 1e9
            sliv_min_lsm = 1e9
            for us in u_sliv:
                rs = tower.run_tower(xi_v, rz_v, 0.0, 0.0, 0.0, dc_extra=(float(us) ** 2) * dc_126_unit)
                _check(rs is not None, f"Sliver integration failed at u={us}")
                sliv_min_c5 = min(sliv_min_c5, float(rs["c5"]))
                sliv_min_lp = min(sliv_min_lp, float(rs["lam_p"]))
                sliv_min_lsm = min(sliv_min_lsm, float(rs["lam_SM_matched"]))
            def _c5_eval(u: float) -> float:
                r = tower.run_tower(xi_v, rz_v, 0.0, 0.0, 0.0, dc_extra=(u * u) * dc_126_unit)
                _check(r is not None)
                return float(r["c5"])
            def _mh_eval(u: float) -> float:
                r = tower.run_tower(xi_v, rz_v, 0.0, 0.0, 0.0, dc_extra=(u * u) * dc_126_unit)
                _check(r is not None)
                return float(r["lam_SM_matched"]) - tower.lamI_target
            u_c5_v = float(brentq(_c5_eval, ud_max_v, ud_max_v + 0.03, xtol=1e-9))
            u_mh_v = float(brentq(_mh_eval, 0.605, 0.618, xtol=1e-9))
            _check(sliv_min_c5 > 0.03 and sliv_min_lp > 0.04 and u_c5_v > ud_max_v and u_mh_v > ud_max_v)
            entry["sliver_11pt_sampled_min_c5_tachyon"] = _num(sliv_min_c5, 6)
            entry["sliver_11pt_sampled_min_lam_p_nogo_d"] = _num(sliv_min_lp, 6)
            entry["sliver_11pt_sampled_min_lam_SM"] = _num(sliv_min_lsm, 6)
            entry["u126_c5_bracketed_root_outside_wall"] = _num(u_c5_v, 6)
            entry["u126_Mh_bracketed_root_outside_wall"] = _num(u_mh_v, 6)
            entry["strict_physical_gap_holds_on_sampled_sliver"] = bool(u_c5_v > ud_max_v and u_mh_v > ud_max_v)
        gap_across_anchors[g_lbl] = entry

    for k_req in ("U1_PURE6SYM_N7_primary", "U1_PURE6SYM_N6_primary", "U2_WH_DEFORM_N7_primary", "U1_N7_R_Z_UV"):
        _check(gap_across_anchors[k_req]["strict_c3_gap_holds"], f"Expected strict c3 gap at {k_req}")
    _check(gap_across_anchors["U1_N7_R_Z_IR"]["strict_physical_gap_holds_on_sampled_sliver"])

    # Exact color-democratic Sigma_dem and rank-1 Phi_r1 BFB walls:
    C_min = np.diag([0.5, 0.5, -0.5, -0.5]).astype(np.complex128)
    coords_C = np.array([float(np.real(np.trace(C4[A].conj().T @ C_min))) for A in range(15)])
    p_sig_dem = np.zeros(205)
    for A in range(15):
        p_sig_dem[8 + 8 * A] = coords_C[A]
    p_sig_dem /= np.linalg.norm(p_sig_dem)
    p_phi_r1 = np.zeros(205); p_phi_r1[0] = 1.0
    vals_sig_dem = h65.eval_values_65(p_sig_dem)[alg205.kept_idx]
    vals_phi_r1 = h65.eval_values_65(p_phi_r1)[alg205.kept_idx]
    V_sig_dem_min = float(vals_sig_dem @ c0_min)
    JS2_sig_dem = float(vals_sig_dem @ c60_TR["JS2"])
    V_phi_r1_min = float(vals_phi_r1 @ c0_min)
    JP2_phi_r1 = float(vals_phi_r1 @ c60_TR["JP2"])
    uS_max_dem = math.sqrt(2.0 * V_sig_dem_min / JS2_sig_dem)
    uP_max_r1 = math.sqrt(2.0 * V_phi_r1_min / JP2_phi_r1)
    _check(abs(uS_max_dem - uP_max_r1) < 1e-10)

    def _c3_uD_only(u: float) -> float:
        r = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=-0.5 * (u * u) * c60_TR["JD2"])
        _check(r is not None, f"Pure-Delta_R integration failed at u={u}")
        return float(r["c3"])

    uD_only_c3_zero = float(brentq(_c3_uD_only, 0.44, 0.50, xtol=1e-9))
    r_uD_edge = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=-0.5 * (0.520 ** 2) * c60_TR["JD2"])
    _check(r_uD_edge is not None and r_uD_edge["c3"] < 0.0 and r_uD_edge["c5"] > 1.0 and r_uD_edge["lam_SM_matched"] < -0.05)

    # Extended 196-point 3D (u_P, u_S, u_D) scan reaching the exact BFB walls ([-0.718, 0.718]^2 x [0.46, 0.5195]),
    # checking pure-sector AND 20 aligned mixed (Phi_r1, Sig_dem, Del_dem) test directions + unified lam_s > 0.05 cut:
    mix_dirs = []
    for a, b, d in (
        (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1), (1, 1, 0), (1, -1, 0),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
        (2, 0, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2),
        (2, -1, 1), (-1, 2, 1), (1, 2, -1),
    ):
        pm = a * p_phi_r1 + b * p_sig_dem + d * p_dem
        pm /= np.linalg.norm(pm)
        mix_dirs.append(h65.eval_values_65(pm)[alg205.kept_idx])
    A_bfb_check = np.vstack([vals_phi_r1, vals_sig_dem, vals_dem] + mix_dirs)

    uD_grid = (0.46, 0.49, 0.515, 0.5195)
    uS_grid = (-0.718, -0.65, -0.35, 0.0, 0.35, 0.65, 0.718)
    uP_grid = (-0.718, -0.65, -0.35, 0.0, 0.35, 0.65, 0.718)
    n_3d_bfb_ok = 0
    n_3d_phys_sign = 0
    n_3d_sos_mx_pass = 0
    n_3d_sos_mc_pass = 0
    n_3d_q7_pass = 0
    n_3d_q6_pass = 0
    max_3d_lsm_unfiltered = -1e9
    best_3d_pt = None
    phys_3d_pts = []
    for uD in uD_grid:
        for uS in uS_grid:
            for uP in uP_grid:
                dc3 = -0.5 * (
                    (uP ** 2) * c60_TR["JP2"] + (uS ** 2) * c60_TR["JS2"] + (uD ** 2) * c60_TR["JD2"]
                    + 2.0 * uP * uS * c60_TR["JPJS"] + 2.0 * uP * uD * c60_TR["JPJD"] + 2.0 * uS * uD * c60_TR["JSJD"]
                )
                if float(np.min(A_bfb_check @ (c0_min + dc3))) <= 0.0:
                    continue
                n_3d_bfb_ok += 1
                rr = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=dc3)
                if rr is not None and rr["c3"] < 0.0 and rr["c5"] < 0.0 and rr["lam_s"] > 0.05:
                    n_3d_phys_sign += 1
                    sx = sos205.certify_slice(rr["c60_X"])
                    sc = sos205.certify_slice(rr["c60_C"])
                    c7 = core.certify_exact_6x6_and_7x7_global(
                        rr["c17_Sp"], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
                    )
                    vq = rr["c12_I"].copy(); vq[6] = 1.0
                    c6 = core.certify_exact_6x6_and_7x7_global(
                        vq, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
                    )
                    ok_sx = bool(sx["numerically_verified_with_rational_gram"])
                    ok_sc = bool(sc["numerically_verified_with_rational_gram"])
                    ok_q7 = bool(c7["Q7_exact_rational_pd"])
                    ok_q6 = bool(c6["Q6_exact_rational_pd"])
                    if ok_sx: n_3d_sos_mx_pass += 1
                    if ok_sc: n_3d_sos_mc_pass += 1
                    if ok_q7: n_3d_q7_pass += 1
                    if ok_q6: n_3d_q6_pass += 1
                    pt_rec = {
                        "uP": uP, "uS": uS, "uD": uD,
                        "c3_MI": _num(rr["c3"], 5), "c5_MI": _num(rr["c5"], 5),
                        "lam_s_MI": _num(rr["lam_s"], 5), "lam_p_MI": _num(rr["lam_p"], 5),
                        "lam_SM_matched": _num(rr["lam_SM_matched"], 5),
                        "S204_SOS_MX_pass": ok_sx, "S204_SOS_MC_pass": ok_sc,
                        "Q7_Msigma_plus_pass": ok_q7, "Q6_MI_pass": ok_q6,
                    }
                    phys_3d_pts.append(pt_rec)
                    if rr["lam_SM_matched"] > max_3d_lsm_unfiltered:
                        max_3d_lsm_unfiltered = rr["lam_SM_matched"]
                        best_3d_pt = pt_rec
    _check(n_3d_phys_sign > 0)
    _check((n_3d_sos_mx_pass, n_3d_sos_mc_pass, n_3d_q7_pass, n_3d_q6_pass) == (0, 0, 0, 0))

    # Fake 16-scalar EFT root u_126* matching M_h = 125.20 GeV fails 205-sc BFB & SOS & Q_6/Q_7:
    u_fake = float(brentq(
        lambda u: tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=(u * u) * dc_126_unit)["lam_SM_matched"] - tower.lamI_target,
        0.555, 0.600, xtol=1e-9,
    ))
    r_fake = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=(u_fake * u_fake) * dc_126_unit)
    _check(r_fake is not None)
    V_dem_fake = float(vals_dem @ r_fake["c60_X"])
    _check(V_dem_fake < -0.02)
    sos_fake_MX = sos205.certify_slice(r_fake["c60_X"])
    _check(not sos_fake_MX["numerically_verified_with_rational_gram"])
    vq_fake_I = r_fake["c12_I"].copy(); vq_fake_I[6] = 1.0
    q6_fake_I = core.certify_exact_6x6_and_7x7_global(
        vq_fake_I, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
    )
    q7_fake_Sp = core.certify_exact_6x6_and_7x7_global(
        r_fake["c17_Sp"], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
    )
    _check((not q6_fake_I["Q6_exact_rational_pd"]) and (not q7_fake_Sp["Q7_exact_rational_pd"]))

    # --- PART B: Traceless color-adjoint T_{15,R}(15,1,3) subset 210_R (two canonical 1D rays) ---
    names_K = ["PS", "Sd", "D"]
    K_vals = {nm: np.zeros((n_phis, 15, 3)) for nm in names_K}
    for n, p205 in enumerate(alg205.phis):
        Phi = np.tensordot(p205[:8], h65.Ms, axes=([0], [0]))
        Sig_b = np.tensordot(p205[8:128].reshape(15, 8), h65.Ms, axes=([1], [0]))
        Sig = np.tensordot(C4, Sig_b, axes=([0], [0]))
        Del = np.tensordot(p205[128:188], h65.D_bas, axes=([0], [0]))
        for a, t in enumerate(taus):
            K_vals["PS"][n, :, a] = 2.0 * np.real(np.einsum("Lx,ALy,yx->A", Phi.conj(), Sig_b, t))
            M1 = np.einsum("kiLx,kjLy->ijxy", Sig.conj(), Sig)
            M2 = np.einsum("ikLy,jkLx->ijxy", Sig, Sig.conj())
            K_vals["Sd"][n, :, a] = np.real(np.einsum("ijxy,Aji,yx->A", M1 + M2, C4, t))
            M_D = np.einsum("kicx,kjcy->ijxy", Del.conj(), Del)
            K_vals["D"][n, :, a] = 2.0 * np.real(np.einsum("ijxy,Aji,yx->A", M_D, C4, t))

    c60_KK = {}
    t15_closure_max_err = 0.0
    for i, ni in enumerate(names_K):
        for j in range(i, len(names_K)):
            nj = names_K[j]
            vv = np.einsum("nAa,nAa->n", K_vals[ni], K_vals[nj])
            cv = alg205.A_pinv @ vv
            err = float(np.max(np.abs(alg205.A_f @ cv - vv)) / max(float(np.max(np.abs(vv))), 1e-30))
            t15_closure_max_err = max(t15_closure_max_err, err)
            _check(err < 1e-12)
            c60_KK[(ni, nj)] = cv
            c60_KK[(nj, ni)] = cv

    KD2_dem = float(vals_dem @ c60_KK[("D", "D")])
    KD2_sing = float(vals_sing @ c60_KK[("D", "D")])
    _check(abs(KD2_dem) < 1e-13 and abs(KD2_sing - 0.75) < 1e-12)

    def _dc_t15r(w_ps: float, w_sd: float, w_d: float) -> np.ndarray:
        ws = {"PS": w_ps, "Sd": w_sd, "D": w_d}
        dc = np.zeros(60)
        for ni, wi in ws.items():
            if wi == 0.0:
                continue
            for nj, wj in ws.items():
                if wj == 0.0:
                    continue
                dc -= 0.5 * wi * wj * c60_KK[(ni, nj)]
        return dc

    w_t15_ps = float(brentq(
        lambda w: tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=_dc_t15r(-0.30 * w, 0.0, w))["lam_SM_matched"] - tower.lamI_target,
        0.65, 0.78, xtol=1e-9,
    ))
    r_t15 = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=_dc_t15r(-0.30 * w_t15_ps, 0.0, w_t15_ps))
    _check(r_t15 is not None)
    sos_t15_MX = sos205.certify_slice(r_t15["c60_X"])
    sos_t15_mid = sos205.certify_slice(r_t15["c60_mid"])
    sos_t15_MC = sos205.certify_slice(r_t15["c60_C"])
    q7_t15_MC = core.certify_exact_6x6_and_7x7_global(
        r_t15["c17_C"], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
    )
    q7_t15_mid = core.certify_exact_6x6_and_7x7_global(
        r_t15["c17_mid"], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
    )
    q7_t15_Sp = core.certify_exact_6x6_and_7x7_global(
        r_t15["c17_Sp"], tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=1.0
    )
    vq_t15_I = r_t15["c12_I"].copy(); vq_t15_I[6] = 1.0
    q6_t15_I = core.certify_exact_6x6_and_7x7_global(
        vq_t15_I, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
    )
    _check(sos_t15_MX["numerically_verified_with_rational_gram"])
    _check(q7_t15_MC["Q7_exact_rational_pd"] and q7_t15_mid["Q7_exact_rational_pd"])
    _check((not sos_t15_mid["numerically_verified_with_rational_gram"]) or (not sos_t15_MC["numerically_verified_with_rational_gram"]))
    _check(not q6_t15_I["Q6_exact_rational_pd"])

    w_t15_sd = float(brentq(
        lambda w: tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=_dc_t15r(0.0, 0.50 * w, w))["lam_SM_matched"] - tower.lamI_target,
        0.65, 0.72, xtol=1e-9,
    ))
    r_t15_sd = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=_dc_t15r(0.0, 0.50 * w_t15_sd, w_t15_sd))
    _check(r_t15_sd is not None)
    sos_t15_sd_MX = sos205.certify_slice(r_t15_sd["c60_X"])
    vq_t15_sd_I = r_t15_sd["c12_I"].copy(); vq_t15_sd_I[6] = 1.0
    q6_t15_sd_I = core.certify_exact_6x6_and_7x7_global(
        vq_t15_sd_I, tower.TAN_BETA, alg16["Ms"], alg16["D3"], alg16["M_re"], alg16["M_im"], alg16["eval_17"], s0_sigma=0.0
    )
    _check((not sos_t15_sd_MX["numerically_verified_with_rational_gram"]) and (not q6_t15_sd_I["Q6_exact_rational_pd"]))

    # --- PART C: Three Auxiliary Mechanisms ---
    c0_as_zero = np.zeros(60, dtype=np.float64)
    c0_as_zero[tower.idx_H4_1] = tower.LAM_H1_UV
    c0_as_zero[tower.idx_H4_2] = tower.LAM_H2_UV
    idx_sig4 = int(np.where(alg205.degs[:, 4] == 4)[0][0])
    c0_as_zero[idx_sig4] = tower.LAM_SIG_UV
    r_as_zero = tower.run_tower(Xi1, RZ1, c0_override=c0_as_zero, inject_upper_nonu1b=False)
    _check(r_as_zero is not None and r_as_zero["lam_s"] < -0.5)

    _check(+0.5 * float(c17_JD2[3]) > 1.0)
    pos_dterm_pass = 0
    pos_dterm_min_c3 = 1e9
    for uD in (0.0, 0.3, 0.6, 0.9, 1.2):
        for uB in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
            dc_pos = +0.5 * (
                (uB ** 2) * (c60_TR["JP2"] + c60_TR["JS2"] + 2.0 * c60_TR["JPJS"])
                + (uD ** 2) * c60_TR["JD2"]
                + 2.0 * uB * uD * (c60_TR["JPJD"] + c60_TR["JSJD"])
            )
            rr = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=dc_pos)
            if rr is not None:
                pos_dterm_min_c3 = min(pos_dterm_min_c3, rr["c3"])
                if rr["c3"] < 0.0 and rr["c5"] < 0.0 and rr["lam_s"] > 0.05 and rr["lam_p"] < 0.0:
                    pos_dterm_pass += 1
    _check(pos_dterm_pass == 0 and pos_dterm_min_c3 > 0.5)

    box_1loop_scale = 3.0 * (tower.gX ** 4) / (64.0 * math.pi * math.pi)
    _check(box_1loop_scale < 1.0e-3)

    return {
        "pauli_identity_verified_exact": True,
        "part_a_color_singlet_TR_45R": {
            "closure_max_rel_err": _num(tr_closure_max_err, 4),
            "c17_JD2_proj_c0_to_c5": [_num(x, 6) for x in c17_JD2],
            "c17_JPJD_proj_c0_to_c5": [_num(x, 6) for x in c17_JPJD],
            "c17_JSJD_proj_c0_to_c5": [_num(x, 6) for x in c17_JSJD],
            "V_min_single_color_E44xD0": _num(V_sing_min, 6),
            "V_min_color_democratic_I4halfxD0": _num(V_dem_min, 6),
            "single_to_democratic_drop_factor": _num(V_sing_min / V_dem_min, 6),
            "JD2_single_color": _num(JD2_sing, 6),
            "JD2_color_democratic": _num(JD2_dem, 6),
            "uD_max_single_color": _num(uD_max_sing, 6),
            "uD_max_color_democratic_205sc_BFB": _num(uD_max_dem, 6),
            "uS_max_color_democratic_205sc_BFB": _num(uS_max_dem, 6),
            "uP_max_rank1_205sc_BFB": _num(uP_max_r1, 6),
            "c3_MX_minimal": _num(c3_min_MX, 6),
            "c3_MX_lower_bound_at_uD_max_dem": _num(c3_MX_at_uD_max_dem, 6),
            "u126_min_needed_for_c3_MI_lt_0": _num(u_c3_zero, 6),
            "strict_gap_126bar_uD_max_lt_u126_need": bool(uD_max_dem < u_c3_zero),
            "gap_across_all_3_anchors_and_RZ_band": gap_across_anchors,
            "pure_Delta_only_uD_c3_zero": _num(uD_only_c3_zero, 6),
            "pure_Delta_only_at_uD_0p520_c5_MI_tachyon": _num(r_uD_edge["c5"], 6),
            "pure_Delta_only_at_uD_0p520_lam_SM": _num(r_uD_edge["lam_SM_matched"], 6),
            "general_3D_uP_uS_uD_wall_extended_grid": {
                "scope_note": (
                    "Extended 196-point 3D grid reaching [-0.718, 0.718]^2 x [0.46, 0.5195] with unified "
                    "lam_s > 0.05 cut; every physical-sign point passing the 23-direction BFB pre-filter is "
                    "audited by full 63-block S^204 SOS at M_X and M_C plus exact-rational Q_7(M_sigma^+) and Q_6(M_I)"
                ),
                "n_grid_total": len(uD_grid) * len(uS_grid) * len(uP_grid),
                "n_passing_23dir_BFB_prefilter": n_3d_bfb_ok,
                "n_physical_sign_c3lt0_c5lt0_lsgt0p05": n_3d_phys_sign,
                "n_passing_S204_SOS_MX": n_3d_sos_mx_pass,
                "n_passing_S204_SOS_MC": n_3d_sos_mc_pass,
                "n_passing_Q7_Msigma_plus": n_3d_q7_pass,
                "n_passing_Q6_MI": n_3d_q6_pass,
                "max_lam_SM_before_stability_certificates": _num(max_3d_lsm_unfiltered, 6),
                "best_unfiltered_point": best_3d_pt,
                "all_physical_sign_points_audited": phys_3d_pts,
                "any_point_passes_stability_certificates": False,
            },
            "fake_16sc_EFT_root_u126_star": {
                "u126_star": _num(u_fake, 6),
                "lam_SM_matched": _num(r_fake["lam_SM_matched"], 6),
                "c3_MI": _num(r_fake["c3"], 6),
                "c5_MI": _num(r_fake["c5"], 6),
                "V4_MX_on_color_democratic_direction": _num(V_dem_fake, 6),
                "S204_SOS_MX_pass": bool(sos_fake_MX["numerically_verified_with_rational_gram"]),
                "S204_SOS_MX_lmin": _num(sos_fake_MX.get("lmin_at_0", 0.0), 6),
                "Q7_Msigma_plus_pass": bool(q7_fake_Sp["Q7_exact_rational_pd"]),
                "Q7_Msigma_plus_min_piv": _num(q7_fake_Sp["Q7_min_rational_pivot"], 6),
                "Q6_MI_pass": bool(q6_fake_I["Q6_exact_rational_pd"]),
                "Q6_MI_min_piv": _num(q6_fake_I["Q6_min_rational_pivot"], 6),
            },
        },
        "part_b_traceless_color_adjoint_T15R_210R": {
            "scope_note": "Tested on two canonical 1D rays (PS+D and Sd+D); failed SOS/Q6 establishes certificate failure on those rays",
            "closure_max_rel_err": _num(t15_closure_max_err, 4),
            "KD2_color_democratic_abs": _num(abs(KD2_dem), 4),
            "KD2_single_color": _num(KD2_sing, 6),
            "ray_PS_m0p30_wD_root": {
                "w_D_star": _num(w_t15_ps, 6),
                "lam_SM_matched": _num(r_t15["lam_SM_matched"], 6),
                "c3_MI": _num(r_t15["c3"], 6),
                "c5_MI": _num(r_t15["c5"], 6),
                "S204_SOS_MX_pass": bool(sos_t15_MX["numerically_verified_with_rational_gram"]),
                "S204_SOS_MX_margin": _num(sos_t15_MX.get("gamma_numerical_margin", 0.0), 6),
                "S204_SOS_mid_pass": bool(sos_t15_mid["numerically_verified_with_rational_gram"]),
                "S204_SOS_mid_lmin": _num(sos_t15_mid.get("lmin_at_0", sos_t15_mid.get("gamma_numerical_margin", 0.0)), 6),
                "S204_SOS_MC_pass": bool(sos_t15_MC["numerically_verified_with_rational_gram"]),
                "S204_SOS_MC_lmin": _num(sos_t15_MC.get("lmin_at_0", sos_t15_MC.get("gamma_numerical_margin", 0.0)), 6),
                "Q7_MC_pass": bool(q7_t15_MC["Q7_exact_rational_pd"]),
                "Q7_MC_min_piv": _num(q7_t15_MC["Q7_min_rational_pivot"], 6),
                "Q7_mid_pass": bool(q7_t15_mid["Q7_exact_rational_pd"]),
                "Q7_mid_min_piv": _num(q7_t15_mid["Q7_min_rational_pivot"], 6),
                "Q7_Msigma_plus_pass": bool(q7_t15_Sp["Q7_exact_rational_pd"]),
                "Q7_Msigma_plus_min_piv": _num(q7_t15_Sp["Q7_min_rational_pivot"], 6),
                "Q6_MI_pass": bool(q6_t15_I["Q6_exact_rational_pd"]),
                "Q6_MI_min_piv": _num(q6_t15_I["Q6_min_rational_pivot"], 6),
            },
            "ray_Sd_0p50_wD_root": {
                "w_D_star": _num(w_t15_sd, 6),
                "lam_SM_matched": _num(r_t15_sd["lam_SM_matched"], 6),
                "c3_MI": _num(r_t15_sd["c3"], 6),
                "c5_MI": _num(r_t15_sd["c5"], 6),
                "S204_SOS_MX_pass": bool(sos_t15_sd_MX["numerically_verified_with_rational_gram"]),
                "S204_SOS_MX_lmin": _num(sos_t15_sd_MX.get("lmin_at_0", 0.0), 6),
                "Q6_MI_pass": bool(q6_t15_sd_I["Q6_exact_rational_pd"]),
                "Q6_MI_min_piv": _num(q6_t15_sd_I["Q6_min_rational_pivot"], 6),
            },
        },
        "part_c_auxiliary_mechanisms": {
            "asymptotic_safety_lambda_188_MX_eq_0": {
                "lam_s_MI": _num(r_as_zero["lam_s"], 6),
                "c3_MI": _num(r_as_zero["c3"], 6),
                "c5_MI": _num(r_as_zero["c5"], 6),
                "lam_SM_matched": None if r_as_zero["lam_s"] <= 1e-6 else _num(r_as_zero["lam_SM_matched"], 6),
                "lam_SM_matched_status": "undefined_unstable_lam_s_le_0" if r_as_zero["lam_s"] <= 1e-6 else "ok",
                "vacuum_unstable_lam_s_lt_0": bool(r_as_zero["lam_s"] < 0.0),
            },
            "positive_SU2R_D_term_scan": {
                "n_grid_points": 35,
                "n_passing_points": pos_dterm_pass,
                "min_c3_MI_across_grid": _num(pos_dterm_min_c3, 6),
                "delta_c3_per_uD2_positive_sign": _num(+0.5 * float(c17_JD2[3]), 6),
            },
            "one_loop_SO10_coset_gauge_box_parametric_estimate": {
                "status": "Order-of-magnitude parametric estimate (no group-theory multiplicity factor computed)",
                "gX": _num(tower.gX, 6),
                "three_gX4_over_64pi2": _num(box_1loop_scale, 5),
                "orders_below_O1_needed": True,
            },
        },
        "nogo_f_certified": True,
    }


def prove_theorem_4_3_nogo_g(tower: core.Paper19ExactTower, alg16: dict, alg205: core.Exact205Algebra,
                             Xi1: float, RZ1: float) -> dict:
    """Exact D_5 Weyl/Casimir + 10D 5-form + 45-generator SO(10) Casimir proof of No-Go Theorem G
    within the tested U(1)_B-averaged Sym^2(126bar_C) + ||H_10^* . W_126bar||^2 operator family."""
    h65 = alg205.hess_eng
    C4 = h65.C4
    n_phis = len(alg205.phis)

    # 0. Exact D_5 = so(10) Weyl dimension & Casimir verification for 126bar and Sym^2(126bar):
    d5_specs = [
        ("126bar",  (0, 0, 0, 0, 2),  126, 25),
        ("54",      (2, 0, 0, 0, 0),   54, 20),
        ("1050bar", (1, 0, 0, 0, 2), 1050, 36),
        ("4125",    (0, 0, 2, 0, 0), 4125, 48),
        ("2772bar", (0, 0, 0, 0, 4), 2772, 60),
    ]
    d5_table = {}
    for nm, hw, exp_dim, exp_c2 in d5_specs:
        dim_w, c2_w, c2_std = _d5_weyl_dim_and_casimir(hw)
        _check(dim_w == exp_dim and c2_w == exp_c2)
        d5_table[nm] = {"dynkin_hw": list(hw), "dim": dim_w, "C2_Tr10_eq_2": c2_w, "C2_std_Tr10_eq_1": c2_std}
    _check(sum(d5_table[k]["dim"] for k in ("54", "1050bar", "4125", "2772bar")) == 126 * 127 // 2)

    # 1. Exact SO(6) ~ SU(4)_C and SO(4) ~ SU(2)_L x SU(2)_R 5-form intertwiners for 126bar_C:
    Sigma6 = [
        (_as4(0, 1) + _as4(2, 3)) / math.sqrt(2.0), 1j * (_as4(0, 1) - _as4(2, 3)) / math.sqrt(2.0),
        (_as4(0, 2) - _as4(1, 3)) / math.sqrt(2.0), 1j * (_as4(0, 2) + _as4(1, 3)) / math.sqrt(2.0),
        (_as4(0, 3) + _as4(1, 2)) / math.sqrt(2.0), 1j * (_as4(0, 3) - _as4(1, 2)) / math.sqrt(2.0),
    ]
    T6_2form = np.zeros((6, 6, 4, 4), dtype=np.complex128)
    for I in range(6):
        for J in range(6):
            if I != J:
                T6_2form[I, J] = 0.5j * (Sigma6[I] @ Sigma6[J].conj().T - Sigma6[J] @ Sigma6[I].conj().T)
    P6_3form = np.zeros((6, 6, 6, 4, 4), dtype=np.complex128)
    for I in range(6):
        for J in range(6):
            for K in range(6):
                if len({I, J, K}) < 3:
                    continue
                S = np.zeros((4, 4), dtype=np.complex128)
                for p in permutations((I, J, K)):
                    S += _levicivita([0 if x == I else (1 if x == J else 2) for x in p]) * (
                        Sigma6[p[0]] @ Sigma6[p[1]].conj().T @ Sigma6[p[2]]
                    )
                P6_3form[I, J, K] = (S / 6.0).conj()

    eps6 = np.zeros((6, 6, 6, 6, 6, 6))
    for p in permutations(range(6)):
        eps6[p] = _levicivita(p)
    star_P6 = np.einsum("IJKLMN,LMNab->IJKab", eps6, P6_3form) / 6.0
    ratio_s6 = np.vdot(P6_3form.ravel(), star_P6.ravel()) / np.vdot(P6_3form.ravel(), P6_3form.ravel())

    taus = [
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    I2 = np.eye(2, dtype=np.complex128)
    eps2 = np.array([[0, 1], [-1, 0]], dtype=np.complex128)
    sig4 = [1j * taus[0], 1j * taus[1], 1j * taus[2], I2]
    Q4_2form = np.zeros((4, 4, 2, 2), dtype=np.complex128)
    for mu in range(4):
        for nu in range(4):
            if mu != nu:
                Q4_2form[mu, nu] = 0.5 * eps2 @ (sig4[mu].conj().T @ sig4[nu] - sig4[nu].conj().T @ sig4[mu])
    eps4 = np.zeros((4, 4, 4, 4))
    for p in permutations(range(4)):
        eps4[p] = _levicivita(p)
    star_Q4 = np.einsum("abcd,cdxy->abxy", eps4, Q4_2form) / 2.0
    ratio_s4 = np.vdot(Q4_2form.ravel(), star_Q4.ravel()) / np.vdot(Q4_2form.ravel(), Q4_2form.ravel())
    s10_eig = ratio_s6 * ratio_s4

    C4_to_66 = np.array([[[np.trace(T6_2form[I, J].conj().T @ C4[A]) for J in range(6)] for I in range(6)] for A in range(15)])
    comb5 = list(combinations(range(10), 5))
    comb5_idx = {c: i for i, c in enumerate(comb5)}
    star10_mat = np.zeros((252, 252))
    for idx_c, c in enumerate(comb5):
        comp = tuple(x for x in range(10) if x not in c)
        star10_mat[comb5_idx[comp], idx_c] = _levicivita(c + comp)
    P126 = 0.5 * (np.eye(252) - s10_eig * star10_mat)

    D_to_252 = np.zeros((252, 60), dtype=np.complex128)
    for idx_c, c in enumerate(comb5):
        c6 = [x for x in c if x < 6]; c4 = [x - 6 for x in c if x >= 6]
        if len(c6) == 3 and len(c4) == 2:
            ker = np.einsum("ij,ab->ijab", P6_3form[c6[0], c6[1], c6[2]].conj(), Q4_2form[c4[0], c4[1]].conj())
            for p in range(60):
                D_to_252[idx_c, p] = np.sum(ker * h65.D_bas[p])
    D_to_252 /= math.sqrt(2.0 * float(np.real(np.vdot(D_to_252[:, 54], D_to_252[:, 54]))))

    S_to_252 = np.zeros((252, 120), dtype=np.complex128)
    F4_A = 0.5 * np.einsum("IJKLMN,AMN->AIJKL", eps6, C4_to_66)
    sig4_Ms = np.array([[0.5 * np.trace(sig4[mu].conj().T @ h65.Ms[m]) for m in range(8)] for mu in range(4)])
    for idx_c, c in enumerate(comb5):
        c6 = [x for x in c if x < 6]; c4 = [x - 6 for x in c if x >= 6]
        if len(c6) == 4 and len(c4) == 1:
            for A in range(15):
                if abs(F4_A[A, c6[0], c6[1], c6[2], c6[3]]) < 1e-14:
                    continue
                for m in range(8):
                    S_to_252[idx_c, A * 8 + m] = F4_A[A, c6[0], c6[1], c6[2], c6[3]] * sig4_Ms[c4[0], m]
    S_to_252 = P126 @ S_to_252
    S_to_252 /= math.sqrt(2.0 * float(np.real(np.vdot(S_to_252[:, 0], S_to_252[:, 0]))))

    P_to_10 = np.zeros((10, 8), dtype=np.complex128)
    P_to_10[6:10, :] = sig4_Ms
    P_to_10 /= math.sqrt(2.0 * float(np.real(np.vdot(P_to_10[:, 0], P_to_10[:, 0]))))

    # 2. Exact 45 Hermitian SO(10) generators on 126bar_C and Sym^2(126bar_C) Casimir eigenvalues:
    U126_raw, sv126, _ = np.linalg.svd(P126)
    _check(int(np.sum(sv126 > 0.5)) == 126)
    B126 = U126_raw[:, :126]
    _check(float(np.max(np.abs(P126 @ B126 - B126))) < 1e-13)

    gens_126 = []
    for a in range(10):
        for b in range(a + 1, 10):
            L = np.zeros((252, 252), dtype=np.float64)
            for idx_c, c in enumerate(comb5):
                if (a in c) and (b not in c):
                    lst = list(c); lst[lst.index(a)] = b; s_lst = tuple(sorted(lst))
                    L[comb5_idx[s_lst], idx_c] += _levicivita([s_lst.index(x) for x in lst])
                elif (b in c) and (a not in c):
                    lst = list(c); lst[lst.index(b)] = a; s_lst = tuple(sorted(lst))
                    L[comb5_idx[s_lst], idx_c] -= _levicivita([s_lst.index(x) for x in lst])
            gens_126.append(1j * (B126.conj().T @ L @ B126))
    _check(len(gens_126) == 45)

    C2_126 = sum(T @ T for T in gens_126)
    c2_126_val = float(np.real(C2_126[0, 0]))
    c2_126_err = float(np.max(np.abs(C2_126 - 25.0 * np.eye(126))))
    _check(c2_126_err < 1e-11)

    def apply_C2(M: np.ndarray) -> np.ndarray:
        out = 2.0 * c2_126_val * M
        for T in gens_126:
            out = out + 2.0 * (T @ M @ T.T)
        return out

    rng_c2 = np.random.default_rng(19099)
    v_rnd = rng_c2.normal(size=126) + 1j * rng_c2.normal(size=126); v_rnd /= np.linalg.norm(v_rnd)
    Ms_kry = [np.outer(v_rnd, v_rnd)]
    for _ in range(4):
        Ms_kry.append(apply_C2(Ms_kry[-1]) / 60.0)
    K_mat = np.array([M.ravel() for M in Ms_kry])
    coeffs, _, _, _ = np.linalg.lstsq(K_mat[:4].T, -K_mat[4], rcond=None)
    res_minpoly = float(np.linalg.norm(K_mat[:4].T @ coeffs + K_mat[4]) / np.linalg.norm(K_mat[4]))
    eigs_sym2 = sorted(60.0 * float(x) for x in np.real(np.roots([1.0, coeffs[3], coeffs[2], coeffs[1], coeffs[0]])))
    _check(res_minpoly < 1e-12)
    for got, exp in zip(eigs_sym2, (20.0, 36.0, 48.0, 60.0)):
        _check(abs(got - exp) < 1e-10)

    V_vand = np.array([[e ** k for e in (20.0, 36.0, 48.0, 60.0)] for k in range(4)])

    # 3. Direct 210x210 verification of literal 1-contraction ||W .1 W||_F^2 = (5/2)||W||_ext^4 - ||(G_4)_45||_F^2 >= 0
    #    plus evaluation of all 4 irreps and ||H_10^* . W_126bar||^2:
    comb4 = list(combinations(range(10), 4))
    comb4_idx = {c: i for i, c in enumerate(comb4)}
    # Map (a, idx_comb4) -> (sign, idx_comb5) when a not in c4:
    w_map_entries = []
    for a in range(10):
        for i4, c4 in enumerate(comb4):
            if a in c4:
                continue
            lst = (a,) + c4
            s_lst = tuple(sorted(lst))
            sgn = _levicivita([s_lst.index(x) for x in lst])
            w_map_entries.append((a, i4, sgn, comb5_idx[s_lst]))

    perm5 = [(p, _levicivita(p)) for p in permutations(range(5))]
    idx_arr5 = np.array(comb5, dtype=np.int32)

    def expand_fast(W252: np.ndarray) -> np.ndarray:
        T = np.zeros((10, 10, 10, 10, 10), dtype=np.complex128)
        for p, sgn in perm5:
            T[idx_arr5[:, p[0]], idx_arr5[:, p[1]], idx_arr5[:, p[2]], idx_arr5[:, p[3]], idx_arr5[:, p[4]]] = sgn * W252
        return T

    V_4irr = np.zeros((n_phis, 4))
    v_HcW = np.zeros(n_phis)
    sym_traceless_max_err = 0.0
    tr_g4_5norm_max_err = 0.0
    id_W1W_max_err = 0.0
    direct_210_W1W_max_err = 0.0
    for n, p205 in enumerate(alg205.phis):
        WS_252 = S_to_252 @ p205[8:128]
        WD_252 = D_to_252 @ p205[128:188]
        WS = B126.conj().T @ WS_252
        WD = B126.conj().T @ WD_252
        for ph in (1.0, 1j):
            v = ph * WS + WD
            M0 = np.outer(v, v)
            M1 = apply_C2(M0); M2 = apply_C2(M1); M3 = apply_C2(M2)
            ips = [float(np.real(np.vdot(M0.ravel(), Mk.ravel()))) for Mk in (M0, M1, M2, M3)]
            V_4irr[n] += 0.5 * np.linalg.solve(V_vand, ips)

        W0_252 = WS_252 + WD_252
        norm_ext_sq = float(np.real(np.vdot(W0_252, W0_252)))  # exterior norm ||W||_ext^2 = sum_{i1<...<i5} |W|^2
        W0 = expand_fast(W0_252)
        G4 = np.einsum("abcde,fbcde->af", W0.conj(), W0) / 24.0
        tr_G4 = float(np.real(np.trace(G4)))  # exact: Tr(G4) = (5!/4!) ||W||_ext^2 = 5 ||W||_ext^2!
        tr_g4_5norm_max_err = max(tr_g4_5norm_max_err, abs(tr_G4 - 5.0 * norm_ext_sq) / max(1.0, tr_G4))
        G4_sym_tl = 0.5 * (G4 + G4.T) - (tr_G4 / 10.0) * np.eye(10)
        G4_asym = 0.5 * (G4 - G4.T)
        sym_traceless_max_err = max(sym_traceless_max_err, float(np.linalg.norm(G4_sym_tl)))
        lhs_W1W = float(np.real(np.sum(G4 * G4)))
        # Exact exterior-norm identity: Tr(G4^T G4) = (1/10)(Tr G4)^2 - ||(G4)_45||_F^2 = (5/2)||W||_ext^4 - ||(G4)_45||_F^2 >= 0
        rhs_W1W = 2.5 * (norm_ext_sq ** 2) - float(np.real(np.vdot(G4_asym.ravel(), G4_asym.ravel())))
        _check(lhs_W1W >= -1e-12)
        id_W1W_max_err = max(id_W1W_max_err, abs(lhs_W1W - rhs_W1W) / max(1.0, tr_G4 ** 2))

        # Direct literal 1-contraction (W .1 W)_{alpha, beta} = sum_a W_{a, alpha} W_{a, beta} on 210 ordered 4-tuples:
        if n < 5:
            W_mat = np.zeros((10, 210), dtype=np.complex128)
            for a, i4, sgn, i5 in w_map_entries:
                W_mat[a, i4] = sgn * W0_252[i5]
            T1_210 = W_mat.T @ W_mat
            norm_direct = float(np.real(np.vdot(T1_210.ravel(), T1_210.ravel())))
            direct_210_W1W_max_err = max(direct_210_W1W_max_err, abs(norm_direct - rhs_W1W) / max(1.0, tr_G4 ** 2))

        H = P_to_10 @ p205[:8]
        HcW = np.einsum("a,abcde->bcde", H.conj(), W0) / math.sqrt(24.0)
        v_HcW[n] = float(np.real(np.vdot(HcW.ravel(), HcW.ravel())))

    nW4 = np.array([(0.5 * float(np.dot(p[8:188], p[8:188]))) ** 2 for p in alg205.phis])
    sum_4irr_err = float(np.max(np.abs(np.sum(V_4irr, axis=1) - nW4)))
    _check(float(np.min(V_4irr)) >= -1e-12)
    _check(sum_4irr_err < 1e-11)
    _check(sym_traceless_max_err < 1e-12 and tr_g4_5norm_max_err < 1e-13)
    _check(id_W1W_max_err < 1e-12 and direct_210_W1W_max_err < 1e-12)

    irrep_names = ["54", "1050bar", "4125", "2772bar"]
    irrep_summary = {}
    c60_4irr = {}
    for k, nm in enumerate(irrep_names):
        vv = V_4irr[:, k]
        cv = alg205.A_pinv @ vv
        err = float(np.max(np.abs(alg205.A_f @ cv - vv)) / max(float(np.max(np.abs(vv))), 1e-30))
        _check(err < 1e-11)
        c60_4irr[nm] = cv
        c17 = (tower.M_60_to_17 @ cv)[:6]
        irrep_summary[nm] = {
            "dynkin_hw": d5_table[nm]["dynkin_hw"],
            "dim": d5_table[nm]["dim"],
            "C2_eigenvalue_Tr10_eq_2": _num(eigs_sym2[k], 6),
            "C2_eigenvalue_std_Tr10_eq_1": _num(0.5 * eigs_sym2[k], 6),
            "alg205_closure_err": _num(err, 4),
            "G3221_proj_c0_to_c5": [_num(x, 6) for x in c17],
            "gives_negative_delta_c3": bool(c17[3] < -1e-6),
        }

    neg_c3_irreps = [nm for nm, d in irrep_summary.items() if d["gives_negative_delta_c3"]]
    _check(neg_c3_irreps == ["4125"])
    c17_4125 = (tower.M_60_to_17 @ c60_4irr["4125"])[:6]
    _check(abs(float(c17_4125[2]) - 2.0 / 3.0) < 1e-9)
    _check(abs(float(c17_4125[3]) + 2.0 / 3.0) < 1e-9)
    sa2 = math.sin(math.radians(tower.ALPHA_DEG)) ** 2
    _check(abs(float(c17_4125[4]) - (10.0 / 9.0) * sa2) < 1e-9)
    _check(abs(float(c17_4125[5]) + (10.0 / 9.0) * sa2) < 1e-9)
    ratio_c5_over_c3_4125 = abs(float(c17_4125[5])) / abs(float(c17_4125[3]))
    _check(abs(ratio_c5_over_c3_4125 - (5.0 / 3.0) * sa2) < 1e-9)

    # Mixing-angle alpha sensitivity check (alpha in {45, 54, 63} deg; alpha=54 deg fixed by Paper XVIII flavor fit):
    idx_phi = list(range(0, 8)); idx_sig1 = list(range(8 + 14 * 8, 8 + 15 * 8))
    idx_del1 = list(range(128 + 54, 128 + 60)); idx_pq = [203, 204]
    alpha_sensitivity = {}
    for a_deg in (45.0, 54.0, 63.0):
        ca_v, sa_v = math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))
        A16_a = np.zeros((len(alg16["pts"]), 60))
        for n_i, p16 in enumerate(alg16["pts"]):
            p205 = np.zeros(205)
            p205[idx_phi] = ca_v * p16[:8]; p205[idx_sig1] = sa_v * p16[:8]
            p205[idx_del1] = p16[8:14]; p205[idx_pq] = p16[14:16]
            A16_a[n_i] = h65.eval_values_65(p205)[alg205.kept_idx]
        M_a = alg16["A_pinv"] @ A16_a
        c17_a = (M_a @ c60_4irr["4125"])[:6]
        rat_a = abs(float(c17_a[5])) / abs(float(c17_a[3]))
        exp_rat = (5.0 / 3.0) * (sa_v ** 2)
        _check(abs(rat_a - exp_rat) < 1e-9)
        alpha_sensitivity[f"alpha_{int(a_deg)}deg"] = {
            "alpha_deg": a_deg,
            "c3": _num(float(c17_a[3]), 6),
            "c5": _num(float(c17_a[5]), 6),
            "abs_c5_over_c3": _num(rat_a, 6),
            "analytic_5_over_3_sin2_alpha": _num(exp_rat, 6),
        }

    c_HcW = alg205.A_pinv @ v_HcW
    err_HcW = float(np.max(np.abs(alg205.A_f @ c_HcW - v_HcW)) / np.max(np.abs(v_HcW)))
    _check(err_HcW < 1e-11)
    c17_HcW = (tower.M_60_to_17 @ c_HcW)[:6]

    c4125_n = c60_4irr["4125"] / abs(float(c17_4125[3]))
    cHcW_n = c_HcW / abs(float(c17_HcW[5]))

    # 4. Fine 1D scan of pure 4125 (l_2 = 0) across [0.5, 2.5], densely covering (1.0, 1.75):
    pure_4125_scan = []
    for lam in (0.5, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.75, 1.90, 2.0, 2.5):
        r = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=lam * c4125_n)
        if r is None:
            pure_4125_scan.append({"lam_4125_norm": lam, "landau_pole_on_MC_MX": True})
        else:
            lsm_ok = r["lam_s"] > 1e-6
            pure_4125_scan.append({
                "lam_4125_norm": lam,
                "landau_pole_on_MC_MX": False,
                "c3_MI": _num(r["c3"], 5),
                "c5_MI": _num(r["c5"], 5),
                "lam_s_MI": _num(r["lam_s"], 5),
                "lam_p_MI": _num(r["lam_p"], 5),
                "lam_SM_matched": _num(r["lam_SM_matched"], 5) if lsm_ok else None,
                "lam_SM_matched_status": "ok" if lsm_ok else "undefined_unstable_lam_s_le_0",
            })
    _check(pure_4125_scan[-1]["landau_pole_on_MC_MX"] is True)
    _check(any((not row["landau_pole_on_MC_MX"]) and row["c3_MI"] < 0.0 and row["lam_s_MI"] < 0.0 for row in pure_4125_scan))
    _check(all(row["landau_pole_on_MC_MX"] or row["c3_MI"] > 0.0 or row["lam_s_MI"] <= 0.0 or row["lam_SM_matched"] < -0.5 for row in pure_4125_scan))

    # 5. Full 2D scan of tested SO(10) family (4125 + ||H^* . W||^2) with unified lam_s > 0.05 cut:
    max_lsm_phys = -1e9
    best_pt = None
    n_non_div = 0
    n_phys_sign = 0
    for l1 in (1.20, 1.30, 1.38, 1.44, 1.50, 1.56, 1.62):
        for l2 in np.linspace(0.30, 2.10, 19):
            r = tower.run_tower(Xi1, RZ1, 0.0, 0.0, 0.0, dc_extra=l1 * c4125_n + float(l2) * cHcW_n)
            if r is None:
                continue
            n_non_div += 1
            if r["c3"] < 0.0 and r["c5"] < 0.0 and r["lam_s"] > 0.05 and r["lam_p"] < 0.0:
                n_phys_sign += 1
                if r["lam_SM_matched"] > max_lsm_phys:
                    max_lsm_phys = r["lam_SM_matched"]
                    best_pt = {
                        "l1_4125_norm": _num(l1, 4),
                        "l2_HcW_norm": _num(float(l2), 4),
                        "c3_MI": _num(r["c3"], 5),
                        "c5_MI": _num(r["c5"], 5),
                        "lam_s_MI": _num(r["lam_s"], 5),
                        "lam_p_MI": _num(r["lam_p"], 5),
                        "lam_SM_matched": _num(r["lam_SM_matched"], 5),
                    }
    _check(n_phys_sign > 0 and max_lsm_phys < -0.35)

    return {
        "scope_note": (
            "Verified on primary anchor U1_PURE6SYM_N7 within the U(1)_B-averaged Sym^2(126bar_C) "
            "projector norms + ||H_10^* . W_126bar||^2 family (matching the U(1)_B-conserving upper "
            "G_422 RGE of Paper XVIII); ||H . W||^2, O_diff_SO10, 126bar x 126 channels, general "
            "multi-operator combinations, and non-U(1)_B UV terms remain outside this tested family."
        ),
        "D5_weyl_dim_and_casimir_table": d5_table,
        "SO10_126bar_C2_value_Tr10_eq_2": _num(c2_126_val, 6),
        "SO10_126bar_C2_err": _num(c2_126_err, 4),
        "Sym2_126bar_minpoly_res": _num(res_minpoly, 4),
        "Sym2_126bar_sum_rule_err": _num(sum_4irr_err, 4),
        "antiselfdual_5form_sym_traceless_max_err": _num(sym_traceless_max_err, 4),
        "tr_G4_eq_5_norm_ext_sq_max_err": _num(tr_g4_5norm_max_err, 4),
        "identity_W1W_eq_5_2_norm_ext4_minus_45_max_err": _num(id_W1W_max_err, 4),
        "direct_210x210_literal_W1W_norm_max_err": _num(direct_210_W1W_max_err, 4),
        "Sym2_126bar_irreps": irrep_summary,
        "unique_negative_c3_irrep": "4125",
        "exact_4125_locked_abs_c5_over_c3_at_alpha54": _num(ratio_c5_over_c3_4125, 6),
        "alpha_mixing_sensitivity": alpha_sensitivity,
        "HcW_alg205_closure_err": _num(err_HcW, 4),
        "HcW_G3221_proj_c0_to_c5": [_num(x, 6) for x in c17_HcW],
        "pure_4125_fine_1D_scan": pure_4125_scan,
        "two_operator_4125_plus_HcW_2D_scan": {
            "n_grid_points": 7 * 19,
            "n_non_divergent": n_non_div,
            "n_physical_sign_c3lt0_c5lt0_lsgt0p05_lplt0": n_phys_sign,
            "max_lam_SM_among_20_physical_sign_points": _num(max_lsm_phys, 6),
            "target_lam_SM_MI": _num(tower.lamI_target, 6),
            "best_physical_sign_point": best_pt,
            "reaches_SM_higgs_mass_among_physical_sign_points": False,
        },
        "nogo_g_certified": True,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("PAPER XIX SCRIPT 3: UV COUPLING OBSTRUCTIONS (NO-GO THEOREMS E, F, G)")
    print("=" * 84)

    alg16 = core.build_general_16_algebra()
    alg205 = core.Exact205Algebra()
    sos205 = core.EquivariantSOSCertifier205(alg205)
    tower = core.Paper19ExactTower(alg16, alg205)
    U1 = core.P18_GRAVITY_ANCHORS["U1_PURE6SYM_N7_k0p30"]
    Xi1, RZ1 = U1["Xi_EXACT"], U1["R_Z_primary_avg_sq"]

    print("[1/3] Proving Theorem 4.1 (No-Go E: Gravitational D_M Cumulants)...")
    res_e = prove_theorem_4_1_nogo_e(tower, alg16, alg205, Xi1, RZ1)
    print(f"      PASS: Delta c3={res_e['direct_UV_delta_c3_exact']}, Delta c5={res_e['direct_UV_delta_c5_exact']}, "
          f"baseline c3={res_e['pure_minimal_spectral_baseline_U1_N7']['c3_MI']:+.4f}, "
          f"c5={res_e['pure_minimal_spectral_baseline_U1_N7']['c5_MI']:+.4f}")

    print("[2/3] Verifying Theorem 4.2 (No-Go F: T_R, 5-point 126bar gap, 196-pt 3D grid, T_15R, Aux)...")
    res_f = prove_theorem_4_2_nogo_f(tower, alg16, alg205, sos205, Xi1, RZ1)
    pa = res_f["part_a_color_singlet_TR_45R"]
    pb = res_f["part_b_traceless_color_adjoint_T15R_210R"]["ray_PS_m0p30_wD_root"]
    g3 = pa["general_3D_uP_uS_uD_wall_extended_grid"]
    print(f"      PASS (T_R): drop={pa['single_to_democratic_drop_factor']:.3f}x, "
          f"uD_max_dem={pa['uD_max_color_democratic_205sc_BFB']:.5f} < u126_need={pa['u126_min_needed_for_c3_MI_lt_0']:.5f} (3/3 anchors + UV c3-gap; IR c5/lam_p/Mh outside wall); "
          f"196-pt 3D grid: {g3['n_passing_23dir_BFB_prefilter']} pre-BFB, {g3['n_physical_sign_c3lt0_c5lt0_lsgt0p05']} phys -> 0/15 pass SOS(MX)/SOS(MC)/Q7/Q6!")
    print(f"      PASS (T_15R): w*={pb['w_D_star']:.5f}, SOS(MX)={pb['S204_SOS_MX_pass']}, "
          f"SOS(MC)={pb['S204_SOS_MC_pass']}, Q6(MI)={pb['Q6_MI_pass']}({pb['Q6_MI_min_piv']:+.4f})")

    print("[3/3] Verifying Theorem 4.3 (No-Go G: D_5 Weyl/Casimir, 210x210 W.1W, fine 1D + 2D scan)...")
    res_g = prove_theorem_4_3_nogo_g(tower, alg16, alg205, Xi1, RZ1)
    g2d = res_g["two_operator_4125_plus_HcW_2D_scan"]
    print(f"      PASS (SO(10)): unique neg-c3 irrep={res_g['unique_negative_c3_irrep']}, "
          f"direct 210x210 err={res_g['direct_210x210_literal_W1W_norm_max_err']:.2e}, "
          f"|c5|/|c3|(54 deg)={res_g['exact_4125_locked_abs_c5_over_c3_at_alpha54']:.5f}, "
          f"max lam_SM(4125+HcW, 20 phys pts)={g2d['max_lam_SM_among_20_physical_sign_points']:+.5f} << {g2d['target_lam_SM_MI']:+.5f}")

    out = {
        "schema_version": "paper19_script3_v3",
        "meta": {
            "script": "verify_uv_coupling_obstructions_nogo_efg.py",
            "paper": "Paper XIX",
            "primary_gravity_anchor": "U1_PURE6SYM_N7_k0p30",
            "Xi_anchor": Xi1,
            "R_Z_anchor": RZ1,
            "self_contained_engine": "p19_exact_205sc_core.py",
            "all_assertions_passed": True,
        },
        "theorem_4_1_nogo_e_gravitational_cumulants": res_e,
        "theorem_4_2_nogo_f_heavy_triplet_and_aux_mechanisms": res_f,
        "theorem_4_3_nogo_g_unbroken_so10_quartic_obstruction": res_g,
    }
    out_path = Path(__file__).resolve().parent / "uv_coupling_obstructions_nogo_efg_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nALL ASSERTIONS PASSED in {time.time() - t0:.1f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
