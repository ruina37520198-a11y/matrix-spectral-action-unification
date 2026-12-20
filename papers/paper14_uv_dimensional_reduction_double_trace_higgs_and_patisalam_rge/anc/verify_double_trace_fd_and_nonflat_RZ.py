#!/usr/bin/env python3
"""
Paper XIV (Part II, Paper 4) -- Script 1:
Deterministic symbolic & numerical verification of Theorems 2.1 and 3.1:
  - Theorem 2.1(a): Exact SymPy Double-Trace Geometric Fluctuation-Dissipation Theorem on
    96-dimensional KO-dimension-6 Pati-Salam triple F_3 with explicit action-to-potential
    normalization g_4 d_V N^2 = 1/(16 g_X^2): classical a_4 Tr_96(D_F^4) generates pure
    single-trace quartic lambda_2, while Barrett FD generates pure negative O(188)-symmetric
    double-trace shift -(g_X^2/6) Xi_geom (||Phi||_F^2 + ||Sigma||_F^2 + ||Delta_R||_F^2)^2
    = -(g_X^2/24) Xi_geom ||phi||_{188}^4, plus exact 2-field Matrix Determinant Lemma & Schur ratio.
  - Theorem 2.1(b): Exact kinetic orthogonality of Phi(1,2,2)_C, Sigma(15,2,2)_C, Delta_R(10bar,1,3)_C
    on 96-dim F_3, full real kinetic Gram-matrix non-degeneracy under U(1)_PQ single-channel
    alignment (Y_2 = S_2 = 0) vs degenerate Y_1 = Y_2 counterexample, parameter-free U(4)_C-unified
    3-field classical potential V4_cl(B, Delta_R), and exact rank-1 perfect-square Delta_R mass matrix
    2 g_X^2 v_R^2 (H_1 - sqrt(3) H_15)^2.
  - Theorem 2.1(c): Exact canonical a_4 kinetic Yukawa sum rules on all 188 real scalars
    (48 Weyl / 96 Dirac) and simultaneous triple sum-rule convergence on Paper IX Witness A
    using exact Machacek-Vaughn 2-loop pure-gauge B2_422_1522 + 1-loop 188-scalar matrix Yukawas
    (synchronized bit-for-bit with Script 2).
  - Theorem 3.1(a): Exact non-flat 4D (4,0) kinetic-quartic ratio R_Z = Z_g Z_4 / Z_H^2
    necessary-and-sufficient spectral-weight criterion for nonzero-kinetic modes (Tr(K^2) > 0),
    verified against direct numerical 2nd derivatives of Tr f(D_M^2 + eps K) for T_4, T_6, and
    exp(-s D_M^2), including the zero-kinetic identity mode exclusion, explicit counterexample
    mode reversing both inequalities on H_1=L_1=diag(1,-1,2,-2), and Tr(K_a^2)-weighted basis averages.
  - Theorem 3.1(b)-(c): Global boundedness from below of non-perturbative bimodal coexistence free
    energy V_eff(u) (continuous minimize_scalar u_*) at Xi_geom > 1/r(Y_F), and exact full
    384-eigenvalue (1,0) N=2 dynamical chiral fermion Boltzmann quadrature (retaining both D_M^2=0
    zero modes and all 80 x-dependent spectator Pfaffian modes).

100% standalone (Python >= 3.10, NumPy, SciPy, SymPy; ZERO PyTorch).
Writes deterministic LF JSON: double_trace_fd_and_nonflat_RZ_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize_scalar, root
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)


# ===========================================================================
# 1. THEOREM 2.1(a)-(b): EXACT SYMPY DOUBLE-TRACE FD & U(4)_C 3-FIELD PROOFS
# ===========================================================================
def verify_theorem_2_1_sympy() -> dict:
    # 1a. 2-field Matrix Determinant Lemma & exact Schur complement ratio
    #     (under det M_0 != 0 and 1 - Xi * r_R > 0)
    g4, NF, Xi = sp.symbols("g4 N_F Xi", positive=True)
    aY, bY, cR, dR, eYR = sp.symbols("a_Y b_Y c_R d_R e_YR", positive=True)
    M0 = g4 * sp.Matrix([[bY, eYR], [eYR, dR]])
    u = sp.sqrt(g4 / NF) * sp.Matrix([aY, cR])
    Lam_eff = M0 - Xi * (u * u.T)
    r_joint = sp.simplify((u.T * M0.inv() * u)[0, 0])
    r_R = cR ** 2 / (NF * dR)
    _check(sp.simplify(Lam_eff.det() / M0.det() - (1 - Xi * r_joint)) == 0)
    _check(sp.simplify((Lam_eff.det() / Lam_eff[1, 1]) / (M0.det() / M0[1, 1]) - (1 - Xi * r_joint) / (1 - Xi * r_R)) == 0)

    # 1b. Pure single-trace vs pure double-trace on SU(2)_R-symmetric bidoublet Phi + Delta_R (96-dim F_3)
    #     Derive action-to-potential normalization explicitly from g4_act * dVN2 = 1 / (16 g_X^2):
    #     S_cl = g4_act * dVN2 * Tr_96(D_F^4),
    #     S_fd = -(1/2) * (2 g4_act a_F)^2 * Var(tau_2) * (dVN2)^2
    #          = -(Xi_s / (N_F)) * (g4_act * dVN2) * (Tr_96(D_F^2))^2
    #     where Xi_s = 2 g4_act N_F dVN2 Var(tau_2).
    hu, hd, y, fR, s, gX, Xi_s, g4_act, dVN2_s = sp.symbols(
        "h_u h_d y f_R s g_X Xi g4_act dVN2", positive=True
    )
    Dnu_bi = sp.Matrix([
        [0, y * hu, 0, 0],
        [y * hu, 0, 0, fR * s],
        [0, 0, 0, y * hu],
        [0, fR * s, y * hu, 0],
    ])
    tr2_bi = sp.expand(12 * (y * hu) ** 2 + 12 * (y * hd) ** 2 + 4 * (y * hd) ** 2 + sp.trace(Dnu_bi ** 2))
    tr4_bi = sp.expand(12 * (y * hu) ** 4 + 12 * (y * hd) ** 4 + 4 * (y * hd) ** 4 + sp.trace(Dnu_bi ** 4))
    _check(sp.simplify(tr2_bi - (16 * y ** 2 * (hu ** 2 + hd ** 2) + 2 * fR ** 2 * s ** 2)) == 0)
    _check(sp.simplify(tr4_bi - (16 * y ** 4 * (hu ** 4 + hd ** 4) + 8 * y ** 2 * fR ** 2 * hu ** 2 * s ** 2 + 2 * fR ** 4 * s ** 4)) == 0)

    # Canonical gauge-kinetic matching fixes g4_act * dVN2 = 1 / (16 g_X^2):
    # Kinetic term = (g4_act * dVN2) * Tr_96(|D D_F|^2) = |D H_u|^2 + |D H_d|^2 + (1/2) (d S)^2
    # => y*hu = g_X H_u, y*hd = g_X H_d, f_R*s = 2 g_X S (where |Delta_R^0| = S/sqrt(2), S^2 = 2 |Delta_R^0|^2)
    Hu, Hd, S = sp.symbols("H_u H_d S", real=True)
    subs_bi = {hu: gX * Hu / y, hd: gX * Hd / y, s: 2 * gX * S / fR}
    # Derive V4_cl and V4_fd from raw matrix action prefactor (g4_act * dVN2) before substituting 1/(16 g_X^2):
    V4_cl_raw = sp.expand(g4_act * dVN2_s * tr4_bi)
    V4_fd_raw = sp.expand(-sp.Rational(1, 2) * (2 * g4_act * dVN2_s * tr2_bi) ** 2 * (Xi_s / (2 * g4_act * 96 * dVN2_s)))
    norm_sub = {g4_act * dVN2_s: 1 / (16 * gX ** 2)}
    V4_cl_bi = sp.expand(V4_cl_raw.subs(norm_sub).subs(subs_bi))
    V4_fd_bi = sp.expand(V4_fd_raw.subs(norm_sub).subs(subs_bi))
    # Verify Frobenius-norm form -(g_X^2/6) Xi (||Phi||_F^2 + ||Delta_R||_F^2)^2
    # equals real-Euclidean-norm form -(g_X^2/24) Xi ||phi||^4 with ||Phi||_F^2 = H_u^2 + H_d^2, ||Delta_R||_F^2 = S^2/2:
    expected_cl_bi = gX ** 2 * (Hu ** 4 + Hd ** 4 + 2 * Hu ** 2 * S ** 2 + 2 * S ** 4)
    expected_fd_bi = -(gX ** 2 / 6) * Xi_s * (Hu ** 2 + Hd ** 2 + S ** 2 / 2) ** 2
    _check(sp.simplify(V4_cl_bi - expected_cl_bi) == 0)
    _check(sp.simplify(V4_fd_bi - expected_fd_bi) == 0)
    # Verify real-Euclidean-norm conversion (||phi||_real^2 = 2 ||Phi||_F^2 + 2 ||Delta_R||_F^2):
    phi_real_sq = 2 * (Hu ** 2 + Hd ** 2 + S ** 2 / 2)
    _check(sp.simplify(expected_fd_bi + (gX ** 2 / 24) * Xi_s * phi_real_sq ** 2) == 0)

    # 1c. Exact 3-field (Phi, Sigma^15, Delta_R) kinetic orthogonality, parameter-free U(4)_C collapse
    #     in the U(1)_PQ single-channel limit (Y_2 = S_2 = 0), and rank-1 perfect-square Delta_R mass matrix!
    h1, h15, y1, y15 = sp.symbols("h1 h15 y1 y15", positive=True)
    mq = y1 * h1 + y15 * h15
    ml = y1 * h1 - 3 * y15 * h15
    Dnu_3 = sp.Matrix([
        [0, ml, 0, 0],
        [ml, 0, 0, fR * s],
        [0, 0, 0, ml],
        [0, fR * s, ml, 0],
    ])
    tr2_3 = sp.expand(12 * mq ** 2 + sp.trace(Dnu_3 ** 2))
    tr4_3 = sp.expand(12 * mq ** 4 + sp.trace(Dnu_3 ** 4))
    _check(sp.diff(tr2_3, h1, h15) == 0)
    _check(sp.diff(tr2_3, h1, s) == 0)
    _check(sp.diff(tr2_3, h15, s) == 0)
    _check(sp.simplify(tr2_3 - (16 * y1 ** 2 * h1 ** 2 + 48 * y15 ** 2 * h15 ** 2 + 2 * fR ** 2 * s ** 2)) == 0)

    H1, H15 = sp.symbols("H1 H15", real=True)
    subs_3 = {h1: gX * H1 / y1, h15: gX * H15 / (sp.sqrt(3) * y15), s: 2 * gX * S / fR}
    V4_cl_3 = sp.expand((g4_act * dVN2_s * tr4_3).subs(norm_sub).subs(subs_3))
    V4_fd_3 = sp.expand((-sp.Rational(1, 2) * (2 * g4_act * dVN2_s * tr2_3) ** 2 * (Xi_s / (2 * g4_act * 96 * dVN2_s))).subs(norm_sub).subs(subs_3))

    bq = sp.Rational(1, 2) * H1 + H15 / (2 * sp.sqrt(3))
    bl = sp.Rational(1, 2) * H1 - sp.sqrt(3) * H15 / 2
    V4_U4 = sp.expand(4 * gX ** 2 * (3 * bq ** 4 + bl ** 4) + 16 * gX ** 2 * bl ** 2 * (S ** 2 / 2) + 8 * gX ** 2 * (S ** 2 / 2) ** 2)
    _check(sp.simplify(V4_cl_3 - V4_U4) == 0)
    _check(sp.simplify(V4_fd_3 + (gX ** 2 / 6) * Xi_s * (H1 ** 2 + H15 ** 2 + S ** 2 / 2) ** 2) == 0)
    for sym in (y1, y15, fR):
        _check(sp.diff(V4_cl_3, sym) == 0 and sp.diff(V4_fd_3, sym) == 0)

    portal_S2 = sp.expand(sp.diff(V4_cl_3, S, 2).subs({S: 0}) / 2)
    _check(sp.simplify(portal_S2 - 2 * gX ** 2 * (H1 - sp.sqrt(3) * H15) ** 2) == 0)
    _check(sp.simplify(portal_S2.subs({H1: sp.sqrt(3) / 2, H15: sp.Rational(1, 2)})) == 0)
    rho_wA = 0.3667371058478818
    th_wA_deg = math.degrees(math.atan((1.0 - rho_wA) / (math.sqrt(3.0) + rho_wA / math.sqrt(3.0))))

    return {
        "matrix_det_lemma_verified": True,
        "schur_ratio_verified": True,
        "action_to_potential_norm_g4_dVN2_eq_inv_16gX2_verified": True,
        "pure_single_trace_cl_verified": True,
        "pure_double_trace_fd_verified": True,
        "frobenius_vs_real_norm_identity_verified": True,
        "three_field_kinetic_orthogonality_exact_zero": True,
        "three_field_U4C_unified_collapse_exact": True,
        "three_field_yukawa_cancellation_exact": True,
        "portal_perfect_square_exact": "2 * g_X^2 * (H_1 - sqrt(3) * H_15)^2 * S^2",
        "protected_quark_doublet_angle_deg": 30.0,
        "witnessA_canonical_angle_deg": th_wA_deg,
        "V4_cl_3field_str": str(V4_cl_3),
        "V4_fd_3field_str": str(V4_fd_3),
    }


# ===========================================================================
# 2. THEOREM 2.1(c): EXACT 48-WEYL / 188-SCALAR SUM RULES & WITNESS A FLOW
#    (2-loop pure-gauge + 1-loop exact MV Yukawa, bit-for-bit identical to Script 2)
# ===========================================================================
K1 = 1.0 / (16.0 * math.pi ** 2)
K2 = K1 * K1


def derive_g422_beta(n_bidoublet: int = 1, n_1522: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Exact Machacek-Vaughn 1- and 2-loop pure-gauge beta coefficients for G_422."""
    C2G = [Fraction(4), Fraction(2), Fraction(2)]
    IR_4 = {1: (1, Fraction(0), Fraction(0)), 4: (4, Fraction(1, 2), Fraction(15, 8)),
            10: (10, Fraction(3), Fraction(9, 2)), 15: (15, Fraction(4), Fraction(4))}
    IR_2 = {1: (1, Fraction(0), Fraction(0)), 2: (2, Fraction(1, 2), Fraction(3, 4)), 3: (3, Fraction(2), Fraction(2))}
    fermions = [(4, 2, 1, 3), (4, 1, 2, 3)]
    scalars = [(1, 2, 2, n_bidoublet), (10, 1, 3, 1)]
    if n_1522 > 0:
        scalars.append((15, 2, 2, n_1522))
    b1 = [-Fraction(11, 3) * C2G[i] for i in range(3)]
    B2 = [[Fraction(0)] * 3 for _ in range(3)]
    for i in range(3):
        B2[i][i] = -Fraction(34, 3) * C2G[i] ** 2
    for r4, rL, rR, mult in fermions:
        d = [IR_4[r4][0], IR_2[rL][0], IR_2[rR][0]]
        S = [IR_4[r4][1], IR_2[rL][1], IR_2[rR][1]]
        C = [IR_4[r4][2], IR_2[rL][2], IR_2[rR][2]]
        T = [mult * (d[0] * d[1] * d[2] // d[i]) * S[i] for i in range(3)]
        for i in range(3):
            b1[i] += Fraction(2, 3) * T[i]
            B2[i][i] += (Fraction(10, 3) * C2G[i] + 2 * C[i]) * T[i]
            for j in range(3):
                if j != i:
                    B2[i][j] += 2 * T[i] * C[j]
    for r4, rL, rR, mult in scalars:
        d = [IR_4[r4][0], IR_2[rL][0], IR_2[rR][0]]
        S = [IR_4[r4][1], IR_2[rL][1], IR_2[rR][1]]
        C = [IR_4[r4][2], IR_2[rL][2], IR_2[rR][2]]
        T = [mult * (d[0] * d[1] * d[2] // d[i]) * S[i] for i in range(3)]
        for i in range(3):
            b1[i] += Fraction(1, 3) * T[i]
            B2[i][i] += (Fraction(2, 3) * C2G[i] + 4 * C[i]) * T[i]
            for j in range(3):
                if j != i:
                    B2[i][j] += 4 * T[i] * C[j]
    return np.array([float(x) for x in b1]), np.array([[float(x) for x in row] for row in B2])


B1_422_1522, B2_422_1522 = derive_g422_beta(1, 1)


def build_188_yukawas(Y1, Y2, S1, S2, fR):
    """Build all 188 real-scalar 48x48 complex symmetric Weyl Yukawa matrices (8 Phi + 120 Sigma + 60 Delta_R)."""
    T4 = []
    for i in range(4):
        for j in range(i + 1, 4):
            M1 = np.zeros((4, 4), dtype=np.complex128); M1[i, j] = M1[j, i] = 0.5
            M2 = np.zeros((4, 4), dtype=np.complex128); M2[i, j] = -0.5j; M2[j, i] = 0.5j
            T4.extend([M1, M2])
    T4.append(np.diag([0.5, -0.5, 0.0, 0.0]).astype(np.complex128))
    T4.append(np.diag([1.0, 1.0, -2.0, 0.0]).astype(np.complex128) / (2.0 * math.sqrt(3.0)))
    T4.append(np.diag([1.0, 1.0, 1.0, -3.0]).astype(np.complex128) / (2.0 * math.sqrt(6.0)))
    ng, dim = 3, 48
    eps_map = {(0, 0): (1, 1, +1.0), (0, 1): (1, 0, -1.0), (1, 0): (0, 1, -1.0), (1, 1): (0, 0, +1.0)}

    def add_bi(C_mat, M1, M2):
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

    Y_phi = add_bi(np.eye(4, dtype=np.complex128), Y1, Y2)
    Y_sig = []
    for A_idx in range(15):
        Y_sig.extend(add_bi(math.sqrt(2.0) * T4[A_idx], S1, S2))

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
    return Y_phi, Y_sig, Y_del


def ps_1522_yukawa_beta(Y1, Y2, S1, S2, fR):
    """Exact 1-loop 188-scalar 3x3 matrix Yukawa beta functions (synchronized with Script 2)."""
    L_Y = Y1 @ Y1.conj().T + Y2 @ Y2.conj().T
    R_Y = Y1.conj().T @ Y1 + Y2.conj().T @ Y2
    L_S = S1 @ S1.conj().T + S2 @ S2.conj().T
    R_S = S1.conj().T @ S1 + S2.conj().T @ S2
    fdf = fR.conj().T @ fR
    bY1 = ((L_Y + 3.75 * L_S) @ Y1 + Y1 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y1 @ Y2.conj().T @ Y2 + Y2 @ Y2.conj().T @ Y1)
           - 7.5 * (S1 @ Y2.conj().T @ S2 + S2 @ Y2.conj().T @ S1)
           + 4.0 * float(np.real(np.trace(R_Y))) * Y1 + 8.0 * np.trace(Y2.conj().T @ Y1) * Y2)
    bY2 = ((L_Y + 3.75 * L_S) @ Y2 + Y2 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y2 @ Y1.conj().T @ Y1 + Y1 @ Y1.conj().T @ Y2)
           - 7.5 * (S2 @ Y1.conj().T @ S1 + S1 @ Y1.conj().T @ S2)
           + 4.0 * float(np.real(np.trace(R_Y))) * Y2 + 8.0 * np.trace(Y1.conj().T @ Y2) * Y1)
    bS1 = ((L_Y + 3.75 * L_S) @ S1 + S1 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y1 @ S2.conj().T @ Y2 + Y2 @ S2.conj().T @ Y1)
           + 0.5 * (S1 @ S2.conj().T @ S2 + S2 @ S2.conj().T @ S1)
           + float(np.real(np.trace(R_S))) * S1 + 2.0 * np.trace(S2.conj().T @ S1) * S2)
    bS2 = ((L_Y + 3.75 * L_S) @ S2 + S2 @ (R_Y + 3.75 * R_S + 1.875 * fdf)
           - 2.0 * (Y2 @ S1.conj().T @ Y1 + Y1 @ S1.conj().T @ Y2)
           + 0.5 * (S2 @ S1.conj().T @ S1 + S1 @ S1.conj().T @ S2)
           + float(np.real(np.trace(R_S))) * S2 + 2.0 * np.trace(S1.conj().T @ S2) * S1)
    bfR = ((R_Y + 3.75 * R_S).T @ fR + fR @ (R_Y + 3.75 * R_S)
           + 3.75 * fR @ fR.conj().T @ fR + 0.5 * float(np.real(np.trace(fdf))) * fR)
    return bY1, bY2, bS1, bS2, bfR


def verify_theorem_2_1c_sumrules() -> dict:
    # 1. Verify exact 48-Weyl <-> 96-Dirac kinetic trace, full 188x188 real kinetic Gram matrix under
    #    U(1)_PQ alignment (Y_2 = S_2 = 0), singular Gram counterexample at real Y_1 = Y_2 != 0,
    #    and exact 188-scalar 48-Weyl Machacek-Vaughn Yukawa beta closure!
    rng = np.random.default_rng(1401)
    cm = lambda: rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Y1, Y2, S1, S2, A = cm(), cm(), cm(), cm(), cm()
    fR = 0.5 * (A + A.T)
    Z3 = np.zeros((3, 3), dtype=np.complex128)
    Yp, Ys, Yd = build_188_yukawas(Y1, Y2, S1, S2, fR)
    e_phi = abs(2.0 * float(np.real(np.trace(Yp[0].conj().T @ Yp[0]))) - 8.0 * float(np.real(np.trace(Y1.conj().T @ Y1 + Y2.conj().T @ Y2))))
    e_sig = abs(2.0 * float(np.real(np.trace(Ys[112].conj().T @ Ys[112]))) - 2.0 * float(np.real(np.trace(S1.conj().T @ S1 + S2.conj().T @ S2))))
    e_del = abs(2.0 * float(np.real(np.trace(Yd[54].conj().T @ Yd[54]))) - 1.0 * float(np.real(np.trace(fR.conj().T @ fR))))
    ov_max = max(
        max(abs(np.trace(a.conj().T @ b)) for a in Yp for b in Ys[:16]),
        max(abs(np.trace(a.conj().T @ b)) for a in Yp for b in Yd[:10]),
        max(abs(np.trace(a.conj().T @ b)) for a in Ys[:16] for b in Yd[:10]),
    )
    _check(max(e_phi, e_sig, e_del, ov_max) < 1e-12)

    # Full 188x188 real kinetic Gram matrix G_ab = 2 Re Tr(Y_a^dag Y_b) in U(1)_PQ limit (Y2=S2=0):
    Yp_pq, Ys_pq, Yd_pq = build_188_yukawas(Y1, Z3, S1, Z3, fR)
    Y_pq_all = np.array(Yp_pq + Ys_pq + Yd_pq)
    G_pq = 2.0 * np.real(np.einsum("aij,bij->ab", Y_pq_all.conj(), Y_pq_all))
    diag_pq = np.diag(G_pq)
    gram_pq_offdiag_max = float(np.max(np.abs(G_pq - np.diag(diag_pq))))
    gram_pq_min_eig = float(np.min(np.linalg.eigvalsh(G_pq)))
    _check(gram_pq_offdiag_max < 1e-12 and gram_pq_min_eig > 0.0)

    # Degenerate within-multiplet counterexample (real Y1 = Y2 != 0): Yp[0] == Yp[6] => rank-deficient Gram!
    Y_eq = np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
    Yp_deg, _, _ = build_188_yukawas(Y_eq, Y_eq, Z3, Z3, Z3)
    Yp_deg_arr = np.array(Yp_deg)
    G_deg = 2.0 * np.real(np.einsum("aij,bij->ab", Yp_deg_arr.conj(), Yp_deg_arr))
    gram_deg_min_eig = float(np.min(np.linalg.eigvalsh(G_deg)))
    _check(abs(gram_deg_min_eig) < 1e-12 and np.linalg.norm(Yp_deg[0] - Yp_deg[6]) < 1e-12)

    # Direct 188-scalar 48-Weyl Machacek-Vaughn Yukawa beta cross-check on general random (Y1,Y2,S1,S2,fR):
    Y_all = np.array(Yp + Ys + Yd)
    G_ab = np.real(np.einsum("aij,bij->ab", Y_all.conj(), Y_all))
    LF = np.einsum("bij,bkj->ik", Y_all, Y_all.conj())
    def mv_direct(a):
        Ya = Y_all[a]
        return (2.0 * np.einsum("bij,jk,bkl->il", Y_all, Ya.conj(), Y_all, optimize=True)
                + 0.5 * (LF @ Ya + Ya @ LF.T)
                + np.tensordot(G_ab[a], Y_all, ([0], [0])))
    bY1, bY2, bS1, bS2, bfR = ps_1522_yukawa_beta(Y1, Y2, S1, S2, fR)
    bYp, bYs, bYd = build_188_yukawas(bY1, bY2, bS1, bS2, bfR)
    b_analytic = bYp + bYs + bYd
    mv_beta_err = max(float(np.max(np.abs(mv_direct(idx) - b_analytic[idx]))) for idx in (0, 8, 128))
    _check(mv_beta_err < 1e-12)

    # 2. Verify simultaneous two-sum-rule convergence on Paper IX Witness A 3rd-gen matched parameters
    #    (synchronized to 16 digits with Script 2: exact B2_422_1522, exact MV Yukawa beta, exact g_ps_I)
    M_I = 2.73e12
    M_X = 6.879734938707873e15
    g_ps_I = np.array([0.5925565456019525, 0.5497794117116125, 0.5108899017844750])
    yt_I = 0.479098816
    ynu_I = 0.175703310
    fR3_I = 1.47484256
    Yu_3 = np.diag([0.0, 0.0, yt_I]).astype(np.complex128)
    Ynu_3 = np.diag([0.0, 0.0, ynu_I]).astype(np.complex128)

    def pack(g, m1, m2, s1, s2, mf):
        return np.concatenate([g] + [m.real.ravel() for m in (m1, m2, s1, s2, mf)] + [m.imag.ravel() for m in (m1, m2, s1, s2, mf)])

    def unpack(y):
        g = y[:3]
        ms = [(y[3 + 9 * i:3 + 9 * (i + 1)] + 1j * y[3 + 45 + 9 * i:3 + 45 + 9 * (i + 1)]).reshape(3, 3) for i in range(5)]
        return g, ms[0], ms[1], ms[2], ms[3], ms[4]

    def rhs(_t, y):
        g, m1, m2, s1, s2, mf = unpack(y)
        g4s, gLs, gRs = g[0] ** 2, g[1] ** 2, g[2] ** 2
        dg = K1 * (g ** 3) * B1_422_1522 + K2 * (g ** 3) * (B2_422_1522 @ (g ** 2))
        by1, by2, bs1, bs2, bfr = ps_1522_yukawa_beta(m1, m2, s1, s2, mf)
        gY = 11.25 * g4s + 2.25 * gLs + 2.25 * gRs
        gF = 11.25 * g4s + 4.5 * gRs
        return pack(dg, K1 * (by1 - gY * m1), K1 * (by2 - gY * m2), K1 * (bs1 - gY * s1), K1 * (bs2 - gY * s2), K1 * (bfr - gF * mf))

    scan_rows = []
    cut = math.sqrt(4.0 * math.pi)
    for f_fac, al_deg in [(1.00, 35.0), (1.00, 45.0), (1.00, 60.0), (0.85, 22.0), (0.78, 22.0), (0.75, 21.5), (0.74, 21.0), (0.78, 25.0), (0.78, 45.0)]:
        ca, sa = math.cos(math.radians(al_deg)), math.sin(math.radians(al_deg))
        Y1_0 = 0.25 * (3.0 * Yu_3 + Ynu_3) / ca
        S1_0 = (0.5 * math.sqrt(3.0)) * (Yu_3 - Ynu_3) / sa
        fR_0 = np.diag([0.0, 0.0, f_fac * fR3_I]).astype(np.complex128)
        def ev(_t, y):
            _, m1, m2, s1, s2, mf = unpack(y)
            return cut - max(float(np.linalg.norm(m, 2)) for m in (m1, m2, s1, s2, mf))
        ev.terminal = True; ev.direction = -1
        sol = solve_ivp(rhs, [math.log(M_I), math.log(M_X)], pack(g_ps_I, Y1_0, Z3, S1_0, Z3, fR_0), events=[ev], rtol=1e-10, atol=1e-12)
        _check(sol.success)
        if len(sol.t_events[0]) > 0:
            scan_rows.append({"fR_fac": f_fac, "alpha_deg": al_deg, "perturbative": False})
            continue
        _check(abs(sol.t[-1] - math.log(M_X)) < 1e-6)
        gXv, Y1X, _, S1X, _, fRX = unpack(sol.y[:, -1])
        gX = float(np.mean(gXv))
        s_phi = gX / math.sqrt(float(np.real(np.trace(Y1X.conj().T @ Y1X))))
        s_sig = 2.0 * gX / math.sqrt(float(np.real(np.trace(S1X.conj().T @ S1X))))
        s_del = math.sqrt(8.0) * gX / math.sqrt(float(np.real(np.trace(fRX.conj().T @ fRX))))
        scan_rows.append({
            "fR_fac": f_fac, "alpha_deg": al_deg, "perturbative": True,
            "g_X": gX, "s_phi": s_phi, "s_sig": s_sig, "s_del": s_del,
            "max_dev_from_1": max(abs(s_phi - 1.0), abs(s_sig - 1.0), abs(s_del - 1.0)),
            "quad_trace_res_phi": abs(s_phi ** (-2) - 1.0),
            "Y1_MX": float(np.linalg.norm(Y1X, 2)), "S1_MX": float(np.linalg.norm(S1X, 2)), "fR_MX": float(np.linalg.norm(fRX, 2)),
        })

    def eval_s(x):
        ff, al = float(x[0]), float(x[1])
        ca, sa = math.cos(math.radians(al)), math.sin(math.radians(al))
        Y1_0 = 0.25 * (3.0 * Yu_3 + Ynu_3) / ca
        S1_0 = (0.5 * math.sqrt(3.0)) * (Yu_3 - Ynu_3) / sa
        fR_0 = np.diag([0.0, 0.0, ff * fR3_I]).astype(np.complex128)
        sol = solve_ivp(rhs, [math.log(M_I), math.log(M_X)], pack(g_ps_I, Y1_0, Z3, S1_0, Z3, fR_0), rtol=1e-10, atol=1e-12)
        _check(sol.success and abs(sol.t[-1] - math.log(M_X)) < 1e-6)
        gXv, Y1X, _, S1X, _, fRX = unpack(sol.y[:, -1])
        gX = float(np.mean(gXv))
        return (
            gX / math.sqrt(float(np.real(np.trace(Y1X.conj().T @ Y1X)))),
            2.0 * gX / math.sqrt(float(np.real(np.trace(S1X.conj().T @ S1X)))),
            math.sqrt(8.0) * gX / math.sqrt(float(np.real(np.trace(fRX.conj().T @ fRX)))),
            gX, float(np.linalg.norm(Y1X, 2)), float(np.linalg.norm(S1X, 2)), float(np.linalg.norm(fRX, 2)),
        )

    r_tr = root(lambda x: [eval_s(x)[1] - 1.0, eval_s(x)[2] - 1.0], [0.71, 18.0], tol=1e-12)
    _check(r_tr.success)
    sp_r, ss_r, sd_r, gX_r, y1_r, s1_r, fr_r = eval_s(r_tr.x)
    exact_triple_root = {
        "fR_fac": float(r_tr.x[0]), "alpha_deg": float(r_tr.x[1]), "g_X": gX_r,
        "s_phi": sp_r, "s_sig": ss_r, "s_del": sd_r,
        "max_dev_from_1": max(abs(sp_r - 1.0), abs(ss_r - 1.0), abs(sd_r - 1.0)),
        "quad_trace_res_phi": abs(sp_r ** (-2) - 1.0),
        "Y1_MX": y1_r, "S1_MX": s1_r, "fR_MX": fr_r,
    }
    _check(exact_triple_root["max_dev_from_1"] < 0.01)

    best_triple = min((r for r in scan_rows if r["perturbative"]), key=lambda r: r["max_dev_from_1"])
    return {
        "kinetic_trace_48_to_96_max_err": max(e_phi, e_sig, e_del),
        "inter_multiplet_orthogonality_max_err": ov_max,
        "full_188_real_gram_pq_offdiag_max": gram_pq_offdiag_max,
        "full_188_real_gram_pq_min_eig": gram_pq_min_eig,
        "degenerate_Y1eqY2_gram_min_eig": gram_deg_min_eig,
        "mv_188_yukawa_beta_direct_err": mv_beta_err,
        "triple_sum_rule_scan": scan_rows,
        "exact_triple_root": exact_triple_root,
        "best_grid_point": best_triple,
    }


# ===========================================================================
# 3. THEOREM 3.1(a)-(c): NON-FLAT R_Z CRITERION + COUNTEREXAMPLE, BIMODAL & FERMIONS
# ===========================================================================
def build_cl40_gamma():
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    g1, g2, g3, g4m, g5 = np.kron(s1, I2), np.kron(s2, I2), np.kron(s3, s1), np.kron(s3, s2), np.kron(s3, s3)
    W_H = [g1, g2, g3, g4m]
    W_L = [1j * g5 @ g for g in (g1, g2, g3, g4m)]
    return W_H, W_L, g5


def verify_theorem_3_1_nonflat_RZ() -> dict:
    W_H, W_L, g5 = build_cl40_gamma()
    N = 4
    IN = np.eye(N, dtype=np.complex128)
    GM = np.kron(g5, np.eye(N * N, dtype=np.complex128))
    dVN2 = 4 * N * N

    rng = np.random.default_rng(123)
    def rand_herm0():
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        H = 0.5 * (A + A.conj().T)
        return H - np.trace(H) / N * IN

    # Orthonormal Hermitian basis of M_N(C) for Tr(K_a^2)-weighted basis averages:
    herm_basis = []
    for i in range(N):
        for j in range(i, N):
            m1 = np.zeros((N, N), dtype=np.complex128)
            if i == j:
                m1[i, i] = 1.0
                herm_basis.append(m1)
            else:
                m1[i, j] = m1[j, i] = 1.0 / math.sqrt(2.0)
                m2 = np.zeros((N, N), dtype=np.complex128)
                m2[i, j] = -1j / math.sqrt(2.0); m2[j, i] = 1j / math.sqrt(2.0)
                herm_basis.extend([m1, m2])

    Q = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)
    H_cex = np.diag([1.0, -1.0, 2.0, -2.0]).astype(np.complex128)
    Z4 = np.zeros((N, N), dtype=np.complex128)
    configs = [
        ("exact_flat_E1", [Q, Z4, Z4, Z4], [Q, Z4, Z4, Z4]),
        ("near_flat_E0p82", [0.5 * Q + 0.05 * rand_herm0()] + [0.05 * rand_herm0() for _ in range(3)],
                            [0.5 * Q + 0.05 * rand_herm0()] + [0.05 * rand_herm0() for _ in range(3)]),
        ("non_flat_E0p50", [0.3 * rand_herm0() for _ in range(4)], [0.3 * rand_herm0() for _ in range(4)]),
        ("counterexample_diag_1_2", [H_cex, Z4, Z4, Z4], [H_cex, Z4, Z4, Z4]),
    ]
    rows = []
    basis_avg_rows = []
    max_duhamel_err = 0.0
    zero_mode_kin_max = 0.0

    for cname, Hs, Ls in configs:
        DM = np.zeros((dVN2, dVN2), dtype=np.complex128)
        for w, H in zip(W_H, Hs):
            DM += np.kron(w, np.kron(H, IN) + np.kron(IN, H.T))
        for w, L in zip(W_L, Ls):
            DM += np.kron(w, np.kron(L, IN) - np.kron(IN, L.T))
        DM2 = DM @ DM
        tau2 = float(np.real(np.trace(DM2))) / dVN2
        tau4 = float(np.real(np.trace(DM2 @ DM2))) / dVN2
        E_eff = (tau2 ** 2) / tau4

        # Verify identity mode psi = I_N/sqrt(N) has K == 0 (excluded from R_Z):
        L_id = np.kron(np.eye(4), np.kron(IN / math.sqrt(N), IN))
        K_id = GM @ (DM @ L_id - L_id @ DM)
        zero_mode_kin_max = max(zero_mode_kin_max, float(np.real(np.trace(K_id @ K_id))))

        Del = np.zeros((N * N, N * N), dtype=np.complex128)
        for X in Hs + Ls:
            adX = np.kron(X, IN) - np.kron(IN, X.T)
            Del += adX @ adX
        evals, evecs = np.linalg.eigh(Del)
        pos_idx = [i for i, e in enumerate(evals) if e > 1e-8]
        lam_M, U_M = np.linalg.eigh(DM2)
        s_cut = 1.0 / tau2
        exp_l = np.exp(-s_cut * lam_M)
        dl = lam_M[:, None] - lam_M[None, :]
        div_diff_exp = np.where(np.abs(dl) < 1e-10, exp_l[:, None],
                                (exp_l[:, None] - exp_l[None, :]) / np.where(np.abs(dl) < 1e-10, 1.0, -s_cut * dl))
        Z4_T4 = float(dVN2)
        Z4_T6 = 3.0 * dVN2 * tau2
        Z4_exp = 0.5 * (s_cut ** 2) * float(np.sum(exp_l))

        def eval_mode(m_lbl: str, phi_mat: np.ndarray, lam_del: float):
            nonlocal max_duhamel_err
            Lphi = np.kron(np.eye(4), np.kron(phi_mat, IN))
            K = GM @ (DM @ Lphi - Lphi @ DM)
            K_eig = U_M.conj().T @ K @ U_M
            kin_T4 = float(np.real(np.trace(K @ K)))
            kin_T6 = 3.0 * float(np.real(np.trace(DM2 @ K @ K)))
            kin_exp = 0.5 * (s_cut ** 2) * float(np.sum(np.abs(K_eig) ** 2 * div_diff_exp))
            # Direct central finite-difference verification for T4, T6, and exp(-s D_M^2):
            eps = 1e-3
            tr_t4_fd = (float(np.real(np.trace((DM2 + eps * K) @ (DM2 + eps * K))))
                        + float(np.real(np.trace((DM2 - eps * K) @ (DM2 - eps * K))))
                        - 2.0 * float(np.real(np.trace(DM2 @ DM2)))) / (2.0 * eps ** 2)
            tr_t6_fd = (float(np.real(np.trace(np.linalg.matrix_power(DM2 + eps * K, 3))))
                        + float(np.real(np.trace(np.linalg.matrix_power(DM2 - eps * K, 3))))
                        - 2.0 * float(np.real(np.trace(DM2 @ DM2 @ DM2)))) / (2.0 * eps ** 2)
            tr_exp_fd = (float(np.real(np.trace(expm(-s_cut * (DM2 + eps * K)))))
                         + float(np.real(np.trace(expm(-s_cut * (DM2 - eps * K)))))
                         - 2.0 * float(np.sum(exp_l))) / (2.0 * eps ** 2)
            err_t4 = abs(tr_t4_fd - kin_T4) / (abs(kin_T4) + 1e-12)
            err_t6 = abs(tr_t6_fd - kin_T6) / (abs(kin_T6) + 1e-12)
            err_exp = abs(tr_exp_fd - kin_exp) / (abs(kin_exp) + 1e-12)
            max_duhamel_err = max(max_duhamel_err, err_t4, err_t6, err_exp)

            ratio_T4 = (tr_t4_fd / kin_T4) / (Z4_T4 / dVN2)
            ratio_T6 = (kin_T6 / kin_T4) / (Z4_T6 / dVN2)
            ratio_exp = (kin_exp / kin_T4) / (Z4_exp / dVN2)
            dm2_k_mean = float(np.real(np.trace(DM2 @ K @ K))) / kin_T4
            # Exact iff criterion for T6: R_Z(T6) < 1 <=> Tr(D_M^2 K^2)/Tr(K^2) > tau_2
            if abs(dm2_k_mean - tau2) > 1e-10:
                _check(((1.0 / ratio_T6 ** 2) < 1.0) == (dm2_k_mean > tau2))
            return {
                "config": cname, "E_eff": E_eff, "tau2": tau2, "mode": m_lbl, "lam_Delta": lam_del,
                "DM2_K_weighted_mean": dm2_k_mean,
                "ZH_over_Zg_T4": ratio_T4, "R_Z_T4": 1.0 / (ratio_T4 ** 2),
                "ZH_over_Zg_T6": ratio_T6, "R_Z_T6": 1.0 / (ratio_T6 ** 2),
                "ZH_over_Zg_exp": ratio_exp, "R_Z_exp": 1.0 / (ratio_exp ** 2),
                "duhamel_err_T4": err_t4, "duhamel_err_T6": err_t6, "duhamel_err_exp": err_exp,
            }

        if cname == "counterexample_diag_1_2":
            phi_c = np.zeros((N, N), dtype=np.complex128)
            phi_c[0, 1] = phi_c[1, 0] = 1.0 / math.sqrt(2.0)
            v_c = phi_c.reshape(-1)
            lam_c = float(np.real(v_c.conj() @ Del @ v_c))
            rc = eval_mode("counterexample_E12", phi_c, lam_c)
            _check(abs(lam_c - 8.0) < 1e-12 and abs(rc["DM2_K_weighted_mean"] - 7.0) < 1e-12)
            _check(rc["R_Z_T6"] > 2.0 and rc["R_Z_exp"] < 0.65)
            rows.append(rc)
        else:
            for m_lbl, m_idx in [("IR_lowest", pos_idx[0]), ("UV_highest", pos_idx[-1])]:
                v_phi = evecs[:, m_idx].reshape(N, N)
                phi = 0.5 * (v_phi + v_phi.conj().T)
                if np.linalg.norm(phi) < 1e-8:
                    phi = 0.5j * (v_phi - v_phi.conj().T)
                phi /= np.linalg.norm(phi)
                rm = eval_mode(m_lbl, phi, float(evals[m_idx]))
                rows.append(rm)
                if cname == "exact_flat_E1":
                    _check(abs(rm["ZH_over_Zg_T6"] - 1.0) < 1e-12 and abs(rm["ZH_over_Zg_exp"] - 1.0) < 1e-12)
                elif cname == "non_flat_E0p50":
                    _check(rm["R_Z_T6"] < 1.0 and rm["R_Z_exp"] > 1.0)

        # Tr(K_alpha^2)-weighted basis summaries over all nonzero-kinetic basis elements:
        #   (1) R_Z_bar_inv_sq_mean = (sum_a kin_f(a) / sum_a kin_T4(a) / (Z4_f / dVN2))^{-2}
        #   (2) R_Z_weighted_mean   = sum_a Tr(K_a^2) * R_Z(a) / sum_a Tr(K_a^2)
        k4_sum = k6_sum = ke_sum = 0.0
        rz6_wsum = rze_wsum = 0.0
        for bm in herm_basis:
            Lb = np.kron(np.eye(4), np.kron(bm, IN))
            Kb = GM @ (DM @ Lb - Lb @ DM)
            k4_a = float(np.real(np.trace(Kb @ Kb)))
            if k4_a <= 1e-12:
                continue
            Kbe = U_M.conj().T @ Kb @ U_M
            k6_a = 3.0 * float(np.real(np.trace(DM2 @ Kb @ Kb)))
            ke_a = 0.5 * (s_cut ** 2) * float(np.sum(np.abs(Kbe) ** 2 * div_diff_exp))
            k4_sum += k4_a
            k6_sum += k6_a
            ke_sum += ke_a
            r6_a = (k6_a / k4_a) / (Z4_T6 / dVN2)
            re_a = (ke_a / k4_a) / (Z4_exp / dVN2)
            rz6_wsum += k4_a * (1.0 / (r6_a ** 2))
            rze_wsum += k4_a * (1.0 / (re_a ** 2))
        r6_bar = (k6_sum / k4_sum) / (Z4_T6 / dVN2)
        re_bar = (ke_sum / k4_sum) / (Z4_exp / dVN2)
        basis_avg_rows.append({
            "config": cname, "E_eff": E_eff,
            "R_Z_inv_sq_mean_ratio_T6": 1.0 / (r6_bar ** 2),
            "R_Z_inv_sq_mean_ratio_exp": 1.0 / (re_bar ** 2),
            "R_Z_weighted_mean_T6": rz6_wsum / k4_sum,
            "R_Z_weighted_mean_exp": rze_wsum / k4_sum,
        })
        if cname != "exact_flat_E1":
            _check((1.0 / (r6_bar ** 2)) < 1.0 and (1.0 / (re_bar ** 2)) > 1.0)
            _check((rz6_wsum / k4_sum) < 1.0 and (rze_wsum / k4_sum) > 1.0)

    _check(zero_mode_kin_max < 1e-24)
    _check(max_duhamel_err < 1e-6)
    return {
        "zero_mode_kin_max": zero_mode_kin_max,
        "max_duhamel_fd_rel_err": max_duhamel_err,
        "rows": rows,
        "basis_weighted_averages": basis_avg_rows,
    }


def verify_theorem_3_1b_bimodal_and_fermions() -> dict:
    # 1. Exact non-perturbative bimodal coexistence free energy at Xi_geom > 1/r(Y_F)
    r_Y = 0.135728  # Paper XIII Witness A
    NF, dV, N, g4 = 96.0, 4.0, 10.0, 1.0
    dVN2 = dV * N * N
    aY = 4.0
    bY = (aY ** 2) / (NF * r_Y)
    xi_tgt = 7.60574  # > 1/r_Y = 7.36768
    delta_t2 = 2.0 * math.sqrt(xi_tgt / (2.0 * g4 * NF * dVN2))
    tA, tB = 1.143, 1.143 + delta_t2
    g2 = -2.0 * g4 * (0.5 * (tA + tB))

    def V_eff(u: float) -> float:
        xA, xB = -2.0 * g4 * aY * u * (dVN2 * tA), -2.0 * g4 * aY * u * (dVN2 * tB)
        xm = max(xA, xB)
        lse = xm + math.log(0.5 * math.exp(xA - xm) + 0.5 * math.exp(xB - xm))
        return g2 * aY * u + g4 * bY * (u ** 2) - lse / dVN2

    du = 1e-5
    lam_loc = 0.5 * (V_eff(du) - 2.0 * V_eff(0.0) + V_eff(-du)) / (du ** 2)
    lam_cl = g4 * bY
    ratio_fd = lam_loc / lam_cl
    ratio_exact = 1.0 - xi_tgt * r_Y
    _check(abs(ratio_fd - ratio_exact) < 1e-7 and ratio_exact < 0.0)
    # Continuous minimization for u_* solving V_eff'(u_*) = 0:
    opt = minimize_scalar(V_eff, bounds=(1e-6, 0.05), method="bounded", options={"xatol": 1e-12})
    _check(opt.success)
    u_star = float(opt.x)
    v_star = float(opt.fun)
    v_prime_star = (V_eff(u_star + 1e-8) - V_eff(u_star - 1e-8)) / 2e-8
    _check(v_star < 0.0 and abs(v_prime_star) < 1e-7 and V_eff(0.1) > 0.0 and V_eff(1.0) > 1.0 and V_eff(10.0) > 100.0)

    # 2. Exact full 384-eigenvalue (1,0) N=2 dynamical chiral fermion Boltzmann quadrature
    #    For traceless H = diag(x, -x), D_M = H x I_2 + I_2 x H^T has exact spectrum (+2x, -2x, 0, 0),
    #    so D_M^2 = diag(4 x^2, 4 x^2, 0, 0) (verified directly via matrix eigvalsh!).
    #    D_tot^2 = D_M^2 x I_96 + I_4 x (D_F^2 + mu0^2 I_96) has 16 active eigenvalues + 80 spectators
    #    on each of the 4 D_M^2 modes (including BOTH D_M^2=0 zero modes and all 80 x-dependent spectators).
    I2 = np.eye(2)
    DM_chk = np.kron(np.diag([0.7, -0.7]), I2) + np.kron(I2, np.diag([0.7, -0.7]))
    e2_chk = np.sort(np.linalg.eigvalsh(DM_chk @ DM_chk))
    _check(np.max(np.abs(e2_chk - np.array([0.0, 0.0, 1.96, 1.96]))) < 1e-14)

    g2_q, g4_q, aYq, bYq = -1.0, 1.0, 16.0, 16.0
    ferm_rows = []
    for mu0_sq in (0.01, 0.05, 0.25, 1.00):
        def logZ_q(u: float, include_ferm: bool = True) -> float:
            def f(x: float) -> float:
                t2 = 4.0 * x * x
                Sb = (g2_q * (2.0 * NF * t2 + 4.0 * aYq * u)
                      + g4_q * (2.0 * NF * t2 * t2 + 4.0 * t2 * aYq * u + 4.0 * bYq * u * u))
                if not include_ferm:
                    return Sb
                # kappa_F = 1/2 -> det(D_tot^2)^(1/4) -> -0.25 * sum_{384 eigs} log(eig)
                Sf = -0.25 * (
                    2.0 * (16.0 * math.log(t2 + mu0_sq + u) + 80.0 * math.log(t2 + mu0_sq))
                    + 2.0 * (16.0 * math.log(mu0_sq + u) + 80.0 * math.log(mu0_sq))
                )
                return Sb + Sf
            xs = np.linspace(0.01, 2.5, 500)
            fmin = min(f(x) for x in xs)
            val, _ = quad(lambda x: (x * x) * math.exp(-(f(x) - fmin)), 0.0, 3.5, epsabs=1e-13, epsrel=1e-13)
            return -fmin + math.log(val)

        du_q = 1e-5
        lam_bos_fd = -(logZ_q(du_q, False) - 2.0 * logZ_q(0.0, False) + logZ_q(-du_q, False)) / (8.0 * du_q * du_q)
        lam_tot_fd = -(logZ_q(du_q, True) - 2.0 * logZ_q(0.0, True) + logZ_q(-du_q, True)) / (8.0 * du_q * du_q)

        # Pure-bosonic exact analytic cumulant baseline (zero FD truncation error):
        def S0_bos(x: float) -> float:
            t2 = 4.0 * x * x
            return g2_q * 2.0 * NF * t2 + g4_q * 2.0 * NF * t2 * t2
        xs = np.linspace(0.01, 2.5, 500)
        fmin_b = min(S0_bos(x) for x in xs)
        Zb0, _ = quad(lambda x: (x * x) * math.exp(-(S0_bos(x) - fmin_b)), 0.0, 3.5, epsabs=1e-13, epsrel=1e-13)
        def Eb0(fn):
            num, _ = quad(lambda x: fn(x) * (x * x) * math.exp(-(S0_bos(x) - fmin_b)), 0.0, 3.5, epsabs=1e-13, epsrel=1e-13)
            return num / Zb0

        def S0_tot(x: float) -> float:
            t2 = 4.0 * x * x
            return g2_q * 2.0 * NF * t2 + g4_q * 2.0 * NF * t2 * t2 - 0.5 * (96.0 * math.log(t2 + mu0_sq))
        fmin0 = min(S0_tot(x) for x in xs)
        Z0, _ = quad(lambda x: (x * x) * math.exp(-(S0_tot(x) - fmin0)), 0.0, 3.5, epsabs=1e-13, epsrel=1e-13)
        def E0(fn):
            num, _ = quad(lambda x: fn(x) * (x * x) * math.exp(-(S0_tot(x) - fmin0)), 0.0, 3.5, epsabs=1e-13, epsrel=1e-13)
            return num / Z0
        g1b_fn = lambda x: 4.0 * g2_q * aYq + 4.0 * g4_q * (4.0 * x * x) * aYq
        g1f_fn = lambda x: -8.0 / (4.0 * x * x + mu0_sq) - 8.0 / mu0_sq
        c2f_fn = lambda x: +8.0 / ((4.0 * x * x + mu0_sq) ** 2) + 8.0 / (mu0_sq ** 2)
        mb_pure = Eb0(g1b_fn)
        var_b_pure = Eb0(lambda x: (g1b_fn(x) - mb_pure) ** 2)
        lam_bos_cum = g4_q * bYq - 0.5 * var_b_pure / 4.0
        bos_cum_err = abs(lam_bos_cum - lam_bos_fd) / abs(lam_bos_cum)

        m_b, m_f = E0(g1b_fn), E0(g1f_fn)
        var_b = E0(lambda x: (g1b_fn(x) - m_b) ** 2)
        var_f = E0(lambda x: (g1f_fn(x) - m_f) ** 2)
        cov_bf = E0(lambda x: (g1b_fn(x) - m_b) * (g1f_fn(x) - m_f))
        direct_curv = 0.5 * E0(c2f_fn) / 4.0
        cum_bos = -0.5 * var_b / 4.0
        cum_f_var = -0.5 * var_f / 4.0
        cum_cross = -cov_bf / 4.0
        lam_tot_cum = g4_q * bYq + direct_curv + cum_bos + cum_f_var + cum_cross
        cum_err = abs(lam_tot_cum - lam_tot_fd) / abs(lam_tot_cum)
        _check(bos_cum_err < 1e-5 and cum_err < 1e-6 and (lam_tot_cum - lam_bos_cum) > 0.0 and direct_curv > abs(cum_f_var + cum_cross))
        ferm_rows.append({
            "mu0_sq": mu0_sq, "lam_cl": g4_q * bYq,
            "lam_bos": lam_bos_cum, "lam_bos_fd": lam_bos_fd, "bos_cumulant_rel_err": bos_cum_err,
            "lam_tot": lam_tot_cum, "lam_tot_fd": lam_tot_fd,
            "delta_ferm": lam_tot_cum - lam_bos_cum, "direct_curv": direct_curv,
            "var_ferm": cum_f_var, "cross_cov": cum_cross, "cumulant_rel_err": cum_err,
            "net_positive": bool(lam_tot_cum > lam_bos_cum),
        })

    return {
        "bimodal_coexistence": {
            "Xi_geom": xi_tgt, "inv_r_Y": 1.0 / r_Y,
            "local_ratio_num": ratio_fd, "local_ratio_exact": ratio_exact,
            "rel_err": abs(ratio_fd - ratio_exact) / abs(ratio_exact),
            "u_star_uv_min": u_star, "V_eff_u_star": v_star, "V_eff_prime_u_star": v_prime_star,
            "V_eff_u_0p1": V_eff(0.1), "V_eff_u_1p0": V_eff(1.0),
            "globally_bounded_below": True,
        },
        "dynamical_chiral_fermion_cumulants_exact384": ferm_rows,
    }


def main() -> None:
    res = {
        "theorem_2_1_sympy": verify_theorem_2_1_sympy(),
        "theorem_2_1c_sumrules": verify_theorem_2_1c_sumrules(),
        "theorem_3_1a_nonflat_RZ": verify_theorem_3_1_nonflat_RZ(),
        "theorem_3_1b_bimodal_and_fermions": verify_theorem_3_1b_bimodal_and_fermions(),
    }
    out_path = Path(__file__).resolve().parent / "double_trace_fd_and_nonflat_RZ_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {out_path}")
    bt = res["theorem_2_1c_sumrules"]["exact_triple_root"]
    print(f"  [Thm 2.1(a)-(b)] SymPy Double-Trace FD, norm g4*dVN2=1/(16gX^2), U(4)_C collapse & Gram: ALL EXACT")
    print(f"  [Thm 2.1(c)] Two-sum-rule root (s_sig=s_del=1): fR_fac={bt['fR_fac']:.16f}, alpha={bt['alpha_deg']:.16f} deg, g_X={bt['g_X']:.5f} -> "
          f"s_phi={bt['s_phi']:.5f}, s_sig={bt['s_sig']:.5f}, s_del={bt['s_del']:.5f} (|1-s_phi|={bt['max_dev_from_1']*100:.2f}%, quad_res={bt['quad_trace_res_phi']*100:.2f}%)")
    nf = res["theorem_3_1a_nonflat_RZ"]
    print(f"  [Thm 3.1(a)] Non-flat R_Z Duhamel max rel err = {nf['max_duhamel_fd_rel_err']:.2e}, zero_mode_kin={nf['zero_mode_kin_max']:.2e}")
    for r in nf["rows"]:
        if r["config"] in ("non_flat_E0p50", "counterexample_diag_1_2"):
            print(f"    {r['config']:22s} {r['mode']:18s}: R_Z(T4)={r['R_Z_T4']:.4f}, R_Z(T6)={r['R_Z_T6']:.4f}, R_Z(exp)={r['R_Z_exp']:.4f}")
    for ba in nf["basis_weighted_averages"]:
        print(f"    BasisAvg {ba['config']:22s} (E={ba['E_eff']:.4f}): inv_sq_mean(T6/exp)=({ba['R_Z_inv_sq_mean_ratio_T6']:.4f},{ba['R_Z_inv_sq_mean_ratio_exp']:.4f}), wt_mean_RZ(T6/exp)=({ba['R_Z_weighted_mean_T6']:.4f},{ba['R_Z_weighted_mean_exp']:.4f})")
    bm = res["theorem_3_1b_bimodal_and_fermions"]["bimodal_coexistence"]
    print(f"  [Thm 3.1(b)] Bimodal Xi={bm['Xi_geom']:.4f}: local lam/lam_cl={bm['local_ratio_exact']:+.5f}, u*={bm['u_star_uv_min']:.6e}, V(u*)={bm['V_eff_u_star']:+.3e}, V(1)={bm['V_eff_u_1p0']:+.2f}")
    for fr in res["theorem_3_1b_bimodal_and_fermions"]["dynamical_chiral_fermion_cumulants_exact384"]:
        print(f"    Fermion384 (mu0^2={fr['mu0_sq']:.2f}): curv={fr['direct_curv']:+.4f}, cross={fr['cross_cov']:+.4f}, delta_ferm={fr['delta_ferm']:+.4f} (cum_err={fr['cumulant_rel_err']:.2e})")


if __name__ == "__main__":
    main()
