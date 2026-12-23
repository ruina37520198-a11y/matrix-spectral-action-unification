#!/usr/bin/env python3
"""Paper XIX Script 2:
  Theorem 3.1 -- Exact 128 x 128 Cl(1,13) Spinor Decomposition (eta = diag(-1, +1^13))
                 64_+ = (2_L, 16) + (2_R, 16bar) with Zero Mirror Fermions and Pseudoreal
                 Charge-Conjugation Operator B^* B = -I (which forbids a single-copy
                 Majorana-Weyl condition; unconstrained complex 64_+ encodes two left-handed
                 16 families, while single-family Majorana-Weyl requires Spin(3,11)/Spin(11,3)).
  Theorem 3.2 -- Exact 91 x 91 so(1,13) Killing Signature (78 Compact, 13 Non-Compact),
                 Spinor-Trace Proportionality Tr_{64_+}(Sigma_I Sigma_J) = (2/3) K_IJ, and
                 Three-Way Ghost Classification for the 40 Mixed (4,10) Coset Modes.
  Proposition 3.3 -- M_4(C) Adjoint Bimodule (KO-dim 6, Zero-Order & First-Order over 20 random
                     pairs) Generation of Real H_15(15,1,1)_R as an Exact First-Order Inner
                     Fluctuation (verified via REAL-coefficient lstsq on the full 32x32 Hermitian
                     operator, rank 16 = 1 + 15) vs. 6_F = Lambda^2(C^4) Linear *-Representation
                     Obstruction (dim 6 not in 4 Z).

Self-contained, deterministic (PYTHONHASHSEED=0), zero external repo imports.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import expm


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRIPT_DIR / "spin1_13_clifford_and_palatini_ghost_nogo_results.json"


def _num(x: float, sig: int = 6) -> float:
    if x == 0.0 or not math.isfinite(x):
        return float(x)
    return float(f"{x:.{sig}g}")


def verify_theorems_3_1_and_3_2_spin1_13() -> dict:
    s0 = np.eye(2, dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def kron_list(mats):
        res = np.array([[1.0 + 0j]])
        for m in mats:
            res = np.kron(res, m)
        return res

    # 1. Exact 128 x 128 Euclidean Cl(14) and Lorentzian Cl(1,13) (eta = diag(-1, +1^13)):
    #    G_e[2k]   = s3^{x k} x s1 x s0^{x(6-k)},  G_e[2k+1] = s3^{x k} x s2 x s0^{x(6-k)}
    #    Gamma[0]  = i G_e[0]  (squares to -I_128),  Gamma[1..13] = G_e[1..13] (square to +I_128).
    G_e = []
    for k in range(7):
        G_e.append(kron_list([s3] * k + [s1] + [s0] * (6 - k)))
        G_e.append(kron_list([s3] * k + [s2] + [s0] * (6 - k)))
    eta = np.diag([-1.0] + [1.0] * 13)
    Gamma = [1j * G_e[0]] + G_e[1:]

    max_cl14_err = 0.0
    max_cl113_err = 0.0
    I128 = np.eye(128, dtype=np.complex128)
    for a in range(14):
        for b in range(14):
            max_cl14_err = max(max_cl14_err, float(np.max(np.abs(G_e[a] @ G_e[b] + G_e[b] @ G_e[a] - (2.0 if a == b else 0.0) * I128))))
            max_cl113_err = max(max_cl113_err, float(np.max(np.abs(Gamma[a] @ Gamma[b] + Gamma[b] @ Gamma[a] - 2.0 * eta[a, b] * I128))))
    _check(max_cl14_err < 1e-14 and max_cl113_err < 1e-14)

    # 2. Chirality factorization Gamma_15 = gamma5^(4D) * gamma11^(10D):
    Gamma_15 = kron_list([s3] * 7)
    gamma5_4D = kron_list([s3, s3] + [s0] * 5)
    gamma11_10D = kron_list([s0, s0] + [s3] * 5)
    _check(float(np.max(np.abs(Gamma_15 @ Gamma_15 - I128))) < 1e-14)
    _check(max(float(np.max(np.abs(Gamma_15 @ g + g @ Gamma_15))) for g in Gamma) < 1e-14)
    _check(float(np.max(np.abs(Gamma_15 - gamma5_4D @ gamma11_10D))) < 1e-14)

    idx_64 = np.where(np.real(np.diag(Gamma_15)) > 0.5)[0]
    _check(len(idx_64) == 64)
    g5_64 = np.real(np.diag(gamma5_4D))[idx_64]
    g11_64 = np.real(np.diag(gamma11_10D))[idx_64]
    n_L_16 = int(np.sum((g5_64 > 0.5) & (g11_64 > 0.5)))
    n_R_16bar = int(np.sum((g5_64 < -0.5) & (g11_64 < -0.5)))
    n_L_16bar = int(np.sum((g5_64 > 0.5) & (g11_64 < -0.5)))
    n_R_16 = int(np.sum((g5_64 < -0.5) & (g11_64 > 0.5)))
    _check((n_L_16, n_R_16bar, n_L_16bar, n_R_16) == (32, 32, 0, 0))

    # 3. Exact reality / charge conjugation matrix B on Cl(1,13):
    #    Real Gammas are {2,4,6,8,10,12}; product satisfies B Gamma_A^* B^-1 = -Gamma_A,
    #    and (B K)^2 = B B^* = B^* B = -I_128 (pseudoreal / quaternionic!).
    #    Because (B K)^2 = -I, imposing B psi^* = psi on a single 64_+ forces psi = -psi => psi = 0!
    #    Thus a single unconstrained complex 64_+ has 64 complex components = 32 4D Weyl spinors =
    #    TWO left-handed 16 generations (after conjugating (2_R, 16bar) -> (2_L, 16)), and a
    #    symplectic Majorana-Weyl condition requires an EVEN number of 64_+ copies.
    B_mat = I128.copy()
    for a in (2, 4, 6, 8, 10, 12):
        B_mat = B_mat @ Gamma[a]
    B_inv = np.linalg.inv(B_mat)
    max_B_err = max(float(np.max(np.abs(B_mat @ Gamma[a].conj() @ B_inv + Gamma[a]))) for a in range(14))
    BB_star = B_mat @ B_mat.conj()
    Bstar_B = B_mat.conj() @ B_mat
    bb_sign = float(np.real(Bstar_B[0, 0]))
    _check(max_B_err < 1e-14 and abs(bb_sign + 1.0) < 1e-14)
    _check(float(np.max(np.abs(Bstar_B + I128))) < 1e-14)
    _check(float(np.max(np.abs(BB_star + I128))) < 1e-14)
    g15_conj = float(np.real((B_mat @ Gamma_15.conj() @ B_inv @ Gamma_15)[0, 0]))
    g5_conj = float(np.real((B_mat @ gamma5_4D.conj() @ B_inv @ gamma5_4D)[0, 0]))
    g11_conj = float(np.real((B_mat @ gamma11_10D.conj() @ B_inv @ gamma11_10D)[0, 0]))
    _check(abs(g15_conj - 1.0) < 1e-14 and abs(g5_conj + 1.0) < 1e-14 and abs(g11_conj + 1.0) < 1e-14)

    # 4. Exact 91 generators of so(1,13), exact adjoint Killing form K_IJ = Tr_ad(ad_I ad_J),
    #    and exact spinor-trace proportionality on 64_+:
    pairs = [(a, b) for a in range(14) for b in range(a + 1, 14)]
    _check(len(pairs) == 91)
    T_vec = []
    sector_labels = []
    for (a, b) in pairs:
        M = np.zeros((14, 14), dtype=np.float64)
        M[a, b] = eta[b, b]
        M[b, a] = -eta[a, a]
        _check(float(np.max(np.abs(M.T @ eta + eta @ M))) < 1e-14)
        T_vec.append(M)
        if a < 4 and b < 4:
            sector_labels.append("boost" if a == 0 else "rot")
        elif a >= 4 and b >= 4:
            sector_labels.append("SO10")
        else:
            sector_labels.append("mix_0I" if a == 0 else "mix_iI")

    T_flat = np.array([M.ravel() for M in T_vec], dtype=np.float64)
    T_pinv = np.linalg.pinv(T_flat.T)
    ad_mats = np.zeros((91, 91, 91), dtype=np.float64)
    for i in range(91):
        Ti = T_vec[i]
        for j in range(91):
            comm = Ti @ T_vec[j] - T_vec[j] @ Ti
            ad_mats[i, :, j] = T_pinv @ comm.ravel()
    K_ad = np.einsum("ipq,jqp->ij", ad_mats, ad_mats)
    K_vec = np.array([[12.0 * float(np.trace(T_vec[i] @ T_vec[j])) for j in range(91)] for i in range(91)])
    k_match_err = float(np.max(np.abs(K_ad - K_vec)) / np.max(np.abs(K_vec)))
    _check(k_match_err < 1e-13)

    evals_K = np.linalg.eigvalsh(K_ad)
    n_compact = int(np.sum(evals_K < -1e-9))
    n_noncompact = int(np.sum(evals_K > +1e-9))
    _check((n_compact, n_noncompact) == (78, 13))

    sector_summary = {}
    for sec in ("rot", "boost", "SO10", "mix_0I", "mix_iI"):
        idxs = [i for i, s in enumerate(sector_labels) if s == sec]
        signs = sorted(set(int(np.sign(K_ad[i, i])) for i in idxs))
        sector_summary[sec] = {
            "count": len(idxs),
            "killing_diag": _num(float(K_ad[idxs[0], idxs[0]]), 6),
            "compact": bool(signs == [-1]),
        }
    _check(sector_summary["rot"]["compact"] and not sector_summary["boost"]["compact"])
    _check(sector_summary["SO10"]["compact"] and not sector_summary["mix_0I"]["compact"])
    _check(sector_summary["mix_iI"]["compact"])

    Sigma_64 = []
    for (a, b) in pairs:
        Sab = 0.25 * (Gamma[a] @ Gamma[b] - Gamma[b] @ Gamma[a])
        _check(float(np.max(np.abs(Sab @ Gamma_15 - Gamma_15 @ Sab))) < 1e-14)
        Sigma_64.append(Sab[np.ix_(idx_64, idx_64)])

    # Exhaustive Lie-algebra homomorphism check across ALL 91*90/2 = 4095 unordered generator pairs:
    max_hom_err = 0.0
    n_hom_pairs = 0
    for i in range(91):
        Si = Sigma_64[i]
        for j in range(i + 1, 91):
            lhs = Si @ Sigma_64[j] - Sigma_64[j] @ Si
            nz_k = np.where(np.abs(ad_mats[i, :, j]) > 1e-12)[0]
            if len(nz_k) == 0:
                rhs = np.zeros((64, 64), dtype=np.complex128)
            else:
                rhs = sum(ad_mats[i, int(k), j] * Sigma_64[int(k)] for k in nz_k)
            max_hom_err = max(max_hom_err, float(np.max(np.abs(lhs - rhs))))
            n_hom_pairs += 1
    _check(n_hom_pairs == 91 * 90 // 2 and max_hom_err < 1e-13)

    G_spin = np.array([[float(np.real(np.trace(Sigma_64[i] @ Sigma_64[j]))) for j in range(91)] for i in range(91)])
    nz = np.abs(K_ad) > 1e-9
    ratio_vals = G_spin[nz] / K_ad[nz]
    ratio_exact = float(ratio_vals[0])
    ratio_err = float(np.max(np.abs(G_spin - ratio_exact * K_ad)) / np.max(np.abs(G_spin)))
    _check(abs(ratio_exact - (2.0 / 3.0)) < 1e-13 and ratio_err < 1e-13)

    # Exact SO(10) quadratic Casimir on 16 inside 64_+:
    # With T_{ab} = i Sigma_{ab} (vector norm Tr_10(T^2) = 2), C2 = sum T^2 = -sum Sigma^2 = 45/4 = 11.25.
    # In standard GUT normalization Tr_10(T_std^2) = 1 (T_std = T / sqrt(2)), C2_std(16) = 45/8 = 5.625.
    so10_idxs = [i for i, s in enumerate(sector_labels) if s == "SO10"]
    C2_so10_64 = -sum(Sigma_64[i] @ Sigma_64[i] for i in so10_idxs)
    c2_val = float(np.real(C2_so10_64[0, 0]))
    _check(abs(c2_val - 45.0 / 4.0) < 1e-13 and float(np.max(np.abs(C2_so10_64 - c2_val * np.eye(64)))) < 1e-13)

    return {
        "metric_signature": "diag(-1, +1^13)",
        "dim_spinor": 128, "dim_chiral_64_plus": 64,
        "max_cl14_err": _num(max_cl14_err, 3), "max_cl113_err": _num(max_cl113_err, 3),
        "chiral_64_plus_decomposition": {
            "2L_16": n_L_16, "2R_16bar": n_R_16bar,
            "2L_16bar_mirrors": n_L_16bar, "2R_16_mirrors": n_R_16,
            "zero_mirror_fermions": True,
        },
        "reality_operator_B": {
            "B_Gamma_conj_Binv_eq_minus_Gamma_err": _num(max_B_err, 3),
            "B_conj_B_sign": int(round(bb_sign)),
            "pseudoreal_quaternionic": True,
            "preserves_64_plus": True,
            "exchanges_2L_16_and_2R_16bar": True,
            "forbids_single_copy_majorana_weyl": True,
            "unconstrained_64plus_lh_16_families": 2,
            "unconstrained_64plus_weyl_count": 32,
            "symplectic_majorana_weyl_requires_even_copies": True,
            "single_copy_majorana_weyl_requires": "Spin(3,11) or Spin(11,3) among signatures containing Lorentzian Spin(1,3) x compact Spin(10) (signature (7,7) also admits MW in general; Nesti-Percacci / Krasnov)",
        },
        "so1_13_killing_form": {
            "dim_adjoint": 91,
            "direct_ad_vs_12Tr_vec_rel_err": _num(k_match_err, 3),
            "n_compact_B_lt_0": n_compact,
            "n_noncompact_B_gt_0": n_noncompact,
            "sectors": sector_summary,
            "spinor_homomorphism_pairs_checked": n_hom_pairs,
            "spinor_homomorphism_err": _num(max_hom_err, 3),
            "spinor_trace_over_killing_ratio": _num(ratio_exact, 6),
            "spinor_trace_over_killing_exact_fraction": "2/3",
            "spinor_trace_proportionality_err": _num(ratio_err, 3),
            "SO10_casimir_on_64_plus_Tr10_eq_2_norm": _num(c2_val, 6),
            "SO10_casimir_on_64_plus_standard_Tr10_eq_1_norm": _num(0.5 * c2_val, 6),
        },
        "three_way_coset_ghost_classification": {
            "scope_note": "Classification among the three 4D dynamical realizations considered for Spin(1,13)",
            "propagating_YM_Tr_F14_sq": "EXCLUDED (10 timelike mix_0I ghosts + 3 Lorentz boosts with opposite kinetic sign)",
            "propagating_colored_spin2": "EXCLUDED (Boulanger-Damour-Gualtieri-Henneaux 2001 local two-derivative positive-energy massless spin-2 no-go)",
            "first_order_palatini_plebanski_plus_singlet_WH": (
                "UNIQUE CANDIDATE FREE OF INDEFINITE-KILLING-FORM GHOSTS AMONG THE THREE OPTIONS CONSIDERED "
                "(model-level first-order Palatini/Plebanski assumption: no Tr(F_coset^2) kinetic term; all 46 "
                "Lorentz+coset connections are auxiliary and eliminated via GraviGUT/Plebanski constraints, not D_[mu e_nu]^A=0 alone)"
            ),
        },
    }


def verify_proposition_3_3_h15_bimodule() -> dict:
    """
    (a) Exact algebraic obstruction showing 6_F = Lambda^2(C^4) cannot carry any linear
        *-representation of M_4(C): every finite-dimensional *-representation of the simple
        matrix algebra M_4(C) is a direct sum of copies of C^4, hence has dimension in 4 Z,
        whereas dim_C(6_F) = 6 not in 4 Z (illustrated also by wedge non-additivity).
    (b) Exact KO-dim 6 (epsilon=+1, epsilon'=+1, epsilon''=-1), zero-order, and first-order
        verification (tested across 20 random matrix pairs) of the 32-dim M_4(C) adjoint
        bimodule H_adj = M_4(C)_+ + M_4(C)_- with D_0 = [[0, M_0], [M_0^dag, 0]],
        M_0(X) = Y_0 X + X Y_0^T, Y_0 = diag(1, 1, 1, -3) (explicitly introduced symmetry-
        breaking seed), proving via REAL-coefficient lstsq on the FULL 32x32 Hermitian
        operator that the J-real first-order inner-fluctuation space has exact real rank
        16 = 1 + 15 and contains all 15 real traceless H_15 generators to < 1e-13.
    """
    rng = np.random.default_rng(19333)
    # (a) 6_F = Lambda^2(C^4) exact dimension obstruction (6 not divisible by 4) + nonlinearity witness:
    dim_6F = 6
    _check(dim_6F % 4 != 0)
    u = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    v = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    X_as = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    X_as = 0.5 * (X_as - X_as.T)
    lhs_6 = (u + v) @ X_as @ (u + v).T
    rhs_6 = u @ X_as @ u.T + v @ X_as @ v.T
    nonlin_err_6F = float(np.linalg.norm(lhs_6 - rhs_6))
    _check(nonlin_err_6F > 1.0)

    # (b) 32-dim M_4(C) adjoint bimodule H_adj = C^{16}_+ + C^{16}_-:
    #     pi(a)(X, Y) = (a X, a Y),  J(X, Y) = (Y^dag, X^dag),  gamma = diag(+I_16, -I_16),
    #     D_0 = [[0, M_0], [M_0^dag, 0]] with M_0(X) = Y_0 X + X Y_0^T, Y_0 = diag(1, 1, 1, -3).
    I4 = np.eye(4, dtype=np.complex128)
    I16 = np.eye(16, dtype=np.complex128)
    P_T = np.zeros((16, 16), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            P_T[j * 4 + i, i * 4 + j] = 1.0
    U_J = np.block([[np.zeros((16, 16)), P_T], [P_T, np.zeros((16, 16))]])
    gamma = np.block([[I16, np.zeros((16, 16))], [np.zeros((16, 16)), -I16]])

    # Dirac operator with SEPARATE SU(4)_C-invariant vector-like mass M_adj * I_16 plus seed M_0(X) = Y_0 X + X Y_0^T:
    # Because [M_adj * I_16, a x I_4] = 0 identically, M_adj * I_16 is SU(4)_C-invariant, J-even,
    # and leaves [D_0, pi(a)] and all inner fluctuations unchanged (dimensionless algebraic test value below).
    M_adj_test = 10.0  # dimensionless algebraic test value > 6 so min singular value = M_adj_test - 6 = 4.0 > 0
    Y0 = np.diag([1.0, 1.0, 1.0, -3.0]).astype(np.complex128)
    M_0_seed = np.kron(Y0, I4) + np.kron(I4, Y0.conj())
    M_0 = M_adj_test * I16 + M_0_seed
    D_0_ps = np.block([[np.zeros((16, 16)), M_0], [M_0.conj().T, np.zeros((16, 16))]])
    min_adj_mass_test = float(np.min(np.linalg.svd(M_0, compute_uv=False)))
    _check(abs(min_adj_mass_test - (M_adj_test - 6.0)) < 1e-12)

    def pi_rep(a4):
        blk = np.kron(a4, I4)
        return np.block([[blk, np.zeros((16, 16))], [np.zeros((16, 16)), blk]])

    def opp_rep(b4):
        M = pi_rep(b4.conj().T)
        return U_J @ M.conj() @ U_J.T

    # Verify KO-dim 6 axioms on D_0_ps:
    j2_err = float(np.max(np.abs(U_J @ U_J.conj() - np.eye(32))))
    jgam_err = float(np.max(np.abs(U_J @ gamma.conj() + gamma @ U_J)))
    jd_ps_err = float(np.max(np.abs(U_J @ D_0_ps.conj() - D_0_ps @ U_J)))
    dgam_ps_err = float(np.max(np.abs(D_0_ps @ gamma + gamma @ D_0_ps)))
    dherm_err = float(np.max(np.abs(D_0_ps - D_0_ps.conj().T)))
    _check(max(j2_err, jgam_err, jd_ps_err, dgam_ps_err, dherm_err) < 1e-14)

    # Verify zero-order [pi(a), b^0] = 0 and first-order [[D_0_ps, pi(a)], b^0] = 0 across 20 random pairs:
    n_pairs_test = 20
    zero_ord_max_err = 0.0
    first_ord_max_err = 0.0
    for _ in range(n_pairs_test):
        a_r = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        b_r = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        pa = pi_rep(a_r)
        ob = opp_rep(b_r)
        zero_ord_max_err = max(zero_ord_max_err, float(np.max(np.abs(pa @ ob - ob @ pa))))
        comm_da = D_0_ps @ pa - pa @ D_0_ps
        first_ord_max_err = max(first_ord_max_err, float(np.max(np.abs(comm_da @ ob - ob @ comm_da))))
    _check(zero_ord_max_err < 1e-13 and first_ord_max_err < 1e-13)

    # Build 15 orthonormal Hermitian traceless 4x4 su(4) generators C4:
    C4 = []
    for i in range(4):
        for j in range(i + 1, 4):
            M = np.zeros((4, 4), dtype=np.complex128); M[i, j] = M[j, i] = 1.0 / math.sqrt(2.0); C4.append(M)
            M = np.zeros((4, 4), dtype=np.complex128); M[i, j] = -1j / math.sqrt(2.0); M[j, i] = 1j / math.sqrt(2.0); C4.append(M)
    for d_vec in ([1, -1, 0, 0], [1, 1, -2, 0], [1, 1, 1, -3]):
        v_d = np.array(d_vec, dtype=np.complex128); v_d /= np.linalg.norm(v_d); C4.append(np.diag(v_d))
    _check(len(C4) == 15)

    # Generate 40 random J-real Hermitian first-order inner fluctuations on the FULL 32x32 operator:
    #   A_h = (1/2)(A + A^dag),  F_tot = A_h + J A_h J^-1  (Hermitian & J-even on C^32!)
    def _to_real_vec(M32: np.ndarray) -> np.ndarray:
        return np.concatenate([M32.real.ravel(), M32.imag.ravel()])

    fluct_real_vecs = []
    max_fluct_herm_err = 0.0
    max_fluct_j_err = 0.0
    for _ in range(40):
        a1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        b1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        A_raw = pi_rep(a1) @ (D_0_ps @ pi_rep(b1) - pi_rep(b1) @ D_0_ps)
        A_h = 0.5 * (A_raw + A_raw.conj().T)
        F_tot = A_h + U_J @ A_h.conj() @ U_J.T
        max_fluct_herm_err = max(max_fluct_herm_err, float(np.max(np.abs(F_tot - F_tot.conj().T))))
        max_fluct_j_err = max(max_fluct_j_err, float(np.max(np.abs(U_J @ F_tot.conj() - F_tot @ U_J))))
        fluct_real_vecs.append(_to_real_vec(F_tot))
    _check(max_fluct_herm_err < 1e-13 and max_fluct_j_err < 1e-13)

    F_real_mat = np.array(fluct_real_vecs, dtype=np.float64).T  # (2048, 40) REAL matrix!
    sv_real = np.linalg.svd(F_real_mat, compute_uv=False)
    real_span_rank = int(np.sum(sv_real > 1e-10 * sv_real[0]))
    _check(real_span_rank == 16)  # exact real dim 16 = 1 (singlet) + 15 (real H_15)!

    # Verify via STRICTLY REAL-coefficient lstsq on the FULL 32x32 operator that:
    #   (i) all 15 real traceless H_15 operators lie in the real linear span, AND
    #   (ii) the 1 singlet operator (I_4 x I_4 + I_4 x I_4) also lies in the 16-dim real span.
    max_h15_span_err = 0.0
    for A_idx in range(15):
        M_targ = np.kron(C4[A_idx], I4) + np.kron(I4, C4[A_idx].conj())
        H32_targ = np.block([[np.zeros((16, 16)), M_targ], [M_targ.conj().T, np.zeros((16, 16))]])
        _check(float(np.max(np.abs(H32_targ - H32_targ.conj().T))) < 1e-14)
        _check(float(np.max(np.abs(U_J @ H32_targ.conj() - H32_targ @ U_J))) < 1e-14)
        t_vec = _to_real_vec(H32_targ)
        coeff_real, _, _, _ = np.linalg.lstsq(F_real_mat, t_vec, rcond=None)
        res = float(np.linalg.norm(F_real_mat @ coeff_real - t_vec) / np.linalg.norm(t_vec))
        max_h15_span_err = max(max_h15_span_err, res)
    _check(max_h15_span_err < 1e-13)

    M_sing = 2.0 * np.kron(I4, I4)
    H32_sing = np.block([[np.zeros((16, 16)), M_sing], [M_sing, np.zeros((16, 16))]])
    t_sing = _to_real_vec(H32_sing)
    c_sing, _, _, _ = np.linalg.lstsq(F_real_mat, t_sing, rcond=None)
    sing_span_err = float(np.linalg.norm(F_real_mat @ c_sing - t_sing) / np.linalg.norm(t_sing))
    _check(sing_span_err < 1e-13)

    # Verify gauge transformation u J u J^-1 (X) = u X u^dag (adjoint 1 + 15; central U(1) acts trivially):
    H_rand = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_rand = 0.5 * (H_rand + H_rand.conj().T)
    u4 = expm(0.3j * H_rand)
    U_adj = pi_rep(u4) @ (U_J @ pi_rep(u4).conj() @ U_J.T)
    X_test = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    psi_in = np.concatenate([X_test.ravel(), np.zeros(16)])
    psi_out = U_adj @ psi_in
    adj_action_err = float(np.max(np.abs(psi_out[:16].reshape(4, 4) - u4 @ X_test @ u4.conj().T)))
    _check(adj_action_err < 1e-14)
    # Central U(1) triviality check: u = e^{i theta} I_4 => u X u^dag = X:
    u_cent = np.exp(0.73j) * I4
    U_cent = pi_rep(u_cent) @ (U_J @ pi_rep(u_cent).conj() @ U_J.T)
    cent_trivial_err = float(np.max(np.abs(U_cent - np.eye(32))))
    _check(cent_trivial_err < 1e-14)

    return {
        "6F_no_unital_star_rep_dim_not_in_4Z": True,
        "6F_wedge2_C4_nonlinearity_err": _num(nonlin_err_6F, 5),
        "M4C_adjoint_bimodule_dim": 32,
        "dirac_operator_form": "D_0 = [[0, M_adj I_16 + M_0], [M_adj I_16 + M_0^dag, 0]], M_0(X) = Y_0 X + X Y_0^T",
        "seed_Y0_put_in_by_hand": "diag(1, 1, 1, -3)",
        "test_M_adj_value": M_adj_test,
        "test_min_adjoint_fermion_mass": _num(min_adj_mass_test, 6),
        "KO_dim_6_axioms_max_err": _num(max(j2_err, jgam_err, jd_ps_err, dgam_ps_err, dherm_err), 3),
        "n_random_pairs_tested": n_pairs_test,
        "zero_order_max_err": _num(zero_ord_max_err, 3),
        "first_order_max_err": _num(first_ord_max_err, 3),
        "adjoint_uXu_dag_action_err": _num(adj_action_err, 3),
        "central_U1_trivial_err": _num(cent_trivial_err, 3),
        "full_32x32_real_inner_fluctuation_span_rank": real_span_rank,
        "real_H15_15generators_in_32x32_real_span_max_err": _num(max_h15_span_err, 3),
        "singlet_in_32x32_real_span_err": _num(sing_span_err, 3),
        "H15_emerges_as_exact_inner_fluctuation": True,
        "adjoint_fermion_decoupling_caveat": (
            "Proposition 3.3(b) establishes the algebraic inner-fluctuation origin of real H_15 and is "
            "NOT inserted into the minimal spectral-action trace of Proposition 2.2 or the N_W = 58 rows of Table 1. "
            "Below M_X, setting m_adj_min >= M_X decouples the 16 Weyl SU(4)_C (1 + 15) fermions from the "
            "low-energy running (preserving b_4 = -1). If H_adj IS included inside Tr f_c(D^2/Lambda^2), for a "
            "common SU(4)_C-invariant mass m (or generators commuting with D_0^2; broken-SU(4)_C splittings from "
            "Y_0 involve divided differences), exact mass resummation peaks near Lambda_WH (f_c(v) = 16.71 and "
            "a_2 tail = 76.60% of M_2 at m = Lambda_sp; Tr D_F^4 also generates an O(M_adj) Tr(H_15^3) cubic), "
            "making m ~ 3.2 Lambda_WH = 4.32e17 GeV (above Lambda_sp) a sufficient benchmark for < 2% / < 0.05% "
            "suppression of those tails, while shifting the k -> inf Asymptotic Safety count to N_W = 74 "
            "(Type II remains rescued at N_eff = -10, g* = 0.6732 at B = 46)."
        ),
    }


def main():
    print("=" * 84)
    print("PAPER XIX SCRIPT 2: EXACT Spin(1,13) Cl(1,13) & H_15 ADJOINT BIMODULE AUDIT")
    print("=" * 84)
    res_31_32 = verify_theorems_3_1_and_3_2_spin1_13()
    res_33 = verify_proposition_3_3_h15_bimodule()

    d64 = res_31_32["chiral_64_plus_decomposition"]
    kf = res_31_32["so1_13_killing_form"]
    print(f"[Theorem 3.1] 128x128 Cl(1,13) [eta=diag(-1,+1^13)] err={res_31_32['max_cl113_err']:.2e} | "
          f"64_+ = ({d64['2L_16']} in (2L,16)) + ({d64['2R_16bar']} in (2R,16bar)), mirrors=0 | "
          f"B^*B={res_31_32['reality_operator_B']['B_conj_B_sign']:+d} I (forbids single Majorana-Weyl; 64_+ = 2 LH 16 families)")
    print(f"[Theorem 3.2] 91x91 so(1,13) Killing signature: {kf['n_compact_B_lt_0']} compact vs {kf['n_noncompact_B_gt_0']} non-compact "
          f"(ad vs 12Tr err={kf['direct_ad_vs_12Tr_vec_rel_err']:.2e}) | "
          f"Tr_64+(Sigma_I Sigma_J) = ({kf['spinor_trace_over_killing_exact_fraction']}) K_IJ (err={kf['spinor_trace_proportionality_err']:.2e})")
    print(f"[Prop 3.3]    6_F dim=6 not in 4Z (nonlin={res_33['6F_wedge2_C4_nonlinearity_err']:.2f}) | "
          f"32-dim M_4(C) bimodule KO-6 err={res_33['KO_dim_6_axioms_max_err']:.2e}, "
          f"20-pair 1st-order err={res_33['first_order_max_err']:.2e}, "
          f"32x32 REAL rank={res_33['full_32x32_real_inner_fluctuation_span_rank']}, "
          f"all 15 H_15 real-span err={res_33['real_H15_15generators_in_32x32_real_span_max_err']:.2e}")

    payload = {
        "schema_version": "paper19_script2_v3",
        "script": "verify_spin1_13_clifford_and_palatini_ghost_nogo.py",
        "theorems_3_1_and_3_2_spin1_13": res_31_32,
        "proposition_3_3_h15_bimodule": res_33,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {OUT_JSON} (ALL ASSERTIONS PASSED).")


if __name__ == "__main__":
    main()
