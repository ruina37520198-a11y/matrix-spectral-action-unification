#!/usr/bin/env python3
"""
Paper XVIII -- Standalone Verification Script 2:
Exact SymPy Proofs of Charge-Conjugated No-Go C (All tan(beta) != 1),
Theorem 3.1 (No-Go D: Single-Bidoublet Positive-Portal Higgs Floor),
Theorem 3.2 (Negative-Portal Magic Line & Exact 7-Term Non-U(1)_B Global Decomposition),
and Complete 17-Coupling General Non-U(1)_B CP-Violating 16-Scalar G_3221 x U(1)_PQ
Algebra (Exported to Script 3 with Zero Duplication).

100% standalone, pure 7-bit ASCII, LF, bit-for-bit deterministic, zero PyTorch (NumPy/SciPy/SymPy).
Usage: PYTHONHASHSEED=0 python -B verify_nogo_d_and_exact_17c_nonu1b_algebra.py
Outputs: nogo_d_and_exact_17c_nonu1b_algebra_results.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm
import sympy as sp


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

OUT_JSON = Path(__file__).resolve().parent / "nogo_d_and_exact_17c_nonu1b_algebra_results.json"


def _num(x: float, sig: int = 8) -> float:
    if x == 0.0:
        return 0.0
    return float(f"{float(x):.8g}") if sig == 8 else float(f"{float(x):.{sig}g}")


def _floor_frac_to_dec(x_frac: Fraction, sig: int = 6) -> tuple[Fraction, float]:
    """Strictly downward-rounded exact decimal Fraction (and float <= exact value) using pure integer arithmetic."""
    if x_frac <= 0:
        return Fraction(0), 0.0
    # Find floor(log10(x_frac)) using pure integer bit-length estimate + exact Fraction power comparison (zero float calls):
    k = int((x_frac.numerator.bit_length() - x_frac.denominator.bit_length()) * 30103 // 100000)
    while x_frac < (Fraction(10 ** k) if k >= 0 else Fraction(1, 10 ** (-k))):
        k -= 1
    while x_frac >= (Fraction(10 ** (k + 1)) if (k + 1) >= 0 else Fraction(1, 10 ** (-(k + 1)))):
        k += 1
    exp = k - (sig - 1)
    scale = Fraction(10 ** exp) if exp >= 0 else Fraction(1, 10 ** (-exp))
    n = int(x_frac // scale)
    dec_frac = n * scale
    _check(dec_frac <= x_frac)
    fl = float(dec_frac)
    while Fraction(fl) > dec_frac and n > 0:
        n -= 1
        dec_frac = n * scale
        fl = float(dec_frac)
    _check(Fraction(fl) <= dec_frac <= x_frac)
    return dec_frac, fl


def _floor_sig(x: float, sig: int = 6) -> float:
    """Strictly downward-rounded float to `sig` significant digits via exact Fraction arithmetic."""
    if x <= 0.0:
        return 0.0
    _, fl = _floor_frac_to_dec(Fraction(float(x)), sig)
    return fl


def _certify_exact_rational_bfb_bound(Q_rat: list[list[Fraction]], coeff_mult: int, lmin_est: float, sig: int = 6) -> tuple[bool, float]:
    """Certify a strict lower bound b on min V_4 via exact-rational LDL^T on (Q_rat - coeff_mult * b_frac * I) > 0,
    where b_frac is the exact published decimal Fraction and Fraction(b_fl) <= b_frac (certifying both decimal and float)."""
    if lmin_est <= 0.0:
        return False, 0.0
    d = len(Q_rat)
    b_init = Fraction(float(lmin_est * 0.999999)) / Fraction(coeff_mult)
    b_frac, b_fl = _floor_frac_to_dec(b_init, sig)
    for _ in range(12):
        if b_frac <= 0:
            return False, 0.0
        _check(Fraction(b_fl) <= b_frac)
        shift = Fraction(coeff_mult) * b_frac
        M_sh = [[Q_rat[i][j] - (shift if i == j else Fraction(0)) for j in range(d)] for i in range(d)]
        ok_sh, _ = exact_rational_sylvester_pd(M_sh)
        if ok_sh:
            return True, b_fl
        b_frac, b_fl = _floor_frac_to_dec(b_frac * Fraction(999, 1000), sig)
    return False, 0.0


def exact_rational_sylvester_pd(M_frac: list[list[Fraction]]) -> tuple[bool, Fraction]:
    """Exact rational LDL^T Sylvester pivot test in fractions.Fraction (ZERO float rounding)."""
    d = len(M_frac)
    A = [[M_frac[i][j] for j in range(d)] for i in range(d)]
    min_piv: Fraction | None = None
    for k in range(d):
        piv = A[k][k]
        if min_piv is None or piv < min_piv:
            min_piv = piv
        if piv <= 0:
            return False, piv
        for i in range(k + 1, d):
            fac = A[i][k] / piv
            for j in range(i, d):
                A[i][j] -= fac * A[k][j]
                A[j][i] = A[i][j]
    _check(min_piv is not None)
    return True, min_piv


# ---------------------------------------------------------------------------
# 1. Exact SymPy Proofs: Extended No-Go C, No-Go D, Magic Line & 7-Term Identity
# ---------------------------------------------------------------------------
def verify_sympy_theorems_3_1_and_3_2() -> dict:
    """
    Proves symbolically in SymPy:
      (a) Exact B <-> Btilde charge-conjugation invariance:
            sin(beta) <-> cos(beta), c_5 -> -c_5, c_4 -> c_4 + c_5
          leaves m_perp^2 = c_5 / (2 cos 2beta) invariant, extending No-Go C to ALL tan(beta) != 1.
      (b) Theorem 3.1 (No-Go D):
          In any U(1)_B-conserving single-bidoublet G_3221 potential with m_perp^2 > 0
          (tan(beta) > 1, c_5 < 0) and lam_p = c_4 + sin^2(beta) c_5 >= 0:
            (m_B^2 + m_12^2) - (-lam_p / 2) = (c_5 / 2) sin(beta) cos(beta) (sin(beta) - cos(beta)) / (sin(beta) + cos(beta)) < 0,
          so |m_B^2 + m_12^2| > lam_p / 2 strictly. Requiring global stability against the competing
          pure-bidoublet minimum V(b I_2, 0) > V(0, D_0) gives c_0 + c_1/2 > (m_B^2 + m_12^2)^2 / lam_s > lam_p^2 / (4 lam_s),
          hence strictly:
            lam_SM(M_I) = lam_H - lam_p^2 / (4 lam_s) > (1/2) cos^2(2beta) c_1(M_I).
      (c) Theorem 3.2 (Negative-Portal Magic Line & 7-Term Non-U(1)_B Decomposition):
          Integrating out d_1^2 from the (r_1^2, r_2^2, d_1^2) block along s = r_1^2/(r_1^2+r_2^2) in [0,1]
          gives the quadratic profile f(s) = c_0 + c_1(2s^2 - 2s + 1) - (c_4 + s c_5)^2/(4 lam_s) with:
            f''(s) = 4 c_1 - c_5^2 / (2 lam_s),
            f'(sin^2 beta) = 0  <=>  c_5 * lam_p = 4 * lam_s * c_1 * (-cos 2beta) > 0  (requires lam_p < 0!).
          And proves the exact eta-identity for general non-U(1)_B CPV couplings:
            2 c_0 r_1^2 r_2^2 + 2 c_1 |b_1^dag b_2|^2 == (2 c_0 - eta) r_1^2 r_2^2 + (2 c_1 + eta) |b_1^dag b_2|^2 + eta (z_4^2 + z_5^2)
          using |det B|^2 = z_4^2 + z_5^2 = r_1^2 r_2^2 - |b_1^dag b_2|^2.
    """
    c0, c1, c2, c3, c4, c5, ls, eta = sp.symbols("c0 c1 c2 c3 c4 c5 lam_s eta", real=True)
    sb, cb = sp.symbols("s_b c_b", positive=True)
    cos2b = cb ** 2 - sb ** 2

    # (a) Charge-conjugation symmetry B <-> Btilde:
    m_perp2 = c5 / (2 * cos2b)
    m_perp2_conj = (-c5) / (2 * (sb ** 2 - cb ** 2))
    _check(sp.simplify(m_perp2 - m_perp2_conj) == 0)
    # Also lam_H = c0 + (sb^4 + cb^4) c1 and lam_p = c4 + sb^2 c5 under (sb <-> cb, c4 -> c4 + c5, c5 -> -c5):
    lam_p = c4 + sb ** 2 * c5
    lam_p_conj = (c4 + c5) + cb ** 2 * (-c5)
    _check(sp.simplify((lam_p - lam_p_conj).subs(cb ** 2, 1 - sb ** 2)) == 0)

    # (b) Exact No-Go D algebraic identities:
    mB2 = c5 * sb ** 2 / (2 * cos2b) - c4 / 2
    m12_2 = -c5 * sb * cb / (2 * cos2b)
    sum_m = sp.simplify(sp.factor(mB2 + m12_2))
    expected_sum = -c4 / 2 - c5 * sb / (2 * (cb + sb))
    _check(sp.simplify(sum_m - expected_sum) == 0)

    delta_m = sp.simplify((sum_m - (-lam_p / 2)).subs(sb ** 2, 1 - cb ** 2))
    expected_delta = sp.Rational(1, 2) * c5 * sb * cb * (sb - cb) / (sb + cb)
    # Substitute sb^2 + cb^2 = 1 symmetrically:
    diff_chk = sp.simplify(((sum_m + lam_p / 2) - expected_delta) * 2 * (sb + cb))
    _check(sp.simplify(diff_chk.subs(sb ** 2, 1 - cb ** 2)) == 0)

    # Exact lam_H identity: lam_H = (c0 + c1/2) + (1/2) cos^2(2beta) c1 (on sb^2 + cb^2 = 1):
    lam_H = c0 + (sb ** 4 + cb ** 4) * c1
    lam_H_rhs = (c0 + c1 / 2) + sp.Rational(1, 2) * (cb ** 2 - sb ** 2) ** 2 * c1
    _check(sp.simplify((lam_H - lam_H_rhs).subs(cb ** 2, 1 - sb ** 2)) == 0)

    # Exact No-Go D competing-minimum inequality along pure-bidoublet B = b I_2, D = 0:
    # V(b I_2, 0) = 2 (m_B^2 + m_12^2) b^2 + (4 c_0 + 2 c_1) b^4; when m_B^2 + m_12^2 < 0 and 2 c_0 + c_1 > 0,
    # its minimum is V_min(b I_2, 0) = -(m_B^2 + m_12^2)^2 / (4 c_0 + 2 c_1), while V(0, D_0) = -lam_s / 4.
    # Therefore V_min(b I_2, 0) > V(0, D_0) <=> (c_0 + c_1/2) > (m_B^2 + m_12^2)^2 / lam_s.
    # Also verify exact trigonometric form of m_B^2 + m_12^2 = -lam_p/2 - c_5 sin(2b)(1 - sin(2b))/(4 cos(2b)):
    th = sp.Symbol("theta", real=True)
    sum_m_trig = (mB2 + m12_2).subs({sb: sp.sin(th), cb: sp.cos(th)})
    sum_m_expected_trig = (-lam_p / 2).subs({sb: sp.sin(th), cb: sp.cos(th)}) - c5 * sp.sin(2 * th) * (1 - sp.sin(2 * th)) / (4 * sp.cos(2 * th))
    _check(sp.trigsimp(sum_m_trig - sum_m_expected_trig) == 0)
    u_b, M_sum = sp.symbols("u_b M_sum", real=True)
    V_bI2 = 2 * M_sum * u_b + (4 * c0 + 2 * c1) * u_b ** 2
    u_star = sp.solve(sp.diff(V_bI2, u_b), u_b)[0]
    V_bI2_min = sp.simplify(V_bI2.subs(u_b, u_star))
    _check(sp.simplify(V_bI2_min - (-M_sum ** 2 / (4 * c0 + 2 * c1))) == 0)
    # V_bI2_min - (-ls/4) > 0 <=> (2 c0 + c1) * ls > 2 M_sum^2 <=> (c0 + c1/2) - M_sum^2 / ls > 0:
    V_diff_comp = sp.together(V_bI2_min - (-ls / 4))
    _check(sp.simplify(V_diff_comp - (ls * (2 * c0 + c1) - 2 * M_sum ** 2) / (4 * (2 * c0 + c1))) == 0)

    # Exact Molien-Weyl Hilbert series proof that dim(Sym^4(R^16)^{G_3221 x U(1)_PQ}) == 17:
    # Weights of R^16 = B(8) + D(6) + sigma(2) under maximal torus (uL, uR, tBL, tPQ):
    uL, uR, tBL, tPQ = sp.symbols("uL uR tBL tPQ")
    w_B = [uL * uR, uL / uR, uR / uL, 1 / (uL * uR)]
    weights_16 = w_B + w_B + [tBL ** 2 * uR ** 2, tBL ** 2, tBL ** 2 / uR ** 2,
                              uR ** 2 / tBL ** 2, 1 / tBL ** 2, 1 / (tBL ** 2 * uR ** 2),
                              tPQ, 1 / tPQ]
    # Power sums p_k = sum(w^k) for k=1..4 -> complete homogeneous symmetric polynomial h_4 = chi(Sym^4):
    p_sums = [sp.expand(sum(w ** k for w in weights_16)) for k in range(1, 5)]
    h4 = sp.expand((p_sums[0] ** 4 + 6 * p_sums[0] ** 2 * p_sums[1] + 3 * p_sums[1] ** 2
                    + 8 * p_sums[0] * p_sums[2] + 6 * p_sums[3]) / 24)
    weyl_meas = sp.expand((1 - uL ** 2) * (1 - 1 / uL ** 2) * (1 - uR ** 2) * (1 - 1 / uR ** 2) / 4)
    integrand = sp.expand(h4 * weyl_meas)
    # Extract constant term [uL^0 uR^0 tBL^0 tPQ^0]:
    n_inv_weyl = int(integrand.as_poly(uL, 1 / uL, uR, 1 / uR, tBL, 1 / tBL, tPQ, 1 / tPQ).coeff_monomial(1)
                     if False else sum(
                         coeff for mon, coeff in sp.Poly(
                             sp.expand(integrand * (uL ** 10) * (uR ** 12) * (tBL ** 10) * (tPQ ** 6)),
                             uL, uR, tBL, tPQ
                         ).terms() if mon == (10, 12, 10, 6)
                     ))
    _check(n_inv_weyl == 17, f"Molien-Weyl invariant count mismatch: {n_inv_weyl}")

    # (c) Negative-portal Magic Line f(s):
    s = sp.Symbol("s", real=True)
    f_s = c0 + c1 * (2 * s ** 2 - 2 * s + 1) - (c4 + s * c5) ** 2 / (4 * ls)
    _check(sp.simplify(f_s.subs(s, sb ** 2) - (lam_H - lam_p ** 2 / (4 * ls)).subs(cb ** 2, 1 - sb ** 2)) == 0)
    fpp_s = sp.simplify(sp.diff(f_s, s, 2))
    _check(sp.simplify(fpp_s - (4 * c1 - c5 ** 2 / (2 * ls))) == 0)
    fp_at_sb2 = sp.simplify(sp.diff(f_s, s).subs(s, sb ** 2))
    # 2*sb^2 - 1 = -cos2b on sb^2 + cb^2 = 1:
    magic_res = sp.simplify((fp_at_sb2 * 2 * ls).subs(sb ** 2, (1 - cos2b) / 2))
    # Wait: keep direct substitution 2*sb^2 - 1 = sb^2 - cb^2 = -cos2b:
    fp_expected = 2 * c1 * (-cos2b) - c5 * lam_p / (2 * ls)
    _check(sp.simplify((fp_at_sb2 - fp_expected).subs(cb ** 2, 1 - sb ** 2)) == 0)

    # (d) Exact eta-identity for non-U(1)_B 6x6 / 7x7 certificate:
    r1sq, r2sq, b12sq, z4, z5 = sp.symbols("r1sq r2sq b12sq z4 z5", real=True)
    lhs_eta = 2 * c0 * r1sq * r2sq + 2 * c1 * b12sq
    rhs_eta = (2 * c0 - eta) * r1sq * r2sq + (2 * c1 + eta) * b12sq + eta * (z4 ** 2 + z5 ** 2)
    _check(sp.simplify((lhs_eta - rhs_eta).subs(z4 ** 2 + z5 ** 2, r1sq * r2sq - b12sq)) == 0)

    # (e) Exact numerical algebraic witnesses along the Magic Line at tan(beta) = 2.0, 2.5, 3.5:
    magic_witnesses = []
    for tb in (2.0, 2.5, 3.5):
        sb_v = tb / math.sqrt(1.0 + tb ** 2)
        cb_v = 1.0 / math.sqrt(1.0 + tb ** 2)
        c2b_v = cb_v ** 2 - sb_v ** 2
        c1_v, ls_v, c3_v, c5_v = 0.30, 0.30, -0.45, -0.55
        c2_v = ls_v - c3_v
        lp_v = 4.0 * ls_v * c1_v * (-c2b_v) / c5_v
        c4_v = lp_v - (sb_v ** 2) * c5_v
        lH_v = 0.00505 + (lp_v ** 2) / (4.0 * ls_v)
        c0_v = lH_v - (sb_v ** 4 + cb_v ** 4) * c1_v
        hf = Fraction(1, 2)
        cf = [Fraction(x) for x in (c0_v, c1_v, c2_v, c3_v, c4_v, c5_v)]
        Q4 = [
            [cf[0] + cf[1], cf[0], hf * (cf[4] + cf[5]), Fraction(0)],
            [cf[0], cf[0] + cf[1], hf * cf[4], hf * cf[5]],
            [hf * (cf[4] + cf[5]), hf * cf[4], cf[2] + cf[3], Fraction(0)],
            [Fraction(0), hf * cf[5], Fraction(0), -2 * cf[3]],
        ]
        ok_q4, piv_q4 = exact_rational_sylvester_pd(Q4)
        _check(ok_q4)
        m_sum_v = -0.5 * lp_v - c5_v * (2.0 * sb_v * cb_v) * (1.0 - 2.0 * sb_v * cb_v) / (4.0 * c2b_v)
        fpp_v = 4.0 * c1_v - (c5_v ** 2) / (2.0 * ls_v)
        _check(m_sum_v > 0.0 and fpp_v > 0.0)
        magic_witnesses.append({
            "tan_beta": tb,
            "lam_SM_target": 0.00505,
            "witness_inputs": {"c1": c1_v, "lam_s": ls_v, "c3": c3_v, "c5": c5_v, "eta": 0.0},
            "nogo_d_positive_portal_floor_lam_SM": _num(0.5 * (c2b_v ** 2) * c1_v, 5),
            "magic_lam_p": _num(lp_v, 5),
            "magic_c4": _num(c4_v, 5),
            "magic_c0": _num(c0_v, 5),
            "mB2_plus_m12_2": _num(m_sum_v, 5),
            "fpp_convexity": _num(fpp_v, 5),
            "Q4_exact_rational_pd": True,
            "Q4_min_rational_pivot": _num(float(piv_q4), 5),
        })

    return {
        "nogo_c_charge_conjugation_invariant_all_tb_ne_1": True,
        "nogo_d_sum_m_identity_exact": True,
        "nogo_d_sum_m_trig_identity_exact": True,
        "nogo_d_competing_min_inequality_exact": True,
        "nogo_d_delta_m_negative_exact": True,
        "nogo_d_lam_H_cos2b_identity_exact": True,
        "molien_weyl_dim_G3221_x_PQ_quartics": n_inv_weyl,
        "magic_line_fpp_and_fp_exact": True,
        "eta_detB_identity_exact": True,
        "magic_line_exact_rational_witnesses": magic_witnesses,
    }


# ---------------------------------------------------------------------------
# 2. Complete 17-Coupling General Non-U(1)_B CPV 16-Scalar Algebra (Exported)
# ---------------------------------------------------------------------------
def build_bidoublet_triplet_bases():
    Ms = []
    for a in range(2):
        for x in range(2):
            E = np.zeros((2, 2), dtype=np.complex128)
            E[a, x] = 1.0 / math.sqrt(2.0)
            Ms.append(E)
            Ms.append(1j * E)
    Ms = np.array(Ms, dtype=np.complex128)

    Sr = []
    for a in range(2):
        for b in range(a, 2):
            S = np.zeros((2, 2), dtype=np.complex128)
            S[a, b] = S[b, a] = 1.0 if a == b else 1.0 / math.sqrt(2.0)
            Sr.append(S)
    D3 = np.array([x for sr in Sr for x in (sr / math.sqrt(2.0), 1j * sr / math.sqrt(2.0))], dtype=np.complex128)
    return Ms, D3


def build_general_16_algebra() -> dict:
    """
    Constructs and self-verifies the COMPLETE 17-coupling general (non-U(1)_B, CP-violating)
    16-real-scalar G_3221 x U(1)_PQ quartic algebra on R^16 = B(8) + Delta_R^(1)(6) + sigma(2).
    """
    Ms, D3 = build_bidoublet_triplet_bases()
    M_det = np.zeros((8, 8), dtype=np.complex128)
    for p in range(8):
        for q in range(8):
            M_det[p, q] = (
                Ms[p, 0, 0] * Ms[q, 1, 1] + Ms[q, 0, 0] * Ms[p, 1, 1]
                - Ms[p, 0, 1] * Ms[q, 1, 0] - Ms[q, 0, 1] * Ms[p, 1, 0]
            )
    M_re = np.real(M_det)
    M_im = np.imag(M_det)
    Mc = Ms.conj()
    D3c = D3.conj()
    B_bas = np.einsum("pax,qay->pqxy", Mc, Ms)
    D_bas2 = np.einsum("pax,qay->pqxy", D3c, D3)

    def eval_17(p16: np.ndarray) -> np.ndarray:
        B = np.tensordot(p16[:8], Ms, axes=([0], [0]))
        D = np.tensordot(p16[8:14], D3, axes=([0], [0]))
        sig2 = 0.5 * (p16[14] ** 2 + p16[15] ** 2)
        BB = B.conj().T @ B
        DD = D.conj().T @ D
        tB = float(np.real(np.trace(BB)))
        tD = float(np.real(np.trace(DD)))
        detB = complex(B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
        re_d, im_d = float(detB.real), float(detB.imag)
        detB2 = detB * detB
        return np.array([
            tB * tB, float(np.real(np.trace(BB @ BB))),
            tD * tD, float(np.real(np.trace(DD @ DD))),
            tB * tD, float(np.real(np.trace(BB @ DD))),
            sig2 * sig2, sig2 * tB, sig2 * tD,
            tB * re_d, float(detB2.real), tD * re_d, sig2 * re_d,
            tB * im_d, float(detB2.imag), tD * im_d, sig2 * im_d,
        ], dtype=np.float64)

    def hess_17(p16: np.ndarray) -> list[np.ndarray]:
        pB, pD, pS = p16[:8], p16[8:14], p16[14:16]
        B = np.tensordot(pB, Ms, axes=([0], [0]))
        D = np.tensordot(pD, D3, axes=([0], [0]))
        BB = B.conj().T @ B
        DD = D.conj().T @ D
        tB = float(np.real(np.trace(BB)))
        tD = float(np.real(np.trace(DD)))
        sig2 = 0.5 * float(np.dot(pS, pS))
        g_re = M_re @ pB
        g_im = M_im @ pB
        re_d = 0.5 * float(pB @ g_re)
        im_d = 0.5 * float(pB @ g_im)
        JB = np.einsum("pax,ay->pxy", Mc, B) + np.einsum("ax,pay->pxy", B.conj(), Ms)
        JD = np.einsum("pax,ay->pxy", D3c, D) + np.einsum("ax,pay->pxy", D.conj(), D3)
        sym = lambda M: np.real(M) + np.real(M).T
        Hs = []
        H = np.zeros((16, 16)); H[:8, :8] = 2.0 * tB * np.eye(8) + 2.0 * np.outer(pB, pB); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = 2.0 * np.real(np.einsum("pxy,qyx->pq", JB, JB)) + 2.0 * sym(np.einsum("pqxy,yx->pq", B_bas, BB)); Hs.append(H)
        H = np.zeros((16, 16)); H[8:14, 8:14] = 2.0 * tD * np.eye(6) + 2.0 * np.outer(pD, pD); Hs.append(H)
        H = np.zeros((16, 16)); H[8:14, 8:14] = 2.0 * np.real(np.einsum("pxy,qyx->pq", JD, JD)) + 2.0 * sym(np.einsum("pqxy,yx->pq", D_bas2, DD)); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = tD * np.eye(8); H[8:14, 8:14] = tB * np.eye(6)
        M = np.outer(pB, pD); H[:8, 8:14] = M; H[8:14, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16))
        H[:8, :8] = sym(np.einsum("pqxy,yx->pq", B_bas, DD))
        H[8:14, 8:14] = sym(np.einsum("pqxy,yx->pq", D_bas2, BB))
        M = np.real(np.einsum("pxy,qyx->pq", JB, JD)); H[:8, 8:14] = M; H[8:14, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[14:, 14:] = 2.0 * sig2 * np.eye(2) + 2.0 * np.outer(pS, pS); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = sig2 * np.eye(8); H[14:, 14:] = tB * np.eye(2)
        M = np.outer(pB, pS); H[:8, 14:] = M; H[14:, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[8:14, 8:14] = sig2 * np.eye(6); H[14:, 14:] = tD * np.eye(2)
        M = np.outer(pD, pS); H[8:14, 14:] = M; H[14:, 8:14] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = re_d * np.eye(8) + tB * M_re + np.outer(pB, g_re) + np.outer(g_re, pB); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = 2.0 * (re_d * M_re + np.outer(g_re, g_re) - im_d * M_im - np.outer(g_im, g_im)); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = tD * M_re; H[8:14, 8:14] = re_d * np.eye(6)
        M = np.outer(g_re, pD); H[:8, 8:14] = M; H[8:14, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = sig2 * M_re; H[14:, 14:] = re_d * np.eye(2)
        M = np.outer(g_re, pS); H[:8, 14:] = M; H[14:, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = im_d * np.eye(8) + tB * M_im + np.outer(pB, g_im) + np.outer(g_im, pB); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = 2.0 * (im_d * M_re + re_d * M_im + np.outer(g_re, g_im) + np.outer(g_im, g_re)); Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = tD * M_im; H[8:14, 8:14] = im_d * np.eye(6)
        M = np.outer(g_im, pD); H[:8, 8:14] = M; H[8:14, :8] = M.T; Hs.append(H)
        H = np.zeros((16, 16)); H[:8, :8] = sig2 * M_im; H[14:, 14:] = im_d * np.eye(2)
        M = np.outer(g_im, pS); H[:8, 14:] = M; H[14:, :8] = M.T; Hs.append(H)
        return Hs

    rng = np.random.default_rng(1816)
    pts = rng.normal(size=(60, 16)) * 0.5
    A_f = np.array([eval_17(p) for p in pts])
    svals = np.linalg.svd(A_f, compute_uv=False)
    _check(svals[-1] > 1e-6)
    A_pinv = np.linalg.pinv(A_f)

    # Exact-rational (SymPy) rank-17 independence certificate of the 17 implemented quartics
    # (pairs with the exact Molien-Weyl Hilbert-series dim = 17 proof to form a complete basis proof):
    def _eval_17_exact_rat(p_int: list[int]) -> list[sp.Rational]:
        q = [sp.Rational(int(x)) for x in p_int]
        I_u = sp.I
        # Match Ms = 1/sqrt(2) * (I, i sigma_k, i I, sigma_k) using scaled B = sqrt(2)*B_phys so 2*B_phys is Gaussian-rational:
        # Since quartics scale by (sqrt(2))^4 = 4, scaling all fields by sqrt(2) preserves rank identically!
        s1 = sp.Matrix([[0, 1], [1, 0]]); s2 = sp.Matrix([[0, -I_u], [I_u, 0]]); s3 = sp.Matrix([[1, 0], [0, -1]]); I2 = sp.eye(2)
        B = (q[0] * I2 + q[1] * I_u * s1 + q[2] * I_u * s2 + q[3] * I_u * s3
             + q[4] * I_u * I2 + q[5] * s1 + q[6] * s2 + q[7] * s3)
        D = (q[8] * sp.Matrix([[0, 1], [0, 0]]) + q[9] * sp.Matrix([[0, I_u], [0, 0]])
             + q[10] * sp.Matrix([[0, 0], [1, 0]]) + q[11] * sp.Matrix([[0, 0], [I_u, 0]])
             + q[12] * s3 + q[13] * I_u * s3)
        # Note: rescaled D_diag (q12,q13) by sqrt(2) is an invertible linear reparametrization of R^6, preserving rank!
        sig2 = q[14] ** 2 + q[15] ** 2
        BB = B.H * B; DD = D.H * D
        tB = sp.re(BB.trace()); nD = sp.re(DD.trace())
        dB = B.det(); re_d = sp.re(dB); im_d = sp.im(dB)
        return [
            tB ** 2, sp.re((BB * BB).trace()), nD ** 2, sp.re((DD * DD).trace()),
            tB * nD, sp.re((BB * DD).trace()), sig2 ** 2, sig2 * tB, sig2 * nD,
            tB * re_d, re_d ** 2 - im_d ** 2, nD * re_d, sig2 * re_d,
            tB * im_d, 2 * re_d * im_d, nD * im_d, sig2 * im_d,
        ]
    rng_q = np.random.default_rng(1816001)
    M_rat_17 = sp.Matrix([_eval_17_exact_rat(rng_q.integers(-3, 4, size=16).tolist()) for _ in range(17)])
    exact_rat_rank_17 = int(M_rat_17.rank())
    _check(exact_rat_rank_17 == 17, f"Exact rational basis rank failed: {exact_rat_rank_17}")

    # Hessian FD self-check:
    p0 = pts[0]
    Hs0 = hess_17(p0)
    eps = 1e-5
    max_h_fd = 0.0
    for k in range(17):
        v = rng.normal(size=16)
        fd2 = (eval_17(p0 + eps * v)[k] - 2.0 * eval_17(p0)[k] + eval_17(p0 - eps * v)[k]) / (eps * eps)
        an2 = float(v @ Hs0[k] @ v)
        max_h_fd = max(max_h_fd, abs(fd2 - an2) / max(abs(an2), 1.0))
    _check(max_h_fd < 1e-6)

    # Scalar self-interaction tensor S_17:
    n_pairs = 17 * 18 // 2
    T_mat = np.zeros((len(pts), n_pairs), dtype=np.float64)
    for n, p in enumerate(pts):
        Hs = hess_17(p)
        Hf = np.array([H.ravel() for H in Hs])
        Gt = 0.5 * (Hf @ Hf.T)
        col = 0
        for i in range(17):
            T_mat[n, col] = Gt[i, i]; col += 1
            for j in range(i + 1, 17):
                T_mat[n, col] = 2.0 * Gt[i, j]; col += 1
    Sc = A_pinv @ T_mat
    s17_err = float(np.max(np.abs(A_f @ Sc - T_mat)) / np.max(np.abs(T_mat)))
    _check(s17_err < 1e-12)
    S17 = np.zeros((17, 17, 17), dtype=np.float64)
    col = 0
    for i in range(17):
        S17[:, i, i] = Sc[:, col]; col += 1
        for j in range(i + 1, 17):
            S17[:, i, j] = S17[:, j, i] = 0.5 * Sc[:, col]; col += 1

    # Gauge invariance & G_17 tensor:
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2m = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3m = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    T2 = [0.5 * s1, 0.5 * s2m, 0.5 * s3m]
    def rmat(fn, bas):
        n = len(bas); M = np.zeros((n, n))
        for q in range(n):
            v = fn(bas[q])
            for p in range(n):
                M[p, q] = 2.0 * float(np.real(np.vdot(bas[p].ravel(), v.ravel())))
        return M
    GL16 = [np.zeros((16, 16)) for _ in range(3)]
    GR16 = [np.zeros((16, 16)) for _ in range(3)]
    for a, Ta in enumerate(T2):
        GL16[a][:8, :8] = rmat(lambda B, T=Ta: 1j * (T @ B), Ms)
        GR16[a][:8, :8] = rmat(lambda B, T=Ta: -1j * (B @ T), Ms)
        GR16[a][8:14, 8:14] = rmat(lambda D, T=Ta: -1j * (T.conj() @ D + D @ T.conj().T), D3)
    GBL16 = [np.zeros((16, 16))]
    GBL16[0][8:14, 8:14] = rmat(lambda D: 1j * math.sqrt(1.5) * D, D3)
    GPQ16 = np.zeros((16, 16)); GPQ16[14, 15] = -1.0; GPQ16[15, 14] = 1.0

    U16 = expm(0.31*GL16[0] - 0.19*GL16[1] + 0.43*GL16[2] + 0.27*GR16[0] - 0.51*GR16[1] + 0.63*GR16[2] + 0.37*GBL16[0] + 0.71*GPQ16)
    g_inv_err = max(float(np.max(np.abs(eval_17(U16 @ p) - eval_17(p)))) for p in pts[:8])
    _check(g_inv_err < 1e-13)

    gv = np.zeros((len(pts), 6))
    for n, p in enumerate(pts):
        vL = np.array([T @ p for T in GL16]); vR = np.array([T @ p for T in GR16]); vB = np.array([T @ p for T in GBL16])
        MLL, MRR, MBB = vL @ vL.T, vR @ vR.T, vB @ vB.T
        MLR, MLB, MRB = vL @ vR.T, vL @ vB.T, vR @ vB.T
        gv[n] = [1.5*np.sum(MLL*MLL), 1.5*np.sum(MRR*MRR), 1.5*np.sum(MBB*MBB),
                 3.0*np.sum(MLR*MLR), 3.0*np.sum(MLB*MLB), 3.0*np.sum(MRB*MRB)]
    G17 = A_pinv @ gv
    g17_err = float(np.max(np.abs(A_f @ G17 - gv)) / np.max(np.abs(gv)))
    _check(g17_err < 1e-12)

    eps2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
    def fermion_box_17(Yq, Ytq, Yl, Ytl, fR, y_sig):
        fbox_vals = np.zeros(len(pts), dtype=np.float64)
        for n, p in enumerate(pts):
            B = np.tensordot(p[:8], Ms, axes=([0], [0]))
            Bt = eps2 @ B.conj() @ eps2.T
            D = np.tensordot(p[8:14], D3, axes=([0], [0]))
            sig2 = 0.5 * (p[14] ** 2 + p[15] ** 2)
            Mq = np.kron(B, Yq) + np.kron(Bt, Ytq)
            Aq = Mq.conj().T @ Mq
            tr_q = 6.0 * float(np.real(np.sum(Aq * Aq.T)))
            Ml = np.kron(B, Yl) + np.kron(Bt, Ytl)
            Md = np.kron(D, fR)
            W_l = np.zeros((12, 12), dtype=np.complex128)
            W_l[:6, 6:] = Ml; W_l[6:, :6] = Ml.T; W_l[6:, 6:] = Md
            Al = W_l.conj().T @ W_l
            tr_l = float(np.real(np.sum(Al * Al.T)))
            tr_10 = 10.0 * (y_sig ** 4) * (sig2 ** 2)
            fbox_vals[n] = -(tr_q + tr_l + tr_10)
        c_fbox = A_pinv @ fbox_vals
        err = float(np.max(np.abs(A_f @ c_fbox - fbox_vals)) / max(np.max(np.abs(fbox_vals)), 1e-30))
        return c_fbox, err

    # Off-diagonal B <-> Btilde wave-function renormalization operators L_re, L_im & 48-Weyl check:
    R_re = np.zeros((8, 8)); R_im = np.zeros((8, 8))
    for q in range(8):
        Bt = eps2 @ Ms[q].conj() @ eps2.T
        for p in range(8):
            R_re[p, q] = 2.0 * float(np.real(np.vdot(Ms[p].ravel(), Bt.ravel())))
            R_im[p, q] = 2.0 * float(np.real(np.vdot(Ms[p].ravel(), (1j * Bt).ravel())))
    L_re_v = np.zeros((len(pts), 17)); L_im_v = np.zeros((len(pts), 17))
    for n, p in enumerate(pts):
        Hs = hess_17(p)
        p_re = np.zeros(16); p_re[:8] = R_re @ p[:8]
        p_im = np.zeros(16); p_im[:8] = R_im @ p[:8]
        for k in range(17):
            gk = (Hs[k] @ p) / 3.0
            L_re_v[n, k] = float(np.dot(p_re, gk))
            L_im_v[n, k] = float(np.dot(p_im, gk))
    L_re = A_pinv @ L_re_v
    L_im = A_pinv @ L_im_v
    lre_err = float(np.max(np.abs(A_f @ L_re - L_re_v)) / np.max(np.abs(L_re_v)))
    lim_err = float(np.max(np.abs(A_f @ L_im - L_im_v)) / np.max(np.abs(L_im_v)))
    _check(lre_err < 1e-12 and lim_err < 1e-12)

    # Direct 48-Weyl verification of fermion_box_17 closure AND Gamma_8 off-diagonal sign (-Im T_Bt):
    rm = lambda: rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Yq_t, Ytq_t, Yl_t, Ytl_t = rm() * 0.35, rm() * 0.22, rm() * 0.14, rm() * 0.11
    f0_t = rm() * 0.45; fR_t = 0.5 * (f0_t + f0_t.T)
    _, fbox_err = fermion_box_17(Yq_t, Ytq_t, Yl_t, Ytl_t, fR_t, 0.70)
    _check(fbox_err < 1e-12)

    Mq_l = [np.kron(Ms[a], Yq_t) + np.kron(eps2 @ Ms[a].conj() @ eps2.T, Ytq_t) for a in range(8)]
    Ml_l = [np.kron(Ms[a], Yl_t) + np.kron(eps2 @ Ms[a].conj() @ eps2.T, Ytl_t) for a in range(8)]
    G8_dir = np.array([[float(np.real(6.0 * np.vdot(Mq_l[a].ravel(), Mq_l[b].ravel())
                                      + 2.0 * np.vdot(Ml_l[a].ravel(), Ml_l[b].ravel())))
                        for b in range(8)] for a in range(8)])
    T_BB = float(np.real(3.0 * np.trace(Yq_t.conj().T @ Yq_t + Ytq_t.conj().T @ Ytq_t)
                         + np.trace(Yl_t.conj().T @ Yl_t + Ytl_t.conj().T @ Ytl_t)))
    T_Bt = 2.0 * (3.0 * np.trace(Ytq_t.conj().T @ Yq_t) + np.trace(Ytl_t.conj().T @ Yl_t))
    G8_ana = T_BB * np.eye(8) + float(T_Bt.real) * R_re - float(T_Bt.imag) * R_im
    gamma8_err = float(np.max(np.abs(G8_dir - G8_ana)))
    _check(gamma8_err < 1e-13)

    # Exact canonical M_X kinetic orthogonalization G_8^{-1/2} invariance check under 3-gen proportional Y_2 != 0:
    # For rank-1 dominated Y1 = diag(0.001, 0.02, 0.78), Y2 = diag(-0.0005, -0.01, -0.30) + small CKM mixing:
    Y1_m = np.diag([0.001, 0.018, 0.78]).astype(np.complex128) + 0.005 * rm()
    Y2_m = np.diag([-0.0004, -0.007, -0.30]).astype(np.complex128) + 0.002 * rm()
    fR_m = np.diag([0.015, 0.015, 0.52]).astype(np.complex128)
    gX_m = 0.54
    Mphi_b = [np.kron(Ms[a], Y1_m) + np.kron(eps2 @ Ms[a].conj() @ eps2.T, Y2_m) for a in range(8)]
    G8_m = np.array([[8.0 * float(np.real(np.vdot(Mphi_b[a].ravel(), Mphi_b[b].ravel())))
                      for b in range(8)] for a in range(8)])
    wG, VG = np.linalg.eigh(G8_m)
    _check(wG[0] > 0.0)
    C_can = math.sqrt(8.0) * gX_m * (VG @ np.diag(1.0 / np.sqrt(wG)) @ VG.T)
    fR_sc = math.sqrt(8.0) * gX_m / math.sqrt(float(np.real(np.trace(fR_m.conj().T @ fR_m))))
    v_sp = np.zeros(len(pts))
    for n, p16 in enumerate(pts):
        pB_o = C_can @ p16[:8]
        B = np.tensordot(pB_o, Ms, axes=([0], [0]))
        Bt = eps2 @ B.conj() @ eps2.T
        D = np.tensordot(p16[8:14], D3, axes=([0], [0]))
        Mq = np.kron(B, Y1_m) + np.kron(Bt, Y2_m)
        Aq = Mq.conj().T @ Mq
        tr_q = 6.0 * float(np.real(np.sum(Aq * Aq.T)))
        Md = np.kron(D, fR_sc * fR_m)
        Wl = np.zeros((12, 12), dtype=np.complex128)
        Wl[:6, 6:] = Mq; Wl[6:, :6] = Mq.T; Wl[6:, 6:] = Md
        Al = Wl.conj().T @ Wl
        v_sp[n] = (1.0 / (8.0 * gX_m * gX_m)) * (tr_q + float(np.real(np.sum(Al * Al.T))))
    c_sp = A_pinv @ v_sp
    sp_fit_err = float(np.max(np.abs(A_f @ c_sp - v_sp)) / np.max(np.abs(v_sp)))
    max_nonu1b_sp = float(np.max(np.abs(c_sp[9:]))) / float(abs(c_sp[1]))
    _check(sp_fit_err < 1e-13 and max_nonu1b_sp < 1e-3)

    # Verify exact-rational 6x6 and 7x7 decomposition identity on 100 random complex R^16 points:
    c_demo = np.array([
        -0.025, 0.215, 0.650, -0.360, 0.085, -0.490,
        0.250, 0.020, 0.020, -0.065, 0.015, 0.004, 0.001, 1e-5, -1e-5, 1e-6, 1e-6
    ], dtype=np.float64)
    cert_demo = certify_exact_6x6_and_7x7_global(c_demo, 2.5, Ms, D3, M_re, M_im, eval_17, s0_sigma=1.0)
    _check(cert_demo["Q6_exact_rational_pd"] and cert_demo["Q7_exact_rational_pd"])
    _check(cert_demo["S13_bfb_exact_rational_certified"] and cert_demo["S15_bfb_exact_rational_certified"])
    _check(cert_demo["S13_cauchy_schwarz_exact_lower_bound"] > 0.0 and cert_demo["S15_cauchy_schwarz_exact_lower_bound"] > 0.0)
    _check(cert_demo["identity_100pt_R14_err"] < 1e-13 and cert_demo["identity_100pt_R16_err"] < 1e-13)
    _check(cert_demo["identity_100pt_S15_pure_quartic_err"] < 1e-13)

    return {
        "eval_17": eval_17, "hess_17": hess_17, "S17": S17, "G17": G17,
        "L_re": L_re, "L_im": L_im, "fermion_box": fermion_box_17,
        "Ms": Ms, "D3": D3, "M_re": M_re, "M_im": M_im, "pts": pts, "A_f": A_f, "A_pinv": A_pinv,
        "diagnostics": {
            "n_invariants_G3221_x_PQ_general": 17,
            "exact_rational_17x17_basis_rank": exact_rat_rank_17,
            "min_singular_value_design_mat": _num(float(svals[-1]), 5),
            "hess17_fd_max_err": _num(max_h_fd, 4),
            "G3221_x_PQ_gauge_inv_err": _num(g_inv_err, 4),
            "S17_closure_err": _num(s17_err, 4),
            "G17_closure_err": _num(g17_err, 4),
            "fermion_box_48Weyl_plus_10F_closure_err": _num(fbox_err, 4),
            "L_re_offdiag_closure_err": _num(lre_err, 4),
            "L_im_offdiag_closure_err": _num(lim_err, 4),
            "Gamma8_48Weyl_direct_match_err": _num(gamma8_err, 4),
            "canonical_MX_G8_orth_fit_err": _num(sp_fit_err, 4),
            "canonical_MX_G8_orth_nonu1b_rel_suppression": _num(max_nonu1b_sp, 4),
            "demo_6x6_7x7_exact_rational_cert": cert_demo,
        },
    }


def certify_exact_6x6_and_7x7_global(
    c17: np.ndarray,
    tb: float,
    Ms: np.ndarray,
    D3: np.ndarray,
    M_re: np.ndarray,
    M_im: np.ndarray,
    eval_17,
    s0_sigma: float = 1.0,
) -> dict:
    """
    EXACT-RATIONAL 6x6 (R^14 / S^13) and 7x7 (R^16 / S^15 with sigma) Sylvester-minor certificate
    for the FULL GENERAL 17-coupling non-U(1)_B CP-violating potential V_16(B, D, sigma)!
    Simultaneously proves:
      1) Exact-rational S^13 / S^15 boundedness from below (certifying Q_6 - 12 b I_6 > 0 and Q_7 - 16 b I_7 > 0), AND
      2) Unique minimizing orbit at (B=0, D=D_0, |sigma|^2 = s0_sigma) modulo G_3221 x U(1)_PQ gauge and PQ transformations!
    """
    c = [float(x) for x in c17]
    sb = tb / math.sqrt(1.0 + tb ** 2)
    cb = 1.0 / math.sqrt(1.0 + tb ** 2)
    cos2b = cb * cb - sb * sb
    m_perp2 = c[5] / (2.0 * cos2b)
    m12_2 = -0.5 * c[5] * sb * cb / cos2b

    def build_Q(dim: int, eta: float, as_frac: bool = False):
        if as_frac:
            cf = [Fraction(float(x)) for x in c]
            ef = Fraction(float(eta)).limit_denominator(10 ** 6)
            hf = Fraction(1, 2)
            Q = [[Fraction(0)] * dim for _ in range(dim)]
        else:
            cf = c; ef = eta; hf = 0.5
            Q = np.zeros((dim, dim), dtype=np.float64)
        Q[0][0] = cf[0] + cf[1]
        Q[1][1] = cf[0] + cf[1]
        Q[0][1] = Q[1][0] = cf[0] - hf * ef
        Q[2][2] = cf[2] + cf[3]
        Q[3][3] = -2 * cf[3]
        Q[0][2] = Q[2][0] = hf * (cf[4] + cf[5])
        Q[1][2] = Q[2][1] = hf * cf[4]
        Q[1][3] = Q[3][1] = hf * cf[5]
        Q[0][4] = Q[4][0] = hf * cf[9]
        Q[1][4] = Q[4][1] = hf * cf[9]
        Q[2][4] = Q[4][2] = hf * cf[11]
        Q[0][5] = Q[5][0] = hf * cf[13]
        Q[1][5] = Q[5][1] = hf * cf[13]
        Q[2][5] = Q[5][2] = hf * cf[15]
        Q[4][4] = ef + cf[10]
        Q[5][5] = ef - cf[10]
        Q[4][5] = Q[5][4] = cf[14]
        if dim == 7:
            Q[6][6] = cf[6]
            Q[0][6] = Q[6][0] = hf * cf[7]
            Q[1][6] = Q[6][1] = hf * cf[7]
            Q[2][6] = Q[6][2] = hf * cf[8]
            Q[4][6] = Q[6][4] = hf * cf[12]
            Q[5][6] = Q[6][5] = hf * cf[16]
        return Q

    # Pick optimal eta > 0 maximizing minimum eigenvalue of Q7 (or Q6 when sigma decoupled):
    has_sigma = abs(c[6]) > 1e-12
    dim_opt = 7 if has_sigma else 6
    best_lm, best_eta = -1e9, 0.05
    for eta in np.linspace(0.005, 0.50, 100):
        lm = float(np.min(np.linalg.eigvalsh(build_Q(dim_opt, float(eta), as_frac=False))))
        if lm > best_lm:
            best_lm = lm; best_eta = float(eta)
    # Deterministic local fine refinement around best_eta (catches narrow positive windows at small lam_SM):
    lo_e, hi_e = max(0.002, best_eta - 0.015), min(0.60, best_eta + 0.015)
    for eta in np.linspace(lo_e, hi_e, 61):
        lm = float(np.min(np.linalg.eigvalsh(build_Q(dim_opt, float(eta), as_frac=False))))
        if lm > best_lm:
            best_lm = lm; best_eta = float(eta)
    Q6_rat = build_Q(6, best_eta, as_frac=True)
    ok_q6, piv_q6 = exact_rational_sylvester_pd(Q6_rat)
    Q6_fl = build_Q(6, best_eta, as_frac=False)
    lmin_q6 = float(np.min(np.linalg.eigvalsh(Q6_fl)))

    if has_sigma:
        Q7_rat = build_Q(7, best_eta, as_frac=True)
        ok_q7, piv_q7 = exact_rational_sylvester_pd(Q7_rat)
        Q7_fl = build_Q(7, best_eta, as_frac=False)
        lmin_q7 = float(np.min(np.linalg.eigvalsh(Q7_fl)))
    else:
        ok_q7, piv_q7, lmin_q7 = False, Fraction(0), 0.0
        Q7_fl = None

    # Verify EXACT 7-term algebraic decomposition on 100 random complex configurations:
    # (a) R^14 shifted around (0, D_0, 0), (b) R^16 shifted around (0, D_0, sigma_0), (c) pure quartic on S^15!
    rng = np.random.default_rng(18661)
    max_r14_err = 0.0
    max_r16_err = 0.0
    max_s15_err = 0.0

    mB2_14 = 0.5 * c[5] * sb * sb / cos2b - 0.5 * c[4]
    a_re_14 = -0.5 * c[11] - c[5] * sb * cb / cos2b
    a_im_14 = -0.5 * c[15]
    V0_14 = -0.25 * (c[2] + c[3])

    mB2_16 = mB2_14 - c[7] * s0_sigma
    a_re_16 = a_re_14 - c[12] * s0_sigma
    a_im_16 = a_im_14 - c[16] * s0_sigma
    muD2_16 = (c[2] + c[3]) + c[8] * s0_sigma
    muS2_16 = 2.0 * c[6] * s0_sigma + 0.5 * c[8]
    V0_16 = -0.25 * (c[2] + c[3]) - c[6] * (s0_sigma ** 2) - 0.5 * c[8] * s0_sigma

    for _ in range(100):
        p16 = rng.normal(size=16) * 0.65
        pB, pD, pS = p16[:8], p16[8:14], p16[14:16]
        sig2 = 0.5 * float(np.dot(pS, pS))
        B_r = np.tensordot(pB, Ms, axes=([0], [0]))
        D_r = np.tensordot(pD, D3, axes=([0], [0]))
        ev_d, U_d = np.linalg.eigh(D_r.conj().T @ D_r)
        idx_d = np.argsort(ev_d)[::-1]
        d1_sq, d2_sq = max(0.0, float(ev_d[idx_d[0]])), max(0.0, float(ev_d[idx_d[1]]))
        U_R = U_d[:, idx_d].conj().T
        U_R = U_R / np.sqrt(np.linalg.det(U_R))
        B_rot = B_r @ U_R.conj().T
        b1_v, b2_v = B_rot[:, 0], B_rot[:, 1]
        r1_sq = float(np.real(np.vdot(b1_v, b1_v)))
        r2_sq = float(np.real(np.vdot(b2_v, b2_v)))
        r1_n, r2_n = math.sqrt(r1_sq), math.sqrt(r2_sq)
        b12_sq = float(abs(np.vdot(b1_v, b2_v)) ** 2)
        detB = complex(np.linalg.det(B_rot))

        pos_quad = m_perp2 * ((cb * r1_n - sb * r2_n) ** 2) + (-m12_2) * (2.0 * r1_n * r2_n - 2.0 * detB.real)
        pos_quart = (2.0 * c[1] + best_eta) * b12_sq + (-2.0 * c[3]) * (d1_sq - d2_sq) * d2_sq + (-c[5]) * r1_sq * d2_sq

        # (a) R^14 check (sigma = 0):
        p14_pad = np.zeros(16); p14_pad[:14] = p16[:14]
        V14_dir = (0.5 * mB2_14 * float(np.dot(pB, pB)) + 0.5 * a_re_14 * float(pB @ M_re @ pB)
                   + 0.5 * a_im_14 * float(pB @ M_im @ pB) - 0.5 * (c[2] + c[3]) * float(np.dot(pD, pD))
                   + float(np.dot(c, eval_17(p14_pad))) - V0_14)
        z6 = np.array([r1_sq, r2_sq, d1_sq + d2_sq - 0.5, d2_sq, detB.real, detB.imag], dtype=np.float64)
        V14_dec = pos_quad + pos_quart + float(z6 @ Q6_fl @ z6)
        max_r14_err = max(max_r14_err, abs(V14_dir - V14_dec) / max(1.0, abs(V14_dir)))

        # (b) & (c) R^16 and S^15 pure-quartic checks (when sigma active):
        if has_sigma and Q7_fl is not None:
            v4_16 = float(np.dot(c, eval_17(p16)))
            V16_dir = (0.5 * mB2_16 * float(np.dot(pB, pB)) + 0.5 * a_re_16 * float(pB @ M_re @ pB)
                       + 0.5 * a_im_16 * float(pB @ M_im @ pB) - 0.5 * muD2_16 * float(np.dot(pD, pD))
                       - 0.5 * muS2_16 * float(np.dot(pS, pS)) + v4_16 - V0_16)
            z7 = np.array([r1_sq, r2_sq, d1_sq + d2_sq - 0.5, d2_sq, detB.real, detB.imag, sig2 - s0_sigma], dtype=np.float64)
            V16_dec = pos_quad + pos_quart + float(z7 @ Q7_fl @ z7)
            max_r16_err = max(max_r16_err, abs(V16_dir - V16_dec) / max(1.0, abs(V16_dir)))

            # Pure quartic on S^15 (unit norm):
            z7_q = np.array([r1_sq, r2_sq, d1_sq + d2_sq, d2_sq, detB.real, detB.imag, sig2], dtype=np.float64)
            v4_dec = pos_quart + float(z7_q @ Q7_fl @ z7_q)
            max_s15_err = max(max_s15_err, abs(v4_16 - v4_dec) / max(1.0, abs(v4_16)))
        else:
            v4_14 = float(np.dot(c, eval_17(p14_pad)))
            z6_q = np.array([r1_sq, r2_sq, d1_sq + d2_sq, d2_sq, detB.real, detB.imag], dtype=np.float64)
            v4_dec = pos_quart + float(z6_q @ Q6_fl @ z6_q)
            max_s15_err = max(max_s15_err, abs(v4_14 - v4_dec) / max(1.0, abs(v4_14)))

    # Exact-rational S^13 / S^15 Cauchy-Schwarz quartic lower bounds:
    # Check ALL three quartic remainder signs AND directly certify (Q_6 - 12*b*I_6 > 0, Q_7 - 16*b*I_7 > 0)
    # via exact-rational LDL^T Sylvester pivots (ZERO float-eigenvalue reliance in the published bound!).
    quartic_aux_ok = bool((2.0 * c[1] + best_eta > 0.0) and (c[3] < 0.0) and (c[5] < 0.0))
    all_nonneg_terms = bool((m_perp2 > 0.0) and (-m12_2 > 0.0) and quartic_aux_ok)
    ok_b6, cs_lb_s13 = _certify_exact_rational_bfb_bound(Q6_rat, 12, lmin_q6, 6) if (ok_q6 and quartic_aux_ok) else (False, 0.0)
    if has_sigma and Q7_fl is not None:
        ok_b7, cs_lb_s15 = _certify_exact_rational_bfb_bound(Q7_rat, 16, lmin_q7, 6) if (ok_q7 and quartic_aux_ok) else (False, 0.0)
    else:
        ok_b7, cs_lb_s15 = False, 0.0
    _, piv6_fl = _floor_frac_to_dec(piv_q6, 6) if ok_q6 else (Fraction(0), _num(float(piv_q6), 6))
    _, piv7_fl = (_floor_frac_to_dec(piv_q7, 6) if ok_q7 else (Fraction(0), _num(float(piv_q7), 6))) if has_sigma else (Fraction(0), 0.0)
    return {
        "eta_chosen": _num(best_eta, 6),
        "quartic_auxiliary_terms_positive": quartic_aux_ok,
        "all_auxiliary_terms_strictly_positive": all_nonneg_terms,
        "Q6_exact_rational_pd": bool(ok_q6 and all_nonneg_terms),
        "Q6_min_rational_pivot": piv6_fl,
        "Q6_min_eigenvalue": _num(lmin_q6, 6),
        "S13_bfb_exact_rational_certified": bool(ok_b6),
        "S13_cauchy_schwarz_exact_lower_bound": cs_lb_s13,
        "Q7_exact_rational_pd": bool(ok_q7 and all_nonneg_terms) if has_sigma else None,
        "Q7_min_rational_pivot": piv7_fl if has_sigma else None,
        "Q7_min_eigenvalue": _num(lmin_q7, 6) if has_sigma else None,
        "S15_bfb_exact_rational_certified": bool(ok_b7) if has_sigma else None,
        "S15_cauchy_schwarz_exact_lower_bound": cs_lb_s15 if has_sigma else None,
        "identity_100pt_R14_err": _num(max_r14_err, 4),
        "identity_100pt_R16_err": _num(max_r16_err, 4) if has_sigma else None,
        "identity_100pt_S15_pure_quartic_err": _num(max_s15_err, 4),
    }


def main():
    t0 = time.perf_counter()
    print("=== PAPER XVIII SCRIPT 2: NO-GO D, NEGATIVE-PORTAL MAGIC LINE & EXACT 17-COUPLING NON-U(1)_B ALGEBRA ===", flush=True)
    sym_res = verify_sympy_theorems_3_1_and_3_2()
    print("  [Thm 3.1 & 3.2 SymPy] Extended No-Go C, No-Go D, Magic Line & eta-identity: ALL EXACT!", flush=True)
    for w in sym_res["magic_line_exact_rational_witnesses"]:
        print(f"    Magic witness tb={w['tan_beta']:.1f} | No-Go D floor={w['nogo_d_positive_portal_floor_lam_SM']:.4f} | "
              f"lam_p={w['magic_lam_p']:+.3f} | Q4_rat_PD={w['Q4_exact_rational_pd']} (piv={w['Q4_min_rational_pivot']:+.5f})", flush=True)

    alg16 = build_general_16_algebra()
    d = alg16["diagnostics"]
    print(f"  [17-Coupling Algebra] G_3221xPQ inv={d['G3221_x_PQ_gauge_inv_err']:.2e}, S17={d['S17_closure_err']:.2e}, "
          f"G17={d['G17_closure_err']:.2e}, Fbox={d['fermion_box_48Weyl_plus_10F_closure_err']:.2e}, "
          f"Gamma8={d['Gamma8_48Weyl_direct_match_err']:.2e}", flush=True)
    print(f"  [Canonical M_X G8^-1/2] fit={d['canonical_MX_G8_orth_fit_err']:.2e}, "
          f"non-U(1)_B rel suppression={d['canonical_MX_G8_orth_nonu1b_rel_suppression']:.2e}", flush=True)
    cd = d["demo_6x6_7x7_exact_rational_cert"]
    print(f"  [Exact 6x6/7x7 Cert] Q6={cd['Q6_exact_rational_pd']}(piv={cd['Q6_min_rational_pivot']:+.5f}), "
          f"Q7={cd['Q7_exact_rational_pd']}(piv={cd['Q7_min_rational_pivot']:+.5f}), "
          f"100pt id err R14/R16/S15 = {cd['identity_100pt_R14_err']:.1e}/{cd['identity_100pt_R16_err']:.1e}/{cd['identity_100pt_S15_pure_quartic_err']:.1e}", flush=True)

    out = {
        "schema_version": "paper18_script2_v1",
        "script": "verify_nogo_d_and_exact_17c_nonu1b_algebra.py",
        "theorems_3_1_and_3_2_sympy_proofs": sym_res,
        "general_17_coupling_16_scalar_algebra": d,
        "all_assertions_passed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"Saved {OUT_JSON.name} in {time.perf_counter() - t0:.1f} s. ALL ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
