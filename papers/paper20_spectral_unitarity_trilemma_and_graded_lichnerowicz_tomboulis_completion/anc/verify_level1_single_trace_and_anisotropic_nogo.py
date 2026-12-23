#!/usr/bin/env python3
"""
Paper XX Ancillary Verification Script 1:
Level 1 Single-Trace Spectral Action No-Go (Shifted Entire, Signed Polynomial-Exponential,
and Completely Monotone Completely monotone Cutoffs) + Route 1 Anisotropic Lorentz-Violation Bound.

Verifies Theorem 2.1, Proposition 2.2, and Proposition 2.3.
Run under: PYTHONHASHSEED=0 python3 -B anc/verify_level1_single_trace_and_anisotropic_nogo.py
"""
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, optimize, special

mp.mp.dps = 50

def _check(cond: bool, msg: str = "verification check failed") -> None:
    """Always-on verification guard (does not vanish under python -O)."""
    if not cond:
        raise RuntimeError(f"Verification failed: {msg}")

HERE = Path(__file__).resolve().parent


def f_struct_mp(z):
    """Exact Barvinsky-Vilkovisky structure function f(z) = int_0^1 exp(-z xi(1-xi)) dxi."""
    z = mp.mpc(z)
    if abs(z) < mp.mpf("1e-4"):
        return (
            1
            - z / 6
            + z**2 / 60
            - z**3 / 840
            + z**4 / 15120
            - z**5 / 332640
            + z**6 / 8648640
        )
    # Exact identity: f(z) = sqrt(pi/z) * exp(-z/4) * erfi(sqrt(z)/2)
    sq = mp.sqrt(z)
    return mp.sqrt(mp.pi) * mp.exp(-z / 4) * mp.erfi(sq / 2) / sq


def FW_and_derivs_mp(z):
    """Return (F_W(z), F_W'(z), F_W''(z)) for the spin-1/2 nonlocal Weyl form factor."""
    z = mp.mpc(z)
    if abs(z) < mp.mpf("1e-3"):
        # Exact Taylor expansion from f(z) = sum_{n>=0} (-z)^n n!/(2n+1)!
        # F_W(z) = 1/(3z) + 2(f-1)/z^2 + (f-1)/(2z)
        # Compute via exact series coefficients up to z^10:
        coeffs = []
        for n in range(14):
            fn = ((-1) ** n) * mp.factorial(n) / mp.factorial(2 * n + 1)
            coeffs.append(fn)
        # f(z) - 1 = sum_{n>=1} coeffs[n] z^n
        # F_W(z) = sum_{m>=0} (2*coeffs[m+2] + 0.5*coeffs[m+1]) z^m  (since 1/(3z) cancels 2*(-1/6)/z!)
        fw = mp.mpc(0)
        dfw = mp.mpc(0)
        ddfw = mp.mpc(0)
        for m in range(11):
            cm = 2 * coeffs[m + 2] + mp.mpf("0.5") * coeffs[m + 1]
            fw += cm * (z**m)
            if m >= 1:
                dfw += m * cm * (z ** (m - 1))
            if m >= 2:
                ddfw += m * (m - 1) * cm * (z ** (m - 2))
        return fw, dfw, ddfw

    fz = f_struct_mp(z)
    # Exact ODE: 2 z f'(z) + (1 + z/2) f(z) = 1
    dfz = (1 - (1 + z / 2) * fz) / (2 * z)
    # Differentiate ODE: 2 z f'' + (3 + z/2) f' + (1/2) f = 0
    ddfz = -((3 + z / 2) * dfz + mp.mpf("0.5") * fz) / (2 * z)

    fw = 1 / (3 * z) + 2 * (fz - 1) / (z**2) + (fz - 1) / (2 * z)
    dfw = (
        -1 / (3 * z**2)
        + 2 * dfz / (z**2)
        - 4 * (fz - 1) / (z**3)
        + dfz / (2 * z)
        - (fz - 1) / (2 * z**2)
    )
    ddfw = (
        2 / (3 * z**3)
        + 2 * ddfz / (z**2)
        - 8 * dfz / (z**3)
        + 12 * (fz - 1) / (z**4)
        + ddfz / (2 * z)
        - dfz / (z**2)
        + (fz - 1) / (z**3)
    )
    return fw, dfw, ddfw


def Pi2_shifted_mp(z, c0):
    """
    Exact spin-2 inverse propagator for the shifted entire cutoff f_{c0}(v) = (c0 + v) e^{-v}:
      M_2 = c0 + 1,  M_0 = c0,  M_4 = c0 + 2
      F_W^{[c0]}(z) = (c0 - d/dt) F_W(t z)|_{t=1} = c0 F_W(z) - z F_W'(z)
      Pi_2^{[c0]}(z) = 1 + (6 z / (c0 + 1)) * (c0 F_W(z) - z F_W'(z))
    """
    z = mp.mpc(z)
    c0 = mp.mpf(c0)
    fw, dfw, _ = FW_and_derivs_mp(z)
    return 1 + (6 * z / (c0 + 1)) * (c0 * fw - z * dfw)


def Pi2_poly_exp_mp(z, a0, a1, a2):
    """
    Exact spin-2 inverse propagator for general quadratic-exponential cutoff
      f(v) = (a0 + a1 v + a2 v^2) e^{-v} = (a0 - a1 d/dt + a2 d^2/dt^2) e^{-t v}|_{t=1}:
      M_2 = a0 + a1 + 2 a2
      F_W^{[f]}(z) = a0 F_W(z) - a1 z F_W'(z) + a2 z^2 F_W''(z)
      Pi_2^{[f]}(z) = 1 + (6 z / M_2) * F_W^{[f]}(z)
    """
    z = mp.mpc(z)
    a0, a1, a2 = mp.mpf(a0), mp.mpf(a1), mp.mpf(a2)
    M2 = a0 + a1 + 2 * a2
    fw, dfw, ddfw = FW_and_derivs_mp(z)
    return 1 + (6 * z / M2) * (a0 * fw - a1 * z * dfw + a2 * (z**2) * ddfw)


def f_struct_fast(z: float) -> float:
    if abs(z) < 1e-5:
        return 1.0 - z / 6.0 + z**2 / 60.0 - z**3 / 840.0
    sq = math.sqrt(z)
    return (2.0 / sq) * float(special.dawsn(0.5 * sq))


def FW_fast(z: float) -> float:
    if abs(z) < 1e-5:
        return -1.0 / 20.0 + z / 168.0 - z**2 / 2160.0
    fz = f_struct_fast(z)
    return 1.0 / (3.0 * z) + 2.0 * (fz - 1.0) / (z * z) + 0.5 * (fz - 1.0) / z


def main():
    print("=" * 86)
    print("PAPER XX SCRIPT 1: LEVEL 1 SINGLE-TRACE & ROUTE 1 ANISOTROPIC NO-GO VERIFICATION")
    print("=" * 86)

    # -----------------------------------------------------------------------
    # 1. Exact symbolic KLV asymptotic theorem for f_{c0}(v) = (c0 + v) e^{-v}
    # -----------------------------------------------------------------------
    z_s, c0_s = sp.symbols("z c0", positive=True)
    # Large-z asymptotic of f_struct(z) = 2/z + 4/z^2 + 24/z^3 + 240/z^4 + O(z^{-5})
    f_asym = 2 / z_s + 4 / z_s**2 + 24 / z_s**3 + 240 / z_s**4
    FW_asym = sp.series(1 / (3 * z_s) + 2 * (f_asym - 1) / z_s**2 + (f_asym - 1) / (2 * z_s), z_s, sp.oo, 5).removeO()
    dFW_asym = sp.diff(FW_asym, z_s)
    Pi2_c0_asym = sp.series(1 + (6 * z_s / (c0_s + 1)) * (c0_s * FW_asym - z_s * dFW_asym), z_s, sp.oo, 4).removeO()
    Pi2_c0_lead = sp.simplify(sp.limit(z_s * Pi2_c0_asym, z_s, sp.oo))
    expected_lead = -6 * (c0_s + 2) / (c0_s + 1)
    _check(sp.simplify(Pi2_c0_lead - expected_lead) == 0, "verify_level1_single_trace_and_anisotropic_nogo.py:156")

    # Verify closed-form large-z coefficients b_k of F_W(z) = sum_{k>=1} b_k z^{-k} up to k=10:
    # f_struct(z) ~ sum_{n>=0} (2 (2n)! / n!) z^{-(n+1)} => b_1=-1/6, b_2=-1, and for all k>=3:
    #   b_k = 4 (2k-6)! / (k-3)! + (2k-4)! / (k-2)! > 0 (STRICTLY NONZERO FOR EVERY k >= 1!)
    f_asym_10 = sum(2 * sp.factorial(2 * n) / sp.factorial(n) / z_s ** (n + 1) for n in range(11))
    FW_asym_10 = sp.expand(sp.Rational(1, 3) / z_s + 2 * (f_asym_10 - 1) / z_s**2 + (f_asym_10 - 1) / (2 * z_s))
    _check(FW_asym_10.coeff(z_s, -1) == -sp.Rational(1, 6), "verify_level1_single_trace_and_anisotropic_nogo.py:163")
    _check(FW_asym_10.coeff(z_s, -2) == -1, "verify_level1_single_trace_and_anisotropic_nogo.py:164")
    b_k_table = {-1: "-1/6", -2: "-1"}
    for k_idx in range(3, 10):
        bk_formula = 4 * sp.factorial(2 * k_idx - 6) / sp.factorial(k_idx - 3) + sp.factorial(2 * k_idx - 4) / sp.factorial(k_idx - 2)
        bk_series = FW_asym_10.coeff(z_s, -k_idx)
        _check(bk_series == bk_formula and bk_formula > 0, "verify_level1_single_trace_and_anisotropic_nogo.py:169")
        b_k_table[-k_idx] = int(bk_formula)

    # Also verify exact z -> 0 Taylor slope matches -(3/10) (M_0 / M_2) = -(3/10) c0 / (c0 + 1):
    z0_s = sp.symbols("z0")
    f_small = 1 - z0_s / 6 + z0_s**2 / 60 - z0_s**3 / 840 + z0_s**4 / 15120
    FW_small = sp.series(1 / (3 * z0_s) + 2 * (f_small - 1) / z0_s**2 + (f_small - 1) / (2 * z0_s), z0_s, 0, 4).removeO()
    Pi2_small = sp.series(1 + (6 * z0_s / (c0_s + 1)) * (c0_s * FW_small - z0_s * sp.diff(FW_small, z0_s)), z0_s, 0, 3).removeO()
    slope_z1 = sp.simplify(Pi2_small.coeff(z0_s, 1))
    slope_z2 = sp.simplify(Pi2_small.coeff(z0_s, 2))
    _check(sp.simplify(slope_z1 - (-sp.Rational(3, 10) * c0_s / (c0_s + 1))) == 0, "verify_level1_single_trace_and_anisotropic_nogo.py:179")
    _check(sp.simplify(slope_z2 - (sp.Rational(1, 28) * (c0_s - 1) / (c0_s + 1))) == 0, "verify_level1_single_trace_and_anisotropic_nogo.py:180")

    print(f"[1/4] Symbolic KLV asymptotic theorem for f_c0(v) = (c0 + v) e^{{-v}}:")
    print(f"      F_W(z -> +inf)      = {FW_asym} + O(z^-5)")
    print(f"      z * Pi_2(z -> +inf) = {Pi2_c0_lead}  (= -6 M_4 / M_2 < 0 for ALL c0 > -1!)")
    print(f"      Pi_2(z -> 0)        = 1 + ({slope_z1}) z + ({slope_z2}) z^2 + O(z^3)")

    # -----------------------------------------------------------------------
    # 2. Numerical scan across c0 in (-0.95, +50] (incl. Paper XIX rescaled c0 = alpha* = 0.022432)
    # -----------------------------------------------------------------------
    # Also verify exact timelike subleading bracket (x/4 - c0 - 5/2) at x = 200, c0 = 1:
    x_tl_chk = mp.mpf("200")
    c0_tl_chk = mp.mpf("1")
    val_tl_chk = Pi2_shifted_mp(-x_tl_chk, c0_tl_chk).real
    pred_tl_chk = -(3 * mp.sqrt(mp.pi) / ((c0_tl_chk + 1) * mp.sqrt(x_tl_chk))) * (x_tl_chk / 4 - c0_tl_chk - mp.mpf("2.5")) * mp.exp(x_tl_chk / 4)
    tl_ratio_200 = float(val_tl_chk / pred_tl_chk)
    _check(abs(tl_ratio_200 - 1.0) < 2e-3, "verify_level1_single_trace_and_anisotropic_nogo.py:196")

    c0_grid = [-0.95, -0.5, 0.0, 0.0224319, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 50.0]
    c0_rows = []
    for c0 in c0_grid:
        # Locate exact real spacelike root z_* > 0 via sign change + mp.findroot:
        xs = np.geomspace(1e-2, 500.0, 400)
        vals = [float(Pi2_shifted_mp(x, c0).real) for x in xs]
        bracket = None
        for i in range(len(xs) - 1):
            if vals[i] * vals[i + 1] < 0:
                bracket = (xs[i], xs[i + 1])
                break
        _check(bracket is not None, f"Expected real spacelike pole for c0={c0}")
        z_star = mp.findroot(lambda x: Pi2_shifted_mp(x, c0).real, (mp.mpf(bracket[0]), mp.mpf(bracket[1])), solver="anderson")
        res_star = float(abs(Pi2_shifted_mp(z_star, c0)))
        _check(res_star < 1e-40 and float(z_star) > 0, "verify_level1_single_trace_and_anisotropic_nogo.py:212")

        # Check also timelike real root (z < 0), scaling search range with ~ -4*(c0+1):
        neg_max = max(30.0, 6.0 * (abs(c0) + 5.0))
        xs_neg = -np.geomspace(1e-2, neg_max, 400)
        vals_neg = [float(Pi2_shifted_mp(x, c0).real) for x in xs_neg]
        neg_root = None
        for i in range(len(xs_neg) - 1):
            if vals_neg[i] * vals_neg[i + 1] < 0:
                zr = mp.findroot(lambda x: Pi2_shifted_mp(x, c0).real, (mp.mpf(xs_neg[i]), mp.mpf(xs_neg[i + 1])), solver="anderson", tol=mp.mpf("1e-40"))
                neg_root = float(zr)
                scale_neg = 1 + mp.exp(abs(zr) / 4)
                _check(abs(Pi2_shifted_mp(zr, c0)) / scale_neg < mp.mpf("1e-38"), "verify_level1_single_trace_and_anisotropic_nogo.py:224")
                break
        _check(neg_root is not None, f"Expected real timelike pole for c0={c0}")

        # Verify asymptotic ratio at z = 400:
        asym_exact = -6.0 * (c0 + 2.0) / (c0 + 1.0)
        asym_num = float(400 * Pi2_shifted_mp(400, c0).real)
        c0_rows.append(
            {
                "c0": c0,
                "M2": c0 + 1.0,
                "M4_over_M2": (c0 + 2.0) / (c0 + 1.0),
                "zPi2_inf_exact": asym_exact,
                "zPi2_at_400": asym_num,
                "real_spacelike_pole_z_star": float(z_star),
                "real_spacelike_residual": res_star,
                "real_timelike_pole": neg_root,
            }
        )
        print(
            f"      c0={c0:+6.2f} | z*Pi2(inf)={asym_exact:+8.4f} (at 400: {asym_num:+8.4f}) "
            f"| spacelike z+={float(z_star):8.5f} | timelike z-={neg_root:+10.5f}"
        )

    # Signed polynomial-exponential counter-checks with M_4 <= 0:
    # Even when M_4 = 0 or M_4 < 0 (eliminating the negative -6 M_4/(M_2 z) tail),
    # Hadamard order-1 + KLV algebraic-tail theorem guarantees complex-conjugate poles!
    # Check both linear signed cases and a quadratic signed M_0=0, M_2=1, M_4=-2 case:
    signed_cases = [
        ("M4=0: (2 - v) e^{-v}", (2, -1, 0)),
        ("M4=-1: (3 - 2v) e^{-v}", (3, -2, 0)),
        ("M0=0,M4=-2: (5v - 2v^2) e^{-v}", (0, 5, -2)),
    ]
    signed_results = []
    for label, (a0, a1, a2) in signed_cases:
        M2_v = a0 + a1 + 2 * a2
        M4_v = a0 + 2 * a1 + 6 * a2
        _check(M2_v > 0 and M4_v <= 0, "verify_level1_single_trace_and_anisotropic_nogo.py:261")
        xs_pos = np.geomspace(1e-3, 500.0, 400)
        vals_pos = [float(Pi2_poly_exp_mp(x, a0, a1, a2).real) for x in xs_pos]
        min_pos = min(vals_pos)
        n_pos_roots = int(sum(1 for i in range(len(vals_pos) - 1) if vals_pos[i] * vals_pos[i + 1] < 0))

        # Also check real timelike roots (z < 0) inside |z| < 60:
        xs_neg_s = -np.geomspace(1e-3, 60.0, 400)
        vals_neg_s = [float(Pi2_poly_exp_mp(x, a0, a1, a2).real) for x in xs_neg_s]
        neg_roots_s = []
        for i in range(len(xs_neg_s) - 1):
            if vals_neg_s[i] * vals_neg_s[i + 1] < 0:
                zr = mp.findroot(lambda x: Pi2_poly_exp_mp(x, a0, a1, a2).real, (mp.mpf(xs_neg_s[i]), mp.mpf(xs_neg_s[i + 1])), solver="anderson", tol=mp.mpf("1e-35"))
                neg_roots_s.append(float(zr))

        # Winding number on |z| = 60 with strict anti-aliasing guard (max |d arg| < 0.35 rad):
        N_ang = 1024
        R_w = mp.mpf("60")
        ts = [2 * mp.pi * k / N_ang for k in range(N_ang + 1)]
        wvals = [Pi2_poly_exp_mp(R_w * mp.exp(1j * t), a0, a1, a2) for t in ts]
        wsteps = [float(mp.arg(wvals[k + 1] / wvals[k])) for k in range(N_ang)]
        _check(max(abs(s) for s in wsteps) < 0.35, f"Phase step too large: {max(abs(s) for s in wsteps):.3f}")
        wind_R = sum(wsteps) / (2 * math.pi)
        _check(abs(wind_R - round(wind_R)) < 1e-6, "verify_level1_single_trace_and_anisotropic_nogo.py:284")
        _check(wind_R >= 1.5, f"Expected zeros inside |z|=60 for {label}, got winding {wind_R}")
        # Parity check: total winding = n_real_pos + n_real_neg + even number of conjugate pairs!
        _check((round(wind_R) - n_pos_roots - len(neg_roots_s)) % 2 == 0, "verify_level1_single_trace_and_anisotropic_nogo.py:287")

        # Locate an explicit complex-conjugate zero to 50-digit precision:
        z_cplx = None
        for seed in [
            mp.mpc("2.0", "5.0"),
            mp.mpc("4.0", "12.0"),
            mp.mpc("10.0", "25.0"),
            mp.mpc("15.0", "30.0"),
            mp.mpc("20.0", "35.0"),
            mp.mpc("-5.0", "25.0"),
            mp.mpc("0.0", "28.0"),
            mp.mpc("5.0", "18.0"),
        ]:
            try:
                rt = mp.findroot(lambda z: Pi2_poly_exp_mp(z, a0, a1, a2), seed, tol=mp.mpf("1e-35"))
                if abs(Pi2_poly_exp_mp(rt, a0, a1, a2)) < mp.mpf("1e-30") and abs(rt.imag) > mp.mpf("1e-3"):
                    z_cplx = rt
                    break
            except Exception:
                pass
        _check(z_cplx is not None, "verify_level1_single_trace_and_anisotropic_nogo.py:308")
        signed_results.append(
            {
                "label": label,
                "M2": M2_v,
                "M4": M4_v,
                "min_real_pos_Pi2_on_0_500": min_pos,
                "n_real_pos_roots": n_pos_roots,
                "real_timelike_roots": neg_roots_s,
                "winding_R60": round(wind_R),
                "complex_pole_re": float(z_cplx.real),
                "complex_pole_im": float(abs(z_cplx.imag)),
                "complex_pole_residual": float(abs(Pi2_poly_exp_mp(z_cplx, a0, a1, a2))),
            }
        )
        print(
            f"      SIGNED {label}: M2={M2_v}, M4={M4_v}, n_pos={n_pos_roots}, neg={neg_roots_s}, "
            f"winding(|z|=60)={round(wind_R)} -> complex pole z*={float(z_cplx.real):+.6f} +/- {float(abs(z_cplx.imag)):.6f} i!"
        )

    # -----------------------------------------------------------------------
    # 3. Proposition 2.2: Completely monotone power-law family f_s(v) = (1 + v)^{-s}
    # -----------------------------------------------------------------------
    stieltjes_rows = []
    print(f"\n[2/4] Proposition 2.2 -- Completely monotone power-law family f_s(v) = (1 + v)^{{-s}}:")
    for s in [2.5, 3.0, 4.0, 6.0, 10.0]:
        M2 = 1.0 / (s - 1.0)
        M4 = 1.0 / ((s - 1.0) * (s - 2.0))
        gs = math.gamma(s)

        def Pi2_s(z):
            val, _ = integrate.quad(
                lambda t: (t ** (s - 1.0) * math.exp(-t) / gs) * FW_fast(t * z),
                0.0,
                np.inf,
                limit=250,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            return 1.0 + (6.0 / M2) * z * val

        z_root = optimize.brentq(Pi2_s, 0.1, 30.0, xtol=1e-12)
        val_50 = Pi2_s(50.0)
        asym_s = -6.0 * M4 / M2
        _check(abs(Pi2_s(z_root)) < 1e-11 and val_50 < 0.0, "verify_level1_single_trace_and_anisotropic_nogo.py:352")
        stieltjes_rows.append(
            {
                "s": s,
                "M2": M2,
                "M4_over_M2": M4 / M2,
                "zPi2_inf_exact": asym_s,
                "Pi2_at_50": val_50,
                "real_spacelike_pole_z_star": z_root,
            }
        )
        print(f"      s={s:4.1f} | M4/M2={M4/M2:.4f} | z*Pi2(inf)={asym_s:+8.4f} | Pi2(50)={val_50:+.6f} | spacelike pole z*={z_root:.6f}")

    # -----------------------------------------------------------------------
    # 4. Proposition 2.3: Route 1 (3+1 Anisotropic Matrix) G_422 Total-Casimir Mismatch
    # -----------------------------------------------------------------------
    # Compare actual unbroken G_422 multiplets with DIFFERENT total Casimirs at unified coupling g_4=g_L=g_R=g_X:
    #   (1) Adjoint gauge bosons: SU(4)_C (C_2 = 4) vs SU(2)_{L,R} (C_2 = 2)             -> Delta C_2 = 2
    #   (2) Scalars: H_15(15,1,1) (C_2 = 4) vs Phi(1,2,2) (C_2 = 3/4 + 3/4 = 3/2)        -> Delta C_2 = 5/2
    #   (3) Fermions: 16_F (4,2,1) (C_2 = 15/8 + 3/4 = 21/8) vs 10_F (1,2,2) (C_2 = 3/2) -> Delta C_2 = 9/8
    N4, N2 = sp.Integer(4), sp.Integer(2)
    C2_adj_4 = N4
    C2_adj_2 = N2
    dC2_adj = C2_adj_4 - C2_adj_2
    C2_fund_4 = (N4**2 - 1) / (2 * N4)
    C2_fund_2 = (N2**2 - 1) / (2 * N2)
    C2_16F = C2_fund_4 + C2_fund_2       # = 21/8
    C2_bidoub = 2 * C2_fund_2            # = 3/2
    dC2_ferm = C2_16F - C2_bidoub        # = 9/8
    dC2_scal = C2_adj_4 - C2_bidoub      # = 5/2
    _check(C2_adj_4 == 4 and C2_adj_2 == 2 and dC2_adj == 2, "verify_level1_single_trace_and_anisotropic_nogo.py:382")
    _check(C2_16F == sp.Rational(21, 8) and C2_bidoub == sp.Rational(3, 2), "verify_level1_single_trace_and_anisotropic_nogo.py:383")
    _check(dC2_ferm == sp.Rational(9, 8) and dC2_scal == sp.Rational(5, 2), "verify_level1_single_trace_and_anisotropic_nogo.py:384")

    g_X = 0.5388852401186212
    alpha_X = (g_X ** 2) / (4.0 * math.pi)
    M_PL = 1.22089e19
    M_PL_RED = M_PL / math.sqrt(8.0 * math.pi)
    Lambda_sp_363 = M_PL_RED / math.sqrt(363.0)
    M_X = 2.0228630090663028e16
    ln_ratio = math.log(Lambda_sp_363 / M_X)
    dc2_rg_adj = (alpha_X / (4 * math.pi)) * float(dC2_adj) * ln_ratio
    dc2_rg_ferm = (alpha_X / (4 * math.pi)) * float(dC2_ferm) * ln_ratio
    dc2_rg_scal = (alpha_X / (4 * math.pi)) * float(dC2_scal) * ln_ratio
    dc2_thr_ferm = (alpha_X / math.pi) * float(dC2_ferm)
    # Note: |delta c| approx (1/2) |Delta c^2|!
    astro_bound = 1e-15
    dc_rg_adj = 0.5 * dc2_rg_adj
    dc_rg_ferm = 0.5 * dc2_rg_ferm
    excess_adj = dc_rg_adj / astro_bound
    excess_ferm = dc_rg_ferm / astro_bound
    _check(dc_rg_ferm > 1e-3 and excess_ferm > 1.9e12, "verify_level1_single_trace_and_anisotropic_nogo.py:398")

    print(f"\n[3/4] Proposition 2.3 -- Route 1 (3+1 Anisotropic Matrix) G_422 Total-Casimir Estimate:")
    print(f"      C2(adj): 4 vs 2 (Delta=2); C2(H_15 vs Phi): 4 vs 3/2 (Delta=5/2); C2(16_F vs 10_F(1,2,2)): 21/8 vs 3/2 (Delta=9/8)")
    print(f"      At alpha_X = 1/{1.0/alpha_X:.2f} (g_X={g_X}), ln(Lambda_sp/M_X) = {ln_ratio:.4f}:")
    print(f"      1-loop RG: Delta c^2(adj)={dc2_rg_adj:.3e} (|delta c|={dc_rg_adj:.3e}, {excess_adj:.2e}x bound);")
    print(f"                 Delta c^2(16_F vs 10_F)={dc2_rg_ferm:.3e} (|delta c|={dc_rg_ferm:.3e}, {excess_ferm:.2e}x bound); Delta c^2(H_15 vs Phi)={dc2_rg_scal:.3e}")
    print(f"      Finite threshold O(alpha_X/pi): Delta c^2(16_F vs 10_F) ~ {dc2_thr_ferm:.3e}")

    out = {
        "script": "verify_level1_single_trace_and_anisotropic_nogo.py",
        "symbolic_klv": {
            "FW_asym": str(FW_asym),
            "FW_b_k_exact_k1_to_k9": b_k_table,
            "zPi2_inf_formula": str(Pi2_c0_lead),
            "slope_z1": str(slope_z1),
            "slope_z2": str(slope_z2),
            "timelike_subleading_ratio_at_x200_c0_1": tl_ratio_200,
        },
        "shifted_c0_scan": c0_rows,
        "signed_poly_exp_complex_poles": signed_results,
        "stieltjes_power_law_scan": stieltjes_rows,
        "route1_anisotropic_casimir": {
            "C2_adj_SU4": int(C2_adj_4),
            "C2_adj_SU2": int(C2_adj_2),
            "Delta_C2_adj": int(dC2_adj),
            "C2_16F_total": str(C2_16F),
            "C2_bidoublet_total": str(C2_bidoub),
            "Delta_C2_ferm_16F_vs_10F122": str(dC2_ferm),
            "Delta_C2_scal_H15_vs_Phi": str(dC2_scal),
            "alpha_X": alpha_X,
            "ln_Lambda_sp_over_MX": ln_ratio,
            "delta_c2_rg_adj": dc2_rg_adj,
            "delta_c_rg_adj": dc_rg_adj,
            "delta_c2_rg_ferm": dc2_rg_ferm,
            "delta_c_rg_ferm": dc_rg_ferm,
            "delta_c2_rg_scal": dc2_rg_scal,
            "delta_c2_threshold_ferm": dc2_thr_ferm,
            "astro_bound_delta_c": astro_bound,
            "excess_factor_adj": excess_adj,
            "excess_factor_ferm": excess_ferm,
        },
        "all_assertions_passed": True,
    }
    out_path = HERE / "level1_single_trace_and_anisotropic_nogo_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[4/4] Wrote {out_path.name} -- ALL ASSERTIONS PASSED (EXIT 0).")


if __name__ == "__main__":
    main()
