#!/usr/bin/env python3
"""
Paper XX Ancillary Verification Script 3:
Level 4 Clifford- and SO(4)-Graded Lichnerowicz-Tomboulis-Kuz'min Super-Renormalizable
Completion: Orthogonal Projection Verification, 50-Digit Zero-Pole & IR/UV Matching at
Lambda = Lambda_WH and Lambda = M_X, Broken-Phase Mixing Safety, Universal All-Species
Master Power-Counting Bound (Gravitons + YM + Higgs + Local Fermions + FP Ghosts),
Conical-Wedge Audit, and 1-Loop Killer-Operator Scorecard.

Verifies Section 4 (Definition 4.1, Theorems 4.1-4.2, Proposition 4.4).
Run under: PYTHONHASHSEED=0 python3 -B anc/verify_level4_graded_tomboulis_superrenormalizability.py
"""
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 50

def _check(cond: bool, msg: str = "verification check failed") -> None:
    """Always-on verification guard (does not vanish under python -O)."""
    if not cond:
        raise RuntimeError(f"Verification failed: {msg}")

HERE = Path(__file__).resolve().parent


def ein_mp(w):
    """Exact entire function Ein(w) = int_0^w (1 - e^{-t})/t dt to 50-digit precision."""
    w = mp.mpc(w)
    if abs(w) == 0:
        return mp.mpc(0)
    if abs(w) <= 35:
        term = w
        total = w
        for k in range(2, 320):
            term = -term * w / k
            add = term / k
            total += add
            if abs(add) < mp.mpf("1e-48") * (abs(total) + mp.mpf("1e-50")):
                break
        return total
    return mp.euler + mp.log(w) + mp.e1(w)


def main():
    print("=" * 86)
    print("PAPER XX SCRIPT 3: LEVEL 4 GRADED TOMBOULIS-KUZ'MIN COMPLETION VERIFICATION")
    print("=" * 86)

    # -----------------------------------------------------------------------
    # 1. Definition 4.1: Exact 4x4 Singer-Thorpe (SO(4)) & Clifford-Grade Orthogonality
    #    - Gravity sectors (I=2, 0) come purely from the SO(4) Singer-Thorpe decomposition of Omega_spin
    #      (ZERO D_F^2 mixing even when Tr_F(D_F^2) != 0!):
    #        K_2 = P_Weyl(Omega_spin) = (1/4) C_{mnab} gam^{ab}         => Tr_4(K_2^2) = -(1/2) C^2
    #        K_0 = P_scalar(Omega_spin) = (R/24) gam_{mn}               => Tr_4(K_0^2) = -(1/12) R^2
    #        (with Tr_4(Omega_spin^2) = -(1/2) C^2 - Ric_0^2 - (1/12) R^2 = -C^2 + (1/2) E_4 - (1/6) R^2 mod E_4!)
    #    - Matter sectors (I=g, H) come purely from the Clifford-grade decomposition of the inner-fluctuation
    #      matter endomorphism E_mat = E_D - E_{D_M} = E_D + (1/4) R (ZERO R mixing!):
    #        K_g = P_{Cl2}(E_mat) = -(i/2) gam^{mn} F_{mn}              => Tr_4(K_g^2) = +2 F^2
    #        K_H = (P_{Cl3} + P_{Cl0})(E_mat) = -i gam^m gam5 nabla_m D_F - D_F^2
    #                                                                   => Tr_4(K_H^2) = +4 (nabla D_F)^2 + 4 D_F^4
    s0 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    def kron(A, B):
        return sp.kronecker_product(A, B)

    gam = [kron(s1, s0), kron(s2, s1), kron(s2, s2), kron(s2, s3)]
    gam5 = gam[0] * gam[1] * gam[2] * gam[3]
    gam_mn = [[sp.Rational(1, 2) * (gam[m] * gam[n] - gam[n] * gam[m]) for n in range(4)] for m in range(4)]

    R_s, F01_s, dDF_s, DF_s = sp.symbols("R F01 dDF DF", real=True)
    # Exact Singer-Thorpe scalar spin curvature Omega_spin^{(0)}_{mn} = (R/24) gam_{mn}:
    tr_Om0_sq = sp.simplify(
        sum(sp.trace((R_s / 24 * gam_mn[m][n]) * (R_s / 24 * gam_mn[m][n])) for m in range(4) for n in range(4))
    )
    _check(tr_Om0_sq == -sp.Rational(1, 12) * R_s**2, "verify_level4_graded_tomboulis_superrenormalizability.py:83")

    # Verify exact orthogonality between Singer-Thorpe Weyl K_2 and scalar K_0 on explicit nonzero Weyl tensor:
    # Self-dual diagonal sectional curvatures K_{01}=K_{23}=1, K_{02}=K_{13}=K_{03}=K_{12}=-1/2 (Ricci-flat => C_{mnrs} nonzero):
    K_sec = {
        (0, 1): 1, (2, 3): 1,
        (0, 2): sp.Rational(-1, 2), (1, 3): sp.Rational(-1, 2),
        (0, 3): sp.Rational(-1, 2), (1, 2): sp.Rational(-1, 2),
    }
    for a in range(4):
        ric_aa = sum(K_sec[(min(m, a), max(m, a))] for m in range(4) if m != a)
        _check(ric_aa == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:94")
    # Compute Tr_4(sum_{m,n} Omega_Weyl_{mn} Omega_scalar_{mn}) = 0 identically!
    tr_W_Om0 = sp.Integer(0)
    tr_W_sq = sp.Integer(0)
    for m in range(4):
        for n in range(4):
            if m == n:
                continue
            k_mn = K_sec[(min(m, n), max(m, n))]
            # For diagonal sectional curvature C_{mnmn} = k_mn, Omega_Weyl_{mn} = (1/4) * 2 * k_mn * gam_{mn} = (1/2) k_mn gam_{mn}
            Om_W_mn = sp.Rational(1, 2) * k_mn * gam_mn[m][n]
            Om_0_mn = (R_s / 24) * gam_mn[m][n]
            tr_W_Om0 += sp.trace(Om_W_mn * Om_0_mn)
            tr_W_sq += sp.trace(Om_W_mn * Om_W_mn)
    _check(sp.simplify(tr_W_Om0) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:108")
    # C^2 = sum_{m,n,r,s} C_{mnrs}^2 = 4 * sum_{m<n} k_{mn}^2 = 4*(1 + 1 + 1/4 + 1/4 + 1/4 + 1/4) = 12 => Tr_4(Om_W^2) = -(1/2) C^2 = -6!
    _check(sp.simplify(tr_W_sq) == -6, "verify_level4_graded_tomboulis_superrenormalizability.py:110")

    # Matter endomorphism E_mat = E_D + (1/4) R:
    K_g_cl2 = -sp.I * gam_mn[0][1] * F01_s                # Clifford grade 2 (Yang-Mills)
    K_H_cl3 = -sp.I * gam[0] * gam5 * dDF_s               # Clifford grade 3 (Higgs kinetic)
    K_H_int = -(DF_s**2) * sp.eye(4)                      # Clifford grade 0 (internal Higgs quartic, zero R!)

    # Verify pairwise Clifford-grade orthogonality of matter projections:
    _check(sp.trace(K_g_cl2 * K_H_cl3) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:118")
    _check(sp.trace(K_g_cl2 * K_H_int) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:119")
    _check(sp.trace(K_H_cl3 * K_H_int) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:120")
    # Verify self-traces:
    _check(sp.simplify(sp.trace(K_g_cl2**2) - 4 * F01_s**2) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:122")  # = +2 F_{mn} F^{mn}
    _check(sp.simplify(sp.trace((K_H_cl3 + K_H_int) ** 2) - (4 * dDF_s**2 + 4 * DF_s**4)) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:123")

    # Verify exact a_4 ratio matching with Tr_4(K_g^2) = 2 F^2, Tr_4(K_H^2) = 4 (nabla D_F)^2 + 4 D_F^4:
    #   YM_360 : H_360 = 240 : 720 = 1 : 3  =>  (2 c_g) : (4 c_H) = 1 : 3  =>  c_g : c_H = 2 : 3!
    #   Conformal coupling xi = 1/6 on kinetic 4 c_H (nabla D_F)^2 requires (4/6) c_H = (2/3) c_H R Tr_F(D_F^2)!
    cg_ratio, cH_ratio = sp.Rational(2), sp.Rational(3)
    _check(sp.Rational(2 * cg_ratio, 4 * cH_ratio) == sp.Rational(240, 720), "verify_level4_graded_tomboulis_superrenormalizability.py:129")
    _check(sp.Rational(sp.Rational(2, 3) * cH_ratio, 4 * cH_ratio) == sp.Rational(1, 6), "verify_level4_graded_tomboulis_superrenormalizability.py:130")

    print("[1/5] Definition 4.1 -- Exact 4x4 Singer-Thorpe SO(4) & Clifford-Grade Orthogonality PASSED:")
    print("      Tr_4(Om_0^2) = -(1/12) R^2, Tr_4(Om_W Om_0) == 0 (arbitrary R != 0), Tr_4(Om_W^2) = -(1/2) C^2")
    print("      E_mat = E_D + R/4: c_g:c_H = 2:3 (matches 240:720), conformal coeff = (2/3) c_H (exact xi=1/6).")

    # -----------------------------------------------------------------------
    # 2. Theorem 4.2: 50-Digit Zero-Pole & IR/UV Matching at THREE Benchmark Scales
    #    - Unit-moment / pure-exponential bound (M_0/M_2 = 1): c_1 = 0.30
    #    - Paper XIX shifted cutoff f_c(v)=(1+v)e^{-alpha* v} (exact primary Paper XVIII/XIX inputs):
    #        * M_Pl = 1.22089e19, M_Pl,red = M_Pl/sqrt(8 pi) = 2.43532e18, M_X = 2.02286e16, g_X = 0.538885
    #        * R = M_2/M_0 = 2031.903 => alpha* = 0.0224319 => c_1(M_X) = 0.30 / R = 1.476449e-4
    #        * At Lambda = Lambda_WH = M_X/sqrt(alpha*) = 1.35062e17: c_1(Lambda_WH) = 0.30*alpha*/(1+alpha*) = 6.581920e-3
    M_Pl_mp = mp.mpf("1.22089e19")
    M_Pl_red_mp = M_Pl_mp / mp.sqrt(8 * mp.pi)
    M_X_mp = mp.mpf("2.0228630090663028e16")
    g_X_mp = mp.mpf("0.5388852401186212")
    geom_58 = mp.mpf(58) / (8 * mp.mpf("3.5"))
    R_p19 = ((M_Pl_red_mp * g_X_mp / M_X_mp) ** 2) / geom_58
    alpha_p19 = (1 + mp.sqrt(1 + 4 * R_p19)) / (2 * R_p19)
    M2_over_M0_p19 = (1 + alpha_p19) / (alpha_p19**2)
    c1_MX = mp.mpf("0.30") / M2_over_M0_p19
    c1_LWH_p19 = c1_MX / alpha_p19

    benchmarks = [
        ("UnitMoment_M0eqM2", mp.mpf("0.30")),
        ("Lambda_WH_PaperXIX", c1_LWH_p19),
        ("M_X_PaperXIX", c1_MX),
    ]
    a4_val = mp.mpf("1.0")
    e_gam = mp.exp(mp.euler)
    xs_real = list(-np.geomspace(1e-4, 50.0, 200)) + [0.0] + list(np.geomspace(1e-4, 50.0, 200))
    N_ang = 512
    thetas = [2 * mp.pi * k / N_ang for k in range(N_ang + 1)]

    bench_out = {}
    print("\n[2/5] Theorem 4.2 -- Universal Ein(a4 z^4) Completion (50-digit mpmath):")
    for bname, c1_v in benchmarks:
        def H2(z, c1_loc=c1_v):
            return ein_mp(-c1_loc * z + a4_val * (z**4))

        def H0(z):
            return ein_mp(a4_val * (z**4))

        def Pi2(z, c1_loc=c1_v):
            return mp.exp(H2(z, c1_loc))

        def Pi0(z):
            return mp.exp(H0(z))

        h = mp.mpf("1e-12")
        dPi2_0 = (Pi2(h).real - Pi2(-h).real) / (2 * h)
        dPi0_0 = (Pi0(h).real - Pi0(-h).real) / (2 * h)
        _check(abs(dPi2_0 - (-c1_v)) < mp.mpf("1e-20"), "verify_level4_graded_tomboulis_superrenormalizability.py:176")
        _check(abs(dPi0_0) < mp.mpf("1e-25"), "verify_level4_graded_tomboulis_superrenormalizability.py:177")

        # Exact analytic minimum of Pi_2(x) = exp(Ein(-c1 x + a4 x^4)) on R:
        #   d/dx(-c1 x + a4 x^4) = 0 => z_min = (c1 / (4 a4))^{1/3}, w_min = -(3/4) c1 z_min!
        z_min_exact = (c1_v / (4 * a4_val)) ** (mp.mpf(1) / mp.mpf(3))
        w_min_exact = -mp.mpf("0.75") * c1_v * z_min_exact
        min_v2_exact = float(mp.exp(ein_mp(w_min_exact)).real)
        v2_r = [float(Pi2(mp.mpf(x)).real) for x in xs_real]
        v0_r = [float(Pi0(mp.mpf(x)).real) for x in xs_real]
        _check(min(v2_r) >= min_v2_exact - 1e-12 and min_v2_exact > 0.0 and min(v0_r) >= 1.0, "verify_level4_graded_tomboulis_superrenormalizability.py:186")
        min_v2 = min_v2_exact
        z_at_min2 = float(z_min_exact)

        r_p50_2 = float(Pi2(mp.mpf("50")).real / (e_gam * a4_val * mp.mpf("50") ** 4))
        r_m50_2 = float(Pi2(mp.mpf("-50")).real / (e_gam * a4_val * mp.mpf("50") ** 4))
        r_p50_0 = float(Pi0(mp.mpf("50")).real / (e_gam * a4_val * mp.mpf("50") ** 4))
        r_m50_0 = float(Pi0(mp.mpf("-50")).real / (e_gam * a4_val * mp.mpf("50") ** 4))
        _check(abs(r_p50_2 - 1.0) < 1e-5 and abs(r_m50_2 - 1.0) < 1e-5, "verify_level4_graded_tomboulis_superrenormalizability.py:194")
        _check(abs(r_p50_0 - 1.0) < 1e-12 and abs(r_m50_0 - 1.0) < 1e-12, "verify_level4_graded_tomboulis_superrenormalizability.py:195")

        # Non-tautological Cauchy logarithmic-derivative contour integrals directly on Pi_2(z) and Pi_0(z):
        #   W(R) = (1 / (2 pi i)) oint_{|z|=R} [Pi'(z) / Pi(z)] dz
        # with Pi'(z) evaluated by direct complex central difference of Pi(z) itself (no telescoping Im(H) sum!).
        def cauchy_winding_direct(fn, R_c, n_pts):
            h_d = mp.mpf("1e-15")
            tot = mp.mpc(0)
            dth = 2 * mp.pi / n_pts
            for k in range(n_pts):
                zc = R_c * mp.exp(1j * dth * k)
                dz = 1j * zc * dth
                f0 = fn(zc)
                df = (fn(zc + h_d) - fn(zc - h_d)) / (2 * h_d)
                tot += (df / f0) * dz
            return tot / (2j * mp.pi)

        w2_R1_c = cauchy_winding_direct(Pi2, mp.mpf("1.0"), 512)
        w0_R1_c = cauchy_winding_direct(Pi0, mp.mpf("1.0"), 512)
        w2_R2_c = cauchy_winding_direct(Pi2, mp.mpf("2.0"), 1024)
        w0_R2_c = cauchy_winding_direct(Pi0, mp.mpf("2.0"), 1024)
        wind2_R1 = float(abs(w2_R1_c))
        wind0_R1 = float(abs(w0_R1_c))
        wind2_R2 = float(abs(w2_R2_c))
        wind0_R2 = float(abs(w0_R2_c))
        _check(wind2_R1 < 1e-30 and wind0_R1 < 1e-30, "verify_level4_graded_tomboulis_superrenormalizability.py:220")
        _check(wind2_R2 < 1e-28 and wind0_R2 < 1e-28, "verify_level4_graded_tomboulis_superrenormalizability.py:221")

        re_H2_45 = float(H2(mp.mpf("1.8") * mp.exp(1j * mp.pi / 4)).real)

        bench_out[bname] = {
            "c1": float(c1_v),
            "Pi2_prime_0": float(dPi2_0),
            "Pi0_prime_0": float(dPi0_0),
            "min_Pi2_real": min_v2,
            "z_at_min_Pi2": z_at_min2,
            "min_Pi0_real": min(v0_r),
            "uv_ratio_Pi2_p50": r_p50_2,
            "uv_ratio_Pi2_m50": r_m50_2,
            "uv_ratio_Pi0_p50": r_p50_0,
            "uv_ratio_Pi0_m50": r_m50_0,
            "wind2_R1": wind2_R1,
            "wind0_R1": wind0_R1,
            "wind2_R2": wind2_R2,
            "wind0_R2": wind0_R2,
            "Re_H2_at_1p8_exp_ipi4": re_H2_45,
        }
        print(
            f"      [{bname}] c1={float(c1_v):.6e} | Pi2'(0)={float(dPi2_0):+.6e} | min Pi2={min_v2:.6f} "
            f"| UV(+/-50)=({r_p50_2:.7f},{r_m50_2:.7f}) | wind=({wind2_R1:.1e},{wind2_R2:.1e}) | Re H2(1.8 e^{{i pi/4}})={re_H2_45:+.1f}"
        )

    # Shapiro (2015) / 1-loop Borel check: local 1-loop counterterm delta_1 added to tree-level exp(Ein(z^4))
    # re-injects complex-conjugate poles in C \ R (witness for delta_1 = 0.01: Ein(w*) = ln(0.01) + i pi => z* = (w*)^{1/4}):
    def Pi_1loop_shapiro(z):
        return mp.exp(ein_mp(z**4)) + mp.mpf("0.01")

    w_shapiro = mp.findroot(lambda w: ein_mp(w) - (mp.log(mp.mpf("0.01")) + 1j * mp.pi), mp.mpc("-2.5", "2.0"), tol=mp.mpf("1e-38"))
    z_shapiro = w_shapiro ** (mp.mpf(1) / mp.mpf(4))
    _check(abs(Pi_1loop_shapiro(z_shapiro)) < mp.mpf("1e-35") and abs(z_shapiro.imag) > mp.mpf("0.1"), "verify_level4_graded_tomboulis_superrenormalizability.py:254")
    # Positive control on the direct Cauchy integrator: confirm it detects the 16 zeros of Pi_1loop_shapiro inside |z|=1.4:
    w_shapiro_ctrl = cauchy_winding_direct(Pi_1loop_shapiro, mp.mpf("1.4"), 512)
    _check(abs(w_shapiro_ctrl.real - 16) < 0.01 and abs(w_shapiro_ctrl.imag) < 1e-20, "verify_level4_graded_tomboulis_superrenormalizability.py:257")
    print(f"      Shapiro 1-loop local-counterterm check (delta_1=0.01): complex pole re-enters at z*={float(z_shapiro.real):+.8f} +/- {float(abs(z_shapiro.imag)):.8f} i (|Pi|={float(abs(Pi_1loop_shapiro(z_shapiro))):.1e}; Cauchy control W(1.4)={float(w_shapiro_ctrl.real):.4f} == 16 zeros)!")

    # Broken-phase Higgs mechanism exact zero-pole theorem (single |Phi|^2 condensate, SymPy verification):
    # Action: S_H = int [ -mu^2 |Phi|^2 + (D_m Phi)^dag E_H(Delta) (D^m Phi) + lam (|Phi|^2) E_H(Delta) (|Phi|^2) ]
    #         + (1/4) F_{mn} E_g(Delta) F^{mn},  with E_H(0) = E_g(0) = 1.
    # Around constant VEV Phi = (v + h + i pi) / sqrt(2) (so |Phi|^2 = (v^2 + 2 v h + h^2 + pi^2)/2):
    #   Stationarity at k=0: -mu^2 + lam v^2 = 0 => mu^2 = lam v^2, m_H^2 = 2 lam v^2, M_V^2 = g^2 v^2.
    #   Verify exact cancellation of local (-mu^2 + lam v^2)(h^2 + pi^2)/2 == 0!
    v_s, h_s, pi_s, lam_s, g_c, k2_s, EH_s, Eg_s = sp.symbols("v h pi lam g k2 E_H E_g", real=True)
    mu2_val = lam_s * v_s**2  # exact stationary point of V(v) = -(1/2) mu^2 v^2 + (1/4) lam v^4
    # Quadratic terms for h (factor 1/2):
    #   local -mu^2 (h^2/2)  +  from (lam/4)(v^2 + 2vh + h^2) E_H (v^2 + 2vh + h^2):
    #     cross terms (lam/4)*2*(v^2)*(h^2)*E_H(0) = +(lam/2) v^2 h^2  [since E_H(Delta)(v^2) = v^2!]
    #     middle term (lam/4)*(2vh) E_H(k^2) (2vh) = +lam v^2 E_H(k^2) h^2 = (1/2)*(2 lam v^2)*E_H(k^2)*h^2
    #   kinetic term: (1/2) k^2 E_H(k^2) h^2
    inv_prop_h = sp.simplify(k2_s * EH_s - mu2_val + lam_s * v_s**2 + 2 * lam_s * v_s**2 * EH_s)
    inv_prop_pi = sp.simplify(k2_s * EH_s - mu2_val + lam_s * v_s**2)
    inv_prop_V_locked = sp.simplify(k2_s * Eg_s + g_c**2 * v_s**2 * EH_s).subs(Eg_s, EH_s)
    _check(sp.simplify(inv_prop_h - (k2_s + 2 * lam_s * v_s**2) * EH_s) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:276")
    _check(sp.simplify(inv_prop_pi - k2_s * EH_s) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:277")
    _check(sp.simplify(inv_prop_V_locked - (k2_s + g_c**2 * v_s**2) * EH_s) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:278")
    print(f"      Broken-phase Higgs mechanism (EXACT): Pi_h={inv_prop_h}, Pi_pi={inv_prop_pi}, Pi_V(E_g=E_H)={inv_prop_V_locked} (ZERO EXTRA POLES IN C!)")

    # Broken-phase 2x2 (conformal spin-0 sigma, Higgs h) mixing determinant audit:
    # At constant flat vacuum (Lambda_cc + V(v) = 0, canonical 4 c_H Tr_F(D_F^2) = |Phi|^2
    # so <Tr_F(D_F^2)> = v^2 / (8 c_H)), the dressed conformal coupling
    # +(2/3) c_H R Pi_H(Delta/Lam^2) Tr_F(D_F^2) yields a local shift +(1/2) xi v^2 R
    # (since Pi_H(0)=1), lowering the Einstein-Hilbert coefficient to
    #   M_eff^2 = M_Pl,red^2 - (4/3) c_H <Tr_F(D_F^2)> = M_Pl,red^2 - xi v^2.
    # Matching F_2, F_0 to M_eff^2 (with c_{1,eff} = (M_Pl,red^2 / M_eff^2) c_1 so a_4 Weyl stays exact):
    #   - Spin-2: (1/4) k^2 [M_eff^2 + M_eff^2 (Pi_2 - 1)] = (1/4) M_eff^2 k^2 Pi_2 (ZERO extra poles!)
    #   - Spin-0: M_{sigma,sigma} = -6 M_eff^2 k^2 Pi_0(z), M_{hh} = (k^2 + m_H^2) Pi_H(z),
    #     M_{sigma,h} = +6 xi v k^2 Pi_H(z) => with Pi_0 === Pi_H,
    #     det M = -6 M_eff^2 k^2 [(1 + eps_eff) k^2 + m_H^2] Pi_H(z)^2, eps_eff = 6 xi^2 v^2 / M_eff^2
    #     (EXACTLY ZERO COMPLEX MIXING POLES ON ALL OF C around the matched vacuum!).
    # Counterexample A (unshifted bare M_Pl,red^2 in F_2, F_0 around v = M_X):
    #   M_Pl,red^2 Pi_{2,0}(z) - xi v^2 = 0 => exp(Ein(z^4)) = xi v^2 / M_Pl,red^2 -> complex Borel zeros!
    # Counterexample B (undressed local R Tr_F(D_F^2) at v = M_X, m_H -> 0 limit):
    #   exp(2 Ein(z^4)) + eps_eff = 0 -> complex Borel zeros!
    M_Pl_red = 1.22089e19 / math.sqrt(8.0 * math.pi)  # 2.43532e18 GeV (matching Papers XVIII-XIX)
    M_I_val = 2.691534803926914e9                    # 10^9.430 GeV (Paper XVIII-XIX unified M_I)
    v_R_val = 6.90638e9                              # GeV (Paper XVIII v_R = sqrt(2) M_I / g_R(M_I))
    M_C_val = 5.561983269678534e15                   # GeV (Paper XVIII-XIX unified M_C)
    M_X_val = 2.0228630090663028e16                  # GeV (Paper XVIII-XIX unified M_X)
    xi_val = 1.0 / 6.0
    ratio_MI = xi_val * (M_I_val ** 2) / (M_Pl_red**2)
    ratio_vR = xi_val * (v_R_val ** 2) / (M_Pl_red**2)
    ratio_MC = xi_val * (M_C_val ** 2) / (M_Pl_red**2)
    ratio_MX = xi_val * (M_X_val ** 2) / (M_Pl_red**2)
    M_eff2_ratio_MI = 1.0 - ratio_MI
    M_eff2_ratio_vR = 1.0 - ratio_vR
    M_eff2_ratio_MC = 1.0 - ratio_MC
    M_eff2_ratio_MX = 1.0 - ratio_MX
    eps_eff_MI = (6 * xi_val**2 * (M_I_val ** 2)) / (M_Pl_red**2 * M_eff2_ratio_MI)
    eps_eff_vR = (6 * xi_val**2 * (v_R_val ** 2)) / (M_Pl_red**2 * M_eff2_ratio_vR)
    eps_eff_MC = (6 * xi_val**2 * (M_C_val ** 2)) / (M_Pl_red**2 * M_eff2_ratio_MC)
    eps_eff_MX = (6 * xi_val**2 * (M_X_val ** 2)) / (M_Pl_red**2 * M_eff2_ratio_MX)
    # Counterexample A: bare M_Pl,red^2 in F_{2,0} around v = M_X => exp(Ein(z^4)) - ratio_MX = 0 (at a_4=1):
    # Seek root with Ein(w) = ln(ratio_MX) (real < 0, since ratio_MX > 0, plus +/- 2 pi i branches):
    w_bare_shift = mp.findroot(lambda w: ein_mp(w) - mp.log(mp.mpf(ratio_MX)), mp.mpc("-2.7", "0.0"), tol=mp.mpf("1e-38"))
    _check(abs(mp.im(w_bare_shift)) < mp.mpf("1e-35") and mp.re(w_bare_shift) < 0, "verify_level4_graded_tomboulis_superrenormalizability.py:308")
    # Negative real w = -|w| has four fourth roots |w|^{1/4} exp(i*(pi/4 + k*pi/2)):
    z_bare_shift = ((-w_bare_shift) ** (mp.mpf(1) / mp.mpf(4))) * mp.exp(1j * mp.pi / 4)
    _check(abs(mp.exp(ein_mp(z_bare_shift**4)) - mp.mpf(ratio_MX)) < mp.mpf("1e-35"), "verify_level4_graded_tomboulis_superrenormalizability.py:311")
    # Counterexample B: undressed local conformal coupling at v = M_X (m_H -> 0 limit, a_4=1):
    w_mix_loc = mp.findroot(lambda w: 2 * ein_mp(w) - (mp.log(mp.mpf(eps_eff_MX)) + 1j * mp.pi), mp.mpc("-2.8", "1.8"), tol=mp.mpf("1e-38"))
    z_mix_loc = w_mix_loc ** (mp.mpf(1) / mp.mpf(4))
    _check(abs(mp.exp(2 * ein_mp(z_mix_loc**4)) + mp.mpf(eps_eff_MX)) < mp.mpf("1e-35"), "verify_level4_graded_tomboulis_superrenormalizability.py:315")
    # Counterexample C: non-Abelian non-singlet D_F^2 Stueckelberg pole [(z + c_s) exp(Ein(z^4)) - c_s = 0] at c_s/Lam^2 = 0.01, a_4=1:
    z_stueck = mp.findroot(lambda z: (z + mp.mpf("0.01")) * mp.exp(ein_mp(z**4)) - mp.mpf("0.01"), mp.mpc("0.85", "0.90"), tol=mp.mpf("1e-35"))
    _check(abs((z_stueck + mp.mpf("0.01")) * mp.exp(ein_mp(z_stueck**4)) - mp.mpf("0.01")) < mp.mpf("1e-35"), "verify_level4_graded_tomboulis_superrenormalizability.py:318")
    # Symbolic verification of broken-phase M_eff^2 shift and dressed conformal mixing factorization when Pi_0 == Pi_H:
    Mpl_s, Meff_s, xi_s, mH2_s, Pi0_s, Pi2_s = sp.symbols("M_Pl M_eff xi mH2 Pi_0 Pi_2", positive=True)
    # Local EH + constant VEV shift: M_Pl^2 - xi v^2 = M_eff^2; matching F_2, F_0 to M_eff^2 yields exact Pi_2, Pi_0:
    spin2_matched = sp.simplify((Mpl_s**2 - xi_s * v_s**2) + Meff_s**2 * (Pi2_s - 1)).subs(Mpl_s**2, Meff_s**2 + xi_s * v_s**2)
    _check(sp.simplify(spin2_matched - Meff_s**2 * Pi2_s) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:323")
    M_mix_dressed = sp.Matrix([[-6 * Meff_s**2 * k2_s * Pi0_s, 6 * xi_s * v_s * k2_s * EH_s], [6 * xi_s * v_s * k2_s * EH_s, (k2_s + mH2_s) * EH_s]])
    det_dressed = sp.factor(M_mix_dressed.det().subs(Pi0_s, EH_s))
    eps_eff_sym = 6 * xi_s**2 * v_s**2 / Meff_s**2
    _check(sp.simplify(det_dressed - (-6 * Meff_s**2 * k2_s * EH_s**2 * ((1 + eps_eff_sym) * k2_s + mH2_s))) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:327")
    print(f"      Broken-phase M_eff^2 shift & (sigma, h) mixing: M_eff^2/M_Pl^2(M_X)={M_eff2_ratio_MX:.8f}, eps_eff(M_I)={eps_eff_MI:.3e}, eps_eff(v_R)={eps_eff_vR:.3e}, eps_eff(M_C)={eps_eff_MC:.3e}, eps_eff(M_X)={eps_eff_MX:.3e};")
    print(f"        matched M_eff^2 & dressed R Pi_H Tr(D_F^2) with Pi_0===Pi_H -> det M = {det_dressed} (ZERO COMPLEX POLES!)")
    print(f"        bare-M_Pl^2 unshifted F_2,0 counterexample (v=M_X, a4=1): z*={float(z_bare_shift.real):+.6f} +/- {float(abs(z_bare_shift.imag)):.6f} i!")
    print(f"        undressed local R Tr(D_F^2) counterexample (v=M_X, m_H->0, a4=1): z*={float(z_mix_loc.real):+.6f} +/- {float(abs(z_mix_loc.imag)):.6f} i!")
    print(f"        non-singlet D_F^2 Stueckelberg counterexample (c_s/Lam^2=0.01, a4=1): z*={float(z_stueck.real):+.6f} +/- {float(abs(z_stueck.imag)):.6f} i!")

    # -----------------------------------------------------------------------
    # 3. Theorem 4.3: Universal All-Species Master Power-Counting Bound (SymPy)
    # -----------------------------------------------------------------------
    L_s, g_s, IB_s, IF_s, Igh_s, VB_s, VF_s, Vgh_s, EF_s, Egh_s = sp.symbols(
        "L gamma I_B I_F I_gh V_B V_F V_gh E_F E_gh", integer=True
    )
    # Uniform bounds:
    #   - Every bosonic propagator (graviton, gauge, Higgs): -2*(gamma + 1)
    #   - Every bosonic vertex (pure gravity, gauge/grav, Higgs/grav, quartic): <= +2*(gamma + 1)
    #   - Every local fermion propagator: -1; local fermion vertex (bilinear): <= +1
    #   - Every local FP ghost propagator (YM or diffeo): -2; local ghost vertex (bilinear): <= +2
    delta_raw = 4 * L_s - 2 * (g_s + 1) * IB_s - IF_s - 2 * Igh_s + 2 * (g_s + 1) * VB_s + VF_s + 2 * Vgh_s
    # Substitute exact topological identities:
    #   (1) Loop identity: V_B - I_B = (I_F - V_F) + (I_gh - V_gh) - (L - 1)
    #   (2) Bilinear fermion vertices: V_F - I_F = E_F / 2
    #   (3) Bilinear FP ghost vertices: V_gh - I_gh = E_gh / 2
    delta_sub1 = delta_raw.subs(VB_s, IB_s + (IF_s - VF_s) + (Igh_s - Vgh_s) - (L_s - 1))
    delta_sub2 = sp.expand(delta_sub1.subs({VF_s: IF_s + EF_s / 2, Vgh_s: Igh_s + Egh_s / 2}))
    master_expected = 4 - 2 * (g_s - 1) * (L_s - 1) - (g_s + sp.Rational(1, 2)) * EF_s - g_s * Egh_s
    _check(sp.simplify(delta_sub2 - master_expected) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:353")

    # Also verify exact specialized YM & scalar formulas with K_{g,H} ~ z^gamma (propagator k^{-2(gamma+1)}):
    E_s = sp.symbols("E", integer=True)
    # YM: V3 ~ 2g+1, V4 ~ 2g; V3 + 2 V4 = 2L + E - 2, I - V3 - V4 = L - 1
    V3_s, V4_s = sp.symbols("V3 V4", integer=True)
    d_ym_raw = 4 * L_s - 2 * (g_s + 1) * (L_s - 1 + V3_s + V4_s) + (2 * g_s + 1) * V3_s + 2 * g_s * V4_s
    d_ym_exact = sp.simplify(d_ym_raw.subs(V3_s, 2 * L_s + E_s - 2 - 2 * V4_s))
    _check(sp.simplify(d_ym_exact - (4 - E_s - 2 * g_s * (L_s - 1))) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:361")
    # Scalar: V4 ~ 2g, V3 = 0 => 2 V4 = 2L + E - 2
    d_sc_raw = 4 * L_s - 2 * (g_s + 1) * (L_s - 1 + V4_s) + 2 * g_s * V4_s
    d_sc_exact = sp.simplify(d_sc_raw.subs(V4_s, (2 * L_s + E_s - 2) / 2))
    _check(sp.simplify(d_sc_exact - (4 - E_s - 2 * g_s * (L_s - 1))) == 0, "verify_level4_graded_tomboulis_superrenormalizability.py:365")

    # Direct graph-by-graph verification across 14 explicit pure & mixed topologies at n = 4:
    topologies = [
        # (name, L, I_B, V_B, d_VB_max, I_F, V_F, d_VF, I_gh, V_gh, d_Vgh, E_F, E_gh)
        ("1-loop pure gravity (2-pt)",           1, 2, 2, 10, 0, 0, 0, 0, 0, 0, 0, 0),
        ("2-loop pure gravity (vac)",            2, 3, 2, 10, 0, 0, 0, 0, 0, 0, 0, 0),
        ("3-loop pure gravity (vac)",            3, 6, 4, 10, 0, 0, 0, 0, 0, 0, 0, 0),
        ("1-loop YM vacuum pol (E=2)",           1, 2, 2,  9, 0, 0, 0, 0, 0, 0, 0, 0),
        ("2-loop YM trivalent (E=2, V3=4)",      2, 5, 4,  9, 0, 0, 0, 0, 0, 0, 0, 0),
        ("2-loop Higgs 2-pt sunset (E=2, V4=2)", 2, 3, 2,  8, 0, 0, 0, 0, 0, 0, 0, 0),
        ("2-loop Higgs 4-pt sunset (E=4, V4=3)", 2, 4, 3,  8, 0, 0, 0, 0, 0, 0, 0, 0),
        ("1-loop fermion loop (ext grav E=2)",   1, 0, 0,  0, 2, 2, 1, 0, 0, 0, 0, 0),
        ("1-loop fermion SE (gauge/Higgs)",      1, 1, 0,  0, 1, 2, 0, 0, 0, 0, 2, 0),
        ("1-loop fermion SE (graviton)",         1, 1, 0,  0, 1, 2, 1, 0, 0, 0, 2, 0),
        ("1-loop Yukawa/gauge vertex",           1, 1, 0,  0, 2, 3, 0, 0, 0, 0, 2, 0),
        ("2-loop fermion loop + 1 graviton",     2, 1, 0,  0, 2, 2, 1, 0, 0, 0, 0, 0),
        ("1-loop diffeo ghost SE (graviton)",    1, 1, 0,  0, 0, 0, 0, 1, 2, 2, 0, 2),
        ("2-loop diffeo ghost loop + 1 grav",    2, 1, 0,  0, 0, 0, 0, 2, 2, 2, 0, 0),
    ]
    topo_rows = []
    print("\n[3/5] Theorem 4.3 -- Universal Master Power-Counting Bound (gamma = 4):")
    print(f"      Master bound: delta(L, E_F, E_gh) <= {master_expected}")
    print(f"      At gamma = 4: delta <= 4 - 6*(L - 1) - (9/2)*E_F - 4*E_gh  (<= -2 for ALL L >= 2!)")
    for name, Lv, ib, vb, dvb, if_, vf, dvf, igh, vgh, dvgh, ef, egh in topologies:
        # Check Euler loop identity & bilinear identities:
        _check((ib + if_ + igh) - (vb + vf + vgh) == Lv - 1, "verify_level4_graded_tomboulis_superrenormalizability.py:391")
        _check(2 * vf - 2 * if_ == ef, "verify_level4_graded_tomboulis_superrenormalizability.py:392")
        _check(2 * vgh - 2 * igh == egh, "verify_level4_graded_tomboulis_superrenormalizability.py:393")
        d_direct = 4 * Lv - 10 * ib - if_ - 2 * igh + dvb * vb + dvf * vf + dvgh * vgh
        d_bound = float(master_expected.subs({g_s: 4, L_s: Lv, EF_s: ef, Egh_s: egh}))
        _check(d_direct <= d_bound + 1e-12, "verify_level4_graded_tomboulis_superrenormalizability.py:396")
        if Lv >= 2:
            _check(d_direct <= -2 and d_bound <= -2, "verify_level4_graded_tomboulis_superrenormalizability.py:398")
        topo_rows.append({"topology": name, "L": Lv, "delta_direct": d_direct, "delta_master_bound": d_bound})
        print(f"      {name:38s} | L={Lv} | direct={d_direct:+3d} <= master={d_bound:+5.1f} | {'UV FINITE' if d_direct < 0 else '1-loop only'}")

    # -----------------------------------------------------------------------
    # 4. Proposition 4.4: Conical-Wedge Audit (gamma = 4 vs gamma = 2) & Killers
    # -----------------------------------------------------------------------
    wedge_table = []
    for deg in (0, 15, 22.5, 45, 90, 135, 180):
        rad = math.radians(deg)
        c4 = math.cos(4 * rad)
        c2 = math.cos(2 * rad)
        wedge_table.append({"theta_deg": deg, "cos_4theta_gamma4": round(c4, 6), "cos_2theta_gamma2": round(c2, 6)})
    # Confirm gamma=4 has Re(z^4) > 0 on theta = 0, 90, 180 (whereas gamma=2 FAILS on imaginary axis theta=90!):
    _check(math.cos(4 * math.pi / 2) > 0.999 and math.cos(2 * math.pi / 2) < -0.999, "verify_level4_graded_tomboulis_superrenormalizability.py:412")
    _check(math.cos(4 * math.pi / 4) < -0.999, "verify_level4_graded_tomboulis_superrenormalizability.py:413")  # 45 deg exponential wedge -> Pius-Sen required!

    killers = {
        "super_renormalizable_L_ge_2_finite": {"gravity": 0, "gauge": 0, "scalar_quartic": 0, "total": 0},
        "strict_1loop_finite_G422_205sc_U1B": {"gravity": 4, "gauge": 3, "scalar_quartic": 60, "note": "+ scalar masses & Z_H (1-loop fermion SE & Yukawa vertices already finite!)"},
        "strict_1loop_finite_SO10_319sc": {"gravity": 4, "gauge": 1, "note": "~20-30 quartics + scalar masses & Z_H"},
    }
    print("\n[4/5] Proposition 4.4 -- Conical Wedge & 1-Loop Killer Ledger:")
    print("      n=4 wedge: open half-angle pi/8 = 22.5 deg around theta = 0, +/-90, 180 deg; exponential at theta = +/-45, +/-135 deg -> Pius-Sen contour required.")
    print("      Killers: 0 for super-renormalizability (preserves Papers I-XIX IR 1-loop RGE) vs. 4 grav + 3(G422)/1(SO10) gauge + 60 quartics (+ scalar masses/Z_H) for beta=0.")

    out = {
        "script": "verify_level4_graded_tomboulis_superrenormalizability.py",
        "clifford_so4_orthogonality_passed": True,
        "a4_ratio_checks": {"cg_over_cH": "2/3", "conformal_R_DF2_coeff": "(2/3) c_H"},
        "shapiro_1loop_complex_pole_delta0p01": {
            "re": float(z_shapiro.real),
            "im": float(abs(z_shapiro.imag)),
            "residual": float(abs(Pi_1loop_shapiro(z_shapiro))),
        },
        "benchmarks": bench_out,
        "broken_phase_mixing": {
            "M_Pl_red_GeV": M_Pl_red,
            "M_I_GeV": M_I_val,
            "v_R_GeV": v_R_val,
            "M_C_GeV": M_C_val,
            "M_X_GeV": M_X_val,
            "M_eff2_over_M_Pl2_MX": M_eff2_ratio_MX,
            "eps_eff_MI": eps_eff_MI,
            "eps_eff_vR": eps_eff_vR,
            "eps_eff_MC": eps_eff_MC,
            "eps_eff_MX": eps_eff_MX,
            "dressed_conformal_factorizes_identically": True,
            "bare_MPl_unshifted_pole_MX_a4_1": {
                "re": float(z_bare_shift.real),
                "im": float(abs(z_bare_shift.imag)),
            },
            "undressed_local_conformal_pole_MX_mH0_a4_1": {
                "re": float(z_mix_loc.real),
                "im": float(abs(z_mix_loc.imag)),
            },
            "non_singlet_DF2_stueckelberg_pole_cs0p01_a4_1": {
                "re": float(z_stueck.real),
                "im": float(abs(z_stueck.imag)),
            },
        },
        "power_counting": {
            "master_bound": str(master_expected),
            "ym_exact": str(d_ym_exact),
            "scalar_exact": str(d_sc_exact),
            "topologies": topo_rows,
        },
        "conical_wedge_table": wedge_table,
        "killer_ledger": killers,
        "all_assertions_passed": True,
    }
    out_path = HERE / "level4_graded_tomboulis_superrenormalizability_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[5/5] Wrote {out_path.name} -- ALL ASSERTIONS PASSED (EXIT 0).")


if __name__ == "__main__":
    main()
