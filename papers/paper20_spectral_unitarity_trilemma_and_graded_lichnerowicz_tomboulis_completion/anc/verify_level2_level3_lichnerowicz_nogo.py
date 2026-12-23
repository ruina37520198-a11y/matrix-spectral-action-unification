#!/usr/bin/env python3
"""
Paper XX Ancillary Verification Script 2:
Exact 4D Euclidean Dirac-Lichnerowicz Projection, Gilkey a_4 Verification,
Level 2 No-Go (2-Term Lichnerowicz Higgs Ghost & Gauge Annihilation), and
Level 3 No-Go (3-Term Lichnerowicz Real-Axis Rescue vs. Picard-Borel Complex Gauge Poles).

Verifies Section 3 (Theorems 3.1 and 3.2).
Run under: PYTHONHASHSEED=0 python3 -B anc/verify_level2_level3_lichnerowicz_nogo.py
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


def adaptive_winding(func, R_val, n_init=256, max_darg=0.25, max_depth=14):
    """Adaptive bisection argument-principle integrator with guaranteed |d arg| < max_darg."""
    R_mp = mp.mpf(R_val)
    ts = [2 * mp.pi * k / n_init for k in range(n_init + 1)]
    vs = [func(R_mp * mp.exp(1j * t)) for t in ts]

    def refine(t0, v0, t1, v1, depth):
        d = float(mp.arg(v1 / v0))
        if abs(d) <= max_darg:
            return d, abs(d), 1
        _check(depth < max_depth, f"Exceeded max_depth={max_depth} near t={float(t0):.6f} on R={R_val} (root on circle?)")
        tm = (t0 + t1) / 2
        vm = func(R_mp * mp.exp(1j * tm))
        dL, mL, cL = refine(t0, v0, tm, vm, depth + 1)
        dR, mR, cR = refine(tm, vm, t1, v1, depth + 1)
        return dL + dR, max(mL, mR), cL + cR

    total_darg = 0.0
    max_step = 0.0
    n_evals = 0
    for k in range(n_init):
        d, m, c = refine(ts[k], vs[k], ts[k + 1], vs[k + 1], 0)
        total_darg += d
        max_step = max(max_step, m)
        n_evals += c
    w_exact = total_darg / (2 * math.pi)
    _check(abs(w_exact - round(w_exact)) < 1e-6 and max_step <= max_darg, "verify_level2_level3_lichnerowicz_nogo.py:73")
    return round(w_exact), max_step, n_evals


def main():
    print("=" * 86)
    print("PAPER XX SCRIPT 2: LEVEL 2 & LEVEL 3 LICHNEROWICZ NO-GO VERIFICATION")
    print("=" * 86)

    # -----------------------------------------------------------------------
    # 1. Exact 4x4 Euclidean Clifford Algebra & Lichnerowicz Traces
    # -----------------------------------------------------------------------
    s0 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    def kron(A, B):
        return sp.kronecker_product(A, B)

    gam = [kron(s1, s0), kron(s2, s1), kron(s2, s2), kron(s2, s3)]
    gam5 = gam[0] * gam[1] * gam[2] * gam[3]
    _check(gam5 * gam5 == sp.eye(4) and gam5.H == gam5, "verify_level2_level3_lichnerowicz_nogo.py:95")
    for mu in range(4):
        _check(gam[mu].H == gam[mu], "verify_level2_level3_lichnerowicz_nogo.py:97")
        _check(gam[mu] * gam5 + gam5 * gam[mu] == sp.zeros(4, 4), "verify_level2_level3_lichnerowicz_nogo.py:98")
        for nu in range(4):
            _check(gam[mu] * gam[nu] + gam[nu] * gam[mu] == 2 * (1 if mu == nu else 0) * sp.eye(4), "verify_level2_level3_lichnerowicz_nogo.py:100")

    gam_mn = [[sp.Rational(1, 2) * (gam[m] * gam[n] - gam[n] * gam[m]) for n in range(4)] for m in range(4)]
    for m in range(4):
        for n in range(4):
            for r in range(4):
                for s in range(4):
                    tr_v = sp.trace(gam_mn[m][n] * gam_mn[r][s])
                    exp_v = -4 * ((1 if m == r else 0) * (1 if n == s else 0) - (1 if m == s else 0) * (1 if n == r else 0))
                    _check(tr_v == exp_v, "verify_level2_level3_lichnerowicz_nogo.py:109")

    R_s, C2_s, E4_s, DF_s, dDF_s, F01_s = sp.symbols("R C2 E4 DF dDF F01", real=True)
    # D = i gam^mu nabla_mu + gam5 D_F => D^2 = Delta_D - E_D with Hermitian E_D:
    # For F_{01} = -F_{10} (so F_{mn} F^{mn} = 2 F01^2) and nabla_0 D_F = dDF (so (nabla D_F)^2 = dDF^2):
    ED_full = (
        -sp.Rational(1, 4) * R_s * sp.eye(4)
        - DF_s**2 * sp.eye(4)
        - sp.I * gam_mn[0][1] * F01_s
        - sp.I * gam[0] * gam5 * dDF_s
    )
    _check(sp.simplify(ED_full.H - ED_full) == sp.zeros(4, 4), "verify_level2_level3_lichnerowicz_nogo.py:120")
    tr_ED2 = sp.expand(sp.trace(ED_full * ED_full))
    tr_R_ED = sp.expand(sp.trace(R_s * ED_full))
    _check(sp.simplify(tr_ED2 - (sp.Rational(1, 4) * R_s**2 + 2 * R_s * DF_s**2 + 4 * DF_s**4 + 4 * F01_s**2 + 4 * dDF_s**2)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:123")
    _check(sp.simplify(tr_R_ED - (-R_s**2 - 4 * R_s * DF_s**2)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:124")

    # Bundle curvature Omega_{mn} = (1/4) R_{mnab} gam^{ab} - i F_{mn} I_4:
    # Check spin-gauge cross trace vanishes identically:
    for m in range(4):
        for n in range(4):
            _check(sp.trace(gam_mn[m][n] * sp.eye(4)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:130")
    Om01_g = -sp.I * F01_s * sp.eye(4)
    tr_Om2_g = sp.simplify(2 * sp.trace(Om01_g * Om01_g))  # = -8 F01^2 = -4 F_{mn} F^{mn}
    _check(tr_Om2_g == -8 * F01_s**2, "verify_level2_level3_lichnerowicz_nogo.py:133")

    # 4D curvature identities:
    Ric2_expr = sp.Rational(1, 2) * (C2_s - E4_s) + sp.Rational(1, 3) * R_s**2
    Riem2_expr = 2 * C2_s - E4_s + sp.Rational(1, 3) * R_s**2
    # Tr_4(Omega_spin^2) = -(1/2) Riem^2 = -C2 + (1/2) E4 - (1/6) R^2
    tr_Om2_spin = sp.expand(-sp.Rational(1, 2) * Riem2_expr)
    _check(tr_Om2_spin == -C2_s + sp.Rational(1, 2) * E4_s - sp.Rational(1, 6) * R_s**2, "verify_level2_level3_lichnerowicz_nogo.py:140")

    # Exact Gilkey 360 * a_4(D^2):
    grav_360 = sp.expand(
        60 * (-R_s**2)
        + 180 * (sp.Rational(1, 4) * R_s**2)
        + 30 * tr_Om2_spin
        + 4 * (5 * R_s**2 - 2 * Ric2_expr + 2 * Riem2_expr)
    )
    alpha_C = int(sp.simplify(grav_360.coeff(C2_s)))
    alpha_E = int(sp.simplify(grav_360.coeff(E4_s)))
    alpha_R = int(sp.simplify(grav_360.coeff(R_s, 2)))
    _check(alpha_C == -18 and alpha_E == 11 and alpha_R == 0, "verify_level2_level3_lichnerowicz_nogo.py:152")
    xi_exact = sp.Rational(60 * (-4) + 180 * 2, 180 * 4)
    ym_360 = 180 * 2 + 30 * (-4)
    _check(xi_exact == sp.Rational(1, 6) and ym_360 == 240, "verify_level2_level3_lichnerowicz_nogo.py:155")

    print("[1/4] Exact 4x4 Euclidean Dirac-Lichnerowicz & Gilkey a_4 verification PASSED:")
    print(f"      alpha_C={alpha_C}, alpha_E={alpha_E}, alpha_R={alpha_R}, xi={xi_exact}, YM_360={ym_360} (240/360 = 2/3)")

    # -----------------------------------------------------------------------
    # 2. Theorem 3.1: Level 2 (2-Term Lichnerowicz) No-Go
    # -----------------------------------------------------------------------
    M_EO = sp.Matrix([[0, -1], [sp.Rational(1, 4), -sp.Rational(1, 6)]])
    det_EO = M_EO.det()
    _check(det_EO == sp.Rational(1, 4), "verify_level2_level3_lichnerowicz_nogo.py:165")
    F2_s, F0_s, A_s, B_s = sp.symbols("F2 F0 A B", positive=True)
    FE_2, FOm_2 = [sp.simplify(v) for v in (M_EO.inv() * sp.Matrix([F2_s, F0_s]))]
    _check(sp.simplify(FE_2 - (4 * F0_s - sp.Rational(2, 3) * F2_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:168")
    _check(sp.simplify(FOm_2 - (-F2_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:169")

    FE_2_UV = sp.simplify(FE_2.subs({F2_s: A_s / 2, F0_s: -B_s / 6}))
    Fg_2 = sp.simplify(2 * FE_2 - 4 * FOm_2)
    Fg_2_UV = sp.simplify(Fg_2.subs({F2_s: A_s / 2, F0_s: -B_s / 6}))
    _check(sp.simplify(FE_2_UV - (-sp.Rational(1, 3) * A_s - sp.Rational(2, 3) * B_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:174")
    _check(sp.simplify(Fg_2_UV - sp.Rational(4, 3) * (A_s - B_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:175")
    _check(Fg_2_UV.subs(B_s, A_s) == 0, "verify_level2_level3_lichnerowicz_nogo.py:176")

    # Explicit numerical witness of the Level-2 real spacelike Higgs ghost zero!
    # With F_2(z) = (exp(Ein(-c1 z + z^4)) - 1)/(2 z) and F_0(z) = -(exp(Ein(z^4)) - 1)/(6 z):
    # At z = 0: F_E(0) = -(2/3) * (-c1/2) = +c1/3 = +0.10 > 0 (positive IR Higgs!)
    # At z -> +inf: F_E(z) ~ -e^gamma z^3 < 0 (negative UV Higgs!) -> MUST cross zero at z_H^* > 0!
    c1 = mp.mpf("0.30")

    def F2_tk(z):
        z = mp.mpc(z)
        if abs(z) < mp.mpf("1e-18"):
            return -c1 / 2
        return (mp.exp(ein_mp(-c1 * z + z**4)) - 1) / (2 * z)

    def F0_tk(z):
        z = mp.mpc(z)
        if abs(z) < mp.mpf("1e-18"):
            return mp.mpf(0)
        return -(mp.exp(ein_mp(z**4)) - 1) / (6 * z)

    def FE_level2(z):
        return 4 * F0_tk(z) - (mp.mpf(2) / mp.mpf(3)) * F2_tk(z)

    def Fg_level2(z):
        return 8 * F0_tk(z) + (mp.mpf(8) / mp.mpf(3)) * F2_tk(z)

    fe_0 = float(FE_level2(0).real)
    fe_5 = float(FE_level2(5).real)
    _check(abs(fe_0 - 0.10) < 1e-15 and fe_5 < -100.0, "verify_level2_level3_lichnerowicz_nogo.py:204")
    z_higgs_ghost = mp.findroot(lambda x: FE_level2(x).real, (mp.mpf("0.1"), mp.mpf("1.5")), solver="anderson")
    _check(abs(FE_level2(z_higgs_ghost)) < mp.mpf("1e-40") and float(z_higgs_ghost) > 0, "verify_level2_level3_lichnerowicz_nogo.py:206")
    # Verify F_gauge exact UV cancellation at A = B (drops from z^3 to wrong-sign constant -(4/3) e^{gamma_E} c_1 = -0.7124!):
    fg_0 = float(Fg_level2(0).real)
    fg_50 = float(Fg_level2(50).real)
    fg_uv_const_exact = float(-(mp.mpf(4) / mp.mpf(3)) * mp.exp(mp.euler) * c1)
    _check(abs(fg_0 - (-0.40)) < 1e-15 and abs(fg_50 - fg_uv_const_exact) < 1e-4, "verify_level2_level3_lichnerowicz_nogo.py:211")
    # Also verify exact Gilkey 1/360 dictionary (including pure-Laplacian +1/30 C^2 + 1/18 R^2):
    # F_E_gilkey(0) = 4*(0 - 1/18) - (2/3)*(-1/20 - 1/30) = -2/9 + 1/18 = -1/6 < 0 (already wrong sign in IR!)
    FE_gilkey_0 = 4 * (0 - sp.Rational(1, 18)) - sp.Rational(2, 3) * (-sp.Rational(1, 20) - sp.Rational(1, 30))
    _check(FE_gilkey_0 == -sp.Rational(1, 6), "verify_level2_level3_lichnerowicz_nogo.py:215")

    print("\n[2/4] Theorem 3.1 (Level 2 No-Go) PASSED:")
    print(f"      F_E = {FE_2}, F_Om = {FOm_2}; F_E^UV = {FE_2_UV} < 0 for ALL A>0, B>0!")
    print(f"      Pure 2-term IR->UV sign flip: F_E(0)=+{fe_0:.4f}, F_E(5)={fe_5:+.2f} => REAL SPACELIKE POLE at z_H*={float(z_higgs_ghost):.8f}!")
    print(f"      With pure-Laplacian a_4 (+1/30 C^2 + 1/18 R^2): F_E(0) = {FE_gilkey_0} < 0 (wrong sign already in IR!).")
    print(f"      Gauge obstruction at A=B: F_gauge(0)={fg_0:+.4f}, F_gauge(50)={fg_50:+.6f} -> exact wrong-sign UV const -(4/3)e^g c1={fg_uv_const_exact:+.6f}!")

    # -----------------------------------------------------------------------
    # 3. Theorem 3.2: Level 3 (3-Term Lichnerowicz) Exact Gilkey Dictionary vs. Picard-Borel
    # -----------------------------------------------------------------------
    # Exact 1/360 Gilkey dictionary including pure-Laplacian +(1/30) C^2 + (1/18) R^2:
    #   a_2 = -(1/3) R => kappa_0 = M_2 / (3 M_0) = 1/3 at M_0/M_2 = 1 (c_1 = 3/10)!
    #   F_2(z) = -F_Om(z) + 1/30 = (kappa_0 / (2 z)) * (exp(H_2(z)) - 1)
    #     => F_Om(z) = 1/30 - (1/(6 z)) * (exp(H_2(z)) - 1)   [exact F_Om(0) = 1/30 + 1/20 = 1/12 = 30/360!]
    #   F_E(z) = (1/2) exp(H_H(z))                            [exact F_E(0) = 1/2 = 180/360!]
    #   F_RE(z) = (1/4) F_E - (1/6) F_Om - F_0 + 1/18         [exact F_RE(0) = 1/8 - 1/72 + 1/18 = 1/6 = 60/360!]
    #   K_gauge(z) = 2 F_E - 4 F_Om = exp(H_H(z)) - 2/15 + (2/(3 z)) * (exp(H_2(z)) - 1)
    #     [exact K_gauge(0) = 1 - 2/15 - 1/5 = 2/3 = 240/360!]
    CE_s = sp.symbols("C_E", positive=True)
    FRE_3_UV = sp.simplify(sp.Rational(1, 4) * CE_s + sp.Rational(1, 6) * (A_s / 2) - (-B_s / 6))
    Fg_3_UV = sp.simplify(2 * CE_s + 4 * (A_s / 2))
    _check(sp.simplify(FRE_3_UV - (CE_s / 4 + A_s / 12 + B_s / 6)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:237")
    _check(sp.simplify(Fg_3_UV - (2 * CE_s + 2 * A_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:238")
    _check(sp.Rational(1, 30) + sp.Rational(1, 20) == sp.Rational(1, 12), "verify_level2_level3_lichnerowicz_nogo.py:239")
    _check(sp.Rational(1, 4) * sp.Rational(1, 2) - sp.Rational(1, 6) * sp.Rational(1, 12) + sp.Rational(1, 18) == sp.Rational(1, 6), "verify_level2_level3_lichnerowicz_nogo.py:240")
    _check(1 - sp.Rational(2, 15) - sp.Rational(1, 5) == sp.Rational(2, 3), "verify_level2_level3_lichnerowicz_nogo.py:241")

    # Also verify the conditional boundary of Theorems 3.1-3.2 (4-kernel unbroken escape):
    # If the pure-Laplacian a_4 term (1/30) C^2 + (1/18) R^2 is ALSO promoted to carry a 4th nonlocal
    # form factor F_curv(Delta/Lam^2), the 4x4 unbroken system becomes invertible WITHOUT splitting Omega:
    Fc_s, FE_s, FOm_s, FRE_s, F2_s, F0_s, Kg_s, KH_s, PiH_s = sp.symbols(
        "F_curv F_E F_Om F_RE F_2 F_0 K_g K_H Pi_H"
    )
    sol_4k = sp.solve(
        [
            sp.Eq(Fc_s / 30 - FOm_s, F2_s),
            sp.Eq(Fc_s / 18 + FE_s / 4 - FOm_s / 6 - FRE_s, F0_s),
            sp.Eq(2 * FE_s - 4 * FOm_s, Kg_s),
            sp.Eq(4 * FE_s, KH_s),
        ],
        [Fc_s, FE_s, FOm_s, FRE_s],
    )
    _check(sp.simplify(sol_4k[FE_s] - KH_s / 4) == 0, "verify_level2_level3_lichnerowicz_nogo.py:258")
    _check(sp.simplify(sol_4k[FOm_s] - (KH_s / 8 - Kg_s / 4)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:259")
    _check(sp.simplify(sol_4k[Fc_s] - (30 * F2_s + sp.Rational(15, 4) * KH_s - sp.Rational(15, 2) * Kg_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:260")
    _check(sp.simplify(sol_4k[FRE_s] - (-F0_s + sp.Rational(5, 3) * F2_s + KH_s / 4 - sp.Rational(3, 8) * Kg_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:261")
    # Verify exact z=0 Gilkey match (F_curv=1, F_E=1/2, F_Om=1/12, F_RE=1/6):
    z0_sub = {F2_s: -sp.Rational(1, 20), F0_s: 0, Kg_s: sp.Rational(2, 3), KH_s: 2}
    _check(all(
        sp.simplify(sol_4k[k].subs(z0_sub) - v) == 0
        for k, v in [(Fc_s, 1), (FE_s, sp.Rational(1, 2)), (FOm_s, sp.Rational(1, 12)), (FRE_s, sp.Rational(1, 6))]
    ), "verify_level2_level3_lichnerowicz_nogo.py:264")
    # However, in the broken phase (v != 0), R * F_RE * E_D fixes the conformal (sigma, h) mixing kernel
    # to 6*F_RE = (3/2)*Pi_H + 10*F_2 - 6*F_0 != Pi_H (mixing (Pi_2-1)/z and (Pi_0-1)/z into R*D_F^2):
    conf_factor_4k = sp.simplify(6 * sol_4k[FRE_s].subs({Kg_s: sp.Rational(2, 3) * PiH_s, KH_s: 2 * PiH_s}))
    _check(sp.simplify(conf_factor_4k - (sp.Rational(3, 2) * PiH_s + 10 * F2_s - 6 * F0_s)) == 0, "verify_level2_level3_lichnerowicz_nogo.py:271")

    # Also verify full 5-kernel Barvinsky-Vilkovisky freedom (F_C, F_R, F_E, F_Om, F_RE) without splitting Omega:
    FC_5, FR_5, Kconf_s = sp.symbols("F_C F_R K_conf")
    sol_5k = sp.solve(
        [
            sp.Eq(FC_5 - FOm_s, F2_s),
            sp.Eq(FR_5 + FE_s / 4 - FOm_s / 6 - FRE_s, F0_s),
            sp.Eq(2 * FE_s - 4 * FOm_s, Kg_s),
            sp.Eq(4 * FE_s, KH_s),
            sp.Eq(2 * FE_s - 4 * FRE_s, Kconf_s),
        ],
        [FC_5, FR_5, FE_s, FOm_s, FRE_s],
    )
    _check(len(sol_5k) == 5, "BV_5kernel_invertible")
    # Also verify exact parameter-free Level 2 z>0 inequality: F_E = 4 F_0 - (2/3) F_2 > 0 => Pi_0 = 1 - 6 z F_0 < (3 - Pi_2)/2
    z_sym, Pi2_sym, Pi0_sym = sp.symbols("z_pos Pi_2 Pi_0", positive=True)
    F2_from_Pi2 = (Pi2_sym - 1) / (2 * z_sym)
    F0_from_Pi0 = (1 - Pi0_sym) / (6 * z_sym)
    FE_from_Pi = sp.simplify(4 * F0_from_Pi0 - sp.Rational(2, 3) * F2_from_Pi2)
    _check(sp.simplify(FE_from_Pi - (3 - 2 * Pi0_sym - Pi2_sym) / (3 * z_sym)) == 0, "Level2_exact_Pi2_lt_3")

    kap0 = mp.mpf(1) / mp.mpf(3)  # Exact Gilkey normalization: M_2/(3 M_0) = 1/3 at c_1 = 3/10!

    def make_Kgauge_L3(same_exponent: bool):
        def Kg(z):
            z = mp.mpc(z)
            if abs(z) < mp.mpf("1e-18"):
                return mp.mpf(1) - mp.mpf(2) / mp.mpf(15) + 2 * kap0 * (-c1)  # = 2/3 EXACTLY
            hH = ein_mp(-c1 * z + z**4) if same_exponent else ein_mp(z**4)
            h2 = ein_mp(-c1 * z + z**4)
            return mp.exp(hH) - mp.mpf(2) / mp.mpf(15) + (2 * kap0 / z) * (mp.exp(h2) - 1)
        return Kg

    xs_real = list(-np.geomspace(1e-4, 50.0, 200)) + [0.0] + list(np.geomspace(1e-4, 50.0, 200))
    level3_audits = {}
    print("\n[3/4] Theorem 3.2 (Conditional Level 3 Real-Axis Rescue vs. Picard-Borel Complex Gauge Poles):")
    print(f"      Conditional boundary check (4-kernel nonlocal F_curv unbroken escape): 6*F_RE = {conf_factor_4k}")
    for tag, same_exp in [("distinct_H_H=Ein(z^4)", False), ("locked_H_H=H_2", True)]:
        Kg = make_Kgauge_L3(same_exp)
        k0 = float(Kg(0).real)
        _check(abs(k0 - 2.0 / 3.0) < 1e-15, "verify_level2_level3_lichnerowicz_nogo.py:292")
        vals_r = [float(Kg(mp.mpf(x)).real) for x in xs_real]
        # Exact continuous 50-digit minimization via Newton root of dK_gauge/dx = 0:
        xs_fine = [mp.mpf(-2) + mp.mpf(4) * k / 400 for k in range(401)]
        vfine = [Kg(x).real for x in xs_fine]
        imin_f = min(range(len(xs_fine)), key=lambda i: vfine[i])

        def dKg_r(x, fn=Kg):
            h = mp.mpf("1e-15")
            return (fn(x + h) - fn(x - h)) / (2 * h)

        x_min_exact = mp.findroot(dKg_r, xs_fine[imin_f], tol=mp.mpf("1e-35")).real
        min_r = float(Kg(x_min_exact).real)
        _check(min_r <= min(vals_r) + 1e-12 and min_r > 0.0, "verify_level2_level3_lichnerowicz_nogo.py:305")

        # Adaptive-bisection winding numbers on |z| = 1.00, 1.25, 1.40 (guaranteed |d arg| <= 0.25 rad!):
        winds = {}
        for R_g in (1.00, 1.25, 1.40):
            w_int, m_step, n_sub = adaptive_winding(Kg, R_g)
            winds[f"R={R_g:.2f}"] = {"winding": w_int, "max_darg": round(m_step, 4), "sub_arcs": n_sub}

        _check(winds["R=1.00"]["winding"] == 2 and winds["R=1.40"]["winding"] >= 6, "verify_level2_level3_lichnerowicz_nogo.py:313")

        # Locate lowest-modulus complex-conjugate root in upper half-plane to 50 digits:
        roots_found = []
        seeds = [
            mp.mpc("-0.9", "0.3"),
            mp.mpc("-1.05", "0.31"),
            mp.mpc("0.8", "0.7"),
            mp.mpc("-0.7", "0.7"),
            mp.mpc("0.5", "0.9"),
            mp.mpc("0.0", "1.1"),
            mp.mpc("1.0", "0.4"),
        ]
        for sd in seeds:
            try:
                rt = mp.findroot(Kg, sd, tol=mp.mpf("1e-35"))
                if abs(Kg(rt)) < mp.mpf("1e-30") and rt.imag > mp.mpf("1e-4"):
                    if all(abs(rt - prev) > mp.mpf("1e-6") for prev in roots_found):
                        roots_found.append(rt)
            except Exception:
                pass
        _check(len(roots_found) >= 1, "verify_level2_level3_lichnerowicz_nogo.py:334")
        roots_found.sort(key=lambda r: abs(r))
        z_first = roots_found[0]
        level3_audits[tag] = {
            "K_gauge_0": k0,
            "min_real_axis_exact": min_r,
            "x_at_min_real_axis": float(x_min_exact),
            "windings": winds,
            "lowest_complex_pole_re": float(z_first.real),
            "lowest_complex_pole_im": float(z_first.imag),
            "lowest_complex_pole_abs": float(abs(z_first)),
            "lowest_complex_pole_residual": float(abs(Kg(z_first))),
        }
        print(
            f"      [{tag}] K(0)={k0:.6f}, exact min(R)={min_r:.6f} at x*={float(x_min_exact):+.6f} > 0 | windings={winds} "
            f"| first complex pole z*={float(z_first.real):+.8f} +/- {float(z_first.imag):.8f} i (|z*|={float(abs(z_first)):.6f}, |K|={float(abs(Kg(z_first))):.1e})"
        )

    out = {
        "script": "verify_level2_level3_lichnerowicz_nogo.py",
        "gilkey_a4": {
            "alpha_C": alpha_C,
            "alpha_E": alpha_E,
            "alpha_R": alpha_R,
            "xi_exact": str(xi_exact),
            "YM_360": ym_360,
        },
        "level2_nogo": {
            "det_EO": str(det_EO),
            "F_E_expr": str(FE_2),
            "F_Om_expr": str(FOm_2),
            "F_E_UV_expr": str(FE_2_UV),
            "F_gauge_expr": str(Fg_2),
            "F_gauge_UV_expr": str(Fg_2_UV),
            "F_E_at_0": fe_0,
            "F_E_at_5": fe_5,
            "F_E_gilkey_at_0": str(FE_gilkey_0),
            "real_spacelike_higgs_pole_z_star": float(z_higgs_ghost),
            "F_gauge_at_0": fg_0,
            "F_gauge_at_50": fg_50,
            "F_gauge_uv_const_exact": fg_uv_const_exact,
        },
        "level3_nogo": {
            "F_RE_UV_expr": str(FRE_3_UV),
            "F_gauge_UV_expr": str(Fg_3_UV),
            "kap0_exact_gilkey": "1/3",
            "pure_laplacian_C2_R2": "1/30 C^2 + 1/18 R^2",
            "conditional_4kernel_escape_6FRE": str(conf_factor_4k),
            "audits": level3_audits,
        },
        "all_assertions_passed": True,
    }
    out_path = HERE / "level2_level3_lichnerowicz_nogo_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[4/4] Wrote {out_path.name} -- ALL ASSERTIONS PASSED (EXIT 0).")


if __name__ == "__main__":
    main()
