#!/usr/bin/env python3
r"""Paper XI, ancillary Script 1.

Deterministic verification of Theorem 2.1, Corollary 2.2, Theorem 3.1,
Proposition 3.2 and Corollary 3.3 of

  "Matter-Coupled Barrett Matrix Geometries: Internal Spectra, Scalar
   Determinants, and Reflection Positivity".

Contents (no Monte Carlo, no HMC, no random ensembles; one thread):
  1. KO rows for the twelve Barrett signatures with 1 <= p+q <= 4 used in the
     paper plus the two supplemental mixed cubic signatures (2,1), (1,2):
     exact Gaussian-integer Clifford modules, real structures and Barrett Dirac
     operators at N = 2, the product with a generation-one copy of the Paper VIII
     KO-dimension-6 internal triple, and the twist exponent b in
     J = J_M (x) (J_F gamma_F^b) tested for both values of b.
  2. Spatial order zero / order one on matrix units, internal order one on the
     SM and Pati-Salam generator sets, the Majorana residual and the
     quark-lepton splitting residual, product order one on generator sets of
     representative rows, and the A_(2) two-sided coefficient span.
  3. Represented gauge Lie algebra dimensions 12N^2+N (real amplification) and
     15N^2-1 (complex amplification) at N = 1, 2 (modular rank and double-
     precision spectral gap).
  4. Frozen internal spectrum: Tr D^4 = N_F T_4 + 2 T_2 U_2 + n U_4 on every
     product row, and the exact dilation identity (SymPy).
  5. Finite-N virial criterion, planar one-cut resolvent, contact point,
     condensation threshold t_SSB, the cut boundary t_c(r) and the multi-matrix
     master hyperbola (SymPy).
  6. Internal participation ratios r(B): hierarchy rows, the fixed Paper VIII
     seed fixture, the exact quadratic two-ray selection polynomial and the
     full-matrix Paper IX Witness A rows.
  7. Deterministic finite-N Newton equilibria at G = 1, t = -16, N = 32, 64.

Usage:  python -B verify_product_axioms_and_hierarchy_transition.py [--no-write]
Writes product_axioms_and_hierarchy_transition_results.json next to this file
(deterministic content, no timings; skipped with --no-write) and prints one strict
JSON object, with the elapsed wall time added, to stdout.
"""
from __future__ import annotations

import os
import sys


def _check(cond, msg=""):
    if not cond:
        raise AssertionError(msg)

sys.dont_write_bytecode = True
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sps  # noqa: E402
import sympy as sp  # noqa: E402

T_START = time.perf_counter()
SCHEMA_VERSION = "paper11.script1.v1"
OUT_JSON = Path(__file__).with_name("product_axioms_and_hierarchy_transition_results.json")

CHECKS: list[dict] = []


def _num(x, sig: int = 12):
    """Round floats to a fixed number of significant digits for stable JSON."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if x == 0.0:
        return 0.0
    return float(f"{x:.{sig}g}")


def check(cid: str, method: str, expected, actual, tolerance, passed: bool) -> bool:
    CHECKS.append({
        "id": cid,
        "method": method,
        "expected": expected,
        "actual": actual,
        "tolerance": tolerance,
        "passed": bool(passed),
    })
    return bool(passed)


# =============================================================================
# 0. Exact sparse helpers (Gaussian-integer entries stored in complex128)
# =============================================================================
def csr(a) -> sps.csr_matrix:
    return sps.csr_matrix(a, dtype=np.complex128)


def maxabs(a) -> float:
    if sps.issparse(a):
        a = a.tocsr()
        a.eliminate_zeros()
        return float(np.max(np.abs(a.data))) if a.nnz else 0.0
    return float(np.max(np.abs(a))) if a.size else 0.0


def hs2(a) -> float:
    """Squared Hilbert-Schmidt norm."""
    if sps.issparse(a):
        return float(np.sum(np.abs(a.tocsr().data) ** 2))
    return float(np.sum(np.abs(a) ** 2))


def jconj(u, x):
    """J X J^{-1} for the antiunitary J = U o K."""
    return (u @ x.conjugate() @ u.conjugate().T).tocsr()


def rel_sign(a, b):
    """Return +1 if a == b, -1 if a == -b (exactly), None otherwise."""
    if maxabs(a - b) == 0.0:
        return 1
    if maxabs(a + b) == 0.0:
        return -1
    return None


def comm(a, b):
    return (a @ b - b @ a).tocsr()


def acomm(a, b):
    return (a @ b + b @ a).tocsr()


KO_TABLE = {  # s mod 8 -> (J^2, JD = eps' DJ, J gamma = eps'' gamma J)
    0: (1, 1, 1), 1: (1, -1, None), 2: (-1, 1, -1), 3: (-1, 1, None),
    4: (-1, 1, 1), 5: (-1, -1, None), 6: (1, 1, -1), 7: (1, 1, None),
}

PAULI = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def pauli_string(word: str) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, PAULI[ch])
    return out


def all_pauli_words(m: int) -> list[str]:
    words = [""]
    for _ in range(m):
        words = [w + c for w in words for c in "IXYZ"]
    return words


# =============================================================================
# 1. Barrett Clifford modules (exact)
# =============================================================================
EUCLID_GENERATORS = {
    1: (["" ], None),
    2: (["X", "Y"], "Z"),
    3: (["X", "Y", "Z"], None),
    4: (["XI", "YI", "ZX", "ZY"], "ZZ"),
}


def clifford_module(p: int, q: int) -> dict:
    n = p + q
    words, gw = EUCLID_GENERATORS[n]
    m = 0 if n == 1 else len(words[0])
    d_v = 2 ** m
    gams = []
    for a, w in enumerate(words):
        g = pauli_string(w) if w else np.eye(1, dtype=np.complex128)
        gams.append(g if a < p else 1j * g)
    gamma_v = pauli_string(gw) if gw else None
    s_m = (q - p) % 8
    eps, eps_p, eps_pp = KO_TABLE[s_m]
    eye = np.eye(d_v, dtype=np.complex128)
    for a in range(n):
        _check(np.array_equal(gams[a] @ gams[a], (1 if a < p else -1) * eye))
        for b in range(a + 1, n):
            _check(np.array_equal(gams[a] @ gams[b] + gams[b] @ gams[a], 0 * eye))
    # real structure J_V = C o K with C a Pauli word (unique up to phase)
    sols = []
    for w in all_pauli_words(m):
        c = pauli_string(w) if w else np.eye(1, dtype=np.complex128)
        ok = all(np.array_equal(c @ g.conj() @ c.conj().T, eps_p * g) for g in gams)
        if gamma_v is not None:
            ok = ok and np.array_equal(c @ gamma_v.conj() @ c.conj().T, eps_pp * gamma_v)
        ok = ok and np.array_equal(c @ c.conj(), eps * eye)
        if ok:
            sols.append((w, c))
    _check(len(sols) == 1, (p, q, [s[0] for s in sols]))
    c_word, c_mat = sols[0]
    # Barrett coefficient basis: Pauli words W (H-type) and iW (L-type)
    h_type, l_type = [], []
    for w in all_pauli_words(m):
        pw = pauli_string(w) if w else np.eye(1, dtype=np.complex128)
        if gamma_v is not None and not np.array_equal(pw @ gamma_v + gamma_v @ pw, 0 * eye):
            continue
        jw = c_mat @ pw.conj() @ c_mat.conj().T
        if np.array_equal(jw, eps_p * pw):
            h_type.append((w or "1", pw))
        elif np.array_equal(jw, -eps_p * pw):
            l_type.append(("i" + (w or "1"), 1j * pw))
    return {
        "p": p, "q": q, "n": n, "d_V": d_v, "s_M": s_m, "signs_M": (eps, eps_p, eps_pp),
        "gams": gams, "gamma_V": gamma_v, "C_word": c_word or "1", "C": c_mat,
        "H_type": h_type, "L_type": l_type,
    }


# =============================================================================
# 2. Generation-one copy of the Paper VIII internal triple (32 = 16 + 16)
# =============================================================================
I4 = np.eye(4, dtype=np.complex128)
Z16 = np.zeros((16, 16), dtype=np.complex128)


def internal_triple(y_nu, y_u, y_e, y_d, m_r) -> dict:
    p_lep = np.diag([1, 0, 0, 0]).astype(np.complex128)
    p_qrk = np.diag([0, 1, 1, 1]).astype(np.complex128)
    yu = y_nu * p_lep + y_u * p_qrk
    yd = y_e * p_lep + y_d * p_qrk
    y_mat = np.block([[yu, np.zeros((4, 4))], [np.zeros((4, 4)), yd]])
    s16 = np.block([[np.zeros((8, 8)), y_mat.conj().T], [y_mat, np.zeros((8, 8))]])
    t16 = np.zeros((16, 16), dtype=np.complex128)
    t16[0, 0] = m_r
    d_f = np.block([[s16, t16.conj().T], [t16, s16.conj()]])
    g_part = np.kron(np.diag([1, 1, -1, -1]), I4).astype(np.complex128)
    gamma_f = np.block([[g_part, Z16], [Z16, -g_part]])
    u_f = np.block([[Z16, np.eye(16)], [np.eye(16), Z16]]).astype(np.complex128)
    return {"D": csr(d_f), "gamma": csr(gamma_f), "U": csr(u_f), "Ddense": d_f}


def pi_f(m_h: np.ndarray, m_c: np.ndarray) -> np.ndarray:
    return np.block([[np.kron(m_h, I4), Z16], [Z16, np.kron(I4, m_c)]])


def quat(a: complex, b: complex) -> np.ndarray:
    return np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=np.complex128)


QUAT_UNITS = [quat(1, 0), quat(1j, 0), quat(0, 1), quat(0, 1j)]


def mat_unit(n: int, i: int, j: int, c: complex = 1.0) -> np.ndarray:
    e = np.zeros((n, n), dtype=np.complex128)
    e[i, j] = c
    return e


def sm_generators() -> list[tuple[str, np.ndarray]]:
    gens = []
    for lam, name in ((1.0, "1"), (1j, "i")):
        m_h = np.diag([lam, np.conj(lam), 0, 0]).astype(np.complex128)
        m_c = np.diag([lam, 0, 0, 0]).astype(np.complex128)
        gens.append(("C:" + name, pi_f(m_h, m_c)))
    for k, qu in enumerate(QUAT_UNITS):
        m_h = np.zeros((4, 4), dtype=np.complex128)
        m_h[2:, 2:] = qu
        gens.append((f"H_L:{k}", pi_f(m_h, np.zeros((4, 4)))))
    for a in range(3):
        for b in range(3):
            for c, nm in ((1.0, ""), (1j, "i")):
                m_c = np.zeros((4, 4), dtype=np.complex128)
                m_c[1 + a, 1 + b] = c
                gens.append((f"M3:{nm}E{a}{b}", pi_f(np.zeros((4, 4)), m_c)))
    return gens


def ps_generators() -> list[tuple[str, np.ndarray]]:
    gens = []
    for blk, off in (("H_R", 0), ("H_L", 2)):
        for k, qu in enumerate(QUAT_UNITS):
            m_h = np.zeros((4, 4), dtype=np.complex128)
            m_h[off:off + 2, off:off + 2] = qu
            gens.append((f"{blk}:{k}", pi_f(m_h, np.zeros((4, 4)))))
    for a in range(4):
        for b in range(4):
            for c, nm in ((1.0, ""), (1j, "i")):
                gens.append((f"M4:{nm}E{a}{b}", pi_f(np.zeros((4, 4)), mat_unit(4, a, b, c))))
    return gens


def opposite(u, a):
    """b^0 = J b^dagger J^{-1}."""
    return jconj(u, a.conjugate().T.tocsr())


def first_order_scan(d, u, gens_a, gens_b):
    """Return (max order-zero residual, max order-one residual, worst pair)."""
    if d.shape[0] <= 64:  # small internal spaces: exact dense batched products
        dd = d.toarray()
        aa = np.array([a.toarray() for a in gens_a])
        b0 = np.array([opposite(u, b).toarray() for b in gens_b])
        da = dd[None] @ aa - aa @ dd[None]
        r0 = aa[:, None] @ b0[None] - b0[None] @ aa[:, None]
        r1 = da[:, None] @ b0[None] - b0[None] @ da[:, None]
        m1 = np.max(np.abs(r1), axis=(2, 3))
        worst = np.unravel_index(int(np.argmax(m1)), m1.shape)
        return float(np.max(np.abs(r0))), float(np.max(m1)), (int(worst[0]), int(worst[1]))
    da = [comm(d, a) for a in gens_a]
    b0 = [opposite(u, b) for b in gens_b]
    oz, oo, worst = 0.0, 0.0, None
    for i, a in enumerate(gens_a):
        for j, bb in enumerate(b0):
            oz = max(oz, maxabs(comm(a, bb)))
            r = maxabs(comm(da[i], bb))
            if r > oo:
                oo, worst = r, (i, j)
    return oz, oo, worst


# =============================================================================
# 3. Theorem 2.1: KO rows, twist, order zero / one, frozen trace identity
# =============================================================================
N_SP = 2


def herm_int(seed: int, n: int = N_SP, traceless: bool = False) -> np.ndarray:
    """Deterministic Gaussian-integer Hermitian matrix (no random numbers)."""
    h = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        h[i, i] = ((seed + 2 * i) % 5) - 2 + (1 if i == 0 else 0)
        for j in range(i + 1, n):
            z = complex(((seed + i + 3 * j) % 3) - 1 + 1, ((seed + 2 * i + j) % 4) - 1)
            h[i, j] = z
            h[j, i] = np.conj(z)
    if traceless:
        h[n - 1, n - 1] -= np.trace(h)
    return h


def swap_matrix(n: int) -> np.ndarray:
    p = np.zeros((n * n, n * n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            p[i * n + j, j * n + i] = 1.0
    return p


def barrett_dirac(cl: dict, n: int = N_SP) -> dict:
    eye_n = np.eye(n, dtype=np.complex128)
    d_v = cl["d_V"]
    dm = np.zeros((d_v * n * n, d_v * n * n), dtype=np.complex128)
    coeffs = []
    for k, (_, w) in enumerate(cl["H_type"]):
        h = herm_int(3 * k + 1, n)
        dm += np.kron(w, np.kron(h, eye_n) + np.kron(eye_n, h.T))
        coeffs.append(("H", h))
    for k, (_, w) in enumerate(cl["L_type"]):
        lmat = 1j * herm_int(7 * k + 2, n, traceless=True)
        dm += np.kron(w, np.kron(lmat, eye_n) - np.kron(eye_n, lmat.T))
        coeffs.append(("L", lmat))
    u_m = np.kron(cl["C"], swap_matrix(n))
    gamma_m = np.kron(cl["gamma_V"], np.eye(n * n)) if cl["gamma_V"] is not None else None
    return {"D": csr(dm), "U": csr(u_m), "gamma": csr(gamma_m) if gamma_m is not None else None,
            "dim": d_v * n * n}


def spatial_generators(d_v: int, n: int = N_SP) -> list:
    gens = []
    for i in range(n):
        for j in range(n):
            for c in (1.0, 1j):
                gens.append(csr(np.kron(np.eye(d_v), np.kron(mat_unit(n, i, j, c), np.eye(n)))))
    return gens


def product_row(cl: dict, mrow: dict, f: dict, b: int):
    n_f = f["D"].shape[0]
    id_f = sps.identity(n_f, dtype=np.complex128, format="csr")
    id_m = sps.identity(mrow["dim"], dtype=np.complex128, format="csr")
    u_fb = (f["U"] @ f["gamma"]).tocsr() if b == 1 else f["U"]
    u = sps.kron(mrow["U"], u_fb, format="csr")
    if mrow["gamma"] is not None:
        d = (sps.kron(mrow["D"], id_f) + sps.kron(mrow["gamma"], f["D"])).tocsr()
        gamma = sps.kron(mrow["gamma"], f["gamma"], format="csr")
    else:
        d = (sps.kron(mrow["D"], f["gamma"]) + sps.kron(id_m, f["D"])).tocsr()
        gamma = None
    return d, u, gamma


def ko_signs_of(d, u, gamma):
    dim = d.shape[0]
    j2 = rel_sign((u @ u.conjugate()).tocsr(), sps.identity(dim, dtype=np.complex128, format="csr"))
    e1 = rel_sign(jconj(u, d), d)
    e2 = rel_sign(jconj(u, gamma), gamma) if gamma is not None else None
    herm = maxabs(d - d.conjugate().T) == 0.0
    chiral = (maxabs(acomm(d, gamma)) == 0.0) if gamma is not None else True
    return (j2, e1, e2), herm and chiral


def trace_sparse_prod(a, b) -> complex:
    return complex(a.multiply(b.T).sum())


def run_theorem_2_1() -> dict:
    rows_main = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (0, 3), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4)]
    rows_supp = [(2, 1), (1, 2)]
    f = internal_triple(1, 2, 3, 5, 1)  # Y_nu, Y_u, Y_e, Y_d = 1, 2, 3, 5 and M_R = 1
    n_f = f["D"].shape[0]
    # internal KO-dimension 6 signs
    f_signs, f_ok = ko_signs_of(f["D"], f["U"], f["gamma"])
    check("F_KO6_signs", "exact Gaussian-integer sparse arithmetic", [1, 1, -1], list(f_signs), 0,
          f_ok and f_signs == KO_TABLE[6])
    d2f = (f["D"] @ f["D"]).tocsr()
    u2 = trace_sparse_prod(f["D"], f["D"]).real
    u4 = trace_sparse_prod(d2f, d2f).real
    ko_rows = []
    all_rows_ok = True
    trace_rows = []
    for (p, q) in rows_main + rows_supp:
        cl = clifford_module(p, q)
        mrow = barrett_dirac(cl)
        n_h, n_l = len(cl["H_type"]), len(cl["L_type"])
        # spatial axioms
        m_signs, m_ok = ko_signs_of(mrow["D"], mrow["U"], mrow["gamma"])
        m_ok = m_ok and m_signs == cl["signs_M"]
        sg = spatial_generators(cl["d_V"])
        oz, oo, _ = first_order_scan(mrow["D"], mrow["U"], sg, sg)
        s_tot = (cl["s_M"] + 6) % 8
        b_results = {}
        for b in (0, 1):
            d, u, gamma = product_row(cl, mrow, f, b)
            signs, ok = ko_signs_of(d, u, gamma)
            b_results[b] = {"signs": [None if s is None else int(s) for s in signs],
                            "valid": bool(ok and signs == KO_TABLE[s_tot])}
        b_pred = 1 if cl["s_M"] in (2, 3, 6, 7) else 0
        valid_bs = [b for b in (0, 1) if b_results[b]["valid"]]
        # frozen quartic trace identity (independent of b)
        d, _, _ = product_row(cl, mrow, f, 0)
        d2 = (d @ d).tocsr()
        tr4 = trace_sparse_prod(d2, d2).real
        dm2 = (mrow["D"] @ mrow["D"]).tocsr()
        t2 = trace_sparse_prod(mrow["D"], mrow["D"]).real
        t4 = trace_sparse_prod(dm2, dm2).real
        n_m = mrow["dim"]
        rhs2 = n_f * t4 + 2 * t2 * u2 + n_m * u4
        rhs6 = n_f * t4 + 6 * t2 * u2 + n_m * u4
        trace_rows.append({"pq": f"({p},{q})", "Tr_D4": _num(tr4), "N_F_T4": _num(n_f * t4),
                           "T2": _num(t2), "U2": _num(u2), "n_U4": _num(n_m * u4),
                           "residual_coeff2": _num(tr4 - rhs2), "coeff6_minus_exact": _num(rhs6 - tr4),
                           "four_T2_U2": _num(4 * t2 * u2)})
        wrong_twist_D_fails = b_results[1 - b_pred]["signs"][1] is None
        row_ok = (m_ok and oz == 0.0 and oo == 0.0 and valid_bs == [b_pred] and wrong_twist_D_fails
                  and n_h + n_l == 2 ** (p + q - 1) and tr4 == rhs2 and (rhs6 - tr4) == 4 * t2 * u2
                  and t2 * u2 != 0)
        all_rows_ok = all_rows_ok and row_ok
        eps, eps_p, eps_pp = cl["signs_M"]
        ko_rows.append({
            "pq": f"({p},{q})", "supplemental": (p, q) in rows_supp, "d_V": cl["d_V"], "s_M": cl["s_M"],
            "M_signs": [eps, eps_p, eps_pp], "C_word": cl["C_word"],
            "n_H": n_h, "n_L": n_l, "m_dof": f"{n_h + n_l}N^2-{n_l}" if n_l else f"{n_h}N^2",
            "H_type_words": [w for w, _ in cl["H_type"]], "L_type_words": [w for w, _ in cl["L_type"]],
            "spatial_order0_max": oz, "spatial_order1_max": oo,
            "b_pred": b_pred, "b_valid": valid_bs, "s": s_tot, "product_signs": list(KO_TABLE[s_tot]),
            "b0_signs": b_results[0]["signs"], "b1_signs": b_results[1]["signs"],
            "wrong_twist_JDJinv_neither_plus_nor_minus_D": wrong_twist_D_fails,
            "row_ok": row_ok,
        })
    check("KO_rows_twist_b", "exact sparse products, both b tested",
          "b=1 iff s_M in {2,3,6,7}; for the other b, J D J^-1 is neither D nor -D; 14/14 rows",
          f"{sum(r['row_ok'] for r in ko_rows)}/14 rows", 0, all_rows_ok)
    check("TrD4_cross_term_2", "exact traces on all 14 product rows",
          "Tr D^4 = N_F T4 + 2 T2 U2 + n U4; coeff 6 off by 4 T2 U2",
          "residual 0 on 14/14", 0, all(r["residual_coeff2"] == 0.0 for r in trace_rows))

    # ---------------- internal first order: SM vs PS ----------------
    f_sm = internal_triple(1, 2, 3, 5, 1)
    sm = [csr(g) for _, g in sm_generators()]
    ps = [csr(g) for _, g in ps_generators()]
    oz_sm, oo_sm, _ = first_order_scan(f_sm["D"], f_sm["U"], sm, sm)
    check("SM_order_one", "all 24x24 SM generator pairs, Y=(1,2,3,5), M_R=1", 0.0, oo_sm, 0,
          oz_sm == 0.0 and oo_sm == 0.0)
    oz_ps, oo_ps, _ = first_order_scan(f_sm["D"], f_sm["U"], ps, ps)
    p0 = csr(pi_f(np.eye(4), np.zeros((4, 4))))
    res_maj = comm(comm(f_sm["D"], p0), opposite(f_sm["U"], p0))
    target = sps.identity(32, dtype=np.complex128, format="csr") - p0
    check("PS_P0_opposite", "J P0 J^-1 = 1 - P0", 0.0, maxabs(opposite(f_sm["U"], p0) - target), 0,
          maxabs(opposite(f_sm["U"], p0) - target) == 0.0)
    check("PS_Majorana_residual", "||[[D_F,P0],1-P0]||_HS^2 = 2||M_R||_F^2", 2.0, hs2(res_maj), 0,
          hs2(res_maj) == 2.0 and oz_ps == 0.0)
    f_split = internal_triple(1, 2, 3, 5, 0)
    a_r = csr(pi_f(np.diag([1, 1, 0, 0]).astype(np.complex128), np.zeros((4, 4))))
    b_c = csr(pi_f(np.zeros((4, 4)), mat_unit(4, 0, 1)))  # opposite colour unit: quark slot 1 <-> lepton slot 0
    res_split = comm(comm(f_split["D"], a_r), opposite(f_split["U"], b_c)).toarray()
    rl_block = res_split[8:16, 0:8]  # particle right -> left arrow
    lr_block = res_split[0:8, 8:16]
    check("PS_splitting_residual", "right-to-left particle subblock ||.||^2 = |Ynu-Yu|^2+|Ye-Yd|^2",
          5.0, hs2(rl_block), 0, hs2(rl_block) == 5.0 and hs2(lr_block) == 5.0 and hs2(res_split) == 10.0)
    _, oo_ps_split, _ = first_order_scan(f_split["D"], f_split["U"], ps, ps)
    f_ok = internal_triple(2, 2, 5, 5, 0)
    oz_ok, oo_ok, _ = first_order_scan(f_ok["D"], f_ok["U"], ps, ps)
    check("PS_order_one_iff", "all 40x40 PS generator pairs with M_R=0, Ynu=Yu, Ye=Yd", 0.0, oo_ok, 0,
          oz_ok == 0.0 and oo_ok == 0.0 and oo_ps > 0 and oo_ps_split > 0)
    internal = {
        "SM_order0_max": oz_sm, "SM_order1_max": oo_sm,
        "PS_generic_order1_max": oo_ps, "PS_Majorana_residual_HS2": hs2(res_maj),
        "PS_split_residual_HS2_full": hs2(res_split), "PS_split_rl_subblock_HS2": hs2(rl_block),
        "PS_split_MR0_order1_max": oo_ps_split, "PS_equal_blocks_order1_max": oo_ok,
        "inputs": {"Y_nu,Y_u,Y_e,Y_d": [1, 2, 3, 5], "M_R": 1, "generation_dimension": 1},
    }

    # ---------------- product order one on algebra generating sets ----------------
    # Order zero and order one on a set of real-algebra generators imply them on the whole
    # real algebra (Leibniz rule in a, (b1 b2)^0 = b2^0 b1^0 in b, and order zero).
    sm_names = dict(sm_generators())
    sm_alg_gens = [csr(sm_names[k]) for k in ("C:i", "H_L:1", "H_L:2", "M3:E01", "M3:E10", "M3:E12",
                                               "M3:E21", "M3:iE00")]
    prod_rows = []
    prod_ok = True
    for (p, q) in [(1, 0), (0, 1), (2, 0), (1, 1)]:
        cl = clifford_module(p, q)
        mrow = barrett_dirac(cl)
        b_pred = 1 if cl["s_M"] in (2, 3, 6, 7) else 0
        d, u, _ = product_row(cl, mrow, f_sm, b_pred)
        id_f = sps.identity(32, dtype=np.complex128, format="csr")
        id_m = sps.identity(mrow["dim"], dtype=np.complex128, format="csr")
        sp_gens = [csr(np.kron(np.eye(cl["d_V"]), np.kron(e, np.eye(N_SP))))
                   for e in (mat_unit(N_SP, 0, 1), mat_unit(N_SP, 1, 0), mat_unit(N_SP, 0, 0, 1j))]
        gens = [sps.kron(g, id_f, format="csr") for g in sp_gens]
        gens += [sps.kron(id_m, g, format="csr") for g in sm_alg_gens]
        oz, oo, _ = first_order_scan(d, u, gens, gens)
        pref = mrow["gamma"] if mrow["gamma"] is not None else id_m
        p0p = sps.kron(id_m, p0, format="csr")
        res_prod = comm(comm(d, p0p), opposite(u, p0p))
        lift = maxabs(res_prod - sps.kron(pref, res_maj, format="csr"))
        ok = oz == 0.0 and oo == 0.0 and lift == 0.0
        prod_ok = prod_ok and ok
        prod_rows.append({"pq": f"({p},{q})", "b": b_pred, "n_generators": len(gens),
                          "order0_max": oz, "order1_max": oo,
                          "PS_residual_equals_prefactor_tensor_internal": lift == 0.0})
    check("product_order_one", "all pairs of real-algebra generators (M_2(C) x 1) u (1 x A_SM), 4 rows", 0.0,
          max(r["order1_max"] for r in prod_rows), 0, prod_ok)

    # ---------------- A_(2) span on M_N(C) ----------------
    n = N_SP
    vecs = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l_ in range(n):
                    la = np.kron(mat_unit(n, i, j), np.eye(n))
                    rb = np.kron(np.eye(n), mat_unit(n, k, l_).T)
                    vecs.append((la @ rb).ravel())
    rank_a2 = int(np.linalg.matrix_rank(np.array(vecs)))
    check("A2_span_full", "span{L_E R_E'} on M_2(C)", (n * n) ** 2, rank_a2, 0, rank_a2 == (n * n) ** 2)
    return {"ko_rows": ko_rows, "trace_rows": trace_rows, "internal_first_order": internal,
            "product_first_order": prod_rows, "A2_span_rank_N2": rank_a2,
            "internal_traces": {"U2": _num(u2), "U4": _num(u4), "N_F": n_f}}


# =============================================================================
# 4. Corollary 2.2: represented gauge Lie algebras
# =============================================================================
P_MOD = 2147483647


def rank_mod_p(m_int: np.ndarray, p: int = P_MOD) -> int:
    a = np.mod(m_int.astype(np.int64), p)
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        piv = np.nonzero(a[r:, c])[0]
        if piv.size == 0:
            continue
        k = r + int(piv[0])
        if k != r:
            a[[r, k]] = a[[k, r]]
        inv = pow(int(a[r, c]), p - 2, p)
        a[r] = np.mod(a[r] * inv, p)
        others = np.nonzero(a[:, c])[0]
        others = others[others != r]
        if others.size:
            fac = a[others, c].reshape(-1, 1)
            a[others] = np.mod(a[others] - np.mod(fac * a[r], p), p)
        r += 1
    return r


def _rank_pair(vec_list: list[np.ndarray]) -> tuple[int, int, float]:
    v = np.array([np.concatenate([x.real.ravel(), x.imag.ravel()]) for x in vec_list])
    v = v[:, np.any(v != 0, axis=0)]
    gram = v @ v.T
    gi = np.rint(gram).astype(np.int64)
    _check(np.array_equal(gi.astype(np.float64), gram))
    rk_p = rank_mod_p(gi)
    ev = np.linalg.eigvalsh(gram)
    tol = 1e-9 * max(1.0, float(ev[-1]))
    rk_f = int(np.sum(ev > tol))
    pos = ev[ev > tol]
    gap = float(pos[0]) if pos.size else 0.0
    return rk_p, rk_f, gap


def gauge_dims(n: int, complex_amp: bool) -> dict:
    sm = [g for _, g in sm_generators()]
    u = np.kron(swap_matrix(n), internal_triple(0, 0, 0, 0, 0)["U"].toarray())
    basis_m = []
    for i in range(n):
        for j in range(n):
            basis_m.append(mat_unit(n, i, j))
            if complex_amp:
                basis_m.append(mat_unit(n, i, j, 1j))
    alg, skew, img = [], [], []
    eye_n = np.eye(n)
    for e in basis_m:
        le = np.kron(e, eye_n)
        for g in sm:
            a = np.kron(le, g)
            x = a - a.conj().T
            alg.append(a)
            skew.append(x)
            img.append(x + u @ x.conj() @ u.conj().T)
    ra = _rank_pair(alg)
    rs = _rank_pair(skew)
    ri = _rank_pair(img)
    return {"N": n, "amplification": "M_N(C)" if complex_amp else "M_N(R)",
            "alg_dim": ra[:2], "skew_dim": rs[:2], "image_dim": ri[:2],
            "kernel_dim": rs[0] - ri[0], "min_positive_gram_eig_image": _num(ri[2])}


def run_corollary_2_2() -> dict:
    out = []
    ok = True
    for n in (1, 2):
        for camp in (False, True):
            g = gauge_dims(n, camp)
            exp_img = 15 * n * n - 1 if camp else 12 * n * n + n
            exp_skew = 15 * n * n if camp else 12 * n * n + n
            exp_alg = 30 * n * n if camp else 24 * n * n
            good = (g["image_dim"][0] == g["image_dim"][1] == exp_img
                    and g["skew_dim"][0] == g["skew_dim"][1] == exp_skew
                    and g["alg_dim"][0] == g["alg_dim"][1] == exp_alg)
            g["expected"] = {"alg": exp_alg, "skew": exp_skew, "image": exp_img, "kernel": 1 if camp else 0}
            ok = ok and good
            out.append(g)
    check("gauge_lie_dims", "rank mod 2^31-1 and double eigen gap of integer Gram matrices",
          "(13,14) at N=1, (50,59) at N=2", [[r["image_dim"][0] for r in out[0:2]], [r["image_dim"][0] for r in out[2:4]]],
          0, ok)
    return {"rows": out,
            "real_amplification": {"polynomial": "12N^2+N", "blocks": "u(N)+sp(N)+u(3N)", "kernel": 0},
            "complex_amplification": {"polynomial": "15N^2-1", "blocks": "u(N)+u(N)+u(2N)+u(3N) minus common u(1)",
                                      "kernel": 1}}


# =============================================================================
# 5. Frozen dilation, virial criterion, planar identities (SymPy)
# =============================================================================
def run_symbolic() -> dict:
    out = {}
    # --- frozen dilation identity
    nf, g2, g4, u2s, t2x, t4x = sp.symbols("N_F g_2 g_4 U_2 T2X T4X", positive=True)
    lam = (nf * g4) ** sp.Rational(-1, 4)  # D_M = lam X
    s_d = nf * g4 * lam ** 4 * t4x + (nf * g2 + 2 * g4 * u2s) * lam ** 2 * t2x
    tpar = sp.sqrt(nf / g4) * (g2 + 2 * g4 * u2s / nf)
    res = sp.simplify(s_d - (t4x + tpar * t2x))
    check("frozen_dilation", "SymPy", "0", str(res), 0, res == 0)
    out["frozen_dilation"] = {"t_eff": "sqrt(N_F/g4)*(g2+2*g4*U2/N_F)", "jacobian": "(N_F g4)^(-m_dof/4)",
                              "residual": str(res)}
    # --- finite-size virial criterion
    x_, y_, n_, mdof = sp.symbols("X Y n m_dof", positive=True)
    g2r = sp.symbols("g_2", real=True)
    virial = sp.Eq(mdof, 2 * nf * g2r * n_ * x_ + 4 * nf * g4 * n_ * y_)
    g2_sol = sp.solve(virial, g2r)[0]
    lhs = sp.simplify(2 * nf * x_ * (g2_sol + 2 * g4 * x_))
    rhs = mdof / n_ - 4 * nf * g4 * (y_ - x_ ** 2)
    res_v = sp.simplify(lhs - rhs)
    check("virial_elimination", "SymPy", "0", str(res_v), 0, res_v == 0)
    nn = sp.symbols("N", positive=True, integer=True)
    thr_scaled = sp.simplify((nn ** 2 - 1) / (4 * nn ** 2))
    lim = sp.limit(thr_scaled, nn, sp.oo)
    check("virial_threshold_01", "SymPy", "(1-N^-2)/4 -> 1/4", f"{thr_scaled} -> {lim}", 0,
          sp.simplify(thr_scaled - (1 - nn ** -2) / 4) == 0 and lim == sp.Rational(1, 4))
    out["virial"] = {"criterion": "Y - X^2 > m_dof/(4 d_V N^2 N_F g4)",
                     "identity": "2 N_F X (g2 + 2 g4 X) = m_dof/n - 4 N_F g4 (Y - X^2)",
                     "scaled_threshold_01_finite_N": "(1-N^-2)/4", "planar_limit": "1/4",
                     "N32": _num(float(thr_scaled.subs(nn, 32))), "N64": _num(float(thr_scaled.subs(nn, 64)))}
    # --- elimination of the global amplitude
    tt, rr, tau2, yy = sp.symbols("t r tau2 y", real=True)
    rpos = sp.symbols("r_p", positive=True)
    f_y = (tt + 2 * tau2) * yy + yy ** 2 / rpos
    ystar = sp.solve(sp.diff(f_y, yy), yy)[0]
    fmin = sp.simplify(f_y.subs(yy, ystar))
    res_e = sp.simplify(fmin + rpos / 4 * (-tt - 2 * tau2) ** 2)
    check("amplitude_elimination", "SymPy", "0", str(res_e), 0,
          res_e == 0 and sp.simplify(ystar - rpos / 2 * (-tt - 2 * tau2)) == 0)
    euler_u = sp.diff(tt * tau2 - rr / 4 * (-tt - 2 * tau2) ** 2, tau2)
    res_u = sp.simplify(euler_u - ((1 - rr) * tt - 2 * rr * tau2))
    check("condensed_euler_u", "SymPy", "u=(1-r)t-2r tau2", str(res_u), 0, res_u == 0)
    # --- one-cut resolvent
    a, b, ll, z, w = sp.symbols("a b L z w", real=True)
    bp, lp = sp.symbols("b_p L_p", positive=True)
    wz = sp.Rational(1, 2) * (4 * b * z ** 3 + 2 * a * z - (4 * b * z ** 2 + 2 * a + 2 * b * ll) * z * sp.sqrt(1 - ll / z ** 2))
    ser = sp.series(wz.subs(z, 1 / w), w, 0, 5).removeO()
    ser = sp.expand(ser)
    c_m3 = sp.simplify(ser.coeff(w, -3))
    c_m1 = sp.simplify(ser.coeff(w, -1))
    c0 = sp.simplify(ser.coeff(w, 0))
    c1 = sp.simplify(ser.coeff(w, 1))
    c2 = sp.simplify(ser.coeff(w, 2))
    c3 = sp.simplify(ser.coeff(w, 3))
    norm_eq = a * ll / 2 + 3 * b * ll ** 2 / 4
    mom_eq = a * ll ** 2 / 8 + b * ll ** 3 / 4
    ok_res = (c_m3 == 0 and c_m1 == 0 and c0 == 0 and c2 == 0
              and sp.simplify(c1 - norm_eq) == 0 and sp.simplify(c3 - mom_eq) == 0)
    check("one_cut_resolvent", "SymPy series at infinity", "W = 1/z + s/z^3 + ...",
          {"z^-1": str(c1), "z^-3": str(c3)}, 0, ok_res)
    # contact
    a_c, l_c = -2 * sp.sqrt(bp), 2 / sp.sqrt(bp)
    ok_contact = (sp.simplify(norm_eq.subs({a: a_c, ll: l_c, b: bp}) - 1) == 0
                  and sp.simplify(mom_eq.subs({a: a_c, ll: l_c, b: bp}) - 1 / sp.sqrt(bp)) == 0
                  and sp.simplify((2 * a + 2 * b * ll).subs({a: a_c, ll: l_c, b: bp})) == 0)
    check("central_contact", "SymPy", "a=-2sqrt(b), L=2/sqrt(b), s=1/sqrt(b), rho(0)=0", ok_contact, 0, ok_contact)
    # two-cut endpoints: W = V'/2 - 2 b z sqrt((z^2-Lm)(z^2-Lp)), endpoints -a/(2b) +- 1/sqrt(b)
    lm_, lpp = -a / (2 * bp) - 1 / sp.sqrt(bp), -a / (2 * bp) + 1 / sp.sqrt(bp)
    w2 = 2 * bp * z ** 3 + a * z - 2 * bp * z * z ** 2 * sp.sqrt((1 - lm_ / z ** 2) * (1 - lpp / z ** 2))
    ser2 = sp.expand(sp.series(w2.subs(z, 1 / w), w, 0, 2).removeO())
    ok_two = (sp.simplify(ser2.coeff(w, -3)) == 0 and sp.simplify(ser2.coeff(w, -1)) == 0
              and sp.simplify(ser2.coeff(w, 0)) == 0 and sp.simplify(ser2.coeff(w, 1) - 1) == 0)
    check("two_cut_endpoints", "SymPy", "squared endpoints -a/(2b) +- 1/sqrt(b)", ok_two, 0, ok_two)
    # cut boundary t_c(r)
    s_c = 1 / sp.sqrt(2)
    t_sol = sp.solve(sp.Eq(-2 * sp.sqrt(2), (12 - 8 * rr) * s_c + 2 * (1 - rr) * tt), tt)[0]
    tc_formula = -2 * sp.sqrt(2) * (2 - rr) / (1 - rr)
    res_tc = sp.simplify(t_sol - tc_formula)
    branch = sp.simplify(tc_formula + 4 * s_c + 2 * sp.sqrt(2) / (1 - rr))
    s_pos = sp.symbols("s_pos", positive=True)
    d_nn = sp.symbols("d", nonnegative=True)
    # r = 1: a >= 4 s > 0 on both branches for every t and every s > 0
    a_cond_r1 = sp.simplify(12 * s_pos + 2 * tt + 2 * (-tt - 4 * s_pos))      # condensed branch (t < -4s)
    a_unc_minus_4s = sp.simplify(12 * s_pos + 2 * tt - 4 * s_pos)             # uncondensed branch (t >= -4s)
    unc_ok = sp.simplify(a_unc_minus_4s.subs(tt, -4 * s_pos + d_nn) - 2 * d_nn) == 0
    check("t_c_formula", "SymPy", "-2sqrt2(2-r)/(1-r)", str(sp.simplify(t_sol)), 0, res_tc == 0)
    check("branch_condition", "SymPy", "t_c+4s = -2sqrt2/(1-r) < 0", str(branch), 0, branch == 0)
    check("r1_result", "SymPy, symbolic s > 0 and t",
          "r=1: a = 4s on the condensed branch; a = 12s+2t = 4s+2(t+4s) >= 4s on the uncondensed branch; "
          "hence a >= 4s > 0 for every t: no central contact",
          {"condensed": str(a_cond_r1), "uncondensed_minus_4s": str(a_unc_minus_4s)}, 0,
          sp.simplify(a_cond_r1 - 4 * s_pos) == 0 and unc_ok)
    # master hyperbola
    uc, xc = sp.symbols("u_c x_c", real=True)
    master = (uc + 2 * rr * xc) / (1 - rr)
    res_m = sp.simplify(master.subs({uc: -4 * sp.sqrt(2), xc: sp.sqrt(2)}) - tc_formula)
    check("master_hyperbola_01", "SymPy", "0", str(res_m), 0, res_m == 0)
    # consistency of a with the condensed u
    s_ = sp.symbols("s", positive=True)
    a_cond = 12 * s_ + 2 * tt + 2 * rr * (-tt - 4 * s_)
    res_a = sp.simplify(a_cond - (12 * s_ + 2 * ((1 - rr) * tt - 2 * rr * 2 * s_)))
    check("a_equals_12s_plus_2u", "SymPy", "0", str(res_a), 0, res_a == 0)
    # SSB threshold
    lc = sp.symbols("L_cut", positive=True)
    sys1 = sp.Eq(1, 4 * s_ * lc / 2 + 3 * 2 * lc ** 2 / 4)  # a = 4s, b = 2
    sys2 = sp.Eq(s_, 4 * s_ * lc ** 2 / 8 + 2 * lc ** 3 / 4)
    s_from1 = sp.solve(sys1, s_)[0]
    poly = sp.factor(sp.numer(sp.together(sys2.lhs.subs(s_, s_from1) - sys2.rhs.subs(s_, s_from1))))
    lc_val = sp.sqrt(-4 + 2 * sp.sqrt(5))
    poly_ok = sp.simplify((lc ** 4 + 8 * lc ** 2 - 4).subs(lc, lc_val)) == 0 and sp.simplify(poly.subs(lc, lc_val)) == 0
    s_ssb = sp.simplify(s_from1.subs(lc, lc_val))
    t_ssb = -4 * s_ssb
    t_ssb_alt = -lc_val - lc_val ** 3 / 2
    t_ssb_rad = -2 * sp.sqrt(5 * sp.sqrt(5) - 11)
    ok_ssb = (poly_ok and abs(sp.N(t_ssb - t_ssb_alt, 60)) < sp.Float("1e-50")
              and abs(sp.N(t_ssb_alt - t_ssb_rad, 60)) < sp.Float("1e-50")
              and sp.simplify(sp.expand(t_ssb_alt ** 2 - t_ssb_rad ** 2)) == 0)
    t_ssb_f = float(sp.N(t_ssb_rad, 30))
    tau2_ssb = float(sp.N(2 * s_ssb, 30))
    dens0 = float(sp.N(8 * s_ssb + 4 * lc_val, 30))
    check("t_SSB", "SymPy radicals", "-L-L^3/2 = -2sqrt(5sqrt5-11) = -0.849329", _num(t_ssb_f), 5.1e-7,
          ok_ssb and abs(t_ssb_f - (-0.849329)) < 5.1e-7)
    check("t_SSB_inside_one_cut", "SymPy", "tau2=0.424664, density numerator 4.447144 > 0",
          [_num(tau2_ssb), _num(dens0)], 5.1e-7,
          abs(tau2_ssb - 0.424664) < 5.1e-7 and abs(dens0 - 4.447144) < 5.1e-7 and t_ssb_f > -4 * math.sqrt(2))
    out["planar"] = {
        "functional": "E = 2 m4 + 6 s^2 + 2 t s - (r/4)(-t-4s)_+^2 - double log",
        "euler_potential": "V(x) = 2 x^4 + a x^2, a = 12 s + 2 t + 2 r (-t-4s)_+",
        "one_cut_normalization": "1 = a L/2 + 3 b L^2/4", "one_cut_moment": "s = a L^2/8 + b L^3/4",
        "contact": {"a": "-2 sqrt(b)", "L": "2/sqrt(b)", "s": "1/sqrt(b)"},
        "t_c_r": "-2*sqrt(2)*(2-r)/(1-r)", "t_c_0": _num(-4 * math.sqrt(2)),
        "branch_condition": "t_c + 4 s = -2 sqrt(2)/(1-r) < 0",
        "coexistence_condition": "competing minima of I(x)+t x-(r/4)(-t-2x)_+^2 at equal value; "
                                 "a stationary-branch hyperbola does not locate a first-order crossing",
        "r1_result": "r=1: a >= 4 s > 0 on both branches for every finite t: no central contact, one cut",
        "master_hyperbola": "t_c(r) = (t_c(0) + 2 r tau2_c(0))/(1-r)",
        "L_cut_polynomial": "L^4 + 8 L^2 - 4 = 0", "L_cut": "sqrt(-4+2 sqrt(5))",
        "t_SSB": "-2*sqrt(5*sqrt(5)-11)", "t_SSB_value": _num(t_ssb_f),
        "tau2_at_SSB": _num(tau2_ssb), "density_numerator_at_0_SSB": _num(dens0),
    }
    return out


# =============================================================================
# 6. Corollary 3.3: participation ratios r(B)
# =============================================================================
N_F96 = 96


def t_c(r: float) -> float:
    return -2.0 * math.sqrt(2.0) * (2.0 - r) / (1.0 - r)


def r_of_spectrum(sq_masses: list[tuple[float, int]], k: int = N_F96) -> float:
    u2 = sum(m * c for m, c in sq_masses)
    u4 = sum(m * m * c for m, c in sq_masses)
    return u2 * u2 / (k * u4)


def r_of(bmat: np.ndarray) -> float:
    b2 = bmat @ bmat
    u2 = float(np.real(np.trace(b2)))
    u4 = float(np.real(np.trace(b2 @ b2)))
    return u2 * u2 / (bmat.shape[0] * u4)


def build_96(y_u, y_d, y_nu, y_e, m_r):
    p_lep = np.diag([1.0, 0.0, 0.0, 0.0])
    p_qrk = np.diag([0.0, 1.0, 1.0, 1.0])
    yu12 = np.kron(p_lep, y_nu) + np.kron(p_qrk, y_u)
    yd12 = np.kron(p_lep, y_e) + np.kron(p_qrk, y_d)
    y_mat = np.block([[yu12, np.zeros((12, 12))], [np.zeros((12, 12)), yd12]])
    s48 = np.block([[np.zeros((24, 24)), y_mat.conj().T], [y_mat, np.zeros((24, 24))]])
    t48 = np.zeros((48, 48), dtype=np.complex128)
    t48[0:3, 0:3] = m_r
    z48 = np.zeros((48, 48))
    dirac = np.block([[s48, z48], [z48, np.conj(s48)]])
    maj = np.block([[z48, t48.conj().T], [t48, z48]])
    return dirac, maj


def two_ray(dirac: np.ndarray, maj: np.ndarray) -> dict:
    pm = dirac / math.sqrt(float(np.real(np.trace(dirac @ dirac))))
    qm = maj / math.sqrt(float(np.real(np.trace(maj @ maj))))
    p2, q2 = pm @ pm, qm @ qm
    a_ = float(np.real(np.trace(p2 @ p2)))
    c_ = float(np.real(4 * np.trace(p2 @ q2) + 2 * np.trace(pm @ qm @ pm @ qm)))
    e_ = float(np.real(np.trace(q2 @ q2)))
    odd = max(abs(np.trace(pm @ qm)), abs(np.trace(p2 @ pm @ qm)), abs(np.trace(pm @ q2 @ qm)))
    cands = [0.0, 1.0]
    den = 2.0 * (a_ - c_ + e_)
    if den != 0.0:
        vs = (2.0 * a_ - c_) / den
        if 0.0 < vs < 1.0:
            cands.append(vs)

    def fv(v):
        return a_ * (1 - v) ** 2 + c_ * v * (1 - v) + e_ * v * v

    vbest = min(cands, key=fv)
    return {"A": a_, "C": c_, "E": e_, "odd_trace_max": float(odd),
            "dC_dv_at_0": c_ - 2 * a_, "dE_at_1": 2 * e_ - c_,
            "v_star": vbest, "r_Dirac": 1.0 / (N_F96 * a_), "r_Maj": 1.0 / (N_F96 * e_),
            "r_max": 1.0 / (N_F96 * fv(vbest))}


# Paper VIII fixed fixture (seed 20261207, Majorana block factor 100, as in Paper VIII's Script 1)
def paper8_fixture():
    rng = np.random.default_rng(20261207)

    def rand_sym():
        a_ = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        return 0.5 * (a_ + a_.T)

    def rand_antisym():
        a_ = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        return 0.5 * (a_ - a_.T)

    h, fm, g = rand_sym(), rand_sym(), rand_antisym()
    yu = h + 0.5 * fm + 1.0 * g
    yd = 0.7 * h + 0.4 * fm + 0.3 * g
    ynu = h - 1.5 * fm + 0.8 * g
    ye = 0.7 * h - 1.2 * fm + 0.2 * g
    mr = 100.0 * rand_sym()
    return build_96(yu, yd, ynu, ye, mr)


# Paper IX Witness A boundary vector and inputs (provenance: Paper IX Buttazzo-matched ancillary data,
# topdown_flavor_proton_and_lepto_results.json: self_consistent_MI_boundary.g2R_MI,
# witness_parameter_vectors.xA, and witness_{A,B,C}.high_scale.y_nu_over_y_t at M_I)
P9_G2R_AT_MI = 0.51089031116406
P9_M_I = 2.73e12
P9_V_HALF_MZ = 246.0 / math.sqrt(2.0)
P9_MU_MZ = np.array([1.23e-3, 0.620, 168.26])
P9_SIG_U_MZ = np.array([0.21e-3, 0.017, 0.75])
P9_MD_MZ = np.array([2.67e-3, 53.16e-3, 2.839])
P9_SIG_D_MZ = np.array([0.19e-3, 4.61e-3, 0.026])
P9_SU_UP_MI = np.array([0.000548564293333489, 0.27651242154138006, 83.33693153548064])
P9_SD_UP_MI = np.array([0.0012180164454758241, 0.024246320916417728, 1.1683006657998265])
P9_CKM_UP_MI = (0.22503937949541467, 0.046376624204684865, 0.004137675553320962, 1.1469606524605371)
P9_WITNESS_A_X = np.array([
    -0.3965974910669879, 3.2118646988518846, 0.19970323101380816, 2.0411445025804555, -2.2735937915225644,
    1.7940476772231544, -0.19516226418002594, 0.5740606494262992, 1.2574474073961681, 0.21943934598908313,
    -0.052267209481441625, 0.27389363978604386, -0.09660037856306256, 0.002726587524192178, -1.3869261968638207,
    -4.502289122969965, 1.1916793808050246, -4.5362876527712395, 0.14673960601324237, -0.479139976861024,
    -0.2530003848136291, 13.510317574568756, -0.12295461485747129, -1.6290909394496105, 13.144650379671258,
])
# Paper IX leading top + neutrino ratios y_nu / y_t at M_I (stored high_scale.y_nu_over_y_t)
P9_YNU_OVER_YT_MI = {
    "A": 0.3667371058478818,
    "B": 0.36956411261621774,
    "C": 0.3923462203457026,
}
P9_WITNESS_A_FR3_MI = 1.4748425587247451


def _ckm(s12, s23, s13, delta):
    c12, c23, c13 = math.sqrt(1 - s12 ** 2), math.sqrt(1 - s23 ** 2), math.sqrt(1 - s13 ** 2)
    ed = complex(math.cos(delta), math.sin(delta))
    em = ed.conjugate()
    return np.array([
        [c12 * c13, s12 * c13, s13 * em],
        [-s12 * c23 - c12 * s23 * s13 * ed, c12 * c23 - s12 * s23 * s13 * ed, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * ed, -c12 * s23 - s12 * c23 * s13 * ed, c23 * c13],
    ], dtype=np.complex128)


def paper9_witness_a():
    x = P9_WITNESS_A_X
    a1, a2, a3, b1, b2, logr, s_re, s_im = x[:8]
    qp = x[8:18]
    g12, g13, g23, ce, cu, cd = x[18:24]
    log_cr = x[24]
    md = P9_SD_UP_MI * np.exp(np.clip(qp[:3], -6.0, 6.0) * (P9_SIG_D_MZ / P9_MD_MZ))
    mu = P9_SU_UP_MI * np.exp(np.clip(qp[3:6], -6.0, 6.0) * (P9_SIG_U_MZ / P9_MU_MZ))
    s12 = float(np.clip(P9_CKM_UP_MI[0] + qp[6] * 0.0007, 0.15, 0.30))
    s23 = float(np.clip(P9_CKM_UP_MI[1] + qp[7] * 0.00085 * (P9_CKM_UP_MI[1] / 0.04182), 0.02, 0.08))
    s13 = float(np.clip(P9_CKM_UP_MI[2] + qp[8] * 0.00011 * (P9_CKM_UP_MI[2] / 0.00369), 0.001, 0.009))
    dlt = float(P9_CKM_UP_MI[3] + qp[9] * 0.027)
    v = _ckm(s12, s23, s13, dlt)
    r_, sc = 10.0 ** float(np.clip(logr, 0.2, 3.0)), complex(s_re, s_im)
    p_r = np.diag(np.exp(1j * np.array([a1, a2, a3])))
    p_l = np.diag(np.exp(1j * np.array([b1, b2, 0.0])))
    md_sym = np.diag(md).astype(np.complex128)
    mu_sym = p_r @ v.conj().T @ (p_l @ np.diag(mu) @ p_l) @ v.conj() @ p_r
    fm = (mu_sym / r_ - md_sym) / (sc - 1.0)
    hm = (sc * md_sym - mu_sym / r_) / (sc - 1.0)
    gm = 1j * np.array([[0.0, g12 * 1e-2, g13 * 1e-2], [-g12 * 1e-2, 0.0, g23 * 1e-1],
                        [-g13 * 1e-2, -g23 * 1e-1, 0.0]], dtype=np.complex128)
    yu = (r_ * (hm + sc * fm + cu * gm)) / P9_V_HALF_MZ
    yd = (hm + fm + gm) / P9_V_HALF_MZ
    ye = (hm - 3.0 * fm + ce * gm) / P9_V_HALF_MZ
    ynu = (r_ * (hm - 3.0 * sc * fm + cd * gm)) / P9_V_HALF_MZ
    mr = (10.0 ** float(np.clip(log_cr, 8.0, 16.0))) * fm
    f_r = 0.5 * (math.sqrt(2.0) * P9_G2R_AT_MI / P9_M_I) * (mr + mr.T)
    rho_a = float(np.linalg.svd(ynu, compute_uv=False).max() / np.linalg.svd(yu, compute_uv=False).max())
    fr3_a = float(np.linalg.svd(f_r, compute_uv=False).max())
    _check(abs(rho_a - P9_YNU_OVER_YT_MI["A"]) < 1e-13)
    _check(abs(fr3_a - P9_WITNESS_A_FR3_MI) < 1e-13)
    return build_96(yu, yd, ynu, ye, f_r)


def run_corollary_3_3() -> dict:
    rows = []

    def add(label, r, kind, note=""):
        rows.append({"row": label, "kind": kind, "r": _num(r, 10),
                     "t_c": "-inf" if r >= 1.0 else _num(t_c(r), 10),
                     "two_cut_at_t_minus_6p5": (r < 1.0 and -6.5 < t_c(r)), "note": note})

    add("pure control (r=0 by continuation)", 0.0, "control")
    d8, m8 = paper8_fixture()
    r8 = r_of(d8 + m8)
    add("VIII full benchmark, common scale", r8, "fixture", "seed 20261207, Majorana factor 100")
    add("three equal Majorana masses, six active modes", r_of_spectrum([(1.0, 6), (0.0, 90)]), "multiplicity")
    add("top only, twelve active modes", r_of_spectrum([(1.0, 12), (0.0, 84)]), "multiplicity")
    mi_trunc_rows = {}
    for w, rho in P9_YNU_OVER_YT_MI.items():
        rr = r_of_spectrum([(1.0, 12), (rho * rho, 4), (0.0, 80)])
        mi_trunc_rows[w] = rr
        add(f"IX Witness {w}, M_I leading top and neutrino modes", rr, "IX truncation")
    hier_gut = r_of_spectrum([(0.5 ** 2, 12), (0.45 ** 2, 4), (0.015 ** 2, 4), (0.01 ** 2, 12), (0.0, 64)])
    add("illustrative hierarchical GUT spectrum", hier_gut, "illustrative", "masses 0.5,0.45,0.015,0.01 x 12,4,4,12")
    tr8 = two_ray(d8, m8)
    add("VIII fixture, independent Dirac/Majorana scales (two-ray max)", tr8["r_max"], "two-ray")
    trA = two_ray(*paper9_witness_a())
    add("IX Witness A full matrix, Dirac ray", trA["r_Dirac"], "IX full matrix")
    add("IX Witness A full matrix, Majorana ray", trA["r_Maj"], "IX full matrix")
    add("IX Witness A full matrix, two-ray max", trA["r_max"], "IX full matrix")
    add("all 96 squared masses equal and positive", 1.0, "flat control")
    # checks against the series fixtures
    check("r_VIII_common", "double precision, fixed seed", 0.0369479053, _num(r8, 10), 2e-9, abs(r8 - 0.0369479053) < 2e-9)
    ok_ace = (abs(tr8["A"] - 0.01882446666) < 2e-9 and abs(tr8["C"] - 0.09144969398) < 2e-9
              and abs(tr8["E"] - 0.28280723126) < 2e-9)
    check("VIII_two_ray_ACE", "double precision", [0.01882446666, 0.09144969398, 0.28280723126],
          [_num(tr8["A"], 11), _num(tr8["C"], 11), _num(tr8["E"], 11)], 2e-9, ok_ace)
    check("VIII_two_ray_rmax", "exact quadratic selection polynomial", 0.5533578643, _num(tr8["r_max"], 10), 2e-9,
          abs(tr8["r_max"] - 0.5533578643) < 2e-9 and tr8["v_star"] == 0.0
          and tr8["dC_dv_at_0"] > 0 and tr8["dE_at_1"] > 0 and tr8["odd_trace_max"] < 1e-12)
    check("IX_MI_trunc_rows", "closed-form participation ratio from stored Paper IX y_nu/y_t at M_I",
          [0.1356413663, 0.1357961893, 0.1370743645],
          [_num(mi_trunc_rows[w], 10) for w in "ABC"], 2e-9,
          all(abs(mi_trunc_rows[w] - e) < 2e-9 for w, e in zip("ABC", (0.1356413663, 0.1357961893, 0.1370743645))))
    check("IX_WitnessA_full", "double precision, embedded Buttazzo-matched Paper IX boundary vector; "
          "exact interior stationary point of the quadratic selection polynomial",
          [0.1357924121, 0.0209533441, 0.1470971704],
          [_num(trA["r_Dirac"], 10), _num(trA["r_Maj"], 10), _num(trA["r_max"], 10)], 2e-9,
          abs(trA["r_Dirac"] - 0.1357924121) < 2e-9 and abs(trA["r_Maj"] - 0.0209533441) < 2e-9
          and abs(trA["r_max"] - 0.1470971704) < 2e-9 and 0.0 < trA["v_star"] < 1.0
          and trA["odd_trace_max"] < 1e-12)
    check("illustrative_GUT_r", "closed form", 0.1656147863, _num(hier_gut, 10), 2e-9, abs(hier_gut - 0.1656147863) < 2e-9)
    tc_targets = {"VIII full benchmark, common scale": -5.765368,
                  "VIII fixture, independent Dirac/Majorana scales (two-ray max)": -9.161074,
                  "top only, twelve active modes": -6.060915}
    ok_tc = all(abs(next(r_["t_c"] for r_ in rows if r_["row"] == k) - v) < 5.1e-7 for k, v in tc_targets.items())
    check("t_c_six_decimals", "closed form vs six-decimal table values", tc_targets, "within 5.1e-7", 5.1e-7, ok_tc)
    hier_ok = all(r_["two_cut_at_t_minus_6p5"] for r_ in rows
                  if r_["kind"] in ("fixture", "multiplicity", "IX truncation", "illustrative", "IX full matrix"))
    hier_ok = hier_ok and not any(r_["two_cut_at_t_minus_6p5"] for r_ in rows if r_["kind"] in ("two-ray", "flat control"))
    check("hierarchy_protection_t_minus_6p5", "t < t_c(r) test", "hierarchical rows two-cut; VIII two-ray and flat one-cut",
          hier_ok, 0, hier_ok)
    # Cauchy-Schwarz bound r <= rank/N_F on the multiplicity rows
    cs_ok = abs(r_of_spectrum([(1.0, 6), (0.0, 90)]) - 6 / 96) < 1e-15 and abs(r_of_spectrum([(1.0, 12), (0.0, 84)]) - 12 / 96) < 1e-15
    check("rank_bound_equality", "r = rank/N_F for equal nonzero masses", [6 / 96, 12 / 96], cs_ok, 1e-15, cs_ok)
    return {
        "rows": rows,
        "formula_IX_MI_trunc": "r = (12 + 4 rho^2)^2 / (96 (12 + 4 rho^4)), rho = y_nu / y_t at M_I",
        "two_ray_polynomial": "1/(N_F r(v)) = A (1-v)^2 + C v (1-v) + E v^2, v = h_M^2/(h_D^2+h_M^2)",
        "VIII_two_ray": {k: _num(v, 11) for k, v in tr8.items()},
        "IX_WitnessA_two_ray": {k: _num(v, 11) for k, v in trA.items()},
        "IX_inputs": {"g_2R(M_I)": P9_G2R_AT_MI, "M_I_GeV": P9_M_I,
                      "f_R": "sqrt(2) g_2R(M_I) M_R / M_I (symmetrized)",
                      "f_R3_MI_check": P9_WITNESS_A_FR3_MI,
                      "y_nu_over_y_t_at_MI": dict(P9_YNU_OVER_YT_MI)},
    }


# =============================================================================
# 7. Deterministic finite-N equilibria (Newton)
# =============================================================================
def finite_n_saddle(n: int, r: float, t: float, lo: float, hi: float) -> dict:
    m = n // 2
    u = np.linspace(lo, hi, m)

    def full(uu):
        return np.concatenate([-uu[::-1], uu])

    def resid(uu):
        x = full(uu)
        s = float(np.mean(x * x))
        cond = (t + 4.0 * s) < 0.0
        a = 12.0 * s + 2.0 * t + (2.0 * r * (-t - 4.0 * s) if cond else 0.0)
        diff = x[:, None] - x[None, :]
        np.fill_diagonal(diff, np.inf)
        f = 8.0 * x ** 3 + 2.0 * a * x - (2.0 / n) * np.sum(1.0 / diff, axis=1)
        return f, x, a, cond

    def jac(x, a, cond):
        diff = x[:, None] - x[None, :]
        np.fill_diagonal(diff, np.inf)
        wm = 1.0 / diff ** 2
        jm = np.diag(24.0 * x ** 2 + 2.0 * a) + (2.0 / n) * (np.diag(wm.sum(axis=1)) - wm)
        jm += (4.0 / n) * (12.0 - (8.0 * r if cond else 0.0)) * np.outer(x, x)
        jp = jm[m:, :]
        return jp[:, m:] - jp[:, :m][:, ::-1]

    f, x, a, cond = resid(u)
    fn = float(np.max(np.abs(f[m:])))
    it = 0
    while fn > 1e-13 and it < 60:
        it += 1
        delta = np.linalg.solve(jac(x, a, cond), -f[m:])
        step = 1.0
        while True:
            un = u + step * delta
            if np.all(np.diff(un) > 0) and un[0] > 0:
                fnew, xn, an, cn = resid(un)
                fnn = float(np.max(np.abs(fnew[m:])))
                if fnn < fn:
                    break
            step *= 0.5
            if step < 1e-12:
                raise RuntimeError("line search failed")
        u, f, x, a, cond, fn = un, fnew, xn, an, cn, fnn
    full_f = float(np.max(np.abs(f)))
    return {"N": n, "r": r, "t": t, "iterations": it, "residual_inf": full_f,
            "trace": float(abs(np.sum(x))), "s": float(np.mean(x * x)), "a": float(a),
            "condensed_branch": bool(cond), "smallest_positive_eigenvalue": float(u[0]),
            "largest_eigenvalue": float(u[-1])}


def run_saddles() -> list:
    targets = {(32, 0.5): 0.8655701091, (64, 0.5): 0.8393695832, (32, 1.0): 0.0266914151, (64, 1.0): 0.0133309195}
    out = []
    ok = True
    for (n, r), tgt in targets.items():
        lo, hi = (0.82, 1.4) if r == 0.5 else (0.01, 0.65)
        sd = finite_n_saddle(n, r, -16.0, lo, hi)
        good = sd["residual_inf"] < 1e-10 and sd["trace"] < 1e-13 and abs(sd["smallest_positive_eigenvalue"] - tgt) < 2e-7
        ok = ok and good
        out.append({k: (_num(v) if isinstance(v, float) else v) for k, v in sd.items()} | {"target": tgt, "passed": good})
    check("finite_N_saddles", "Newton with ordered line search, G=1, t=-16", {f"N={k[0]},r={k[1]}": v for k, v in targets.items()},
          [o["smallest_positive_eigenvalue"] for o in out], 2e-7, ok)
    return out


# =============================================================================
# main
# =============================================================================
def main() -> None:
    thm21 = run_theorem_2_1()
    cor22 = run_corollary_2_2()
    sym = run_symbolic()
    cor33 = run_corollary_3_3()
    saddles = run_saddles()
    phase_r = [0.0, 1.0 / 16.0, 1.0 / 8.0, 0.1656147863, 0.5, 0.5533578643, 0.9, 1.0]
    phase_curve = [{"r": _num(r, 10), "t_c": "-inf" if r >= 1.0 else _num(t_c(r), 10)} for r in phase_r]
    result = {
        "schema_version": SCHEMA_VERSION,
        "script": Path(__file__).name,
        "threads": 1,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": __import__("scipy").__version__, "sympy": sp.__version__},
        "checks": CHECKS,
        "tables": {
            "ko": thm21["ko_rows"],
            "frozen_trace_identity": thm21["trace_rows"],
            "internal_first_order": thm21["internal_first_order"],
            "product_first_order": thm21["product_first_order"],
            "A2_span_rank_N2": thm21["A2_span_rank_N2"],
            "gauge": cor22,
            "symbolic": sym,
            "hierarchy": cor33,
            "saddles": saddles,
        },
        "figure_data": {"phase_curve": phase_curve},
        "all_passed": all(c["passed"] for c in CHECKS),
    }
    text = json.dumps(result, indent=2, sort_keys=False, allow_nan=False)
    if "--no-write" not in sys.argv[1:]:
        OUT_JSON.write_text(text + "\n", encoding="ascii", newline="\n")
    elapsed = time.perf_counter() - T_START
    stdout_obj = dict(result)
    stdout_obj["elapsed_s"] = round(elapsed, 3)
    sys.stdout.write(json.dumps(stdout_obj, allow_nan=False) + "\n")
    if not result["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
