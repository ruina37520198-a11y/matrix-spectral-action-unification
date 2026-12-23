Paper XVIII Ancillary Verification Suite
========================================

Manuscript:
  First-Principles Entire-Function Fluctuation-Dissipation, Non-U(1)_B
  Single-Benchmark Unification of 205-Scalar Pati-Salam + 10_F, No-Go D,
  and Reheating Freeze-In Cosmology
  (first_principles_entire_fd_unified_205sc_nonu1b_and_nogo_d.tex)

Environment & Determinism
-------------------------
- Python 3.10+ with NumPy, SciPy, and SymPy ONLY (zero PyTorch / GPU deps).
- Every script sets OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 internally and is
  100% self-contained inside anc/ (zero imports from earlier paper directories).
- Run in order under:
    PYTHONHASHSEED=0 python3 -B <script>
  (on Windows PowerShell: $env:PYTHONHASHSEED='0'; python -B <script>).
- All scripts, JSON outputs, README.md, and SHA256SUMS.txt use pure 7-bit ASCII
  and Unix LF (\n) line endings.

Scripts and Outputs (run in sequence 1 -> 2 -> 3 -> 4)
------------------------------------------------------
1. verify_pure_master_entire_fd_and_rz_hmc.py
   -> pure_master_entire_fd_and_rz_hmc_results.json (~66 s on 16 cores)
   Verifies Theorem 2.1 (SymPy proof of exact all-orders non-polynomial FD
   Xi_entire = N_F Var_0(Tr_M F'(D_M^2)) / <Tr_M F''(D_M^2)>_0, exact two-term
   R_Z factorization, exact single-parameter kappa = N_F Lambda^2 / alpha
   rescaling of the pure 6-symbol master action, and 1D quadrature cumulant
   check to 3.77e-8) and Proposition 2.2 (17 equilibrated 4D (4,0) WH-HMC
   ensembles across N = 4..7, 0 divergences, split-Rhat <= 1.025, virial
   |z| <= 2.03 asserted < 3.5, 3-sigma Xi < 11/6 asserted, 4-chain independent
   standard errors, and exact ensemble-expectation ratios
   R_Z = (<Z_4>_0 / <Z_kin>_0)^2 over ALL positive Laplacian modes for both
   g_2 = 0 pure master action and g_2 = -0.30 deformed geometric phase).

2. verify_nogo_d_and_exact_17c_nonu1b_algebra.py
   -> nogo_d_and_exact_17c_nonu1b_algebra_results.json (~2 s)
   Verifies Theorem 3.1 (SymPy proofs of charge-conjugation-extended No-Go C,
   exact trigonometric mass identity m_B^2 + m_12^2 = -lam_p/2 - c_5 sin(2b)
   (1 - sin(2b))/(4 cos(2b)), No-Go D competing-minimum floor
   lam_SM > (1/2) cos^2(2 beta) c_1, and negative-portal magic line witnesses at
   tan(beta) in {2.0, 2.5, 3.5} with m_B^2 + m_12^2 > 0, f'' > 0, Q_4 > 0) and
   Theorem 3.2 (exact Molien-Weyl Hilbert-series completeness proof dim = 17,
   exact-rational 17x17 evaluation matrix certifying rank = 17, complete
   17-coupling general non-U(1)_B CPV 16-scalar G_3221 x U(1)_PQ algebra closed
   to <= 9.7e-15 including 48-Weyl + 10-Weyl real SO(10) 10_F box and
   off-diagonal B <-> Btilde Gamma_8 to 5.3e-15, M_X canonical G_8^-1/2
   orthogonalization, and exact-rational 6x6/7x7 Sylvester-minor global-minimum
   (mod gauge/PQ orbits) plus exact-rational S^13/S^15 BFB bounds certifying
   Q_6 - 12 b I_6 > 0 and Q_7 - 16 b I_7 > 0 directly in Fraction arithmetic).

3. verify_unified_205sc_10f_single_benchmark.py
   -> unified_205sc_10f_single_benchmark_results.json (~480 s)
   Imports sibling Script 2 and loads Script 1 JSON. Verifies Theorem 4.1 & Proposition 4.2:
   exact 205-scalar 60-coupling G_422 x U(1)_B x U(1)_PQ algebra (65 analytical
   Hessians FD <= 3.7e-11, full SU(4)_C Casimir matrix check, S_60 <= 8.8e-15,
   G_60 <= 6.2e-15, CW_205 = 1.4e-16, exact 3-gen 48-Weyl U(1)_B/CP-even 60-c
   fermion-box closure 4.7e-15 plus 10_F |sigma|^4 box), exact single-irrep
   O_det^(35bar, 1_R) symmetrizer verified via exact SU(4)_C Casimirs
   C_2(35bar)=12, C_2(20')=6 (err 1.9e-15, tracking 1-loop RG change along 20')
   + exact integer kappa_diff = 1 O_diff = (t_B - n_Delta)^2, 63-block
   equivariant SOS verifier on S^204 (exact-rational Gram blocks + 200-pt
   out-of-sample <= 3.2e-15, including Gram-map and norm-polynomial numerical
   cushion), exact 4-scale EFT tower with SO(10) y_sigma splitting (M_6F > M_4F),
   exact tree-level H_15 radial Schur-complement shift at M_C (100-pt independent
   FD err <= 3.6e-9), R_Z-scaled M_X non-U(1)_B boundary + unscaled [M_C, M_X]
   3-gen box & separate upper-theory Phi/Sigma off-diagonal wavefunction drift
   (sum-id err 2.2e-14, exact 0.0 cross-leakage), exact tree-level saxion Schur
   decoupling at M_sigma (err <= 6.1e-16), 21-slice sampled Q_7/Q_6 checks,
   19-observable flavor (incl. signed CKM Jarlskog err 1.1e-19), unflavored
   signed W_R leptogenesis (eta_B = +6.12e-10), exact 14x14 tachyon-free Hessian
   (incl. eh zero-mode check <= 1.9e-16), consistent R_Z(avg) anchors U1_PURE6SYM
   and U2_WH_DEFORM, gravity sensitivity checks, and 7-point PDG 2024
   (m_t = 172.57 +/- 0.29 GeV) rematched + raw fixed-lam_BD_perp scans.

4. verify_colored_10f_freezein_and_subtraction_scorecard.py
   -> colored_10f_freezein_and_subtraction_scorecard_results.json (~48 s)
   Loads Scripts 1, 2, 3 JSONs with strict cross-file anchor provenance checks
   and exact 2-loop running alpha_s(M_6), alpha_L(M_4), alpha_R(M_4).
   Verifies Proposition 5.1 (Gondolo-Gelmini thermal identity to 1.8e-16, QCD
   gg -> D_X D_Xbar 7/48 threshold to 2.7e-8, general non-Abelian VV -> f fbar
   vs QCD to 1.0e-15, complete LO G_3221 EW 4_F threshold 108 pi a^2 beta / s
   to 4.7e-9 across all g_* = 128.0 charged fermions/scalars/gauge bosons,
   numerical gamma/T^13 peak T*/M_6 = 0.2033, heavy-isotope benchmark
   Y_iso = 1e-28 * (n_B/s) = 8.70e-39 with n_H ~ n_B plus literal n_H = 0.75 n_B
   cross-check, exact GKR H(T) = (5/2) H_RD(T_RH) (T/T_RH)^4 overflow-free
   nonlinear Boltzmann ODE on scale-clustered grids cross-checked against quad
   to <= 3.4e-5 + analytic late-time tail, strict T_RH <= T_max <= M_6 < v_sigma
   cap, GKR isocurvature cap for H_I <= 1e7 GeV, formal equal-T_RH and
   leptogenesis-scale T_max ceilings for locked vs. unified Decoupled-DM M_6F,
   plus parametric SO(10) coset 3-body decay estimate and direct/summed 4_F + 6_F
   100% and 1% DM ceilings) and compiles the dynamic Paper XVI -> Paper XVIII
   subtraction, honest remaining-UV-input (incl. kappa, theta_i, cosmological
   constant), and falsification scorecards.

Checksums
---------
SHA-256 digests for README.md, all 4 scripts, and all 4 deterministic JSON
outputs are recorded in SHA256SUMS.txt.
