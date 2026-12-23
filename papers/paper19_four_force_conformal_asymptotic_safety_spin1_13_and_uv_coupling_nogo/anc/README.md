Paper XIX Ancillary Verification Suite
======================================

Manuscript:
  Conformal Asymptotic Safety, Shifted Entire-Kernel Species-Scale Locking,
  Spin(1,13) Ghost Classification, and UV Coupling Obstructions (No-Go E-G)
  with Single-Parameter Consolidation
  (four_force_conformal_asymptotic_safety_spin1_13_and_uv_coupling_nogo.tex)

Environment & Determinism
-------------------------
- Python 3.10+ with NumPy, SciPy, and SymPy ONLY (zero PyTorch / GPU deps).
- Every script sets OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 internally and is
  100% self-contained inside anc/ (zero imports from earlier paper directories).
- Run under:
    PYTHONHASHSEED=0 python3 -B anc/<script>.py
  (on Windows PowerShell: $env:PYTHONHASHSEED='0'; python -B anc/<script>.py).
- All scripts, the shared core module, JSON outputs, README.md, and
  SHA256SUMS.txt use pure 7-bit ASCII and Unix LF (\n) line endings.

Shared Module
-------------
- p19_exact_205sc_core.py
  Self-contained 205-scalar / 16-scalar exact algebra, 63-block equivariant
  S^204 rational SOS certifier, exact-rational 6x6/7x7 Sylvester certifier,
  3-generation non-U(1)_B CPV Yukawa tower, H_15 and saxion Schur matching,
  14x14 physical Hessian, and Paper XVIII Proposition 2.2 WH-HMC gravity anchors.

Scripts and Outputs (independent; runnable in any order)
--------------------------------------------------------
1. verify_conformal_as_and_shifted_entire_kernel.py
   -> conformal_as_and_shifted_entire_kernel_results.json (~1 s)
   Verifies Theorem 2.1 (exact SymPy Litim Q-functionals Q_1=2k^2, Q_2=k^2,
   Type II spectral scalar weight 1-6*xi vs. Type I bare-Laplacian weight
   1-3*xi within the one-loop Newton-coupling truncation at canonical DEP 2014
   B_grav=46 alongside 44 and 60 across 9 spectra, including G_422 with H_adj
   N_W=74 and SO(10) 54_R 328/373-sc sensitivity: xi=1/6 rescues G_422 under
   Type II, while under Type I G_422 fails at +76.5 and 319-sc SO(10) with
   45_R survives marginally at g*=4.435; exact rational 1-loop gauge betas
   b_422=(-1, 8/3, 28/3) from S_real=(54,32,72), G_422 MX->Lambda_sp splitting
   3.032 [7.01%], and SO(10) b_10=-34/3, -10/3, -2) and Proposition 2.2 (assumed
   continuum cutoff dual f_WH(v)=v e^{-a v} yields M_0=0 killing a_4 YM/Higgs;
   shifted f_c(v)=(c_0+v)e^{-a v} at canonical c_0=1 places Lambda_WH=1.3506e17
   GeV at alpha*=0.022432 within 5.67% of pure-G_422 Lambda_sp(363 dof)=1.2782e17
   GeV for N_W=58 and 3.63% of Lambda_sp(343 dof) for minimal M_4(C)-unital
   N_W=48 [27.07%/45.68% vs. 525-/690-dof SO(10)], auditing shifted-kernel
   heavy-fermion mass resummation at m=Lambda_sp vs 3.2 Lambda_WH, Paper VIII
   Thm 4.1 real/complex pole caveat, and primary unsplit vs. Paper XVIII 2-step
   split M_sigma cross-check: alpha* +1.45%, Lambda_WH +0.80%).

2. verify_spin1_13_clifford_and_palatini_ghost_nogo.py
   -> spin1_13_clifford_and_palatini_ghost_nogo_results.json (~1 s)
   Verifies Theorem 3.1 (exact 128x128 Cl(1,13) with eta=diag(-1,+1^13) err=0,
   chiral 64_+ = (32 in (2L,16)) + (32 in (2R,16bar)) with 0 mirrors, and
   pseudoreal B*B=-I forbidding single-copy Majorana-Weyl so unconstrained
   64_+ encodes two LH 16 families while single-family MW with Lorentzian
   Spin(1,3) x compact Spin(10) requires Spin(3,11)/Spin(11,3)),
   Proposition 3.2 (exact 91x91 so(1,13) Killing signature 78 compact vs. 13
   non-compact, ad vs. 12 Tr_vec err=2.96e-16, exhaustive 4095-pair spinor
   closure 1.11e-16, Tr_64+(Sigma_I Sigma_J) = (2/3) K_IJ to 2.22e-16,
   C_2^{SO(10)}=45/4 [std 45/8], and three-way ghost classification favoring
   model-level Palatini/Plebanski auxiliary connections among three options),
   and Proposition 3.3 (no unital *-rep on 6_F since dim 6 not in 4Z +
   nonlinearity witness 27.84 vs. 32-dim M_4(C) adjoint bimodule with separate
   SU(4)_C-invariant mass M_adj I_16 + seed Y_0=diag(1,1,1,-3), obeying
   KO-6/zero-order/first-order across 20 random pairs to <= 7.94e-15, exact
   REAL-coefficient 32x32 inner-fluctuation span rank 16=1+15 containing all
   15 real H_15 generators to 3.07e-15; scoped as algebraic origin outside the
   minimal Prop. 2.2 / Table 1 N_W=58 trace).

3. verify_uv_coupling_obstructions_nogo_efg.py
   -> uv_coupling_obstructions_nogo_efg_results.json (~240 s)
   Imports local p19_exact_205sc_core.py. Verifies Theorem 4.1 (No-Go E:
   exact SymPy + 205-sc/16-sc proof that positive-measure D_M cumulants yield
   direct UV Delta c_3 = Delta c_5 = 0 and negative-semidefinite Hessian
   -sigma_F^2 c c^T [rank 1 for sigma_F^2 > 0, rank 0 at sigma_F^2 = 0],
   unable to generate positive SOS), Theorem 4.2 (No-Go F: exact 4.118x color-
   democratic BFB wall on Delta_R^(dem) = (I_4/2) x D_0 blocking the 126bar
   channel across all 3 primary anchors + U1 R_Z(UV) and leaving c_5/lam_p
   positive across 11 sampled points on the U1 R_Z(IR) sliver, refuting fake
   root u_126*=0.58088; wall-extended 196-pt 3D grid [-0.718,0.718]^2 x
   [0.46,0.5195] with lam_s>0.05 yielding 15 BFB-prefiltered physical-sign
   points with 0/15 passing S^204(MX)/S^204(MC)/Q_7/Q_6; traceless T_{15,R}
   failing S^204/Q_6 certificates on both tested 1D rays; AS lambda_188(MX)=0,
   positive D-term scan, and parametric 1-loop box estimate), and Theorem 4.3
   (No-Go G: exact D_5 Weyl/Casimir formulas for Sym^2(126bar_C) = 54_20 +
   1050bar_36 + 4125_48 + 2772bar_60, direct 210x210 verification of ||W.1 W||^2
   = (5/2)||W||_ext^4 - ||(G_4)_45||^2 to 1.04e-16 [2.21e-15 via G_4],
   uniqueness of 4125 with |c_5|/|c_3| = (5/3) sin^2(alpha) checked for alpha
   in {45, 54, 63} deg, fine 1D pure-4125 scan [0.5, 2.5], and 133-pt 4125 +
   ||H^* . W||^2 2D scan capping lam_SM <= -0.43182 among the 20 physical-sign
   points).

4. verify_single_param_411_three_anchor_consolidation.py
   -> single_param_411_three_anchor_consolidation_results.json (~829 s)
   Imports local p19_exact_205sc_core.py. Verifies Proposition 5.1 (exact 3 -> 1
   collapse to single positive coupling lam_SOS along (4, 1, 1) with exact
   algebraic norm-square positivity across ALL THREE Paper XVIII first-
   principles WH-HMC gravity anchors: U1_N7 lam_SOS*=0.953761 with 21/21 Q_7,
   21/21 Q_6, 3/3 63-block S^204 SOS, and 14x14 Hessian [7 zero + 7 positive
   heavy modes] to 3.33e-16; U1_N6 0.953160; U2_N7 0.964486; plus U1 R_Z(IR)
   and R_Z(UV) spread with rounded selected minimum rational pivots) and
   Proposition 5.2 (4 tested rational ratio rays all passing sampled gates;
   6-shift PDG 2024 +/-1 sigma passing 6/6 after single-parameter rematching
   while frozen-lam_SOS* passes 6/6 S^204(MC)/Q_7 and 3/6 Q_6(MI) with 3/6 Q_6
   FAIL where lam_SM<0; plus +/-0.5 sigma nonlinear-vs.-linear response check
   consistent with the re-unified M_X/M_C lever arm).

Checksums
---------
SHA-256 digests for README.md, p19_exact_205sc_core.py, all 4 scripts, and all
4 deterministic JSON outputs are recorded in SHA256SUMS.txt.
