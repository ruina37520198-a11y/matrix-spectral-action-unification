# Ancillary Material for Paper XII (Part II, Paper 2)

Manuscript: *Chiral Fermion Pfaffians, Interacting Scalar Backreaction, and Stability Selection in Matter-Coupled Barrett Matrix Geometries*

All scripts are pure 7-bit ASCII Python 3 programs requiring only `numpy`, `scipy`, and `sympy`. Reference environment used to generate the archived JSON payloads and SHA-256 digests: Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, SymPy 1.14.0 on Windows x86_64. Single-threaded BLAS is enforced internally (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), and `PYTHONHASHSEED=0` is set externally in the command line below. Same-environment reruns reproduce the JSON payloads byte-for-byte (including across worker counts for Script 3); an independent OpenBLAS Haswell dispatch on the same hardware also passes all deterministic script assertions within their script-specified tolerances, which define the acceptance criteria for alternate BLAS or platform builds (exact algebraic, Pfaffian, and symbolic checks enforced at their script tolerances---`<= 1e-10` for Tier 2 log-determinants and kernel counts, `<= 1e-11` to `1e-12` for Tier 1 and dilation identities---finite-difference error monitors to their script tolerances, and individual HMC Metropolis trajectories reflecting BLAS rounding while maintaining statistically consistent ensemble averages).

## Files

1. `verify_pfaffian_sign_and_virial.py` -> `pfaffian_sign_and_virial_results.json`
   - Zero Monte Carlo / zero HMC (< 35 s single-threaded).
   - Verifies Theorem 2.1: all 14 Barrett `(p,q) x F_1` signatures at `N=1,2` (6 skew-symmetric, 8 numerically verified symmetric `M^T = +M` at both `N=1` and `N=2`, 2 chiral-nonzero `(4,0)` and `(0,4)`); all 7 pure-Barrett skew signatures `(0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(4,0)` including `(0,4)` `+1`, `(4,0)` `(-1)^N`, and `(0,3)` `IMAG+-`/`REAL+-`; full doubled Pfaffian positivity across all 6 unfluctuated skew product signatures and all 4 even skew signatures under arbitrary `J`-compatible `gamma`-anticommuting perturbations at `N=1,2` (with direct `det(W_pair) = +1` verification, contrasted against real sign flips on odd `(0,3),(3,0)`); 3-generation 96-dim `(4,0) x F_3` complex Yukawa + `3x3` Majorana `M_R`; and the three-tier hierarchy on `(4,0) x F_1` (`N=2`, `dim=512`), including genuine represented-algebra `U(1)_em` inner fluctuations from the skew-Hermitian generator `T_em` in `pi_F(A_SM)` (`[D_F, T_em] = 0`, `T_em + J_F T_em J_F^{-1} = i Q_em`), global Schur-complement positivity on both Higgs-only (`0.4152`) and combined Grav+QCD+QED+Higgs (`0.4692`) rows, Tier 2 modulus `I_2 + t*phi_0` on `seed=501`, and Tier 3 complex-phase witnesses (including `SU(2)_L` at `D_F = 0`).
   - Verifies Theorem 3.1: exact chiral Pfaffian radial dilation exponent `K = N_F N^2` on `(4,0) x F_1` (general `N=1,2` and traceless `N=2`); SymPy massive virial identity (for the double-trace saddle action) and massless radial exponent `Delta_rad = (N_F - N_S + 8)N^2 + (N_S - 8)` including endpoints `N_S = 8, 9, 104, 105`; and all three reducible strata of `Delta_D` across `(0,1)`, `(2,0)`, and `(4,0)` (generic `1 + (N-1)`, maximal torus, and the repeated-block line stratum `X_a = x_a diag(1,...,1,-(N-1))` with ambient codimension `c = M(N^2-2)-2(N-1)`, `c - 8q = 14N - 22 > 0`, asymptotic necessary bound `N_S <= 8`, and direct `D_M` matrix diagonalization on `(4,0)` at `N=3,4` plus analytic `N=10` check).

2. `verify_phase_competition_and_phi4_gap.py` -> `phase_competition_and_phi4_gap_results.json`
   - Zero Monte Carlo / zero HMC (< 5 s single-threaded).
   - Verifies Theorem 4.1: SymPy proof and numerical generator-by-generator verification of universal `2 d_V` spinor shielding across all 14 generators of `(1,0)`, `(0,1)`, `(2,0)`, `(1,1)`, `(4,0)`; parametric two-scale heavy-`r` vs ultralight-`<mu^{-2}>_F` contrast; and deterministic `N=32` eigenvalue effective-potential Newton stationary points on anticommutator `(1,0)` (`D_M = {H, .}`), comparing unconstrained pure-gravity and prescribed determinant-weight (`kappa_F = 1/4`) asymmetric stationary points alongside traceless boson-vs-determinant-vs-`phi^4` competition.
   - Verifies Theorem 5.1: SymPy double-trace `O(N_S)` `phi^4` gap equation & massless dynamic mass `m_{eff,0}^2 = sqrt(lam_S)`; critical `lam_S` rescue table; exact 1D adaptive quadrature along `z = sigma_* + i y` reporting both saddle/1-loop action relative errors and `Z_saddle / Z_exact` at `N_S in {4, 68, 188, 602}`; envelope-theorem force check against central FD on `(2,0)` at `m_S^2 = 0`; and the single-trace matrix Schwinger-Dyson gap equation verifying iterative convergence from a non-isotropic start at `D_M = 0`, uniform dressing on symmetric `N=2`, bulk-over-edge dressing on equally spaced `N=8`, reversed edge-over-center dressing on edge-clustered `N=5`, and convergence on non-commuting `(2,0)` (`N=4`), with all residuals verified `< 1e-13`.

3. `verify_4d_chiral_fermion_and_phi4_hmc.py` -> `4d_chiral_fermion_and_phi4_hmc_results.json`
   - Seeded deterministic multi-chain CPU HMC (~2-3 min on `--workers 8`, 80 chains across 20 points, 4 cold/hot chains per point, exact `T = 1.0` momentum normalization, 0 divergences, exact virial checks on every row, split-Rhat, exact Geyer 1992 initial-positive-sequence ESS across all `n` lags via FFT, per-half near-constancy guard `var <= 1e-24` before variance pooling at archived observable scales, and both H-type and L-type 4D finite-difference gradient self-tests).
   - Suite A (24 chains): 4D `(4,0)` `N=4` pure-quartic (`g_2 = 0`) fermion-driven condensate & scalar competition (`Pure`, `Ferm-only`, `SM4`, `PS68`, `Light-Sigma 188`, `SO(10) 602`).
   - Suite B (32 chains): 4D `(4,0)` `N=4` spinor-dimension shielding (`2 d_V = 8`) at `m_S^2 = 1.0` vs collapse at `m_S^2 = 0.25`, chiral fermion lift, perturbative `phi^4` rescue (`lam_S = 1.0`), and massless IR cure (`m_S^2 = 0, lam_S = 2.0`).
   - Suite C (24 chains): 2D `(2,0)` `N=8` perturbative `phi^4` rescue of `SO(10) 602` collapse plus direct un-integrated coupled `(H, phi)` vs Hubbard-Stratonovich saddle cross-check at `N=4, N_S=16, m_S^2=0.25, lam_S=1.5`.

4. `SHA256SUMS.txt`: SHA-256 digests of all ancillary files.

## Reproduction Commands

```sh
PYTHONHASHSEED=0 python3 -B verify_pfaffian_sign_and_virial.py
PYTHONHASHSEED=0 python3 -B verify_phase_competition_and_phi4_gap.py
PYTHONHASHSEED=0 python3 -B verify_4d_chiral_fermion_and_phi4_hmc.py --workers 8
sha256sum -c SHA256SUMS.txt
```
