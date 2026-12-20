# Ancillary Verification Material (Paper XI)

This directory contains three standalone, deterministic Python verification scripts
and their generated reference JSON outputs for:

> *Matter-Coupled Barrett Matrix Geometries: Internal Spectra, Scalar Determinants, and Reflection Positivity*

Scripts 1 and 2 verify every analytic theorem, corollary, and proposition in
Sections 2--5 without Monte Carlo sampling, HMC, or random ensembles; each runs in a
single process on one thread in under 5 seconds of wall time (including interpreter
and SymPy start-up). Script 3 runs the supplementary seeded CPU Hamiltonian Monte
Carlo (HMC) verification suite of Section 6 (108 independent chains across 27
parameter points; ~3 minutes wall time on 8 single-threaded workers). Every script
exits with status 1 if any check fails.

## Requirements

- Python >= 3.10
- `numpy`, `scipy`, `sympy` (`mpmath` is used by SymPy)
- Reference environment for byte-exact JSON reproduction: Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, SymPy 1.14.0, mpmath 1.3.0 (Windows x86_64), single-threaded BLAS.

All three scripts set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`NUMEXPR_NUM_THREADS` to `1` before importing numerical libraries, and set
`sys.dont_write_bytecode = True` (Script 3 also sets `PYTHONDONTWRITEBYTECODE=1` for
worker processes, so no `__pycache__` is created).

## Output convention

Each script writes its reference JSON file next to itself (ASCII, LF line endings) and
prints the same JSON object to stdout with one additional field, `elapsed_s` (Script 3
stdout adds both `elapsed_s` and `workers_used`); the
option `--no-write` skips the file write (Script 3 also supports `--workers N` and
`--out PATH`). The written files contain no timing information, so their SHA-256
digests are stable across reruns in the reference environment. Top-level fields for
Scripts 1 and 2: `schema_version`, `script`, `threads`, `environment`, `checks` (each
with `id`, `method`, `expected`, `actual`, `tolerance`, `passed`), `tables`,
`figure_data`, `all_passed`; Script 3 uses `blas_threads_per_worker`, `master_seed`,
and `diagnostics_convention` in place of `threads` and omits `figure_data`. Computed floating-point values are
rounded to a fixed number of significant digits per field (Scripts 1 and 2: 12 by
default, 10 for participation ratios and cut boundaries in the hierarchy rows,
the phase curve, and the `actual` fields of `r_VIII_common`, `VIII_two_ray_rmax`,
`IX_MI_trunc_rows`, `IX_WitnessA_full`, and `illustrative_GUT_r`, and 11 for
`VIII_two_ray_ACE.actual` and the full two-ray records including derived fields;
Script 3: 10 significant digits);
embedded provenance inputs (Paper IX boundary data) are stored at full double
precision; exact quantities (rationals, radicals, `"-inf"`) are stored as strings.

## Scripts and outputs

1. `verify_product_axioms_and_hierarchy_transition.py` -> `product_axioms_and_hierarchy_transition_results.json` (36 checks)
   - Verifies Theorem 2.1: exact Gaussian-integer Clifford modules, real structures and Barrett Dirac operators at $N=2$ for the twelve signatures $(1,0)$, $(0,1)$, $(2,0)$, $(1,1)$, $(0,2)$, $(3,0)$, $(0,3)$, $(4,0)$, $(3,1)$, $(2,2)$, $(1,3)$, $(0,4)$ and the two supplemental signatures $(2,1)$, $(1,2)$; products with a generation-one copy of the Paper VIII internal triple ($Y_\nu,Y_u,Y_e,Y_d=1,2,3,5$, $M_R=1$); both values of the twist exponent $b$ in $J=J_M\otimes(J_F\gamma_F^b)$ tested, with $b=1$ selected exactly for $s_M\in\{2,3,6,7\}$ on all 14 rows and $JDJ^{-1}\neq\pm D$ for the other value of $b$; spatial order zero and order one on all matrix-unit pairs; internal order one on all $24\times 24$ Standard Model and $40\times 40$ Pati--Salam generator pairs, the Majorana residual $\Vert[[D_F,P_0],1-P_0]\Vert_{\mathrm{HS}}^2=2$, the quark--lepton splitting residual $5=|Y_\nu-Y_u|^2+|Y_e-Y_d|^2$ on the right-to-left particle arrow (the reverse particle arrow supplies another 5, for 10 in total; the conjugate sector contributes nothing), and zero residual for $M_R=0$, $Y_\nu=Y_u$, $Y_e=Y_d$; product order one on real-algebra generating sets for $(1,0)$, $(0,1)$, $(2,0)$, $(1,1)$; and $\operatorname{Tr}D^4=N_FT_4+2T_2U_2+nU_4$ exactly on all 14 product rows (coefficient 6 off by $4T_2U_2$).
   - Verifies Corollary 2.2: gauge Lie algebra dimensions $(13,14)$ at $N=1$ and $(50,59)$ at $N=2$ for real versus complex matrix amplification (algebra, skew-adjoint and image dimensions by rank of integer Gram matrices modulo $2^{31}-1$, confirmed by double-precision spectral gaps), kernel dimensions $0$ and $1$, and the full two-sided coefficient span $\dim\mathrm{span}\{L_aR_b\}=16$ on $M_2(\mathbb{C})$.
   - Verifies Theorem 3.1 and Proposition 3.2 symbolically (SymPy): the frozen dilation identity, the virial elimination $2N_FX(g_2+2g_4X)=m_{\mathrm{dof}}/n-4N_Fg_4(Y-X^2)$ and the scaled $(0,1)$ threshold $(1-N^{-2})/4\to 1/4$, elimination of the global amplitude, the condensed Euler shift $u=(1-r)t-2r\hat\tau_2$, the one-cut resolvent expansion at infinity, the central contact point, the two-cut endpoints, $t_c(r)=-2\sqrt2(2-r)/(1-r)$ with the branch condition $t_c+4s=-2\sqrt2/(1-r)$, the $r=1$ result $a\ge 4s>0$ for symbolic $s>0$ and every $t$ ($a=4s$ on the condensed branch, $a=4s+2(t+4s)$ on the uncondensed branch), the master hyperbola at $(u_c,x_c)=(-4\sqrt2,\sqrt2)$, and $t_{\mathrm{SSB}}=-L_{\mathrm{cut}}-L_{\mathrm{cut}}^3/2=-2\sqrt{5\sqrt5-11}=-0.849328882$ with $L_{\mathrm{cut}}^4+8L_{\mathrm{cut}}^2-4=0$, $\hat\tau_2=0.424664$ and density numerator $4.447144$ at the origin.
   - Verifies Corollary 3.3: participation ratios $r(B)$ and cut boundaries for the Paper VIII fixed fixture (seed 20261207, Majorana block factor 100: common-scale $r=0.0369479053$; two-ray coefficients $(A,C,E)=(0.018824467,0.091449694,0.282807231)$, maximum at the Dirac endpoint, $r_{\max}=0.5533578643$, $t_c=-9.161074$), equal-mass multiplicity rows ($6/96$, $12/96$), the Paper IX $M_I$ leading top+neutrino truncations (Witnesses A, B, C: $r=0.1356414$, $0.1357962$, $0.1370744$ from Paper IX's stored `y_nu_over_y_t` ratios at $M_I$), the full Buttazzo-matched Paper IX Witness A matrices at $M_I=2.73\times10^{12}\,\mathrm{GeV}$ ($r_{\mathrm{Dirac}}=0.1357924$, $r_{\mathrm{Maj}}=0.0209533$, interior two-ray maximum $r_{\max}=0.1470972$ at $v_*=0.1052210$), the illustrative hierarchical spectrum ($r=0.1656148$), and the two-cut / one-cut classification at $t=-6.5$. The Paper VIII and Paper IX inputs are embedded with provenance (Paper VIII Script 1 seed construction; Paper IX Buttazzo-matched boundary vector `xA`, `g2R_MI = 0.51089031116406`, and `y_nu_over_y_t` from `topdown_flavor_proton_and_lepto_results.json`, cross-checked internally against `y_nu/y_t` and `f_R3_MI` to $<10^{-13}$).
   - Deterministic finite-$N$ equilibria of $8x_i^3+2ax_i-(2/N)\sum_{j\ne i}(x_i-x_j)^{-1}=0$ at $G=1$, $t=-16$ by Newton iteration with ordered line search: smallest positive coefficient eigenvalue $0.8655701091$ ($N=32$) and $0.8393695832$ ($N=64$) at $r=1/2$, $0.0266914151$ and $0.0133309195$ at $r=1$, residuals below $6\times10^{-14}$; plus `figure_data.phase_curve` at $r\in\{0,1/16,1/8,0.1656147863,1/2,0.5533578643,0.9,1\}$.

2. `verify_os_positivity_and_matter_determinant.py` -> `os_positivity_and_matter_determinant_results.json` (28 checks)
   - Verifies Theorem 4.1: the universal commutator Laplacian $\Delta_DX=\sum_a[H_a,[H_a,X]]$ for both coefficient signs, the real Gaussian determinant against a brute-force real determinant, $\mathrm{spec}\,\Delta_0=(0,0,1,1)$ and $L(z)=2\log(1+z)$ at $N=2$, $H=\mathrm{diag}(-1/2,1/2)$, $m^2=1$, the signs $L'>0$, $L''<0$, $L'''>0$, the radial bounds at $z=1/4,1,4$ (upper bound saturated and lower bound strict for $z>0$ at $N=2$; both strict at $N=3$, $H=\mathrm{diag}(-1,0,2)$), the origin-curvature threshold $2$ against $N_S/N_F=4/96$ (SM), $68/96$ (one-bidoublet Pati--Salam), $602/96$ ($SO(10)$ $\mathbf{10}_{\mathbb{C}}+\overline{\mathbf{126}}_{\mathbb{C}}+\mathbf{120}+\mathbf{210}$, $20+252+120+210$ real scalars), the exact traceless $N=2$ spread compression ($\mathbb{E}[z]=0.502618$, $0.495683$, $0.374525$, $0.00367021$ for $N_S=0,4,68,602$ at $N_F=96$, $g_2=-1$, $g_4=1$, $m^2=1$, by rescaled quadrature with maximum estimated relative quadrature error of the component integrals below $2.1\times10^{-14}$), the Fourier multiplier of the planar pair kernel, and the formal large-$\hat m$ expansion of the continued contact branch $t_c=-4\sqrt2-N_S/(2\hat m^2)+\sqrt2N_S/(2\hat m^4)+O(\hat m^{-6})$ (global minimality not asserted for $N_S>1$).
   - Verifies Proposition 4.2: exact Gaussian-integer agreement of the direct trace, the ordered-subset formula and the $O(d_V^3N^3)$ block contraction for $T_2$, $T_4$ on four cases with $d_V=2,4$ at $N=2$.
   - Verifies Theorem 5.1: the quartic transfer identity at $T=4$, $g_2=-6/5$, $g_4=1/2$, positivity of the nearest-neighbour transfer Gram matrix, vanishing of the centered $T=2$ stencil, the $T=8$, $R=3$ positive crossing matrix by exact rational $LDL^\top$ pivots (minimum eigenvalue $0.6398925$), the failing minor $-1$ at $T=10$, the $R=2$, $T=6$ minor $-1/144^2$, the exact sixth traces $4,258,440,680$ and the rational sextic certificate, the range-$(k-1)$ mixed derivatives for $k=3,4,5$, the characteristic polynomials and certified intervals for $E_{xy}=2\operatorname{tr}e^{-A}$ with both exponential signs, and the dynamical-lapse walk polynomial and $2\times2$ determinant $e^{-c}-1<0$ under the site-through reflection $t\mapsto -t$ (edge map $j\mapsto -1-j$), which is distinct from the link reflection $t\mapsto -1-t$ of the fixed-hopping theorem. As an illustration it also reports deterministic Gauss--Hermite OS Gram minima (three-node rule per site for the reference density $e^{-\mu x^2}$): $-8.8741861\times10^{-7}$ ($3^6$ grid, $R=2$ quartic, $g_2=-0.8$, $g_4=0.35$, $\mu=(6144,1.5,1.5)$ on the positive half, reflected on the negative half) and, on $3^4$ grids with $\mu=3/8$ (nodes $0,\pm2$), $-8.2244419\times10^{-4}$ (sextic, $g_6=10^{-3}$), $-1.6298059\times10^{-4}$ ($+\frac52\operatorname{Tr}e^{-\mathcal D^2}$) and $-1.6490049\times10^{-3}$ ($-\frac52\operatorname{Tr}e^{-\mathcal D^2}$); these are quadrature values, while the continuum statements rest on the localized point-kernel certificates.

3. `verify_finite_n_hmc_coupled_geometry.py` -> `finite_n_hmc_coupled_geometry_results.json` (11 checks, `schema_version: "paper11.script3.v1"`, `master_seed: 2026120800`)
   - Checks one seeded directional derivative of each of the 5 exact analytic HMC gradients against fourth-order central finite differences ($\varepsilon=10^{-4}$, tolerance $10^{-9}$): relative errors $1.80\times 10^{-11}$ (A1), $1.70\times 10^{-11}$ (A2), $8.69\times 10^{-13}$ (A3, $O(d_V^3N^3)$ block contraction), $4.39\times 10^{-10}$ (B1), and $1.11\times 10^{-11}$ (B2, dense $N^2$-dimensional Cholesky factorization of $m^2+\Delta_D$, $O(N^6)$).
   - Runs 4 independent chains (2 hot/disordered + 2 cold/ordered starts) across 27 parameter points (108 chains, 123,040 production trajectories; warm-up/leapfrog counts: A1 400/10, A2 500/14 at $N=16$ and 350/10 at $N=32$, A3 500/14, B1 400/10, B2 280/8; step-size adaptation confined to first half of warm-up and frozen thereafter; Neal jittering $[\max(4,n_{\mathrm{leap}}-2),n_{\mathrm{leap}}+2]$ on A2--A3; unclipped log-uniform Metropolis acceptance catching `OverflowError`/`LinAlgError` and explicitly rejecting non-finite proposals, counting failed HMC trajectories as divergences and preserving the joint target; reversible conditional 1D Metropolis sweeps with sign flips on $h$ for $r>0$ in Suite A). Global diagnostics: 0 divergences ($|\Delta H|>100$, non-finite, or proposal failure), acceptance $0.726$--$0.921$, uncapped Vehtari rank-normalized split-$\widehat{R}$ (Stan odd-length middle-drop split, pre-split full-sample median fold, propagating undefined folded $\widehat{R}$) and Geyer initial-monotone-sequence bulk/raw ESS (with documented zero-lag convention in `diagnostics_convention`; $\mathrm{MCSE}=\mathrm{sd}/\sqrt{\mathrm{ESS}_{\mathrm{raw}}}$). Primary observables are $\widehat\tau_2$, $h^2$, $f_0$ (plus $\kappa_D$ in A2--A3) in Suite A and $\tau_2$, $\sigma_H^2$, $\Delta\lambda$, $\ell_d$ in Suite B; $\lambda_{\min}$ is secondary. Identically constant traces (detected by exact equality of all pooled draws: 5 fixed $h^2\equiv 0$ at $r=0$ and 5 zero-event $f_0=0$ over 640 spectra in A2 $N=16$ and 560 in A3 $N=12$) emit `null` diagnostics and are excluded from all bounds (any varying primary observable with unavailable diagnostics fails the convergence gate). Over all estimable primary observables: $\widehat{R}<1.0280<1.05$ and bulk ESS $216$--$8{,}829$ (looser than Vehtari et al.'s $\widehat{R}<1.01$, bulk ESS $>400$: 4 entries have $1.01<\widehat{R}<1.0280$ and 4 have bulk ESS $216$--$391$, all listed in `checks`). In the gapped 4D $(4,0)$ runs ($r=0, r_{\mathrm{Dirac}}$), the secondary edge observable $\min|\lambda(\widehat D_M)|$ mixes slowly ($\widehat{R}=1.175, 1.596$, bulk ESS $17.1, 7.2$ around $1.76$--$1.78$; drift among unconstrained $\operatorname{tr}(H_a)$ trace sectors is a possible explanation), while estimable primary observables satisfy $\widehat{R}<1.0072$ (bulk ESS $514$--$3{,}261$).
   - Suite A (Theorem 3.1(b) for A1; exploratory multi-matrix runs A2--A3): A1 traceless $(0,1)$ ($0H+1L$ via $H=-iL$, $N=16,32$, $t=-6.5$, $r\in\{0, r_{\mathrm{Dirac}}=0.13579241, 0.55335786, 1\}$, matching planar $\widehat\tau_2$ within $<0.000556$ and $h^2$ within $<0.000359$ at $N=32$); A2 full Barrett $(1,1)$ ($1H+1L$, $N=16,32$, $t=-3.6$, near-zero depletion at $r\le 0.5534$ vs.\ $3.16\times$ $\widehat\tau_2$ drop, $f_0=0.2109$, and $178\times$ mean $\min|\widehat D_M|$ drop at $r=1$); A3 full 4D 8-matrix Barrett $(4,0)$ ($4H+4L$, $N=12$, $t=-10.0$, near-zero depletion at $r=0, r_{\mathrm{Dirac}}$ vs.\ $6.37\times$ $\widehat\tau_2$ drop, $f_0=0.1688$, and $274\times$ mean $\min|\widehat D_M|$ drop at $r=1$, edge observable).
   - Suite B (Theorem 4.1, bare $N_F=96$, $g_2=-1$, $g_4=1$, $m^2=1$ across $N_S\in\{0,4,68,602\}$): B1 traceless $(0,1)$ ($N=16$, origin threshold 2, pure $\tau_2=0.250015\pm 0.000080$ vs.\ exact planar $1/4$, monotone compression to $102.9\times$ drop at $N_S=602$); B2 traceless $(2,0)$ sub-ensemble ($d_V=2$, $N=12$, origin threshold 4, monotone compression to $37.4\times$ drop at $N_S=602$; intermediate ratios between $68/96$ and $602/96$ are not sampled).

## Reproduction

```bash
python -B verify_product_axioms_and_hierarchy_transition.py
python -B verify_os_positivity_and_matter_determinant.py
python -B verify_finite_n_hmc_coupled_geometry.py --workers 8
```

Checksums for all ancillary files are listed in `SHA256SUMS.txt`.
