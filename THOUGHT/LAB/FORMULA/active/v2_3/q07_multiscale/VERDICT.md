---
schema: verdict/v2
question: Q7
slug: q07_multiscale
date: "2026-12-08"
status: VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q07_multiscale
method_summary: "Fresh P-005 multiscale composition verification across 12 independent Feistel fragment pairs (B=256, T=1000, parallel + sequential, OLS survival + delta-method WLS + Binomial MLE), 10 orthogonal equal-variance spectral pairs (D=32, exact + N=4000 empirical), 3 controls/diagnostics, and Lean 4.35 FormalGen custody chained from Q25."
registry_ids:
  - SIGMA-FEISTEL-01
  - DF-FEISTEL-01
  - DF-EMB-01
  - E-FEISTEL-02
prediction_ids:
  - P-005
claims:
  - id: C1
    text: "Across 12 independent Feistel (Df_A, Df_B) fragment pairs spanning two masks (0x01 and 0x03) at B = 256, T = 1000 trials per pair (256,000 byte slots per pair), the empirical composed survival rate S_AB matches the product S_A * S_B = sigma^(Df_A + Df_B), and the inferred composed exponent Df_AB = log(S_AB) / log(sigma) matches Df_A + Df_B under delta-method inverse-variance weighted least squares (WLS)."
    status: VERIFIED
    falsifier: "C1: across 12 independent Feistel (Df_A, Df_B) pairs (B=256, T=1000), empirical composed survival S_AB vs product S_A * S_B has OLS R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01, and <= 1 of 12 pairs deviates by > 3 SE; inferred Df_AB = log(S_AB)/log(sigma) vs Df_A + Df_B under delta-method inverse-variance WLS (weights w_i = 1 / Var_delta(Df_hat_i)) has weighted R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.05 (also report exact Binomial MLE and unweighted OLS diagnostics). Failing any bound falsifies C1."
    key_results:
      - "R2=0.99998986"
      - "slope=1.001650"
      - "intercept=+0.000000"
      - "vs_th(th/emp)=0/12/0/12"
      - "R2_w=0.99993150"
      - "slope=0.999911"
      - "intercept=-0.000905"
      - "R2_w=0.99993171"
      - "slope=0.999992"
      - "R2_w=0.99986528"
      - "slope=0.998685"
      - "residual_bytes=0"
    evidence:
      - results/q07_metrics.json
      - results/evidence_q07.json
      - q07_multiscale.mechanism.json
      - scripts/run_q07_multiscale.py
  - id: C2
    text: "Across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs, empirical participation ratio PR(A + B) equals PR(A) + PR(B), while correlated controls (non-orthogonal spectral overlap and shared-key Feistel coupling) break additivity and multiplicativity cleanly."
    status: VERIFIED
    falsifier: "C2: across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs, empirical PR(A + B) vs PR(A) + PR(B) has OLS R2 >= 0.99 and max relative error <= 0.02, while correlated controls violate additivity by > 15 percent mean relative error (and shared-key Feistel control violates C1). Failing any condition falsifies C2."
    key_results:
      - "R2=1.00000000"
      - "max_rel_err=3.553e-16"
      - "R2=0.99999900"
      - "max_rel_err=0.002465"
      - "exact_mean_rel_err=0.353527"
      - "emp_mean_rel_err=0.353103"
      - "clean_failure=True"
      - "max_rel_err_PR_mult=6.025e-16"
    evidence:
      - results/q07_metrics.json
      - results/evidence_q07.json
      - q07_multiscale.mechanism.json
      - scripts/run_q07_multiscale.py
evidence_manifest:
  - path: q07_multiscale.mechanism.json
    sha256: 51c77d46b2f1c31fc1bfddfc8e0a9904fd53af600c4af7643e18f8c7d001bef2
  - path: results/evidence_q07.json
    sha256: fb63c5b6ce3974e5627fa95e322bc321a43a5e299e0b0effbfef8192a6ad9145
  - path: results/q07_metrics.json
    sha256: 73da1dbac3e98c98c406554479644ff4378f4d2a9b4bc910fab8f2631d90dc5c
  - path: scripts/run_q07_multiscale.py
    sha256: 33327a73491a3d95c76ffb728a8d0edc3764afeaaf103f8a5acddbbc90a1abc8
verifications:
  - date: "2026-12-08"
    mode: primed
    result: VERIFIED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
formalgen_mechanism: q07_multiscale.mechanism.json
formalgen_receipt_sha256: 6d766fe555901097d4fac971adaec6beb35e8f6f3fcc027f04e3d2715bbc2490
formalgen_lean_lock_sha256: d52e0d73384696bbc43b09f128828a66030d074eeb2a0c321849ccf1b994602b
---

# Q7 (q07_multiscale): Multiscale Composition of Df and sigma^Df (P-005)

## Hypothesis

When two independent subsystems A and B compose in parallel or sequentially
without cross-fragment coupling, their effective redundancy exponents Df add
(`Df_AB = Df_A + Df_B`) and their per-round survival factors `sigma^Df` multiply
(`sigma^(Df_A + Df_B) = sigma^(Df_A) * sigma^(Df_B)`), making composed-system
resonance R predictable from component R values. Specifically: (1) on masked
cryptographic Feistel fabrics with verified per-round factor `sigma = 2^(-h)`
(`SIGMA-FEISTEL-01`, established in Q25), joint survival of independent fragment
trajectories equals the product of component survivals and inferred effective
`Df` (`DF-FEISTEL-01`) is additive under delta-method inverse-variance
heteroscedastic-aware estimation; (2) on orthogonal disjoint spectral subspaces
with matched per-mode variance, the participation ratio (`DF-EMB-01`) is
additive across direct-sum fragments, whereas introducing cross-fragment
correlation or shared keys breaks both composition laws.

## Claims

- **C1 (VERIFIED):** Across 12 independent Feistel `(Df_A, Df_B)` fragment
  pairs spanning two masks (`0x01` and `0x03`) at `B = 256`, `T = 1000` trials
  per pair (`256,000` byte slots per pair), the empirical composed survival
  rate `S_AB` matches the product `S_A * S_B = sigma^(Df_A + Df_B)`, and the
  inferred composed exponent `Df_AB = log(S_AB) / log(sigma)` matches
  `Df_A + Df_B` under delta-method inverse-variance weighted least squares
  (WLS).
  - Falsifier (`P-005`): across 12 independent Feistel `(Df_A, Df_B)` pairs
    (`B=256`, `T=1000`), empirical composed survival `S_AB` vs product
    `S_A * S_B` has OLS `R2 >= 0.99`, `slope in [0.98, 1.02]`,
    `abs(intercept) <= 0.01`, and `<= 1` of 12 pairs deviates by `> 3 SE`;
    inferred `Df_AB = log(S_AB)/log(sigma)` vs `Df_A + Df_B` under delta-method
    inverse-variance WLS (`w_i = 1 / Var_delta(Df_hat_i)`) has weighted
    `R2 >= 0.99`, `slope in [0.98, 1.02]`, `abs(intercept) <= 0.05` (also
    reporting exact Binomial MLE and unweighted OLS diagnostics). Failing any
    bound falsifies C1.
- **C2 (VERIFIED):** Across 10 orthogonal equal-mode-variance disjoint spectral
  fragment pairs, empirical participation ratio `PR(A + B)` equals
  `PR(A) + PR(B)`, while correlated controls (non-orthogonal spectral overlap
  and shared-key Feistel coupling) break additivity and multiplicativity
  cleanly.
  - Falsifier (`P-005`): across 10 orthogonal equal-mode-variance disjoint
    spectral fragment pairs, empirical `PR(A + B)` vs `PR(A) + PR(B)` has OLS
    `R2 >= 0.99` and `max relative error <= 0.02`, while correlated controls
    violate additivity by `> 15` percent mean relative error (and shared-key
    Feistel control violates C1). Failing any condition falsifies C2.

## Method

1. **Masked cryptographic Feistel multiscale experiment (`C1`, `SIGMA-FEISTEL-01`, `DF-FEISTEL-01`, `E-FEISTEL-02`):**
   - Balanced 8-bit masked Feistel fabric with half-width `B = 256` bytes and
     `T = 1000` independent trials per condition (`N_slots = 256,000` byte
     slots per pair). Round function `F(R, key)` emits `B` bytes via SHA-256 in
     counter mode over `key || R || uint32_be(ctr)` (`ctr = 0..7`), with
     per-round perturbation `pert_r[j] = F(R_r, key_r)[j] & M` and forward step
     `L_{r+1} = R_r`, `R_{r+1} = L_r XOR pert_r`. Every trial runs the exact
     `d`-round inverse to verify zero residual bytes (`residual_bytes == 0`).
   - Pinned masks: `M = 0x01` (`h = 1`, `sigma = 0.5`) and `M = 0x03` (`h = 2`,
     `sigma = 0.25`). Pinned fragment pairs (6 per mask, 12 total):
     `(Df_A, Df_B) in {(1,1), (1,2), (1,3), (2,2), (2,3), (3,3)}`, giving
     `Df_A + Df_B in {2, 3, 4, 5, 6}`.
   - **Parallel composition:** independent fragments A (`Df_A` rounds) and B
     (`Df_B` rounds) use fresh disjoint initial states and fresh disjoint
     32-byte per-round keys. Pathwise slot survival is `1` iff every round
     perturbation on byte slot `j` is zero; composed joint survival is
     `S_AB = mean_{t,j} 1[A survives at (t,j) AND B survives at (t,j)]`. Under
     `E-FEISTEL-02` (`E = 1.0`, normalized `nabla_S = 1.0`), `R_A = S_A`,
     `R_B = S_B`, `R_AB = S_AB`.
   - **Sequential composition:** a single fabric runs `Df_A + Df_B` consecutive
     independent-key rounds (`T = 1000`), recording prefix survival `S_A`,
     suffix survival `S_B`, full pathwise survival `S_seq`, and two-sample
     z-tests against parallel `S_AB`.
   - **Estimators:** OLS of `S_AB` vs `S_prod = S_A * S_B`; theoretical
     binomial SE `sqrt(p_th * (1 - p_th) / N_slots)`, empirical trial SE, and
     exact paired-product SE `sqrt(p_A*(1-p_A)*p_B*(1-p_B) / N_slots)`;
     inferred `Df_hat_i = log(S_AB_i) / log(sigma_i)`; delta-method
     inverse-variance WLS using BOTH empirical variance
     `Var_delta_emp(Df_hat_i) = (1 - S_AB_i) / (N_slots * S_AB_i * log(sigma_i)^2)`
     and theoretical variance
     `Var_delta_th(Df_hat_i) = (1 - p_th_i) / (N_slots * p_th_i * log(sigma_i)^2)`;
     exact globally concave Binomial MLE (`p_i = sigma_i^(a + b * x_i)`) solved
     via Newton-Raphson with exact analytical gradient and Hessian; and
     unweighted OLS diagnostic.
2. **Spectral participation-ratio composition (`C2`, `DF-EMB-01`):**
   - `PR(H) = (sum lambda_i)^2 / sum(lambda_i^2)` over positive eigenvalues of
     symmetric PSD covariance/density matrix `H`.
   - Deterministic QR orthonormal basis `U` in `D = 32` across the 10 pinned
     disjoint pairs `(d_A, d_B) in {(2,2), (2,4), (2,8), (4,4), (4,8), (4,12), (6,6), (6,10), (8,8), (8,12)}`
     with matched per-mode variance `v = 1.0`. Evaluates both exact analytical
     `H_AB = H_A + H_B` and finite-sample empirical covariance
     (`N_samples = 4000` independent Gaussian samples per subspace,
     `H_AB_emp = cov(X_A + X_B)` plus diagnostic `H_A_emp + H_B_emp`).
3. **Three pinned controls and scope diagnostics:**
   - **Control 1 (shared-key correlated Feistel, `T = 1000`):** identical
     inputs `(L_0, R_0)` and identical keys on the first `min(Df_A, Df_B)`
     rounds, driving `S_AB -> min(S_A, S_B) >> S_A * S_B` while preserving
     exact invertibility; verifies clean C1 failure under both OLS survival and
     WLS `Df_hat`.
   - **Control 2 (non-orthogonal spectral overlap, `rho = 0.85`):** replaces
     B's basis on `min(d_A, d_B)` modes with
     `w_k = rho * u_k + sqrt(1 - rho^2) * v_k` (keeping `W_B` orthonormal so
     `PR(H_B_corr) = d_B` unchanged while injecting exact principal-angle
     cosine `rho = 0.85`), evaluated both analytically and at `N_samples = 4000`.
   - **Diagnostic 3 (tensor-product spectral scope, non-gating):** normalized
     density matrices `rho_A, rho_B` (uniform and non-uniform spectra) and
     `rho_A kron rho_B`, verifying `PR` multiplies while `log(PR)` adds.
4. **FormalGen mechanism, Lean 4.35 certification, and receipt custody:**
   - Authored `q07_multiscale.mechanism.json` with entry object
     `component_coherence_state` (`coherence_sigma`, optional `fragment_df_a`,
     `fragment_df_b`) chaining from Q25 `q25_sigma` and exit object
     `composed_multiscale_state` (`composed_df` labeled `participation_ratio`,
     `coherence_sigma`, `composed_survival_factor`) with linear constraints
     (`composed_survival_factor <= coherence_sigma`), nonlinear constraint
     `composed_survival_factor == coherence_sigma ** composed_df`, `"derived"`
     provenance for exact independent Feistel composition, and `"assumed"`
     provenance for spectral direct-sum PR composition.
   - Sealed `results/evidence_q07.json` via
     `certify_mechanism_with_evidence(...)` chained to Q25 upstream receipt
     `662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13` with 25
     strict `NumericalTestSpec` checks matching every P-005 threshold, and
     verified the zero-search chain `q25_sigma -> q07_multiscale` under Lean
     4.35.0.

## Results

### Primary Execution (Verbatim)

Command (run from `THOUGHT/LAB/FORMULA/active/v2_3`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 q07_multiscale/scripts/run_q07_multiscale.py
```

Exit code: `0`

Verbatim stdout:

```text
=== Q7 (q07_multiscale) Multiscale Composition Verification (P-005) ===
Config: B=256, T=1000, N_slots=256000, seeds=(par=20260701, seq=20260702, ctrl_key=20260703, basis=20260704, spec_emp=20260705, ctrl_spec=20260706, tensor=20260707)

--- C1 Parallel Independent Feistel Composition (12 pairs) ---
Mask  Pair   Df  p_th        S_A       S_B       S_prod      S_AB        z_th      z_emp     z_prod_th  Df_hat    SE_Df_emp
0x01  (1,1)  2   0.25000000  0.500059  0.499371  0.24971481  0.25037500   +0.4382   +0.4426    +0.7714   1.99784  0.004934
0x01  (1,2)  3   0.12500000  0.498426  0.249402  0.12430856  0.12401953   -1.5000   -1.4938    -0.4422   3.01136  0.007578
0x01  (1,3)  4   0.06250000  0.499016  0.125363  0.06255824  0.06260937   +0.2286   +0.2315    +0.1069   3.99748  0.011033
0x01  (2,2)  4   0.06250000  0.250590  0.249398  0.06249672  0.06233594   -0.3429   -0.3365    -0.3361   4.00379  0.011059
0x01  (2,3)  5   0.03125000  0.250449  0.124406  0.03115745  0.03114063   -0.3181   -0.3278    -0.0489   5.00506  0.015905
0x01  (3,3)  6   0.01562500  0.125492  0.124777  0.01565858  0.01603125   +1.6574   +1.6575    +1.5204   5.96297  0.022339
0x03  (1,1)  2   0.06250000  0.250496  0.250012  0.06262696  0.06300000   +1.0451   +1.0240    +0.7797   1.99425  0.005498
0x03  (1,2)  3   0.01562500  0.249711  0.062230  0.01553963  0.01549609   -0.5259   -0.5301    -0.1776   3.00598  0.011364
0x03  (1,3)  4   0.00390625  0.249379  0.015848  0.00395207  0.00402734   +0.9822   +0.9317    +0.6106   3.97798  0.022420
0x03  (2,2)  4   0.00390625  0.062727  0.062262  0.00390546  0.00393750   +0.2535   +0.2370    +0.2599   3.99425  0.022676
0x03  (2,3)  5   0.00097656  0.062473  0.016051  0.00100273  0.00101563   +0.6328   +0.6242    +0.2088   4.97171  0.044713
0x03  (3,3)  6   0.00024414  0.015660  0.016066  0.00025160  0.00023437   -0.3163   -0.3270    -0.5579   6.02945  0.093115
C1_par OLS survival (S_AB vs S_A*S_B): R2=0.99998986, slope=1.001650, intercept=+0.000000, R2_id=0.99998556
C1_par 3-SE outliers: vs_th(th/emp)=0/12/0/12, vs_prod(th/emp/exact)=0/12/0/12/0/12, max|z_th|=1.6574, max|z_emp|=1.6575
C1_par WLS_emp Df_hat: R2_w=0.99993150, slope=0.999911 (SE=0.002892), intercept=-0.000905 (SE=0.008284), chi2_id=8.3573/12
C1_par WLS_th  Df_hat: R2_w=0.99993171, slope=0.999992, intercept=-0.001061, chi2_id=8.2593/12
C1_par Binomial_MLE  : slope=0.999952 (SE=0.002900), intercept=-0.000984 (SE=0.008308), deviance=8.1682/10, lrt_vs_id=0.1563
C1_par OLS_unweighted: R2=0.99982258, slope=0.998004, intercept=+0.003993
C1_par Composed R (E-FEISTEL-02, E=1, nabla_S=1): max|R_AB - R_A*R_B|=0.00066019

--- C1 Sequential Independent Feistel Composition (12 pairs, T=1000) ---
0x01  (1,1)  2   p_th=0.25000000  S_seq=0.24941016  S_prod=0.24975391  z_th=-0.6892  Df_hat=2.00341
0x01  (1,2)  3   p_th=0.12500000  S_seq=0.12611719  S_prod=0.12567959  z_th=+1.7092  Df_hat=2.98716
0x01  (1,3)  4   p_th=0.06250000  S_seq=0.06259375  S_prod=0.06232279  z_th=+0.1960  Df_hat=3.99784
0x01  (2,2)  4   p_th=0.06250000  S_seq=0.06249609  S_prod=0.06257865  z_th=-0.0082  Df_hat=4.00009
0x01  (2,3)  5   p_th=0.03125000  S_seq=0.03145703  S_prod=0.03133918  z_th=+0.6020  Df_hat=4.99047
0x01  (3,3)  6   p_th=0.01562500  S_seq=0.01579687  S_prod=0.01589717  z_th=+0.7012  Df_hat=5.98422
0x03  (1,1)  2   p_th=0.06250000  S_seq=0.06237500  S_prod=0.06302624  z_th=-0.2613  Df_hat=2.00144
0x03  (1,2)  3   p_th=0.01562500  S_seq=0.01544141  S_prod=0.01553208  z_th=-0.7490  Df_hat=3.00853
0x03  (1,3)  4   p_th=0.00390625  S_seq=0.00383203  S_prod=0.00390643  z_th=-0.6020  Df_hat=4.01384
0x03  (2,2)  4   p_th=0.00390625  S_seq=0.00376562  S_prod=0.00393339  z_th=-1.1406  Df_hat=4.02645
0x03  (2,3)  5   p_th=0.00097656  S_seq=0.00078516  S_prod=0.00095991  z_th=-3.1005  Df_hat=5.15737
0x03  (3,3)  6   p_th=0.00024414  S_seq=0.00024609  S_prod=0.00024226  z_th=+0.0633  Df_hat=5.99425
C1_seq OLS survival (S_seq vs S_A*S_B): R2=0.99998537, slope=0.999735, intercept=-0.000057, outliers_th=1/12, outliers_emp=1/12
C1_seq WLS_emp Df_hat: R2_w=0.99986528, slope=0.998685, intercept=+0.004129, chi2_id=16.1622/12
C1_seq WLS_th  Df_hat: R2_w=0.99984532, slope=0.999023, intercept=+0.003389
C1_seq Binomial_MLE  : slope=0.998851 (SE=0.002901), intercept=+0.003767 (SE=0.008313), deviance=16.6936/10
C1_seq OLS_unweighted: R2=0.99883698, slope=1.004969, intercept=-0.006122
Parallel vs Sequential agreement: OLS R2=0.99989580, slope=0.999772, outliers_diff(th/emp)=0/12/0/12, max|z_diff_th|=2.6398

--- Control 1: Shared-Key Correlated Feistel Negative Control (T=1000) ---
Ctrl1 OLS survival: R2=0.892822, slope=1.864666, intercept=+0.051316, outliers_th=12/12, OLS_pass=False
Ctrl1 WLS_emp Df_hat: R2_w=0.874292, slope=0.583693, intercept=-0.091734, WLS_emp_pass=False
Ctrl1 WLS_th  Df_hat: R2_w=0.866595, slope=0.688276, intercept=-0.304774, Binomial_MLE_slope=0.617349, clean_failure=True

--- C2 Spectral Participation-Ratio Composition (10 pairs, D=32) ---
Pair     PR_sum_ex  PR_AB_ex   rel_err_ex   PR_sum_emp  PR_AB_emp  rel_err_emp  corr_rel_ex  corr_rel_emp
( 2, 2)    4.00000    4.00000  2.220e-16     3.99778    3.99523  0.000636     0.419448     0.419832
( 2, 4)    6.00000    6.00000  2.961e-16     5.99236    5.99015  0.000369     0.325084     0.316672
( 2, 8)   10.00000   10.00000  3.553e-16     9.98298    9.97460  0.000840     0.224205     0.227331
( 4, 4)    8.00000    8.00000  2.220e-16     7.99461    7.99092  0.000463     0.419448     0.420940
( 4, 8)   12.00000   12.00000  2.961e-16    11.97336   11.95669  0.001392     0.325084     0.325213
( 4,12)   16.00000   16.00000  0.000e+00    15.95466   15.92963  0.001569     0.265381     0.261382
( 6, 6)   12.00000   12.00000  2.961e-16    11.97734   11.96125  0.001343     0.419448     0.419283
( 6,10)   16.00000   16.00000  1.110e-16    15.96963   15.94767  0.001375     0.351439     0.353764
( 8, 8)   16.00000   16.00000  0.000e+00    15.96330   15.93212  0.001953     0.419448     0.419342
( 8,12)   20.00000   20.00000  1.776e-16    19.95543   19.90623  0.002465     0.366286     0.367276
C2 exact analytical: OLS R2=1.00000000, slope=1.000000, intercept=+0.000000, max_rel_err=3.553e-16 -> pass=True
C2 empirical (N=4000): OLS R2=0.99999900, slope=0.997229, intercept=+0.015495, max_rel_err=0.002465, direct_sum_max_rel_err=0.000138 -> pass=True
Ctrl2 non-orthogonal overlap (rho=0.85): exact_mean_rel_err=0.353527 (min=0.224205, max=0.419448), emp_mean_rel_err=0.353103 -> gt_15pct=True
Diag3 tensor product (rho_A kron rho_B): max_rel_err_PR_mult=6.025e-16, max_abs_err_log_PR_add=4.441e-16, confirmed=True

Reversibility (all Feistel runs): 60000/60000 trials bit-identical, residual_bytes=0
FormalGen certification: accepted=True, lean_status=lean_kernel_verified, numerical_tests=25/25
FormalGen chain q25_sigma -> q07_multiscale: certified=True, lean_status=lean_kernel_verified, zero_search=True
formalgen_lean_lock_sha256=d52e0d73384696bbc43b09f128828a66030d074eeb2a0c321849ccf1b994602b
formalgen_receipt_sha256=6d766fe555901097d4fac971adaec6beb35e8f6f3fcc027f04e3d2715bbc2490
Claim statuses: C1=VERIFIED, C2=VERIFIED -> Overall=VERIFIED
```

### Repeat-Run Determinism and FormalGen Strict Audit (Verbatim)

Determinism check (two consecutive runs from `THOUGHT/LAB/FORMULA/active/v2_3`):

```bash
sha256sum q07_multiscale/results/q07_metrics.json q07_multiscale/results/evidence_q07.json q07_multiscale/q07_multiscale.mechanism.json q07_multiscale/scripts/run_q07_multiscale.py > /tmp/q07_run1.sha256 && PYTHONDONTWRITEBYTECODE=1 python3 q07_multiscale/scripts/run_q07_multiscale.py > /dev/null && sha256sum q07_multiscale/results/q07_metrics.json q07_multiscale/results/evidence_q07.json q07_multiscale/q07_multiscale.mechanism.json q07_multiscale/scripts/run_q07_multiscale.py > /tmp/q07_run2.sha256 && diff -u /tmp/q07_run1.sha256 /tmp/q07_run2.sha256 && echo "BYTE_IDENTICAL_REPEAT_PASS"
```

Exit code: `0`

```text
BYTE_IDENTICAL_REPEAT_PASS
73da1dbac3e98c98c406554479644ff4378f4d2a9b4bc910fab8f2631d90dc5c  q07_multiscale/results/q07_metrics.json
fb63c5b6ce3974e5627fa95e322bc321a43a5e299e0b0effbfef8192a6ad9145  q07_multiscale/results/evidence_q07.json
51c77d46b2f1c31fc1bfddfc8e0a9904fd53af600c4af7643e18f8c7d001bef2  q07_multiscale/q07_multiscale.mechanism.json
33327a73491a3d95c76ffb728a8d0edc3764afeaaf103f8a5acddbbc90a1abc8  q07_multiscale/scripts/run_q07_multiscale.py
```

FormalGen directory audit (run from repo root):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMALGEN/cli.py audit THOUGHT/LAB/FORMULA/active/v2_3 --strict
```

Exit code: `0`

```text
[formalgen] mechanisms=3 chained=3 isolated=0 chains=3 by_length={'2': 2, '3': 1, '4': 0}
[formalgen] provenance: {'source': 0, 'derived': 3, 'standard': 0, 'assumed': 2}
[formalgen] evidence: files=3 valid=3 invalid=0 unchained=0 unlinked=0
[formalgen] certified chains in directory:
  chain[2]: q07_multiscale -> q57_mera_holography
  chain[2]: q25_sigma -> q07_multiscale
  chain[3]: q25_sigma -> q07_multiscale -> q57_mera_holography
[formalgen] PASS (strict)
```

### Summary of Findings

- **C1 (Feistel multiscale composition, parallel & sequential):**
  - Parallel survival OLS (`S_AB` vs `S_A * S_B`, identical to composed `R_AB`
    vs `R_A * R_B` under `E-FEISTEL-02` with `E=1.0`, `nabla_S=1.0`) passes
    every P-005 bound with wide margin (`R2=0.99998986 >= 0.99`,
    `slope=1.001650 in [0.98, 1.02]`, `abs(intercept)=0.000000 <= 0.01`,
    `R2_id=0.99998556`, `0/12` 3-SE outliers under theory, empirical, and exact
    paired-product SEs; `max|z_th|=1.6574`).
  - Parallel exponent additivity under delta-method inverse-variance WLS passes
    under BOTH empirical-variance weights (`R2_w=0.99993150`, `slope=0.999911`,
    `SE=0.002892`, `intercept=-0.000905`, `SE=0.008284`, `chi2_id=8.3573/12`)
    and theoretical-variance weights (`R2_w=0.99993171`, `slope=0.999992`,
    `intercept=-0.001061`, `chi2_id=8.2593/12`). Exact Binomial MLE agrees to
    four decimal places (`slope=0.999952`, `intercept=-0.000984`,
    `deviance=8.1682/10`, `lrt_vs_id=0.1563`), and unweighted OLS also passes
    at `T=1000` (`R2=0.99982258`, `slope=0.998004`, `intercept=+0.003993`).
  - Sequential single-fabric composition (`T=1000`) agrees tightly with both
    theory and parallel composition (`OLS R2=0.99998537`, `slope=0.999735`,
    `intercept=-0.000057`, `1/12` 3-SE outlier on rare-event `0x03 (2,3)` with
    `z_th=-3.1005`, within `<= 1/12`; `WLS_emp R2_w=0.99986528`,
    `slope=0.998685`, `intercept=+0.004129`; `WLS_th R2_w=0.99984532`,
    `slope=0.999023`, `intercept=+0.003389`; `Binomial_MLE slope=0.998851`,
    `intercept=+0.003767`; parallel-vs-sequential two-sample `0/12` 3-SE
    outliers, `max|z_diff_th|=2.6398`).
  - Exact `d`-round Feistel invertibility holds bit-identically across all
    `60000/60000` trials (`residual_bytes=0`).
- **C2 (Spectral participation-ratio composition and controls):**
  - Exact orthogonal disjoint direct-sum subspaces in `D=32` satisfy
    `PR(A + B) = PR(A) + PR(B)` to machine precision (`OLS R2=1.00000000`,
    `slope=1.000000`, `intercept=+0.000000`, `max_rel_err=3.553e-16 <= 0.02`).
  - Finite-sample empirical covariance (`N_samples=4000` Gaussian samples per
    subspace, superposed signal `cov(X_A + X_B)`) preserves additivity cleanly
    (`OLS R2=0.99999900`, `slope=0.997229`, `max_rel_err=0.002465 <= 0.02`,
    and `0.000138` for `H_A_emp + H_B_emp`).
  - **Control 1 (shared-key correlated Feistel, `T=1000`):** breaks C1 cleanly
    under BOTH OLS survival (`R2=0.892822`, `slope=1.864666`,
    `intercept=+0.051316`, `12/12` 3-SE outliers, `OLS_pass=False`) and
    delta-method WLS (`WLS_emp R2_w=0.874292`, `slope=0.583693`,
    `intercept=-0.091734`, `WLS_emp_pass=False`; `WLS_th slope=0.688276`;
    `Binomial_MLE slope=0.617349`) while maintaining zero inversion residuals.
  - **Control 2 (non-orthogonal spectral overlap, `rho=0.85`):** breaks PR
    additivity by `35.35%` exact mean relative error (`exact_mean_rel_err=0.353527`,
    range `22.42%..41.94%`) and `35.31%` empirical mean relative error
    (`emp_mean_rel_err=0.353103`), well above the `15%` falsifier floor.
  - **Diagnostic 3 (tensor-product scope, `rho_A kron rho_B`):** confirms that
    under Kronecker tensor-product composition, `PR` multiplies
    (`max_rel_err_PR_mult=6.025e-16`) while `log(PR)` adds
    (`max_abs_err_log_PR_add=4.441e-16`), delineating direct-sum covariance
    additivity from tensor-product multiplicativity.
- **FormalGen custody and compositional chaining:**
  - `q07_multiscale.mechanism.json` is `lean_kernel_verified` under Lean 4.35.0
    (`25/25` strict `NumericalTestSpec` checks passing), chained to Q25
    receipt `662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13`,
    and forms certified zero-search chains `q25_sigma -> q07_multiscale` and
    `q25_sigma -> q07_multiscale -> q57_mera_holography`.

## Status

**Status:** VERIFIED

Both C1 and C2 satisfy every preregistered `P-005` threshold and every pinned
control/diagnostic, yielding overall `MIN(VERIFIED, VERIFIED) = VERIFIED`.

## Provenance

- **Authorship (Prime Rule compliance):** The fresh informed verifier designed
  and wrote `q07_multiscale/scripts/run_q07_multiscale.py` and
  `q07_multiscale/q07_multiscale.mechanism.json` completely from scratch using
  only the Python 3 standard library (`hashlib`, `json`, `math`, `os`, `random`,
  `statistics`, `struct`, `sys`, `pathlib`), `numpy`, `scipy`, and the sole
  permitted cross-lab verification layer `THOUGHT/LAB/FORMALGEN/` and
  `THOUGHT/LAB/_lib/receipt.py`. No file under
  `THOUGHT/LAB/FORMULA/baselines/v2_2`, any other `FORMULA` version,
  `q25_sigma/scripts/`, or `q07_multiscale/_archive/p003_run/` was opened,
  read, listed, copied, imported, or executed. The `predecessor` frontmatter
  path was copied verbatim as a history pointer only.
- **Context brief cited:**
  `q07_multiscale/_packets/brief_2026-12-08_p005.md`
  (`sha256: be11f6319d790e1f8f2b178f2ac936a311abbf233486a1bcd8ae27db3f9e58d6`).
- **Upstream verified premise receipt cited:**
  Q25 (`q25_sigma/VERDICT.md`):
  `662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13`.
- **Files read during verification (complete list):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/_packets/brief_2026-12-08_p005.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/HYPOTHESIS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/prompts/informed_verifier_prompt.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/validate_verdict.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/questions.yaml`
  - `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/PREDICTIONS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/VERDICT.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/q25_sigma.mechanism.json`
  - `THOUGHT/LAB/FORMALGEN/cli.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/pipeline.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/loader.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/schema.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/typing_and_feasibility.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/composer.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/lean_certifier.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/diagnostics.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/compositional_graph.py`
  - `THOUGHT/LAB/_lib/receipt.py`
  - Canonical wire inspection command:
    `PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMALGEN/cli.py wires`
- **Implementer parameter and seed choices:**
  - Deterministic PRNG seeds:
    `SEED_C1_PARALLEL=20260701`, `SEED_C1_SEQUENTIAL=20260702`,
    `SEED_CTRL_SHARED_KEY=20260703` (`random.Random` Mersenne Twister);
    `SEED_C2_BASIS=20260704`, `SEED_C2_EMPIRICAL=20260705`,
    `SEED_CTRL_SPECTRAL_EMP=20260706`, `SEED_DIAG_TENSOR=20260707`
    (`numpy.random.default_rng` PCG64).
  - Round keys: fresh 32-byte keys per round (`rng.randbytes(32)`).
  - Counter-mode SHA-256 packing:
    `SHA-256(key_32B || R_bytes || struct.pack(">I", ctr))` for `ctr = 0..7`
    (256 bytes per half), verified bit-identical against direct concatenation.
  - Spectral orthonormal basis `U`: QR decomposition of a `32 x 32` standard
    Gaussian matrix with positive R-diagonal sign gauge (`max|U^T U - I| < 1e-12`).
  - Non-orthogonal spectral control construction: `w_k = rho * u_k + sqrt(1 - rho^2) * v_k`
    for `k < min(d_A, d_B)` (`rho = 0.85`), preserving orthonormality of `W_B`
    so `PR(H_B_corr) = d_B` identically while isolating cross-fragment overlap.
  - Tensor-product scope diagnostic cases: 4 normalized density-matrix pairs
    (`uniform_2x3`, `nonuniform_3x4`, `nonuniform_4x5`, `random_rot_5x6`)
    rotated into deterministic orthonormal bases.
- **Runtime environment:** Python `3.14.4`, `numpy 2.3.5`, `scipy 1.16.3`,
  `PyYAML 6.0.3`, Lean `4.35.0` (`leanprover/lean4:v4.35.0`).
