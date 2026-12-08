# Q7: Multiscale composition of Df and sigma^Df across independent fragments (P-005)

## Hypothesis

When two independent subsystems A and B compose in parallel or sequentially
without cross-fragment coupling, their effective redundancy exponents Df add
(Df_AB = Df_A + Df_B) and their per-round survival factors sigma^Df multiply
(sigma^(Df_A + Df_B) = sigma^(Df_A) * sigma^(Df_B)), making composed-system
resonance R predictable from component R values. Specifically: (1) on masked
cryptographic Feistel fabrics with verified per-round factor sigma = 2^(-h),
joint survival of independent fragment trajectories equals the product of
component survivals and inferred effective Df is additive under heteroscedastic-
aware estimation; (2) on orthogonal disjoint spectral subspaces with matched
per-mode variance, the participation ratio DF-EMB-01 is additive across
direct-sum fragments, whereas introducing cross-fragment correlation or shared
keys breaks both composition laws.

## Claims

### C1: Additive Df and multiplicative sigma^Df across independent Feistel fragments

Across 12 independent Feistel (Df_A, Df_B) fragment pairs spanning two masks
(0x01 and 0x03) at B = 256, T = 1000 trials per pair (256,000 byte slots per
pair), the empirical composed survival rate S_AB matches the product
S_A * S_B = sigma^(Df_A + Df_B), and the inferred composed exponent
Df_AB = log(S_AB) / log(sigma) matches Df_A + Df_B under delta-method
inverse-variance weighted least squares (WLS).
**Falsifier:** C1: across 12 independent Feistel (Df_A, Df_B) pairs (B=256, T=1000), empirical composed survival S_AB vs product S_A * S_B has OLS R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.01, and <= 1 of 12 pairs deviates by > 3 SE; inferred Df_AB = log(S_AB)/log(sigma) vs Df_A + Df_B under delta-method inverse-variance WLS (weights w_i = 1 / Var_delta(Df_hat_i)) has weighted R2 >= 0.99, slope in [0.98, 1.02], abs(intercept) <= 0.05 (also report exact Binomial MLE and unweighted OLS diagnostics). Failing any bound falsifies C1.

### C2: Additive participation ratio across orthogonal disjoint spectral fragments and breakdown under correlation

Across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs,
empirical participation ratio PR(A + B) equals PR(A) + PR(B), while correlated
controls (non-orthogonal spectral overlap and shared-key Feistel coupling)
break additivity and multiplicativity cleanly.
**Falsifier:** C2: across 10 orthogonal equal-mode-variance disjoint spectral fragment pairs, empirical PR(A + B) vs PR(A) + PR(B) has OLS R2 >= 0.99 and max relative error <= 0.02, while correlated controls violate additivity by > 15 percent mean relative error (and shared-key Feistel control violates C1). Failing any condition falsifies C2.

## Measurement specification

1. Feistel multiscale composition experiment (PINNED - C1):
   - Substrate: balanced 8-bit masked cryptographic Feistel fabric using keyed
     SHA-256 counter-mode round functions, byte array length B = 256 bytes per
     half, T = 1000 independent trials per condition (256,000 byte slots per
     condition). Verify exact d-round invertibility (zero residual bytes) on
     every trial.
   - Masks (PINNED): M = 0x01 (h = 1, sigma = 0.5) and M = 0x03 (h = 2,
     sigma = 0.25).
   - Fragment round-count pairs (PINNED - 6 pairs per mask, 12 pairs total):
     (Df_A, Df_B) in {(1,1), (1,2), (1,3), (2,2), (2,3), (3,3)} -> Df_A + Df_B
     in {2, 3, 4, 5, 6}.
   - Component runs: for each trial t, run independent fragment A for Df_A
     rounds with fresh per-round keys and independent fragment B for Df_B
     rounds with disjoint fresh per-round keys. Define pathwise slot survival
     on byte slot j as 1 if every round perturbation byte on slot j is zero
     across all rounds of that fragment. Record component survival fractions
     S_A, S_B and composed joint survival S_AB = mean_{t,j} 1[A survives at
     (t,j) AND B survives at (t,j)]. Also run a sequential composition check on
     a single fabric of Df_A + Df_B independent-key rounds (T = 1000) and
     verify both survival agreement and WLS Df_hat agreement with parallel S_AB.
   - Composed R under E-FEISTEL-02 (unit input E = 1.0, normalized nabla_S =
     1.0): R_A = S_A, R_B = S_B, R_AB = S_AB; report R_AB vs R_A * R_B.
   - Estimators:
     * For each of the 12 pairs compute theoretical survival
       p_th = sigma^(Df_A + Df_B), product estimate S_prod = S_A * S_B,
       binomial SE_th = sqrt(p_th * (1 - p_th) / (T * B)), empirical trial SE,
       z-scores of (S_AB - p_th) / SE and (S_AB - S_prod) / SE, and inferred
       exponent Df_hat_i = log(S_AB_i) / log(sigma_i).
     * Fit OLS of S_AB vs S_prod (R2, slope, intercept).
     * Fit delta-method inverse-variance WLS of Df_hat_i vs x_i = Df_A + Df_B:
       compute Var_delta_emp(Df_hat_i) = (1 - S_AB_i) / (N_slots * S_AB_i *
       (log(sigma_i))^2) (and also verify against theoretical
       Var_delta_th(Df_hat_i) = (1 - p_th_i) / (N_slots * p_th_i *
       (log(sigma_i))^2)), weights w_i = 1 / Var_delta_emp(Df_hat_i), and report
       weighted R2, slope, and intercept under BOTH empirical-variance WLS and
       theoretical-variance WLS, PLUS exact Binomial MLE (p_i = sigma_i^(a + b * x_i))
       and unweighted OLS as diagnostics.

2. Spectral participation-ratio composition experiment (PINNED - C2):
   - Use DF-EMB-01: PR(H) = (sum lambda_i)^2 / sum(lambda_i^2) over positive
     eigenvalues of symmetric PSD covariance / density matrix H.
   - Construct 10 orthogonal disjoint subspace pairs (d_A, d_B) in
     {(2,2), (2,4), (2,8), (4,4), (4,8), (4,12), (6,6), (6,10), (8,8),
     (8,12)} inside ambient dimension D = 32 (using an orthonormal basis U
     from deterministic QR decomposition). Fragment A has equal per-mode
     variance v = 1.0 on d_A basis vectors (so PR(A) = d_A); fragment B has
     equal per-mode variance v = 1.0 on d_B disjoint basis vectors (so
     PR(B) = d_B). Composed covariance H_AB = H_A + H_B (disjoint orthogonal
     direct sum). Compute exact PR(H_A), PR(H_B), PR(H_AB), OLS R2, and max
     relative error |PR(H_AB) - (PR(H_A) + PR(H_B))| / (PR(H_A) + PR(H_B)).
   - Also run a finite-sample empirical covariance check (N_samples = 4000
     Gaussian samples per subspace) and report empirical PR additivity.

3. Required in-experiment controls & scope diagnostics (PINNED):
   - Shared-key correlated Feistel negative control: give fragments A and B
     IDENTICAL inputs and IDENTICAL round keys for the first min(Df_A, Df_B)
     rounds (T = 1000) -> S_AB collapses toward min(S_A, S_B) >> S_A * S_B;
     verify C1 FAILS cleanly under both OLS survival and WLS Df_hat.
   - Non-orthogonal / correlated spectral negative control: replace orthogonal
     disjoint basis vectors for B with vectors having controlled overlap
     (rho = 0.85) across the same 10 pairs; verify mean relative error exceeds
     15 percent.
   - Tensor-product spectral scope diagnostic (non-gating): construct
     normalized density matrices rho_A, rho_B and their Kronecker tensor
     product rho_A kron rho_B; confirm PR multiplies while log(PR) adds.

4. Implementer's choice (document explicitly in Provenance):
   - PRNG seed(s), exact SHA-256 byte packing, and optional extra diagnostics.

## FormalGen interface plan

Candidate canonical wire labels (from
`PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`):
- Entry object `component_coherence_state`:
  * `coherence_sigma`: label=`coherence_sigma`,
    dim=`DimensionVec(domain_unit="dimensionless")`, math_type=`scalar`,
    bounds=`[0.00390625, 1.0]`, required=`true` (composes directly from
    Q25 `q25_sigma` exit wire `feistel_sigma_state`).
  * `fragment_df_a`: label=`fragment_df_a`,
    dim=`DimensionVec(domain_unit="rank")`, math_type=`scalar`,
    bounds=`[1.0, 8.0]`, required=`false` (default witness `1.0`).
  * `fragment_df_b`: label=`fragment_df_b`,
    dim=`DimensionVec(domain_unit="rank")`, math_type=`scalar`,
    bounds=`[1.0, 8.0]`, required=`false` (default witness `1.0`).
- Exit object `composed_multiscale_state`:
  * `composed_df`: label=`participation_ratio`,
    dim=`DimensionVec(domain_unit="rank")`, math_type=`scalar`,
    bounds=`[2.0, 16.0]`, required=`true` (composes downstream into Q57
    `q57_mera_holography` at `feistel_rounds == 2.0` and
    `formula_df_alpha_screen`).
  * `coherence_sigma`: label=`coherence_sigma`,
    dim=`DimensionVec(domain_unit="dimensionless")`, math_type=`scalar`,
    bounds=`[0.00390625, 1.0]`, required=`true`.
  * `composed_survival_factor`: label=`composed_survival_factor`,
    dim=`DimensionVec(domain_unit="dimensionless")`, math_type=`scalar`,
    bounds=`[0.0, 1.0]`, required=`true`.
- Composition intent: chains directly downstream from Q25 (`q25_sigma`) on
  `coherence_sigma` and feeds downstream into Q57 (`q57_mera_holography`) on
  `participation_ratio` (`composed_df`, containing `2.0`).
- Provenance discipline: exact independence factorization
  `Df_AB = Df_A + Df_B`, `S_AB = sigma^(Df_A + Df_B)` is `"derived"` under
  explicit independence assumptions; declare the nonlinear power law
  `composed_survival_factor == coherence_sigma ** composed_df` in
  `nonlinear_constraints`, and tag any finite-sample or spectral relation
  conservatively as `"assumed"`.

## Data and dependencies

Generates all data synthetically using Python 3 standard library (`hashlib`,
`math`, `random`, `json`) plus `numpy` / `scipy`. No external datasets, model
weights, or GPU required. CPU runtime < 15 seconds.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q07_multiscale
This is a history pointer. It is never read by any agent in this lab.
