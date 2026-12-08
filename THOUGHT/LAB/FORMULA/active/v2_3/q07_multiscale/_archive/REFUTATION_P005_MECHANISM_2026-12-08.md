# Adversarial Refuter #2 Report: Q7 (q07_multiscale, P-005)

- **Date:** 2026-12-08
- **Question / Preregistration:** Q7 (`q07_multiscale`), `P-005`
- **Lens:** Implementation Integrity, Composition Logic, & FormalGen Specification / Provenance / Tolerances / Lean 4.35.0 / 3-Question Chain Audit
- **Refutation Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_p005_mechanism.py`
- **Verdict:** **UNREFUTED**

---

## 1. Executive Summary

Every attack across both assigned surfaces (clean-room implementation integrity / composition logic and FormalGen specification / provenance / fail-closed tolerances / Lean 4.35.0 / 2- and 3-question chain certification) failed to break Q7 (`q07_multiscale`, `P-005`).

A zero-import clean-room re-implementation reproduced all 36 Feistel pair counts (`k_AB` exact across 60,000 trials / 9,216,000 byte slots) with max relative float64 discrepancy `8.882e-16` on Feistel metrics, `0.000e+00` on C2/Diagnostic 3, and `1.110e-16` on `evidence_q07.json` summary metrics. An independent scaled `scipy` L-BFGS-B + finite-difference Hessian Binomial MLE matched the original damped Newton-Raphson MLE to `<= 2.31e-10` on parameters and `<= 1.12e-12` on standard errors. All anti-shortcut, blind-inverse tamper, key-disjointness, cross-fragment correlation, SHA-256 CTR 8-block uniformity, intra-trial dispersion, multi-seed, permutation, and load-bearing ablation tests passed cleanly.

On the FormalGen surface, `q07_multiscale.mechanism.json` passed `source_review`, exact rational universal domain preservation `f(D_X) <= D_Y` across all 8 entry-box corners and a 384-point rational grid, exact witness and nonlinear constraint verification, honest provenance (`feistel_independent_composition = "derived"`, `spectral_direct_sum_pr_composition = "assumed"`), 25/25 `NumericalTestSpec` P-005 alignment and fail-closed rejection at `+/- (bound + 1e-5)`, full cryptographic receipt custody (`audit_evidence_file == []`), live Lean 4.35.0 `lean_kernel_verified` lock match, and zero-search Lean-certified composition of both `q25_sigma -> q07_multiscale` and `q25_sigma -> q07_multiscale -> q57_mera_holography` with strictly physical nonlinear-exact transfer witnesses.

Four non-fatal audit observations (`OBS-1` to `OBS-4`) are documented transparently in Section 4; none constitutes a refutation.

---

## 2. Attacks Executed & Results

### Attack 1: Clean-Room Bit-Exact Reproduction (Zero Imports from `run_q07_multiscale.py`)
- Independently re-implemented uncached SHA-256 CTR (`SHA256(key || state || uint32_be(c))`), forward masked Feistel rounds, blind d-round inverse decryption (taking only `(L_d, R_d, keys, mask)`), OLS, inverse-variance delta-method WLS (empirical and theoretical weights), scaled `scipy` L-BFGS-B + finite-difference Hessian Binomial MLE, QR orthonormal basis + DF-EMB-01 spectral PR (exact and `N = 4000` empirical), Control 1 (shared-key Feistel), Control 2 (`rho = 0.85` non-orthogonal spectral overlap, exact and empirical), and Diagnostic 3 (Kronecker tensor product `rho_A kron rho_B`).
- **Outcome:** Failed to refute.
  - Integer `k_AB` exact match: `12/12` in `c1_parallel`, `12/12` in `c1_sequential`, `12/12` in `control_shared_key_feistel` (`0` mismatches).
  - Max relative float64 difference vs `results/q07_metrics.json`: `8.882e-16` (Feistel), `0.000e+00` (C2 + Diagnostic 3), `1.110e-16` (`evidence_q07.json` summary).
  - Independent L-BFGS-B + FD Hessian Binomial MLE vs recorded Newton-Raphson:
    - `c1_parallel`: `d_slope = 6.93e-11`, `d_int = 2.31e-10`, `dev_rel = 0.00e+00`, `d_se_fd = 1.09e-12`.
    - `c1_sequential`: `d_slope = 5.80e-11`, `d_int = 1.12e-10`, `dev_rel = 0.00e+00`, `d_se_fd = 1.12e-12`.
    - `ctrl_shared_key`: `d_slope = 2.10e-11`, `d_int = 8.54e-11`, `dev_rel = 0.00e+00`, `d_se_fd = 3.34e-13`.

### Attack 2: Implementation Integrity, Anti-Shortcut & RNG/Leakage Audit
- **Blind inverse tamper check:** Flipped 1 bit in `R_d` across 100 3-round trials (`mask=0x03`); blind inverse detected tampering on `100/100` trials (reversibility check is non-vacuous).
- **Anti-shortcut sequential evolution check:** Confirmed across `600/600` sampled trials (50 per pair across 12 pairs) that the post-prefix Feistel state `(L_{Df_A}, R_{Df_A}) != (L_0, R_0)` genuinely mutates suffix round perturbations relative to unmutated `(L_0, R_0)`.
- **Key disjointness & RNG collision audit:** `0` collisions across `96,000` 256-bit round keys spanning parallel, sequential, and cross-suite intersection.
- **Cross-fragment leakage check:** Max `|corr(surv_A, surv_B)|` across 256,000 slots/pair is `0.00340` (parallel) and `0.00587` (sequential), consistent with zero-correlation sampling noise `~ 1/sqrt(256000) = 0.0020`, contrasted against Control 1 min correlation `+0.2178`.
- **SHA-256 CTR 8-block uniformity & intra-trial dispersion:** Pooled chi-squared across all 8 32-byte CTR blocks and 24 independent pairs is `128.12` (`dof = 168`, expected `168`); mean `corr(blk0, blk7) = +0.00015`; intra-trial `SE_emp / SE_th` across 24 independent pairs has mean `0.9985`, range `[0.9011, 1.0694]`.
- **Outcome:** Failed to refute. No RNG correlation, fake sequential shortcut, or cross-fragment leakage detected.

### Attack 3: Multi-Seed Stress, Permutation Controls & Load-Bearing Ablations
- **Multi-seed C1 (3 fresh seed pairs `(71001,71002)`, `(72001,72002)`, `(73001,73002)`):** `3/3` parallel and `3/3` sequential passed all P-005 bounds, with `0/12` 3-SE outliers on every fresh suite (confirming the single `z_th = -3.1005` pair `(2,3)` mask `0x03` on `SEED_C1_SEQUENTIAL=20260702` was ordinary binomial tail noise, not a systematic sequential bias).
- **Multi-seed C2 empirical + Control 2 (5 fresh seed triples):** `5/5` passed (`emp R2 >= 0.99`, `max_rel_err <= 0.02`, `corr_emp_mean_rel_err > 0.15`).
- **Permutation controls (50 random shuffles each):** `0/50` passed C1; `0/50` passed C2.
- **Load-bearing ablations:**
  - Sharing just 1 round key across fragments (`max_shared=1`) breaks C1 (`c1_pass = False`, `ols_slope = 1.9852`), proving `disjoint_fresh_per_round_keys` is load-bearing.
  - Breaking matched per-mode variance on orthogonal subspaces (`v_A = 1.0, v_B = 4.0`) breaks C2 (`exact_max_rel_err = 0.2647`, `emp_max_rel_err = 0.2662 >> 0.02`), proving `matched_per_mode_variance` is load-bearing.
  - Restricting C2 to the 7/10 pairs strictly inside the FormalGen `[1, 8] x [1, 8]` wire box still passes cleanly (`emp_R2 = 0.99999967`, `emp_max_rel_err = 0.001392`).
- **Outcome:** Failed to refute.

### Attack 4: FormalGen Specification, Provenance, Guards, Witnesses & Exact-Rational `f(D_X) <= D_Y`
- `source_review(q07_mech)` passed with `issues = ()`; `validate_mechanism_diagram` returned `[]`.
- Evaluated `f(sigma, df_a, df_b) = (df_a + df_b, sigma, sigma ** (df_a + df_b))` in exact `fractions.Fraction` arithmetic across all `8/8` entry-box corners (`[1/256, 1] x [1, 8] x [1, 8]`, yielding `S in [2^-128, 1]`) and a `384/384` rational grid (`sigma in {1/256, 1/64, 1/16, 1/4, 1/2, 1}`, `df_a, df_b in {1..8}`): every point satisfied all field bounds, all 4 exit `LinearConstraint`s (including `composed_survival_factor <= coherence_sigma`), and the nonlinear constraint with zero error.
- Confirmed `composed_survival_factor == coherence_sigma ** composed_df` is explicitly declared in `composed_multiscale_state.nonlinear_constraints` and exact on witnesses: `f(0.5, 1.0, 1.0) == (2.0, 0.5, 0.25)`.
- Provenance tags audited: `feistel_independent_composition = "derived"` (exact combinatorial theorem under listed independence assumptions), `spectral_direct_sum_pr_composition = "assumed"` (conservative and honest).
- **Outcome:** Failed to refute. No unscoped-box, undeclared-guard, or provenance-inflation defect found.

### Attack 5: All 25 `NumericalTestSpec` Checks P-005 Alignment & Fail-Closed Audit (`eps = 1e-5`)
- Verified `25/25` `NumericalTestSpec` entries in `results/evidence_q07.json` match exact `P-005` falsifier thresholds (no widened tolerances).
- Tested every one of the 25 checks at synthetic values `lower_bound - 1e-5` and `upper_bound + 1e-5`: `25/25` failed closed on both sides, while `25/25` passed at recorded actuals.
- Also confirmed the 3 un-gated secondary sequential diagnostics (`c1_seq_outliers_3se = 1/12`, `c1_seq_wls_th_r2 = 0.999845`, `c1_seq_wls_th_intercept = +0.003389`) strictly pass `P-005`.
- **Outcome:** Failed to refute.

### Attack 6: Cryptographic Custody, Live Lean 4.35.0 Kernel, & 2- and 3-Question Chains
- `audit_evidence_file(results/evidence_q07.json) == []`.
- Verified bit-for-bit matches for:
  - `metrics_sha256` (`73da1dbac3e98c98c406554479644ff4378f4d2a9b4bc910fab8f2631d90dc5c`)
  - `record_sha256` (`4120d0a60bd5f6692fbe972f90dd54e998905588a2bdc817858d6f6953854609`) == `receipt.pre_sha256`
  - `receipt.post_sha256` (`f6cba998af9c896561d9beb5b2527ac32ef1202347a3b3b8f7c6a2d4ce8967a1`)
  - `receipt.parent_receipt_hash` == `formalgen_certification.mechanism_receipt_hash` (`f4349d8cc98ca329ba5507e06984a5cd7c4e61a2e74c8b7c94edbeb72a87a13b`)
  - `upstream_receipt_hash` == Q25 receipt (`662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13`)
- Live `FormalGenPipeline.register_mechanism` with Lean 4.35.0 returned `accepted = True`, `lean_status = "lean_kernel_verified"`, matching `lean_lock_sha256 = d52e0d73384696bbc43b09f128828a66030d074eeb2a0c321849ccf1b994602b`, `mechanism_receipt_hash`, and rebuilt `receipt_hash` (`6d766fe555901097d4fac971adaec6beb35e8f6f3fcc027f04e3d2715bbc2490`) identically.
- Live 2-question chain `q25_sigma -> q07_multiscale`: `certified = True`, `lean_kernel_verified`, `zero_search_assembled = True`, matching recorded `chain_certificate_sha256` (`a5d7dc4eb27107b7c87166da66d7946b98fbca5533d78f99bc9da50633e1c91d`) and `lean_lock_sha256` (`6555b763d79be42e22edb2590b172485c76b9edbadfdc5abe7d9de40e5e369c8`).
- Live 3-question chain `q25_sigma -> q07_multiscale -> q57_mera_holography`: `certified = True`, `lean_kernel_verified`, `zero_search_assembled = True`, `reused_proofs = 4`.
- Transfer-witness physicality audit:
  - All matched/transferred wires across both boundaries are strictly positive and physically valid (`q25 -> q07`: `coherence_sigma = 1/256`, `fragment_df_a = 1.0`, `fragment_df_b = 1.0`; `q07 -> q57`: `composed_df -> feistel_rounds = 2.0`, `coherence_sigma = 1.0`).
  - Verified constructively in exact rational arithmetic that `4/4` full nonlinear-exact physical transfer states exist across all three mechanisms (`h in {1, 2, 4, 8}`, e.g. `h=1, sigma=1/2, df_a=1, df_b=1, composed_df=2, S=1/4` and `h=2, sigma=1/4, df_a=1, df_b=1, composed_df=2, S=1/16`), satisfying all bounds, linear constraints, and omitted nonlinear constraints simultaneously.
  - Verified tightening invariance: adding `strict_lower=True` on `composed_survival_factor` and the global convexity tangent `composed_survival_factor - 16 * coherence_sigma >= -15` preserves full 3-mechanism zero-search certification with strictly positive LP witness `{'d:composed_df': 2.0, 'd:coherence_sigma': 0.00390625, 'd:composed_survival_factor': 1e-06}`.
- **Outcome:** Failed to refute.

---

## 3. Verbatim Command, Output, and Exit Code

Command:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_p005_mechanism.py
```

Exit code: `0`

Verbatim stdout:
```text
=== ADVERSARIAL REFUTER #2: Q7 (q07_multiscale, P-005) ===
Lens: Implementation Integrity, Composition Logic, FormalGen/Lean/Chain Audit

--- ATTACK 1: Clean-Room Bit-Exact Reproduction (Zero Original Imports) ---
  c1_parallel     : k_AB exact=12/12, L-BFGS-B MLE diff=(slope=6.93e-11, int=2.31e-10, dev_rel=0.00e+00, se_fd=1.09e-12)
  c1_sequential   : k_AB exact=12/12, L-BFGS-B MLE diff=(slope=5.80e-11, int=1.12e-10, dev_rel=0.00e+00, se_fd=1.12e-12)
  ctrl_shared_key : k_AB exact=12/12, L-BFGS-B MLE diff=(slope=2.10e-11, int=8.54e-11, dev_rel=0.00e+00, se_fd=3.34e-13)
  Max rel diff vs q07_metrics.json  : Feistel=8.882e-16, C2/Diag3=0.000e+00, ev_summary=1.110e-16, int_mismatches=0

--- ATTACK 2: Implementation Integrity, Anti-Shortcut & RNG/Leakage Audit ---
  Blind inverse tamper detection    : 100/100 trials detected
  Sequential real state evolution   : 600/600 sampled trials mutated
  Key collisions (par+seq+cross)    : 0 across 96000 keys
  Max |corr(surv_A, surv_B)|        : par=0.00340, seq=0.00587 (vs ctrl1 min=+0.2178)
  SHA-256 CTR 8-block uniformity    : pooled_chi2=128.12 (dof=168, exp=168), mean_corr(blk0,blk7)=+0.00015
  Intra-trial SE_emp/SE_th (24 pairs): mean=0.9985, range=[0.9011, 1.0694]

--- ATTACK 3: Multi-Seed Stress, Permutation Controls & Ablations ---
  Fresh seeds (71001,71002): par_pass=True (R2_ols=0.999986, wls_slope=0.99867, out_th=0/12) | seq_pass=True (R2_ols=0.999985, wls_slope=1.00156, out_th=0/12)
  Fresh seeds (72001,72002): par_pass=True (R2_ols=0.999993, wls_slope=1.00041, out_th=0/12) | seq_pass=True (R2_ols=0.999984, wls_slope=1.00175, out_th=0/12)
  Fresh seeds (73001,73002): par_pass=True (R2_ols=0.999991, wls_slope=1.00022, out_th=0/12) | seq_pass=True (R2_ols=0.999994, wls_slope=0.99970, out_th=0/12)
  Fresh C2 empirical + Ctrl2 seeds  : 5/5 passed
  Permutation controls (50 shuffles): C1_pass=0/50, C2_pass=0/50
  Ablation 1-round shared key       : c1_pass=False (ols_slope=1.9852, wls_slope=0.9987)
  Ablation C2 unequal variance vB=4 : exact_max_rel_err=0.2647, emp_max_rel_err=0.2662 (breaks <=0.02 cleanly)
  C2 restricted to [1,8]x[1,8] (7/10): emp_R2=0.99999967, emp_max_rel_err=0.001392

--- ATTACK 4: FormalGen Spec, Provenance & Exact-Rational f(D_X) <= D_Y ---
  source_review passed              : True (issues=())
  Exact-rational corners f(D_X)<=D_Y: 8/8 (min S=2^-128, max S=1)
  Exact-rational grid f(D_X)<=D_Y   : 384/384
  Nonlinear constraint declared     : True (['composed_survival_factor == coherence_sigma ** composed_df'])
  Witness exact f(w_in)==w_out      : True (in={'coherence_sigma': 0.5, 'fragment_df_a': 1.0, 'fragment_df_b': 1.0}, out={'composed_df': 2.0, 'coherence_sigma': 0.5, 'composed_survival_factor': 0.25})
  Provenance tags                   : feistel='derived', spectral='assumed'

--- ATTACK 5: All 25 NumericalTestSpec P-005 & Fail-Closed Audit (eps=1e-5) ---
  P-005 tolerance match             : 25/25
  Fail-closed at +/- (bound + 1e-5) : 25/25
  Secondary c1_seq checks pass P-005: True

--- ATTACK 6: Custody, Receipts, Live Lean 4.35.0 & 2-/3-Question Chains ---
  Custody checks                    : {'audit_evidence_file_empty': True, 'metrics_sha256_match': True, 'record_sha256_match': True, 'pre_sha256_eq_record_sha256': True, 'post_sha256_match': True, 'parent_eq_mechanism_receipt': True, 'upstream_q25_hash_match': True}
  Live Lean 4.35.0 & receipt match  : True (lock=d52e0d73384696bbc43b09f128828a66030d074eeb2a0c321849ccf1b994602b)
  Chain q25 -> q07                  : certified=True, lean=lean_kernel_verified, zero_search=True, hashes_match=True
  Chain q25 -> q07 -> q57           : certified=True, lean=lean_kernel_verified, zero_search=True, reused_proofs=4
  Raw LP transfer witness b1 (25->7): {'d:coherence_sigma': 0.00390625, 'd:hash_entropy_bits': 0.0, 'r:fragment_df_a': 1.0, 'r:fragment_df_b': 1.0}
  Raw LP transfer witness b2 (7->57): {'d:composed_df': 2.0, 'd:coherence_sigma': 1.0, 'd:composed_survival_factor': 0.0}
  Omitted NL constraints b1 / b2    : ('donor:coherence_sigma == 2**(-hash_entropy_bits)',) / ('donor:composed_survival_factor == coherence_sigma ** composed_df',)
  Transferred wires physical        : True
  Exact NL physical witnesses (h=1,2,4,8): 4/4 -> [{'h': '1', 'sigma': '1/2', 'df_a': '1', 'df_b': '1', 'composed_df': '2', 'composed_survival_factor': '1/4'}, {'h': '2', 'sigma': '1/4', 'df_a': '1', 'df_b': '1', 'composed_df': '2', 'composed_survival_factor': '1/16'}, {'h': '4', 'sigma': '1/16', 'df_a': '1', 'df_b': '1', 'composed_df': '2', 'composed_survival_factor': '1/256'}, {'h': '8', 'sigma': '1/256', 'df_a': '1', 'df_b': '1', 'composed_df': '2', 'composed_survival_factor': '1/65536'}]
  Tightened-box LP witness b2       : {'d:composed_df': 2.0, 'd:coherence_sigma': 0.00390625, 'd:composed_survival_factor': 1e-06}

--- NON-FATAL AUDIT OBSERVATIONS ---
  - OBS-1: 3/10 P-005 C2 spectral pairs [(4, 12), (6, 10), (8, 12)] exceed mechanism wire box fragment_df_b<=8 / composed_df<=16 (wire box pinned by brief to align with Q25 feistel_rounds<=16); C2 passes identically on the 7/10 in-box pairs (max_rel_err=0.001392).
  - OBS-2: Forward law_expr has no singularities on [1/256, 1] x [1, 8] x [1, 8] (nonzero_guards=[] valid); inverse estimator Df_hat = log(S)/log(sigma) requires sigma < 1 (satisfied on P-005 masks 0x01, 0x03).
  - OBS-3: 3 secondary sequential diagnostics (c1_seq_outliers_3se=1/12, c1_seq_wls_th_r2=0.999845, c1_seq_wls_th_intercept=+0.003389) do not have separate NumericalTestSpec entries (only c1_seq_wls_th_slope is gated), but all 3 strictly pass P-005 in both clean-room and original runs.
  - OBS-4: In raw HiGHS LP screen (c=0, omitted_nonlinear_constraints), unbound donor fields sit at polytope corners (b1 d:hash_entropy_bits=0.0 vs sigma=0.00390625; b2 d:composed_survival_factor=0.0 vs sigma=1.0, composed_df=2.0). This is a FormalGen linear-relaxation LP artifact (2^-128 also rounds to 0 under Fraction.limit_denominator(10**9), and [0.0, 1.0] was prescribed by brief P-005), NOT domain-widening gaming: adding strict_lower=True and the global convexity tangent S >= 16*sigma - 15 preserves full 3-mechanism certification with strictly positive LP witness {'d:composed_df': 2.0, 'd:coherence_sigma': 0.00390625, 'd:composed_survival_factor': 1e-06}, and exact nonlinear physical witnesses exist across all h in {1, 2, 4, 8}.

REFUTATIONS FOUND: 0
VERDICT: UNREFUTED
```

---

## 4. Non-Fatal Audit Observations (Transparent Hygiene Notes)

1. **`OBS-1` (C2 wire-box scope):** Three of the 10 preregistered C2 pairs (`(4,12)`, `(6,10)`, `(8,12)`) have `d_B > 8` (and `(8,12)` has `d_A + d_B = 20 > 16`), exceeding the `[1, 8] x [1, 8] -> [2, 16]` FormalGen wire box prescribed by `brief_2026-12-08_p005.md` to align with Q25 `feistel_rounds <= 16`. This is a conservative narrower formal box rather than domain widening, and C2 passes identically on the 7/10 in-box pairs (`emp_R2 = 0.99999967`, `emp_max_rel_err = 0.001392`).
2. **`OBS-2` (Forward vs inverse singularity):** `nonzero_guards = []` is valid for the forward composition law `law_expr` (`+` and `**` on `sigma in [1/256, 1]`, `df >= 2`). The experimental inverse estimator `Df_hat = log(S_AB) / log(sigma)` requires `0 < sigma < 1`, satisfied by the pinned `P-005` masks `0x01` (`sigma = 0.5`) and `0x03` (`sigma = 0.25`).
3. **`OBS-3` (Secondary sequential tests + docstring nit):** Three secondary sequential checks (`c1_seq_outliers_3se`, `c1_seq_wls_th_r2`, `c1_seq_wls_th_intercept`) are enforced in `c1_seq["checks"]["c1_suite_pass"]` and pass `P-005`, though only `c1_seq_wls_th_slope` has a separate `NumericalTestSpec` entry. Separately, `fit_binomial_mle`'s docstring mentions cross-checking against `scipy L-BFGS-B` whereas the fallback uses `BFGS` only if Newton fails to converge; our independent scaled `L-BFGS-B` + finite-difference Hessian check confirms the Newton MLE values are exact to `<= 2.31e-10`.
4. **`OBS-4` (Linear LP relaxation vertices on unbound donor fields):** In `check_joint_feasibility` (`c = 0`, `omitted_nonlinear_constraints`), HiGHS places unbound donor variables at polytope corners (`b1`: `d:hash_entropy_bits = 0.0` at `d:coherence_sigma = 1/256`; `b2`: `d:composed_survival_factor = 0.0` at `d:coherence_sigma = 1.0, d:composed_df = 2.0`). Because `[0.0, 1.0]` was specified by `brief_2026-12-08_p005.md`, `2^-128` rounds to `0` under `Fraction.limit_denominator(10**9)`, all transferred wires are strictly positive/physical, `4/4` exact nonlinear-consistent physical 3-mechanism witnesses exist, and tightening with `strict_lower=True` plus `composed_survival_factor >= 16*coherence_sigma - 15` preserves certification identically, this is a FormalGen LP-relaxation artifact rather than a specification refutation.

---

## 5. Final Verdict

**UNREFUTED**
