# Adversarial Refutation Audit Report #2: Q25 (`q25_sigma`)

- **Date:** 2026-12-08
- **Question / Mechanism:** Q25 (`q25_sigma`, Living Formula v2.3, `SIGMA-FEISTEL-01`, `DF-FEISTEL-01`, `P-001`)
- **Audit Lens:** Adversarial Refuter #2 (Implementation Integrity, Multi-Round Swapped Feistel Independence, and FormalGen Specification / Provenance / Custody Audit)
- **Audit Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/scripts/refute_q25_mechanism.py`
- **Targets Audited (read-only):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/_packets/brief_2026-12-08.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/scripts/run_q25_sigma.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/q25_sigma.mechanism.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/results/q25_metrics.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/results/evidence_q25.json`
- **Verdict:** **UNREFUTED**

---

## Executive Summary

Every adversarial attack across implementation integrity, clean-room numerical
reproduction, multi-seed sensitivity, full 255-mask position invariance,
permutation controls, PRF ablations, multi-round swapped Feistel execution,
FormalGen provenance and domain bounds, `NumericalTestSpec` P-001 tolerance
strictness, Lean 4.35.0 live re-certification, receipt custody/chaining, tamper
resistance, and downstream wire compatibility **failed to break Q25 (`q25_sigma`)
or its FormalGen specification**.

Two important technical scope boundaries were surfaced and verified empirically
(neither refutes C1, C2, Control 3 as specified, or the FormalGen mechanism):

1. **Multi-round `DF-FEISTEL-01` observable boundary:** `run_q25_sigma.py` runs
   a genuine `d`-round swapped Feistel cipher (verified bit-identically
   invertible with 0 residual bytes; halves are NOT decoupled and independence
   is NOT faked). Its metric (`Obs A`: pathwise zero-perturbation of the
   two-byte pair `(L_0[j], R_0[j])` across all `d` rounds, `all(R_r[j] == L_{r-1}[j])`
   equivalently `all(P_r[j] == 0)`) genuinely follows `sigma^d = 2^(-h*d)` for
   `d in {1, 2, 3, 4}` (`0/12` > 3 SE; high-power `T=2000` z-scores unbiased).
   However, `sigma^d = 2^(-h*d)` does **not** describe end-to-end Feistel
   state-pair preservation (`Obs B`, which saturates at `sigma^2 = 2^(-2h)` for
   all `d >= 2` due to XOR self-cancellation `P_1 XOR P_3 == 0`), end-to-end
   single-half preservation (`Obs C1`, which saturates at `sigma = 2^(-h)` for
   all `d >= 1`), or single-half pathwise survival (`Obs D1`, which scales as
   `2^(-h*ceil(d/2)) = sigma^(d/2)` because Feistel half-swapping perturbs each
   half only on alternating rounds). Furthermore, on degenerate 1-byte symmetric
   states (`B=1, L_0 == R_0`) with a fixed key across rounds, `Obs A` breaks
   round independence (`z = +215.92`), confirming that per-round fresh keys (as
   implemented in `run_q25_sigma.py`) or full-block avalanche is genuinely
   load-bearing.
2. **FormalGen linear relaxation note:** `feistel_sigma_state` includes the
   exact tight convexity secant upper envelope `coherence_sigma + (255/2048)*h <= 1.0`
   (cutting the bounding-box area in half and rejecting upper-right infeasible
   combinations such as `h=8, sigma>=0.5`) and honestly declares the exact
   nonlinear identity `coherence_sigma == 2**(-hash_entropy_bits)` in
   `nonlinear_constraints` (emitted in `omitted_nonlinear_constraints`). Because
   no lower supporting tangent cuts (such as `sigma + ln(2)*h >= 1`) are added,
   below-curve points like `(h=0, sigma=1/256)` pass the LP pre-screen while
   explicitly flagging `omitted_nonlinear_constraints`. This is standard LP
   relaxation behavior for a strictly convex equality, not a vacuous domain box.

---

## Reproducible Verification Command and Verbatim Output

### Command

```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/scripts/refute_q25_mechanism.py
```

### Exit Code

`0`

### Verbatim Output

```text
=== ATTACK 1: IMPLEMENTATION INTEGRITY & CLEAN-ROOM REPRODUCTION ===
metrics_sha256 match: True (340d734ad9be0fa3fffece8f9eba2f77bd662a5528d969f1fd6d83ce459d3540)
Metrics/evidence summary parity: True (7/7)
Clean-room primary_b256 max diff:  p_hat=0.000e+00, z=0.000e+00, ols=1.110e-16
Clean-room diagnostic_b64 max diff: p_hat=0.000e+00, z=0.000e+00, ols=5.551e-16
Clean-room biased_hash max diff:   p_hat=0.000e+00, z=0.000e+00, ols=0.000e+00
Clean-room known_answer M=0x00 diff: 0.000e+00
Exact binomtest min p-value across 10 masks: 0.037258 (Bonferroni 0.05/10 = 0.005, 3-SE equiv ~ 0.0027)
Intra-block byte independence: max|lag1_corr|=0.00919, max|ctr_boundary_corr|=0.02789
Reversibility stress test: 240/240 exact

=== ATTACK 2: SEED SENSITIVITY, 255-MASK UNIVERSE, PERMUTATION & PRF ABLATION ===
25-seed sweep (B=256, T=200): C1 pass=25/25, C2 pass=25/25, R2=[0.999908, 0.999991], slope=[0.99342, 1.00744], intercept=[-0.00093, +0.00090], max_outliers(th/emp)=0/0
All 255 non-zero masks (B=256, T=40): R2=0.99928506, slope=1.000692, intercept=+0.000238, outliers>3SE=1/255 (expected ~0.69)
  h=1 (count= 8, theory=0.500000): mean=0.500867, range=[0.493945, 0.511816]
  h=2 (count=28, theory=0.250000): mean=0.250129, range=[0.240332, 0.259766]
  h=3 (count=56, theory=0.125000): mean=0.125480, range=[0.119434, 0.131543]
  h=4 (count=70, theory=0.062500): mean=0.062705, range=[0.057520, 0.069141]
  h=5 (count=56, theory=0.031250): mean=0.031539, range=[0.027246, 0.036914]
  h=6 (count=28, theory=0.015625): mean=0.015970, range=[0.013379, 0.017773]
  h=7 (count= 8, theory=0.007812): mean=0.007898, range=[0.006836, 0.008789]
  h=8 (count= 1, theory=0.003906): mean=0.003223, range=[0.003223, 0.003223]
Permutation control (100 non-identity shuffles): C1 pass=0/100, max R2=0.8782
PRF ablation (upper-nibble zero round fn): C1_ok=False, C2_ok=False, R2=0.79227, slope=1.37161, intercept=+0.03012, outliers_th=6/10

=== ATTACK 3: MULTI-ROUND DF-FEISTEL-01 SWAPPED FEISTEL AUDIT ===
Clean-room reproduction of Control 3 (seed=20261212): max |diff p_hat|=0.000e+00

Swapped Feistel multi-round observable decomposition (B=256, T=200, seed=20261230):
  Obs A  : Verifier zero-hit pair (all P_r[j]==0 for r=1..d)       [theory: 2^(-h*d)]
  Obs B  : E2E pair (L_d[j],R_d[j]) == parity_swap(L_0[j],R_0[j])  [theory: 2^(-h*min(d,2))]
  Obs C1 : E2E single-half L_0[j] preserved (parity-tracked)       [theory: 2^(-h)]
  Obs C3 : E2E avg byte preservation over all 2B bytes             [theory: (1+2^-h)/2 (d=1), 2^-h (d>=2)]
  Obs D1 : Pathwise never-hit L_0[j] only (odd rounds 1,3,...)     [theory: 2^(-h*ceil(d/2))]
  Obs F1 : Non-Feistel indep d perturbations, never-hit            [theory: 2^(-h*d)]
  Obs F2 : Non-Feistel indep d perturbations, E2E X_d == X_0       [theory: 2^(-h)]
  M=0x01(h=1) d=1 sig^d=0.500000 | ObsA=0.497773(z= -1.01) ObsB=0.497773(z=  -1.01) ObsC1=0.497773(z=  -1.01) ObsD1=0.497773(z=  -1.01) ObsF1=0.502793(z= +1.26) ObsF2=0.502793
  M=0x01(h=1) d=2 sig^d=0.250000 | ObsA=0.245957(z= -2.11) ObsB=0.245957(z=  -2.11) ObsC1=0.498633(z=+129.93) ObsD1=0.498633(z=+129.93) ObsF1=0.248945(z= -0.55) ObsF2=0.500332
  M=0x01(h=1) d=3 sig^d=0.125000 | ObsA=0.124277(z= -0.49) ObsB=0.248770(z= +84.68) ObsC1=0.499980(z=+256.56) ObsD1=0.251465(z= +86.53) ObsF1=0.124473(z= -0.36) ObsF2=0.502109
  M=0x01(h=1) d=4 sig^d=0.062500 | ObsA=0.064180(z= +1.57) ObsB=0.252598(z=+177.70) ObsC1=0.502324(z=+411.14) ObsD1=0.254277(z=+179.27) ObsF1=0.063262(z= +0.71) ObsF2=0.499902
  M=0x03(h=2) d=1 sig^d=0.250000 | ObsA=0.248359(z= -0.86) ObsB=0.248359(z=  -0.86) ObsC1=0.248359(z=  -0.86) ObsD1=0.248359(z=  -0.86) ObsF1=0.250371(z= +0.19) ObsF2=0.250371
  M=0x03(h=2) d=2 sig^d=0.062500 | ObsA=0.062070(z= -0.40) ObsB=0.062070(z=  -0.40) ObsC1=0.252910(z=+177.99) ObsD1=0.252910(z=+177.99) ObsF1=0.061035(z= -1.37) ObsF2=0.247734
  M=0x03(h=2) d=3 sig^d=0.015625 | ObsA=0.015898(z= +0.50) ObsB=0.062148(z= +84.88) ObsC1=0.247676(z=+423.38) ObsD1=0.064258(z= +88.73) ObsF1=0.015957(z= +0.61) ObsF2=0.250020
  M=0x03(h=2) d=4 sig^d=0.003906 | ObsA=0.004180(z= +0.99) ObsB=0.063242(z=+215.24) ObsC1=0.250469(z=+894.40) ObsD1=0.062559(z=+212.76) ObsF1=0.003418(z= -1.77) ObsF2=0.247285
  M=0x07(h=3) d=1 sig^d=0.125000 | ObsA=0.123047(z= -1.34) ObsB=0.123047(z=  -1.34) ObsC1=0.123047(z=  -1.34) ObsD1=0.123047(z=  -1.34) ObsF1=0.123145(z= -1.27) ObsF2=0.123145
  M=0x07(h=3) d=2 sig^d=0.015625 | ObsA=0.015820(z= +0.36) ObsB=0.015820(z=  +0.36) ObsC1=0.122813(z=+195.56) ObsD1=0.122813(z=+195.56) ObsF1=0.015566(z= -0.11) ObsF2=0.123281
  M=0x07(h=3) d=3 sig^d=0.001953 | ObsA=0.002090(z= +0.70) ObsB=0.015312(z= +68.47) ObsC1=0.122754(z=+619.10) ObsD1=0.015176(z= +67.77) ObsF1=0.001875(z= -0.40) ObsF2=0.124141
  M=0x07(h=3) d=4 sig^d=0.000244 | ObsA=0.000156(z= -1.27) ObsB=0.015020(z=+214.00) ObsC1=0.122559(z=+1771.52) ObsD1=0.015293(z=+217.96) ObsF1=0.000254(z= +0.14) ObsF2=0.121934
Multi-round summary (12 conditions, 2400 trials): rev_failures=0, ObsA >3SE=0/12, ObsB >10SE at d>=3=6/6, ObsD1 >10SE at d>=2=9/9
High-power Obs A check (T=2000, N=512,000 bytes/cond) z-scores: +1.24, -1.20, -1.28, -2.05, +1.48, -2.01 (mean=-0.64)
Fixed-key / small-block round-coupling edge probe (M=0x0F, h=4, d=2, theory sigma^2=0.003906):
  B=256 fresh_keys random : rate=0.003691 vs 0.003906 (z=   -0.78)
  B=256 fixed_key  random : rate=0.003945 vs 0.003906 (z=   +0.14)
  B=256 fixed_key  L0==R0 : rate=0.003809 vs 0.003906 (z=   -0.35)
  B=1   fresh_keys L0==R0 : rate=0.003480 vs 0.003906 (z=   -1.53)
  B=1   fixed_key  L0==R0 : rate=0.064140 vs 0.003906 (z= +215.92)

=== ATTACK 4: FORMALGEN SPEC, PROVENANCE, BOUNDS, TOLERANCES & RECEIPT AUDIT ===
Mechanism schema/roundtrip: roundtrip_dict=True, canonical_text=True, source_review=True, diag_errs=[]
Morphism feistel_hash_entropy_to_sigma: src=feistel_mask_spec -> dst=feistel_sigma_state, provenance='derived', law_expr='coherence_sigma = 2^(-hash_entropy_bits)', assumptions=['uniform_independent_masked_hash_bits', 'sha256_counter_mode_prf_pseudorandomness', 'bytewise_xor_feistel_round_independence']
Exit witness exact nonlinear check (sigma == 2^(-h)): True ({'coherence_sigma': 0.0625, 'hash_entropy_bits': 4.0})
Convexity secant audit: slope=255/2048=0.12451171875, g(0)=1.0000000000, g(8)=1.0000000000, max(0..8)=1.0000000000, nonlinear_declared=True
NumericalTestSpec count: 9 (all passed=True)
Adversarial P-001 boundary fail-closed test (11 probes): True
  IEEE-754 edge note: |0.99-1.0|=0.01000000000000001 > 0.01, |0.98-1.0|=0.02000000000000002 > 0.02 (FormalGen float check is 1 ULP stricter than P-001, never looser)
audit_evidence_file(evidence_q25.json): []
parent_receipt_hash == mechanism_receipt_hash: True (8e64d9a535222bbcbe16c901f6b7c0bb580d1dfd52881bed870a7eb49b9ca230)
pre_sha256 == mech.sha256(): True (a775d1e0953ed6bd99b586ee9013bdcbb329976d47fe5df174c697210169827c)
post_sha256 == sha256_record(clean_payload): True (146eb43134e2af29f004ef8089bff43152da7b89c487ffcc1578041be94433ff)
Live Lean 4.35 certification: bin=/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean, status=lean_kernel_verified, lock_match=True (7754bbc6c3dc232c3a68270f0b0c44f8fa8931f13cb7731b425490fdab6cbfc9)
Bit-for-bit live receipt reproduction: mech_receipt_hash=True, evidence_receipt_hash=True
Tamper tests (in-memory): lean_lock_tamper_caught=True, receipt_tamper_caught=True
Exit wire coherence_sigma signature: ('coherence_sigma', (0, 0, 0, 0, 0, 0, 0, 'dimensionless'), 'scalar') (matches expected=True)
Downstream valid compose: filled=True, feasible=True, exact_rat=True, omitted_nl=('donor:coherence_sigma == 2**(-hash_entropy_bits)',)
Downstream secant-infeasible (h=8, sigma>=0.5): filled=True, feasible=False, reason=joint_linear_infeasible
Downstream below-curve LP probe (h=0, sigma=1/256): feasible=True, omitted_nl=('donor:coherence_sigma == 2**(-hash_entropy_bits)',)
Downstream mistyped dim='bits' compose: filled=False

=== FINAL ADVERSARIAL REFUTER #2 SUMMARY ===
Attack 1 (Implementation integrity) : PASS (unrefuted)
Attack 2 (Seeds/255-mask/perm/PRF)  : PASS (unrefuted)
Attack 3 (Multi-round DF-FEISTEL-01): PASS (unrefuted, scope note)
Attack 4 (FormalGen/Lean/receipts)  : PASS (unrefuted)
VERDICT: UNREFUTED
```

---

## Detailed Findings by Attack Surface

### 1. Implementation Integrity Audit (`run_q25_sigma.py`)

- **No tautology, data leakage, or hardcoded outputs:** A clean-room
  re-implementation with zero imports from `run_q25_sigma.py` reproduced all
  five experiments (`primary_b256`, `diagnostic_b64`, `known_answer_m00`,
  `biased_hash_negative`, `multiround_df_feistel`) to `0.000e+00` in `p_hat`
  and `z_theory`, and `<= 5.55e-16` in OLS fits against `scipy.stats.linregress`.
- **Byte matching equivalence:** In a balanced masked Feistel round
  `R_out[j] = L[j] XOR (F(R, key)[j] AND M)`, XOR cancellation in `GF(2)^8`
  makes `R_out[j] == L[j]` algebraically identical to `(F(R, key)[j] AND M) == 0`.
  Both checks agree on every byte of every trial.
- **Exact binomial test & byte independence:** Exact two-sided
  `scipy.stats.binomtest` across all 10 primary masks yields minimum p-value
  `0.037258` (well above the 3-SE threshold `~0.0027`), confirming no
  Normal-approximation artifact hides an outlier at `h = 8` (`N*p = 200`).
  Intra-block byte lag-1 autocorrelation (`max|r| = 0.00919`, SE `0.0044`) and
  32-byte SHA-256 counter-block boundary correlation (`max|r| = 0.02789`, SE
  `0.0267`) show zero intra-block dependence.
- **Reversibility:** Exact inverse Feistel recovery passed 240/240 stress tests
  spanning block lengths `B in {1, 7, 32, 64, 256, 300}`, depths
  `d in {1, 2, 3, 5, 8}`, masks `{0x00, 0x01, 0x55, 0xFF}`, and both unbiased
  and biased round functions, in addition to the 7,400/7,400 trials in
  `q25_metrics.json`.
- **Robustness & ablations:** 25/25 independent seeds pass both C1 and C2 with
  `0/250` mask outliers > 3 SE. Across all 255 non-zero 8-bit masks
  (`0x01..0xFF`), `R2 = 0.999285`, `slope = 1.000692`, `intercept = +0.000238`,
  and `1/255` exceeds 3 SE (theoretical expectation `0.69`). Shuffling labels
  passes C1 `0/100` times; replacing SHA-256 with a low-entropy non-PRF round
  function fails both C1 (`R2 = 0.792`, `slope = 1.372`) and C2 (`6/10` > 3 SE).

### 2. Multi-Round `DF-FEISTEL-01` Audit

- **Did `run_q25_sigma.py` decouple the halves or fake independence?** **No.**
  Lines 397-419 execute authentic swapped Feistel transitions
  `cur_l, cur_r = next_l, next_r` (with `F(cur_r, key)` hashing the genuinely
  mutated right half each round) and verify exact `d`-round inversion back to
  `(left0, right0)` on all 1,200 trials.
- **What `survived[j]` actually measures (`Obs A`):** In round `r`, checking
  `next_r[j] == cur_l[j]` tests `P_r[j] == 0`. Taking the logical AND across
  `r = 1..d` measures pathwise zero-perturbation of the two-byte pair
  `(L_0[j], R_0[j])`: `L_0[j]` untouched on all odd rounds (`ceil(d/2)` hits)
  AND `R_0[j]` untouched on all even rounds (`floor(d/2)` hits). Because
  `ceil(d/2) + floor(d/2) = d`, its exact theoretical rate is
  `2^(-h*ceil(d/2)) * 2^(-h*floor(d/2)) = 2^(-h*d) = sigma^d`.
- **Empirical confirmation & zero-bias check:** Across 12 swapped-Feistel
  conditions (`M in {0x01, 0x03, 0x07}`, `d in {1, 2, 3, 4}`, `B=256, T=200`),
  `Obs A` matches `2^(-h*d)` with `0/12` > 3 SE (`|z| <= 2.11`) and agrees with
  non-Feistel independent perturbations (`Obs F1`). A high-power check
  (`T=2000`, `N=512,000` bytes/condition) yielded z-scores
  `+1.24, -1.20, -1.28, -2.05, +1.48, -2.01`, confirming that the six negative
  z-scores observed in seed `20261212` were sampling variance (`(1/2)^6 = 1.56%`)
  rather than systematic negative bias.
- **Exact scope boundaries for downstream consumers:**
  - `Obs B` (end-to-end state-pair equality `(L_d[j], R_d[j]) == parity_swap(L_0[j], R_0[j])`)
    equals `2^(-h * min(d, 2))` because XOR is an involution (`P_1 XOR P_3 == 0`
    whenever `P_1 == P_3`), saturating at `sigma^2` for all `d >= 2` and diverging
    from `sigma^d` by `+68.47` to `+215.24` SE at `d in {3, 4}`.
  - `Obs C1` (end-to-end single-half preservation of `L_0[j]`) saturates at
    `sigma = 2^(-h)` for all `d >= 1` (`+129.93` to `+1771.52` SE at `d >= 2`).
  - `Obs D1` (pathwise zero-perturbation of a single tracked half `L_0[j]`)
    equals `2^(-h * ceil(d/2))` (`sigma^(d/2)`), diverging by `+67.77` to
    `+217.96` SE at `d >= 2`.
  - Fixed-key degenerate coupling at `B=1, L_0 == R_0` breaks round independence
    (`rate = 0.06414` vs `0.00391`, `z = +215.92`), whereas fresh per-round keys
    (used by `run_q25_sigma.py`) restore exact independence (`z = -1.53`).

### 3. FormalGen Specification, Provenance, Tolerances & Custody Audit

- **Schema & diagram:** `mechanism_from_json` round-trips identically to disk
  JSON (`canonical_text = True`), `source_review.passed = True`, and
  `validate_mechanism_diagram = []`.
- **Provenance honesty:** `feistel_hash_entropy_to_sigma` claims
  `provenance = "derived"` for `law_expr = "coherence_sigma = 2^(-hash_entropy_bits)"`.
  This is honestly earned: `2^(-h)` is an exact combinatorial derivation under
  uniform independent bits, and all three load-bearing physical/cryptographic
  premises (`uniform_independent_masked_hash_bits`,
  `sha256_counter_mode_prf_pseudorandomness`,
  `bytewise_xor_feistel_round_independence`) are explicitly declared in
  `assumptions`.
- **Domain, linear & nonlinear constraints:**
  - Entry witness `(h=4.0, Df=1.0)` and exit witness `(h=4.0, sigma=0.0625)`
    satisfy every field bound, every linear constraint in exact `Fraction`
    arithmetic, and the exact nonlinear identity `0.0625 == 2^(-4)`.
  - The linear constraint `coherence_sigma + 0.12451171875 * hash_entropy_bits <= 1.0`
    is the exact binary-float convexity secant `sigma + (255/2048)*h <= 1.0`
    over `h in [0, 8]`, tight at `h=0` and `h=8`, never excluding any valid
    `(h, 2^(-h))`, and actively rejecting infeasible upper-right combinations
    (`h=8, sigma>=0.5` -> `joint_linear_infeasible`).
  - `nonlinear_constraints` explicitly records
    `coherence_sigma == 2**(-hash_entropy_bits)`, which `check_joint_feasibility`
    honestly surfaces in `omitted_nonlinear_constraints`.
- **`NumericalTestSpec` strictness against `P-001`:** All 5 P-001 criteria
  (`c1_ols_r2`, `c1_ols_slope`, `c1_ols_intercept`,
  `c2_max_3se_outliers_theory`, `c2_max_3se_outliers_empirical`) and all 4
  reversibility/control checks match or tighten P-001 with zero tolerance
  loosening. All 11 adversarial boundary failure probes fail closed cleanly
  (and IEEE-754 float64 makes `|0.99 - 1.0| = 0.01 + 8.9e-18 > 0.01`, 1 ULP
  stricter than P-001, never looser).
- **Receipt custody & live Lean 4.35.0 verification:**
  - `audit_evidence_file(evidence_q25.json) == []`.
  - `parent_receipt_hash` is non-empty and matches
    `formalgen_certification.mechanism_receipt_hash`
    (`8e64d9a535222bbcbe16c901f6b7c0bb580d1dfd52881bed870a7eb49b9ca230`).
  - `pre_sha256 == mech.sha256() == record_sha256`
    (`a775d1e0953ed6bd99b586ee9013bdcbb329976d47fe5df174c697210169827c`),
    `post_sha256 == sha256_record(clean_payload)`
    (`146eb43134e2af29f004ef8089bff43152da7b89c487ffcc1578041be94433ff`),
    `metrics_sha256 == sha256(q25_metrics.json)`
    (`340d734ad9be0fa3fffece8f9eba2f77bd662a5528d969f1fd6d83ce459d3540`).
  - Live Lean 4.35.0 kernel verification returns `lean_kernel_verified` with
    matching `lock_sha256`
    (`7754bbc6c3dc232c3a68270f0b0c44f8fa8931f13cb7731b425490fdab6cbfc9`), and
    live in-memory `certify_mechanism_with_evidence` reproduces both
    `mechanism_receipt_hash` and `receipt_hash`
    (`662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13`)
    bit-for-bit.
  - In-memory tamper probes on both the Lean certificate bounds and receipt
    `post_sha256` fail closed cleanly.
- **Downstream wire compatibility:** Exit field `feistel_sigma_state.coherence_sigma`
  has exact canonical signature
  `('coherence_sigma', (0, 0, 0, 0, 0, 0, 0, 'dimensionless'), 'scalar')`,
  bounds `[0.00390625, 1.0]`, `required=True`. It composes cleanly with valid
  downstream consumers (`exact_rational_verified=True`), blocks secant-infeasible
  consumers (`joint_linear_infeasible`), and blocks dimension-mismatched
  consumers (`all_required_filled=False`).

---

## Final Verdict

**UNREFUTED**
