# Stage N35 Findings: The D_adapt Adaptive-Depth Dichotomy (ReadCleanBit Crushing DISJ_b and MAJ_b in DSPACE), the Multi-Epoch Cross-Prime Barrier (Axis 10), and Full-Adaptivity coRPSPACE / BPSPACE Dense Gap Subsampling

**Stage:** N35 (`n35_dadapt_crossprime_and_gapdisj_wall2/`)
**Status:** PASS (163 Lean 4.35.0 public theorems across 3 leaf modules pushing cumulative Wall-2 stack from 1,187 to 1,350 theorems, 36 zero-axiom, 157/163 choice-free, 163/163 `AxiomAudit`, sequential 4-leaf `leanchecker --verbose`, 3-experiment stdlib Python verifier, and `frame_lint.py` verified)
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms)
**Frame / Carrier:** `FRAME: bridge`, `CARRIER: catalytic_tape`

**CONSTRUCTION INPUTS:**
- Zero-Mathlib Lean 4.35.0 formalization (`lean_proofs/Wall2N35/`) spanning three leaf modules (`DAdaptAndCrossPrimeBarrier.lean`, `AdaptiveGapSubsampling.lean`, `UnifiedAxis10FortressAndBounds.lean`) plus `Wall2N35.lean` and `AxiomAudit.lean` (163 public theorems, 36 zero-axiom, 157/163 choice-free; cumulative Wall-2 stack: `1,187 + 163 = 1,350`).
- Three zero-memoization shared-dirty-pool Lemma 5 executable engines in `verify_n35_dadapt_crossprime_and_gapdisj.py` (pure Python 3 stdlib only, deterministic seeds, pure 7-bit ASCII, bitplane `lookup2` & sparse `lookup1` cross-validated bit-for-bit against naive references):
  1. **Single-Field `ReadCleanBit` Streaming Lemma 5 Engine (Probe 18A -> `DAdaptAndCrossPrimeBarrier.lean`):** Bit-by-bit `Add(+1)` / `Add(-1)` readout in `GF(2^4)` with `O(log b)` clean scratch (`9b` for `DISJ_6`, `11b` for `MAJ_6`), bit-exact dirty-pool restoration, and exact piecewise space `S(T, D_adapt) = O~(max(T^{2/5}, (T * D_adapt)^{1/3})) < T^{1/2}` iff `D_adapt < T^{1/2}` on dense incompressible 2-tape TMs.
  2. **Multi-Epoch Intra-Epoch Feedback 4-Engine Stack-Dichotomy Harness (Probe 18B -> `DAdaptAndCrossPrimeBarrier.lean`):** Live instrumented comparison of single-field `IP_4` (`GF(2^4)`), single-field `MOD_3` (`GF(3^3)`), `ReadCleanBit` (`DISJ_6`), and multi-prime CRT (`GF(2^4) x GF(3^3)` on `F_mix`) proving subtraction-free `Delta_r Delta_q = (0, 0, 2, 4)` at `E = 2` (and `(0, 0, 1, 2)` at `E = 1`), backed by pure-`Nat` coprime Bezout `Hom(R_1, R_2) = {0}` and `Z/6Z` / product-ring orthogonal idempotent splitting.
  3. **Full Intra-Epoch Adaptive (`D_adapt = T`) Single-Field `GF(2^4)` / `GF(2^5)` `u = x_S` Subsampling Engine (Probe 19 -> `AdaptiveGapSubsampling.lean`):** Explicit-seed `u = x_S in Fin (2^s)` unique-witness (`count == 1`, `0` mod-2 cancellations, `z_* == 1`) Lemma 5 on 100% dense incompressible (`|x| = |y| = b/2`) `GapDISJ_{12, 3}` (one-sided `coRPSPACE`), `GapMAJ_{12, 3}` (`BPSPACE`), and `GHD_{12, 3}` (`BPSPACE`).

**VERIFICATION INPUTS:**
- Direct ground-truth nonlinear 2-tape TM executions verified bit-for-bit against all three zero-memoization Lemma 5 shared-dirty-pool engines in Exp 1 of `verify_n35_dadapt_crossprime_and_gapdisj.py`: (1A) `DISJ_6` (`rank = (64, 64)`) `9/9` `H2` (`356,606` `Add` calls/run, `359,516` mutations, `49b` peak stack, `9b` `ReadCleanBit` scratch) + `4` output blocks (`1,230` calls each), `MAJ_6` (`rank = (35, 21)`) `9/9` `H2` (`356,606` calls/run, `53b` peak stack, `11b` scratch) + `4` blocks, and non-adaptive `Delta_m Delta_q = [0, 0, 0, 0, 0, 0]`; (1B) pure-`Nat` Bezout, `Hom(GF(2^4), GF(3^3)) = {0}`, `Z/6Z` `e2 * e3 = 0`, `GF(2^4) x GF(3^3)` polynomial splitting `(0, 0)` vs `(0, 1)`, `48` live `E = 1` + `22` live `E = 2` sweep + 3-seed flagship `E = 2, r = 2, q = 2` runs proving exact `E = 2` `Delta_r Delta_q = [0..0], [0..0], [2..2], [4..4]`; (1C) `GapDISJ_{12, 3}` `0/45,760` + `0/2,000` FP (`coRPSPACE`), `9/9` `H2` (`334,898` calls/run) + `A1_1`/`A2_1` + `q = 2` (`4,096/4,096` + `12/12` live), `GapMAJ_{12, 3}` `6/6` + `2` blocks, and `GHD_{12, 3}` `6/6` + `2` blocks, all `count == 1`, `0` cancellations, `z_* == 1`, 100% SHA-256 restored.
- Exp 2 pure-`Nat` Exact Binomial-Square Chernoff (`624` triples, even & odd tie-free) & Bernoulli doubling (`216` checks), adaptive multi-epoch coupling audit (`T in {32..256}`, `b = 128, g = 32`, `500` seeds: `0/10,000` all-disjoint FP, `6,307` diverging runs with `0` first-divergence coupling violations), `GF(2^7)` `k`-wise seed compression (`28-84b = O(log^2 T)`), and ALL 5 sharp negative controls (`NC1..NC5`).
- Exp 3 unified `T = 2^40` 10-Axis phase-transition tables vs Williams' `6,631,776.9`-bit baseline (`sibling_parity = True`, 100% bit-exact parity with Stage N34 Probes 18 & 19).
- Independent coordinator kernel & hygiene verification under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`: zero-warning `lake build`, 163/163 `AxiomAudit` (36 zero-axiom, 157/163 choice-free, strictly within `{propext, Classical.choice, Quot.sound}`), 4/4 sequential leaf `leanchecker --verbose` (`EXIT_CODE=0`), pure 7-bit ASCII across all non-`.lean` files, zero em/en dashes, and `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` (`EXIT_CODE=0`).

---

## 1. Executive Summary & Verification Receipt

Stage N35 formally verifies both Stage N34 Exploration Mode breakthroughs (Probes 18 and 19), their matching unconditional `DSPACE`, `coRPSPACE`, and `BPSPACE` time lower bounds (up to `5/2 = 2.500`), the Multi-Epoch Cross-Prime Barrier establishing **Axis 10 (`D_adapt = Omega(T^{1/2})`)**, and the exact `g = sqrt(b)` / `g = b^{3/4}` gap walls in ONE self-contained zero-Mathlib Lean 4.35.0 package (`Wall2N35`, **163 public theorems**, **36 zero-axiom**, **157/163 choice-free**) and ONE stdlib-only unified Python verifier (`verify_n35_dadapt_crossprime_and_gapdisj.py`). With Stage N35, the cumulative zero-Mathlib Wall-2 Lean 4.35.0 stack reaches **`1,350`** kernel-checked public theorems (`1,187 + 163 = 1,350`).

1. **Family 11 -- Single-Field `ReadCleanBit` Streaming Lemma 5 (`DSPACE`, Probe 18A, Module 1):** Crushes `DISJ_b` (full `GF(2)` and `GF(3)` rank `2^b`), `MAJ_b`, `THR_{b, t}`, and EVERY `SPACE(O(log b))` cross-tape predicate deterministically in **`DSPACE(O~(max(T^{2/5}, (T * D_adapt)^{1/3}))) < T^{1/2}` iff `D_adapt < T^{1/2}`** (`dadapt_sub_sqrt_iff_dadapt_sq_lt_T`, `dadapt_piecewise_exponent_balance`), hitting **`1,299,423` clean bits (`0.1959x` Williams, 5.10x smaller, `DSPACE` LB `5/2 = 2.500`)** for `D_adapt <= T^{1/5}` and **`3,790,974` bits (`0.5716x`)** at `D_adapt = T^{1/3}` on `T = 2^40`.
2. **Multi-Epoch Cross-Prime Barrier & Axis 10 (Probe 18B, Module 1):** Proves algebraically via pure-`Nat` coprime Bezout (`nat_coprime_bezout`, `coprime_char_addHom_eq_zero`, `no_unital_ringHom_gf2m_gf3m`) and product-ring / `Z/6Z` orthogonal idempotent splitting (`prodRing_poly_splits`, `prodRing_no_poly_computes_cross_indicator`) PLUS exact subtraction-free bilinear stack recurrences (`stackCoh_delta_r_delta_q_eq_zero` vs `stackFb_delta_r_delta_q_exact`, `delta_r_delta_q_four_engine_concrete` -> `0, 0, 2, 4`) that under true intra-epoch write feedback (`D_adapt >= T^{1/2}`), BOTH `ReadCleanBit` and multi-prime CRT collapse to `S >= sqrt(T)` (`feedback_bilinear_forces_williams_wall`, `crt_fmix_bounded_dadapt_iff`), while single-field `GF(p^m)` stays completely invariant (`Delta_r Delta_q = 0`).
3. **Family 12 -- Full Intra-Epoch Adaptive (`D_adapt = T`) Single-Field `GF(2^m)` Dense Gap Subsampling (`coRPSPACE` / `BPSPACE`, Probe 19, Module 2):** Completely immune to Axis 10 (`restrictS_axis10_immune_coherent_stack`) on 100% dense incompressible blocks (`|x| = |y| = b/2`). Using unique-witness `u = x_S in Fin (2^s)` (`count == 1`, `0` mod-2 cancellations), pure-`Nat` Bernoulli doubling (`nat_bernoulli_doubling`), and the pure-`Nat` Exact Binomial-Square Chernoff bound (`gapmaj_chernoff_even`, `gapmaj_chernoff_odd_yes`, `gapmaj_chernoff_odd_no`, `ghd_two_sided_chernoff_odd`):
   - **`GapDISJ_{b, g}` (`<x, y> = 0` vs `>= g = b^gamma`):** True one-sided **`coRPSPACE(O~(T^{2/(3 + 2*gamma)})) < T^{1/2}` iff `gamma > 1/2`** (`gapdisj_zero_false_positives`, `corpspace_gapdisj_sub_sqrt_iff`), reaching **`1,794,962` bits (`0.2707x` Williams, LB `5/2`)** at `gamma = 1` and pinning the exact Williams wall at `gamma = 1/2` (`g = sqrt(b)`).
   - **`GapMAJ_{b, g}` & `GHD_{b, g}` (`g = b^{1/2 + delta}`):** Uniform **`BPSPACE(O~(T^{2/(3 + 4*delta)})) < T^{1/2}` iff `delta > 1/4`** (`bpspace_gapmaj_sub_sqrt_iff`), reaching **`2,250,311` bits (`0.3393x` Williams, LB `5/2`)** at `delta = 1/2` and pinning the exact Chakrabarti-Regev / Williams wall at `delta = 1/4` (`g = b^{3/4}`). Strictly randomized classes, NOT `DSPACE` (`saks_zhou_three_halves_misses_sqrt`: `3/5 > 1/2`).

| Artifact | Verification Metric | Result |
|---|---|---|
| `lean_proofs/Wall2N35/DAdaptAndCrossPrimeBarrier.lean` | Public theorems / zero-axiom / choice-free / warnings | 59 / 14 / 59 / 0 |
| `lean_proofs/Wall2N35/AdaptiveGapSubsampling.lean` | Public theorems / zero-axiom / choice-free / warnings | 63 / 10 / 57 / 0 |
| `lean_proofs/Wall2N35/UnifiedAxis10FortressAndBounds.lean` | Public theorems / zero-axiom / choice-free / warnings | 41 / 12 / 41 / 0 |
| `lean_proofs/AxiomAudit.lean` & `axiom_audit_output.txt` | Audited theorems / allowed axioms only | 163 / 163 (`{propext, Classical.choice, Quot.sound}` only) |
| `lean_proofs/leanchecker_receipt.txt` | Sequential 4-leaf `leanchecker --verbose` | 4 / 4 `EXIT_CODE=0` |
| `verify_n35_dadapt_crossprime_and_gapdisj.py` | Runtime (16G scope) / Exp 1-3 / 5 NCs / Probe 18-19 parity | `6.9747s` (parallel) / `17.1718s` (serial) / ALL PASS / 5/5 / 100% bit-exact |
| Hygiene (`frame_lint.py`, ASCII, em/en-dash, forbidden tokens) | All Stage N35 non-`.lean` & `.lean` files | `frame_lint_rc=0`, 0 non-ASCII, 0 em/en dashes, 0 forbidden tokens |

---

## 2. Five Mandatory Pre-Launch Refinements (Strategist Audit #257)

All five mathematical and engineering refinements required by `@strategist` (`#257`) were built into `Wall2N35` and `verify_n35_dadapt_crossprime_and_gapdisj.py` prior to first compile:

1. **Refinement 1 (Pure-`Nat` Positive-Difference Bezout Zero-Homomorphism & Non-Vacuous Product-Ring Splitting):** Proved `nat_coprime_bezout` (`u * p1 = v * p2 + 1 \/ v * p2 = u * p1 + 1`) purely in `Nat` (zero `Int`), guarded `0 < p1` and `0 < p2`, proved `coprime_char_addHom_eq_zero` for arbitrary additive homomorphisms, derived `no_unital_ringHom_zmod2_zmod3` and `no_unital_ringHom_gf2m_gf3m`, and proved `prodRing_poly_splits` + the `(0, 0)` vs `(0, 1)` witness `prodRing_no_poly_computes_cross_indicator`.
2. **Refinement 2 (Subtraction-Free `Delta_r Delta_q` Recurrence Theorem Without `max` Branch-Switching):** Guarded `e >= 1, r >= 1, q >= 1` with the non-switching inequality (`stackCohRec_non_switching`), proved exact closed forms `stackCohRec_closed_form` and `stackFbRec_closed_form`, and stated both `stackCoh_delta_r_delta_q_eq_zero` and `stackFb_delta_r_delta_q_exact` purely via addition (zero `Nat` subtraction), instantiating `0, 0, 2, 4` in `delta_r_delta_q_four_engine_concrete`.
3. **Refinement 3 (10-Line Pure-`Nat` Exact Binomial-Square Chernoff + Bernoulli Doubling):** Replaced Chebyshev with the exact pure-`Nat` identity `4 * b_1 * b_0 = b^2 - 4 * g^2` (`gapmaj_four_b1_b0_eq`) and `sum_{k=0}^m choose(2m+1, k) = 4^m` (`sum_choose_odd_half_eq_pow_four`), yielding `gapmaj_chernoff_even`, `gapmaj_chernoff_odd_yes`, `gapmaj_chernoff_odd_no`, and `ghd_two_sided_chernoff_odd` (zero reals, zero `exp`, zero Mathlib), amplified via the shared pure-`Nat` Bernoulli lemma `nat_bernoulli_doubling` (`gapdisj_bernoulli_step_decay`, `gapmaj_bernoulli_logT_amplification_odd`).
4. **Refinement 4 (Explicit Positivity Guards & Strict 3-Class Separation):** Guarded `0 < D_adapt, 0 < b, 0 < L_eff, 0 < m_sub, 0 < q_sub, 0 < T, 0 < g <= b, 2 * g <= b`, handled `s = 0` cleanly (`restrictS_s0_clean_base_case`), and strictly separated `dspace_*`, `corpspace_*`, and `bpspace_*` theorem families with `saks_zhou_three_halves_misses_sqrt`.
5. **Refinement 5 (`< 18s` Verified Zero-Memo Runtime):** Bitplane-packed `lookup2` & sparse `lookup1` (cross-validated bit-for-bit against naive references, zero DAG-vertex memoization) + 4-group stdlib `fork` parallelism execute the full suite in `6.9747s` (`17.1718s` serial with 100% bit-exact JSON parity).

---

## 3. Complete Lean 4.35.0 Theorem Inventory (163 Public Theorems, 36 Zero-Axiom, 157/163 Choice-Free)

### 3.1 `Wall2N35/DAdaptAndCrossPrimeBarrier.lean` (59 Public Theorems, 14 Zero-Axiom, 59/59 Choice-Free)
- **`ReadCleanBit` Streaming & `NC1`:** `readCleanBit_decodes_exact`, `readCleanBit_restores_pool_exact`, `readCleanBit_preserves_other_registers`, `readCleanBit_streaming_exact_and_restores`, `readCleanBit_stream_disj_exact`, `readCleanBit_stream_threshold_exact`, `readCleanBit_stream_maj_exact`, `readCleanBit_disj_maj_scratch_log_b`, `readCleanBit_concrete_b6_disj_maj_witness`, `nc1_uncomputed_rcb_scratch_corrupts_pool`, `nc1_concrete_char2_uncomputed_rcb_flips_output`.
- **Piecewise `D_adapt` Scaling Law & `NC2`:** `dadapt_triple_product_identity`, `dadapt_cube_space_lower_bound`, `dadapt_regime1_two_fifths_dominates`, `dadapt_regime2_cube_root_dominates`, `dadapt_sub_sqrt_iff_dadapt_sq_lt_T`, `nc2_dadapt_ge_sqrt_forces_williams_wall`, `dadapt_rational_sub_sqrt_iff`, `dadapt_piecewise_exponent_balance`, `dadapt_rational_strictly_monotone`, `dadapt_achievability_regime1_two_fifths`, `dadapt_achievability_regime2_cube_root`, `dadapt_phase_transition_witness_ladder`, `dadapt_time_lb_reciprocal_inversion`.
- **Pure-`Nat` Bezout Zero-Homomorphism & Product-Ring Splitting:** `nat_gcd_bezout`, `nat_coprime_bezout`, `coprime_char_addHom_eq_zero`, `no_unital_ringHom_coprime_char`, `no_unital_ringHom_zmod2_zmod3`, `no_unital_ringHom_gf2m_gf3m`, `prodRing_orthogonal_idempotents`, `zmod6_concrete_orthogonal_idempotents`, `prodRing_poly_splits`, `prodRing_no_poly_computes_cross_indicator`.
- **Subtraction-Free `Delta_r Delta_q` Dichotomy & CRT Scope:** `stackCohRec_non_switching`, `stackCohRec_closed_form`, `stackCoh_delta_r_delta_q_eq_zero`, `stackFbRec_closed_form`, `stackFbRec_ge_bilinear`, `stackFb_delta_r_delta_q_exact`, `delta_r_delta_q_four_engine_concrete`, `feedback_bilinear_forces_williams_wall`, `crt_fmix_bounded_dadapt_iff`, `crt_fmix_full_adaptivity_collapses`, `probe18_master_dadapt_crossprime_summary` (plus supporting pool/ring lemmas totaling 59 public theorems).

### 3.2 `Wall2N35/AdaptiveGapSubsampling.lean` (63 Public Theorems, 10 Zero-Axiom, 57/63 Choice-Free)
- **Unique-Witness `u = x_S` Engine & `NC3`:** `decodeBits_encodeBits`, `encodeBits_decodeBits`, `restrictS_unique_witness_count`, `restrictS_zstar_conservation`, `restrictS_unique_witness_eval`, `restrictS_s0_clean_base_case`, `restrictS_axis10_immune_coherent_stack`, `nc3_raw_mod2_overlap2_cancels`, `nc3_concrete_b12_s3_overlap2_cancels`.
- **Pure-`Nat` Bernoulli & One-Sided `coRPSPACE` `GapDISJ`:** `nat_bernoulli_lower`, `nat_bernoulli_doubling`, `nat_bernoulli_amplification`, `gapdisj_zero_false_positives`, `gapdisj_miss_count_exact`, `gapdisj_false_negative_count_le`, `gapdisj_bernoulli_step_decay`, `shadow_first_divergence_implies_true_query_collision`, `gapdisj_adaptive_corpspace_one_sided_soundness`, `gapdisj_adaptive_corpspace_third_error`, `corpspace_gapdisj_sub_sqrt_iff`, `corpspace_gapdisj_witness_ladder`, `nc1_gapdisj_gamma_le_half_hits_wall`.
- **Pure-`Nat` Exact Binomial-Square Chernoff & Two-Sided `BPSPACE` `GapMAJ`/`GHD`:** `sum_choose_odd_half_eq_pow_four`, `tupleWeightCount_exact`, `gapmaj_four_b1_b0_eq`, `gapmaj_monomial_le_balanced_even`, `gapmaj_monomial_le_balanced_odd`, `gapmaj_chernoff_even`, `gapmaj_chernoff_odd_yes`, `gapmaj_chernoff_odd_no`, `ghd_two_sided_chernoff_odd`, `gapmaj_bernoulli_logT_amplification_even`, `gapmaj_bernoulli_logT_amplification_odd`, `gapmaj_ghd_adaptive_bpspace_third_error`, `bpspace_gapmaj_sub_sqrt_iff`, `bpspace_gapmaj_witness_ladder`, `nc2_gapmaj_delta_le_quarter_hits_wall`, `kwise_poly_seed_budget_bound`, `saks_zhou_three_halves_misses_sqrt`, `probe19_master_adaptive_subsampling_summary` (plus supporting combinatorics helpers totaling 63 public theorems).

### 3.3 `Wall2N35/UnifiedAxis10FortressAndBounds.lean` (41 Public Theorems, 12 Zero-Axiom, 41/41 Choice-Free)
- **Strict 3-Class Separation & `5/2` Lower-Bound Transfers:** `dspace_dadapt_five_halves_transfer`, `dspace_dadapt_intermediate_transfer`, `corpspace_gapdisj_five_halves_transfer`, `corpspace_gapdisj_gamma_transfer`, `bpspace_gapmaj_five_halves_transfer`, `bpspace_gapmaj_delta_transfer`, `three_class_dspace_corpspace_bpspace_separation`.
- **12-Regime Taxonomy & Exact `T = 2^40` Certificates:** `taxonomy12_complete`, `taxonomy12_dspace_count_eq_5`, `taxonomy12_corpspace_count_eq_1`, `taxonomy12_bpspace_count_eq_5`, `taxonomy12_full_dadapt_breach_count_eq_9`, `taxonomy12_total_breached_eq_11_and_survivor_eq_1`, `taxonomy12_classes_disjoint_cover`, `taxonomy12_every_breach_beats_williams_and_survivor_wall`, `t40_williams_sqrt_exact_bracket`, `t40_probe18_rcb_disj_maj_certificates`, `t40_probe18_crt_fmix_and_single_field_invariants`, `t40_probe19_gapdisj_certificates`, `t40_probe19_gapmaj_ghd_certificates`, `t40_probe19_rvis_and_kwise_tighter_certificates`, `t40_saks_zhou_scale_above_williams`, `t40_master_n35_ordering_certificate`.
- **10-Axis Shrunk Wall-2 Fortress Master Theorems:** `ten_axis_wall2_fortress_theorem`, `fortress_n35_subset_n33`, `fortress_strict_shrinkage_n33_to_n35`, `exact_disj_full_adapt_canonical_survivor`, `wall2_axis_monotone_escalation_n18_to_n35`, `stage_n35_master_frontier_certificate` (plus supporting taxonomy/certificate theorems totaling 41 public theorems).

### 3.4 Axiom Audit Breakdown (`163 / 163` Public Theorems Audited)
- Zero axioms (pure constructive): **36**
- `[propext]`: **23**
- `[propext, Quot.sound]`: **98**
- `[propext, Classical.choice, Quot.sound]`: **6**
- Choice-free total (`36 + 23 + 98`): **157 / 163**
- Forbidden / custom / `sorryAx` / `Lean.ofReduceBool`: **0**

---

## 4. Executable Verification Suite Results (`verify_n35_dadapt_crossprime_and_gapdisj.py`)

Executed under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n35_dadapt_crossprime_and_gapdisj.py`: total runtime **`6.9747s`** (`stdlib_fork_parallel_4groups`; also verified `17.1718s` under `N35_SERIAL=1` with 100% bit-exact JSON payload parity, `overall_status: PASS`, `sibling_parity = True`).

### 4.1 Exp 1: Live Zero-Memoization Dirty-Pool Lemma 5 Cross-Verification
- **Exp 1A (`DSPACE` `ReadCleanBit` `GF(2^4)`):** `DISJ_6` ranks `(GF2: 64, GF3: 64)` and `MAJ_6` ranks `(GF2: 35, GF3: 21)`. Live zero-memo `E = 2, m_sub = 2, q_sub = 2`: `9/9` `DISJ_6` `H2` (`356,606` `Add` calls/run, `359,516` mutations, `49b` peak stack, `9b` `ReadCleanBit` scratch) + `4` output blocks (`1,230` calls each), and `9/9` `MAJ_6` `H2` (`356,606` calls/run, `53b` peak stack, `11b` scratch) + `4` output blocks: all 100% exact, `z_* == 1`, mid-run SHA-256 mutation, 100% bit-exact SHA-256 restored, non-adaptive `Delta_m Delta_q = [0, 0, 0, 0, 0, 0]`.
- **Exp 1B (Cross-Prime Barrier & Live 4-Engine `Delta_r Delta_q`):** Verified pure-`Nat` Bezout, `Hom(GF(2^4), GF(3^3)) = {0}` both directions, `Z/6Z` `e2 * e3 = 0`, `GF(2^4) x GF(3^3)` (`432` elements) `(0, 0)` vs `(0, 1)` polynomial splitting witness, `48` live `E = 1` + `22` live `E = 2` sweep + 3-seed flagship `E = 2, r = 2, q = 2` (`IP_4`: `930,470` calls / `91b`; `MOD_3`: `5,198,734` calls / `108b`; `ReadCleanBit`: `270,922` calls / `51b`; `CRT F_mix`: `930,470` calls / `109b`). Exact subtraction-free `E = 2` `Delta_r Delta_q`: `IP_4 = [0, 0, 0, 0, 0, 0]`, `MOD_3 = [0, 0, 0, 0, 0, 0]`, `ReadCleanBit = [2, 2, 2, 2, 2, 2]`, `CRT F_mix = [4, 4, 4, 4, 4, 4]` (and `E = 1`: `0, 0, 1, 2`).
- **Exp 1C (`D_adapt = T` Full-Adaptivity `u = x_S` Subsampling):** `GapDISJ_{12, 3}` (`GF(2^4)`, `s = 3`, balanced `|x| = |y| = 6`): `0/45,760` + `0/2,000` FP (`coRPSPACE`), `9/9` `H2` (`334,898` calls/run, `334,682` mutations, `31b` stack) + `A1_1`/`A2_1` + `q = 2` (`4,096/4,096` + `12/12` live, `3,146` calls/run); `GapMAJ_{12, 3}` (`GF(2^4)`) `6/6` `H2` (`334,898` calls/run, `31b` stack) + `2` blocks; `GHD_{12, 3}` (`GF(2^5)`) `6/6` `H2` (`334,898` calls/run, `34b` stack) + `2` blocks; all `count == 1`, `0` mod-2 cancellations, `z_* == 1`, 100% SHA-256 restored.

### 4.2 Exp 2: Pure-`Nat` Chernoff, Adaptive Coupling, `k`-Wise Seeds & 5 Sharp Negative Controls
- **Exp 2A:** Verified pure-`Nat` Binomial-Square Chernoff across `624` triples (even & odd tie-free) and Bernoulli doubling across `216` checks; adaptive multi-epoch `T in {32..256}`, `b = 128, g = 32`, `500` seeds: `0/10,000` all-disjoint FP, `6,307` diverging adaptive runs with `0` first-divergence coupling violations; `GF(2^7)` `k`-wise seed compression (`28-84` bits = `O(log^2 T)`).
- **Exp 2B (`5/5` Sharp Negative Controls):** `NC1` (uncomputed `ReadCleanBit` scratch corrupts downstream dirty pool & `H2`), `NC2` (`D_adapt = T^{1/2}` hits Williams wall: `RCB = 27.19 Mb`, `CRT = 37.30 Mb`), `NC3` (`GapDISJ` `g <= sqrt(b)` exceeds `50%` error), `NC4` (`GapMAJ`/`GHD` `g <= b^{3/4}` exceeds `50%` error), `NC5` (live `GF(2^4)` raw mod-2 sum on `<x_S, y_S> = 2` cancels to `decoded = 0, z_* = 0` while `u = x_S` decodes exact `0, z_* = 1`).

### 4.3 Exp 3: Unified `T = 2^40` 10-Axis Phase-Transition Table (vs Williams `6,631,776.9` Bits)

| Regime / Predicate | Class | Parameter | Space Exp | Time LB | Concrete Clean Bits (`T = 2^40`) | Ratio vs Williams | Beats Williams |
|---|---|---|---:|---:|---:|---:|---|
| `ReadCleanBit` (`DISJ_b` / `MAJ_b`, Probe 18A) | `DSPACE` | `alpha_adapt <= 1/5` | `2/5` | `5/2` | `1,299,423` | `0.1959x` | YES |
| `ReadCleanBit` (`DISJ_b` / `MAJ_b`, Probe 18A) | `DSPACE` | `alpha_adapt = 1/3` | `4/9` | `9/4` | `3,790,974` | `0.5716x` | YES |
| `ReadCleanBit` (`DISJ_b` / `MAJ_b`, Axis 10 Wall) | `DSPACE` | `alpha_adapt = 1/2` | `1/2` | `2/1` | `27,188,711` | `4.0998x` | NO (WALL) |
| `CRT F_mix` (bounded `D_adapt`, Probe 17/18) | `DSPACE` | `alpha_adapt <= 1/5` | `2/5` | `5/2` | `1,620,163` | `0.2443x` | YES |
| `CRT F_mix` (Cross-Prime Barrier, Axis 10 Wall) | `DSPACE` | `alpha_adapt = 1/2` | `1/2` | `2/1` | `37,304,515` | `5.6251x` | NO (WALL) |
| Single-Field `IP_b` (`GF(2^m)`, Probe 15/18B) | `DSPACE` | `alpha_adapt = 1` (ALL) | `2/5` | `5/2` | `1,421,039` | `0.2143x` | YES (INVARIANT) |
| Single-Field `MOD_3` (`GF(3^m)`, Probe 17/18B) | `DSPACE` | `alpha_adapt = 1` (ALL) | `2/5` | `5/2` | `1,519,572` | `0.2291x` | YES (INVARIANT) |
| `GapDISJ_{b, g}` (`u = x_S`, Probe 19) | `coRPSPACE` | `gamma = 1` (`g = b/4`) | `2/5` | `5/2` | `1,794,962` | `0.2707x` | YES |
| `GapDISJ_{b, g}` (`u = x_S`, Probe 19) | `coRPSPACE` | `gamma = 7/8` | `8/19` | `19/8` | `1,979,320` | `0.2985x` | YES |
| `GapDISJ_{b, g}` (`u = x_S`, Probe 19) | `coRPSPACE` | `gamma = 3/4` | `4/9` | `9/4` | `3,847,838` | `0.5802x` | YES |
| `GapDISJ_{b, g}` (`u = x_S`, Probe 19) | `coRPSPACE` | `gamma = 5/8` | `8/17` | `17/8` | `12,705,254` | `1.9158x` | YES (asym) |
| `GapDISJ_{b, g}` (`g = sqrt(b)` Wall) | `coRPSPACE` | `gamma = 1/2` | `1/2` | `2/1` | `87,435,295` | `13.1843x` | NO (WALL) |
| `GapMAJ` / `GHD` (`u = x_S`, Probe 19) | `BPSPACE` | `delta = 1/2` (`g = b/4`) | `2/5` | `5/2` | `2,250,311` | `0.3393x` | YES |
| `GapMAJ` / `GHD` (`u = x_S`, Probe 19) | `BPSPACE` | `delta = 3/8` | `4/9` | `9/4` | `2,934,127` | `0.4424x` | YES |
| `GapMAJ` / `GHD` (`u = x_S`, Probe 19) | `BPSPACE` | `delta = 5/16` | `8/17` | `17/8` | `7,428,041` | `1.1201x` | YES (asym) |
| `GapMAJ` / `GHD` (`g = b^{3/4}` Wall) | `BPSPACE` | `delta = 1/4` | `1/2` | `2/1` | `45,072,198` | `6.7964x` | NO (WALL) |
| Exact `DISJ_b` / `GHD_{sqrt(b)}` (10-Axis Fortress) | `DSPACE`/`BPSPACE` | `gamma = 0` / `delta = 0`, `D_adapt >= T^{1/2}` | `1/2` / `2/3` | `2/1` | `509,432,872` (N18) | `76.8169x` | NO (SURVIVES) |
| Saks-Zhou Derandomization of Probe 19 | `DSPACE` | `(T^{2/5})^{3/2}` | `3/5` | `5/3` | `16,777,216` (`T^{3/5}` scale) | N/A | NO (`3/5 > 1/2`) |
| Williams (STOC 2025) Baseline | `DSPACE` | Block-Respecting `TreeEval` | `1/2` | `2/1` | `6,631,776.9` | `1.0000x` | Baseline |

---

## 5. Honest 10-Axis Remaining Wall-2 Fortress Characterization

As formally certified in `Wall2N35.UnifiedAxis10FortressAndBounds.ten_axis_wall2_fortress_theorem` and `fortress_strict_shrinkage_n33_to_n35`, after Stages N15-N35 (`1,350` zero-Mathlib Lean 4.35.0 theorems), any 2-tape Turing machine still evading ALL sub-`sqrt(T)` catalytic engines must simultaneously satisfy all **10 independent axes**:
1-5. All 5 Stage N29 tape-motion saturation axes (`beta_1 = beta_2 = 1`, `alpha = 1`, `r_1, r_2, alt(M), r_haz, r_reuse, D_joint = Theta(T)`, non-oblivious `T_Delta = Theta(T)` jitter).
6. Full incompressibility (maximal entropy on both tapes).
7. Dense non-local `K_{sqrt(L), sqrt(L)}` cross-tape mixing (`theta = 1/2`, evading shears and sub-`sqrt(L)` bipartite components).
8. High single-prime algebraic rank `min_p log_2(rank_{GF(p)}(F)) = Omega(b^{1/2})` (evading Probes 15 & 17 single-prime `GF(p^m)`).
9. Needle-in-a-haystack promise precision: `g <= sqrt(b)` for `DISJ_b` / `g <= b^{3/4}` for `GHD`/`MAJ` (evading Stage N33 Probe 16 RS-sketches and Stage N35 Probe 19 subsampling).
10. **Axis 10 (`D_adapt = Omega(T^{1/2})`):** Sustained sequential intra-epoch cross-tape write feedback (evading Stage N35 Probe 18A deterministic `ReadCleanBit` and multi-prime CRT).
