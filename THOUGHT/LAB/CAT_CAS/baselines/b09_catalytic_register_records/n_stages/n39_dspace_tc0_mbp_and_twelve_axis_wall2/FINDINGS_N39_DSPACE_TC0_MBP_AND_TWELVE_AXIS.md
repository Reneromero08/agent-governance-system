# Stage N39 Findings: Zero-Mathlib Lean 4.35.0 Verification of Sublinear TC^0 Thresholds, Single-Field S_5/MOD_6/MAJ Matrix Branching Programs, Mobius-Zeta Axis 12, and the 12-Axis Shrunk Wall-2 Fortress

**Stage:** N39 (`n39_dspace_tc0_mbp_and_twelve_axis_wall2/`)
**Status:** PASS (213 Lean 4.35.0 public theorems across 3 leaf modules pushing cumulative Wall-2 stack from 1,517 to 1,730 theorems, 42 zero-axiom, 213/213 = 100.0% choice-free, 213/213 `AxiomAudit`, sequential 4-leaf `leanchecker --verbose`, 3-experiment stdlib Python verifier, and `frame_lint.py` verified)
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms)
**Frame / Carrier:** `FRAME: bridge`, `CARRIER: catalytic_tape`

**CONSTRUCTION INPUTS:**
- Zero-Mathlib Lean 4.35.0 formalization (`lean_proofs/Wall2N39/`) spanning three leaf modules (`TC0SublinearThresholdLucasMux.lean`, `SingleFieldMBPAndMobiusAxis12.lean`, `UnifiedTwelveAxisFortressAndBounds.lean`) plus `Wall2N39.lean` and `AxiomAudit.lean` (213 public theorems, 42 zero-axiom, 213/213 = 100.0% choice-free; cumulative Wall-2 stack: `1,517 + 213 = 1,730`).
- Unified zero-memoization shared-dirty-pool Lemma 5 executable verifier `verify_n39_dspace_tc0_mbp_and_twelve_axis.py` (pure Python 3 stdlib only, AST-verified, deterministic `N39_SERIAL=1` parity, pure 7-bit ASCII, zero em/en dashes, bit-exact sibling parity against Stage N38 Probes 22 and 23 across all 6,151 audited fields):
  1. **Family 15 - Tight-to-Smolensky Sublinear `TC^0 \ AC^0[p]` Exact `THR_{b, t}` & Dual `THR_{b, b - t}` Engine (Probe 22 -> `TC0SublinearThresholdLucasMux.lean`):** Pure-`Nat` binary Lucas window polynomial `G_window` (`e_{2^j}(z) = bit_j(|z|)`), optimal `W/4`-equalized 4-region 3-way multiplexer `F_t = H_high + (H_low + H_high) * G_window (mod 2)`, `2k`-wise independent Bernoulli(`1/2`) dyadic halving down to `B_0` (`W + 2 <= t`, `4^L * t_L <= 3^L * t_0`, linear `L + 1` conditioned union bound), 2-piece base case `F_base = H_big OR G_base`, zero-overhead Dual Affine Lemma, single-field `GF(2^4)` coherent stack (`Delta_r Delta_q = 0` at `D_adapt = T`), and white-box `DSPACE(S + 2 * S_seed + 1)` majority-vote derandomization achieving `DSPACE(O~(T^{2 / (5 - delta)})) < T^{1/2}` for ALL `0 <= delta < 1`.
  2. **Family 16 - Pure Deterministic `DSPACE` (`S_seed = 0`, `poly(T)` Time) Width-`k`, `a`-Alternation Single-Field `GF(2)` MBP Engine for `S_5` (`NC^1`), `MOD_6`, and `MAJ_b` + Exact Mobius-Zeta Axis 12 (Probe 23 -> `SingleFieldMBPAndMobiusAxis12.lean`):** Faithful `GL_6(GF(2))` tensor rep `C_6 = P_2 (x) P_3` (with `H^2 = I_6` rank-6 tightness proof), `GL_5(GF(2))` Barrington `S_5` `{id, 5-cycle}` rep, deterministic `rank <= k^{2a - 1}` (`w_v = ceil((2a - 1) * log_2 k)`, `Delta_r Delta_q = 0`) achieving `DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2}` for all `0 <= eta < 1/2`, paired with the 100% choice-free Mobius-Zeta exact rank theorem (`M_f = V diag(c_{|S|}) V^T`) proving `rank_{GF(2)}(MOD_6) >= 2^{b - 1}` for all `b >= 1` and `(b + 1) * rank_{GF(2)}(MAJ_b) >= 2^b`, carving **Axis 12 (`a_alt * log_2 k = Omega(sqrt(b))`)**.
  3. **Candidate 3 Formal Triple-Obstruction Kill & 12-Axis Shrunk Fortress (`UnifiedTwelveAxisFortressAndBounds.lean`):** Choice-free clearing-denominators rational `P/Q` Smolensky injection (`dim_W <= dim_U + E`), large-prime `GF(p)` Ruffini lower bounds (`deg(MAJ_b) >= max(t, b - t + 1)`, sharp `deg(MOD_6) >= b - b / 6`), and `L = 1` clean-CPU epoch-boundary AM-GM wall (`(max b E)^2 >= 2 * T`), consolidating all 18 regimes (16 deterministic `DSPACE` breached + 2 12-Axis Fortress survivors).

**VERIFICATION INPUTS:**
- Direct ground-truth nonlinear 2-tape TM executions verified bit-for-bit against all live zero-memoization `GF(2^4)` Lemma 5 engines in Exp 1 of `verify_n39_dspace_tc0_mbp_and_twelve_axis.py`:
  - **Exp 1A (Probe 22):** `46/46` live `E = 2` `GF(2^4)` runs (`21` `THR_{6, 2}` `H2` + `2` Epoch-1 blocks across all `|z| in {0..6}` explicitly rescuing `|z| = 4` where `G_window = e_2(z)` wraps mod 4 to `0`; `21` dual `THR_{6, 4}` `H2` + `2` Epoch-1 blocks), live Axis-10 `E1` & `E2 Delta_r Delta_q = [0, 0, 0, 0, 0, 0]`, and live exhaustive majority-vote derandomization on ONE reused dirty pool (`320` `E = 1` [`36` bad] + `48` `E = 2` [`5` bad] -> `100%` SHA-256 restored, `0%` majority error).
  - **Exp 1B (Probe 23, `S_seed = 0`):** `24/24` live `E = 2` `GF(2^4)` runs (`18` `H2` across non-abelian `S_5`, `GL_6(GF(2))` `MOD_6`, and clamped `MAJ_6` x `a = 2, 1` x 3 dirty seeds + `6` Epoch-1 blocks), plus live Axis-10 `E1` & `E2 Delta_r Delta_q = [0, 0, 0, 0, 0, 0]` for both `MOD_6` and `S_5 (a = 2)`.
- Exp 2 exact Lucas (`64/64`, `256/256`), 4-region mux (`4,096/4,096`, `256/256`), Dual Affine Lemma (`deg 4 -> 4`, `15` terms), `56/56` exact `Fraction` `2k`-th moments + `df(k) <= k^k` + `choose(2k, 2r) * df(r) * df(k - r) == choose(k, r) * df(k)` + `4,096/4,096` `4`-wise equality + Region-4 negative derivative + `B_0` contraction (`19,900` pairs) + live `b = 64, 128` empirical error (`<= 0.06`), `GL_6` `C_6` (`61/61`), Hankel rank `6`, `S_5` `120/120`, `a = 2` ranks `(44, 18, 30)`, Mobius-Zeta `b = 1..100` (Gauss cross-check `b = 1..8`, `MOD_6` adjacent-pair invariant `b = 8..100`, min ratio `0.579346` -> `0.66666667`), Candidate 3 kills (`GF(3)` rational `dim = 42` injectivity, `GF(101)` `deg = (64, 64)`, `L = 1` `4.0743x` W at `T = 2^40`), and ALL `7/7` sharp negative controls (`NC1..NC7`).
- Exp 3 unified `T = 2^40 .. 2^172` 12-Axis comparison tables with `sibling_parity = True` (`6,151/6,151` fields bit-exact vs Stage N38 Probes 22 & 23, `0` discrepancies) and `N39_SERIAL=1` bit-exact parity (`278,102/278,102` canonical math JSON bytes, `0` diffs).
- Independent coordinator kernel & hygiene verification under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`: zero-warning `lake build`, `213/213` `AxiomAudit` (`42` zero-axiom, `213/213 = 100.0%` choice-free, strictly within `{propext, Quot.sound}`), `4/4` sequential leaf `leanchecker --verbose` (`EXIT_CODE=0`), pure 7-bit ASCII across all non-`.lean` files, `0` em/en dashes across all files, and `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` (`EXIT_CODE=0`).

---

## 1. Executive Summary & Verification Receipt

Stage N39 formally verifies both Stage N38 breakthroughs (Probes 22 and 23), the exact Mobius-Zeta Axis-12 converse rank theorem, and the Candidate 3 formal triple-obstruction kill in ONE self-contained zero-Mathlib Lean 4.35.0 package (`Wall2N39`, **213 public theorems**, **42 zero-axiom**, **213/213 = 100.0% choice-free**, ZERO `Classical.choice`) and ONE stdlib-only unified Python verifier (`verify_n39_dspace_tc0_mbp_and_twelve_axis.py`). With Stage N39, the cumulative zero-Mathlib Wall-2 Lean 4.35.0 kernel-checked stack reaches **`1,730`** public theorems (`1,517 + 213 = 1,730`).

| Artifact | Verification Metric | Result |
|---|---|---|
| `lean_proofs/Wall2N39/TC0SublinearThresholdLucasMux.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 81 / 15 / 81 / 2,409 / 0 |
| `lean_proofs/Wall2N39/SingleFieldMBPAndMobiusAxis12.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 62 / 6 / 62 / 2,628 / 0 |
| `lean_proofs/Wall2N39/UnifiedTwelveAxisFortressAndBounds.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 70 / 21 / 70 / 1,956 / 0 |
| `lean_proofs/AxiomAudit.lean` & `axiom_audit_output.txt` | Audited theorems / allowed axioms only | 213 / 213 (`{propext, Quot.sound}` ONLY - 0 `Classical.choice`!) |
| `lean_proofs/leanchecker_receipt.txt` | Sequential 4-leaf `leanchecker --verbose` | 4 / 4 `EXIT_CODE=0` |
| `verify_n39_dspace_tc0_mbp_and_twelve_axis.py` | Runtime (16G scope) / Exp 1-3 / 7 NCs / Probe 22-23 parity | `8.6656s` / ALL PASS / 7/7 / 6,151/6,151 bit-exact |
| Hygiene (`frame_lint.py`, ASCII, em/en-dash, forbidden tokens) | All Stage N39 files | `frame_lint_rc=0`, 0 non-ASCII (non-`.lean`), 0 em/en dashes, 0 forbidden tokens |

---

## 2. Six Mandatory Pre-Launch Refinements (Strategist Audit #285)

All six choice-free mathematical and soundness refinements from `@strategist` (`#285`) were implemented directly into `Wall2N39` and `verify_n39_dspace_tc0_mbp_and_twelve_axis.py` before first compile:

1. **Refinement 1 (10-Line Pure-`Nat` `2k`-th Moment Proof & `W + 2 <= t` Guard):** Proved `df_mul_two_pow_mul_fact`, `choose_two_mul_df_identity`, `centralMoment2k_succ`, `centralMoment2k_le_df_bound` (`M(N, k) <= 2^N * df k * N^k`), `df_le_pow` (`df k <= k^k`), `centralMoment2k_le_kN_pow`, `region4_monotone_tail_decay`, and integer-guarded `guarded_contraction_step` (`W + 2 <= t -> 4 * t_high <= 3 * t`) -> `iterated_contraction_3_4` with zero reals and zero `Classical.choice`.
2. **Refinement 2 (5-Line Pure-`Nat` Proof of `rank_{GF(2)}(MOD_6) >= 2^{b - 1}` for ALL `b >= 1`):** Proved `mobiusCoeff_mod6_period6`, `binomRes6_adjacent_pair_le_half` (`forall j : Fin 6, S_j(b) + S_{(j+1)%6}(b) <= 2^{b - 1}` for `b >= 8` with `b = 8` max `126 <= 128`), and `mod6_rank_ge_two_pow_sub_one` for EVERY `b >= 1` with zero roots of unity.
3. **Refinement 3 (100% Choice-Free Exact Mobius-Zeta Rank Proof):** Proved `zetaMat_involution` (`V * V = I` via bit-flip involution), `mobius_zeta_matrix_factorization`, `mobius_zeta_diagonalization`, and `mobius_zeta_exact_gf2_rank` (`R <= K` and `K <= R` via 3-line injective `Phi : (Fin K -> Bool) -> (Fin R -> Bool)` and `bool_vec_inj_le`).
4. **Refinement 4 (Real Rational `P/Q` Smolensky Injection, Sharp `b - b / 6` Large-Prime `MOD_6`, & Ceiling `L = 1` Kill):** Proved `smolensky_rational_pq_codimension_lb` (`Q * g = Q * g_low + P * g_high`, injective on `S` where `Q != 0`), `smolensky_rational_sqrt_degree_forces_williams_wall`, `in_dag_fermat_inversion_degree_explosion`, Ruffini `large_prime_gfp_maj_degree_lb` (`deg >= max(t, b - t + 1)`), sharp `large_prime_gfp_mod6_degree_lb` (`deg >= b - b / 6`), and ceiling `l1_clean_cpu_epoch_boundary_wall`.
5. **Refinement 5 (Explicit 18-Regime Taxonomy & Strict 12-Axis Fortress Shrinkage):** Proved `taxonomy18_dspace_breached_eq_16_and_survivors_eq_2` (`6` direct `S_seed = 0` + `10` white-box majority; `14` at full `D_adapt = T`), `twelve_axis_wall2_fortress_theorem`, `fortress_n39_strict_subset_n37` (explicit witnesses for BOTH Probes 22 & 23), and `canonical_12axis_survivors_maj_and_mod6`.
6. **Refinement 6 (Cross-Stack Hygiene, Parity, & Sequential 4-Leaf `leanchecker`):** Pure 7-bit ASCII across all non-`.lean` files, `0` em/en dashes across all files, `frame_lint_rc = 0`, AST stdlib-only, `N39_SERIAL=1` parity, `6,151/6,151` sibling parity, `213/213` choice-free `AxiomAudit`, and `4/4` sequential leaf `leanchecker --verbose` `EXIT_CODE=0`.

---

## 3. Complete Lean 4.35.0 Theorem Inventory (213 Public Theorems, 42 Zero-Axiom, 213/213 Choice-Free)

### 3.1 `Wall2N39/TC0SublinearThresholdLucasMux.lean` (81 Public Theorems, 15 Zero-Axiom, 81/81 Choice-Free)
- **Binary Lucas & Window Polynomial:** `choose_zero_right`, `choose_gt_zero`, `choose_self`, `choose_one`, `lucas_mod2_step`, `lucas_choose_two_pow_mod2`, `lucas_choose_mod2_iff_subset`, `gWindow_exact_on_window`, `nc1_gWindow_undersized_wraparound_fp`.
- **Optimal `W/4` 4-Region 3-Way Multiplexer & Linear Union Bound:** `mux3_selection_and_dontcare_laws`, `mux3_four_region_exact`, `w_div_4_minimax_optimal`, `mux3_equals_deterministic_active_child`, `deterministic_path_linear_union_bound`, `linear_events_strictly_below_two_pow`.
- **Pure-`Nat` `2k`-th Moment, Contraction, Base Case, Dual Affine Lemma & White-Box `DSPACE`:** `df_mul_two_pow_mul_fact`, `choose_two_mul_df_identity`, `df_le_pow`, `centralMoment2k_succ`, `centralMoment2k_le_df_bound`, `centralMoment2k_le_kN_pow`, `centralMoment2k_markov_tail`, `region4_monotone_tail_decay`, `concrete_centralMoment2k_and_df_checks`, `guarded_contraction_step`, `iterated_contraction_3_4`, `nc3_sub_B0_stall_and_underflow_witness`, `fBase_eq_gf2_or`, `fBase_exact_all_weights`, `nc2_gBase_only_aliases_at_two_pow_k0`, `single_poly_degree_D_rank_ub`, `single_poly_witness_bits_cover_monomials`, `dual_affine_degree_non_increasing`, `dual_affine_eval_eq_complement`, `dual_thr_affine_zero_overhead`, `coherentStackRec_closed_form`, `tc0_single_field_axis10_immune`, `majority_vote_exact_of_lt_half_bad`, `derand_catalytic_loop_restores_pool_and_exact`, `tc0_sublinear_exponent_beats_williams`, `tc0_sublinear_delta_ladder_exact_exponents`, `tc0_sublinear_whitebox_dspace_upgrade`, `nc4_bad_seed_restoration_and_2wise_vs_8wise_tail`, `probe22_tc0_lucas_mux_master_summary` (plus supporting `finSum`, `xorSum`, and `Nat` combinatorics helpers totaling 81 public theorems).

### 3.2 `Wall2N39/SingleFieldMBPAndMobiusAxis12.lean` (62 Public Theorems, 6 Zero-Axiom, 62/62 Choice-Free)
- **`GL_6(GF(2))` `MOD_6`, Hankel Rank-6 Tightness & `GL_5(GF(2))` `S_5` Barrington:** `C6_order_six_exact`, `C6_pow_mod_six`, `C6_computes_mod6_all_s`, `C6_is_invertible_in_GL6`, `C6_order_strictly_six`, `C6_s_0_to_60_exact`, `H6_is_involution`, `involution_gf2_rank_lb`, `mod6_no_lt_6_dim_gf2_matrix_rep`, `nc1_gl5_direct_sum_fails_mod6`, `rho5_homomorphism`, `rho5_id_and_readout`, `rho5_invertible_in_GL5`, `barrington_5cycle_readout_one`, `s5_barrington_nonabelian_commutator_exact`, `s5_exhaustive_120_barrington_audit`, `nc2_s5_non_derangement_collides_with_id`.
- **Deterministic `S_seed = 0` Width-`k` `a`-Alt MBPs:** `mbp_a1_bilinear_rank_k`, `mbp_a2_bilinear_rank_k_cubed`, `mbp_general_a_bilinear_rank_le_k_pow`, `mbp_witness_bits_cover_terms`, `mbp_pure_dspace_exponent_beats_williams`, `mbp_eta_ladder_exact_exponents`, `mbp_single_field_axis10_immune`, `nc3_mbp_missing_state_truncation_corrupts`.
- **Choice-Free Exact Mobius-Zeta Rank Theorem & Axis 12 Converse:** `zetaMat_involution`, `zeta_transform_sym_eq_mobiusCoeff`, `mobius_zeta_matrix_factorization`, `mobius_zeta_diagonalization`, `mobius_zeta_exact_gf2_rank`, `mobiusCoeff_mod6_eq_res6Parity`, `mobiusCoeff_mod6_period6`, `mod6_rank_plus_S0_S1_exact`, `binomRes6_adjacent_pair_le_half`, `mod6_rank_ge_two_pow_sub_one`, `mod6_b8_adjacent_pair_max_126_witness`, `mod6_rank_b13_exact_min_ratio_witness`, `majb_rank_ge_central_and_two_pow`, `axis12_converse_mod6_and_majb_omega_b`, `concrete_mobius_ranks_b1_to_b8_exact`, `axis12_breach_vs_wall_dichotomy`, `probe23_mbp_mobius_axis12_master_summary` (plus supporting `Fin`/matrix helpers totaling 62 public theorems).

### 3.3 `Wall2N39/UnifiedTwelveAxisFortressAndBounds.lean` (70 Public Theorems, 21 Zero-Axiom, 70/70 Choice-Free)
- **Candidate 3 Formal Triple-Obstruction Kill:** `smolensky_rational_pq_codimension_lb`, `smolensky_rational_cleared_degree_ub`, `smolensky_rational_error_exceeds_third`, `smolensky_rational_sqrt_degree_forces_williams_wall`, `in_dag_fermat_inversion_degree_explosion`, `concrete_gf3_rational_injection_witness_b6`, `poly_root_count_le_deg`, `large_prime_gfp_maj_degree_lb`, `large_prime_gfp_mod6_degree_lb`, `large_prime_gf101_concrete_witness`, `l1_clean_cpu_epoch_boundary_wall`, `l1_epoch_boundary_concrete_t40_to_t64_table`, `candidate3_triple_obstruction_kill_summary`.
- **Polylog/Cantor `DSPACE` Transfers & Exact `T = 2^40 .. 2^172` Concrete Certificates:** `cantor_diagonal_concrete`, `dspace_not_subset_time_class`, `dspace_tc0_sublinear_transfer`, `dspace_mbp_bounded_alt_transfer`, `dspace_n39_direct_vs_whitebox_vs_saks_zhou`, `t40_to_t64_williams_exact_brackets`, `probe22_constant_t1_to_t8_t40_and_t64_certificates`, `probe22_sublinear_delta_crossovers_t50_to_t172_certificates`, `probe23_t40_s5_mod6_maj_pure_dspace_certificates`, `probe23_t48_to_t64_scaling_and_axis12_wall_certificates`, `t40_master_n39_deterministic_ordering_certificate`.
- **18-Regime Taxonomy & 12-Axis Shrunk Wall-2 Fortress:** `taxonomy18_complete`, `taxonomy18_direct_dspace_count_eq_6`, `taxonomy18_whitebox_dspace_count_eq_10`, `taxonomy18_dspace_breached_eq_16_and_survivors_eq_2`, `taxonomy18_full_dadapt_breach_count_eq_14`, `master_deterministic_dspace_consolidation_16_families`, `dadapt_piecewise_sub_sqrt_iff_n39`, `twelve_axis_wall2_fortress_theorem`, `fortress_n39_subset_n37`, `fortress_n39_strict_subset_n37`, `canonical_12axis_survivors_maj_and_mod6`, `fortress_n39_requires_both_axis11b_and_axis12`, `wall2_axis_monotone_escalation_n18_to_n39`, `stage_n39_master_frontier_certificate` (plus supporting field, Ruffini, and asymptotic helpers totaling 70 public theorems).

### 3.4 Axiom Audit Breakdown (`213 / 213` Public Theorems Audited - `100.0%` Choice-Free!)
- Zero axioms (pure constructive): **42**
- `[propext]`: **21**
- `[Quot.sound]`: **2** (`H6_is_involution`, `rho5_id_and_readout`)
- `[propext, Quot.sound]`: **148**
- `[propext, Classical.choice, Quot.sound]`: **0**
- Choice-free total: **213 / 213 (100.0%)**
- Forbidden / custom / `sorryAx` / `Lean.ofReduceBool`: **0**

---

## 4. Executable Verification Suite Results (`verify_n39_dspace_tc0_mbp_and_twelve_axis.py`)

Executed under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n39_dspace_tc0_mbp_and_twelve_axis.py`: total runtime **`8.6656s`** (`stdlib_fork_parallel_23groups`, `overall_status: PASS`, `sibling_parity = True` across `6,151/6,151` fields with `0` discrepancies, `ast_stdlib_only_verified = True`; `N39_SERIAL=1` matches bit-exact across all `278,102` canonical math JSON bytes).

### 4.1 Exp 1: Live Zero-Memo `E = 2` `GF(2^4)` Lemma 5, Axis-10 Immunity & Reused-Pool Derandomization
- **Exp 1A (Probe 22 Live `TC^0` Sublinear & Dual Thresholds):** `46/46` exact `M_alpha == M_true`, `z_* == 1`, genuine mid-run SHA-256 mutation, `100%` SHA-256 restored (`21` `THR_{6, 2}` `H2` + `2` Epoch-1 blocks across `|z| in {0..6}` rescuing `|z| = 4` wrap-around; `21` dual `THR_{6, 4}` `H2` + `2` Epoch-1 blocks); live Axis-10 `E1 Delta_r Delta_q = [0, 0, 0, 0, 0, 0]` and `E2 Delta_r Delta_q = [0, 0, 0, 0, 0, 0]`; live exhaustive majority-vote derandomization on ONE reused dirty pool (`320` `E = 1` [`36` bad] + `48` `E = 2` [`5` bad] -> `100%` SHA-256 restored, `0%` majority error).
- **Exp 1B (Probe 23 Live Non-Abelian `S_5`, `GL_6` `MOD_6`, `MAJ_6`, `S_seed = 0`):** `24/24` exact & SHA-256 restored (`18` `H2` across all 3 families x `a = 2, 1` x 3 dirty seeds + `6` Epoch-1 blocks); live Axis-10 `E1` & `E2 Delta_r Delta_q = [0, 0, 0, 0, 0, 0]` for both `MOD_6` and `S_5 (a = 2)`.

### 4.2 Exp 2: Algebra, Moments, Mobius-Zeta `b = 1..100`, Candidate 3 Kills & `7/7` Negative Controls
- Exact Lucas (`64/64`, `256/256`), 4-region mux (`4,096/4,096`, `256/256`), Dual Affine Lemma (`deg 4 -> 4`, `15` terms), `56/56` exact `Fraction` `2k`-th moments + `df(k) <= k^k` (`k = 1..20`) + `choose(2k, 2r) * df(r) * df(k - r) == choose(k, r) * df(k)` (`153` pairs) + `4,096/4,096` `4`-wise equality + Region-4 negative derivative + `B_0` contraction (`19,900` pairs) + live `b = 64, 128` max empirical errors `[0.06, 0.055, 0.035]`.
- `GL_6` `C_6` (`61/61`), Hankel `H^2 = I_6` rank `6`, `S_5` `120/120` (`24/24` 5-cycles), `a = 2` `GF(2)` ranks `(44, 18, 30)`, Mobius-Zeta `b = 1..100` (Gauss `b = 1..8` exact, `MOD_6` period-6 & adjacent-pair `b = 8..100` max `126 <= 128`, min ratio `0.579346` at `b = 13` -> `0.66666667`, `MAJ_b` `b = 1..100` verified).
- Candidate 3 Kills: `GF(3)` rational `Q = 1 + z_0 + z_1` injectivity (`dim = 42`), `GF(101)` `deg(MAJ_64) = 64` & `deg(MOD_6) = 64`, `L = 1` epoch-boundary wall `4.0743x` W at `T = 2^40`.
- **`7/7` NCs triggered:** `NC1` (`2^k = 2W` wrap FP), `NC2` (drop `H_big` live `|z| = 4` `16 != 15` + pool restore), `NC3` (sub-`B_0` stall & underflow), `NC4` (2-wise vs 8-wise tail + `320 + 48` reused-pool restore), `NC5` (`GL_5` `0/2,048` fail), `NC6` (`23` `S_5` fix-0 collisions), `NC7` (1-triple truncation live `E = 2` corrupt + restore: `S_5` `14 != 55`, `MOD_6` `51 != 48`, `MAJ_6` `49 != 31`).

### 4.3 Exp 3: Unified `T = 2^40 .. 2^172` 12-Axis Deterministic `DSPACE` Tables (vs Williams `6,631,776.9` Bits at `T = 2^40`)

#### Probe 22 (`TC^0 \ AC^0[p]` White-Box Deterministic `DSPACE`, `R_vis`, Full `D_adapt = T`)

| Regime (`THR_{b, t}` / Dual `THR_{b, b - t}`) | Space Exp | Time LB | `T = 2^40` Clean Bits (`DSPACE`) | `T = 2^40` Ratio vs W | `T = 2^64` Ratio vs W | Exact Crossover `log2(T)` (`R_vis` / `T`-step) |
|---|---|---:|---:|---:|---:|---|
| Constant `t = 1` (`DISJ_b`) | `2/5` (`0.4000`) | `2.500` | `2,700,952` | **`0.4073x`** | `< 0.09x` | Beats W at `T = 2^40` |
| Constant `t = 2` | `2/5` (`0.4000`) | `2.500` | `3,414,633` | **`0.5149x`** | `< 0.12x` | Beats W at `T = 2^40` |
| Constant `t = 4` | `2/5` (`0.4000`) | `2.500` | `4,321,421` | **`0.6516x`** | `< 0.16x` | Beats W at `T = 2^40` |
| Constant `t = 8` | `2/5` (`0.4000`) | `2.500` | `5,722,087` | **`0.8628x`** | `< 0.22x` | Beats W at `T = 2^40` |
| Sublinear `delta = 1/4` (Lucas Mux) | `8/19` (`0.4211`) | `2.375` | `13,680,418` | `2.0629x` | **`0.4394x`** | **`2^50` / `2^53`** (naive AGHP `2^61`) |
| Sublinear `delta = 1/2` (Lucas Mux) | `4/9` (`0.4444`) | `2.250` | `73,811,414` | `11.1300x` | `2.4326x` | **`2^80` / `2^83`** (naive AGHP WALL) |
| Sublinear `delta = 2/3` (Lucas Mux) | `6/13` (`0.4615`) | `2.167` | `196,721,192` | `29.6634x` | `11.7152x` | **`2^124` / `2^131`** (naive AGHP WALL) |
| Sublinear `delta = 3/4` (Lucas Mux) | `8/17` (`0.4706`) | `2.125` | `346,055,759` | `52.1815x` | `28.7833x` | **`2^172` / `2^180`** (naive AGHP WALL) |
| Central `MAJ_b` (`delta = 1`, Survivor) | `1/2` (WALL) | `2.000` | `> 76x W` | `76.8156x` | `300.9455x` | NEVER (Smolensky/Williams Wall) |

#### Probe 23 (Pure Deterministic `DSPACE`, `S_seed = 0`, `poly(T)` Time, Full `D_adapt = T`)

| Family (Single Field `GF(2)`) | `T = 2^40` `a = 1` | `T = 2^40` `a = 2` | `T = 2^40` `a = 4` | `T = 2^40` `a = b^{1/4}` | `T = 2^40` `a = b^{1/3}` | `T = 2^40` `a = b^{1/2}` (WALL) | `T = 2^64` `a = b^{1/4}` |
|---|---|---|---|---|---|---|---|
| `S_5` Barrington (`GL_5`, `k = 5`) | **`0.1978x`** (`1,311,715`) | **`0.2015x`** (`1,336,284`) | **`0.2106x`** (`1,396,359`) | **`0.2983x`** (`1,978,171`) | **`0.4459x`** (`2,957,421`) | `2.1385x` (WALL) | **`0.0820x`** |
| `MOD_6` (`GL_6`, `k = 6`) | **`0.1978x`** (`1,311,715`) | **`0.2025x`** (`1,343,209`) | **`0.2122x`** (`1,407,092`) | **`0.3082x`** (`2,043,594`) | **`0.4655x`** (`3,086,782`) | `2.3679x` (WALL) | **`0.0855x`** |
| `MAJ_b` (`k = b + 1`) | **`0.2130x`** (`1,412,299`) | **`0.2437x`** (`1,616,074`) | **`0.2927x`** (`1,941,287`) | **`0.6731x`** (`4,464,011`) | `1.5866x` (`0.6132x` at `2^64`) | `17.4230x` (WALL) | **`0.2498x`** |

---

## 5. Honest 12-Axis Shrunk Wall-2 Fortress Characterization

As formally certified in `Wall2N39.twelve_axis_wall2_fortress_theorem`, `Wall2N39.fortress_n39_strict_subset_n37`, and `Wall2N39.taxonomy18_dspace_breached_eq_16_and_survivors_eq_2` across **`1,730`** cumulative zero-Mathlib Lean 4.35.0 Wall-2 theorems, ANY 2-tape Turing machine still evading ALL 16 deterministic `DSPACE(O~(T^{1/2 - eps}))` engines (`6` direct `S_seed = 0` + `10` white-box majority; `14` at full `D_adapt = T`) must simultaneously saturate all **12 independent axes**:
1-10. All 5 Stage N29 tape-motion axes + full incompressibility + `K_{sqrt(L), sqrt(L)}` (`theta = 1/2`) + high deterministic `GF(p)` rank + needle-in-a-haystack precision + Axis 10 (`D_adapt = Omega(T^{1/2})` nonstop intra-epoch write feedback).
11. **Axis 11 (Central Linear `TC^0` / Composite `MOD_6` / `NC^1`):** Linear-weight central thresholds `t = Theta(b)` (`delta = 1`), composite `MOD_6`, or deeper `NC^1`/cryptographic couplings (evading ALL `AC^0`, `AC^0[p]`, AND ALL sublinear/dual `TC^0` thresholds `THR_{b, t}`, `0 <= delta < 1`).
12. **Axis 12 (`a_alt * log_2 k = Omega(sqrt(b))`):** Irreducible bit-by-bit intra-block cross-tape alternation complexity (evading ALL single-field `GF(2)` width-`k`, `a`-alternation MBPs for `S_5`, `MOD_6`, and `MAJ_b` with `a * log_2 k = O~(b^eta)`, `eta < 1/2`), coupled with the Candidate 3 triple obstruction killing rational `P/Q`, large-prime `GF(p)`, and `L = 1` epoch-boundary escapes.
